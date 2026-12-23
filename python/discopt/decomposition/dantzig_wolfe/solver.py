"""Branch-price-and-cut on a Dantzig-Wolfe reformulation.

One node is one column-generation loop (:meth:`BranchPriceAndCut._solve_node`):

1. solve the restricted master; if it is infeasible, price its Farkas ray;
2. price at a stabilized dual point, heuristically first and exactly when that fails;
3. every priced point with a dual bound for each block gives a safe Lagrangian bound;
   stop as soon as the best one reaches the incumbent;
4. when nothing prices out at the master's own duals, separate cuts and go on, or branch.

The certificate never rests on the master LP or on column generation having converged: a
node is closed only because its *safe* bound reaches the incumbent, or because a Farkas
bound proves it empty. A pricing problem without a dual bound yields no bound that round.
"""

from __future__ import annotations

import heapq
import itertools
import logging
import math
import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np
import scipy.sparse as sp

from discopt.decomposition._linear import bound_crosses, solution_dict
from discopt.decomposition.dantzig_wolfe import bounds as bd
from discopt.decomposition.dantzig_wolfe.branching import (
    Candidate,
    Restriction,
    candidates,
    partition_rows,
    recover,
)
from discopt.decomposition.dantzig_wolfe.columns import (
    Column,
    ColumnPool,
    ComponentBounds,
    FeatureRow,
    LinearRow,
    positions,
    respects,
)
from discopt.decomposition.dantzig_wolfe.config import DantzigWolfeConfig
from discopt.decomposition.dantzig_wolfe.cuts import (
    MIN_VIOLATION,
    RobustSeparator,
    packing_rows,
    separate_rank1,
    symmetrize,
)
from discopt.decomposition.dantzig_wolfe.detect import detect_dw_structures, resolve_coupling
from discopt.decomposition.dantzig_wolfe.handover import at_root as hand_over
from discopt.decomposition.dantzig_wolfe.master import MasterSolution, RestrictedMaster
from discopt.decomposition.dantzig_wolfe.pricing import (
    Pricer,
    PricingRequest,
    PricingResult,
    block_functions,
)
from discopt.decomposition.dantzig_wolfe.probing import fix_binaries
from discopt.decomposition.dantzig_wolfe.problem import (
    INF,
    Block,
    InfeasibleRow,
    Reformulation,
    build_reformulation,
    read_rows,
)
from discopt.decomposition.dantzig_wolfe.stabilization import Stabilizer, level_point
from discopt.modeling.core import Model, SolveResult

logger = logging.getLogger(__name__)

#: A ray priced further below zero than this, relative to its magnitudes, is a column to
#: add, not rounding to repair.
RAY_REACH = 1e-6


@dataclass
class Node:
    """An open node: its restrictions and a valid lower bound."""

    bound: float
    depth: int
    box: dict[int, tuple[np.ndarray, np.ndarray]]
    static_lb: np.ndarray
    static_ub: np.ndarray
    pairs: tuple[tuple[int, int, bool], ...] = ()
    rows: tuple[LinearRow | FeatureRow, ...] = ()
    columns: list[Column] = field(default_factory=list)
    warm: dict = field(default_factory=dict)
    center: dict = field(default_factory=dict)
    #: ``(candidate key, "down" | "up", distance, parent master value)``.
    branch: tuple | None = None
    text: str = "root"


@dataclass
class DantzigWolfeStats:
    """What the run did; returned as ``SolveResult.solver_stats["dantzig_wolfe"]``."""

    blocks: int = 0
    classes: int = 0
    coupling_rows: int = 0
    detector: str = ""
    nodes: int = 0
    rounds: int = 0
    root_rounds: int = 0
    misprices: int = 0
    columns: int = 0
    pool_hits: int = 0
    duplicates: int = 0
    robust_cuts: int = 0
    oracle_cuts: int = 0
    rank1_cuts: int = 0
    enumerations: int = 0
    fixings: int = 0
    handovers: int = 0
    root_bound: float | None = None
    root_bound_before_cuts: float | None = None
    root_seconds: float = 0.0
    master_seconds: float = 0.0
    pricing_seconds: float = 0.0
    heuristic_seconds: float = 0.0
    no_bound_rounds: int = 0
    farkas_rounds: int = 0
    branchings: dict[str, int] = field(default_factory=dict)
    incumbents: dict[str, int] = field(default_factory=dict)
    pricing_calls: dict[str, int] = field(default_factory=dict)
    #: ``exact``: every bound used an exact pricing optimum; ``dual_bound``: some used the
    #: dual bound of an unfinished pricing solve.
    pricing_certificate: str = "exact"


class _TimeUp(Exception):
    pass


def objective_step(ref: Reformulation) -> float:
    """A common divisor of all objective values less the constant; 0 when there is none."""
    rows = ref.rows
    if rows.nl_terms:
        return 0.0
    c = rows.c[rows.c != 0.0]
    if c.size == 0 or np.any(rows.c[~rows.integer] != 0.0):
        return 0.0
    fr = [Fraction(float(v)).limit_denominator(10_000) for v in c]
    if any(float(f) != float(v) for f, v in zip(fr, c)):
        return 0.0
    den = 1
    for f in fr:
        den = den * f.denominator // math.gcd(den, f.denominator)
        if den > 10**6:
            return 0.0
    num = 0
    for f in fr:
        num = math.gcd(num, int(abs(f) * den))
    return num / den


class BranchPriceAndCut:
    """The solver state. ``run`` returns the :class:`SolveResult`."""

    def __init__(self, ref: Reformulation, cfg: DantzigWolfeConfig, *, detector: str = "") -> None:
        from discopt.decomposition.parallel.comm import select_backend

        self.ref, self.cfg = ref, cfg
        self.t0 = time.monotonic()
        self.stats = DantzigWolfeStats(
            blocks=ref.num_blocks,
            classes=len(ref.classes),
            coupling_rows=int(ref.b.size),
            detector=detector,
        )
        self.K = np.array([g.multiplicity for g in ref.classes], dtype=np.float64)
        self.fns = block_functions(ref.rows)
        self.pool = ColumnPool(ref.classes, self._column_cost)
        self.pricer = Pricer(
            ref.rows,
            cfg.oracles,
            knapsack=cfg.knapsack_oracle,
            lot_sizing=cfg.lot_sizing_oracle,
            engine=cfg.pricing_engine,
        )
        self.comm = select_backend(cfg.backend)
        self.cuts: list[LinearRow | FeatureRow] = []
        self.incumbent: np.ndarray | None = None
        self.upper = math.inf
        self.closed = math.inf  # lowest bound of a node closed by the gap tolerance
        self.step = objective_step(ref) if cfg.integral_objective_rounding else 0.0
        self.rf_rows = partition_rows(ref)
        self.nonlinear = not ref.rows.linear
        self.rule = "auto" if self.nonlinear else cfg.branching
        self.pseudo: dict[tuple, list[float]] = {}
        self._evaluator: Any = None
        self._min_cost: list[float | None] | None = None
        self._robust: RobustSeparator | None = None
        self._rank1_seen: set = set()
        self._pack_rows = packing_rows(ref)
        self._mat_key: tuple | None = None
        self._mat_val: tuple[list[sp.csr_matrix], sp.csc_matrix] = ([], sp.csc_matrix((0, 0)))
        self.uncertified = ""
        self.root_bound = -math.inf
        self.heuristics: Any = None

    # ── small helpers ─────────────────────────────────────────

    def remaining(self) -> float:
        """Seconds left."""
        return self.cfg.time_limit - (time.monotonic() - self.t0)

    def _column_cost(self, g: int, x: np.ndarray) -> float:
        blk = self.ref.classes[g].block
        return float(blk.c @ x) + self.fns.nonlinear_cost(blk, x)

    def best_prices(self, node: Node, master, sol) -> np.ndarray:
        """The prices of the best bound at ``node``."""
        keys = [*range(master.m0), *(id(r) for r in master.extra)]
        y = np.array([node.center.get(k, 0.0) for k in keys]) if node.center else sol.y
        return self._repair(node, master, bd.clip_duals(y, master.sense))

    def _round(self, bound: float) -> float:
        if self.step > 0:
            return bd.round_up_integral(bound, self.step, self.ref.rows.c0)
        return bound

    def _prunable(self, bound: float) -> bool:
        """Whether a node with this bound cannot matter within the gap tolerance."""
        if not math.isfinite(self.upper) or bound == -math.inf:
            return False  # no bound: the relative tolerance below would be infinite
        gap = self.upper - bound
        tol = max(
            self.cfg.abs_gap_tolerance, self.cfg.gap_tolerance * max(abs(self.upper), abs(bound))
        )
        return gap <= tol

    def _box(self, node: Node, g: int) -> tuple[np.ndarray, np.ndarray]:
        got = node.box.get(g)
        blk = self.ref.classes[g].block
        return got if got is not None else (blk.lb, blk.ub)

    def _compatible(self, node: Node, col: Column) -> bool:
        if not respects(col, *self._box(node, col.cls)):
            return False
        if col.ray:
            return True
        for i, j, together in node.pairs:
            if (together and abs(col.a[i] - col.a[j]) > 0.5) or (
                not together and col.a[i] + col.a[j] > 1.5
            ):
                return False
        return True

    # ── pricing ───────────────────────────────────────────────

    def _class_matrices(self, extra: list) -> tuple[list[sp.csr_matrix], sp.csc_matrix]:
        """Master coefficients on block-local columns per class, and on static columns."""
        key = tuple(id(r) for r in extra)
        if self._mat_key == key:
            return self._mat_val
        mats = []
        for g, cls in enumerate(self.ref.classes):
            M = cls.block.coupling
            if extra:
                E = sp.lil_matrix((len(extra), cls.block.n))
                for k, r in enumerate(extra):
                    if isinstance(r, LinearRow) and g in r.coef:
                        E[k] = r.coef[g]
                M = sp.vstack([M, E.tocsr()], format="csr")
            mats.append(sp.csr_matrix(M))
        S = self.ref.A_static
        if extra:
            ns = self.ref.static_cols.size
            E = np.array(
                [r.static if isinstance(r, LinearRow) else np.zeros(ns) for r in extra]
            ).reshape(len(extra), ns)
            S = sp.vstack([S, sp.csr_matrix(E)])
        self._mat_key, self._mat_val = key, (mats, sp.csc_matrix(S))
        return self._mat_val

    def _price(
        self,
        node: Node,
        master: RestrictedMaster,
        y: np.ndarray,
        mu: np.ndarray,
        *,
        farkas: bool,
        exact: bool,
        improvement: float = 0.0,
    ) -> tuple[list[PricingRequest], list[PricingResult], list[float]]:
        mats, _ = self._class_matrices(master.extra)
        reqs, losses = [], []
        feats = tuple(
            (r.feature, float(y[master.m0 + k]))
            for k, r in enumerate(master.extra)
            if isinstance(r, FeatureRow) and y[master.m0 + k] != 0.0
        )
        left = max(0.05, self.remaining())
        for g, cls in enumerate(self.ref.classes):
            blk = cls.block
            lb, ub = self._box(node, g)
            c = np.zeros(blk.n) if farkas else blk.c
            cost = bd.reduced_cost(c, mats[g], y, lb, ub)
            losses.append(cost.loss)
            reqs.append(
                PricingRequest(
                    cls=g,
                    block=blk,
                    rows=self.ref.rows,
                    d=cost.d,
                    lb=lb,
                    ub=ub,
                    cutoff=float(mu[g]),
                    pairs=node.pairs,
                    features=tuple((f, s) for f, s in feats if f.cls in (None, g)),
                    farkas=farkas,
                    exact=exact,
                    improvement=improvement,
                    gap=1e-9 if exact else self.cfg.heuristic_gap,
                    time_limit=left if exact else min(left, self.cfg.heuristic_time_limit),
                    max_columns=self.cfg.columns_per_block,
                )
            )
        t0 = time.monotonic()
        out = self.comm.map(reqs, self.pricer.solve)
        self.stats.pricing_seconds += time.monotonic() - t0
        return reqs, out, losses

    def _bound(
        self,
        node: Node,
        master: RestrictedMaster,
        y: np.ndarray,
        reqs: list[PricingRequest],
        res: list[PricingResult],
        losses: list[float],
        *,
        farkas: bool,
        farley: bool = True,
    ) -> float:
        """The safe bound at ``y``; ``inf`` when a block is empty in this node. Without
        ``farley`` it is the Lagrangian bound itself."""
        if any(r.empty for r in res):
            return math.inf
        # A column of the master that satisfies this node is a point of its block.
        rows = self.ref.rows
        by_cls: dict[int, float] = {}
        mats, S = self._class_matrices(master.extra)
        known = [
            p
            for p in master.columns
            if not p.ray and res[p.cls].bound is not None and id(p) not in master.blocked
        ]
        # As PricingRequest.value, with the coefficients the rows have already computed.
        paid, at = np.zeros(len(known)), positions(known)
        for k, row in enumerate(master.extra):
            s = float(y[master.m0 + k])
            if isinstance(row, FeatureRow) and s != 0.0:
                paid += s * row.values(known, at)
        for p, more in zip(known, paid.tolist()):
            req = reqs[p.cls]
            nl = 0.0 if farkas or not req.block.nl_terms else p.cost - float(req.block.c @ p.x)
            v = float(req.d @ p.x) + nl - more
            by_cls[p.cls] = min(by_cls.get(p.cls, math.inf), v)
        for g, v in by_cls.items():
            self.pricer.check_bound(reqs[g], res[g], v)
        blocks = [(int(self.K[g]), res[g].bound, losses[g]) for g in range(len(res))]
        c_s = np.zeros(self.ref.static_cols.size) if farkas else rows.c[self.ref.static_cols]
        stat, _ = bd.static_minimum(
            bd.reduced_cost(c_s, S, y, node.static_lb, node.static_ub),
            node.static_lb,
            node.static_ub,
        )
        c0 = 0.0 if farkas else rows.c0
        L = bd.lagrangian_bound(c0, master.b, y, blocks, stat)
        if farley and not farkas and self.ref.static_cols.size == 0:
            f = self._class_min_cost()
            zero_ok = all(np.all(self._box(node, g)[0] <= 0) for g in range(len(res)))
            comp = any(isinstance(ft, ComponentBounds) for q in reqs for ft, _ in q.features)
            if f is not None and zero_ok and not comp:
                L = max(L, bd.farley_bound(c0, master.b, y, blocks, f))
        for q, r in zip(reqs, res):
            if r.bound is None or not r.points:
                continue
            nl = self.fns.nonlinear_cost(q.block, r.points[0])
            v = q.value(r.points[0], nl)
            if v - r.bound > 1e-6 * max(1.0, abs(v)):
                self.stats.pricing_certificate = "dual_bound"
        return L

    def _class_min_cost(self) -> list[float | None] | None:
        """Cheapest nonzero point per class, for Farley's bound; ``None`` if any class has
        no free zero point."""
        if self._min_cost is None:
            out: list[float | None] = []
            for g, cls in enumerate(self.ref.classes):
                blk = cls.block
                zero = np.zeros(blk.n)
                if not (
                    blk.linear
                    and np.all(blk.integer)
                    and np.all(blk.lb == 0)
                    and np.all(blk.c >= 0)
                    and blk.linear_violation(zero) == 0.0
                ):
                    out = [None]
                    break
                some = Block(
                    index=blk.index,
                    cols=blk.cols,
                    lb=blk.lb,
                    ub=blk.ub,
                    integer=blk.integer,
                    c=blk.c,
                    A=sp.vstack([blk.A, sp.csr_matrix(np.ones((1, blk.n)))], format="csr"),
                    sense=[*blk.sense, ">="],
                    b=np.append(blk.b, 1.0),
                    coupling=blk.coupling,
                )
                req = PricingRequest(
                    g,
                    some,
                    self.ref.rows,
                    blk.c,
                    blk.lb,
                    blk.ub,
                    math.inf,
                    time_limit=max(0.05, min(10.0, self.remaining())),
                    max_columns=1,
                )
                r = self.pricer.solve(req, builtin=True)
                f = r.bound
                if f == math.inf:
                    f = 0.0
                out.append(None if f is None else max(0.0, f - 1e-9 * max(1.0, f)))
            self._min_cost = out
        return None if None in self._min_cost else self._min_cost

    # ── one node ──────────────────────────────────────────────

    def _make_master(self, node: Node) -> RestrictedMaster:
        extra = [*self.cuts, *node.rows]
        cols, blocked = [], set()
        for p in node.columns:
            if self._compatible(node, p):
                cols.append(p)
            elif node.warm.get(("p", id(p))) == 1:
                cols.append(p)  # basic in the parent: kept at zero so its basis stays one
                blocked.add(id(p))
        return RestrictedMaster(
            self.ref,
            extra,
            cols,
            blocked=frozenset(blocked),
            static_lb=node.static_lb,
            static_ub=node.static_ub,
            multiplicity=self.K.tolist(),
            engine=self.cfg.master_engine,
            warm=node.warm,
            artificial=self._artificial_price() if self._wants_artificials(node) else None,
        )

    def _wants_artificials(self, node: Node) -> bool:
        return self.cfg.initial_artificials and node.depth == 0 and not node.columns

    def _artificial_price(self) -> float:
        c = np.abs(self.ref.rows.c)
        return float(c.max(initial=0.0)) or 1.0

    def _pool_columns(self, node: Node, master: RestrictedMaster, sol, eps: float) -> list[Column]:
        """Pool columns that price out at the master duals."""
        have = {id(p) for p in master.columns}
        out = []
        cand = [p for p in self.pool.columns if id(p) not in have]
        if not cand:
            return []
        A = np.array([p.a for p in cand])
        cost = np.array([p.cost for p in cand])
        rc = (0.0 if sol.status == "infeasible" else cost) - A @ sol.y[: master.m0]
        at = positions(cand)
        for k, r in enumerate(master.extra):
            yk = sol.y[master.m0 + k]
            if yk:
                rc = rc - yk * r.values(cand, at)
        rc = rc - np.array([0.0 if p.ray else sol.mu[p.cls] for p in cand])
        for t in np.argsort(rc)[: 20 * len(self.K) + 50]:
            if rc[t] >= -eps:
                break
            if self._compatible(node, cand[t]):
                out.append(cand[t])
        return out[: 5 * len(self.K) + 20]

    def _improving(self, master: RestrictedMaster, sol: MasterSolution, cols, eps: float) -> list:
        out = []
        paid, at = np.zeros(len(cols)), positions(cols)
        for k, r in enumerate(master.extra):
            yk = sol.y[master.m0 + k]
            if yk and cols:
                paid += yk * r.values(cols, at)
        for p, extra in zip(cols, paid.tolist()):
            v = (0.0 if sol.status == "infeasible" else p.cost) - float(sol.y[: master.m0] @ p.a)
            v -= extra
            if v - (0.0 if p.ray else sol.mu[p.cls]) < -eps:
                out.append(p)
        return out

    def _collect(self, res: list[PricingResult]) -> list[Column]:
        cols = []
        for g, r in enumerate(res):
            for x in r.points:
                col, _ = self.pool.add(g, x)
                cols.append(col)
            if r.ray is not None:
                col, _ = self.pool.add(g, r.ray, ray=True)
                cols.append(col)
        uniq = {id(c): c for c in cols}
        return list(uniq.values())

    def _farkas_round(self, node, master, sol) -> tuple[str, list[Column]]:
        """``("infeasible" | "columns" | "stuck", columns)`` for an infeasible master."""
        self.stats.farkas_rounds += 1
        y = bd.clip_duals(sol.y, master.sense)
        # Unbounded static columns and block rays must stay satisfied by the ray.
        y = self._repair(node, master, y, farkas=True)
        ray = MasterSolution("infeasible", y=y, mu=sol.mu)
        got = self._pool_columns(node, master, ray, 1e-7)
        if got:
            self.stats.pool_hits += len(got)
            return "columns", got
        for exact in (False, True) if self.cfg.heuristic_pricing else (True,):
            reqs, res, loss = self._price(
                node, master, y, sol.mu, farkas=True, exact=exact, improvement=1e-7
            )
            if self._bound(node, master, y, reqs, res, loss, farkas=True) > 1e-7:
                return "infeasible", []
            new = self._improving(master, ray, self._collect(res), 1e-7)
            if new:
                return "columns", new
        return "stuck", []

    def _solve_node(self, node: Node, *, dive: bool = False, max_rounds: int | None = None):
        """Column and cut generation. Returns ``(status, master, solution)`` with status
        ``"converged"``, ``"pruned"``, ``"infeasible"``, ``"stopped"`` or ``"stuck"``."""
        cfg = self.cfg
        master = self._make_master(node)
        stab = Stabilizer(cfg.stabilization, cfg.smoothing_alpha, cfg.box_width, cfg.box_penalty)
        keys = lambda: [*range(master.m0), *(id(r) for r in master.extra)]  # noqa: E731
        if node.center:
            stab.center = np.array([node.center.get(k, 0.0) for k in keys()])
            stab.best = -math.inf
        rounds = stalled = raises = 0
        cut_rounds = {"robust": 0, "rank1": 0}
        limit = cfg.max_rounds if max_rounds is None else max_rounds
        exact_only = not cfg.heuristic_pricing
        node_bound = node.bound
        sol = MasterSolution("none")

        def finish(status):
            self.stats.master_seconds += master.seconds
            node.bound = max(node.bound, node_bound)
            node.warm = master.warm_start() or node.warm
            node.columns = list(master.columns)
            if stab.center is not None:
                node.center = dict(zip(keys(), stab.center.tolist()))
            return status, master, sol

        def raise_price():
            nonlocal raises
            raises += 1
            price = 10.0**raises * self._artificial_price()
            master.rebuild(artificial=None if raises > 3 else price)

        while True:
            if self.remaining() <= 0:
                return finish("stopped")
            sol = master.solve(max(0.05, self.remaining()))
            if sol.status == "infeasible":
                what, new = self._farkas_round(node, master, sol)
                if what == "infeasible":
                    node_bound = math.inf
                    return finish("infeasible")
                if what == "stuck" or rounds >= limit:
                    return finish("stopped" if self.remaining() <= 0 else "stuck")
                master.add(new)
                rounds += 1
                self.stats.rounds += 1
                continue
            if sol.status != "optimal":
                if sol.status == "unbounded" and master.artificial is not None:
                    raise_price()  # slack cheaper than what a static column earns
                    continue
                if sol.status == "unbounded":
                    self.uncertified = "the master LP is unbounded"
                return finish("stopped" if self.remaining() <= 0 else "stuck")
            if rounds >= limit:
                return finish("stopped")
            slack = sol.artificial > 1e-9
            if master.artificial is not None and not slack and cfg.stabilization == "box_step":
                master.rebuild(artificial=None)  # the box takes over
                continue
            boxed = slack or master.box_active(sol)
            y_out = bd.clip_duals(sol.y, master.sense)
            eps = 1e-7 * max(1.0, abs(sol.value))
            stab.start_round()
            new = []
            improved = closed = False
            while True:  # one round, repeated while the stabilized point mis-prices
                if self.remaining() <= 0:
                    return finish("stopped")
                if stab.mispriced == 0:
                    new = self._pool_columns(node, master, sol, eps)
                    if new:
                        self.stats.pool_hits += len(new)
                        break
                sep = stab.separation_point(y_out)
                if cfg.stabilization == "bundle" and stab.mispriced == 0 and not slack:
                    sep = self._level(master, sol, stab, y_out)
                at_out = sep is y_out
                sep = self._repair(node, master, sep)
                rounds += 1
                self.stats.rounds += 1
                improved = False
                for exact in (True,) if exact_only else (False, True):
                    reqs, res, loss = self._price(
                        node, master, sep, sol.mu, farkas=False, exact=exact, improvement=eps
                    )
                    L = self._bound(node, master, sep, reqs, res, loss, farkas=False)
                    if L == -math.inf:
                        self.stats.no_bound_rounds += 1
                    if L == math.inf:
                        node_bound = math.inf
                        return finish("infeasible")
                    improved |= stab.observe(sep, L)
                    if L > -math.inf:
                        node_bound = max(node_bound, self._round(L))
                    if self._prunable(node_bound) and not dive:
                        return finish("pruned")
                    got = self._collect(res)
                    # The tail of column generation: the master value is within a tenth of
                    # the gap tolerance of the bound, so more columns cannot close more
                    # than branching has to anyway.
                    closed = not boxed and sol.value - node_bound <= 0.1 * cfg.gap_tolerance * max(
                        1.0, abs(sol.value)
                    )
                    if closed:
                        break
                    new = self._improving(master, sol, got, eps)
                    if cfg.stabilization == "bundle":
                        have = {id(p) for p in master.columns}
                        new += [p for p in got if p not in new and id(p) not in have]
                    if new or (L > -math.inf and self._tight(reqs, res)):
                        break
                if closed:
                    new = []
                    break
                if not at_out:
                    stab.adapt(self._subgradient(node, master, sep, reqs, res), y_out)
                if new:
                    break
                if at_out:
                    break
                self.stats.misprices += 1
                stab.misprice(sep)
            if new:
                self._age(master, sol)
                before = len(master.columns)
                master.add(new)
                stalled = stalled + 1 if len(master.columns) == before else 0
                if stalled >= 3:
                    return finish("stuck")
                if (
                    cfg.early_branching_rounds
                    and node.depth > 0
                    and not improved
                    and rounds > cfg.early_branching_rounds
                ):
                    return finish("converged")
                if master.box is not None and rounds % 10 == 0:
                    master.rebuild(box=stab.make_box(master.b.size))
                elif (
                    master.box is None
                    and master.artificial is None
                    and stab.make_box(master.b.size) is not None
                ):
                    master.rebuild(box=stab.make_box(master.b.size))
                continue
            if slack:
                # Rows the present prices do not pay for: raise them, then let Farkas
                # pricing decide whether the node is feasible at all.
                raise_price()
                continue
            if boxed:
                stab.shrink_box()
                stab.center = y_out.copy()
                master.rebuild(box=stab.make_box(master.b.size))
                continue
            # Converged: nothing prices out at the master duals.
            if node.depth == 0 and not dive and self.stats.root_bound_before_cuts is None:
                self.stats.root_bound_before_cuts = node_bound
            if dive:
                return finish("converged")
            most = {"robust": cfg.max_cut_rounds, "rank1": cfg.max_cut_rounds}
            if node.depth == 0:
                most["rank1"] = cfg.max_rank1_rounds
            may = {k for k, used in cut_rounds.items() if used < most[k]}
            rows = self._separate(master, sol, may, root=node.depth == 0)
            if not rows:
                return finish("converged")
            cut_rounds["rank1" if isinstance(rows[0], FeatureRow) else "robust"] += 1
            # Cuts are global: they precede the node's own rows in every later master.
            self.cuts += rows
            stab.add_rows(len(rows))
            master.rebuild(extra=rows)

    def _tight(self, reqs, res) -> bool:
        """Every class was priced to optimality, so an exact pass cannot add anything."""
        for q, r in zip(reqs, res):
            if r.bound is None or not r.points:
                return False
            v = q.value(r.points[0], self.fns.nonlinear_cost(q.block, r.points[0]))
            if v - r.bound > 1e-8 * max(1.0, abs(v)):
                return False
        return True

    def _repair(
        self, node: Node, master: RestrictedMaster, y: np.ndarray, *, farkas: bool = False
    ) -> np.ndarray:
        """``y`` moved off the wrong side of unbounded directions, where the rounding of a
        dual would otherwise cost the whole bound: the static columns, and the rays found
        so far. A ray that is truly attractive is left for pricing to return."""
        mats, S = self._class_matrices(master.extra)
        c = np.zeros(S.shape[1]) if farkas else self.ref.rows.c[self.ref.static_cols]
        if self.ref.static_cols.size:
            y = bd.repair_static(c, S, master.sense, y, node.static_lb, node.static_ub)
        rays = [p for p in self.pool.columns if p.ray and respects(p, *self._box(node, p.cls))]
        if not rays:
            return y
        cost, cabs, cols, mags = [], [], [], []
        for p in rays:
            size = np.abs(p.x)
            cb = np.zeros(p.x.size) if farkas else self.ref.classes[p.cls].block.c
            cost.append(float(cb @ p.x))
            cabs.append(float(np.abs(cb) @ size))
            cols.append(np.asarray(mats[p.cls] @ p.x, dtype=np.float64).ravel())
            mags.append(np.asarray(abs(mats[p.cls]) @ size, dtype=np.float64).ravel())
        A = sp.hstack([S, sp.csc_matrix(np.array(cols).T)], format="csc")
        M = sp.hstack([abs(S), sp.csc_matrix(np.array(mags).T)], format="csc")
        return bd.repair_static(
            np.concatenate([c, cost]),
            A,
            master.sense,
            y,
            np.concatenate([node.static_lb, np.zeros(len(rays))]),
            np.concatenate([node.static_ub, np.full(len(rays), INF)]),
            mag=(np.concatenate([np.abs(c), cabs]), M),
            reach=RAY_REACH,
        )

    def _subgradient(self, node, master, y, reqs, res) -> np.ndarray:
        g = master.b.copy()
        for q, r in zip(reqs, res):
            if r.points:
                p, _ = self.pool.add(q.cls, r.points[0])
                k = self.K[q.cls]
                g[: master.m0] -= k * p.a
                for t, row in enumerate(master.extra):
                    g[master.m0 + t] -= k * row.value(p)
        if self.ref.static_cols.size:
            S = self._class_matrices(master.extra)[1]
            d = self.ref.rows.c[self.ref.static_cols] - S.T @ y
            at = np.where(d > 0, node.static_lb, node.static_ub)
            at = np.where((np.abs(at) >= INF) | (d == 0), 0.0, at)
            g -= S @ at
        return np.asarray(g)

    def _level(self, master, sol, stab: Stabilizer, y_out) -> np.ndarray:
        if stab.center is None or not math.isfinite(stab.best) or sol.value <= stab.best:
            return np.asarray(y_out)
        A, _, c, _, _ = master.data
        nb = master.b.size
        ns = self.ref.static_cols.size
        keep = np.r_[0:ns, ns + master.rows_total : ns + master.rows_total + len(master.columns)]
        cls = np.array([-1] * ns + [-1 if p.ray else p.cls for p in master.columns], dtype=np.int64)
        # A static column with finite bounds is not a constraint of the dual; leave it out.
        ok = np.ones(keep.size, dtype=bool)
        ok[:ns] = (master.static_ub >= INF) & (master.static_lb >= 0)
        got = level_point(
            center=stab.center,
            best=stab.best,
            top=sol.value,
            c0=self.ref.rows.c0,
            b=master.b,
            sense=master.sense,
            K=self.K,
            A=np.asarray(A[:nb][:, keep[ok]].todense()),
            cost=c[keep[ok]],
            cls=cls[ok],
        )
        return y_out if got is None else bd.clip_duals(got, master.sense)

    def _age(self, master: RestrictedMaster, sol: MasterSolution) -> None:
        rc = master.reduced_costs(sol)
        top = 1e-6 * max(1.0, abs(sol.value))
        for p, w, r in zip(master.columns, sol.lam.tolist(), rc.tolist()):
            p.age = p.age + 1 if w <= 0.0 and r > top else 0
        old = sum(p.age > self.cfg.column_age_limit for p in master.columns)
        full = len(master.columns) > self.cfg.max_master_columns
        if full:
            order = np.argsort(rc)
            keep = {id(master.columns[t]) for t in order[: self.cfg.max_master_columns // 2]}
            master.rebuild(keep=lambda p: id(p) in keep)
        elif old > max(100, len(master.columns) // 3):
            master.rebuild(keep=lambda p: p.age <= self.cfg.column_age_limit)

    def _separate(self, master, sol, may: set[str], *, root: bool) -> list:
        """Cuts of the first kind in ``may`` that has a violated one."""
        cfg = self.cfg
        if self.remaining() <= 0:
            return []
        out: list = []
        rec = recover(self.ref, master.columns, sol.lam, sol.static)
        if rec.integral:
            return []
        if cfg.cuts and root and "robust" in may:
            out += self._oracle_cuts(rec)
        if cfg.cuts and root and "robust" in may and not out:
            if self._robust is None:
                self._robust = RobustSeparator(self.ref)
            out += self._robust.separate(rec, cfg.max_cuts_per_round)
            self.stats.robust_cuts += len(out)
        limited = any(hasattr(o, "limit_memory") for o in cfg.oracles) and cfg.rank1_memory
        wanted = cfg.rank1_cuts is True or (cfg.rank1_cuts == "auto" and limited)
        if wanted and "rank1" in may and not out and not self.nonlinear:
            got = separate_rank1(
                self._pack_rows, master.columns, sol.lam, cfg.max_cuts_per_round, self._rank1_seen
            )
            if cfg.rank1_memory:
                got = [self._limit_memory(r, master, sol) for r in got]
            if cfg.rank1_cuts == "auto":
                got = [r for r in got if getattr(r.feature, "memory", None) is not None]
            self.stats.rank1_cuts += len(got)
            out += got
        return out

    def _oracle_cuts(self, rec) -> list[LinearRow]:
        """Violated cuts that custom oracles separate from their own data."""
        out: list[LinearRow] = []
        for o in self.cfg.oracles:
            fn = getattr(o, "separate", None)
            if fn is None:
                continue
            for coef, rhs, name in fn(self.ref, rec.x, self.cfg.max_cuts_per_round):
                row = symmetrize(self.ref, np.asarray(coef, dtype=np.float64), float(rhs), name)
                if float(coef @ rec.x) > row.rhs + MIN_VIOLATION:
                    out.append(row)
        self.stats.oracle_cuts += len(out)
        return out

    def _limit_memory(self, row: FeatureRow, master, sol) -> FeatureRow:
        for o in self.cfg.oracles:
            fn = getattr(o, "limit_memory", None)
            if fn is not None:
                cut = fn(row.feature, [p for p, w in zip(master.columns, sol.lam) if w > 1e-7])
                if cut is not None:
                    return FeatureRow(cut, row.sense, row.rhs, row.name)
        return row

    # ── incumbents ────────────────────────────────────────────

    def try_point(self, x: np.ndarray, source: str) -> bool:
        """Verify ``x`` on the declared model; keep it when it improves the incumbent."""
        from discopt._affine_evaluator import post_solve_evaluator
        from discopt.validation.feasibility import verify_point

        rows = self.ref.rows
        x = np.where(rows.integer, np.round(x), x)
        x = np.clip(x, rows.lb, rows.ub)
        if not np.all(np.isfinite(x)):
            return False
        # The linear part of the objective is cheap; skip points that cannot improve.
        if rows.linear and float(rows.c @ x) + rows.c0 >= self.upper - 1e-9:
            return False
        if self._evaluator is None:
            self._evaluator = post_solve_evaluator(rows.model)
        ver = verify_point(rows.model, x, with_objective=True, evaluator=self._evaluator)
        if not ver.ok or ver.objective is None:
            return False
        val = float(ver.objective) if rows.minimize else -float(ver.objective)
        if val < self.upper - 1e-12 * max(1.0, abs(val)):
            self.upper, self.incumbent = val, x
            self.stats.incumbents[source] = self.stats.incumbents.get(source, 0) + 1
            logger.info("Dantzig-Wolfe incumbent %.10g (%s)", val, source)
            return True
        return False

    # ── branching ─────────────────────────────────────────────

    def _child(self, node: Node, r: Restriction, tag: tuple) -> Node | None:
        box, slb, sub = dict(node.box), node.static_lb, node.static_ub
        if r.box is not None:
            g, j, lo, hi = r.box
            lb, ub = self._box(node, g)
            lb, ub = lb.copy(), ub.copy()
            lb[j], ub[j] = max(lb[j], lo), min(ub[j], hi)
            if lb[j] > ub[j]:
                return None
            box[g] = (lb, ub)
        if r.static is not None:
            j, lo, hi = r.static
            slb, sub = slb.copy(), sub.copy()
            slb[j], sub[j] = max(slb[j], lo), min(sub[j], hi)
            if slb[j] > sub[j]:
                return None
        return Node(
            bound=node.bound,
            depth=node.depth + 1,
            box=box,
            static_lb=slb,
            static_ub=sub,
            pairs=node.pairs + ((r.pair,) if r.pair else ()),
            rows=node.rows + ((r.row,) if r.row else ()),
            columns=node.columns,
            warm=node.warm,
            center=node.center,
            branch=tag,
            text=r.text,
        )

    def _estimate(self, key: tuple, side: str, dist: float) -> tuple[float, int]:
        s = self.pseudo.get((key, side))
        if s is None or s[1] == 0:
            return 0.0, 0
        return s[0] / s[1] * dist, int(s[1])

    def _record(self, tag: tuple | None, value: float) -> None:
        if tag is None or not math.isfinite(value):
            return
        key, side, dist, parent = tag
        if dist > 1e-9:
            s = self.pseudo.setdefault((key, side), [0.0, 0.0])
            s[0] += max(0.0, value - parent) / dist
            s[1] += 1

    def _choose(self, node: Node, sol: MasterSolution, cands: list[Candidate]) -> Candidate:
        """Reliability branching on the restricted master LP."""

        def base(c: Candidate) -> tuple:
            d, _ = self._estimate(c.key, "down", c.frac)
            u, _ = self._estimate(c.key, "up", 1.0 - c.frac)
            return (max(d, 1e-6) * max(u, 1e-6), c.priority, min(c.frac, 1.0 - c.frac))

        cands = sorted(cands, key=base, reverse=True)
        k = self.cfg.strong_branching
        if k <= 0 or len(cands) == 1:
            return cands[0]
        best, best_score = cands[0], -1.0
        for c in cands[:k]:
            gains = []
            for side, r, dist in (("down", c.down, c.frac), ("up", c.up, 1.0 - c.frac)):
                est, n = self._estimate(c.key, side, dist)
                if n >= 4 or self.remaining() <= 0:
                    gains.append(est)
                    continue
                child = self._child(node, r, (c.key, side, dist, sol.value))
                if child is None:
                    gains.append(1e6 * max(1.0, abs(sol.value)))
                    continue
                m = self._make_master(child)
                got = m.solve(max(0.05, min(self.remaining(), 10.0)))
                self.stats.master_seconds += m.seconds
                # The restricted master overestimates the child's value; infeasible here
                # only means that no present column fits.
                gains.append(
                    max(0.0, got.value - sol.value)
                    if got.status == "optimal"
                    else 0.1 * max(1.0, abs(sol.value))
                )
            score = max(gains[0], 1e-6) * max(gains[1], 1e-6)
            if score > best_score * (1 + 1e-9):
                best, best_score = c, score
        return best

    def _block_ok(self, g: int, point) -> bool:
        """Whether the averaged point of a nonlinear class is a point of its block that
        costs what the master charges for it."""
        blk = self.ref.classes[g].block
        if blk.linear:
            return True
        x = point.mean if point.members is None else point.members[0]
        if not self.fns.feasible(blk, x):
            return False
        paid = sum(w * p.cost for q in point.groups for w, p in q[2])
        total = sum(w for q in point.groups for w, _ in q[2]) or 1.0
        cost = self._column_cost(g, x)
        return bool(cost <= paid / total + 1e-6 * max(1.0, abs(cost)))

    def _branch(self, node: Node, master, sol) -> list[Node] | None:
        """Children of a converged node; ``None`` when there is nothing to branch on."""
        rec = recover(self.ref, master.columns, sol.lam, sol.static)
        cands = candidates(
            self.ref, rec, self.rule, self.rf_rows, lambda g: self._box(node, g), self._block_ok
        )
        if not cands:
            return None
        c = self._choose(node, sol, cands)
        self.stats.branchings[c.kind] = self.stats.branchings.get(c.kind, 0) + 1
        out = []
        for side, r, dist in (("down", c.down, c.frac), ("up", c.up, 1.0 - c.frac)):
            child = self._child(node, r, (c.key, side, dist, sol.value))
            if child is not None:
                out.append(child)
        # The rounding side first: it is the one plunging follows.
        if c.frac >= 0.5:
            out.reverse()
        return out

    # ── the tree ──────────────────────────────────────────────

    def run(self) -> SolveResult:
        """Solve and report."""
        from discopt.decomposition.dantzig_wolfe.enumeration import Enumeration
        from discopt.decomposition.dantzig_wolfe.heuristics import Heuristics

        cfg, ref = self.cfg, self.ref
        heur = self.heuristics = Heuristics(self)
        listing = Enumeration(self)
        s = ref.static_cols
        root = Node(-math.inf, 0, {}, ref.rows.lb[s].copy(), ref.rows.ub[s].copy())
        counter = itertools.count()
        heap: list[tuple[float, int, Node]] = [(root.bound, next(counter), root)]
        plunge: list[Node] = []
        lost = math.inf  # bound of nodes given up without a proof
        status = ""
        since = 0
        while heap or plunge:
            if self.remaining() <= 0:
                status = "time_limit"
                break
            if self.stats.nodes >= cfg.max_nodes:
                status = "node_limit"
                break
            if plunge and cfg.node_selection != "best_bound":
                node = plunge.pop()
            else:
                for n in plunge:
                    heapq.heappush(heap, (n.bound, next(counter), n))
                plunge.clear()
                node = heapq.heappop(heap)[2]
            if self._prunable(node.bound):
                self.closed = min(self.closed, node.bound)
                continue
            self.stats.nodes += 1
            st, master, sol = self._solve_node(node)
            if node.depth == 0:
                self.stats.root_rounds = self.stats.rounds
                self.root_bound = math.inf if st == "infeasible" else node.bound
                self.stats.root_bound = node.bound if math.isfinite(node.bound) else None
                self.stats.root_seconds = time.monotonic() - self.t0
            if st == "converged":
                self._record(node.branch, sol.value)
            logger.debug(
                "node %d depth %d %s: %s bound %.10g upper %.10g",
                self.stats.nodes,
                node.depth,
                node.text,
                st,
                node.bound,
                self.upper,
            )
            if st == "infeasible":
                continue
            if st == "pruned":
                self.closed = min(self.closed, node.bound)
                continue
            if st == "stopped" and self.remaining() <= 0:
                heapq.heappush(heap, (node.bound, next(counter), node))
                status = "time_limit"
                break
            if st == "stuck":
                logger.warning(
                    "Dantzig-Wolfe node %s left open: column generation could not continue",
                    node.text,
                )
                lost = min(lost, node.bound)
                continue
            since += 1
            if node.depth == 0:
                listing.at_root(node, master, sol)
            if not self._prunable(node.bound):
                heur.at_node(node, master, sol, root=node.depth == 0)
            if self._prunable(node.bound):
                self.closed = min(self.closed, node.bound)
                continue
            if self.remaining() <= 0:
                heapq.heappush(heap, (node.bound, next(counter), node))
                status = "time_limit"
                break
            listing.at_node(node, master, sol)
            if cfg.probing and not self._prunable(node.bound):
                self.stats.fixings += fix_binaries(self, node, master, sol)
            if node.depth == 0 and not self._prunable(node.bound):
                hand_over(self, node)
            if self._prunable(node.bound):
                self.closed = min(self.closed, node.bound)
                continue
            kids = self._branch(node, master, sol)
            if kids is None:
                # The master point is integral. It was tried as an incumbent; a remaining
                # difference is between the master's and the model's tolerances.
                lost = min(lost, node.bound)
                continue
            if cfg.node_selection == "best_bound":
                for k in kids:
                    heapq.heappush(heap, (k.bound, next(counter), k))
            else:
                if cfg.node_selection == "hybrid" and kids:
                    plunge.append(kids[0])
                    for k in kids[1:]:
                        heapq.heappush(heap, (k.bound, next(counter), k))
                else:
                    plunge += list(reversed(kids))
        open_bound = min(
            [n.bound for _, _, n in heap] + [n.bound for n in plunge], default=math.inf
        )
        return self._result(status, min(open_bound, lost, self.closed), lost)

    def _result(self, status: str, lower: float, lost: float) -> SolveResult:
        from discopt.solvers._gap import reported_gap

        st = self.stats
        st.columns = len(self.pool.columns)
        st.duplicates = self.pool.duplicates
        st.pricing_calls = dict(self.pricer.calls)
        have = self.incumbent is not None
        # Deeper nodes may lie above the incumbent; the root holds every point, so there
        # it is a contradiction. One of the two is wrong and neither certifies the other.
        refuted = have and bound_crosses(self.upper, self.root_bound, self.cfg.gap_tolerance)
        if refuted:
            lower = -math.inf
            self.uncertified = "a feasible point lies below the root bound"
            logger.error(
                "Dantzig-Wolfe root bound %.12g is above the value %.12g of a feasible "
                "point; nothing is certified",
                self.root_bound,
                self.upper,
            )
        lower = min(lower, self.upper)
        certified = False
        if not have and lower == math.inf:
            status, certified = "infeasible", True
        elif have and self._prunable(lower):
            status, certified = "optimal", True
        elif not status:
            status = "feasible" if have else "unknown"
        elif have:
            status = "feasible"
        sign = 1.0 if self.ref.rows.minimize else -1.0
        obj = sign * self.upper if have else None
        bound = sign * lower if math.isfinite(lower) else None
        rows = self.ref.rows
        stats = dict(vars(st))
        if self.uncertified:
            stats["uncertified"] = self.uncertified
        for k in ("root_bound", "root_bound_before_cuts"):
            v = stats[k]
            stats[k] = sign * v if v is not None and math.isfinite(v) else None
        return SolveResult(
            status=status,
            objective=obj,
            bound=bound,
            gap=reported_gap(obj, bound, abs_tol=self.cfg.abs_gap_tolerance),
            x=solution_dict(rows.model, self.incumbent) if self.incumbent is not None else None,
            wall_time=time.monotonic() - self.t0,
            node_count=st.nodes,
            root_bound=stats["root_bound"],
            gap_certified=certified,
            solver_stats={"dantzig_wolfe": stats},
        )


def _oracle_fits(ref: Reformulation, oracles) -> bool:
    """Whether a custom oracle can price some block class at the root."""
    for g, cls in enumerate(ref.classes):
        blk = cls.block
        d = np.where(np.diff(blk.coupling.tocsc().indptr) > 0, 1.0, 0.0)
        req = PricingRequest(g, blk, ref.rows, d, blk.lb, blk.ub, math.inf)
        if any(o.supports(req) for o in oracles):
            return True
    return False


def solve_dantzig_wolfe(
    model: Model,
    *,
    structure: Any = None,
    config: DantzigWolfeConfig | dict | None = None,
    **options: Any,
) -> SolveResult:
    """Solve ``model`` by Dantzig-Wolfe reformulation and branch-price-and-cut.

    Parameters
    ----------
    model : Model
        Linear coupling rows; blocks may be mixed-integer linear or nonlinear.
    structure : DecompositionStructure or DWStructure, optional
        The coupling rows. Without it: ``config.dec_file``, ``model.mark_coupling``
        annotations, then the detectors of
        :mod:`~discopt.decomposition.dantzig_wolfe.detect`.
    config : DantzigWolfeConfig or dict, optional
        Options; keyword ``options`` are its fields and are overridden by it.

    Returns
    -------
    SolveResult
        ``bound`` is a safe Lagrangian bound over all open nodes. ``gap_certified`` is
        ``True`` when it meets the incumbent, or when a Farkas bound proves the model
        infeasible. Counters are in ``solver_stats["dantzig_wolfe"]``.
    """
    t0 = time.monotonic()
    cfg = DantzigWolfeConfig.from_options(config, **options)
    deadline = t0 + cfg.time_limit
    try:
        rows = read_rows(model)
        dw = resolve_coupling(
            rows,
            structure=structure,
            dec_file=cfg.dec_file,
            deadline=deadline,
        )
        ref = build_reformulation(rows, dw.coupling_rows, aggregate=cfg.aggregate_identical)
        if cfg.oracles and dw.detected and not _oracle_fits(ref, cfg.oracles):
            # A custom oracle knows its blocks: prefer a structure it can price.
            for other in detect_dw_structures(
                rows, partitioning=False, effort=0.2, deadline=deadline
            ):
                alt = build_reformulation(
                    rows, other.coupling_rows, aggregate=cfg.aggregate_identical
                )
                if _oracle_fits(alt, cfg.oracles):
                    dw, ref = other, alt
                    break
            else:
                logger.warning(
                    "no detected structure has blocks the custom pricing oracle(s) support; "
                    "mark the coupling rows with model.mark_coupling(...)"
                )
    except InfeasibleRow as err:
        logger.info("infeasible: constant row %s", err)
        return SolveResult(
            status="infeasible",
            wall_time=time.monotonic() - t0,
            gap_certified=True,
            algorithm_route="dantzig_wolfe",
        )
    if np.any(rows.lb > rows.ub):
        return SolveResult(
            status="infeasible",
            wall_time=time.monotonic() - t0,
            gap_certified=True,
            algorithm_route="dantzig_wolfe",
        )
    logger.info("%s", ref.summary())
    bpc = BranchPriceAndCut(ref, cfg, detector=dw.detector)
    bpc.t0 = t0
    res = bpc.run()
    res.algorithm_route = (
        "dantzig_wolfe: discopt branch-price-and-cut; pricing by "
        f"{', '.join(sorted(bpc.pricer.calls)) or 'none'}"
    )
    return res


__all__ = [
    "BranchPriceAndCut",
    "DantzigWolfeStats",
    "Node",
    "objective_step",
    "solve_dantzig_wolfe",
]
