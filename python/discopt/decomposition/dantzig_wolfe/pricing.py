"""Pricing oracles: minimize a reduced cost over one block.

An oracle is asked for ``min { d x + f(x) - sum_r sigma_r phi_r(x) : x in X_g }`` under
the branching restrictions of a node, and answers with points and a *dual bound* on that
minimum. Points become columns, the dual bound enters the safe Lagrangian bound, and the
two are independent: a time-limited solve may return good points and a weak bound, or no
bound at all, in which case the round produces no Lagrangian bound.

Built in, tried in this order after the user's own oracles:

- :class:`KnapsackOracle`: integer knapsack blocks (with or without a setup binary) by
  dynamic programming.
- :class:`BranchedKnapsackOracle`: the same blocks under Ryan-Foster pairs and rank-1 cuts.
- :class:`~discopt.decomposition.dantzig_wolfe.lotsizing.LotSizingOracle`: single-item lot
  sizing.
- :class:`MILPOracle`: any linear block, on the in-house MILP engine or HiGHS.
- :class:`MINLPOracle`: a block with nonlinear rows or objective terms, solved to global
  optimality by the spatial branch and bound (:meth:`discopt.Model.solve`).

A route-generation oracle for vehicle-routing blocks is in
:mod:`~discopt.decomposition.dantzig_wolfe.routing`.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np
import scipy.sparse as sp

from discopt.decomposition.dantzig_wolfe.columns import Column, ComponentBounds, RankOneCut
from discopt.decomposition.dantzig_wolfe.problem import INF, Block, RowModel
from discopt.solvers import SolveStatus

logger = logging.getLogger(__name__)

#: Relative violation of its block a returned point may have.
POINT_TOL = 1e-6


class PricingContradiction(RuntimeError):
    """A pricing oracle claimed a bound above the value of a point of the same block."""


@dataclass
class PricingRequest:
    """One pricing problem. ``d`` already contains the coupling duals; the convexity dual
    is not part of it, so a column improves when its value is below ``cutoff``."""

    cls: int
    block: Block
    rows: RowModel
    d: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    cutoff: float
    #: Ryan-Foster pairs ``(i, j, together)`` of coupling rows.
    pairs: tuple[tuple[int, int, bool], ...] = ()
    #: Column-dependent master rows and their duals.
    features: tuple[tuple[ComponentBounds | RankOneCut, float], ...] = ()
    #: Phase one: the block's nonlinear cost is left out (``d`` is ``-A' ray``).
    farkas: bool = False
    exact: bool = True
    gap: float = 1e-9
    time_limit: float = math.inf
    #: The least improvement that counts. An exact oracle may stop with a bound below its
    #: best point only when that point is below ``cutoff - improvement``; otherwise the
    #: caller gets neither a useful column nor a tight bound and cannot continue.
    improvement: float = 0.0
    max_columns: int = 5

    def value(self, x: np.ndarray, nl_cost: float = 0.0) -> float:
        """Objective of this pricing problem at a block point."""
        v = float(self.d @ x) + (0.0 if self.farkas else nl_cost)
        if self.features:
            col = Column(self.cls, x, 0.0, np.asarray(self.block.coupling @ x).ravel())
            v -= sum(s * f.value(col) for f, s in self.features)
        return v

    def admits(self, x: np.ndarray, tol: float = POINT_TOL) -> bool:
        """Whether ``x`` satisfies the linear block rows and the node's restrictions."""
        if self.block.linear_violation(x) > tol:
            return False
        scale = tol * np.maximum(1.0, np.abs(x))
        if np.any(x < self.lb - scale) or np.any(x > self.ub + scale):
            return False
        if self.pairs:
            a = np.asarray(self.block.coupling @ x).ravel()
            for i, j, together in self.pairs:
                if together and abs(a[i] - a[j]) > 0.5:
                    return False
                if not together and a[i] + a[j] > 1.5:
                    return False
        return True


@dataclass
class PricingResult:
    """``bound``: a lower bound on the pricing minimum (``None``: none proven, ``inf``: the
    block is empty). ``ray``: a direction of the block with negative cost."""

    points: list[np.ndarray] = field(default_factory=list)
    bound: float | None = None
    status: str = "ok"
    ray: np.ndarray | None = None
    oracle: str = ""

    @property
    def empty(self) -> bool:
        """The block (with the node's restrictions) has no point."""
        return self.bound is not None and self.bound == math.inf


@runtime_checkable
class PricingOracle(Protocol):
    """What a custom oracle implements.

    ``supports`` says whether this oracle handles the request, including its ``pairs``
    and ``features``; a request no oracle supports goes on to the built-in ones.
    ``solve`` returns points in the block's local columns (``request.block.cols`` maps
    them to the model's flat columns). ``bound`` must be a true lower bound on
    :meth:`PricingRequest.value` over the block, or ``None``. Every point is checked
    against the block and priced again before use; a bound above the value of a known
    point raises :class:`PricingContradiction`.

    An oracle may also have ``separate(ref, x, limit)``, returning cuts as
    ``(coef, rhs, name)``: inequalities ``coef @ x <= rhs`` over the model's flat columns
    that every feasible point satisfies and the fractional point ``x`` violates. They
    become coupling rows of the master, so they change pricing only in its costs. Like
    the bound, their validity is the oracle's responsibility.

    ``probe(request)``, also optional, returns for some binaries ``j`` of the block lower
    bounds of the pricing problem with ``x_j = 0`` and with ``x_j = 1``: ``{j: (z0, z1)}``.

    ``enumerate(request, limit, most)``, also optional, returns points of the block such
    that every point of value at most ``limit`` has one with the same coupling
    coefficients, cost and column rows among them; ``None`` when there are more than ``most``.
    """

    name: str

    def supports(self, request: PricingRequest) -> bool:
        """Whether :meth:`solve` can handle ``request``."""
        ...

    def solve(self, request: PricingRequest) -> PricingResult:
        """Price the block."""
        ...


# ── knapsack ──────────────────────────────────────────────────


@dataclass
class _Knapsack:
    weights: np.ndarray  # integer, zero for the setup column
    capacity: float
    setup: int  # local column of the setup variable or -1
    setup_cap: float  # capacity the setup adds; negative when it uses some itself
    linked: np.ndarray  # x_j <= ub_j * setup


def _integer_scale(vals: np.ndarray) -> int | None:
    for s in (1, 10, 100, 1000, 10000):
        if np.all(
            np.abs(vals * s - np.round(vals * s)) <= 1e-9 * np.maximum(1.0, np.abs(vals * s))
        ):
            return s
    return None


def knapsack_form(blk: Block) -> _Knapsack | None:
    """Read ``blk`` as ``w x <= C + D y`` with nonnegative bounded integers, or ``None``.

    ``D`` is negative when the setup itself takes up capacity.
    Extra rows ``x_j <= u_j y`` are accepted when ``u_j`` is at least the bound of
    ``x_j``: they only say that nothing is packed without the setup.
    """
    if not blk.linear or not np.all(blk.integer) or np.any(blk.lb < 0) or np.any(blk.ub >= INF):
        return None
    main, links = None, []
    for i in range(blk.b.size):
        s, e = blk.A.indptr[i], blk.A.indptr[i + 1]
        cols, vals, rhs, sense = blk.A.indices[s:e], blk.A.data[s:e], blk.b[i], blk.sense[i]
        if sense == "==":
            return None
        if sense == ">=":
            vals, rhs = -vals, -rhs
        if cols.size == 2 and rhs == 0.0 and np.sum(vals > 0) == 1 and blk.b.size > 1:
            p, q = (0, 1) if vals[0] > 0 else (1, 0)
            if vals[q] < 0 and -vals[q] >= vals[p] * blk.ub[cols[p]] and blk.ub[cols[q]] == 1:
                links.append((int(cols[p]), int(cols[q])))
                continue
        if main is not None:
            return None
        main = (cols, vals, float(rhs))
    if main is None:
        return None
    cols, vals, rhs = main
    neg = np.flatnonzero(vals < 0)
    setup, setup_cap = -1, 0.0
    if neg.size > 1:
        return None
    if neg.size == 1:
        setup = int(cols[neg[0]])
        if blk.ub[setup] > 1 or blk.lb[setup] < 0:
            return None
    linked = np.zeros(blk.n, dtype=bool)
    for x, y in links:
        if setup < 0:
            setup = y
        if y != setup or x == setup:
            return None
        linked[x] = True
    w = np.zeros(blk.n)
    w[cols] = vals
    if setup >= 0:
        # Also when only the link rows named the setup: its own weight is then positive.
        setup_cap, w[setup] = -float(w[setup]), 0.0
    scale = _integer_scale(np.concatenate([w, [rhs, setup_cap]]))
    if scale is None:
        return None
    return _Knapsack(
        np.round(w * scale).astype(np.int64),
        float(np.round(rhs * scale)),
        setup,
        float(np.round(setup_cap * scale)),
        linked,
    )


class KnapsackOracle:
    """Dynamic programming over the capacity. Exact, and fast up to ``max_work`` cells."""

    name = "knapsack"

    def __init__(self, max_work: float = 5e7) -> None:
        self.max_work = max_work
        self._forms: dict[int, tuple[Block, _Knapsack | None]] = {}

    def _form(self, blk: Block) -> _Knapsack | None:
        hit = self._forms.get(id(blk))
        if hit is None or hit[0] is not blk:
            hit = (blk, knapsack_form(blk))
            self._forms[id(blk)] = hit
        return hit[1]

    def supports(self, request: PricingRequest) -> bool:
        """Knapsack blocks without pair or column-dependent restrictions."""
        if request.pairs or request.features:
            return False
        f = self._form(request.block)
        if f is None:
            return False
        items = float(np.sum(np.ceil(np.log2(np.maximum(1.0, request.ub - request.lb) + 1))))
        return max(1.0, f.capacity + max(0.0, f.setup_cap)) * items <= self.max_work

    def solve(self, request: PricingRequest) -> PricingResult:
        """The best point, then points that avoid the items of the previous ones."""
        f = self._form(request.block)
        assert f is not None
        best, points = math.inf, []
        settings = [None] if f.setup < 0 else [0.0, 1.0]
        for y in settings:
            if y is not None and not request.lb[f.setup] <= y <= request.ub[f.setup]:
                continue
            banned = np.zeros(request.block.n, dtype=bool)
            for t in range(max(1, request.max_columns)):
                x = self._pack(f, request, y, banned)
                if x is None:
                    break
                v = float(request.d @ x)
                if t == 0:
                    best = min(best, v)
                elif v >= request.cutoff - 1e-9:
                    break
                points.append((v, t, x))
                used = (x > request.lb) & (f.weights > 0)
                if not used.any():
                    break
                banned |= used
        if best == math.inf:
            return PricingResult([], math.inf, oracle=self.name)
        points.sort(key=lambda p: (p[0], p[1]))
        # The DP adds at most one rounded cost per item taken.
        n = request.block.n
        top = np.maximum(np.abs(request.lb), np.abs(request.ub))
        loss = 4.0 * (n + 2) * 2.0**-53 * float(np.abs(request.d) @ top)
        return PricingResult(
            [p[2] for p in points[: request.max_columns]], best - loss, oracle=self.name
        )

    @staticmethod
    def _pack(f: _Knapsack, req: PricingRequest, y: float | None, banned) -> np.ndarray | None:
        lb, ub = req.lb.copy(), req.ub.copy()
        cap = f.capacity
        if y is not None:
            lb[f.setup] = ub[f.setup] = y
            cap += f.setup_cap * y
            if y == 0.0:
                ub[f.linked] = 0.0
        if np.any(lb > ub):
            return None
        cap -= float(f.weights @ lb)
        if cap < 0:
            return None
        cap = int(cap)
        x = lb.copy()
        items = []
        for j in np.flatnonzero((req.d < 0) & (ub > lb) & ~banned).tolist():
            room = int(ub[j] - lb[j])
            w = int(f.weights[j])
            if w == 0:
                x[j] = ub[j]
                continue
            room = min(room, cap // w)
            k = 1
            while room > 0:  # binary splitting: 1, 2, 4, ... copies as single items
                q = min(k, room)
                items.append((j, q, w * q, -float(req.d[j]) * q))
                room -= q
                k *= 2
        if not items or cap == 0:
            return x
        val = np.zeros(cap + 1)
        take = np.zeros((len(items), cap + 1), dtype=bool)
        for t, (_, _, w, p) in enumerate(items):
            cand = val[:-w] + p
            better = cand > val[w:]
            take[t, w:] = better
            val[w:] = np.where(better, cand, val[w:])
        c = cap
        for t in range(len(items) - 1, -1, -1):
            if take[t, c]:
                j, q, w, _ = items[t]
                x[j] += q
                c -= w
        return x


class BranchedKnapsackOracle:
    """Knapsack blocks under Ryan-Foster pairs and rank-1 cuts, by labelling in Rust.

    Both speak about coupling rows, so each row they name must meet the block in at most
    one column, a binary one with coefficient 1. Items that belong together are merged.
    A request beyond the label limit is handed to ``fallback``.
    """

    name = "branched_knapsack"

    def __init__(self, forms: KnapsackOracle, fallback: Any) -> None:
        self._forms, self.fallback = forms, fallback
        self._columns: dict[int, tuple[Block, np.ndarray]] = {}

    def _row_columns(self, blk: Block) -> np.ndarray:
        """Per coupling row: the block column it meets, -1 for none, -2 for no single one."""
        hit = self._columns.get(id(blk))
        if hit is None or hit[0] is not blk:
            C = blk.coupling.tocsr()
            out = np.full(C.shape[0], -1, dtype=np.int64)
            for i in range(C.shape[0]):
                a, e = C.indptr[i], C.indptr[i + 1]
                cols, vals = C.indices[a:e][C.data[a:e] != 0], C.data[a:e][C.data[a:e] != 0]
                if cols.size == 1 and vals[0] == 1.0 and blk.lb[cols[0]] >= 0:
                    out[i] = cols[0] if blk.ub[cols[0]] <= 1 else -2
                elif cols.size:
                    out[i] = -2
            hit = (blk, out)
            self._columns[id(blk)] = hit
        return hit[1]

    def supports(self, request: PricingRequest) -> bool:
        """Pairs and rank-1 cuts over rows that name single items."""
        f = self._forms._form(request.block)
        if f is None or not (request.pairs or request.features):
            return False
        named = [i for p in request.pairs for i in p[:2]]
        for c, s in request.features:
            if not isinstance(c, RankOneCut) or c.path_value is not None or s > 0.0:
                return False
            named += c.rows
        at = self._row_columns(request.block)[named]
        return bool(np.all(at >= -1) and (f.setup < 0 or np.all(at != f.setup)))

    def solve(self, request: PricingRequest) -> PricingResult:
        """The cheapest packings with and without the setup."""
        f = self._forms._form(request.block)
        assert f is not None
        found: list[tuple[float, np.ndarray]] = []
        for y in (None,) if f.setup < 0 else (0.0, 1.0):
            if y is not None and not request.lb[f.setup] <= y <= request.ub[f.setup]:
                continue
            got = self._pack(f, request, y)
            if got is None:
                res: PricingResult = self.fallback.solve(request)
                return res
            found += got
        if not found:
            return PricingResult([], math.inf, oracle=self.name)
        found = sorted(((request.value(x), x) for _, x in found), key=lambda q: q[0])
        # As in KnapsackOracle, plus one rounded penalty per cut and the pruning slack.
        n = request.block.n
        top = np.maximum(np.abs(request.lb), np.abs(request.ub))
        size = float(np.abs(request.d) @ top)
        size += sum(abs(s) * sum(c.num) for c, s in request.features if isinstance(c, RankOneCut))
        loss = 4.0 * (n + len(request.features) + 2) * 2.0**-53 * size + 2e-12 * (1.0 + size)
        points = [x for _, x in found[: max(1, request.max_columns)]]
        return PricingResult(points, found[0][0] - loss, oracle=self.name)

    def _pack(self, f: _Knapsack, req: PricingRequest, y: float | None):
        """``(cost, point)`` pairs, the first one optimal; ``None`` at a limit."""
        from discopt._rust import price_knapsack_py

        lb, ub = req.lb.copy(), req.ub.copy()
        cap = f.capacity
        if y is not None:
            lb[f.setup] = ub[f.setup] = y
            cap += f.setup_cap * y
            if y == 0.0:
                ub[f.linked] = 0.0
        at = self._row_columns(req.block)
        # Merge items that belong together.
        root = np.arange(req.block.n)

        def find(j: int) -> int:
            while root[j] != j:
                j = int(root[j])
            return j

        for i, j, together in req.pairs:
            a, b = int(at[i]), int(at[j])
            if together and a >= 0 and b >= 0:
                root[find(a)] = find(b)
            elif together and max(a, b) >= 0:
                ub[max(a, b)] = 0.0  # its partner is not in this block
        group = np.array([find(j) for j in range(req.block.n)])
        apart = []
        for i, j, together in req.pairs:
            a, b = int(at[i]), int(at[j])
            if not together and a >= 0 and b >= 0:
                if group[a] == group[b]:
                    ub[a] = 0.0
                else:
                    apart.append((int(group[a]), int(group[b])))
        for j in np.flatnonzero(group != np.arange(req.block.n)).tolist():
            g = group[j]
            lb[g], ub[g] = max(lb[g], lb[j]), min(ub[g], ub[j])
        lb, ub = lb[group], ub[group]
        if np.any(lb > ub):
            return []

        # One 0-1 item per group, or per binary digit of an integer column.
        items: list[tuple[int, float, bool, list[int], float]] = []
        first: dict[int, int] = {}
        base = np.zeros(req.block.n)
        for g in np.unique(group).tolist():
            cols = np.flatnonzero(group == g)
            w, c = int(f.weights[cols].sum()), float(req.d[cols].sum())
            if ub[g] <= 0.0:
                continue
            if g == f.setup:
                base[g] = 1.0
                continue
            if ub[g] == 1.0:
                first[g] = len(items)
                items.append((w, c, lb[g] >= 1.0, cols.tolist(), 1.0))
                continue
            base[g] = lb[g]
            cap -= w * float(lb[g])
            room, k = int(ub[g] - lb[g]), 1
            if w > 0:
                room = min(room, max(0, int(cap)) // w)
            while room > 0:
                q = min(k, room)
                items.append((w * q, c * q, False, [g], float(q)))
                room -= q
                k *= 2
        if cap < 0:
            return []
        cuts = []
        for cut, s in req.features:
            assert isinstance(cut, RankOneCut)
            mult: dict[int, int] = {}
            for i, a in zip(cut.rows, cut.num):
                j = int(at[i])
                if j >= 0 and int(group[j]) in first:
                    t = first[int(group[j])]
                    mult[t] = mult.get(t, 0) + int(a)
            if sum(mult.values()) >= cut.den:
                cuts.append((sorted(mult.items()), cut.den, -s))
        got = price_knapsack_py(
            [q[0] for q in items],
            [q[1] for q in items],
            [q[2] for q in items],
            int(cap),
            [(first[a], first[b]) for a, b in apart if a in first and b in first],
            cuts,
            max(1, req.max_columns),
        )
        if got is None:
            return None
        out = []
        for v, chosen in got:
            x = base.copy()
            for t in chosen:
                x[items[t][3]] += items[t][4]
            out.append((v, x))
        return out


# ── linear blocks ─────────────────────────────────────────────


def _finds_columns_on_highs(name: str) -> bool:
    """Whether the option (``auto``: the decomposition master selector) names HiGHS."""
    from discopt.solvers import lp_backend

    if name == "auto":
        return lp_backend.get_decomposition_master_solver()[1] == "HiGHS"
    return name == "highs"


#: Allowance for the Rust engine's bound, relative to ``sum |d_j x_j|`` at its best point.
#: Every node it prunes is pruned on a Neumaier-Shcherbina bound, but once the tree is
#: empty it reports the value of its incumbent, whose own node was closed on an LP optimal
#: within the simplex tolerances. That last step is not a proof. Measured on 8175 random
#: 5-column MILPs (costs to 1e9, coefficients to 1e5) against the optimum in rationals:
#: at most 4.6e-10 above it, relative to ``max(1, |optimum|)``.
MILP_BOUND_SLACK = 1e-9


class MILPOracle:
    """A linear block as a MILP, with the branching restrictions as extra rows.

    Bounds, and "this block is empty", come from the Rust engine only. HiGHS's
    ``mip_dual_bound`` and ``infeasible`` are floating-point results without a proof (the
    ``min`` of two HiGHS configurations, :mod:`discopt.solvers.milp_highs`), so HiGHS only
    ever contributes columns.
    """

    name = "milp"

    def __init__(self, engine: str = "auto") -> None:
        self.engine = engine

    def supports(self, request: PricingRequest) -> bool:
        """Every linear block; component bounds need bounded integer columns."""
        return request.block.linear and features_encodable(request)

    def solve(self, request: PricingRequest) -> PricingResult:
        """Solve. HiGHS, when chosen, answers the heuristic rounds. An exact solve that
        fails on the Rust engine asks HiGHS, when installed, for columns without a bound."""
        from discopt._optional_highs import highs_available

        if not request.exact and _finds_columns_on_highs(self.engine):
            return self._solve(request, highs=True)
        res = self._solve(request, highs=False)
        bad = res.status == "error" or (request.exact and res.bound is None and res.ray is None)
        if bad and self.engine == "auto" and request.exact and highs_available():
            logger.debug("pricing class %d: columns from HiGHS (%s)", request.cls, res.status)
            res.points += self._solve(request, highs=True).points
        return res

    def _solve(self, req: PricingRequest, *, highs: bool) -> PricingResult:
        from discopt.solvers import lp_backend

        milp = lp_backend.get_milp_solver(backend="highs" if highs else "simplex")
        blk, n = req.block, req.block.n
        sys = linear_system(req)
        kw: dict[str, Any] = {}
        if not highs and req.max_columns > 1 and _accepts_pool(milp):
            kw["incumbent_pool"] = req.max_columns
        limit = None if math.isinf(req.time_limit) else max(0.05, req.time_limit)
        res = milp(
            sys.c,
            A_ub=sys.A_ub,
            b_ub=sys.b_ub,
            A_eq=sys.A_eq,
            b_eq=sys.b_eq,
            bounds=list(zip(sys.lb.tolist(), sys.ub.tolist())),
            integrality=sys.integer.astype(np.int32),
            time_limit=limit,
            gap_tolerance=req.gap,
            **kw,
        )
        if res.status == SolveStatus.INFEASIBLE:
            bound = None if highs else math.inf
            return PricingResult([], bound, "infeasible", oracle=self.name)
        if res.status == SolveStatus.UNBOUNDED:
            ray = recession_ray(req)
            return PricingResult([], None, "unbounded", ray=ray, oracle=self.name)
        cands = list(res.solution_pool or [])
        if res.x is not None:
            cands.append(np.asarray(res.x))
        points = []
        for x in reversed(cands):
            p = settle(blk, np.asarray(x[:n], dtype=np.float64), req.lb, req.ub)
            if p is not None and req.admits(p):
                points.append(p)
        status = "error" if res.status == SolveStatus.ERROR else "ok"
        if highs or status == "error" or res.bound is None or not math.isfinite(res.bound):
            return PricingResult(points, None, status, oracle=self.name)
        bound = float(res.bound)
        if res.x is not None:
            bound -= MILP_BOUND_SLACK * float(np.abs(sys.c) @ np.abs(np.asarray(res.x)))
        return PricingResult(points, bound, status, oracle=self.name)


def _accepts_pool(milp) -> bool:
    import inspect

    return "incumbent_pool" in inspect.signature(milp).parameters


@dataclass
class LinearSystem:
    """A MILP in the solvers' argument form; the block's columns come first."""

    c: np.ndarray
    A_ub: Any
    b_ub: np.ndarray | None
    A_eq: Any
    b_eq: np.ndarray | None
    lb: np.ndarray
    ub: np.ndarray
    integer: np.ndarray


def features_encodable(req: PricingRequest) -> bool:
    """Whether every feature with a nonzero dual has a linear encoding over this block."""
    for f, s in req.features:
        if s == 0.0:
            continue
        if isinstance(f, ComponentBounds):
            for j, _, _ in f.bounds:
                if not req.block.integer[j] or req.lb[j] <= -INF or req.ub[j] >= INF:
                    return False
        elif isinstance(f, RankOneCut):
            if f.path_value is not None or s > 0:
                return False
        else:
            return False
    return True


def linear_system(req: PricingRequest) -> LinearSystem:
    """The block, the node's restrictions and the features as one MILP.

    Component bounds ``S`` with dual ``sigma`` get a binary ``y`` with cost ``-sigma``.
    For ``sigma > 0`` the minimization wants ``y = 1``, so ``y = 1`` must imply ``S``; for
    ``sigma < 0`` it wants ``y = 0``, so ``S`` must imply ``y = 1``. Only the side that
    binds is written. A rank-1 cut has ``sigma <= 0`` and an integer
    ``w >= (num a x - den + 1) / den``, which is the floor.
    """
    blk, n = req.block, req.block.n
    c, lb, ub = [req.d], [req.lb], [req.ub]
    integer = [blk.integer]
    trip_r: list[int] = []
    trip_c: list[int] = []
    trip_v: list[float] = []
    senses, rhs = list(blk.sense), list(blk.b)
    A = blk.A.tocoo()
    trip_r += A.row.tolist()
    trip_c += A.col.tolist()
    trip_v += A.data.tolist()
    width = n

    def row(pairs, sense, r):
        k = len(senses)
        for j, v in pairs:
            trip_r.append(k)
            trip_c.append(int(j))
            trip_v.append(float(v))
        senses.append(sense)
        rhs.append(float(r))

    def var(cost, lo, hi):
        nonlocal width
        c.append(np.array([cost]))
        lb.append(np.array([lo]))
        ub.append(np.array([hi]))
        integer.append(np.array([True]))
        width += 1
        return width - 1

    coup = blk.coupling

    def coupling_row(i):
        s, e = coup.indptr[i], coup.indptr[i + 1]
        return list(zip(coup.indices[s:e].tolist(), coup.data[s:e].tolist()))

    for i, j, together in req.pairs:
        if together:
            row(coupling_row(i) + [(q, -v) for q, v in coupling_row(j)], "==", 0.0)
        else:
            row(coupling_row(i) + coupling_row(j), "<=", 1.0)
    for f, s in req.features:
        if s == 0.0:
            continue
        if isinstance(f, ComponentBounds):
            y = var(-s, 0.0, 1.0)
            zs: list[int] = []
            impossible = False
            for j, d, v in f.bounds:
                lo, hi = float(req.lb[j]), float(req.ub[j])
                holds = (d > 0 and lo >= v) or (d < 0 and hi <= v)
                never = (d > 0 and hi < v) or (d < 0 and lo > v)
                if holds:
                    continue
                if never:
                    impossible = True
                    break
                if s > 0:
                    if d > 0:  # x >= lo + (v - lo) y
                        row([(j, 1.0), (y, -(v - lo))], ">=", lo)
                    else:  # x <= hi - (hi - v) y
                        row([(j, 1.0), (y, hi - v)], "<=", hi)
                else:
                    z = var(0.0, 0.0, 1.0)
                    if d > 0:  # x <= v - 1 unless z
                        row([(j, 1.0), (z, -(hi - v + 1))], "<=", v - 1)
                    else:
                        row([(j, 1.0), (z, v + 1 - lo)], ">=", v + 1)
                    zs.append(z)
            if impossible:
                ub[_slot(ub, y)] = np.array([0.0])
            elif s < 0:
                row([(y, 1.0)] + [(z, -1.0) for z in zs], ">=", 1.0 - len(zs))
        else:
            acc: dict[int, float] = {}
            for i, k in zip(f.rows, f.num):
                for q, v in coupling_row(i):
                    acc[q] = acc.get(q, 0.0) + k * v
            if not acc:
                continue
            top = sum(max(v * req.ub[q], v * req.lb[q]) for q, v in acc.items())
            w = var(-s, 0.0, max(0.0, math.floor(top / f.den + 1e-9)))
            row([(w, float(f.den))] + [(q, -v) for q, v in acc.items()], ">=", 1.0 - f.den)
    M = sp.csr_matrix((trip_v, (trip_r, trip_c)), shape=(len(senses), width))
    r = np.array(rhs, dtype=np.float64)
    le = np.array([k for k, s in enumerate(senses) if s != "=="], dtype=np.int64)
    eq = np.array([k for k, s in enumerate(senses) if s == "=="], dtype=np.int64)
    sg = np.array([-1.0 if senses[k] == ">=" else 1.0 for k in le])
    return LinearSystem(
        np.concatenate(c),
        sp.csr_matrix(sp.diags(sg) @ M[le]) if le.size else None,
        sg * r[le] if le.size else None,
        M[eq] if eq.size else None,
        r[eq] if eq.size else None,
        np.concatenate(lb),
        np.concatenate(ub),
        np.concatenate(integer),
    )


def _slot(parts: list[np.ndarray], col: int) -> int:
    """Index in ``parts`` (first the block, then one entry per extra column)."""
    return col - parts[0].size + 1


def settle(blk: Block, x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray | None:
    """``x`` with exact integers. When rounding breaks a row, the continuous part is
    re-solved for the rounded integers; ``None`` when that has no solution."""
    x = np.where(blk.integer, np.round(x), x)
    x = np.clip(x, lb, ub)
    if blk.linear_violation(x) <= 1e-9 or bool(np.all(blk.integer)):
        return x
    from discopt.solvers.lp_backend import get_lp_solver

    keep = blk.integer
    le = [i for i, s in enumerate(blk.sense) if s != "=="]
    eq = [i for i, s in enumerate(blk.sense) if s == "=="]
    sg = np.array([-1.0 if blk.sense[i] == ">=" else 1.0 for i in le])
    res = get_lp_solver()(
        np.zeros(blk.n),
        A_ub=sp.diags(sg) @ blk.A[le] if le else None,
        b_ub=sg * blk.b[le] if le else None,
        A_eq=blk.A[eq] if eq else None,
        b_eq=blk.b[eq] if eq else None,
        bounds=[
            (float(v), float(v)) if k else (float(a), float(b))
            for v, k, a, b in zip(x, keep, lb, ub)
        ],
    )
    if res.status == SolveStatus.OPTIMAL and res.x is not None:
        y = np.where(keep, x, np.clip(np.asarray(res.x), lb, ub))
        if blk.linear_violation(y) < blk.linear_violation(x):
            return y
    return x


def recession_ray(req: PricingRequest) -> np.ndarray | None:
    """A direction of the linear block with negative cost, or ``None``."""
    from discopt.solvers.lp_backend import get_lp_solver

    blk = req.block
    lo = np.where(req.lb <= -INF, -1.0, 0.0)
    hi = np.where(req.ub >= INF, 1.0, 0.0)
    le = [i for i, s in enumerate(blk.sense) if s != "=="]
    eq = [i for i, s in enumerate(blk.sense) if s == "=="]
    sg = np.array([-1.0 if blk.sense[i] == ">=" else 1.0 for i in le])
    res = get_lp_solver()(
        req.d,
        A_ub=sp.diags(sg) @ blk.A[le] if le else None,
        b_ub=np.zeros(len(le)) if le else None,
        A_eq=blk.A[eq] if eq else None,
        b_eq=np.zeros(len(eq)) if eq else None,
        bounds=list(zip(lo.tolist(), hi.tolist())),
    )
    if res.status != SolveStatus.OPTIMAL or res.x is None:
        return None
    ray = np.asarray(res.x, dtype=np.float64)
    ray[np.abs(ray) < 1e-9] = 0.0
    return ray if float(req.d @ ray) < -1e-9 else None


# ── nonlinear blocks ──────────────────────────────────────────


class MINLPOracle:
    """A nonlinear block on the global spatial solver.

    The dual bound is that solve's ``bound``: exact when the solve certified optimality,
    still valid when it stopped early.
    """

    name = "minlp"

    def supports(self, request: PricingRequest) -> bool:
        """Nonlinear blocks without column-dependent rows."""
        return not request.block.linear and not request.features and not request.pairs

    def solve(self, request: PricingRequest) -> PricingResult:
        """Solve the block's own model."""
        blk = request.block
        m, xs = block_model(request.rows, blk, request.lb, request.ub)
        obj: Any = 0.0
        for j in np.flatnonzero(request.d).tolist():
            obj = obj + float(request.d[j]) * xs[j]
        if not request.farkas:
            for e in objective_terms(request.rows, blk, xs):
                obj = obj + e
        if isinstance(obj, float):
            obj = 0.0 * xs[0]
        m.minimize(obj)
        limit = 1e9 if math.isinf(request.time_limit) else max(0.1, request.time_limit)
        res = m.solve(time_limit=limit, gap_tolerance=max(request.gap, 1e-6))
        if res.status == "infeasible" and res.gap_certified:
            return PricingResult([], math.inf, "infeasible", oracle=self.name)
        points = []
        if res.x is not None:
            x = np.concatenate([np.ravel(res.x[v.name]) for v in m._variables])[: blk.n]
            x = np.clip(np.where(blk.integer, np.round(x), x), request.lb, request.ub)
            if request.admits(x) and block_feasible(request.rows, blk, x):
                points.append(np.asarray(x, dtype=np.float64))
        bound = None if res.bound is None or not math.isfinite(res.bound) else float(res.bound)
        return PricingResult(points, bound, str(res.status), oracle=self.name)


def _translate(expr, col_of, xs):
    """``expr`` over the scalars ``xs``; ``None`` for a node that has no scalar algebra."""
    from discopt.decomposition.dantzig_wolfe.problem import scalar_form
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        IndexExpression,
        Parameter,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    expr = scalar_form(expr)
    if expr is None:
        return None
    memo: dict[int, Any] = {}

    def go(e):
        k = id(e)
        if k not in memo:
            memo[k] = (e, build(e))
        return memo[k][1]

    def build(e):
        if isinstance(e, (Constant, Parameter)):
            return e
        if isinstance(e, Variable) or (
            isinstance(e, IndexExpression) and isinstance(e.base, Variable)
        ):
            j = col_of(e)
            return None if j is None else xs[j]
        if isinstance(e, BinaryOp):
            a, b = go(e.left), go(e.right)
            return None if a is None or b is None else BinaryOp(e.op, a, b)
        if isinstance(e, UnaryOp):
            a = go(e.operand)
            return None if a is None else UnaryOp(e.op, a)
        if isinstance(e, FunctionCall):
            args = [go(a) for a in e.args]
            return None if any(a is None for a in args) else FunctionCall(e.func_name, *args)
        if isinstance(e, SumOverExpression):
            args = [go(a) for a in e.terms]
            return None if any(a is None for a in args) else SumOverExpression(args)
        return None

    return go(expr)


def _column_of(rows: RowModel, blk: Block):
    from discopt.decomposition.dantzig_wolfe.problem import _offsets, expression_columns

    offsets = _offsets(rows.model)
    local = {int(j): t for t, j in enumerate(blk.cols)}

    def col_of(e):
        cols = expression_columns(e, offsets)
        return local.get(int(cols[0])) if cols.size == 1 else None

    return col_of


def _row_body(rows: RowModel, i: int):
    from discopt._relax.scalarize import scalar_elements

    r = rows.rows[i]
    body = rows.model._constraints[r.source].body
    if r.element < 0:
        return body
    parts = scalar_elements(body)
    assert parts is not None  # read_rows split it already
    return parts[r.element]


def block_model(rows: RowModel, blk: Block, lb: np.ndarray, ub: np.ndarray):
    """A model of the block alone and its scalar columns."""
    from discopt.modeling.core import Constraint, Model

    m = Model("block")
    xs: list[Any] = []
    for j in range(blk.n):
        lo, hi = float(lb[j]), float(ub[j])
        if blk.integer[j]:
            xs.append(m.integer(f"x{j}", lb=lo, ub=hi))
        else:
            xs.append(
                m.continuous(
                    f"x{j}",
                    lb=-np.inf if lo <= -INF else lo,
                    ub=np.inf if hi >= INF else hi,
                )
            )
    for i in range(blk.b.size):
        s, e = blk.A.indptr[i], blk.A.indptr[i + 1]
        body: Any = -float(blk.b[i])
        for j, v in zip(blk.A.indices[s:e].tolist(), blk.A.data[s:e].tolist()):
            body = body + v * xs[j]
        if s < e:
            m.subject_to(Constraint(body, blk.sense[i], 0.0))
    col_of = _column_of(rows, blk)
    for i in blk.nl_rows:
        body = _translate(_row_body(rows, i), col_of, xs)
        if body is None:
            raise NotImplementedError(
                f"row {rows.row_name(i)} uses an array operation that cannot be split into "
                "scalar terms; write it elementwise to price its block"
            )
        m.subject_to(Constraint(body, rows.rows[i].sense, 0.0))
    return m, xs


def objective_terms(rows: RowModel, blk: Block, xs) -> list[Any]:
    """The block's nonlinear objective terms over ``xs``, minimized."""
    if not blk.nl_terms:
        return []
    from discopt.decomposition.dantzig_wolfe.problem import objective_pairs

    pairs = objective_pairs(rows.model)[1]
    col_of = _column_of(rows, blk)
    out = []
    for coef, pos in blk.nl_terms:
        e = _translate(pairs[pos][1], col_of, xs)
        if e is None:
            raise NotImplementedError(
                "a nonlinear objective term uses an array operation that cannot be split "
                "into scalar terms; write it elementwise to price its block"
            )
        out.append(coef * e)
    return out


class BlockFunctions:
    """Point evaluation of a nonlinear block's cost and rows (compiled once per block)."""

    def __init__(self, rows: RowModel) -> None:
        self.rows = rows
        self._cache: dict[int, tuple[Block, Any, Any]] = {}

    def _get(self, blk: Block):
        hit = self._cache.get(id(blk))
        if hit is None or hit[0] is not blk:
            from discopt._tape_nlp_evaluator import make_evaluator

            m, xs = block_model(self.rows, blk, blk.lb, blk.ub)
            obj: Any = 0.0 * xs[0]
            for e in objective_terms(self.rows, blk, xs):
                obj = obj + e
            m.minimize(obj)
            m.validate()
            hit = (blk, m, make_evaluator(m))
            self._cache[id(blk)] = hit
        return hit

    def nonlinear_cost(self, blk: Block, x: np.ndarray) -> float:
        """Sum of the block's nonlinear objective terms at ``x``."""
        if not blk.nl_terms:
            return 0.0
        return float(self._get(blk)[2].evaluate_objective(np.asarray(x, dtype=np.float64)))

    def feasible(self, blk: Block, x: np.ndarray) -> bool:
        """Whether ``x`` satisfies every row of the block, to ``verify_point``'s tolerance."""
        if not blk.nl_rows:
            return blk.linear_violation(x) <= POINT_TOL
        from discopt.validation.feasibility import verify_point

        _, m, ev = self._get(blk)
        return bool(verify_point(m, np.asarray(x, dtype=np.float64), evaluator=ev).ok)


def block_functions(rows: RowModel) -> BlockFunctions:
    """The evaluator cache attached to ``rows``."""
    got = rows.__dict__.get("_block_functions")
    if got is None:
        got = BlockFunctions(rows)
        rows.__dict__["_block_functions"] = got
    return got


def block_feasible(rows: RowModel, blk: Block, x: np.ndarray) -> bool:
    """Whether ``x`` is a point of ``blk``."""
    return block_functions(rows).feasible(blk, x)


# ── dispatch ──────────────────────────────────────────────────


class Pricer:
    """Sends each request to the first oracle that supports it and checks the answer."""

    def __init__(
        self,
        rows: RowModel,
        custom: Sequence[PricingOracle],
        *,
        knapsack: bool = True,
        lot_sizing: bool = True,
        engine: str = "auto",
    ) -> None:
        from discopt.decomposition.dantzig_wolfe.lotsizing import LotSizingOracle

        self.rows = rows
        self.custom = list(custom)
        packing = KnapsackOracle()
        milp = MILPOracle(engine)
        self.oracles: list[Any] = [
            *self.custom,
            *([packing, BranchedKnapsackOracle(packing, milp)] if knapsack else []),
            *([LotSizingOracle()] if lot_sizing else []),
            milp,
            MINLPOracle(),
        ]
        self.calls: dict[str, int] = {}
        self.seconds: dict[str, float] = {}

    def oracle_for(self, request: PricingRequest, *, builtin: bool = False) -> Any | None:
        """The oracle that will price ``request``, or ``None``."""
        for o in self.oracles[len(self.custom) if builtin else 0 :]:
            if o.supports(request):
                return o
        return None

    def solve(self, request: PricingRequest, *, builtin: bool = False) -> PricingResult:
        """Price and check. Points that are not in the block are dropped. ``builtin``
        passes over the custom oracles: for a block that is not one of the model's."""
        o = self.oracle_for(request, builtin=builtin)
        if o is None:
            return PricingResult([], None, "unsupported")
        t0 = time.monotonic()
        res: PricingResult = o.solve(request)
        res.oracle = o.name
        self.calls[o.name] = self.calls.get(o.name, 0) + 1
        self.seconds[o.name] = self.seconds.get(o.name, 0.0) + time.monotonic() - t0
        fns = block_functions(self.rows)
        kept = []
        for x in res.points:
            x = np.asarray(x, dtype=np.float64)
            if (
                x.shape == (request.block.n,)
                and request.admits(x)
                and (request.block.linear or fns.feasible(request.block, x))
            ):
                kept.append(x)
            elif o in self.custom:
                raise PricingContradiction(
                    f"pricing oracle {o.name!r} returned a point outside block class "
                    f"{request.cls} (linear violation {request.block.linear_violation(x):.3g})"
                    if x.shape == (request.block.n,)
                    else f"pricing oracle {o.name!r} returned a point of shape {x.shape}; "
                    f"expected ({request.block.n},)"
                )
        res.points = kept
        if res.bound is not None and res.bound != math.inf:
            for x in kept:
                v = request.value(x, fns.nonlinear_cost(request.block, x))
                self.check_bound(request, res, v, o)
        return res

    def check_bound(self, request: PricingRequest, res: PricingResult, value: float, o=None):
        """Lower a bound to the value of a known point below it. Past the tolerances of a
        point it is a contradiction: withhold it (raise for a custom oracle)."""
        if res.bound is None:
            return
        mag = (
            1.0
            + abs(value)
            + float(
                np.abs(request.d)
                @ np.minimum(np.maximum(np.abs(request.lb), np.abs(request.ub)), 1e6)
            )
        )
        if res.bound <= value + 1e-6 * mag:
            res.bound = min(res.bound, value)
            return
        if any(c.name == res.oracle for c in self.custom):
            raise PricingContradiction(
                f"pricing oracle {res.oracle!r} claimed the bound {res.bound!r} for block "
                f"class {request.cls}, but a point of value {value!r} exists"
            )
        logger.warning(
            "pricing bound %.12g of class %d (%s) is above the value %.12g of a known "
            "column; the bound is withheld",
            res.bound,
            request.cls,
            res.oracle,
            value,
        )
        res.bound = None


__all__ = [
    "BranchedKnapsackOracle",
    "BlockFunctions",
    "KnapsackOracle",
    "MILPOracle",
    "MINLPOracle",
    "Pricer",
    "PricingContradiction",
    "PricingOracle",
    "PricingRequest",
    "PricingResult",
    "block_functions",
    "block_model",
]
