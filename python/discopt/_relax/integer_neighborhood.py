"""Search over nearby integer assignments that never tries one twice.

An improvement heuristic for a mixed-integer nonlinear model. It keeps the set of
integer assignments it has completed and alternates two ways of choosing the next one:

* **Linearized MILP.** The model's linear rows, first-order cuts of its nonlinear rows
  and objective at the points visited so far (elastic, so a cut of a nonconvex row can
  steer the MILP and never make it infeasible), a distance ball around the incumbent
  (Hamming distance on the binaries, L1 on the general integers) and one exclusion row
  per visited assignment. The ball widens when the search stalls. This is outer
  approximation with an augmented penalty (Viswanathan and Grossmann 1990) restricted
  to a local-branching ball (Fischetti and Lodi 2003).
* **Swaps.** Changes of one integer by one, and exchanges of two binaries that share a
  linear row, ranked by the reduced costs of the fixed-integer NLP. The first improving
  move is taken; without one the search steps to the best neighbour it found, which the
  visited set keeps from being undone (a tabu search with an unbounded list).

Each assignment is completed by :func:`~discopt._relax.primal_heuristics.subnlp`, which
fixes the integers and solves for the continuous columns.

Entry experiment (60 nonconvex MINLPLib models a 10 s solve left short of the best known
value, every method started from that solve's point, 15 s each, points verified): the two
stages together closed 62% of the gap on average, against 42% for
``integer_local_search``, 17% for local branching and 6% for ALNS, and beat the best of
those three on 33 models and lost on 13. The MILP stage without the exclusion rows
cycled on 27 of the 60. Several NLP starts per assignment gained nothing (6 better, 5
worse), so each assignment gets one completion, retried once from the incumbent.

Soundness: this module proposes points and nothing else. The cuts and exclusion rows are
heuristic and never leave it; every point goes through the caller's ``verify`` before it
is used or returned, and an exhausted search is not a proof of anything.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from typing import Any, Callable, Optional

import numpy as np

from discopt._relax.lns import Columns
from discopt.modeling.core import Model

#: First-order cut sets kept: the first (at the starting incumbent) and the latest ones.
MAX_CUTS = 12
#: Radius the distance ball starts from, and returns to after an improvement.
START_RADIUS = 4
#: Stalled MILP iterations after which the ball doubles.
WIDEN_AFTER = 5
#: MILP iterations, and swap-stage sub-NLPs, without an improvement that end a stage's
#: turn. Each stage goes on from where it stopped when its turn comes again.
MILP_STAGE_STALL = 6
SWAP_STAGE_STALL = 30
#: Node cap of one MILP: it is wanted for a good assignment, not for its bound.
MILP_MAX_NODES = 500
MILP_GAP = 1e-3
#: Wall caps of one MILP and of one sub-NLP, lifted under ``deterministic`` (the node cap
#: then binds).
MILP_MAX_S = 2.0
NLP_MAX_S = 1.0
#: Visited assignments excluded when the model has general integers, whose exclusion
#: needs three extra columns each; older ones are only skipped, not excluded.
MAX_GENERAL_EXCLUSIONS = 60
#: Linear rows with more binaries than this propose no exchanges, and the total is capped.
MAX_SWAP_ROW = 60
MAX_SWAPS = 20_000
#: Columns (model, cut slacks) above which the search declines.
MAX_COLUMNS = 50_000
#: Stand-in for an infinite column bound in the MILP.
_BIG = 1e6
_INF = 1e19

Verify = Callable[[np.ndarray], Optional[float]]


class IntegerNeighborhoodSearch:
    """One model's search state: incumbent, visited assignments, cuts, position.

    :meth:`run` does a bounded amount of work and can be called again to go on from
    where it stopped, so a tree can spend a little on it at a time.
    """

    def __init__(
        self,
        model: Model,
        evaluator: Any,
        *,
        backend: Optional[Callable] = None,
        deterministic: bool = False,
    ) -> None:
        from discopt._relax.primal_heuristics import _resolve_backend
        from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

        self.model, self.ev = model, evaluator
        self.backend = _resolve_backend(backend)
        self.deterministic = bool(deterministic)
        self.cols = Columns.of(model)
        self.n = self.cols.n
        self.ints = np.sort(self.cols.order)
        self.bins, self.gens = self.cols.bins, self.cols.gen_ints
        self.m = int(evaluator.n_constraints)
        cl, cu = _infer_constraint_bounds(evaluator) if self.m else ([], [])
        self.cl = np.asarray(cl, dtype=np.float64)
        self.cu = np.asarray(cu, dtype=np.float64)
        self._linear_rows()
        self.x: Optional[np.ndarray] = None
        self.obj = math.inf
        self.visited: list[np.ndarray] = []
        self.seen: set[tuple[int, ...]] = set()
        self._cuts: list[tuple] = []
        self._rc: Optional[np.ndarray] = None  # reduced costs at the last completion
        self._version = 0  # bumped whenever the incumbent moves
        self._lbub: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._ball = (-1, START_RADIUS, 0)  # MILP stage: (version, radius, stalls)
        self._at: tuple = (-1, None, None)  # swap stage: (version, point, reduced costs)
        self._next: Optional[tuple] = None  # best neighbour of the swap stage's point
        self._deadline = math.inf
        self._stop = math.inf
        self._unit_s = math.inf
        self._verify: Verify = lambda _x: None
        self._gen: Optional[Iterator[None]] = None
        #: Nothing to search, or an MILP too large to be worth building at every step.
        width = self.n + 1 + MAX_CUTS * self.nonlinear.size
        self.declined = self.cols.n_int == 0 or model._objective is None or width > MAX_COLUMNS
        self.done = self.declined
        self.stats = {
            k: 0
            for k in ("milps", "nlps", "completed", "improved", "screened", "revisits", "unreduced")
        }

    # -- model data
    def _linear_rows(self) -> None:
        """Split the evaluator's rows into linear ones (kept exactly) and the rest."""
        import scipy.sparse as sp

        from discopt.solvers._root_presolve import _collect_linear_rows

        start: dict[int, int] = {}
        if self.m:
            start = {id(con): a for a, _b, con in self.ev.constraint_row_map()}
        rr: list[int] = []
        rc: list[int] = []
        rv: list[float] = []
        lo: list[float] = []
        hi: list[float] = []
        nonlinear = np.ones(self.m, dtype=bool)
        for row in _collect_linear_rows(self.model, self.n):
            k = len(lo)
            rr += [k] * len(row.terms)
            rc += list(row.terms.keys())
            rv += [float(v) for v in row.terms.values()]
            rhs = -float(row.const)
            lo.append(-math.inf if row.sense == "<=" else rhs)
            hi.append(math.inf if row.sense == ">=" else rhs)
            a = start.get(id(self.model._constraints[row.ci]))
            if a is not None:
                nonlinear[a + row.elem] = False
        self.A = sp.csr_matrix((rv, (rr, rc)), shape=(len(lo), self.n))
        self.lo, self.hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        self.nonlinear = np.flatnonzero(nonlinear)
        # rows over integers only: they decide an assignment without an NLP
        on_cont = np.zeros(len(lo), dtype=bool)
        r = np.repeat(np.arange(len(lo)), np.diff(self.A.indptr))
        on_cont[r[~self.cols.is_int[self.A.indices]]] = True
        self.int_rows = np.flatnonzero(~on_cont)
        self.A_int = self.A[self.int_rows]

    def _jacobian(self, x: np.ndarray):
        import scipy.sparse as sp

        r, c = self.ev.jacobian_structure()
        v = np.asarray(self.ev.evaluate_jacobian_values(x), dtype=np.float64)
        return sp.csr_matrix((v, (r, c)), shape=(self.m, self.n))

    def _box(self) -> tuple[np.ndarray, np.ndarray]:
        """The declared box tightened by FBBT (loosened a little; heuristic use only)."""
        from discopt._relax.primal_heuristics import _implied_box

        lb, ub = self.cols.lb.copy(), self.cols.ub.copy()
        if self.m:
            end = self._stop
            _, _, a, b, empty = _implied_box(self.ev, deadline=end if math.isfinite(end) else None)
            if not empty:
                lb = np.maximum(lb, a - 1e-6 * (1.0 + np.abs(a)))
                ub = np.minimum(ub, b + 1e-6 * (1.0 + np.abs(b)))
        lb[self.ints], ub[self.ints] = np.round(lb[self.ints]), np.round(ub[self.ints])
        assert self.x is not None
        return np.minimum(lb, self.x), np.maximum(ub, self.x)

    def _key(self, x: np.ndarray) -> tuple[int, ...]:
        return tuple(np.round(x[self.ints]).astype(np.int64).tolist())

    def _visit(self, x: np.ndarray) -> None:
        key = self._key(x)
        if key not in self.seen:
            self.seen.add(key)
            self.visited.append(np.round(x))

    # -- one completion
    def _complete(self, x: np.ndarray, starts: list[np.ndarray]) -> Optional[tuple]:
        """``(objective, point)`` for the integers of ``x``, from the first start that
        gives a verified point; also leaves the reduced costs in ``self._rc``."""
        from discopt._relax.primal_heuristics import _failed_at_start, subnlp

        self._rc = None
        for s in starts:
            left = self._deadline - time.perf_counter()
            if left <= 0.0:
                return None
            cap = left if self.deterministic else min(NLP_MAX_S, self._unit_s, left)
            got: list[tuple] = []

            def backend(ev, x0, _got=got, **kw):
                res = self.backend(ev, x0, **kw)
                if ev is not self.ev and _failed_at_start(res):
                    # ``subnlp`` fixed columns FBBT pinned, one of them where a
                    # derivative is infinite, and the solve stopped before its first
                    # step (POUNCE -13; all 130 completions on MINLPLib st_e35). The
                    # unreduced problem keeps them as bounds.
                    kw.pop("constraint_bounds", None)
                    self.stats["unreduced"] += 1
                    ev, res = self.ev, self.backend(self.ev, x0, **kw)
                _got[:] = [(ev, res)]
                return res

            self.stats["nlps"] += 1
            out = subnlp(
                self.model,
                np.where(self.cols.is_int, np.round(x), s),
                backend=backend,
                evaluator=self.ev,
                time_budget=max(1e-3, cap) if math.isfinite(cap) else None,
            )
            if out is None:
                continue
            obj = self._verify(out[0])
            if obj is None:
                continue
            self.stats["completed"] += 1
            if got:
                self._rc = self._reduced_costs(out[0], *got[0])
            return float(obj), np.asarray(out[0], dtype=np.float64).copy()
        return None

    def _reduced_costs(self, x: np.ndarray, ev: Any, res: Any) -> np.ndarray:
        """``grad f + J' lambda``: what moving each (fixed) integer is worth."""
        rc = np.asarray(self.ev.evaluate_gradient(x), dtype=np.float64).copy()
        lam = res.multipliers
        if lam is not None and self.m:
            full = np.zeros(self.m)
            keep = np.arange(self.m) if ev is self.ev else ev._keep
            lam = np.asarray(lam, dtype=np.float64).ravel()
            if lam.size == len(keep):
                full[keep] = lam
                rc += self._jacobian(x).T @ np.nan_to_num(full)
        return np.nan_to_num(rc, nan=0.0, posinf=0.0, neginf=0.0)

    def _better(self, obj: float) -> bool:
        return obj < self.obj - 1e-6 * max(1.0, abs(self.obj))

    def _adopt(self, obj: float, x: np.ndarray) -> None:
        self.obj, self.x = float(obj), x.copy()
        self._version += 1

    # -- the MILP stage
    def _linearize(self, x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> None:
        """First-order cuts at ``x``, or just inside the box where ``x`` has an infinite
        derivative (``x**0.6`` at 0); without an objective cut the MILP is unbounded."""
        for h in (0.0, 1e-4, 1e-2):
            w = h * np.minimum(ub - lb, 1.0)
            y = np.clip(x, lb + w, np.maximum(lb + w, ub - w))
            f = float(self.ev.evaluate_objective(y))
            df = np.asarray(self.ev.evaluate_gradient(y), dtype=np.float64)
            ok = math.isfinite(f) and bool(np.all(np.isfinite(df)))
            J = g = None
            if ok and self.nonlinear.size:
                J = self._jacobian(y)[self.nonlinear]
                g = np.asarray(self.ev.evaluate_constraints(y), dtype=np.float64)[self.nonlinear]
                ok = bool(np.all(np.isfinite(J.data)) and np.all(np.isfinite(g)))
            if ok:
                self._cuts.append((y, f, df, J, g))
                del self._cuts[1:-MAX_CUTS]
                return

    def _milp(self, radius: float, lb: np.ndarray, ub: np.ndarray) -> Optional[np.ndarray]:
        """The next assignment by the linearized model, or ``None``."""
        import scipy.sparse as sp

        assert self.x is not None
        n, ng, nl = self.n, self.gens.size, self.nonlinear.size
        keep = self.visited[-MAX_GENERAL_EXCLUSIONS:] if ng else self.visited
        nc = len(self._cuts)
        # x | objective estimate | slacks | |x_g - incumbent| | (up, down, side) per exclusion
        o_eta, o_s = n, n + 1
        o_d = o_s + nc * nl
        o_v = o_d + ng
        width = o_v + 3 * ng * len(keep)
        blocks, rhs = [], []

        def add(mat, up: np.ndarray) -> None:
            fin = np.flatnonzero(up < _INF)
            blocks.append(sp.csr_matrix(mat)[fin])
            rhs.append(np.asarray(up, dtype=np.float64)[fin])

        def wide(mat):
            return sp.hstack([mat, sp.csr_matrix((mat.shape[0], width - n))]).tocsr()

        eq = self.lo == self.hi
        ineq = np.flatnonzero(~eq)
        add(wide(self.A[ineq]), self.hi[ineq])
        add(-wide(self.A[ineq]), -self.lo[ineq])
        A_eq, b_eq = [wide(self.A[np.flatnonzero(eq)])], [self.lo[eq]]
        for q, (y, f, df, J, g) in enumerate(self._cuts):
            row = np.zeros(width)
            row[:n], row[o_eta] = df, -1.0
            add(row[None, :], np.array([float(df @ y) - f]))
            if nl:
                norm = np.sqrt(np.asarray(J.multiply(J).sum(axis=1)).ravel())
                sc = 1.0 / np.maximum(norm, 1e-6)
                Js = sp.diags(sc) @ J
                off = g * sc - Js @ y
                col = o_s + q * nl + np.arange(nl)
                S = sp.csr_matrix((np.ones(nl), (np.arange(nl), col)), shape=(nl, width))
                cl, cu = self.cl[self.nonlinear], self.cu[self.nonlinear]
                add(wide(Js) - S, np.where(cu >= _INF, math.inf, cu * sc - off))
                add(-wide(Js) - S, np.where(cl <= -_INF, math.inf, off - cl * sc))
        xb = np.round(self.x)
        ball = np.zeros(width)
        ball[self.bins] = 1.0 - 2.0 * xb[self.bins]
        ball[o_d : o_d + ng] = 1.0
        add(ball[None, :], np.array([radius - xb[self.bins].sum()]))
        if ng:
            G = sp.csr_matrix((np.ones(ng), (np.arange(ng), self.gens)), shape=(ng, width))
            D = sp.csr_matrix((np.ones(ng), (np.arange(ng), o_d + np.arange(ng))), (ng, width))
            add(G - D, xb[self.gens])
            add(-G - D, -xb[self.gens])
        span = np.minimum(ub[self.gens] - lb[self.gens], 1e4)
        for w, v in enumerate(keep):
            # sum of flips over the binaries + (up + down) over the integers >= 1
            cols, vals = [self.bins], [2.0 * v[self.bins] - 1.0]
            rhs_w = v[self.bins].sum() - 1.0
            if ng:
                k = np.arange(ng)
                up = o_v + 3 * ng * w + 3 * k
                one = np.ones(ng)
                cols += [up, up + 1]
                vals += [-one, -one]
                r3 = (np.r_[k, k, k], np.r_[self.gens, up, up + 1])
                A_eq.append(sp.csr_matrix((np.r_[one, -one, one], r3), shape=(ng, width)))
                b_eq.append(v[self.gens])
                r2 = np.r_[k, k]
                add(
                    sp.csr_matrix((np.r_[one, -span], (r2, np.r_[up, up + 2])), (ng, width)),
                    0 * one,
                )
                add(
                    sp.csr_matrix((np.r_[one, span], (r2, np.r_[up + 1, up + 2])), (ng, width)),
                    span,
                )
            c = np.concatenate(cols)
            row1 = sp.csr_matrix((np.concatenate(vals), (np.zeros_like(c), c)), shape=(1, width))
            add(row1, np.array([rhs_w]))

        scale = max(1.0, abs(self.obj))
        cost = np.zeros(width)
        cost[o_eta] = 1.0
        cost[o_s:o_d] = 100.0 * scale
        lo, hi = np.zeros(width), np.full(width, math.inf)
        lo[:n] = np.where(lb <= -1e15, np.minimum(self.x, 0.0) - _BIG, lb)
        hi[:n] = np.where(ub >= 1e15, np.maximum(self.x, 0.0) + _BIG, ub)
        lo[o_eta] = -1e4 * scale
        integ = np.zeros(width, dtype=np.int64)
        integ[self.ints] = 1
        if ng and keep:
            side = o_v + 3 * np.arange(ng * len(keep)) + 2
            integ[side], hi[side] = 1, 1.0
        bounds = [(float(a), None if b == math.inf else float(b)) for a, b in zip(lo, hi)]
        Aeq, beq = sp.vstack(A_eq).tocsr(), np.concatenate(b_eq)
        self.stats["milps"] += 1
        z = self._solve_milp(
            cost,
            sp.vstack(blocks).tocsr(),
            np.concatenate(rhs),
            Aeq if beq.size else None,
            beq if beq.size else None,
            bounds,
            integ,
        )
        if z is None:
            return None
        x = np.clip(np.asarray(z, dtype=np.float64)[:n], lb, ub)
        x[self.ints] = np.round(x[self.ints])
        return x

    def _solve_milp(self, cost, A, b, Aeq, beq, bounds, integ) -> Optional[np.ndarray]:
        from discopt._optional_highs import highs_available
        from discopt.solver import _lp_milp_backend
        from discopt.solvers import SolveStatus, milp_highs, milp_simplex

        # The engine a pure MILP runs on; an ``error`` there falls back to the Rust one.
        engines: list[Callable] = [milp_simplex.solve_milp]
        if _lp_milp_backend() == "highs" and highs_available():
            engines.insert(0, milp_highs.solve_milp_point)
        for solve in engines:
            left = self._deadline - time.perf_counter()
            if left <= 0.0:
                return None
            tl = left if self.deterministic else min(MILP_MAX_S, self._unit_s, left)
            res = solve(
                cost,
                A,
                b,
                Aeq,
                beq,
                bounds=bounds,
                integrality=integ,
                time_limit=tl if math.isfinite(tl) else None,
                gap_tolerance=MILP_GAP,
                max_nodes=MILP_MAX_NODES,
            )
            if res.x is not None:
                z: np.ndarray = np.asarray(res.x, dtype=np.float64)
                return z
            if res.status != SolveStatus.ERROR:
                return None
        return None

    def _milp_stage(self) -> Iterator[None]:
        assert self.x is not None
        if self._lbub is None:
            self._lbub = self._box()
        lb, ub = self._lbub
        widest = max(8, self.bins.size + 10 * self.gens.size)
        turn = 0
        while turn < MILP_STAGE_STALL:
            version, radius, stall = self._ball
            if version != self._version:
                version, radius, stall = self._version, START_RADIUS, 0
                lb, ub = np.minimum(lb, self.x), np.maximum(ub, self.x)
                self._linearize(self.x, lb, ub)
            if not self._cuts:
                return
            x = self._milp(radius, lb, ub)
            yield
            if x is None or self._key(x) in self.seen:
                # Nothing new in the ball (or none found in the MILP's budget): widen.
                self.stats["revisits"] += x is not None
                self._ball = (version, min(2 * radius, widest), stall)
                turn += 1
                if radius >= widest:
                    return
                continue
            self._visit(x)
            got = self._complete(x, [x, self.x])
            self._linearize(x if got is None else got[1], lb, ub)
            yield
            if got is not None and self._better(got[0]):
                self._adopt(*got)
                self.stats["improved"] += 1
                turn = 0
                continue
            turn += 1
            stall += 1
            if stall % WIDEN_AFTER == 0:
                radius = min(2 * radius, widest)
            self._ball = (version, radius, stall)

    # -- the swap stage
    def _moves(self, x: np.ndarray, rc: np.ndarray) -> list[tuple[tuple[int, int], ...]]:
        """One-step changes and same-row exchanges, most promising first."""
        out: list[tuple[float, tuple[tuple[int, int], ...]]] = []
        lb, ub = self.cols.lb, self.cols.ub
        for j in self.ints.tolist():
            for d in (1, -1):
                if lb[j] - 1e-9 <= round(x[j]) + d <= ub[j] + 1e-9:
                    out.append((rc[j] * d, ((j, d),)))
        pairs: dict[tuple[int, int], None] = {}
        for r in range(self.A.shape[0]):
            cols = self.A.indices[self.A.indptr[r] : self.A.indptr[r + 1]]
            cols = cols[self.cols.is_bin[cols]]
            if not 2 <= cols.size <= MAX_SWAP_ROW:
                continue
            on = x[cols] > 0.5
            for a in cols[on].tolist():
                for b in cols[~on].tolist():
                    pairs[(a, b)] = None
            if len(pairs) > MAX_SWAPS:
                break
        out += [(rc[b] - rc[a], ((a, -1), (b, 1))) for a, b in pairs]
        out.sort(key=lambda t: t[0])
        return [mv for _, mv in out]

    def _refuted(self, x: np.ndarray) -> bool:
        """Whether a linear row over integers alone rules the assignment out."""
        if not self.int_rows.size:
            return False
        v = self.A_int @ np.where(self.cols.is_int, np.round(x), 0.0)
        lo, hi = self.lo[self.int_rows], self.hi[self.int_rows]
        tol_l = 1e-6 * (1.0 + np.abs(np.where(np.isfinite(lo), lo, 0.0)))
        tol_h = 1e-6 * (1.0 + np.abs(np.where(np.isfinite(hi), hi, 0.0)))
        return bool(np.any(v < lo - tol_l) or np.any(v > hi + tol_h))

    def _swap_stage(self) -> Iterator[None]:
        turn = 0
        while turn < SWAP_STAGE_STALL:
            version, cur, rc = self._at
            if version != self._version:
                version, cur, rc = self._version, self.x, None
            if rc is None:
                self._complete(cur, [cur])
                rc = self._rc
                if rc is None:
                    grad = np.asarray(self.ev.evaluate_gradient(cur), dtype=np.float64)
                    rc = np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
                turn += 1
                self._at, self._next = (version, cur, rc), None
                yield
                continue
            for mv in self._moves(cur, rc):
                x = cur.copy()
                for j, d in mv:
                    x[j] = round(x[j]) + d
                if self._key(x) in self.seen:
                    continue
                if self._refuted(x):
                    self.stats["screened"] += 1
                    continue
                if turn >= SWAP_STAGE_STALL:
                    return
                self._visit(x)
                got = self._complete(x, [cur])
                turn += 1
                if got is not None and self._better(got[0]):
                    self._adopt(*got)
                    self.stats["improved"] += 1
                    turn = 0
                    self._at, self._next = (self._version, self.x, self._rc), None
                elif got is not None and (self._next is None or got[0] < self._next[0]):
                    self._next = (got[0], got[1], self._rc)
                yield
                if self._version != version:
                    break
            else:
                # Every neighbour was tried and none is better: step to the best one.
                if self._next is None:
                    return
                self._at, self._next = (version, self._next[1], self._next[2]), None

    def _search(self) -> Iterator[None]:
        while True:
            before = (len(self.seen), self._version)
            yield from self._milp_stage()
            yield from self._swap_stage()
            if before == (len(self.seen), self._version):
                return  # nothing new to try near this incumbent

    # -- entry
    def run(
        self,
        x_inc: np.ndarray,
        obj_inc: float,
        *,
        verify: Verify,
        work: float = math.inf,
        deadline: float = math.inf,
        slice_s: float = math.inf,
        unit_s: float = math.inf,
    ) -> tuple[Optional[tuple[np.ndarray, float]], int]:
        """Go on for at most ``work`` units (at least one), or until ``deadline``.

        ``slice_s`` stops new units after that many seconds; a unit already running may
        finish, so a short slice does not cut every MILP off. ``unit_s`` caps one unit.
        ``deadline`` cuts a running unit too.

        ``x_inc``/``obj_inc`` is the caller's incumbent (verified, internal minimisation
        objective); a better one than the search's own replaces it. ``verify(x)`` returns
        the internal objective of a feasible point, else ``None``. Returns ``(point and
        objective better than obj_inc, or None; units used)``.
        """
        if self.x is None or self._better(float(obj_inc)):
            self._adopt(float(obj_inc), np.asarray(x_inc, dtype=np.float64))
            self._visit(np.asarray(x_inc, dtype=np.float64))
            self.done = self.declined
        self._verify, self._deadline, self._unit_s = verify, float(deadline), float(unit_s)
        self._stop = min(self._deadline, time.perf_counter() + float(slice_s))
        used = 0
        while not self.done and used < max(1.0, work):
            if time.perf_counter() >= self._stop:
                break
            if self._gen is None:
                self._gen = self._search()
            used += 1
            try:
                next(self._gen)
            except StopIteration:
                self._gen, self.done = None, True
        if self.x is None or not self.obj < float(obj_inc) - 1e-9 * max(1.0, abs(obj_inc)):
            return None, used
        return (self.x.copy(), self.obj), used
