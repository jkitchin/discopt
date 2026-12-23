"""Primal heuristics of the branch-price-and-cut search.

All of them end in :meth:`BranchPriceAndCut.try_point`, which verifies the point on the
declared model; nothing here can affect a bound.

- *recovery*: the master point itself when it is integral, then (for linear models) the LP
  over the continuous variables with the integers fixed;
- *rounding*: columns taken greedily by weight while the coupling rows allow it;
- *restricted master*: the master over the present columns as a MILP;
- *neighborhood* (the idea of RENS, Berthold 2014): integers the master point already
  agrees on are fixed and the rest is solved as a small MILP over the original rows. A
  mixed-integer block needs it: its optimum is rarely a single generated column, so the
  restricted master alone misses it;
- *diving* (Sadykov et al. 2019): fix a column, price the residual problem, repeat; with
  ``limited_discrepancy`` a failed or finished dive restarts with its first choices
  forbidden, with ``strong`` the column to fix is chosen by solving the master LP of a few
  candidates.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from discopt.decomposition.dantzig_wolfe.branching import recover
from discopt.decomposition.dantzig_wolfe.columns import Column, FeatureRow, LinearRow
from discopt.solvers import SolveStatus

if TYPE_CHECKING:
    from discopt.decomposition.dantzig_wolfe.solver import BranchPriceAndCut, Node

logger = logging.getLogger(__name__)


class Heuristics:
    """Runs the configured heuristics at a node."""

    def __init__(self, bpc: "BranchPriceAndCut") -> None:
        self.bpc = bpc
        self._monotone = self._monotone_rows()
        self._fixed_seen: set[bytes] = set()
        self._every = max(1, bpc.cfg.heuristic_frequency)
        self._due = 0  # the node count at which the heuristics run next

    def _monotone_rows(self) -> np.ndarray:
        """Coupling rows in which every block column only adds activity (``<=``/``==``)."""
        ref = self.bpc.ref
        ok = np.array([s != ">=" for s in ref.sense], dtype=bool)
        for cls in ref.classes:
            M = cls.block.coupling.tocoo()
            bad = (M.data < 0) | (cls.block.lb[M.col] < 0)
            ok[M.row[bad]] = False
        S = ref.A_static.tocoo()
        ok[S.row] = False
        return ok

    def at_node(self, node: "Node", master, sol, *, root: bool) -> None:
        """Called after a node converged."""
        bpc, cfg = self.bpc, self.bpc.cfg
        t0 = time.monotonic()
        rec = recover(bpc.ref, master.columns, sol.lam, sol.static)
        if rec.integral or bpc.nonlinear:
            self._complete(rec.x, "recovery")
        if not rec.integral and (root or bpc.stats.nodes >= self._due):
            before = bpc.upper
            if cfg.rounding:
                self._round(master, sol)
            for name in ("restricted_master", "neighborhood", "dive"):
                if bpc._prunable(node.bound) or bpc.remaining() <= 0:
                    break
                if name == "restricted_master" and cfg.restricted_master_heuristic:
                    self._restricted_master(node, master)
                if name == "neighborhood" and cfg.neighborhood:
                    self._neighborhood(rec.x)
                if name == "dive" and cfg.diving != "none":
                    self._dives(node, master, sol)
            first = max(1, cfg.heuristic_frequency)
            self._every = first if root or bpc.upper < before else 2 * self._every
            self._due = bpc.stats.nodes + self._every
        bpc.stats.heuristic_seconds += time.monotonic() - t0

    # ── completing a point ────────────────────────────────────

    def _complete(self, x: np.ndarray, source: str) -> bool:
        """Try ``x``; when the model has continuous variables, also the best point with
        its integers."""
        bpc, rows = self.bpc, self.bpc.ref.rows
        done = bpc.try_point(x, source)
        if np.all(rows.integer) or bpc.remaining() <= 0:
            return done
        key = np.round(x[rows.integer]).tobytes()
        if rows.integer.any():
            if key in self._fixed_seen:
                return done
            self._fixed_seen.add(key)
        y = self._fixed_lp(x) if rows.linear else self._fixed_nlp(x)
        return (y is not None and bpc.try_point(y, source)) or done

    def _linear_rows(self) -> tuple:
        """``(A_ub, b_ub, A_eq, b_eq)`` of the original (linear) model."""
        rows = self.bpc.ref.rows
        if not hasattr(self, "_lp_rows"):
            r, c, v = [], [], []
            for i, row in enumerate(rows.rows):
                r += [i] * row.cols.size
                c += row.cols.tolist()
                v += np.asarray(row.vals).tolist()
            A = sp.csr_matrix((v, (r, c)), shape=(len(rows.rows), rows.n))
            le = np.array([i for i, q in enumerate(rows.rows) if q.sense != "=="], dtype=int)
            eq = np.array([i for i, q in enumerate(rows.rows) if q.sense == "=="], dtype=int)
            sg = np.array([-1.0 if rows.rows[i].sense == ">=" else 1.0 for i in le])
            b = np.array([q.rhs for q in rows.rows])
            self._lp_rows = (
                sp.csr_matrix(sp.diags(sg) @ A[le]) if le.size else None,
                sg * b[le] if le.size else None,
                A[eq] if eq.size else None,
                b[eq] if eq.size else None,
            )
        return self._lp_rows

    def _neighborhood(self, x: np.ndarray, min_fixed: float = 0.3) -> None:
        """The original MILP with the integral part of the master point fixed."""
        from discopt.solvers.lp_backend import get_decomposition_master_solver

        bpc, rows = self.bpc, self.bpc.ref.rows
        if not rows.linear or not rows.integer.any() or bpc.remaining() <= 0:
            return
        fixed = rows.integer & (np.abs(x - np.round(x)) <= 1e-6)
        if fixed.sum() < min_fixed * rows.integer.sum():
            return
        A_ub, b_ub, A_eq, b_eq = self._linear_rows()
        at = np.clip(np.round(x), rows.lb, rows.ub)
        lb, ub = np.where(fixed, at, rows.lb), np.where(fixed, at, rows.ub)
        milp, _ = get_decomposition_master_solver()
        res = milp(
            rows.c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=list(zip(lb.tolist(), ub.tolist())),
            integrality=rows.integer.astype(np.int32),
            time_limit=max(0.1, min(10.0, 0.05 * bpc.cfg.time_limit, bpc.remaining())),
            gap_tolerance=max(1e-6, bpc.cfg.gap_tolerance),
        )
        if res.x is not None:
            self._complete(np.asarray(res.x, dtype=np.float64), "neighborhood")

    def _fixed_lp(self, x: np.ndarray) -> np.ndarray | None:
        from discopt.solvers.lp_backend import get_lp_solver

        rows = self.bpc.ref.rows
        A_ub, b_ub, A_eq, b_eq = self._linear_rows()
        fix = np.round(x)
        lb = np.where(rows.integer, np.clip(fix, rows.lb, rows.ub), rows.lb)
        ub = np.where(rows.integer, lb, rows.ub)
        res = get_lp_solver()(
            rows.c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=list(zip(lb.tolist(), ub.tolist())),
        )
        if res.status != SolveStatus.OPTIMAL or res.x is None:
            return None
        return np.asarray(res.x, dtype=np.float64)

    def _fixed_nlp(self, x: np.ndarray) -> np.ndarray | None:
        """The model with its integers fixed at ``x``, solved for a few seconds."""
        bpc, rows = self.bpc, self.bpc.ref.rows
        m = rows.model.clone()
        off = 0
        for v in m._variables:
            k = int(v.size)
            at = rows.integer[off : off + k]
            if at.any():
                val = np.clip(
                    np.round(x[off : off + k]), rows.lb[off : off + k], rows.ub[off : off + k]
                )
                shape = v.shape or ()
                v.lb = np.where(at, val, np.ravel(v.lb)).reshape(shape)
                v.ub = np.where(at, val, np.ravel(v.ub)).reshape(shape)
            off += k
        res = m.solve(time_limit=max(0.1, min(5.0, 0.1 * bpc.remaining())))
        if res.x is None:
            return None
        return np.concatenate([np.ravel(res.x[v.name]) for v in rows.model._variables]).astype(
            float
        )

    def _assemble(self, chosen: list[tuple[Column, int]], static: np.ndarray) -> np.ndarray | None:
        """Hand columns with multiplicities to the members of their classes."""
        ref = self.bpc.ref
        x = np.zeros(ref.rows.n)
        x[ref.static_cols] = static
        per: list[list[np.ndarray]] = [[] for _ in ref.classes]
        for p, k in chosen:
            per[p.cls] += [p.x] * k
        for cls, pts in zip(ref.classes, per):
            if len(pts) > cls.multiplicity:
                return None
            zero = np.zeros(cls.block.n)
            while len(pts) < cls.multiplicity:
                if not cls.block.linear or cls.block.linear_violation(zero) > 0:
                    return None
                pts.append(zero)
            for cols, pt in zip(cls.members, pts):
                x[cols] = pt
        return x

    # ── rounding ──────────────────────────────────────────────

    def _round(self, master, sol) -> None:
        ref = self.bpc.ref
        b = ref.b.copy()
        K = self.bpc.K.copy()
        chosen: list[tuple[Column, int]] = []
        order = np.argsort(-sol.lam)
        for take_all in (True, False):
            for t in order.tolist():
                p, w = master.columns[t], float(sol.lam[t])
                if p.ray or w <= 1e-9:
                    continue
                k = math.floor(w + 1e-6) if take_all else 1
                k = min(k, int(K[p.cls]))
                while k > 0 and np.any((k * p.a > b + 1e-6)[self._monotone]):
                    k -= 1
                if k > 0:
                    chosen.append((p, k))
                    b -= k * p.a
                    K[p.cls] -= k
        x = self._assemble(chosen, np.round(sol.static, 9))
        if x is not None:
            self._complete(x, "rounding")

    # ── restricted master ─────────────────────────────────────

    def _restricted_master(self, node: "Node", master) -> None:
        from discopt.solvers.lp_backend import get_decomposition_master_solver

        bpc, ref = self.bpc, self.bpc.ref
        cols = [p for p in master.columns if not p.ray and id(p) not in master.blocked]
        if not cols:
            return
        ns, nb = ref.static_cols.size, master.b.size
        L = master._columns_matrix(cols)
        A = sp.csr_matrix(sp.hstack([master.A_static, L]))
        c = np.concatenate([ref.rows.c[ref.static_cols], [p.cost for p in cols]])
        integer = np.concatenate([ref.rows.integer[ref.static_cols], np.ones(len(cols), bool)])
        le = np.array([i for i, s in enumerate(master.sense) if s != "=="], dtype=int)
        eq = np.array(
            [i for i, s in enumerate(master.sense) if s == "=="]
            + list(range(nb, master.rows_total)),
            dtype=int,
        )
        sg = np.array([-1.0 if master.sense[i] == ">=" else 1.0 for i in le])
        rhs = np.concatenate([master.b, master.K])
        ub = [float(ref.classes[p.cls].multiplicity) for p in cols]
        bounds = list(zip(master.static_lb.tolist(), master.static_ub.tolist()))
        bounds += [(0.0, u) for u in ub]
        milp, _ = get_decomposition_master_solver()
        res = milp(
            c,
            A_ub=sp.csr_matrix(sp.diags(sg) @ A[le]) if le.size else None,
            b_ub=sg * rhs[le] if le.size else None,
            A_eq=A[eq],
            b_eq=rhs[eq],
            bounds=bounds,
            integrality=integer.astype(np.int32),
            time_limit=max(0.1, min(10.0, 0.05 * bpc.cfg.time_limit, bpc.remaining())),
            gap_tolerance=max(1e-6, bpc.cfg.gap_tolerance),
        )
        if res.x is None:
            return
        x = np.asarray(res.x)
        take = [(p, int(round(w))) for p, w in zip(cols, x[ns:]) if w > 0.5]
        got = self._assemble(take, x[:ns])
        if got is not None:
            self._complete(got, "restricted_master")

    # ── diving ────────────────────────────────────────────────

    def _dives(self, node: "Node", master, sol) -> None:
        kind = self.bpc.cfg.diving
        tries = 1 if kind != "limited_discrepancy" else 4
        tabu: list[Column] = []
        for _ in range(tries):
            if self.bpc.remaining() <= 0 or self.bpc._prunable(node.bound):
                return
            first = self._dive(node, master, sol, tabu, strong=kind == "strong")
            if first is None:
                return
            tabu = tabu + [first]

    def _dive(self, node: "Node", master, sol, tabu, *, strong: bool) -> Column | None:
        """One dive; returns the first column it fixed by choice."""
        from discopt.decomposition.dantzig_wolfe.solver import Node as NodeType

        bpc = self.bpc
        ref0, K0 = bpc.ref, bpc.K
        banned = {id(p) for p in tabu}
        chosen: list[tuple[Column, int]] = []
        first: Column | None = None
        cur = NodeType(
            node.bound,
            1,
            dict(node.box),
            node.static_lb,
            node.static_ub,
            node.pairs,
            node.rows,
            list(master.columns),
            {},
            {},
        )
        b, K = ref0.b.copy(), K0.copy()
        extra = {id(r): r.rhs for r in (*bpc.cuts, *node.rows)}
        cuts0, spent = bpc.cuts, 0.0
        try:
            for depth in range(int(K0.sum()) + 1):
                if bpc.remaining() <= 0:
                    return first
                rec = recover(bpc.ref, master.columns, sol.lam, sol.static)
                lam = sol.lam
                live = [
                    t
                    for t in range(len(master.columns))
                    if lam[t] > 1e-7 and not master.columns[t].ray
                ]
                if not live:
                    break
                fixed = [(master.columns[t], math.floor(lam[t] + 1e-6)) for t in live]
                fixed = [(p, k) for p, k in fixed if k >= 1]
                all_int = all(abs(lam[t] - round(lam[t])) <= 1e-6 for t in live)
                if all_int or (rec.integral and np.all(K == 1.0)):
                    if all_int:
                        chosen += [(master.columns[t], int(round(lam[t]))) for t in live]
                        x = self._assemble(chosen, sol.static)
                        if x is not None:
                            self._complete(x, "diving")
                    break
                if not fixed:
                    free = [t for t in live if id(master.columns[t]) not in banned]
                    if not free:
                        break
                    free.sort(key=lambda t: (-lam[t], t))
                    pick = free[0]
                    if strong and len(free) > 1:
                        pick = self._strong_pick(cur, master, free[:5], b, K, extra)
                    fixed = [(master.columns[pick], 1)]
                    if first is None:
                        first = master.columns[pick]
                for p, k in fixed:
                    b = b - k * p.a
                    K = K.copy()
                    K[p.cls] -= k
                    for r in (*cuts0, *node.rows):
                        extra[id(r)] -= k * r.value(p)
                chosen += fixed
                if np.any(b[self._monotone] < -1e-6):
                    break
                self._install(cur, b, K, extra, cuts0, node.rows)
                if K.sum() <= 0:
                    x = self._assemble(chosen, np.round(sol.static, 9))
                    if x is not None:
                        self._complete(x, "diving")
                    break
                cur.warm = {}
                cur.columns = list(master.columns)
                st, master, sol = bpc._solve_node(cur, dive=True, max_rounds=10)
                if sol.status != "optimal":
                    break
                spent = sum(k * p.cost for p, k in chosen)
                if sol.value + spent >= bpc.upper - 1e-9:
                    break
        finally:
            bpc.ref, bpc.K, bpc.cuts = ref0, K0, cuts0
            bpc._mat_key = None
        return first

    def _install(self, cur: "Node", b, K, extra, cuts, rows) -> None:
        """Make the solver see the residual problem."""
        bpc = self.bpc
        ref = bpc.ref
        bpc.ref = replace(ref, b=b)
        bpc.K = K
        moved: dict[int, Any] = {}
        for r in (*cuts, *rows):
            if isinstance(r, LinearRow):
                moved[id(r)] = LinearRow(r.coef, r.static, r.sense, extra[id(r)], r.name, r.memo)
            else:
                moved[id(r)] = FeatureRow(r.feature, r.sense, extra[id(r)], r.name, r.memo)
        bpc.cuts = [moved[id(r)] for r in cuts]
        cur.rows = tuple(moved[id(r)] for r in rows)
        # A column that needs more of a row than is left cannot be in an integral solution.
        for g, cls in enumerate(ref.classes):
            lb, ub = cur.box.get(g, (cls.block.lb, cls.block.ub))
            ub = ub.copy()
            M = cls.block.coupling.tocoo()
            use = self._monotone[M.row] & (M.data > 0) & cls.block.integer[M.col]
            room = np.floor(np.maximum(0.0, b[M.row[use]]) / M.data[use] + 1e-6)
            np.minimum.at(ub, M.col[use], room)
            if np.all(lb <= ub):
                cur.box[g] = (lb, ub)

    def _strong_pick(self, cur, master, free, b, K, extra) -> int:
        """The candidate whose fixing raises the restricted master the least."""
        bpc = self.bpc
        best, best_val = free[0], math.inf
        for t in free:
            p = master.columns[t]
            if np.any((p.a > b + 1e-6)[self._monotone]):
                continue
            K1 = K.copy()
            K1[p.cls] -= 1
            m = type(master)(
                replace(bpc.ref, b=b - p.a),
                [
                    replace(r, rhs=r.rhs - r.value(p))
                    if isinstance(r, LinearRow)
                    else replace(r, rhs=r.rhs - r.value(p))
                    for r in master.extra
                ],
                [q for q in master.columns if not np.any((q.a > b - p.a + 1e-6)[self._monotone])],
                static_lb=cur.static_lb,
                static_ub=cur.static_ub,
                multiplicity=K1,
                engine=master.engine,
            )
            s = m.solve(max(0.05, min(5.0, bpc.remaining())))
            if s.status == "optimal" and s.value + p.cost < best_val:
                best, best_val = t, s.value + p.cost
        return int(best)


__all__ = ["Heuristics"]
