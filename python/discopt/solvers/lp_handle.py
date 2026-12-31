"""A persistent LP, edited in place and re-solved warm, with every answer certified.

Many-small-LP workloads (a two-stage stochastic program's recourse, a Benders
subproblem, a parametric sweep) solve one LP many times with only the row or column
bounds changed. ``Model.solve`` pays its whole fixed cost on every one of them --
extraction, classification, the evaluator -- which on the #2706 reproducer is about
8 ms around a 1 ms simplex. :class:`LpHandle` pays it once: the caller hands over
the matrix, edits bounds, and re-solves, starting the Rust simplex from the previous
optimal basis.

Layout (the one :class:`~discopt.solvers.milp_handle.MilpHandle` uses). The rows are
ranged, ``row_lo <= A x <= row_hi``; row ``i`` gets one logical column ``s_i`` with
``A_i x - s_i = 0`` and ``s_i`` boxed ``[row_lo_i, row_hi_i]``. So a row-bound change
is a bound change on a logical, the right-hand side of the standard form stays 0,
and the previous basis stays dual feasible -- which is what lets the dual simplex
re-solve from it in a few pivots. Infinite sides are the Rust LP layer's ``1e20``
sentinel (CLAUDE.md "Key Constraints"); ``±inf`` is accepted and mapped onto it.

What a solve reports is decided as ``Model.solve``'s native LP route decides it
(``solver._solve_lp_matrix``), never on the simplex's word:

* ``optimal`` only when the NS safe bound from the simplex's own dual
  (:func:`~discopt.solvers.lp_milp_highs.certify_lp_dual`) closes the gap, after the
  point passes the same feasibility arbiter (``solver._matrix_solution_feasible``).
  A feasible point the bound does not close is ``feasible``, with the bound reported.
* ``infeasible`` only with a phase-1 proof
  (:func:`~discopt.solvers.lp_milp_highs.phase1_infeasibility_proof`), and
  ``unbounded`` only with an exactly verified ray
  (:func:`~discopt.solvers.lp_milp_highs.primal_ray_verified`). An unproved verdict
  is ``error``, with the reason in :attr:`LpHandleResult.message`.

A warm start that ends anywhere but a certified optimum is retried cold once, so the
basis carried between solves can change how fast an answer comes, never what is
certified.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

#: The Rust LP layer's infinity sentinel.
RUST_INF = 1e20

#: ``solve_lp`` snaps a structural value this close outside its box back onto it
#: (``lp_simplex._BOUND_SNAP_TOL``); the handle does the same, for the same reason.
_BOUND_SNAP_TOL = 1e-3


def _sides(v: Any, size: int, what: str) -> np.ndarray:
    """``v`` as a float vector of ``size`` with ``±inf`` (and beyond) on the sentinel."""
    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 0:
        a = np.full(size, float(a))
    a = a.ravel()
    if a.shape != (size,):
        raise ValueError(f"LpHandle: {what} has shape {a.shape}, expected ({size},)")
    if np.isnan(a).any():
        raise ValueError(f"LpHandle: NaN in {what}")
    return np.clip(a, -RUST_INF, RUST_INF)


@dataclass
class LpHandleResult:
    """One solve of an :class:`LpHandle`, in the minimize sense of its objective.

    ``status`` is ``optimal`` (certified), ``feasible`` (a verified point whose
    optimality the safe bound does not prove), ``infeasible`` or ``unbounded`` (both
    proved), ``time_limit``, ``iteration_limit`` or ``error``.

    ``row_dual[i]`` is the derivative of the objective with respect to row ``i``'s
    active bound and ``col_dual[j]`` the reduced cost ``c_j - A_jᵀ row_dual`` -- the
    ``row_dual``/``col_dual`` convention HiGHS reports. ``bound`` is the NS safe
    lower bound on the optimum (``None`` when there is none).
    """

    status: str
    x: Optional[np.ndarray] = None
    objective: Optional[float] = None
    bound: Optional[float] = None
    row_dual: Optional[np.ndarray] = None
    col_dual: Optional[np.ndarray] = None
    iterations: int = 0
    #: Whether the answer came from the previous basis (``False``: a cold solve,
    #: the first one or a retry).
    warm: bool = False
    #: Why a verdict was not certified, when it was not.
    message: str = ""


class LpHandle:
    """An LP held between solves and edited in place.

    ``min cᵀx + obj_const`` s.t. ``row_lo <= A x <= row_hi``, ``col_lb <= x <= col_ub``.

    A second stage solved once per scenario, only the demand rows changing::

        h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
        for d in demands:
            h.change_row_bounds(demand_rows, d, np.inf)
            r = h.solve()
            if r.status != "optimal":
                ...  # infeasible/unbounded are proved; anything else is not certified
            use(r.objective, r.row_dual)
    """

    def __init__(
        self,
        c: Any,
        A: Any,
        row_lo: Any,
        row_hi: Any,
        col_lb: Any,
        col_ub: Any,
        obj_const: float = 0.0,
    ) -> None:
        from discopt.solvers.lp_milp_highs import StdForm
        from discopt.solvers.lp_simplex import _std_form_csc_arrays

        A = sp.csr_matrix(A, dtype=np.float64)
        A.sum_duplicates()
        m, n = A.shape
        c = np.asarray(c, dtype=np.float64).ravel()
        if c.shape != (n,):
            raise ValueError(f"LpHandle: c has shape {c.shape}, expected ({n},)")
        if not np.all(np.isfinite(c)) or not np.all(np.isfinite(A.data)):
            raise ValueError("LpHandle: c and A must be finite")
        if not np.isfinite(obj_const):
            raise ValueError("LpHandle: obj_const must be finite")
        self.m, self.n = m, n
        self._c = c
        self._obj_const = float(obj_const)
        self._A = A
        self._AT = A.T.tocsr()
        self._row_lo = _sides(row_lo, m, "row_lo")
        self._row_hi = _sides(row_hi, m, "row_hi")
        self._col_lb = _sides(col_lb, n, "col_lb")
        self._col_ub = _sides(col_ub, n, "col_ub")

        # Standard form [A | -I] z = 0, the logicals carrying the row bounds.
        # ``_std_form_csc_arrays`` builds [A | I]; negate the identity part.
        indptr, indices, data = _std_form_csc_arrays(A, m, n)
        data = data.copy()
        data[indptr[n] :] = -1.0
        self._indptr, self._indices, self._data = indptr, indices, data
        self._c_std = np.ascontiguousarray(np.concatenate([c, np.zeros(m)]))
        self._b_std = np.zeros(m)
        a_std = sp.csc_matrix((data, indices, indptr), shape=(m, n + m))
        self._sf = StdForm.from_arrays(
            self._c_std,
            a_std,
            self._b_std,
            np.concatenate([self._col_lb, self._row_lo]),
            np.concatenate([self._col_ub, self._row_hi]),
            obj_const=self._obj_const,
        )
        # The feasibility arbiter reads ranged rows as two one-sided blocks, prepared
        # once: its per-matrix work is most of a check's cost on a small LP.
        from discopt.solver import FeasRows

        self._feas_rows = FeasRows.of(sp.vstack([A, -A], format="csr"))
        self._basis: Optional[tuple[np.ndarray, np.ndarray]] = None

    # ── editing ────────────────────────────────────────────────────────────

    def change_row_bounds(self, rows: Any, lo: Any, hi: Any) -> None:
        """Set ``row_lo[rows] = lo`` and ``row_hi[rows] = hi`` (scalars broadcast)."""
        idx = self._index(rows, self.m, "row")
        self._row_lo[idx] = _sides(lo, idx.size, "row lo")
        self._row_hi[idx] = _sides(hi, idx.size, "row hi")

    def change_col_bounds(self, cols: Any, lo: Any, hi: Any) -> None:
        """Set ``col_lb[cols] = lo`` and ``col_ub[cols] = hi`` (scalars broadcast)."""
        idx = self._index(cols, self.n, "column")
        self._col_lb[idx] = _sides(lo, idx.size, "column lo")
        self._col_ub[idx] = _sides(hi, idx.size, "column hi")

    def reset_basis(self) -> None:
        """Forget the carried basis, so the next solve starts cold."""
        self._basis = None

    @staticmethod
    def _index(sel: Any, size: int, what: str) -> np.ndarray:
        idx = np.arange(size)[sel] if isinstance(sel, slice) else np.asarray(sel)
        idx = np.atleast_1d(idx)
        if idx.dtype == bool:
            if idx.shape != (size,):
                raise ValueError(f"LpHandle: boolean {what} mask must have shape ({size},)")
            return np.flatnonzero(idx)
        if not np.issubdtype(idx.dtype, np.integer):
            raise TypeError(f"LpHandle: {what} indices must be integers")
        idx = idx.ravel().astype(np.int64)
        if idx.size and (idx.min() < -size or idx.max() >= size):
            raise IndexError(f"LpHandle: {what} index out of range")
        return np.where(idx < 0, idx + size, idx)

    # ── solving ────────────────────────────────────────────────────────────

    def solve(
        self,
        time_limit: Optional[float] = None,
        *,
        warm: bool = True,
        gap_tolerance: Optional[float] = None,
        abs_gap_tolerance: Optional[float] = None,
    ) -> LpHandleResult:
        """Solve the LP as it stands, from the previous basis when ``warm`` and one exists.

        ``gap_tolerance``/``abs_gap_tolerance`` widen what counts as ``optimal`` the way
        ``Model.solve``'s do on the native LP route (``solver._native_lp_certified``);
        without them a point is ``optimal`` only at the HiGHS route's certificate
        tolerance.
        """
        t0 = time.perf_counter()
        deadline = None if time_limit is None else t0 + max(0.0, float(time_limit))
        lo = np.concatenate([self._col_lb, self._row_lo])
        hi = np.concatenate([self._col_ub, self._row_hi])
        if np.any(lo > hi):
            # An empty box is decided here: the simplex is never asked about it.
            j = int(np.flatnonzero(lo > hi)[0])
            what = f"column {j}" if j < self.n else f"row {j - self.n}"
            return LpHandleResult(status="infeasible", message=f"{what} has lo > hi")
        sf = dataclasses.replace(self._sf, xl=lo, xu=hi)

        start = self._basis if warm else None
        res = self._attempt(sf, lo, hi, start, deadline, gap_tolerance, abs_gap_tolerance)
        if start is not None and res.status != "optimal" and res.status != "time_limit":
            # The carried basis may only change how fast an answer comes: retry cold.
            res = self._attempt(sf, lo, hi, None, deadline, gap_tolerance, abs_gap_tolerance)
        return res

    def _attempt(
        self,
        sf: Any,
        lo: np.ndarray,
        hi: np.ndarray,
        start: Optional[tuple[np.ndarray, np.ndarray]],
        deadline: Optional[float],
        gap_tolerance: Optional[float],
        abs_gap_tolerance: Optional[float],
    ) -> LpHandleResult:
        from discopt import _timing
        from discopt._rust import solve_lp_warm_csc_py

        kw: dict[str, Any] = {}
        if start is None:
            # The dual simplex from the slack basis, as ``Model.solve`` runs it
            # (``solver._lp_cold_dual_enabled``); the cold primal still follows when
            # the dual is not certified.
            from discopt.solver import _lp_cold_dual_enabled

            kw["cold_dual"] = _lp_cold_dual_enabled()
        if deadline is not None:
            left = deadline - time.perf_counter()
            if left <= 0.0:
                return LpHandleResult(status="time_limit", warm=start is not None)
            kw["time_limit_s"] = left
        with _timing.charge("rust"):
            status, x_full, _obj, iters, cs, bv, dual, ray = solve_lp_warm_csc_py(
                self._c_std,
                self.m,
                self.n + self.m,
                self._indptr,
                self._indices,
                self._data,
                self._b_std,
                np.ascontiguousarray(lo),
                np.ascontiguousarray(hi),
                None if start is None else start[0],
                None if start is None else start[1],
                **kw,
            )
        iters = int(iters)
        warm = start is not None
        if status == "iter_limit" and deadline is not None and time.perf_counter() >= deadline:
            return LpHandleResult(status="time_limit", iterations=iters, warm=warm)
        if warm and status != "optimal":
            # Any other exit from the carried basis is decided by the cold retry
            # (``solve``), not proved from here.
            return LpHandleResult(
                status="error", iterations=iters, warm=warm, message=f"warm exit {status!r}"
            )
        if status == "optimal":
            return self._certify(
                sf, x_full, dual, cs, bv, iters, warm, deadline, gap_tolerance, abs_gap_tolerance
            )
        if status == "unbounded":
            from discopt.solvers.lp_milp_highs import primal_ray_verified

            r = np.asarray(ray, dtype=np.float64)
            if r.shape == (sf.n,) and primal_ray_verified(r, sf, deadline=deadline):
                return LpHandleResult(status="unbounded", iterations=iters, warm=warm)
            return LpHandleResult(
                status="error", iterations=iters, warm=warm, message="unverified ray"
            )
        if status in ("infeasible", "numerical"):
            from discopt.solvers.lp_milp_highs import phase1_infeasibility_proof

            p1_left = None if deadline is None else max(0.0, deadline - time.perf_counter())
            proved, why = phase1_infeasibility_proof(sf, time_limit=p1_left)
            if proved:
                return LpHandleResult(status="infeasible", iterations=iters, warm=warm)
            return LpHandleResult(
                status="error",
                iterations=iters,
                warm=warm,
                message=f"simplex exit {status!r} not proved infeasible: {why}",
            )
        if status == "iter_limit":
            # A deadline exit is reported as ``iter_limit`` short of the pivot cap.
            from discopt.solvers.lp_simplex import _SIMPLEX_DEFAULT_MAX_ITER

            hit_time = deadline is not None and iters < _SIMPLEX_DEFAULT_MAX_ITER
            return LpHandleResult(
                status="time_limit" if hit_time else "iteration_limit",
                iterations=iters,
                warm=warm,
            )
        return LpHandleResult(
            status="error", iterations=iters, warm=warm, message=f"simplex exit {status!r}"
        )

    def _certify(
        self,
        sf: Any,
        x_full: Any,
        dual: Any,
        cs: Any,
        bv: Any,
        iters: int,
        warm: bool,
        deadline: Optional[float],
        gap_tolerance: Optional[float],
        abs_gap_tolerance: Optional[float],
    ) -> LpHandleResult:
        from discopt.solver import _matrix_solution_feasible, _native_lp_certified
        from discopt.solvers._box_bounds import BoxBounds
        from discopt.solvers.lp_milp_highs import certify_lp_dual

        n = self.n
        x = np.asarray(x_full, dtype=np.float64)[:n].copy()
        lb, ub = self._col_lb, self._col_ub
        below = (x < lb) & (x >= lb - _BOUND_SNAP_TOL)
        above = (x > ub) & (x <= ub + _BOUND_SNAP_TOL)
        x[below] = lb[below]
        x[above] = ub[above]
        b_two = np.concatenate([self._row_hi, -self._row_lo])
        if not _matrix_solution_feasible(x, self._feas_rows, b_two, None, None, BoxBounds(lb, ub)):
            return LpHandleResult(
                status="error",
                iterations=iters,
                warm=warm,
                message="the simplex point fails its own constraints",
            )
        y = np.asarray(dual, dtype=np.float64)
        obj = float(self._c @ x) + self._obj_const
        if y.shape != (self.m,) or not np.all(np.isfinite(y)):
            return LpHandleResult(
                status="feasible",
                x=x,
                objective=obj,
                iterations=iters,
                warm=warm,
                message="no finite row dual",
            )
        # The NS bound is over the full point the simplex returned (logicals too):
        # ``certify_lp_dual`` measures the dual against ``obj`` only.
        ns, _prov, why = certify_lp_dual(y, sf, obj, deadline=deadline, margin=False)
        certified = _native_lp_certified(obj, ns, gap_tolerance, abs_gap_tolerance)
        self._basis = (np.asarray(cs).copy(), np.asarray(bv).copy())
        return LpHandleResult(
            status="optimal" if certified else "feasible",
            x=x,
            objective=obj,
            bound=None if ns is None else min(float(ns), obj),
            row_dual=y,
            col_dual=self._c - np.asarray(self._AT @ y).ravel(),
            iterations=iters,
            warm=warm,
            message="" if certified else (why or "the safe bound does not close the gap"),
        )
