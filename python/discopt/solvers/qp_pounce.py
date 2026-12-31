"""POUNCE QP solver: solve a convex quadratic program through the pure-Rust IPM.

This is the QP backend: discopt's QP path is HiGHS-free (issue #359), so
``solve_qp`` here is the sole matrix-form continuous-QP engine. It follows the
shared QP contract (signature + ``QPResult`` with HiGHS-convention duals).
Differences, all inherent to an interior-point backend:

- **No integrality**: POUNCE has no branch & bound, so ``integrality`` with
  any integer entries raises ``ValueError`` (the model-level seam keeps MIQPs
  on the self-hosted B&B path).
- **Convex Q assumed**: an IPM converges to a KKT point; for indefinite ``Q``
  that is only a local solution. The model-level dispatch already gates this
  path on detected convexity.
- On a degenerate optimal face the primal/dual is the analytic center, not a
  vertex (objective matches); there is no basis.

The objective is ``0.5 * x^T Q x + c^T x`` (the shared QP convention): the
callbacks expose gradient ``Q x + c``, the constant linear Jacobian, and the
constant Hessian ``obj_factor * Q`` (lower triangle).

Status mapping, dual sign reconciliation (Ipopt ``mult_g`` is the negation of
the HiGHS shadow-price convention), and the elastic Phase-1 infeasibility
certificate (roadmap P0.2) are shared with :mod:`discopt.solvers.lp_pounce` —
the Phase-1 probe only involves the linear constraints and the box, so it is
objective-independent and applies to QPs unchanged.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from discopt import _timing
from discopt._one_thread import factor_options
from discopt.solvers import QPResult, SolveStatus, pounce_option_defaults
from discopt.solvers._dense_rows import tree_options
from discopt.solvers.lp_pounce import (
    _INF,
    _LP_STATUS_MAP,
    PHASE1_INFEASIBLE,
    PHASE1_UNDECIDED,
    POUNCE_AVAILABLE,
    PounceKKTError,
    _build_certificate,
    _certify_unbounded_ray,
    _interior_start,
    _jac_triplets,
    _phase1_min_violation,
    _phase1_verdict,
    _simplex_feasibility_verdict,
    _stack_constraints,
    _to_dense,
    finite_bound_threshold,
)

logger = logging.getLogger(__name__)

#: :func:`_independent_rows`: a unit-norm row whose pivoted-QR diagonal is below this
#: fraction of the largest one depends on the rows already chosen.
_RANK_TOL = 1e-9
#: Largest violation of a left-out dependent row, relative to its activity. The kept
#: rows are held to ``constr_viol_tol = 1e-8``, so a consistent row is met to about that.
_LEFT_OUT_ROW_TOL = 1e-7
#: The row choice factors a dense matrix; past this many entries (200 MB) it is not
#: attempted and the engine reports the problem as it did before.
_RANK_MAX_ENTRIES = 25_000_000


class _QPCallbacks:
    """cyipopt/POUNCE callbacks for ``min 0.5 x^T Q x + c^T x`` + linear rows.

    The Jacobian is constant; the Hessian of the Lagrangian is the constant
    ``obj_factor * Q`` (constraints are linear, so they contribute nothing).
    """

    def __init__(self, Q: np.ndarray, c: np.ndarray, A: np.ndarray) -> None:
        self._Q = Q
        self._c = c
        self._A = A
        self._m, self._n = A.shape
        # Only the exact structural nonzeros are declared (row-major, as before).
        # Declaring every ``m*n`` Jacobian entry and the whole lower triangle of
        # ``Q`` made POUNCE factor a dense KKT system: on COPS ``torsion`` (a
        # convex QP with two single-variable rows per cell) peak RSS went 0.22 GB
        # -> 2.13 GB from 144 to 484 variables and 1,024 variables were OOM-killed
        # at 15 GB. An exact zero contributes nothing to the Jacobian or the
        # Hessian, so omitting it changes no value the solver sees.
        self._jac_rows, self._jac_cols, self._jac_flat = _jac_triplets(A)
        self._hess_rows, self._hess_cols = np.nonzero(np.tril(Q))
        self._hess_vals = Q[self._hess_rows, self._hess_cols].astype(np.float64)

    def objective(self, x: np.ndarray) -> float:
        return float(0.5 * x @ self._Q @ x + self._c @ x)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._Q @ x + self._c, dtype=np.float64)

    def constraints(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._A @ x, dtype=np.float64)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        return self._jac_flat

    def jacobianstructure(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._jac_rows, self._jac_cols

    def hessian(self, x: np.ndarray, lagrange: np.ndarray, obj_factor: float) -> np.ndarray:
        return obj_factor * self._hess_vals

    def hessianstructure(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._hess_rows, self._hess_cols


def solve_qp(
    Q: np.ndarray,
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_eq: Optional[np.ndarray] = None,
    bounds: Optional[List[Tuple[float, float]]] = None,
    integrality: Optional[np.ndarray] = None,
    time_limit: Optional[float] = None,
    gap_tolerance: float = 1e-4,
    x0: Optional[np.ndarray] = None,
    options: Optional[dict] = None,
    certificate: bool = False,
    solve_report: bool = False,
) -> QPResult:
    """Solve ``min 0.5 x^T Q x + c^T x`` s.t. linear constraints via POUNCE.

    Follows the shared QP contract for the pure-continuous case; ``bounds``
    default to ``(-inf, +inf)`` per variable.

    ``certificate`` is retained for contract compatibility but no longer gates
    anything: since #1319 the elastic Phase-1 cross-check is **mandatory** before
    any ``INFEASIBLE`` is returned, so every infeasible exit carries its witness.

    ``solve_report=True`` attaches POUNCE's ``pounce.solve-report/v1`` document for
    the main QP solve as ``QPResult.solve_report`` (#1534). The elastic Phase-1 and
    recession-ray probes are separate problems and are not part of it.

    Raises:
        ImportError: If POUNCE is not installed.
        ValueError: On inconsistent dimensions, or any integer-marked variable (no MIQP support).
    """
    if not POUNCE_AVAILABLE:
        raise ImportError(
            "pounce is required for this backend. Install it with:\n  pip install pounce-solver"
        )
    if integrality is not None and np.any(np.asarray(integrality) == 1):
        raise ValueError(
            "qp_pounce.solve_qp is a continuous QP solver; integrality is not "
            "supported (MIQPs go through HiGHS or the B&B path)."
        )

    # ``Q`` is dense on this callback path (``A`` is CSR from ``_stack_constraints``
    # since #1917); a sparse ``Q`` is densified through ``_to_dense`` rather than
    # ``np.asarray``, which would wrap it in a 0-d object array.
    Q_arr = _to_dense(Q)
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = len(c_arr)
    if Q_arr.shape != (n, n):
        raise ValueError(f"Q has shape {Q_arr.shape} but c has {n} elements")

    # ---- variable bounds (shared QP contract default: free variables) -------
    if bounds is not None:
        if len(bounds) != n:
            raise ValueError(f"bounds has {len(bounds)} entries but c has {n} elements")
        lb = np.array([b[0] for b in bounds], dtype=np.float64)
        ub = np.array([b[1] for b in bounds], dtype=np.float64)
    else:
        lb = np.full(n, -_INF, dtype=np.float64)
        ub = np.full(n, _INF, dtype=np.float64)
    _bound_inf = finite_bound_threshold()
    lb = np.where(lb <= -_bound_inf, -_INF, lb)
    ub = np.where(ub >= _bound_inf, _INF, ub)

    # ---- stacked linear constraints ------------------------------------------
    A, cl, cu = _stack_constraints(A_ub, b_ub, A_eq, b_eq, n)
    m = A.shape[0]
    n_ineq = A_ub.shape[0] if (A_ub is not None and b_ub is not None) else 0

    if x0 is None:
        x0 = _interior_start(lb, ub)
    x0 = np.asarray(x0, dtype=np.float64).ravel()

    # The QP point is checked by the SAME #850 guard (``_matrix_solution_feasible``,
    # via ``solver._solve_qp_matrix``), so it takes the shared POUNCE baseline like
    # every other entry point — see solvers.pounce_option_defaults. Measured on 18
    # convex QPs (n=5..20, data scale 1e2..1e4): guard trips 4 -> 0 (#940).
    # A caller's explicit options still win.
    opts: dict[str, Any] = pounce_option_defaults()
    if options:
        opts.update(options)
    if time_limit is not None:
        opts.setdefault("max_wall_time", float(time_limit))

    # POUNCE refuses more equality rows than free variables outright
    # (``Not_Enough_Degrees_Of_Freedom``), although such rows can be consistent.
    kept = _independent_rows(A, cl, cu, lb, ub)
    if kept is None:
        result = _solve_qp_core(
            Q_arr, c_arr, A, cl, cu, lb, ub, x0, opts, solve_report=solve_report
        )
    else:
        result = _solve_qp_core(
            Q_arr, c_arr, A[kept], cl[kept], cu[kept], lb, ub, x0, opts, solve_report=solve_report
        )
        result = _restore_rows(result, A, cl, cu, kept)

    # ---- infeasibility certificate (roadmap P0.2; same logic as lp_pounce) ---
    # Constraints are linear, so the elastic Phase-1 LP is a Farkas disambiguation
    # regardless of the quadratic objective. UNBOUNDED is included because Ipopt
    # codes 3/4 (too-small direction / diverging iterates) cannot distinguish an
    # unbounded QP from an infeasible one — Phase-1 settles it.
    #
    # INFEASIBLE (raw Ipopt code 2) is included for the same reason ``lp_pounce``
    # includes it: on badly-conditioned huge-magnitude-bound problems the barrier
    # method raises code 2 from numerical failure with no real infeasibility
    # behind it (#1309). This branch was left unconverted when the LP one was
    # fixed, so the DEFAULT QP route still certified a false 'infeasible' on a
    # trivially feasible model (#1319 part 2).
    if m > 0 and result.status in (
        SolveStatus.ITERATION_LIMIT,
        SolveStatus.ERROR,
        SolveStatus.UNBOUNDED,
        SolveStatus.INFEASIBLE,
    ):
        phase1 = _phase1_min_violation(A, cl, cu, lb, ub, opts)
        verdict = (
            _phase1_verdict(phase1.slacks, cl, cu, phase1.row_activity)
            if phase1 is not None
            else PHASE1_UNDECIDED
        )
        if verdict == PHASE1_UNDECIDED:
            # #1336: and this route is where giving up cost the most. A QP has no
            # second engine to degrade to, so an unanswerable Phase-1 became a bare
            # ``error`` -- on a model ``main`` calls ``infeasible``, correctly,
            # by trusting exactly the raw code 2 that #1309/#1319 exist to stop
            # trusting. The constraint system is LINEAR even here, so the exact
            # simplex settles it and the answer comes back with a proof instead.
            verdict = _simplex_feasibility_verdict(A, cl, cu, lb, ub)
        if verdict == PHASE1_INFEASIBLE:
            return QPResult(
                status=SolveStatus.INFEASIBLE,
                iterations=result.iterations,
                wall_time=result.wall_time,
                solve_report=result.solve_report,
                infeasibility_certificate=(
                    _build_certificate(phase1.slacks, n_ineq) if phase1 is not None else None
                ),
            )
        if verdict == PHASE1_UNDECIDED:
            # Undecided is not feasible. Falling through would let the ray check
            # certify UNBOUNDED for what may be an INFEASIBLE QP -- the same false
            # certificate the LP path guards against here. No second QP engine
            # exists (#359), so ERROR is the honest outcome.
            logger.debug(
                "POUNCE QP Phase-1 was undecided (violation above the rhs floor "
                "but under the row-activity roundoff floor); reporting ERROR "
                "rather than certifying anything from it."
            )
            return QPResult(
                status=SolveStatus.ERROR,
                iterations=result.iterations,
                wall_time=result.wall_time,
                solve_report=result.solve_report,
            )
        if result.status == SolveStatus.INFEASIBLE:
            # POUNCE's own code-2 verdict did NOT survive the Phase-1 check, so the
            # linear system is actually feasible and the label is a numerical
            # failure. There is no second QP engine to degrade to, so report ERROR:
            # ``solver._solve_qp`` turns that into an honest ``error`` rather than
            # a certified false 'infeasible' (CLAUDE.md §1).
            logger.debug(
                "POUNCE QP reported INFEASIBLE (Ipopt code 2) but the elastic "
                "Phase-1 LP found no data-significant constraint violation, so the "
                "feasible region is nonempty; reporting ERROR rather than "
                "certifying a false 'infeasible' (#1319)."
            )
            return QPResult(
                status=SolveStatus.ERROR,
                iterations=result.iterations,
                wall_time=result.wall_time,
                solve_report=result.solve_report,
            )

    # Same reasoning as the LP path (see lp_pounce._certify_unbounded_ray): Ipopt
    # codes 3/4 report a stalled or diverging iteration, not a ray, so UNBOUNDED
    # survives only when a genuine improving recession direction is exhibited.
    # Passing ``Q`` adds the ``Qd = 0`` rows that make the test exact for a convex
    # QP — along ``d`` the objective is ``½t²·d'Qd + t·(c'd + x'Qd)``, so it can
    # only fall without bound when ``d'Qd = 0``, equivalently ``Qd = 0`` for PSD
    # ``Q``. Spelled out here rather than reusing the LP wrapper because the result
    # type differs and the quadratic term has to be threaded through (#940).
    if result.status == SolveStatus.UNBOUNDED and not _certify_unbounded_ray(
        c_arr, A, cl, cu, lb, ub, opts, Q=Q_arr
    ):
        return QPResult(
            status=SolveStatus.ERROR,
            iterations=result.iterations,
            wall_time=result.wall_time,
            solve_report=result.solve_report,
        )

    return result


def _independent_rows(
    A: sp.spmatrix, cl: np.ndarray, cu: np.ndarray, lb: np.ndarray, ub: np.ndarray
) -> Optional[np.ndarray]:
    """Row indices to solve with when the equality rows outnumber the free variables.

    Every inequality row, and a maximal set of equality rows that is linearly
    independent over the free variables (pivoted QR). ``None`` when the equality rows
    do not outnumber them: the engine takes the problem as it is.
    """
    equality = np.flatnonzero(cl == cu)
    free = np.flatnonzero(lb < ub)
    if equality.size <= free.size or equality.size * free.size > _RANK_MAX_ENTRIES:
        return None
    rank = 0
    pivots = np.zeros(0, dtype=np.int64)
    if free.size:
        dense = sp.csr_matrix(A)[equality][:, free].toarray()
        norms = np.linalg.norm(dense, axis=1)
        dense /= np.where(norms > 0.0, norms, 1.0)[:, None]
        _, R, pivots = scipy.linalg.qr(dense.T, mode="economic", pivoting=True)
        diag = np.abs(np.diag(R))
        rank = int(np.sum(diag > _RANK_TOL * diag[0])) if diag.size and diag[0] > 0 else 0
    return np.sort(np.concatenate([np.flatnonzero(cl != cu), equality[pivots[:rank]]]))


def _restore_rows(
    result: QPResult, A: sp.spmatrix, cl: np.ndarray, cu: np.ndarray, kept: np.ndarray
) -> QPResult:
    """``result`` of the problem on the ``kept`` rows, as a result for all of them.

    A left-out row gets multiplier 0, which keeps the point stationary, and the point
    must satisfy it: if it does not, the rows are inconsistent and the result is an
    ``ERROR``, which the caller settles with its infeasibility check.
    """
    if result.status != SolveStatus.OPTIMAL or result.x is None:
        return result
    rows = sp.csr_matrix(A)
    activity = np.asarray(rows @ result.x).ravel()
    scale = 1.0 + np.asarray(abs(rows) @ np.abs(result.x)).ravel()
    left_out = np.ones(rows.shape[0], dtype=bool)
    left_out[kept] = False
    if np.any((np.abs(activity - cl) > _LEFT_OUT_ROW_TOL * scale)[left_out]):
        return QPResult(
            status=SolveStatus.ERROR,
            iterations=result.iterations,
            wall_time=result.wall_time,
            solve_report=result.solve_report,
        )
    duals = np.zeros(rows.shape[0], dtype=np.float64)
    if result.dual_values is not None:
        duals[kept] = result.dual_values
    return dataclasses.replace(result, dual_values=duals)


def solve_qp_kkt(
    Q: np.ndarray,
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    x_l: np.ndarray,
    x_u: np.ndarray,
    options: Optional[dict] = None,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``min 0.5 xᵀQx + cᵀx  s.t.  A x = b,  x_l ≤ x ≤ x_u`` and return the
    interior-point KKT point ``(obj, x, y, z_l, z_u)``.

    Same sign convention as :func:`discopt.solvers.lp_pounce.solve_lp_kkt`:
    stationarity ``Qx + c − Aᵀy − z_l + z_u = 0`` with ``z_l, z_u ≥ 0``, so
    ``y = −mult_g``, ``z_l = mult_x_L``, ``z_u = mult_x_U``. All-equality form
    only (the differentiable QP layer feeds ``A_eq``/``b_eq``).
    """
    if not POUNCE_AVAILABLE:
        raise ImportError(
            "pounce is required for this backend. Install it with:\n  pip install pounce-solver"
        )
    import pounce

    Q_arr = np.asarray(Q, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = c_arr.size
    A_arr = (
        np.asarray(A, dtype=np.float64).reshape(-1, n)
        if A is not None
        else np.empty((0, n), dtype=np.float64)
    )
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    m = A_arr.shape[0]

    lb = np.asarray(x_l, dtype=np.float64).ravel().copy()
    ub = np.asarray(x_u, dtype=np.float64).ravel().copy()
    _bound_inf = finite_bound_threshold()
    lb = np.where(lb <= -_bound_inf, -_INF, lb)
    ub = np.where(ub >= _bound_inf, _INF, ub)

    cl = b_arr.copy()
    cu = b_arr.copy()
    x0 = _interior_start(lb, ub)

    opts: dict[str, Any] = pounce_option_defaults()
    if options:
        opts.update(options)

    callbacks = _QPCallbacks(Q_arr, c_arr, A_arr)
    opts.update(tree_options(n, m, callbacks.jacobianstructure()[1], opts))
    opts.update(factor_options(n, m, opts))
    problem = pounce.Problem(n=n, m=m, problem_obj=callbacks, lb=lb, ub=ub, cl=cl, cu=cu)
    for key, value in opts.items():
        try:
            if isinstance(value, (np.floating, float)):
                problem.add_option(key, float(value))
            elif isinstance(value, (np.integer, int)):
                problem.add_option(key, int(value))
            else:
                problem.add_option(key, value)
        except (TypeError, ValueError, RuntimeError):
            pass

    with _timing.charge("pounce"):
        x, info = problem.solve(x0)
    # The differentiable QP layer linearizes the KKT system here, so a
    # non-converged solve would yield silently wrong gradients. Fail loudly.
    status_code = info.get("status", -100)
    if status_code not in (0, 1):
        raise PounceKKTError(
            f"solve_qp_kkt did not converge (Ipopt status {status_code}); "
            "the KKT point is non-stationary and would give invalid gradients."
        )
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    mult_g = np.asarray(info.get("mult_g", np.zeros(m)), dtype=np.float64).ravel()
    z_l = np.asarray(info.get("mult_x_L", np.zeros(n)), dtype=np.float64).ravel()
    z_u = np.asarray(info.get("mult_x_U", np.zeros(n)), dtype=np.float64).ravel()
    if mult_g.size != m:
        mult_g = np.zeros(m)
    if z_l.size != n:
        z_l = np.zeros(n)
    if z_u.size != n:
        z_u = np.zeros(n)
    y = -mult_g
    obj = float(info.get("obj_val", 0.5 * x_arr @ Q_arr @ x_arr + c_arr @ x_arr))
    return obj, x_arr, y, z_l, z_u


def _solve_qp_core(
    Q: np.ndarray,
    c: np.ndarray,
    A: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    x0: np.ndarray,
    opts: dict,
    solve_report: bool = False,
) -> QPResult:
    """Single POUNCE entry point for the QP; mirrors lp_pounce._solve_core."""
    import pounce

    n = len(c)
    m = A.shape[0]
    callbacks = _QPCallbacks(Q, c, A)
    opts = {**opts, **tree_options(n, m, callbacks.jacobianstructure()[1], opts)}
    opts.update(factor_options(n, m, opts))
    problem = pounce.Problem(n=n, m=m, problem_obj=callbacks, lb=lb, ub=ub, cl=cl, cu=cu)
    for key, value in opts.items():
        try:
            if isinstance(value, (np.floating, float)):
                problem.add_option(key, float(value))
            elif isinstance(value, (np.integer, int)):
                problem.add_option(key, int(value))
            else:
                problem.add_option(key, value)
        except (TypeError, ValueError, RuntimeError):
            pass

    t0 = time.perf_counter()
    report = None
    with _timing.charge("pounce"):
        if solve_report:
            from discopt.solvers._pounce_report import solve_with_report

            x, info, report = solve_with_report(problem, x0)
        else:
            x, info = problem.solve(x0)
    wall_time = time.perf_counter() - t0

    status = _LP_STATUS_MAP.get(info.get("status", -100), SolveStatus.ERROR)
    iters = int(info.get("iter_count", 0))

    if status != SolveStatus.OPTIMAL:
        return QPResult(status=status, iterations=iters, wall_time=wall_time, solve_report=report)

    x_arr = np.asarray(x, dtype=np.float64)
    obj = float(info.get("obj_val", 0.5 * x_arr @ Q @ x_arr + c @ x_arr))
    dual = info.get("mult_g", None)
    # Same sign reconciliation as lp_pounce: Ipopt multipliers are the
    # negation of the HiGHS shadow-price convention QPResult documents.
    dual_values = -np.asarray(dual, dtype=np.float64) if dual is not None and len(dual) else None
    mult_l = np.asarray(info.get("mult_x_L", []), dtype=np.float64)
    mult_u = np.asarray(info.get("mult_x_U", []), dtype=np.float64)
    reduced_costs = (mult_l - mult_u) if mult_l.size and mult_u.size else None
    # Final KKT residual, when POUNCE reports one. Lets a POUNCE-first QP default
    # detect an unconverged "optimal" (issue #145) and degrade to HiGHS rather
    # than return a drifted objective. ``final_unscaled_kkt_error`` is preferred
    # (the M1-fixed unscaled residual, pounce#174) when present; ``final_kkt_error``
    # (scaled) is the fallback available in released 0.6.0.
    _kkt = info.get("final_unscaled_kkt_error", info.get("final_kkt_error", None))
    kkt_error = float(_kkt) if _kkt is not None else None

    return QPResult(
        status=status,
        x=x_arr,
        objective=obj,
        dual_values=dual_values,
        reduced_costs=reduced_costs,
        node_count=0,
        iterations=iters,
        wall_time=wall_time,
        kkt_error=kkt_error,
        solve_report=report,
    )
