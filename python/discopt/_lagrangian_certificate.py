"""Global optimality of a nonconvex continuous model from one local solve.

The driver of :mod:`discopt._relax.convexity.lagrangian`, which holds the mathematics, the
soundness argument and the credits: the idea is from Zhang :cite:`Zhang2026Agentic`, the
Lagrangian and quadratic optimality results from the literature cited there.

Here: one local NLP on the model as posed, then the rigorous tangent bound of the convex
NLP certificate, taken on a Lagrangian that is convex at the multipliers found. A gap it
closes is reported optimal. Anything else returns ``None`` and the spatial search runs as
if this had not been tried.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

if TYPE_CHECKING:
    from discopt._relax.convexity.lagrangian import LagrangianStructure
    from discopt.modeling.core import Model, SolveResult

logger = logging.getLogger("discopt.solver")

#: Share of ``time_limit`` the curvature proofs and the local NLP may use together.
LAGRANGIAN_SLICE = 0.25
#: Iteration cap of the local NLP: a convergent solve needs far fewer.
LAGRANGIAN_NLP_ITERATIONS = 500
#: Most active rows for :func:`_multipliers_on_rows`: each step of its active-set method is
#: a dense least-squares solve, and it cannot be interrupted.
REFIT_MAX_ROWS = 300


def lagrangian_convex_enabled() -> bool:
    """``DISCOPT_LAGRANGIAN_CONVEX`` (default OFF; ``=1`` turns it on).

    Try the Lagrangian convexity certificate on a pure-continuous model that was not
    proved convex, before the spatial search. Its panel (``docs/dev/performance-plan.md``
    section 239) certified 78 models against 71 with no wrong bound. It is off because a
    model it does not certify pays for the attempt (``powerflow0039r`` ends with a looser
    bound) and the gain is in two families; the owner's sign-off on that would turn it on.
    """
    import os

    raw = os.environ.get("DISCOPT_LAGRANGIAN_CONVEX", "0").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("", "0", "false", "no", "off"):
        return False
    raise ValueError(f"DISCOPT_LAGRANGIAN_CONVEX={raw!r} is not recognized (0|1)")


def _multipliers_on_rows(
    evaluator: Any,
    x: np.ndarray,
    lam: np.ndarray,
    cons: np.ndarray,
    grad: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
) -> Optional[np.ndarray]:
    """``lam`` with what the active variable bounds carry moved onto the rows, or ``None``.

    Presolve turns a row such as ``e^2 + f^2 <= 1.21`` with ``f = 0`` into the bound
    ``e <= 1.1``. Both are then active, the split of the multiplier between them is
    arbitrary, and whatever the bound takes is curvature missing from ``M(lam)``:
    measured on MINLPLib ``powerflow0009r``, a charge of 33 against 5e-7. The fit is a
    sign-constrained least squares over the active rows that asks for a zero slope on
    every column, at a weight of 1e-5 where the bound can still take the rest.
    """
    import scipy.sparse as sp

    from discopt import solver as _s
    from discopt._dual_recovery import ACTIVE_TOL, bounded_least_squares

    held = (x - lo <= ACTIVE_TOL * (1.0 + np.abs(x))) | (hi - x <= ACTIVE_TOL * (1.0 + np.abs(x)))
    at_hi = np.abs(cu - cons) <= ACTIVE_TOL * (1.0 + np.abs(np.where(np.isfinite(cu), cu, 0.0)))
    at_lo = np.abs(cons - cl) <= ACTIVE_TOL * (1.0 + np.abs(np.where(np.isfinite(cl), cl, 0.0)))
    rows = np.flatnonzero(at_hi | at_lo)
    if not 0 < rows.size <= REFIT_MAX_ROWS or not np.any(held):
        return None
    base = np.zeros_like(lam)
    base[rows] = lam[rows]
    jac = sp.csr_matrix(_s._cert_jacobian(evaluator, x, cons.size, x.size))[rows]
    slope = grad + np.asarray(jac.T @ base[rows]).ravel()
    if not np.any(np.abs(slope[held]) > 1e-9 * (1.0 + float(np.max(np.abs(grad), initial=0.0)))):
        return None
    weight = np.where(held, 1e-5, 1.0)
    A = (sp.diags(weight) @ jac.T).toarray()  # noqa: N806
    low = np.where(at_lo[rows], -np.inf, 0.0) - base[rows]
    high = np.where(at_hi[rows], np.inf, 0.0) - base[rows]
    fit = bounded_least_squares(A, -weight * slope, low, high)
    if not np.all(np.isfinite(fit.x)):
        return None
    out = base.copy()
    out[rows] = base[rows] + fit.x
    return np.where((out > 0.0) & at_hi | (out < 0.0) & at_lo, out, 0.0)


def lagrangian_bound(
    structure: "LagrangianStructure",
    evaluator: Any,
    x: np.ndarray,
    multipliers: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    *,
    implied_box: Optional[tuple[np.ndarray, np.ndarray]] = None,
    region: Any = None,
    stop_at: float = -np.inf,
    deadline: Optional[float] = None,
) -> float:
    """The best lower bound on the minimized objective that ``multipliers`` support.

    Valid for every feasible point whatever ``x`` and ``multipliers`` are; ``-inf`` when
    no Lagrangian built from them is proved convex. Tries the row-by-row test first, then
    the quadratics together. Each takes the outward-rounded tangent bound at ``x`` and at
    Newton steps towards the minimizer of ``L``; the second also tries the multipliers of
    :func:`_multipliers_on_rows`.

    Stops at the first bound that reaches ``stop_at``, and does not finish computing one
    that cannot, so a value below ``stop_at`` is a valid bound but not the best one. By
    default every candidate is computed. ``deadline`` (a ``time.perf_counter()`` instant)
    is polled between candidates.
    ``lb``/``ub`` must lie inside the declared box, where the curvature proofs hold.
    """
    from discopt import solver as _s
    from discopt._relax.convexity.lagrangian import convex_sides, fold_charge

    x = np.clip(np.asarray(x, dtype=np.float64), lb, ub)
    if region is not None:
        if not region.contains(x):
            logger.info("Lagrangian certificate: the point is outside the proof region")
            return float(-np.inf)
        implied_box = _s._intersect_implied_boxes(implied_box, (region.lo, region.hi))
    lo, hi = _s._certificate_box(x, lb, ub, implied_box)
    cons = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64).ravel()
    grad = np.asarray(evaluator.evaluate_gradient(x), dtype=np.float64)
    if not (np.all(np.isfinite(cons)) and np.all(np.isfinite(grad))):
        return float(-np.inf)

    best = float(-np.inf)
    token = _s._CERT_PROOF_REGION.set(region)
    try:
        for fold in (False, True):
            if fold and not structure.can_fold:
                continue
            if not fold and structure.objective not in (0, 1):
                continue
            cl_r, cu_r = convex_sides(structure, cl, cu, fold=fold)
            lam0 = np.asarray(multipliers, dtype=np.float64).ravel()
            lam0 = np.where(((lam0 > 0) & (cu_r < 1e19)) | ((lam0 < 0) & (cl_r > -1e19)), lam0, 0)

            def _bound(lam: np.ndarray, supports: list) -> float:
                b = _s._rigorous_bound_parts(
                    evaluator,
                    x,
                    lam,
                    cons,
                    grad,
                    lo,
                    hi,
                    cl_r,
                    cu_r,
                    None,
                    [],
                    supports,
                    # The repair moves multipliers, and ``M(lam)`` with them.
                    free_repair=not fold,
                )[0]
                if not fold or not np.isfinite(b):
                    return float(b)
                charge = fold_charge(structure, lam, lo, hi, limit=b - stop_at)
                if charge is None:
                    return float(-np.inf)
                return float(np.nextafter(b - charge, -np.inf))

            def _newton(lam: np.ndarray) -> list:
                return _s._newton_support_points(
                    evaluator, x, lam, cons, grad, lo, hi, cl_r, cu_r, None
                )

            def _done(bound: float) -> bool:
                return (np.isfinite(stop_at) and bound >= stop_at) or (
                    deadline is not None and time.perf_counter() > deadline
                )

            best = max(best, _bound(lam0, []))
            if _done(best):
                return best
            supports = _newton(lam0)
            if supports:
                best = max(best, _bound(lam0, supports))
                if _done(best):
                    return best
            if not fold:
                continue
            lam = _multipliers_on_rows(evaluator, x, lam0, cons, grad, lo, hi, cl_r, cu_r)
            if lam is not None:
                best = max(best, _bound(lam, _newton(lam)))
                if _done(best):
                    return best
    finally:
        _s._CERT_PROOF_REGION.reset(token)
    return best


def certify(
    structure: "LagrangianStructure",
    model: "Model",
    evaluator: Any,
    nlp_result: Any,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    gap_tolerance: float,
    deadline: Optional[float] = None,
) -> Any:
    """:func:`lagrangian_bound` as a ``solver._ConvexNLPCertificate`` for the NLP's point.

    ``None`` when the point is infeasible or the bound does not close the gap to its
    objective ``f(x)``. The bound can sit above ``f(x)`` by what the violations at ``x``
    are worth, ``sum |lam_i| viol_i``, and is then reported as ``f(x)``. Further above
    than that it contradicts its premises: logged as an error and refused.
    """
    from discopt import solver as _s
    from discopt._relax.primal_heuristics import _check_constraint_feasibility

    if nlp_result.multipliers is None or not np.all(np.isfinite(nlp_result.multipliers)):
        return None
    x = np.asarray(nlp_result.x, dtype=np.float64).ravel()
    lam = np.asarray(nlp_result.multipliers, dtype=np.float64).ravel()
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    if not _check_constraint_feasibility(evaluator, x):
        return None
    f_x = float(evaluator.evaluate_objective(x))
    if not np.isfinite(f_x):
        return None
    refuse, region = _s._termwise_certificate_region(model, x.size)
    if refuse:
        return None
    cl, cu = (np.asarray(b, np.float64) for b in _s._infer_constraint_bounds(model, evaluator))
    cons = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64).ravel()
    viol = np.maximum(np.maximum(cl - cons, cons - cu), 0.0)
    box_viol = np.maximum(np.maximum(lb - x, x - ub), 0.0)
    slope = np.abs(np.asarray(evaluator.evaluate_gradient(x), dtype=np.float64))
    abs_tol = _s._certificate_abs_gap_tol()
    try:
        bound = lagrangian_bound(
            structure,
            evaluator,
            x,
            lam,
            lb,
            ub,
            cl,
            cu,
            implied_box=_s._fbbt_implied_box(model, x.size),
            region=region,
            stop_at=f_x - max(abs_tol, gap_tolerance * abs(f_x)),
            deadline=deadline,
        )
    except np.linalg.LinAlgError as exc:
        # An eigenvalue or least-squares iteration did not converge: no proof.
        logger.info("Lagrangian certificate: declined (%s)", exc)
        return None
    allowed = 2.0 * float(np.abs(lam) @ viol + slope @ box_viol) + 1e-9 * (1.0 + abs(f_x))
    if bound > f_x + allowed:
        logger.error(
            "Lagrangian certificate: bound %.12g exceeds the feasible value %.12g by more than "
            "the point's violation explains; refusing it. Please report this model.",
            bound,
            f_x,
        )
        return None
    bound = min(bound, f_x)
    logger.info("Lagrangian certificate: bound %.10g at local optimum %.10g", bound, f_x)
    if not _s._gap_values_converged(f_x, bound, gap_tolerance, abs_tol):
        return None
    return _s._ConvexNLPCertificate(0.0, 0.0, bound=bound)


def solve_by_lagrangian(
    model: "Model",
    time_limit: float,
    ipopt_options: Optional[dict],
    t_start: float,
    nlp_solver: str,
    *,
    initial_point: Optional[np.ndarray],
    warm_start: Optional[dict],
    gap_tolerance: float,
    abs_gap_tolerance: Optional[float],
) -> "Optional[SolveResult]":
    """``model`` solved to proved global optimality by one local NLP, or ``None``.

    The proofs and the NLP share :data:`LAGRANGIAN_SLICE` of ``time_limit``. Under
    ``deterministic`` there is no slice, and the iteration cap alone bounds the NLP.
    """
    from discopt import solver as _s
    from discopt._relax.convexity import lagrangian, termwise
    from discopt.solver_tuning import current, saturate_role2

    limit = float(time_limit)
    if time.perf_counter() - t_start >= limit:
        return None
    if not current().deterministic:
        share = saturate_role2(LAGRANGIAN_SLICE * time_limit, LAGRANGIAN_SLICE)
        limit = min(limit, (time.perf_counter() - t_start) + share)
    deadline = t_start + limit if np.isfinite(limit) else None
    # The curvature walk records the region its proofs hold on; the search that runs when
    # this declines must find the record its own classification left.
    region = model.__dict__.get(termwise._REGION_ATTR)
    # The certificate's exact repair stops at the solve's deadline; here that is the slice.
    token = _s._ROLE1_DEADLINE.set(deadline)
    try:
        evaluator = _s._make_evaluator(model)
        sizes = getattr(evaluator, "_constraint_flat_sizes", None)
        if sizes is None:
            return None
        structure = lagrangian.analyze(model, [int(k) for k in sizes], deadline=deadline)
        if structure is None:
            return None
        result = _s._solve_continuous(
            model,
            limit,
            {"max_iter": LAGRANGIAN_NLP_ITERATIONS, **(ipopt_options or {})},
            t_start,
            nlp_solver,
            initial_point=initial_point,
            warm_start=warm_start,
            gap_tolerance=gap_tolerance,
            certify_convex=True,
            # A bound derived from the rows takes multiplier away from them, and with it
            # curvature from ``M(lam)``.
            tighten_bounds=False,
            abs_gap_tol=abs_gap_tolerance,
            lagrangian=structure,
        )
    finally:
        _s._ROLE1_DEADLINE.reset(token)
        if region is None:
            termwise.clear_proof_use(model)
        else:
            model.__dict__[termwise._REGION_ATTR] = region
    return result if result is not None and result.status == "optimal" else None
