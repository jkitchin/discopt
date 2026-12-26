"""Global optimality of a nonconvex continuous model from one local solve.

The driver of :mod:`discopt._relax.convexity.lagrangian`, which holds the mathematics, the
soundness argument and the credits: the idea is from Zhang :cite:`Zhang2026Agentic`, the
Lagrangian and quadratic optimality results from the literature cited there.

Here: one local NLP on the model as posed, then the rigorous tangent bound of the convex
NLP certificate, taken on a Lagrangian that is convex at the multipliers found. A gap it
closes is reported optimal. Anything else returns ``None`` and the spatial search runs as
if this had not been tried.

On a model that is quadratic throughout, the Shor relaxation comes first
(:mod:`discopt._relax.convexity.shor`). Its multipliers are the best there are, so the
bound at them does not depend on the local solver, and the point recovered from it is a
better start. When it is infeasible, its multipliers can prove that the model is.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import time
from functools import partial
from typing import TYPE_CHECKING, Any, Iterator, NamedTuple, Optional

import numpy as np

if TYPE_CHECKING:
    from discopt._relax.convexity.lagrangian import LagrangianStructure
    from discopt._relax.convexity.shor import ShorSolution
    from discopt.modeling.core import Model, SolveResult

logger = logging.getLogger("discopt.solver")

#: Share of ``time_limit`` the curvature proofs and the local NLP may use together.
LAGRANGIAN_SLICE = 0.25
#: Iteration cap of the local NLP: a convergent solve needs far fewer.
LAGRANGIAN_NLP_ITERATIONS = 500
#: Most active rows for :func:`_multipliers_on_rows`: each step of its active-set method is
#: a dense least-squares solve, and it cannot be interrupted.
REFIT_MAX_ROWS = 300
#: Most columns, and most rows, of a model whose Shor relaxation is tried. Reading a larger
#: one takes seconds, and none measured had a relaxation that could be solved.
RELAXATION_MAX_SIZE = 5000
#: The keyword options of ``Model.solve`` that :func:`solve_by_relaxation` honours. A node cap
#: is one: it branches on nothing.
RELAXATION_OPTIONS = frozenset({"ipopt_options", "pounce_options", "max_nodes"})
#: Violation, relative to a row's terms, that an infeasibility proof must survive on every
#: row at once. It is the tolerance a feasible point is accepted with.
INFEASIBILITY_MARGIN = 1e-6

#: Whether :func:`solve_by_relaxation` has judged the model of the solve on the stack and
#: left its gap open. ``Model.solve`` restores it on return.
RELAXATION_JUDGED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "discopt_relaxation_judged", default=False
)


class KnownBound(NamedTuple):
    """A proved lower bound on the minimized objective, and the multipliers behind it."""

    value: float
    multipliers: np.ndarray


def shor_certificate_enabled() -> bool:
    """``DISCOPT_SHOR_CERTIFICATE`` (default ON; ``=0`` opts out).

    Try :func:`solve_by_relaxation` first thing in the solve of a nonconvex continuous model
    that is quadratic throughout. On the 571 continuous MINLPLib models not known to be
    convex, at 30 s (``docs/dev/performance-plan.md`` section 242), it certified six more,
    lost none and gave no wrong bound. An attempt that fails costs 0.01 s at the median, 4.4 s
    at most.
    """
    import os

    raw = os.environ.get("DISCOPT_SHOR_CERTIFICATE", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"DISCOPT_SHOR_CERTIFICATE={raw!r} is not recognized (0|1)")


def honours_options(options: dict[str, Any]) -> bool:
    """Whether :func:`solve_by_relaxation` would drop none of the caller's ``options`` unread.

    Any other option set away from its default is for ``solver.solve_model``, which refuses
    the bad and the retired ones; an answer from here would hide that. A name it does not
    know counts as set.
    """
    import inspect

    from discopt.solver import solve_model

    left = {k: v for k, v in options.items() if k not in RELAXATION_OPTIONS}
    if not left:
        return True
    known = inspect.signature(solve_model).parameters
    for name, value in left.items():
        default = known[name].default if name in known else inspect.Parameter.empty
        if value is not default and (type(value) is not type(default) or value != default):
            return False
    return True


def lagrangian_convex_enabled() -> bool:
    """``DISCOPT_LAGRANGIAN_CONVEX`` (default OFF; ``=1`` turns it on).

    Try :func:`solve_by_lagrangian` before the spatial search of a continuous model that was
    not proved convex. It is an opt-in because of what a failed attempt costs. On the 571
    models of section 242 it certified the four ``torsion`` models that nothing else does
    and lost none, but on the 34 large models where it takes over 1 s of a 30 s limit the
    search ended with a worse point or bound 14 times and a better one once. Giving up early
    on those, or a second family that needs it, would change that.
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
    known: Optional[KnownBound] = None,
    deadline: Optional[float] = None,
) -> Any:
    """:func:`lagrangian_bound` as a ``solver._ConvexNLPCertificate`` for the NLP's point.

    ``None`` when the point is infeasible or the bound does not close the gap to its
    objective ``f(x)``. ``known`` is tried before the bound at the NLP's own multipliers.
    A bound can sit above ``f(x)`` by what the violations at ``x`` are worth,
    ``sum |lam_i| viol_i``, and is then reported as ``f(x)``. Further above than that it
    contradicts its premises: logged as an error and refused.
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

    def _judge(bound: float, multipliers: np.ndarray) -> Any:
        """The certificate at ``bound``, ``None`` when it is open or ``False`` when refused."""
        allowed = 2.0 * float(np.abs(multipliers) @ viol + slope @ box_viol)
        if bound > f_x + allowed + 1e-9 * (1.0 + abs(f_x)):
            logger.error(
                "Lagrangian certificate: bound %.12g exceeds the feasible value %.12g by more "
                "than the point's violation explains; refusing it. Please report this model.",
                bound,
                f_x,
            )
            return False
        bound = min(bound, f_x)
        logger.info("Lagrangian certificate: bound %.10g at local optimum %.10g", bound, f_x)
        if not _s._gap_values_converged(f_x, bound, gap_tolerance, abs_tol):
            return None
        return _s._ConvexNLPCertificate(0.0, 0.0, bound=bound)

    if known is not None:
        verdict = _judge(known.value, known.multipliers)
        if verdict is not None:
            return verdict or None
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
    return _judge(bound, lam) or None


def _objective_range(model: "Model", lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
    """An interval enclosure of the minimized objective over the flat box ``[lo, hi]``."""
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval
    from discopt.modeling.core import ObjectiveSense

    box, at = {}, 0
    for v in model._variables:
        box[v] = Interval(
            lo[at : at + v.size].reshape(v.shape), hi[at : at + v.size].reshape(v.shape)
        )
        at += v.size
    assert model._objective is not None
    got = evaluate_interval(model._objective.expression, model, box)
    low, high = float(np.min(got.lo)), float(np.max(got.hi))
    return (low, high) if model._objective.sense == ObjectiveSense.MINIMIZE else (-high, -low)


def proves_infeasible(
    structure: "LagrangianStructure",
    model: "Model",
    evaluator: Any,
    ray: "ShorSolution",
    lb: np.ndarray,
    ub: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    implied_box: Optional[tuple[np.ndarray, np.ndarray]],
    *,
    deadline: Optional[float] = None,
) -> bool:
    """Whether the multipliers of ``ray`` prove that ``model`` has no feasible point.

    :func:`lagrangian_bound` holds for every feasible point, so if it exceeds the largest
    value the objective takes anywhere on a box that contains them all, there are none.
    ``ray`` is scaled up until it can. The proof is rigorous whatever ``ray`` is.

    A model that misses feasibility by rounding only is not called infeasible: the bound
    must still exceed that value when every row is relaxed by
    :data:`INFEASIBILITY_MARGIN` times the largest its terms can be on the box.
    """
    import scipy.sparse as sp

    from discopt import solver as _s

    lo, hi = _s._certificate_box(ray.support, lb, ub, implied_box)
    low, high = _objective_range(model, lo, hi)
    size = np.maximum(np.abs(lo), np.abs(hi))
    lam = ray.multipliers * (1e3 * (1.0 + high - low))
    if not (np.isfinite(high - low) and np.all(np.isfinite(lam))):
        return False
    used = np.flatnonzero(lam)
    # At ``x = 0`` the Jacobian of a quadratic row is its linear part. It only sizes the
    # margin below, so its rounding does not matter to the proof.
    jac = sp.csr_matrix(abs(_s._cert_jacobian(evaluator, np.zeros(lb.size), cl.size, lb.size)))
    jac.eliminate_zeros()
    terms = 1.0 + np.abs(np.where(lam > 0.0, cu, np.where(lam < 0.0, cl, 0.0)))
    terms = terms + np.asarray(jac @ np.where(size < 1e19, size, np.inf)).ravel()
    for r in used:
        part = structure.row_quads.get(int(r))
        if part is not None:
            i, j = np.nonzero(part.Q)
            terms[r] += float(np.sum(size[part.idx[i]] * np.abs(part.Q[i, j]) * size[part.idx[j]]))
    slack = INFEASIBILITY_MARGIN * float(np.abs(lam[used]) @ terms[used])
    if not np.isfinite(slack):
        return False
    bound = lagrangian_bound(
        structure,
        evaluator,
        ray.support,
        lam,
        lb,
        ub,
        cl,
        cu,
        implied_box=implied_box,
        stop_at=high + slack,
        deadline=deadline,
    )
    logger.info(
        "Lagrangian certificate: feasible values are above %.6g and at most %.6g (margin %.3g)",
        bound,
        high,
        slack,
    )
    return bound > high + slack


@contextlib.contextmanager
def _slice(
    model: "Model", time_limit: float, t_start: float, deterministic: bool = False
) -> Iterator[Optional[tuple[float, Optional[float]]]]:
    """``(limit, deadline)`` of a route's :data:`LAGRANGIAN_SLICE` of ``time_limit``.

    ``limit`` counts from ``t_start``; ``deadline`` is that instant, ``None`` when infinite.
    Yields ``None`` when no time is left. Under ``deterministic`` there is no slice, and the
    iteration caps alone bound the work.
    """
    from discopt import solver as _s
    from discopt._relax.convexity import termwise
    from discopt.solver_tuning import current, saturate_role2

    limit = float(time_limit)
    if time.perf_counter() - t_start >= limit:
        yield None
        return
    if not (deterministic or current().deterministic):
        share = saturate_role2(LAGRANGIAN_SLICE * time_limit, LAGRANGIAN_SLICE)
        limit = min(limit, (time.perf_counter() - t_start) + share)
    deadline = t_start + limit if np.isfinite(limit) else None
    # The curvature walk records the region its proofs hold on; the search that runs when
    # this declines must find the record its own classification left.
    region = model.__dict__.get(termwise._REGION_ATTR)
    # The certificate's exact repair stops at the solve's deadline; here that is the slice.
    token = _s._ROLE1_DEADLINE.set(deadline)
    try:
        yield limit, deadline
    finally:
        _s._ROLE1_DEADLINE.reset(token)
        if region is None:
            termwise.clear_proof_use(model)
        else:
            model.__dict__[termwise._REGION_ATTR] = region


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

    ``None`` too when :func:`solve_by_relaxation` has judged this solve's model: no
    multipliers do better than the ones it tried.
    """
    from discopt import solver as _s
    from discopt._relax.convexity import lagrangian

    if RELAXATION_JUDGED.get():
        return None
    with _slice(model, time_limit, t_start) as budget:
        if budget is None:
            return None
        limit, deadline = budget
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
            lagrangian=partial(certify, structure, model, gap_tolerance=gap_tolerance),
        )
    return result if result.status == "optimal" else None


def solve_by_relaxation(
    model: "Model",
    time_limit: float,
    ipopt_options: Optional[dict],
    t_start: float,
    nlp_solver: str,
    *,
    gap_tolerance: float,
    abs_gap_tolerance: Optional[float],
    deterministic: bool = False,
) -> "Optional[SolveResult]":
    """``model``, quadratic throughout, settled by its Shor relaxation, or ``None``.

    The relaxation gives the multipliers, and with them a proved bound. Then either one
    local NLP, from the point the relaxation suggests, meets the bound, or the bound proves
    that there is no feasible point. Sets :data:`RELAXATION_JUDGED` when the relaxation
    answered but the gap stays open.
    """
    from discopt import solver as _s
    from discopt._relax.convexity import lagrangian, shor
    from discopt.modeling.core import SolveResult

    columns = sum(int(v.size) for v in model._variables)
    if max(columns, model.num_constraints) > RELAXATION_MAX_SIZE:
        return None
    if not _s._is_pure_continuous(model):
        return None
    with _slice(model, time_limit, t_start, deterministic) as budget:
        if budget is None:
            return None
        limit, deadline = budget
        if not lagrangian.nonconvex_quadratic(model, deadline=deadline):
            return None
        # Linear rows added in bulk are not in ``_constraints`` yet. The search moves them
        # there for any nonlinear model; everything below reads them there too.
        model._materialize_builder_linear_rows()
        evaluator = _s._make_evaluator(model)
        sizes = getattr(evaluator, "_constraint_flat_sizes", None)
        if sizes is None:
            return None
        structure = lagrangian.analyze_quadratic(model, [int(k) for k in sizes], deadline=deadline)
        if structure is None:
            return None
        lb, ub = (np.asarray(b, dtype=np.float64) for b in evaluator.variable_bounds)
        cl, cu = (np.asarray(b, np.float64) for b in _s._infer_constraint_bounds(model, evaluator))
        implied = _s._fbbt_implied_box(model, lb.size)
        lo, hi = _s._certificate_box(np.clip(np.zeros(lb.size), lb, ub), lb, ub, implied)
        relaxed = shor.shor_solution(
            structure,
            evaluator,
            lb,
            ub,
            cl,
            cu,
            size=np.maximum(np.abs(lo), np.abs(hi)),
            deadline=deadline,
        )
        if relaxed is None:
            return None
        try:
            if relaxed.infeasible:
                if not proves_infeasible(
                    structure, model, evaluator, relaxed, lb, ub, cl, cu, implied, deadline=deadline
                ):
                    return None
                wall_time = time.perf_counter() - t_start
                return SolveResult(
                    status="infeasible",
                    **_s._presolve_infeasible_fields("the multipliers of its Shor relaxation"),
                    wall_time=wall_time,
                    gap_certified=True,
                    jax_time=0.0,
                    python_time=wall_time,
                )
            bound = lagrangian_bound(
                structure,
                evaluator,
                relaxed.support,
                relaxed.multipliers,
                lb,
                ub,
                cl,
                cu,
                implied_box=implied,
                deadline=deadline,
            )
        except np.linalg.LinAlgError as exc:
            logger.info("Lagrangian certificate: declined (%s)", exc)
            return None
        if not np.isfinite(bound):
            return None
        result = _s._solve_continuous(
            model,
            limit,
            {"max_iter": LAGRANGIAN_NLP_ITERATIONS, **(ipopt_options or {})},
            t_start,
            nlp_solver,
            initial_point=relaxed.start,
            gap_tolerance=gap_tolerance,
            certify_convex=True,
            tighten_bounds=False,
            abs_gap_tol=abs_gap_tolerance,
            lagrangian=partial(
                certify,
                structure,
                model,
                gap_tolerance=gap_tolerance,
                known=KnownBound(bound, relaxed.multipliers),
            ),
        )
    if result.status != "optimal":
        RELAXATION_JUDGED.set(True)
        return None
    result.algorithm_route = (
        f"lagrangian-convex: Shor relaxation and single {nlp_solver} NLP solve (nonconvex "
        "model, Lagrangian proved convex at the relaxation's multipliers)"
    )
    return result
