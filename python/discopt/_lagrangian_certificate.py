"""Global optimality of a nonconvex quadratic model from one conic and one local solve.

The driver of :mod:`discopt._relax.convexity.lagrangian`, which holds the mathematics, the
soundness argument and the credits, and of :mod:`discopt._relax.convexity.shor`, the
relaxation the multipliers come from.

Here: solve the Shor relaxation, take the rigorous tangent bound of the convex NLP
certificate on the Lagrangian at its multipliers, and run one local NLP from the point the
relaxation suggests. A gap that closes is reported optimal. When the relaxation is
infeasible, its multipliers can prove that the model is. Anything else returns ``None`` and
the spatial search runs as if this had not been tried.

A second route took the multipliers of a local solution of any continuous model
(``DISCOPT_LAGRANGIAN_CONVEX``). It is retired: a default solve certifies nothing more with
it, and it cost large models up to a quarter of their time (``docs/dev/performance-plan.md``
section 266).
"""

from __future__ import annotations

import contextlib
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

#: Share of ``time_limit`` the relaxation and the local NLP may use together.
LAGRANGIAN_SLICE = 0.25
#: Iteration cap of the local NLP: a convergent solve needs far fewer.
LAGRANGIAN_NLP_ITERATIONS = 500
#: Most columns, and most rows, of a model whose Shor relaxation is tried. Reading a larger
#: one takes seconds, and none measured had a relaxation that could be solved.
RELAXATION_MAX_SIZE = 5000
#: The keyword options of ``Model.solve`` that :func:`solve_by_relaxation` honours. A node cap
#: is one: it branches on nothing.
RELAXATION_OPTIONS = frozenset({"ipopt_options", "pounce_options", "max_nodes"})
#: Violation, relative to a row's terms, that an infeasibility proof must survive on every
#: row at once. It is the tolerance a feasible point is accepted with.
INFEASIBILITY_MARGIN = 1e-6
#: How far above the least value the objective has on the box, relative to it, the
#: relaxation's value must be to be worth anything: ten times what it is solved to.
WORTHLESS = 1e-4


class KnownBound(NamedTuple):
    """A proved lower bound on the minimized objective, and the multipliers behind it."""

    value: float
    multipliers: np.ndarray


def shor_certificate_enabled() -> bool:
    """``DISCOPT_SHOR_CERTIFICATE`` (default ON; ``=0`` opts out).

    Try :func:`solve_by_relaxation` first thing in the solve of a nonconvex continuous model
    that is quadratic throughout. On the 571 continuous MINLPLib models not known to be
    convex, at 30 s (``docs/dev/performance-plan.md`` section 242), it certified six more,
    lost none and gave no wrong bound. An attempt that fails after the conic solve costs
    0.02 s at the median and 1.5 s at most (section 266).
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
    stop_at: float = -np.inf,
    deadline: Optional[float] = None,
) -> float:
    """The best lower bound on the minimized objective that ``multipliers`` support.

    Valid for every feasible point whatever ``x`` and ``multipliers`` are; ``-inf`` when the
    Lagrangian built from them is not proved convex. It is the outward-rounded tangent bound
    at ``x``, then at Newton steps towards the minimizer of ``L``.

    Stops at the first bound that reaches ``stop_at``, and does not finish computing one
    that cannot, so a value below ``stop_at`` is a valid bound but not the best one. By
    default both are computed. ``deadline`` (a ``time.perf_counter()`` instant) is polled
    between them.
    """
    from discopt import solver as _s
    from discopt._relax.convexity.lagrangian import fold_charge

    x = np.clip(np.asarray(x, dtype=np.float64), lb, ub)
    lo, hi = _s._certificate_box(x, lb, ub, implied_box)
    cons = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64).ravel()
    grad = np.asarray(evaluator.evaluate_gradient(x), dtype=np.float64)
    if not (np.all(np.isfinite(cons)) and np.all(np.isfinite(grad))):
        return float(-np.inf)
    lam = np.asarray(multipliers, dtype=np.float64).ravel()
    lam = np.where(((lam > 0) & (cu < 1e19)) | ((lam < 0) & (cl > -1e19)), lam, 0)

    def _bound(supports: list) -> float:
        # The repair moves multipliers, and ``M(lam)`` with them: ``free_repair=False``.
        b = _s._rigorous_bound_parts(
            evaluator, x, lam, cons, grad, lo, hi, cl, cu, None, [], supports, free_repair=False
        )[0]
        if not np.isfinite(b):
            return float(-np.inf)
        charge = fold_charge(structure, lam, lo, hi, limit=b - stop_at)
        return float(-np.inf) if charge is None else float(np.nextafter(b - charge, -np.inf))

    best = _bound([])
    if (np.isfinite(stop_at) and best >= stop_at) or (
        deadline is not None and time.perf_counter() > deadline
    ):
        return best
    supports = _s._newton_support_points(evaluator, x, lam, cons, grad, lo, hi, cl, cu, None)
    return max(best, _bound(supports)) if supports else best


def certify(
    model: "Model",
    evaluator: Any,
    nlp_result: Any,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    gap_tolerance: float,
    known: KnownBound,
) -> Any:
    """``known`` as a ``solver._ConvexNLPCertificate`` for the NLP's point.

    ``None`` when the point is infeasible or the bound does not close the gap to its
    objective ``f(x)``. No other multipliers are tried, the NLP's own included: those of the
    relaxation are the best there are.
    A bound can sit above ``f(x)`` by what the violations at ``x`` are worth,
    ``sum |lam_i| viol_i``, and is then reported as ``f(x)``. Further above than that it
    contradicts its premises: logged as an error and refused.
    """
    from discopt import solver as _s
    from discopt._relax.primal_heuristics import _check_constraint_feasibility

    x = np.asarray(nlp_result.x, dtype=np.float64).ravel()
    if not _check_constraint_feasibility(evaluator, x):
        return None
    f_x = float(evaluator.evaluate_objective(x))
    if not np.isfinite(f_x):
        return None
    cl, cu = (np.asarray(b, np.float64) for b in _s._infer_constraint_bounds(model, evaluator))
    cons = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64).ravel()
    viol = np.maximum(np.maximum(cl - cons, cons - cu), 0.0)
    box_viol = np.maximum(np.maximum(np.asarray(lb) - x, x - np.asarray(ub)), 0.0)
    slope = np.abs(np.asarray(evaluator.evaluate_gradient(x), dtype=np.float64))
    allowed = 2.0 * float(np.abs(known.multipliers) @ viol + slope @ box_viol)
    if known.value > f_x + allowed + 1e-9 * (1.0 + abs(f_x)):
        logger.error(
            "Lagrangian certificate: bound %.12g exceeds the feasible value %.12g by more "
            "than the point's violation explains; refusing it. Please report this model.",
            known.value,
            f_x,
        )
        return None
    bound = min(known.value, f_x)
    logger.info("Lagrangian certificate: bound %.10g at local optimum %.10g", bound, f_x)
    if not _s._gap_values_converged(f_x, bound, gap_tolerance, _s._certificate_abs_gap_tol()):
        return None
    return _s._ConvexNLPCertificate(0.0, 0.0, bound=bound)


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
    time_limit: float, t_start: float, deterministic: bool
) -> Iterator[tuple[float, Optional[float]]]:
    """``(limit, deadline)`` of the step's :data:`LAGRANGIAN_SLICE` of ``time_limit``.

    ``limit`` counts from ``t_start``; ``deadline`` is that instant, ``None`` when infinite,
    and is in force for the solver's own stops inside. Under ``deterministic`` there is no
    slice, and the iteration caps alone bound the work.
    """
    from discopt import solver as _s
    from discopt.solver_tuning import current, saturate_role2

    limit = float(time_limit)
    if not (deterministic or current().deterministic):
        share = saturate_role2(LAGRANGIAN_SLICE * time_limit, LAGRANGIAN_SLICE)
        limit = min(limit, (time.perf_counter() - t_start) + share)
    deadline = t_start + limit if np.isfinite(limit) else None
    token = _s._ROLE1_DEADLINE.set(deadline)
    try:
        yield limit, deadline
    finally:
        _s._ROLE1_DEADLINE.reset(token)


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
    that there is no feasible point.

    Most relaxations are not tight. It gives up on one at the first sign of that:

    * no row is quadratic, so no multiplier can mend the objective's curvature;
    * the relaxation has no finite value, or none better than the least value the objective
      has anywhere on the box, which the search starts from (:data:`WORTHLESS`);
    * the Lagrangian at the multipliers is not proved convex, so there is no bound.
    """
    from discopt import solver as _s

    columns = sum(int(v.size) for v in model._variables)
    if max(columns, model.num_constraints) > RELAXATION_MAX_SIZE:
        return None
    if not _s._is_pure_continuous(model):
        return None
    if time.perf_counter() - t_start >= float(time_limit):
        return None
    with _slice(time_limit, t_start, deterministic) as (limit, deadline):
        return _settle(
            model,
            limit,
            deadline,
            ipopt_options,
            t_start,
            nlp_solver,
            gap_tolerance=gap_tolerance,
            abs_gap_tolerance=abs_gap_tolerance,
        )


def _settle(
    model: "Model",
    limit: float,
    deadline: Optional[float],
    ipopt_options: Optional[dict],
    t_start: float,
    nlp_solver: str,
    *,
    gap_tolerance: float,
    abs_gap_tolerance: Optional[float],
) -> "Optional[SolveResult]":
    """:func:`solve_by_relaxation` on a model of its size and kind, inside its slice."""
    from discopt import solver as _s
    from discopt._relax.convexity import lagrangian, shor
    from discopt.modeling.core import SolveResult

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
        least = _objective_range(model, lo, hi)[0]
        if np.isfinite(least) and relaxed.value <= least + WORTHLESS * (1.0 + abs(least)):
            logger.info(
                "Shor relaxation: its value %.6g says no more than the box, %.6g",
                relaxed.value,
                least,
            )
            return None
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
        # An eigenvalue iteration did not converge: no proof.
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
        # A bound derived from the rows takes multiplier away from them.
        tighten_bounds=False,
        abs_gap_tol=abs_gap_tolerance,
        lagrangian=partial(
            certify,
            model,
            gap_tolerance=gap_tolerance,
            known=KnownBound(bound, relaxed.multipliers),
        ),
    )
    if result.status != "optimal":
        return None
    result.algorithm_route = (
        f"lagrangian-convex: Shor relaxation and single {nlp_solver} NLP solve (nonconvex "
        "model, Lagrangian proved convex at the relaxation's multipliers)"
    )
    return result
