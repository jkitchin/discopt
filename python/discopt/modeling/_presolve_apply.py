"""Solve the presolved model, not the original (``DISCOPT_PRESOLVE_APPLY``).

discopt's Rust presolve finds reductions a reference solver applies, but the solve
consumed only the tightened *bounds*: the relaxation is built from the Python model,
which never saw them. This module closes the loop: ``ModelRepr.shrink``
(``crates/discopt-core/src/presolve/shrink.rs``, #2892) runs bound propagation, drops
implied and parallel rows, probes integer columns and substitutes, to a fixed point.
Its substitution pass (``presolve/substitute.rs``) ports SCIP's linear-constraint
aggregations:

* doubleton aggregation, ``x = m * y + q`` from a two-column equality, substituted
  out of every row and the objective (``SCIPaggregateVars``), integer ``x`` included
  when integrality stays implied (``y`` integer, ``m`` and ``q`` integral);
* multi-aggregation of a column that occurs in no other row (``convertLongEquality``):
  the equality becomes bounds on its remaining terms.

The route:

1. build the model's ``ModelRepr`` and shrink it to a fixed point;
2. rebuild a Python model from the reduced repr and solve **that** (a nested
   ``Model.solve``, so every route and guard applies to it);
3. lift its point through the postsolve chain into the original columns and verify
   it on the ORIGINAL model (rows, bounds, integrality and the objective:
   :func:`~discopt.validation.feasibility.verify_point`, the #772 false-primal
   guard);
4. report the reduced solve's bound unchanged.

Exactness. Propagated bounds, dropped rows and probing results are implied by the
original rows and box and need no postsolve (``shrink.rs``, "Exactness"). The
substitution is an equivalence up to one sound relaxation: each eliminated
column is ``x = c * y + o``, a constant, or (multi-aggregation) an affine form in
surviving columns; a doubleton's box is transferred exactly onto ``y`` (rounded
inward for an integer ``y``, which takes only integral values), a multi-aggregated
column's box becomes the replacement rows, its defining row holds by construction,
and the objective is rewritten, not dropped. The relaxation: a merged coefficient
that cancels to round-off (``|a| <= 1e-12`` times its parts) is dropped, and a row
left with no terms is removed when its constant relation holds. Dropping a term or
a row only enlarges the reduced feasible set, so the reduced model's proven bound
is still a bound on the original, and its optimum is the original's up to that
round-off (``hda`` was declared infeasible when ``4.2e-17 * a == 0`` was read as a
fixing). Two checks guard the lift: before the solve, the two objectives (and
senses) must agree at one lifted probe point, which covers a reduced solve that
returns a bound without a point; after it, the lifted point is verified on the
original and its objective must match the reduced one. A mismatch either time
means the transform was not exact here, and the route falls back to solving the
original (it returns ``None``).

History. A route of this shape (``DISCOPT_PRESOLVE_SUBSTITUTE``, #844/#888) was
retired in #1388: on the in-repo corpus it gained nothing and loosened ``hda``'s
bound by three orders of magnitude. The panel population could not show a gain
(53 of 66 instances had nothing to substitute), and the looseness had a cause
found since: an affine substitution into a nonlinear term puts the source column in
twice, and interval arithmetic widens every enclosure through it (on ``st_e32`` an
``exp`` argument went to [-2747, 2740] and the native kernel refused the model).
``substitute.rs`` now eliminates by an affine map only columns that occur in linear
positions alone, or that share no row with their source where either is nonlinear.
See performance-plan §154 and §236.3.

Default ON (``DISCOPT_PRESOLVE_APPLY=0`` opts out); see :func:`apply_enabled`.
"""

from __future__ import annotations

import functools
import logging
import os
import time
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from discopt import _setup_clock

if TYPE_CHECKING:
    from discopt.modeling.core import Model, SolveResult

logger = logging.getLogger(__name__)

FLAG = "DISCOPT_PRESOLVE_APPLY"

#: Share of the remaining time limit the build may take. A sweep that would start
#: later does not run (the chain so far is still exact). Without it the build took
#: 42 s of a 30 s limit on MINLPLib acopf_caseactivsg25k_qcqp (15 passes). 10%, not the
#: earlier 25%, since the pass probes (#2892): five of 495 models used up any budget, and
#: the gastrans582 models need 0.3 s.
_BUILD_SHARE = 0.10

#: Share of the reduced solve's limit that must be left for a point the original
#: refuses to be answered by solving the original rather than withheld.
_RESOLVE_SHARE = 0.10
#: The route runs only when the pass removes at least this share of the model's
#: scalar columns: the property that selected its graduation panel (264 MINLPLib
#: instances, performance-plan §154.4). Below it (about 320 MINLPLib instances) it
#: was never measured, and kall_congruentcircles_c51 (1 of 14 columns) went from
#: under 20k nodes to 514k.
_MIN_REDUCTION = 0.10

#: Substitution sweeps of the substitution-only pass: it saturates in two on the
#: instances measured for #888.
_MAX_SWEEPS = 8
#: Its share of the remaining time limit, and that of the convexity check behind it.
_SUBSTITUTE_SHARE = 0.25
_CONVEX_CHECK_SHARE = 0.05
#: A discrete model with at least this many scalar columns whose substituted model is
#: proven convex is only substituted (#2895): no propagated bounds are stored and no
#: implied rows dropped. See :func:`_substituted_convex`.
_CONVEX_MIN_COLUMNS = 1000


def apply_enabled() -> bool:
    """The route is default ON; ``DISCOPT_PRESOLVE_APPLY=0`` solves the model as written.

    Its first panel (performance-plan §154.4) failed CLAUDE.md §5 bar 1 on
    ann_fermentation_exp, so the owner shipped it OFF (2026-12-13). That loss was
    fixed (§155), the pass became the full presolve loop, and on the §236.3 panel (203
    models, 20 s, 2 reps) it had 0 wrong answers, no certificate lost in both reps,
    and certified 127 -> 135 and 130 -> 135. The owner turned it on (2026-12-25).

    The same day #2895 had made it default for large convex discrete models only, since
    ``gastrans135`` (40 s) certified 6 of 6 without the substitutions and 3 of 6 with
    them. With the full pass it certifies 3 of 3 either way (§236.5).
    """
    return os.environ.get(FLAG, "1").strip().lower() not in ("0", "false", "off", "no")


def _decline_reason(model: "Model") -> Optional[str]:
    """What the reduced model cannot carry, or ``None``. ``model_from_repr`` rebuilds
    plain rows and an objective only, so declared logic, lowerings and fast-API
    state decline (the same list as the components route's)."""
    from discopt.modeling.core import Constraint

    if model._objective is None:
        return "no objective"
    if any(type(c) is not Constraint for c in model._constraints):
        return "declared logic (indicator, disjunction, SOS or logical) rows"
    for attr in (
        "_complementarities",
        "_if_else_auxes",
        "_piecewise_domains",
        "_simplex_lowerings",
        "_gdp_factory_disjunctions",
        "_builder_linear_blocks",
        "_lowered_complementarities",
    ):
        if getattr(model, attr, None):
            return f"model carries {attr}"
    if getattr(model, "_builder_linear_objective", None) is not None:
        return "fast-API linear objective"
    if getattr(model, "_builder_quadratic_objective", None) is not None:
        return "fast-API quadratic objective"
    # LP and MILP go to engines with their own presolve that also return duals and
    # sensitivities the lifted result would drop. QP keeps the route: on the six
    # panel QPs it certified in both arms, faster on two (performance-plan §154.4).
    from discopt._relax.problem_classifier import ProblemClass, classify_problem

    if classify_problem(model) in (ProblemClass.LP, ProblemClass.MILP):
        return "LP/MILP: its engine presolves and reports duals"
    return None


def _deterministic(solve_args: dict[str, Any]) -> bool:
    """Whether the caller asked for ``deterministic``: the keyword, the tuning
    object, or ``DISCOPT_DETERMINISTIC``. The route runs before ``solve_model``
    publishes the tuning scope, so ``solver._role2_*`` cannot see it yet."""
    from discopt.solver_tuning import deterministic_active

    tuning = solve_args.get("tuning")
    return bool(
        solve_args.get("deterministic")
        or getattr(tuning, "deterministic", False)
        or deterministic_active()
    )


def _role2_build_budget(share: float, left: float, deterministic: bool) -> float:
    """The build's wall budget: ``share`` of what is left, a role-2 slice (#912,
    #1187), since it decides how many substitution sweeps run and so which reduced
    model is solved. Under ``deterministic`` it is ``left``, the solve's own role-1
    remainder: the pass then ends on its own work limits (``ShrinkOptions``), and the build
    still cannot outlast the caller's ``time_limit``."""
    return left if deterministic else share


def _proven_convex(reduced: "Model", budget: float) -> bool:
    """The syntactic walk's verdict on the reduced model; an unfinished walk is a no.

    Without the interval-Hessian certificate, which on 75 large discrete models found no
    further model to reduce and cost the ones that decline up to a second (#2895).
    """
    from discopt._relax.convexity.rules import proven_convex_quick

    # An unlimited solve has an infinite budget: the walk then runs to its end.
    return proven_convex_quick(reduced, deadline=time.perf_counter() + budget)


def _substituted_convex(
    model: "Model", pristine: Any, left: float, deterministic: bool
) -> Optional[tuple[Any, Any, "Model"]]:
    """``(reduced repr, chain, reduced model)`` of the substitution pass alone, for a large
    discrete model it leaves convex; ``None`` sends the model to the full pass.

    The outer approximation of a convex model has no use for the propagated box, and the
    full pass costs these models their certificate: on ``watercontamination0202`` and
    ``0303`` its MILPs end with their bound withdrawn (0 of 2 at 40 s, against 8 and 12 s
    with the substitutions alone; performance-plan §236.5).
    """
    from discopt.modeling.core import VarType, model_from_repr

    n_cols = sum(int(v.size) for v in model._variables)
    if n_cols < _CONVEX_MIN_COLUMNS or all(
        v.var_type == VarType.CONTINUOUS for v in model._variables
    ):
        return None
    budget = _role2_build_budget(_SUBSTITUTE_SHARE * left, left, deterministic)
    reduced_repr, chain = pristine.substitute(_MAX_SWEEPS, time_limit=budget)
    if chain.refused is not None or chain.variables_eliminated < _MIN_REDUCTION * n_cols:
        return None
    if reduced_repr.n_vars == 0:
        return None
    reduced = model_from_repr(reduced_repr, model.name, allow_generated_names=True)
    budget = _role2_build_budget(_CONVEX_CHECK_SHARE * left, left, deterministic)
    return (reduced_repr, chain, reduced) if _proven_convex(reduced, budget) else None


def _reduction(
    model: "Model", pristine: Any, deadline: float, deterministic: bool
) -> tuple[Any, Any, dict[str, Any], Optional["Model"]]:
    """``(reduced repr, chain, what the full pass counted, reduced model)``, the last ``None``
    where it is not built yet."""
    left = max(0.0, deadline - time.perf_counter())
    convex = _substituted_convex(model, pristine, left, deterministic)
    if convex is not None:
        reduced_repr, chain, reduced = convex
        return reduced_repr, chain, {"infeasible": False}, reduced
    left = max(0.0, deadline - time.perf_counter())
    build_budget = _role2_build_budget(_BUILD_SHARE * left, left, deterministic)
    reduced_repr, chain, shrunk = pristine.shrink(time_limit=build_budget)
    return reduced_repr, chain, shrunk, None


def _carry_start(model: "Model", reduced: "Model") -> None:
    """Give ``reduced`` the declared starting point of ``model`` on the columns it keeps.

    A variable that is left keeps its name and its elements; the values of the eliminated ones
    follow from it. The early point search tries this point (#2493), and without it
    MINLPLib ``camcns`` and ``gancns``, solved from their start in 0.3 s and 2 s, got no point
    in 30 s.
    """
    kept = {v.name for v in reduced._variables}
    reduced._initial_point = {
        key: value for key, value in model._initial_point.items() if key[0] in kept
    }


def try_solve(
    model: "Model", solve_args: dict[str, Any], deadline: float
) -> "Optional[SolveResult]":
    """The route's entry from the caller's top-level ``Model.solve``.

    Returns the original model's result, or ``None`` to solve the original as usual
    (the reason is logged): the flag is off, the model carries something the
    reduced repr does not, nothing was substituted, or the reduced solve reported
    ``infeasible`` (left to the original solve to prove, with the time that is left).
    """
    from discopt._repr_cache import rounds_a_factor
    from discopt.modeling.core import SolveResult, _withhold_mapped_point, model_from_repr
    from discopt.solver import _run_deep_if_needed
    from discopt.validation.feasibility import verify_point

    # ``presolve=False`` asks for the model as written: this route is a presolve.
    reason = (
        "presolve=False" if solve_args.get("presolve", True) is False else _decline_reason(model)
    )
    if reason is None and solve_args.get("decomposition") not in (None, "none"):
        # ``model_from_repr`` drops ``first_stage``/``set_stage``/``add_block``: a
        # decomposition of the reduced model would run without them (and with no
        # first-stage column at all once presolve fixes one).
        if getattr(model, "_decomp_stages", None) or getattr(model, "_decomp_blocks", None):
            reason = "decomposition stages or blocks, which the reduced model drops"
    if reason is not None:
        logger.info("%s: not reducing %r (%s)", FLAG, model.name, reason)
        return None
    # The class alone took 4 s and the copy below 3 s on MINLPLib pedigree_sim2000 (26 MB).
    _setup_clock.checkpoint("the class of the model")
    t0 = time.perf_counter()
    try:
        from discopt._rust import model_to_repr

        pristine = model_to_repr(model, getattr(model, "_builder", None))
    except Exception as exc:  # noqa: BLE001 - a decline, logged
        logger.info("%s: not reducing %r (no Rust repr: %s)", FLAG, model.name, exc)
        return None
    names = [v.name for v in model._variables]
    if list(pristine.var_names()) != names:
        logger.info("%s: not reducing %r (repr columns differ from the model's)", FLAG, model.name)
        return None
    if not pristine.is_scalar_dag():
        logger.info("%s: not reducing %r (it uses whole arrays)", FLAG, model.name)
        return None
    deterministic = _deterministic(solve_args)
    # The walks of the presolve take one call of Rust for each level of nesting (a sum is one
    # level, however long), and nothing stops them at the end of a stack.
    reduced_repr, chain, shrunk, reduced = _run_deep_if_needed(
        model, functools.partial(_reduction, model, pristine, deadline, deterministic)
    )
    if chain.refused is not None:
        logger.info("%s: not reducing %r (%s)", FLAG, model.name, chain.refused)
        return None
    if shrunk["infeasible"]:
        # Left to the original solve, like a reduced solve that reports it.
        logger.info("%s: the presolve refuted %r; solving the original", FLAG, model.name)
        return None
    if chain.variables_eliminated == 0:
        logger.info("%s: nothing to substitute in %r", FLAG, model.name)
        return None
    n_cols = int(sum(int(v.size) for v in model._variables))
    if chain.variables_eliminated < _MIN_REDUCTION * n_cols:
        logger.info(
            "%s: not reducing %r (%d of %d columns, below %.0f%%)",
            FLAG,
            model.name,
            chain.variables_eliminated,
            n_cols,
            100 * _MIN_REDUCTION,
        )
        return None
    if rounds_a_factor(model, pristine):
        # The substitutions add up like terms in floating point; the Rust solver does not.
        logger.info("%s: not reducing %r (a factor would be rounded)", FLAG, model.name)
        return None
    n_orig = int(sum(int(v.size) for v in model._variables))
    if reduced_repr.n_vars == 0:
        # No columns to build a model on; a row left over is a constant relation, which
        # the check of the one point on the original covers.
        n_rows = int(pristine.n_constraints)
        return _single_point(model, chain, n_orig, n_rows, time.perf_counter() - t0, t0)
    # Names come from the model, already validated there; a GDP lowering's
    # auxiliaries keep their reserved names in the copy.
    if reduced is None:
        reduced = model_from_repr(reduced_repr, model.name, allow_generated_names=True)
    reduced._presolve_reduced = True  # type: ignore[attr-defined]
    _carry_start(model, reduced)
    rows_before, rows_after = int(pristine.n_constraints), int(reduced_repr.n_constraints)
    # Neither repr is read again: release them before the solve, whose peak memory
    # they would otherwise add to (acopf_caseactivsg25k_qcqp was killed at 4.5 GB).
    del pristine, reduced_repr
    n_red = int(sum(int(v.size) for v in reduced._variables))
    build_s = time.perf_counter() - t0
    logger.info(
        "%s: %r %d -> %d columns, %d -> %d rows (%d sweeps, %.3fs)",
        FLAG,
        model.name,
        n_orig,
        n_red,
        rows_before,
        rows_after,
        chain.n_sweeps,
        build_s,
    )

    mismatch = _objective_mismatch(model, reduced, chain)
    if mismatch is not None:
        logger.warning("%s: not reducing %r (%s)", FLAG, model.name, mismatch)
        return None

    args = dict(solve_args)
    for derived in ("llm", "sensitivity", "validate"):
        args[derived] = False
    args["time_limit"] = max(0.0, deadline - time.perf_counter())
    debug = args.get("debug")
    held = 0.0 if debug is None else debug.held
    res = reduced.solve(**args)
    if debug is not None:  # a pause takes no time of the solve
        t0, deadline = t0 + debug.held - held, deadline + debug.held - held
    if not isinstance(res, SolveResult):
        raise TypeError(f"{FLAG}: expected a SolveResult, got {type(res).__name__}")
    stats = dict(res.solver_stats or {})
    stats.update(
        {
            "presolve_apply/columns_before": float(n_orig),
            "presolve_apply/columns_after": float(n_red),
            "presolve_apply/rows_before": float(rows_before),
            "presolve_apply/rows_after": float(rows_after),
            "presolve_apply/build_s": build_s,
            **{f"presolve_apply/{k}": float(v) for k, v in shrunk.items()},
        }
    )
    if res.status == "infeasible":
        # Exact, so this would be a valid proof; it is still not reported from the
        # reduced model. The original solve proves it on the model the user posed.
        logger.info("%s: reduced %r reported infeasible; solving the original", FLAG, model.name)
        return None

    route = f"[presolve-apply {n_orig}->{n_red} cols] {res.algorithm_route or ''}".strip()
    x_red, dual_found = res.x, res.constraint_duals is not None
    # The solve's own result, less what is indexed by the reduced model's columns and
    # rows. The rest (root and node statistics, bound source, trace) describes the run.
    out = res
    out.x = None
    for by_index in (
        "constraint_duals",
        "bound_duals_lower",
        "bound_duals_upper",
        "pounce_qp_iterate",
        "infeasibility_certificate",
        "last_iterate",
        "last_iterate_violation",
        "pinned_bounds",
    ):
        setattr(out, by_index, None)
    out.wall_time = time.perf_counter() - t0
    # The reduction and the way back are Python's: the two parts still make up the wall.
    out.python_time = max(0.0, out.wall_time - out.rust_time)
    out.solver_stats = stats
    out.algorithm_route = route
    out._model = model
    if x_red is None or out.objective is None:
        return out
    obj = float(out.objective)

    # Presolve can fix every column (the reduced model is then empty): lift the
    # empty point, so the chain alone determines the answer.
    flat_red = np.concatenate(
        [np.zeros(0)]
        + [np.ravel(np.asarray(x_red[v.name], dtype=np.float64)) for v in reduced._variables]
    )
    flat = np.asarray(chain.postsolve(flat_red.tolist()), dtype=np.float64)
    if flat.size != n_orig:
        raise RuntimeError(f"{FLAG}: postsolve returned {flat.size} values for {n_orig} columns")
    x: dict[str, Any] = {}
    off = 0
    for v in model._variables:
        size = int(v.size)
        seg = flat[off : off + size]
        x[v.name] = seg.reshape(tuple(v.shape)) if v.shape else np.asarray(seg[0])
        off += size
    out.x = x
    check = verify_point(model, flat, with_objective=True)
    if not check.ok:
        if deadline - time.perf_counter() > _RESOLVE_SHARE * float(args["time_limit"]):
            # The lift scales the reduced solve's row errors, so a point within
            # tolerance there can miss it here. With time left, solve the original.
            logger.warning(
                "%s: the lifted point fails the original model (%s); solving the original",
                FLAG,
                check.reason,
            )
            return None
        logger.error(
            "%s: the lifted point fails the original model (%s); withholding it",
            FLAG,
            check.reason,
        )
        _withhold_mapped_point(
            out,
            "the point lifted from the presolved model is infeasible in the original "
            f"model ({check.reason}); it was withheld (false-primal guard, #772)",
        )
        stats["presolve_apply/lifted_point_refused"] = 1.0
        return out
    if check.objective is not None:
        if abs(float(check.objective) - obj) > 1e-6 * max(1.0, abs(obj)):
            # The substitution is not exact on this model to this tolerance (an
            # ill-scaled row: coefficients near 1e14 in #1956's test), so the reduced
            # bound is no certificate for the original: solve the original.
            logger.warning(
                "%s: original objective %r at the lifted point, reduced %r; the "
                "reduction is not exact here, solving the original",
                FLAG,
                check.objective,
                obj,
            )
            return None
    if dual_found:
        _recover_duals(model, out, flat, deadline)
    return out


def _recover_duals(model: "Model", out: "SolveResult", flat: np.ndarray, deadline: float) -> None:
    """Fill the multipliers of the original rows and box: the reduced solve had some, for
    rows the caller does not know. The integer-fixed NLP is solved again on the original
    from the lifted point, as the MIP-NLP route does (#1059). Nothing else changes."""
    from discopt.solver import _recover_nlp_duals_at_incumbent, _role2_horizon

    left = max(0.0, deadline - time.perf_counter())
    budget = _role2_horizon(min(5.0, left))
    if left <= 0.0:
        return
    try:
        cd, lo, up = _recover_nlp_duals_at_incumbent(model, flat, time_budget=budget)
    except Exception as exc:  # noqa: BLE001 - reporting only, logged
        logger.warning("%s: no duals for %r (%s)", FLAG, model.name, exc)
        return
    if cd is not None:
        out.constraint_duals, out.bound_duals_lower, out.bound_duals_upper = cd, lo, up


def _probe_value(lb: float, ub: float) -> float:
    """A point inside ``[lb, ub]`` away from both ends and from 0 where it can be."""
    if np.isfinite(lb) and np.isfinite(ub):
        return float(lb + 0.37 * (ub - lb))
    if np.isfinite(lb):
        return float(lb + 1.0)
    if np.isfinite(ub):
        return float(ub - 1.0)
    return 0.5


def _model_units_objective(m: "Model", x: np.ndarray) -> float:
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.modeling.core import ObjectiveSense

    assert m._objective is not None  # declined earlier: "no objective"
    val = float(make_evaluator(m).evaluate_objective(x))
    return -val if m._objective.sense == ObjectiveSense.MAXIMIZE else val


def _objective_mismatch(model: "Model", reduced: "Model", chain: Any) -> Optional[str]:
    """Why the reduced objective is not the original's under the lift, or ``None``.

    The reduced solve's bound is reported for the original. When that solve returns
    a point, the lifted point's objective is compared on the original; when it
    returns a bound alone, nothing would catch a dropped objective constant or a
    flipped sense. So the two objectives are compared here, before the solve, at
    one probe point of the reduced box lifted through the chain: the substitution
    is affine, so the identity holds at every point, feasible or not. A probe that
    does not evaluate to a finite value declines too (nothing was checked).
    """
    assert model._objective is not None and reduced._objective is not None
    if reduced._objective.sense != model._objective.sense:
        return (
            f"objective sense {reduced._objective.sense} reduced, {model._objective.sense} original"
        )
    red = np.array(
        [
            _probe_value(float(lb), float(ub))
            for v in reduced._variables
            for lb, ub in zip(
                np.ravel(np.broadcast_to(v.lb, v.shape or ())),
                np.ravel(np.broadcast_to(v.ub, v.shape or ())),
            )
        ],
        dtype=np.float64,
    )
    flat = np.asarray(chain.postsolve(red.tolist()), dtype=np.float64)
    f_red = _model_units_objective(reduced, red)
    f_orig = _model_units_objective(model, flat)
    if not (np.isfinite(f_red) and np.isfinite(f_orig)):
        return "objective is not finite at the probe point; the lift was not checked"
    if abs(f_red - f_orig) > 1e-6 * max(1.0, abs(f_orig)):
        return f"objective {f_orig!r} on the original, {f_red!r} reduced, at one lifted point"
    return None


def _single_point(
    model: "Model", chain: Any, n_orig: int, rows_before: int, build_s: float, t0: float
) -> Optional[SolveResult]:
    """Every column is fixed by an exact elimination: the feasible set is at most one
    point. Verified on the original, it is the optimum and its objective the bound;
    otherwise ``None`` (the original solve decides, infeasibility included). A solve of
    the empty model proves nothing more and its route may not certify a constant
    (the convex-NLP route returned ``iteration_limit`` on one)."""
    from discopt.modeling.core import SolveResult
    from discopt.validation.feasibility import verify_point

    flat = np.asarray(chain.postsolve([]), dtype=np.float64)
    if flat.size != n_orig:
        raise RuntimeError(f"{FLAG}: postsolve returned {flat.size} values for {n_orig} columns")
    check = verify_point(model, flat, with_objective=True)
    if not check.ok or check.objective is None:
        logger.info("%s: the single remaining point fails the original (%s)", FLAG, check.reason)
        return None
    obj = float(check.objective)
    x: dict[str, Any] = {}
    off = 0
    for v in model._variables:
        size = int(v.size)
        seg = flat[off : off + size]
        x[v.name] = seg.reshape(tuple(v.shape)) if v.shape else np.asarray(seg[0])
        off += size
    wall = time.perf_counter() - t0
    out = SolveResult(
        status="optimal",
        objective=obj,
        bound=obj,
        gap=0.0,
        x=x,
        wall_time=wall,
        python_time=wall,
        node_count=0,
        solver_stats={
            "presolve_apply/columns_before": float(n_orig),
            "presolve_apply/columns_after": 0.0,
            "presolve_apply/rows_before": float(rows_before),
            "presolve_apply/build_s": build_s,
        },
        gap_certified=True,
        algorithm_route=f"[presolve-apply {n_orig}->0 cols] every column fixed; "
        "the one point verified on the original",
    )
    out._model = model
    return out
