"""
Warm-start utilities for discopt.

Validates and flattens user-provided initial solutions so they can be
injected into the NLP solver (as starting point) and the B&B tree
(as initial incumbent / upper bound).
"""

from __future__ import annotations

import logging
import warnings
from typing import Union

import numpy as np

from discopt.modeling.core import Model, Variable, VarType, _refuse_not_real

logger = logging.getLogger(__name__)


def validate_initial_solution(
    model: Model,
    initial_solution: dict[Variable, Union[float, np.ndarray, list]],
    *,
    tol_bounds: float = 1e-6,
    tol_integrality: float = 1e-5,
) -> np.ndarray:
    """Validate an initial solution and return it as a flat numpy vector.

    Parameters
    ----------
    model : Model
        The optimization model whose variables the solution refers to.
    initial_solution : dict
        Mapping from Variable objects to their values (scalars, lists, or
        numpy arrays).
    tol_bounds : float
        Tolerance for variable-bound violations.  Values outside
        ``[lb - tol, ub + tol]`` trigger a warning and are clamped.
    tol_integrality : float
        Tolerance for integrality violations on INTEGER / BINARY variables.
        Non-integer values trigger a warning and are rounded.

    Returns
    -------
    np.ndarray
        Flat solution vector (length = total number of scalar variables
        in the model) suitable for passing to the NLP evaluator.

    Raises
    ------
    TypeError
        If *initial_solution* is not a dict or contains non-Variable keys.
    ValueError
        If a Variable does not belong to the model, or a value has the
        wrong shape or non-finite entries.
    """
    if not isinstance(initial_solution, dict):
        raise TypeError(
            "initial_solution must be a dict mapping Variable objects to values, "
            f"got {type(initial_solution).__name__}"
        )

    # Build a set of model variables for membership checks
    model_vars = {id(v): v for v in model._variables}

    # Validate keys
    for key in initial_solution:
        if not isinstance(key, Variable):
            raise TypeError(
                "initial_solution keys must be Variable objects, "
                f"got {type(key).__name__} for key {key!r}"
            )
        if id(key) not in model_vars:
            raise ValueError(
                f"Variable '{key.name}' is not part of this model. "
                "Use the Variable objects returned by m.continuous(), "
                "m.binary(), or m.integer()."
            )

    # Build flat vector: start from midpoint of bounds, then overlay
    # provided values.
    n_vars = sum(v.size for v in model._variables)
    x_flat = np.zeros(n_vars, dtype=np.float64)
    offset = 0
    provided_mask = np.zeros(n_vars, dtype=bool)

    for v in model._variables:
        size = v.size
        if v in initial_solution:
            _refuse_not_real(initial_solution[v], f"initial_solution for {v.name!r}")
            val = np.asarray(initial_solution[v], dtype=np.float64)

            # Shape validation
            expected_shape = v.shape
            if expected_shape == ():
                # Scalar variable: accept scalar or (1,) array
                if val.shape not in ((), (1,)):
                    raise ValueError(
                        f"Variable '{v.name}' is scalar but got value with shape {val.shape}"
                    )
                val = val.flatten()
            else:
                if val.shape != expected_shape:
                    # Try to reshape from flat
                    try:
                        val = val.reshape(expected_shape)
                    except ValueError:
                        raise ValueError(
                            f"Variable '{v.name}' has shape {expected_shape} "
                            f"but got value with shape {val.shape}"
                        )
                val = val.flatten()

            # Bounds checking and clamping
            lb_flat = v.lb.flatten()
            ub_flat = v.ub.flatten()

            if not np.all(np.isfinite(val)):
                raise ValueError(
                    f"Variable '{v.name}' initial_solution contains non-finite value(s)"
                )

            below = val < lb_flat - tol_bounds
            above = val > ub_flat + tol_bounds
            if np.any(below) or np.any(above):
                n_viol = int(np.sum(below) + np.sum(above))
                warnings.warn(
                    f"Variable '{v.name}': {n_viol} value(s) outside bounds. Clamping to [lb, ub].",
                    stacklevel=3,
                )
                val = np.clip(val, lb_flat, ub_flat)

            # Integrality checking and rounding
            if v.var_type in (VarType.BINARY, VarType.INTEGER):
                frac = np.abs(val - np.round(val))
                if np.any(frac > tol_integrality):
                    n_frac = int(np.sum(frac > tol_integrality))
                    warnings.warn(
                        f"Variable '{v.name}': {n_frac} value(s) are not "
                        "integer-valued. Rounding to nearest integer.",
                        stacklevel=3,
                    )
                    val = np.round(val)
                    val = np.clip(val, lb_flat, ub_flat)

            x_flat[offset : offset + size] = val
            provided_mask[offset : offset + size] = True
        else:
            # Default: midpoint of bounds (clipped for unbounded vars)
            lb_flat = v.lb.flatten()
            ub_flat = v.ub.flatten()
            lb_clip = np.clip(lb_flat, -1e4, 1e4)
            ub_clip = np.clip(ub_flat, -1e4, 1e4)
            x_flat[offset : offset + size] = 0.5 * (lb_clip + ub_clip)

        offset += size

    n_provided = int(np.sum(provided_mask))
    n_total_vars = len(model._variables)
    if n_provided > 0 and n_provided < n_vars:
        logger.info(
            "Warm start: %d of %d variables provided, using midpoint for the rest",
            len(initial_solution),
            n_total_vars,
        )

    return x_flat


def unflatten_solution(
    model: Model,
    x_flat: np.ndarray,
) -> dict[Variable, np.ndarray]:
    """Split a flat solution vector back into per-Variable arrays.

    Inverse of :func:`validate_initial_solution`'s flattening: it uses the same
    ordering contract — variables in ``model._variables`` declaration order, each
    occupying ``v.size`` contiguous entries — so
    ``unflatten_solution(m, validate_initial_solution(m, d))`` reproduces ``d``
    (up to the bound clamping / integrality rounding that validation applies).

    Parameters
    ----------
    model : Model
        The model whose variables define the flat layout.
    x_flat : np.ndarray
        Flat solution vector of length ``sum(v.size for v in model._variables)``,
        e.g. an ``NLPResult.x`` from :func:`discopt.solvers.nlp_pounce.solve_nlp`.

    Returns
    -------
    dict[Variable, np.ndarray]
        Maps each model Variable to its value, reshaped to ``v.shape``. Scalar
        variables (``shape == ()``) map to a 0-d array.
    """
    x_flat = np.asarray(x_flat, dtype=np.float64).ravel()
    n_vars = sum(v.size for v in model._variables)
    if x_flat.shape != (n_vars,):
        raise ValueError(
            f"x_flat has length {x_flat.shape[0]}, expected {n_vars} "
            "(sum of variable sizes in this model)"
        )

    out: dict[Variable, np.ndarray] = {}
    offset = 0
    for v in model._variables:
        size = v.size
        chunk = x_flat[offset : offset + size]
        out[v] = chunk.reshape(v.shape) if v.shape != () else chunk.reshape(())
        offset += size
    return out


def check_feasibility(
    model: Model,
    x_flat: np.ndarray,
    *,
    tol: float = 1e-4,
) -> tuple[bool, list[str]]:
    """Check whether a flat solution vector is feasible for the model.

    Returns a tuple ``(is_feasible, violations)`` where *violations* is a
    list of human-readable strings describing any constraint or bound
    violations found.

    **This verifier fails closed (#1402).** It is used as the *independent*
    feasibility check behind a reported incumbent, so "I could not evaluate the
    point" must never be reported as "the point is feasible". Every way of not
    reaching a verdict — a wrong-length vector, a non-finite entry, an evaluator
    that raises, a constraint that evaluates to NaN — yields ``False`` with a
    violation naming the reason. Two mechanisms previously returned
    ``(True, [])`` for a point that was never checked:

    * the constraint arm's ``except Exception`` left ``violations`` empty, so an
      evaluator error read as a clean bill of health (measured: a length-1 vector
      for a 2-variable model, whose evaluator raises ``ValueError``, was reported
      feasible for a model infeasible everywhere in its box);
    * every violation test is a *strict* comparison, and every strict comparison
      against NaN is ``False``, so an all-NaN point passed both the bounds loop
      and all three sense branches with no exception raised at all.

    A third mechanism of the same class reached the same verdict without either
    an exception or a NaN: the rows were **mis-attributed**. The walk advanced one
    index per :class:`~discopt.modeling.core.Constraint` *object* while the
    evaluator emits one row per flat *element*, so an array-valued body left its
    rows after the first unread and desynchronised every constraint behind it, and
    ``model._builder_linear_constraints()`` rows (#840) were never examined at all.
    Rows are now enumerated from
    :meth:`~discopt._relax.nlp_evaluator.NLPEvaluator.constraint_row_map` — the
    evaluator's own map, built from the same ``_source_constraints`` /
    ``_constraint_flat_sizes`` as the row stream — which makes that class
    structurally impossible rather than merely fixed. This is the same fix #908
    applied to the two *in-solver* incumbent verifiers, which
    :mod:`discopt.validation.feasibility` now owns; this function is the verifier
    the *benchmark* correctness gate uses and was not migrated with them.
    """
    violations: list[str] = []

    # #1402 mechanism A, first half: a length mismatch is why the evaluator
    # raises, so name it here rather than letting it surface as an opaque error.
    x_flat = np.asarray(x_flat, dtype=float).ravel()
    n_expected = sum(int(v.size) for v in model._variables)
    if x_flat.size != n_expected:
        violations.append(
            f"solution vector has {x_flat.size} entries but the model has "
            f"{n_expected} variable entries: the point cannot be checked"
        )
        return False, violations

    # #1402 mechanism B: NaN/inf fail every strict comparison below, so gate on
    # finiteness explicitly instead of letting the comparisons pass them through.
    if not np.all(np.isfinite(x_flat)):
        n_bad = int(np.sum(~np.isfinite(x_flat)))
        violations.append(
            f"solution vector has {n_bad} non-finite entr{'y' if n_bad == 1 else 'ies'} "
            "(NaN or inf): the point cannot be checked"
        )
        return False, violations

    # Variable bounds
    offset = 0
    for v in model._variables:
        size = v.size
        vals = x_flat[offset : offset + size]
        lb_flat = v.lb.flatten()
        ub_flat = v.ub.flatten()

        below = vals < lb_flat - tol
        above = vals > ub_flat + tol
        if np.any(below):
            violations.append(
                f"Variable '{v.name}': {int(np.sum(below))} value(s) below lower bound"
            )
        if np.any(above):
            violations.append(
                f"Variable '{v.name}': {int(np.sum(above))} value(s) above upper bound"
            )
        offset += size

    # Constraint feasibility (requires evaluator)
    try:
        from discopt._tape_nlp_evaluator import make_evaluator

        evaluator = make_evaluator(model)  # #1063: canonical funnel, not the JAX ctor
        n_rows = int(evaluator.n_constraints)
        if n_rows > 0:
            cons = np.asarray(evaluator.evaluate_constraints(x_flat), dtype=float).ravel()
            if cons.size != n_rows:
                # Fail closed rather than index into a short row stream: an
                # IndexError here would be a refusal too, but a SHORT-by-design
                # stream would silently leave the tail rows unchecked.
                violations.append(
                    f"evaluator returned {cons.size} constraint values for "
                    f"{n_rows} rows; feasibility is NOT verified"
                )
            else:
                # #1402 mechanism C: enumerate rows from the evaluator's OWN map,
                # never by walking `model._constraints` with one index per object.
                # See `constraint_row_map`'s docstring and
                # `discopt/validation/feasibility.py` (#908): the per-object walk
                # this replaces was wrong in the wrongly-ACCEPT direction twice
                # over, and neither way raises or produces a NaN, so #1402's other
                # two mechanisms leave it untouched:
                #
                #   * an array-valued body is ONE `Constraint` and MANY rows
                #     (`x <= 1` on a 3-vector is one object, three rows), so rows
                #     1..k-1 of every vector constraint went unread and every
                #     constraint after the first vector one read the WRONG row;
                #   * the evaluator's row set is `model._constraints` PLUS
                #     `model._builder_linear_constraints()` (#840), so the
                #     builder-resident rows were never examined at all.
                #
                # Measured on this tree by `scripts/audit_1402_row_attribution.py`:
                # three separate points, each violating a row by 4.0, were all
                # reported FEASIBLE.
                checked = np.zeros(n_rows, dtype=bool)
                for start, stop, c in evaluator.constraint_row_map():
                    sense = c.sense if isinstance(c.sense, str) else c.sense.value
                    base = c.name or f"constraint_{start}"
                    for r in range(start, stop):
                        checked[r] = True
                        val = float(cons[r])
                        # A vector constraint's rows need distinguishable names;
                        # a scalar one keeps the bare name it always had.
                        name = base if stop - start == 1 else f"{base}[{r - start}]"
                        if not np.isfinite(val):
                            # #1402 mechanism B in the constraint arm: a NaN body
                            # fails `val > tol`, `abs(val) > tol` and `val < -tol`
                            # alike, so without this the row is silently treated
                            # as satisfied.
                            violations.append(
                                f"Constraint '{name}': body evaluated to {val!r}, so the row "
                                "cannot be checked"
                            )
                        elif sense == "<=":
                            if val > tol:
                                violations.append(
                                    f"Constraint '{name}': value {val:.6g} > 0 (sense <=)"
                                )
                        elif sense == "==":
                            if abs(val) > tol:
                                violations.append(
                                    f"Constraint '{name}': |value| = {abs(val):.6g} != 0 (sense ==)"
                                )
                        elif sense == ">=":
                            if val < -tol:
                                violations.append(
                                    f"Constraint '{name}': value {val:.6g} < 0 (sense >=)"
                                )
                        else:
                            # An unrecognised sense matched none of the three
                            # branches and fell out of the old walk silently,
                            # leaving the row unchecked with no trace.
                            violations.append(
                                f"Constraint '{name}': unrecognised sense {c.sense!r}, so the "
                                "row cannot be checked"
                            )
                n_unchecked = int(np.sum(~checked))
                if n_unchecked:
                    # The map is built from the same `_source_constraints` /
                    # `_constraint_flat_sizes` as the row stream, so this cannot
                    # fire today. It is the guard that keeps a future drift from
                    # degrading back into a silent partial check.
                    violations.append(
                        f"constraint_row_map covered {n_rows - n_unchecked} of {n_rows} "
                        f"evaluator rows; {n_unchecked} row(s) were never checked"
                    )
    except Exception as e:
        # #1402 mechanism A: this arm used to log at DEBUG and fall through to
        # `return len(violations) == 0`, so an evaluator error produced
        # `(True, [])` — "verified feasible" for a point whose constraints were
        # never evaluated. The log message said "skipped"; the return value said
        # "verified". A verifier that cannot verify must answer no (CLAUDE.md §3,
        # §7): the error becomes a violation rather than a silence.
        logger.debug("Feasibility check could not evaluate constraints: %s", e)
        violations.append(
            f"constraints could not be evaluated ({type(e).__name__}: {e}); "
            "feasibility is NOT verified"
        )

    return len(violations) == 0, violations


#: Most discrete columns in ONE coupled block that the repair will search over.
#: The search is split into independent blocks (#2417), so its cost follows the
#: largest block, not the total count; a block larger than this is left at its
#: padded default and the caller's own feasibility gate decides the point's fate.
_MAX_REPAIRED_DISCRETE = 64
#: Most moves the repair takes in any one block before giving up.
_MAX_REPAIR_MOVES = 32
#: Hard cap on constraint evaluations spent completing one warm start. Each
#: evaluation tests one candidate in EVERY block at once (#2417), so this bounds
#: rounds times the largest block's neighbourhood, independent of the block count.
_MAX_REPAIR_EVALS = 512
#: A block counts as repaired once its worst row is violated by at most this much.
#: It is the absolute tolerance of the injection gate
#: (``solver._check_constraint_feasibility``, ``tol=1e-4``), which decides the
#: point's fate anyway. Requiring exact zero (#2417 review) reported NLP-sourced
#: starts, feasible to ~1e-12, as failed assignments and kept searching blocks that
#: were already as feasible as the head allows.
_REPAIR_FEAS_TOL = 1e-4


def _flat_size(model: Model) -> int:
    return int(sum(int(v.size) for v in model._variables))


def _tail_default(v: Variable) -> np.ndarray:
    """The value :func:`validate_initial_solution` uses for a variable nobody
    supplied — midpoint of the (clipped) bounds, snapped to the nearest feasible
    integer for a discrete variable."""
    lb = np.asarray(v.lb, dtype=np.float64).flatten()
    ub = np.asarray(v.ub, dtype=np.float64).flatten()
    mid = 0.5 * (np.clip(lb, -1e4, 1e4) + np.clip(ub, -1e4, 1e4))
    if v.var_type in (VarType.BINARY, VarType.INTEGER):
        mid = np.clip(np.round(mid), np.ceil(lb - 1e-9), np.floor(ub + 1e-9))
    return mid


def _fill_defined_aux_columns(model: Model, x: np.ndarray, n_head: int, evaluator) -> np.ndarray:
    """Set each reform-added column to the value its defining equality implies (#1668).

    The factorable lift appends a scalar aux ``w`` together with the row
    ``w - f(x) == 0``. Padding ``w`` with the box midpoint made every such row
    violated, so a start that was feasible on the user's model was rejected on the
    reformulated one and lost as an incumbent. Evaluating ``w = f(x)`` makes the
    completed point feasible by construction.

    Only rows of exactly the form ``Variable - expr == 0`` with the variable among
    the appended columns are used; the row body is linear in ``w`` with unit
    coefficient, so one row evaluation gives ``w = w_old - body(x)``. Auxes may
    depend on one another, so it sweeps until nothing moves (bounded by the number
    of appended columns). Anything it cannot define keeps its padded default, and
    the caller's own feasibility gate still decides whether the point is used.
    """
    from discopt.modeling.core import BinaryOp, ConstraintSense

    start_of: dict[int, int] = {}
    off = 0
    for v in model._variables:
        if off >= n_head and int(v.size) == 1 and v.var_type == VarType.CONTINUOUS:
            start_of[id(v)] = off
        off += int(v.size)
    if not start_of:
        return x

    defining: list[tuple[int, int]] = []  # (row index, column)
    for i, c in enumerate(model._constraints):
        body = getattr(c, "body", None)
        if (
            getattr(c, "sense", None) in ("==", ConstraintSense.EQ)
            and isinstance(body, BinaryOp)
            and body.op == "-"
            and id(body.left) in start_of
        ):
            defining.append((i, start_of[id(body.left)]))
    if not defining:
        return x

    if evaluator is None:
        from discopt._tape_nlp_evaluator import make_evaluator

        evaluator = make_evaluator(model)

    out = x.copy()
    for _ in range(len(defining) + 1):
        moved = False
        for i, j in defining:
            g = np.asarray(evaluator.evaluate_constraints(out), dtype=np.float64)
            if g.size != len(model._constraints):
                return x  # row layout is not the model's: do not guess
            new = out[j] - g[i]
            if np.isfinite(new) and abs(new - out[j]) > 1e-12 * (1.0 + abs(new)):
                out[j] = new
                moved = True
        if not moved:
            break
    return out


def complete_initial_point(
    model: Model, x_head, *, evaluator=None, report_level: int = logging.WARNING
):
    """Extend a warm start over a PREFIX of ``model``'s variables to the whole vector.

    Solve-time reformulations *append* variables: the GDP pass lowers a
    disjunction into selector binaries and big-M rows, the factorable lift adds
    monomial auxiliaries, and so on. The user's ``initial_solution`` was flattened
    against the variables they declared, so after such a pass it is SHORTER than
    the working model's vector — and the warm-start site fed it to the evaluator
    anyway, which raised ``ValueError: objective: x: expected length 5, got 3``
    out of a solve that works fine without a warm start (#1255).

    The completion fills the appended tail with the same defaults
    :func:`validate_initial_solution` uses for a variable nobody supplied, then
    repairs the appended DISCRETE columns by a bounded best-neighbour search on
    total constraint violation. That is what recovers a GDP selector: at the
    given point one
    disjunct holds, its big-M rows are satisfied only with its own selector at 1,
    and every other assignment leaves either the ``sum(y) == 1`` row or an
    activated disjunct row violated — so the search lands on the indicator the
    point implies, with no per-pass metadata and no knowledge of which pass added
    the column.

    Purely primal, and never trusted: the caller re-checks the completed point
    against the model's own feasibility gate before it may seed anything, so a
    completion that lands anywhere wrong is dropped rather than believed.

    Returns ``None`` when the head does not line up with a prefix of the model's
    variables, or is not finite — the caller then simply does not warm-start.

    ``report_level`` is the log level for a completion that leaves discrete
    columns unassigned (#2417: WARNING by default, so a warm start the gate then
    rejects says why). A caller that overwrites those columns itself, such as the
    GDP LOA proposer, passes ``logging.DEBUG``.
    """
    n = _flat_size(model)
    x_head = np.asarray(x_head, dtype=np.float64).ravel()
    if x_head.size == n:
        return x_head.astype(np.float64, copy=True)
    if x_head.size > n or not np.all(np.isfinite(x_head)):
        return None

    # The head must cover a whole prefix of the variable list: reform passes
    # append, they do not interleave, so a head that ends mid-variable means the
    # point does not describe this model's columns at all.
    tail_vars: list[tuple[int, Variable]] = []
    off = 0
    head_ok = x_head.size == 0
    for v in model._variables:
        if off == x_head.size:
            head_ok = True
        if off >= x_head.size:
            tail_vars.append((off, v))
        off += int(v.size)
    if not head_ok:
        return None

    x = np.empty(n, dtype=np.float64)
    x[: x_head.size] = x_head
    discrete_cols: list[int] = []
    for start, v in tail_vars:
        size = int(v.size)
        x[start : start + size] = _tail_default(v)
        if v.var_type in (VarType.BINARY, VarType.INTEGER):
            discrete_cols.extend(range(start, start + size))

    x = _fill_defined_aux_columns(model, x, x_head.size, evaluator)

    if not discrete_cols:
        return x

    try:
        repaired = _repair_discrete(model, x, discrete_cols, evaluator, report_level)
    except Exception as exc:  # noqa: BLE001 - reported; the padded point still stands
        logger.warning(
            "warm start: discrete repair of %d reform-added column(s) failed (%s: %s); "
            "returning the padded point unrepaired",
            len(discrete_cols),
            type(exc).__name__,
            exc,
        )
        return x
    return repaired


def prepare_warm_start(model: Model, x0, *, route: str, evaluator=None):
    """Make a warm start usable by *model*, or drop it. Never raises.

    #1324 set the contract that a warm start is a HINT: it may fail to help, it
    may be ignored, but it must never be able to fail a solve that succeeds
    without it. #1334 found two routes that still broke it, and they break it in
    two different ways, so this is the one place that answers both:

    * **Width.** Solve-time reformulations APPEND columns (the GDP pass lowers a
      disjunction into selector binaries; the factorable lift adds monomial
      auxiliaries), and the point was flattened against the variables the *user*
      declared. Three routes already completed it inline and three did not --
      ``solver="amp"`` raised ``AMP initial_point has length 1; expected 3`` and
      ``solver="mip-nlp"`` raised ``NLP initial point has shape (1,); expected
      (3,)`` on a GDP model that solves fine with no warm start at all.
    * **Finiteness.** A NaN reaches here from ``primal_point_from_result``
      whenever the previous solve left one in a column (``np.clip`` passes NaN
      through), and the NLP-BB injection block rounds before it checks anything:
      ``round(nan)`` raises ``ValueError: cannot convert float NaN to integer``
      out of the middle of the solve. Filter first, round later.

    Returns a finite ``float64`` vector of exactly ``model``'s column count, or
    ``None`` when the point cannot describe this model -- in which case the
    caller simply solves without it. Purely primal and never trusted either way:
    every injection site re-checks the point against the model's own feasibility
    gate before it may seed anything.

    Parameters
    ----------
    model : Model
        The model as the route will actually solve it, i.e. AFTER any
        reformulation pass that may have appended columns.
    x0 : array-like or None
        The candidate warm start. ``None`` passes straight through.
    route : str
        Human-readable route name for the log line, so a dropped warm start says
        which path dropped it (``"AMP"``, ``"MIP-NLP"``, ``"NLP-BB"``, ...).
    evaluator : optional
        Constraint evaluator, used to repair reform-added discrete columns.
    """
    if x0 is None:
        return None

    x = np.asarray(x0, dtype=np.float64).ravel()

    if not np.all(np.isfinite(x)):
        logger.warning(
            "%s warm start dropped: the initial point has %d non-finite value(s). "
            "The solve continues without it.",
            route,
            int(np.count_nonzero(~np.isfinite(x))),
        )
        return None

    n_cols = _flat_size(model)
    if x.size == n_cols:
        return x

    completed = complete_initial_point(model, x, evaluator=evaluator)
    if completed is None:
        logger.warning(
            "%s warm start dropped: the initial solution covers %d columns and the "
            "model the solver built has %d (a reformulation added variables). "
            "The solve continues without it.",
            route,
            int(x.size),
            n_cols,
        )
        return None

    logger.info(
        "%s warm start extended from %d to %d columns across a solve-time reformulation",
        route,
        int(x.size),
        n_cols,
    )
    return completed


def _exact_jacobian_structure(evaluator):
    """The evaluator's Jacobian sparsity, or ``None`` when it is not EXACT.

    The block split in :func:`_repair_discrete` is only valid if no row depends on
    a column the structure omits. The POUNCE tape reports symbolic structure
    (``has_sparse_structure()`` is unconditionally true there); the JAX evaluator
    may trace its pattern at one interior point, where a value-dependent zero
    drops a real dependency. So only the tape's structure is used, and any other
    evaluator gets the single-block search.

    The check is on the evaluator's class, so a WRAPPED tape evaluator (a cached
    or cut-augmented one) also gets the single-block search: still correct, but
    it loses the #2417 scaling and runs out of budget above roughly 16 GDP pairs
    again. A new caller should pass the tape evaluator itself, or ``None``.
    """
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    if not isinstance(evaluator, TapeNLPEvaluator):
        return None
    rows, cols = evaluator.jacobian_structure()
    return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def _discrete_blocks(cols: list[int], structure, n_rows: int):
    """Split *cols* into blocks no constraint row couples, each with its rows.

    Two columns share a block when some row depends on both (union-find over the
    Jacobian structure). A row then touches at most one block, so total violation
    is a sum of per-block terms plus a constant from rows touching no searched
    column, and each block's search is independent of every other's.

    Returns ``[(block_cols, block_rows), ...]``; ``structure=None`` gives one block
    owning every row, which is the plain search.
    """
    if structure is None:
        return [(list(cols), np.arange(n_rows))]
    rows, jcols = structure
    pos = {j: k for k, j in enumerate(cols)}
    parent = list(range(len(cols)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    keep = (rows < n_rows) & np.isin(jcols, np.asarray(cols, dtype=np.int64))
    row_first: dict[int, int] = {}
    for r, j in zip(rows[keep].tolist(), jcols[keep].tolist()):
        k = pos[j]
        first = row_first.setdefault(r, k)
        ra, rb = find(first), find(k)
        if ra != rb:
            parent[rb] = ra
    block_cols: dict[int, list[int]] = {}
    for k, j in enumerate(cols):
        block_cols.setdefault(find(k), []).append(j)
    block_rows: dict[int, list[int]] = {}
    for r, k in row_first.items():
        block_rows.setdefault(find(k), []).append(r)
    return [
        (bc, np.asarray(sorted(block_rows.get(root, [])), dtype=np.int64))
        for root, bc in block_cols.items()
    ]


class _RepairBlock:
    """Search state of one block in :func:`_repair_discrete`.

    ``cols`` are the block's searched columns and ``rows`` the constraint rows that
    depend on them (no other block's column appears in those rows). ``cur`` is the
    block's current assignment, ``best``/``best_viol`` the best assignment seen and
    the violation summed over ``rows`` there, ``tabu`` the column moved last.
    """

    __slots__ = (
        "cols",
        "rows",
        "candidates",
        "cur",
        "best",
        "best_viol",
        "best_max",
        "tabu",
        "moves",
    )

    def __init__(
        self,
        cols: list[int],
        rows: np.ndarray,
        x: np.ndarray,
        start_v: np.ndarray,
        candidates: dict[int, list[float]],
    ):
        self.cols = cols
        self.rows = rows
        self.candidates = candidates
        self.cur = {j: float(x[j]) for j in cols}
        self.best = dict(self.cur)
        self.best_viol = float(np.sum(start_v[rows])) if rows.size else 0.0
        self.best_max = float(np.max(start_v[rows])) if rows.size else 0.0
        self.tabu = -1
        self.moves = 0

    def resolved(self) -> bool:
        """Every row of the block is within the injection gate's tolerance."""
        return self.best_max <= _REPAIR_FEAS_TOL

    def active(self) -> bool:
        return not self.resolved() and self.moves < _MAX_REPAIR_MOVES

    def neighbours(self) -> list[tuple[int, float]]:
        """Every single-column change except undoing the last move."""
        return [
            (j, c)
            for j in self.cols
            if j != self.tabu
            for c in self.candidates[j]
            if c != self.cur[j]
        ]


def _repair_discrete(
    model: Model,
    x: np.ndarray,
    cols: list[int],
    evaluator,
    report_level: int = logging.WARNING,
):
    """Best-neighbour search on total constraint violation over *cols*.

    Plain 1-flip descent is not enough, and the GDP case is exactly why: the
    selector rows are ``sum(y) == 1``, so moving from the wrong disjunct to the
    right one is a SWAP — two flips, with the first one uphill. Measured on
    #1255's model, descent stopped at ``y = (1, 0)`` (total violation 0.9, the
    activated wrong disjunct) because every single flip from there is worse.

    So the search takes the best neighbour even when it is uphill, forbids
    immediately undoing the column it just moved (a tabu of one), and remembers
    the best point it has seen. The swap then takes two moves and lands on total
    violation 0.

    #2417: one search over every appended column cost about ``2n`` evaluations per
    move for ``n`` complementarity pairs, so a fixed budget stopped covering the
    moves above roughly 16 pairs and a feasible warm start came back with
    selectors unassigned. The columns are now split into blocks that no row
    couples (:func:`_discrete_blocks`); the same search runs in every block, and
    because the blocks' violations are separable, ONE evaluation scores one
    candidate move in every block at once. The cost follows the largest block,
    not the number of blocks. Bounded by an evaluation budget, and purely primal
    either way — the caller re-verifies whatever comes back.
    """
    from discopt._relax.primal_heuristics import row_violations

    if evaluator is None:
        from discopt._tape_nlp_evaluator import make_evaluator

        evaluator = make_evaluator(model)

    budget = [_MAX_REPAIR_EVALS]

    def violations(xx: np.ndarray) -> np.ndarray:
        budget[0] -= 1
        return row_violations(evaluator, xx)

    lb: list[float] = []
    ub: list[float] = []
    for v in model._variables:
        lb.extend(np.asarray(v.lb, dtype=np.float64).flatten().tolist())
        ub.extend(np.asarray(v.ub, dtype=np.float64).flatten().tolist())
    lo_arr = np.asarray(lb, dtype=np.float64)
    hi_arr = np.asarray(ub, dtype=np.float64)

    # Candidate values per column: the integers in its box. A wide integer range
    # is not what this repair is for — a selector is binary.
    candidates: dict[int, list[float]] = {}
    for j in cols:
        if not (np.isfinite(lo_arr[j]) and np.isfinite(hi_arr[j])):
            continue  # an unbounded integer is wide; ``int(inf)`` raised OverflowError
        lo = int(np.ceil(lo_arr[j] - 1e-9))
        hi = int(np.floor(hi_arr[j] + 1e-9))
        if hi < lo or hi - lo > 4:
            continue
        candidates[j] = [float(c) for c in range(lo, hi + 1)]
    if not candidates:
        return x

    start_v = violations(x)
    n_rows = int(start_v.size)
    if n_rows == 0:
        return x
    blocks = _discrete_blocks(list(candidates), _exact_jacobian_structure(evaluator), n_rows)

    all_blocks = [_RepairBlock(bc, br, x, start_v, candidates) for bc, br in blocks]
    oversized = [b for b in all_blocks if len(b.cols) > _MAX_REPAIRED_DISCRETE]
    work = [b for b in all_blocks if len(b.cols) <= _MAX_REPAIRED_DISCRETE]

    cur = x.copy()
    while budget[0] > 0:
        live = [b for b in work if b.active()]
        if not live:
            break
        nbrs = [b.neighbours() for b in live]
        width = max((len(nb) for nb in nbrs), default=0)
        if width == 0:
            break
        best_move: list = [None] * len(live)
        best_move_viol = [np.inf] * len(live)
        best_move_max = [np.inf] * len(live)
        for t in range(width):
            if budget[0] <= 0:
                break
            trial = cur.copy()
            for nb in nbrs:
                if t < len(nb):
                    j, c = nb[t]
                    trial[j] = c
            row_v = violations(trial)
            for k, (b, nb) in enumerate(zip(live, nbrs)):
                if t < len(nb):
                    bv = row_v[b.rows]
                    tv = float(np.sum(bv)) if bv.size else 0.0
                    if tv < best_move_viol[k]:
                        best_move_viol[k], best_move[k] = tv, nb[t]
                        best_move_max[k] = float(np.max(bv)) if bv.size else 0.0
        for k, b in enumerate(live):
            if best_move[k] is None:
                b.moves = _MAX_REPAIR_MOVES  # nothing left to try in this block
                continue
            j, c = best_move[k]
            cur[j] = c
            b.cur[j] = c
            b.tabu = j
            b.moves += 1
            if best_move_viol[k] < b.best_viol:
                b.best, b.best_viol = dict(b.cur), best_move_viol[k]
                b.best_max = best_move_max[k]

    out = x.copy()
    for b in work:
        for j, c in b.best.items():
            out[j] = c

    unresolved = [b for b in work if not b.resolved()]
    if unresolved or oversized:
        logger.log(
            report_level,
            "warm start: could not assign %d of %d reform-added discrete column(s) "
            "consistently with the given point (%d block(s) left with a row violated "
            "by more than %.0e, total residual %.3g; %d block(s) over the %d-column "
            "search limit left unrepaired; evaluation budget %s).",
            sum(len(b.cols) for b in unresolved) + sum(len(b.cols) for b in oversized),
            len(cols),
            len(unresolved),
            _REPAIR_FEAS_TOL,
            sum(b.best_viol for b in unresolved),
            len(oversized),
            _MAX_REPAIRED_DISCRETE,
            "exhausted" if budget[0] <= 0 else "not exhausted",
        )
    return out


# --------------------------------------------------------------------------- #
# Primal-dual warm start (#1247)
# --------------------------------------------------------------------------- #
def primal_point_from_result(
    model: Model,
    result,
    *,
    tol_bounds: float = 1e-6,
    clamp: bool = True,
) -> np.ndarray:
    """Flatten a :class:`~discopt.modeling.core.SolveResult`'s ``x`` for ``model``.

    Uses the same ordering contract as :func:`validate_initial_solution` and
    :func:`unflatten_solution` — variables in ``model._variables`` declaration
    order, each occupying ``v.size`` contiguous entries — but keys off
    ``result.x``, which is a dict of *variable names*.

    Raises ``ValueError`` when the result does not describe this model (a missing
    name or a wrong shape). It refuses rather than filling a default: a warm
    start silently completed from a different model is a warm start that quietly
    does nothing, which is the failure this function exists to make impossible.

    #1316: values outside the model's **current** bounds are clamped and warned
    about, exactly as :func:`validate_initial_solution` already did for
    ``initial_solution``. A warm start comes from an *earlier* solve, so a bound
    that moved in between (the per-condition bounds of a phase-diagram trace, say)
    leaves the previous point outside the box — and this vector is not only a
    starting point, it is offered to the B&B tree as an incumbent. An unclamped
    one was accepted as a certified optimum whose value is unreachable inside the
    real feasible region. ``clamp=False`` returns the raw point for a caller that
    means to inspect it rather than solve from it.

    #1334: NaN gets the same treatment, one step earlier. ``np.clip`` passes NaN
    through -- every comparison against it is False -- so a NaN column survived
    the #1316 clamp untouched and crashed the NLP-BB injection block on
    ``round()``. A NaN says the previous solve did not determine that variable,
    so it starts from the default a variable nobody supplied gets.
    """
    if getattr(result, "x", None) is None:
        raise ValueError(
            "warm start: the previous result carries no solution vector "
            f"(status={getattr(result, 'status', '?')!r}), so there is no point to start from"
        )
    x_by_name = result.x
    chunks: list[np.ndarray] = []
    n_clamped = 0
    clamped_names: list[str] = []
    n_nan = 0
    nan_names: list[str] = []
    for v in model._variables:
        if v.name not in x_by_name:
            raise ValueError(
                f"warm start: the previous result has no value for variable {v.name!r}. "
                "It must come from a solve of a model with the same variables."
            )
        arr = np.asarray(x_by_name[v.name], dtype=np.float64).ravel()
        if arr.size != v.size:
            raise ValueError(
                f"warm start: variable {v.name!r} has {v.size} scalar entries in this model "
                f"but {arr.size} in the previous result."
            )
        if clamp:
            lb_flat = np.asarray(v.lb, dtype=np.float64).ravel()
            ub_flat = np.asarray(v.ub, dtype=np.float64).ravel()
            # #1334: NaN must be handled BEFORE the clamp, because ``np.clip``
            # passes it through -- every comparison against NaN is False, so it
            # survives both the out-of-bounds test and the clip and reaches the
            # injection sites, where NLP-BB's ``round(x[j])`` raised ``ValueError:
            # cannot convert float NaN to integer`` out of the middle of a solve.
            # (``±inf`` needs nothing extra: it IS outside the bounds, so the
            # clamp below already lands it on the bound.) A NaN column carries no
            # information about where to start, which is exactly the state of a
            # variable the caller never supplied, so it gets the same value
            # ``validate_initial_solution`` gives that variable -- and the point
            # is a hint either way, re-checked against the model's feasibility
            # gate before it may seed anything.
            nan_mask = np.isnan(arr)
            if np.any(nan_mask):
                n_nan += int(np.count_nonzero(nan_mask))
                nan_names.append(v.name)
                arr = np.where(nan_mask, _tail_default(v), arr)
            outside = int(
                np.count_nonzero((arr < lb_flat - tol_bounds) | (arr > ub_flat + tol_bounds))
            )
            if outside:
                n_clamped += outside
                clamped_names.append(v.name)
                arr = np.clip(arr, lb_flat, ub_flat)
        chunks.append(arr)
    if n_clamped:
        warnings.warn(
            f"warm start: {n_clamped} value(s) from the previous solve lie outside this "
            f"model's current bounds ({', '.join(clamped_names)}); clamping to [lb, ub]. "
            "A bound changed between the two solves, so the previous point is no longer "
            "feasible here.",
            stacklevel=3,
        )
    if n_nan:
        warnings.warn(
            f"warm start: {n_nan} value(s) from the previous solve are NaN "
            f"({', '.join(nan_names)}); starting those variables from the default "
            "the solver uses for a variable nobody supplied. The previous result "
            "did not determine them.",
            stacklevel=3,
        )
    if not chunks:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(chunks)


def bound_duals_from_result(model: Model, duals: "dict[str, np.ndarray] | None"):
    """Flatten ``SolveResult.bound_duals_lower`` / ``_upper`` in variable order.

    Returns ``None`` when ``duals`` is ``None`` (the previous solve reported no
    bound multipliers) so the caller can start without them — POUNCE fills the
    unseeded multipliers from the supplied point. A dict that is present but does
    not cover the model raises, for the reason in
    :func:`primal_point_from_result`.
    """
    if duals is None:
        return None
    chunks: list[np.ndarray] = []
    for v in model._variables:
        if v.name not in duals:
            raise ValueError(
                f"warm start: the previous result's bound multipliers have no entry for "
                f"variable {v.name!r}."
            )
        arr = np.asarray(duals[v.name], dtype=np.float64).ravel()
        if arr.size != v.size:
            raise ValueError(
                f"warm start: variable {v.name!r} has {v.size} scalar entries in this model "
                f"but {arr.size} bound multipliers in the previous result."
            )
        chunks.append(arr)
    if not chunks:
        return None
    return np.concatenate(chunks)


def constraint_duals_from_result(evaluator, duals: "dict[str, np.ndarray] | None"):
    """Flatten ``SolveResult.constraint_duals`` into the evaluator's row order.

    The exact inverse of ``solver._unpack_constraint_duals``: it walks the
    evaluator's ``_source_constraints`` / ``_constraint_flat_sizes`` — the layout
    source of truth — and keys by ``Constraint.name`` (or ``c{idx}`` when
    anonymous), so a vector body's multipliers land back on their own rows.

    Returns ``None`` when ``duals`` is ``None``.
    """
    if duals is None:
        return None
    chunks: list[np.ndarray] = []
    for idx, (c, size) in enumerate(
        zip(evaluator._source_constraints, evaluator._constraint_flat_sizes)
    ):
        size = int(size)
        key = c.name if c.name else f"c{idx}"
        if key not in duals:
            raise ValueError(
                f"warm start: the previous result's constraint multipliers have no entry for "
                f"constraint {key!r}."
            )
        arr = np.asarray(duals[key], dtype=np.float64).ravel()
        if arr.size != size:
            raise ValueError(
                f"warm start: constraint {key!r} has {size} rows in this model but "
                f"{arr.size} multipliers in the previous result."
            )
        chunks.append(arr)
    if not chunks:
        return None
    return np.concatenate(chunks)
