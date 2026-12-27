"""
Problem classification and standard-form extraction for LP, QP, QCP, MILP,
MIQP, MIQCP, NLP, MINLP.

Uses existing Rust structure detection (is_linear, is_quadratic) via PyO3 bindings
to classify problems, then extracts standard-form data using the JAX DAG compiler.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import math
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, cast

import numpy as np

if TYPE_CHECKING:
    # Annotation-only: ``LPData``/``QPData`` are typed as jnp arrays to match the
    # JAX differentiation consumers (``differentiable_qp`` etc.); at runtime they hold numpy from
    # the JAX-free extractors. ``from __future__ import annotations`` keeps these
    # strings, so no JAX import happens at module load.
    import jax.numpy as jnp

# NOTE: ``jax`` is imported lazily inside the ``extract_*`` data functions that
# build jnp arrays. ``classify_problem`` and the dataclasses are purely
# structural (annotations are strings under ``from __future__ import
# annotations``), so importing this module — done on every ``Model.solve`` to
# route the problem class — does not pull in JAX. That keeps LP/MILP/MIQP solves
# free of JAX/XLA cold-start.
from discopt._flat_index import resolve_scalar_slot
from discopt._relax.scalarize import static_shape, sum_is_full_reduction
from discopt._relax.std_form import logical_block as _logical_block
from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Constraint,
    IndexExpression,
    MatMulExpression,
    Model,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    VarType,
    affine_array_sum,
    quadratic_array_sum,
)

logger = logging.getLogger(__name__)


class ProblemClass(Enum):
    """Classification of an optimization problem."""

    LP = "lp"  # linear obj + linear constraints + all continuous
    QP = "qp"  # ≤quadratic obj + linear constraints + all continuous
    QCP = "qcp"  # linear obj + at least one quadratic constraint + all continuous
    QCQP = "qcqp"  # ≤quadratic obj + at least one quadratic constraint + all continuous
    MILP = "milp"  # linear obj + linear constraints + has integer/binary
    MIQP = "miqp"  # ≤quadratic obj + linear constraints + has integer/binary
    MIQCP = "miqcp"  # linear obj + at least one quadratic constraint + has integer/binary
    MIQCQP = "miqcqp"  # ≤quadratic obj + quadratic constraints + has integer/binary
    NLP = "nlp"  # general nonlinear + all continuous
    MINLP = "minlp"  # general nonlinear + has integer/binary


def classify_problem(model: Model) -> ProblemClass:
    """:func:`_classify_problem_uncached`, memoised on the model's structure
    (``discopt._structure_memo``): a solve classifies the same model several times."""
    from discopt._structure_memo import structure_memo

    return structure_memo(model, "classify_problem", _classify_problem_uncached)


def _classify_problem_uncached(model: Model) -> ProblemClass:
    """Classify a model into LP, QP, QCP, MILP, MIQP, MIQCP, NLP, or MINLP.

    Uses Rust structure detection for degree analysis of the objective
    and constraints. Falls back to NLP/MINLP if Rust bindings unavailable.

    Args:
        model: A discopt Model with objective and constraints.

    Returns:
        ProblemClass enum value.
    """
    has_integer = any(v.var_type in (VarType.BINARY, VarType.INTEGER) for v in model._variables)

    # #1520: narrowed. Only ``model_to_repr``'s documented declines (plus a missing
    # extension, which the docstring promises to survive) fall back to NLP/MINLP,
    # the always-valid class. The degree queries below are infallible Rust calls, so
    # they sit outside the try: a defect there must not read as "not an LP".
    if _repr_needs_objective(model):
        # No objective to classify: NLP/MINLP, exactly what the pre-#1520 blanket
        # handler answered for the AttributeError ``model_to_repr`` raises here.
        return ProblemClass.MINLP if has_integer else ProblemClass.NLP
    try:
        from discopt._repr_cache import readonly_model_repr

        repr = readonly_model_repr(model)  # only degree / quadratic-form queries
    except (ImportError, *_MODEL_TO_REPR_DECLINES) as exc:
        # Not merely an optimization: misrouting an LP/QP to the MINLP path is the
        # difference between the fast family and full spatial B&B, so a silent
        # degradation here reads as "the fast family didn't trigger".
        logger.debug(
            "Rust structure detection unavailable, classifying as NLP/MINLP: %s: %s",
            type(exc).__name__,
            exc,
        )
        return ProblemClass.MINLP if has_integer else ProblemClass.NLP

    obj_linear = repr.is_objective_linear()
    obj_quadratic = repr.is_objective_quadratic()
    # #1614 A-21: the degree analysis is syntactic, so ``0.0*(x+y)**2`` reads as
    # degree 2 and an LP left for the QP route. The exact arena walk already sums
    # the literal coefficients; a quadratic form whose Q has no entries is linear.
    if obj_quadratic and not obj_linear:
        obj_linear = _quadratic_form_is_linear(_objective_quadratic_form(model, repr))
    nonlinear_rows = [i for i in range(repr.n_constraints) if not repr.is_constraint_linear(i)]
    if hasattr(repr, "is_constraint_quadratic"):
        all_constraints_quadratic = all(repr.is_constraint_quadratic(i) for i in nonlinear_rows)
    else:
        all_constraints_quadratic = not nonlinear_rows
    # Same for constraint rows. Short-circuits on the first row with a genuine
    # quadratic term, so a real QCP pays for at most one extra walk here.
    all_constraints_linear = all_constraints_quadratic and all(
        _quadratic_form_is_linear(repr.constraint_quadratic_form(i)) for i in nonlinear_rows
    )

    if all_constraints_linear:
        if obj_linear:
            return ProblemClass.MILP if has_integer else ProblemClass.LP
        if obj_quadratic:
            return ProblemClass.MIQP if has_integer else ProblemClass.QP

    if all_constraints_quadratic:
        if obj_linear:
            return ProblemClass.MIQCP if has_integer else ProblemClass.QCP
        if obj_quadratic:
            return ProblemClass.MIQCQP if has_integer else ProblemClass.QCQP

    return ProblemClass.MINLP if has_integer else ProblemClass.NLP


def _quadratic_form_is_linear(form) -> bool:
    """True iff an arena quadratic form (``ModelRepr.*_quadratic_form``) has no
    nonzero second-degree coefficient.

    Exact, not a tolerance: the walk sums literal coefficients without
    differencing, so ``0.0*x**2`` and ``(x-x)**2`` come back with an empty Q while
    ``1e-300*x**2`` keeps its term. ``None`` (the walk declined) is not linear.
    """
    if form is None:
        return False
    return not any(v != 0.0 for v in form[2])


# Dense-Q budget for QP extraction (#863). Above this the extractor emits a sparse
# Q instead: a wide model with a narrow objective (watercontamination0202 is 106,711
# variables whose objective touches 101) cannot hold (n, n) float64 at all -- that
# is 91 GB. 256 MB corresponds to n ~= 5,657.
_QP_DENSE_Q_MAX_BYTES = 256 * 1024 * 1024

#: Seconds that reading the objective may take whatever the time limit is, so that no small
#: model, which the set-up clock lets pass, is ended here.
_QUICK_READ_S = 0.25

# Dense-constraint-matrix budget, the exact counterpart for A_eq / A_ub (#863).
# ``watercontamination0202`` is 107,209 rows x 106,711 columns; (m, n) float64 there
# is 91.5 GB, an equal-sized wall to the 91 GB dense Q above. Above this budget the
# extractors emit scipy CSR and consumers densify through ``dense_A()``.
_DENSE_A_MAX_BYTES = 256 * 1024 * 1024

# #1619 (A-12): a consumer that handles scipy.sparse end to end can ask for CSR at
# ANY size, not only beyond the budget above. The budget exists for consumers that
# densify (``dense_A()``); for one that does not, the dense form is pure cost -- the
# 2000-row chain LP of #1619 is 96 MB dense for 6,000 nonzeros, and its peak was
# 541 MB of copies of it. A ContextVar rather than a keyword because the matrix is
# assembled four rungs down the extraction ladder; the flag is scoped by
# :func:`sparse_constraint_matrices` and is off everywhere else, so every other
# caller keeps the dense-under-budget layout exactly.
_FORCE_SPARSE_A: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "discopt_force_sparse_A", default=False
)


#: #1619 (A-22): the same switch for the quadratic objective's ``Q`` (read by
#: :func:`_materialise_Q` and :func:`_quadratic_form_to_coefficients`), scoped by
#: :func:`sparse_qp_matrices`.
_FORCE_SPARSE_Q: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "discopt_force_sparse_Q", default=False
)


@contextlib.contextmanager
def sparse_qp_matrices():
    """Within this block, ``Q`` and the constraint matrices are emitted as CSR at any size.

    For a QP caller whose every consumer of ``Q``, ``A_eq`` and ``A_ub`` is
    sparse-aware (#1619 A-22): the ``solver="pounce"`` QP route. A dense ``Q`` of
    the issue's 4000-variable chain QP is 128 MB for 4000 nonzeros.
    """
    token_q = _FORCE_SPARSE_Q.set(True)
    try:
        with sparse_constraint_matrices():
            yield
    finally:
        _FORCE_SPARSE_Q.reset(token_q)


@contextlib.contextmanager
def sparse_constraint_matrices():
    """Within this block, constraint matrices are emitted as scipy CSR at any size.

    For a caller whose every consumer of ``A_eq`` / ``A_ub`` is sparse-aware (#1619).
    The entries are the same COO triples either way; only the container differs.
    """
    token = _FORCE_SPARSE_A.set(True)
    try:
        yield
    finally:
        _FORCE_SPARSE_A.reset(token)


# The quadratic/linear coefficients are read off the expression arena, always.
#
# There used to be a numeric probe here, and a wall-clock budget to stop it from
# eating a whole solve. Both are gone. The probe recovered a Hessian by finite
# differences -- one full model evaluation per SUPPORT PAIR, O(|support|^2) -- for
# a function whose coefficients the arena already holds exactly. Measured over the
# 150-instance MINLPLib MIQP family, probing cost 71,330 s against 5.99 s for the
# walk (up to 28,288 s on ``unitcommit_200_100_1_mod_8`` alone), and the walk
# declined on none of them. Extending that census to every readable BQP / IQP /
# MBQP / MIQP / QCP / MIQCP / BQCP instance -- 424 objectives and all 1,407,252 of
# their constraint rows, up to ``acopf_case13659pegase_qcqp`` at n = 199,281 /
# m = 191,097 -- the walk declined on nothing there either: 0 of 424 and 0 of
# 1,407,252. That is what lets a decline here be a loud refusal rather than a
# guess, and it is the number to re-measure before adding an operator the walk
# does not handle.
#
# It was also less accurate, which is the half that actually mattered. The probe
# identities are differences of nearly-equal floats, so they cancel: #866 records a
# sum of squares recovered as ``Q = 0`` and certified as a false optimum, and on
# ``chimera_mis-01`` the probe spent 275 s and then failed its own verification
# (-171.42 against a true -174.09). Budgeting that was a band-aid on an algorithm
# that should not have been running; deleting it is the fix. Where the walk
# declines, the fallback is the AD tape -- also exact -- and never a probe.


def _sp_issparse(x) -> bool:
    import scipy.sparse as _sp

    return bool(_sp.issparse(x))


#: What ``row_sense`` on :class:`LPData`/:class:`QPData` means, once, for both.
_ROW_SENSE_DOC = """``(m,)`` declared sense of each row of ``A_eq``: ``+1.0`` for a
    ``<=`` row, ``-1.0`` for a ``>=`` row, ``0.0`` for a true equality. Straight from
    :func:`discopt._relax.std_form.logical_block`, which is the code that chose the
    slack layout in the first place.

    ``None`` means "not carried" -- a consumer then falls back to inferring the
    senses from the marshaled matrix (``solver._decompose_eq_slack_form``), which is
    what every consumer used to do. That inference tests a slack coefficient against
    ``1e-15`` and reads its sign, i.e. it re-derives a structural fact the producer
    knew exactly and discarded (issue #1230 V3)."""


class LPData(NamedTuple):
    """Standard-form LP data: min c'x + d s.t. A_eq x = b_eq, x_l <= x <= x_u."""

    c: jnp.ndarray  # (n,) objective coefficients
    A_eq: jnp.ndarray  # (m, n) equality constraint matrix
    b_eq: jnp.ndarray  # (m,) equality RHS
    x_l: jnp.ndarray  # (n,) lower bounds
    x_u: jnp.ndarray  # (n,) upper bounds
    obj_const: float = 0.0  # constant term in objective
    row_sense: Optional[np.ndarray] = None  # (m,) see _ROW_SENSE_DOC


class QPData(NamedTuple):
    """Standard-form QP: min 0.5 x'Qx + c'x + d s.t. A_eq x = b_eq, bounds."""

    Q: jnp.ndarray  # (n, n) quadratic objective matrix (symmetric)
    c: jnp.ndarray  # (n,) linear objective coefficients
    A_eq: jnp.ndarray  # (m, n) equality constraint matrix
    b_eq: jnp.ndarray  # (m,) equality RHS
    x_l: jnp.ndarray  # (n,) lower bounds
    x_u: jnp.ndarray  # (n,) upper bounds
    obj_const: float = 0.0  # constant term in objective
    row_sense: Optional[np.ndarray] = None  # (m,) see _ROW_SENSE_DOC


LPData.row_sense.__doc__ = _ROW_SENSE_DOC
QPData.row_sense.__doc__ = _ROW_SENSE_DOC


def dense_Q(Q) -> np.ndarray:
    """Materialise a ``QPData.Q`` as a dense ``float64`` array.

    ``Q`` may be a dense array or a scipy sparse matrix (#863: a wide model with a
    narrow objective — ``watercontamination0202`` is 106,711 variables whose
    objective touches 101 — cannot hold a dense ``(n, n)`` ``Q``; that is 91 GB).

    Returns numpy, which is what these fields actually hold at runtime (the module
    header notes ``QPData`` is *annotated* for the JAX differentiation consumers but
    populated by the JAX-free extractors). The call sites that feed POUNCE's
    ``solve_qp_kkt`` cast at the boundary rather than have this function lie about
    its type.

    Every consumer must go through this rather than calling ``np.asarray`` on ``Q``
    directly. ``np.asarray`` on a scipy sparse matrix does **not** raise — it
    returns a 0-d object array wrapping the matrix — so a missed call site would
    silently feed garbage into a solver instead of failing loudly. That is the whole
    reason this helper exists.
    """
    try:
        import scipy.sparse as _sp

        if _sp.issparse(Q):
            return np.asarray(Q.toarray(), dtype=np.float64)
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        pass
    # Inspect BEFORE coercing to float64: np.asarray(obj_array, dtype=float) raises
    # a bare ValueError, which hides what actually went wrong.
    arr = np.asarray(Q)
    if arr.dtype == object or arr.ndim != 2:
        raise TypeError(
            f"QPData.Q densified to dtype={arr.dtype} ndim={arr.ndim}; a sparse "
            "matrix probably reached np.asarray without going through dense_Q()"
        )
    return np.asarray(arr, dtype=np.float64)


def dense_A(A) -> np.ndarray:
    """Materialise a constraint matrix as a dense ``float64`` 2-D array.

    Covers ``LPData.A_eq``, ``QPData.A_eq`` and ``QCPData.A_ub`` / ``A_eq``. Each
    may be a dense array or a scipy sparse matrix (#863). The dense form is
    ``(m, n)``: on ``watercontamination0202`` — 106,711 variables, 107,209 rows —
    that is **91.5 GB**, an equal-sized wall to the 91 GB dense ``Q`` that the same
    issue removed, and it is why extraction on that instance never returns.

    The sibling of :func:`dense_Q`, and for the same reason. ``np.asarray`` on a
    scipy sparse matrix does **not** raise — it returns a 0-d object array wrapping
    the matrix — so a consumer that keeps calling ``np.asarray(lp_data.A_eq)``
    directly would silently feed garbage into a solver instead of failing. Every
    consumer must go through this, and it raises loudly (``TypeError`` naming the
    cause) if it ever yields an object array or a non-2-D result, which is the
    signature of a missed call site.

    Returns numpy, which is what these fields actually hold at runtime (the module
    header notes the data classes are *annotated* for the JAX consumers but
    populated by the JAX-free extractors); the sites that feed POUNCE's
    ``solve_qp_kkt`` cast at that boundary rather than have this function lie
    about its type.
    """
    try:
        import scipy.sparse as _sp

        if _sp.issparse(A):
            return np.asarray(A.toarray(), dtype=np.float64)
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        pass
    # Inspect BEFORE coercing to float64: np.asarray(obj_array, dtype=float) raises
    # a bare ValueError, which hides what actually went wrong.
    arr = np.asarray(A)
    if arr.dtype == object or arr.ndim != 2:
        raise TypeError(
            f"constraint matrix densified to dtype={arr.dtype} ndim={arr.ndim}; a "
            "sparse matrix probably reached np.asarray without going through dense_A()"
        )
    return np.asarray(arr, dtype=np.float64)


class QuadraticConstraintData(NamedTuple):
    """Quadratic row data: 0.5 x'Qx + c'x sense rhs."""

    Q: jnp.ndarray
    c: jnp.ndarray
    sense: str
    rhs: float


class QCPData(NamedTuple):
    """Standard-form QCP/QCQP data with explicit linear and quadratic rows."""

    Q: jnp.ndarray  # (n, n) quadratic objective matrix (symmetric)
    c: jnp.ndarray  # (n,) linear objective coefficients
    A_ub: jnp.ndarray  # (m_ub, n) linear inequality matrix
    b_ub: jnp.ndarray  # (m_ub,) linear inequality RHS
    A_eq: jnp.ndarray  # (m_eq, n) linear equality matrix
    b_eq: jnp.ndarray  # (m_eq,) linear equality RHS
    quadratic_constraints: tuple[QuadraticConstraintData, ...]
    x_l: jnp.ndarray  # (n,) lower bounds
    x_u: jnp.ndarray  # (n,) upper bounds
    obj_const: float = 0.0  # constant term in objective


def _get_variable_bounds(model: Model):
    """Extract flat lower and upper bounds from model variables.

    Returns numpy arrays to avoid JAX device-transfer overhead during
    extraction.  POUNCE's ``solve_lp_kkt``/``solve_qp_kkt`` consume numpy
    directly; only the ``custom_jvp`` differentiation wrappers convert to
    ``jnp.array``, and only for the tangent solve.
    """
    lb_parts = []
    ub_parts = []
    for v in model._variables:
        lb_parts.append(v.lb.flatten())
        ub_parts.append(v.ub.flatten())
    n = sum(v.size for v in model._variables)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    lb = np.concatenate(lb_parts).astype(np.float64)
    ub = np.concatenate(ub_parts).astype(np.float64)
    return lb, ub


# ---------------------------------------------------------------------------
# Algebraic coefficient extraction (no autodiff)
# ---------------------------------------------------------------------------


def _compute_var_offset(var: Variable, model: Model) -> int:
    """Return the starting offset of a variable in the flat x vector.

    Delegates to ``Model._flat_var_offset``, which memoizes an exclusive prefix-sum
    table and rebuilds it only when the (append-only) variable list grows, so each
    lookup is O(1). This function used to re-sum ``model._variables[: var._index]``
    from scratch — O(n_vars) per *variable reference* — which is the very quadratic
    that #654 removed everywhere else and that never got removed here.

    That omission is why extraction on ``watercontamination0202`` never returned.
    It has 106,711 variables and 107,209 constraints; the walk resolves an offset
    per variable reference per row, at a measured mean ``var._index`` of 59,909.
    Measured on that instance, sampling rows with a stride across the whole range
    (sampling only the FIRST rows hides it — they reference the lowest indices,
    where the scan is cheapest):

        rescan (before)      4.108 ms/row  ->  440 s over 107,209 rows
        memoized (after)     0.012 ms/row  ->    1.3 s
                                                340x

    Pure speedup: ``_variables`` only ever grows and a Variable's ``_index`` /
    ``size`` are immutable after construction, so the returned offset is identical
    to the rescan's (see the docstring on ``Model._flat_var_offset``).
    """
    return model._flat_var_offset(var)


# #1720: the dense autodiff LP extractor builds a dense ``(rows, n)`` Jacobian and
# then dense ``A`` rows of the same size; peak memory is a small multiple of this.
# A 1000x1000 transport LP is 2000 x 1,000,000 float64 = 16 GB of Jacobian, and it
# was SIGKILLed at ~38 GB. Beyond this budget the extractor refuses loudly. Not a
# tuning knob: a model this size is never meant to reach a dense extractor, and the
# refusal is the signal that a sparse rung is missing a construct.
_AUTODIFF_DENSE_MAX_BYTES = 2 * 1024**3


class LPExtractionTooLargeError(RuntimeError):
    """The only extractor that accepts the model would need a dense matrix too large to build."""


class _NotLinearError(Exception):
    """Raised when an expression is not linear."""


class _NotQuadraticError(Exception):
    """Raised when an expression is not quadratic (at most degree 2)."""


#: The documented declines of every rung of the ``extract_*_data`` ladders (#1520).
#: Each rung raises one of these when it cannot represent the model; anything else
#: is a defect in the rung and propagates rather than silently falling through.
_EXTRACTION_DECLINES = (_NotLinearError, _NotQuadraticError)


class ClassificationMismatchError(RuntimeError):
    """A model classified LP/QP whose objective is not affine/quadratic.

    Raised by the tape extraction rungs, which build the LP/QP objective from
    derivatives at the origin and are therefore exact only when the classifier was
    right. A mismatch is a classifier defect; linearising anyway produced a
    certified false optimum (``minimize x - 2*x**(1 + 2**-43)`` on ``[0, 8]``
    reported ``optimal`` 0 where the optimum is -8, while ``max_degree`` read the
    power as linear within 1e-12). Refusing is the only sound answer here: the JAX
    rung behind the tape linearises just as blindly.
    """


#: Deterministic probe patterns shared by the tape rungs' soundness gates: two, so
#: one cannot agree by coincidence, the second not a multiple of the first.
_TAPE_PROBE_PATTERNS = ((7, 1.0), (5, -0.5))


def _tape_probe_points(model: Model, n_orig: int):
    """The tape gates' probe points, clipped into the variable box."""
    lb_p, ub_p = _get_variable_bounds(model)
    for _period, _scale in _TAPE_PROBE_PATTERNS:
        x_probe = np.array(
            [_scale * ((j % _period) + 1) / _period for j in range(n_orig)], dtype=np.float64
        )
        x_probe = np.clip(x_probe, lb_p, ub_p)
        yield np.where(np.isfinite(x_probe), x_probe, 0.0)


def _check_tape_objective_model(ev, model: Model, n_orig: int, kind: str, model_of) -> None:
    """Raise :class:`ClassificationMismatchError` unless the tape objective matches
    ``model_of(x) -> (value, magnitude)`` at the probe points.

    ``magnitude`` is the sum of the model's term magnitudes at ``x``: the rounding
    error of a correct extraction scales with it, not with the (possibly cancelled)
    value, so a genuine LP with large cancelling coefficients is not refused.
    """
    for x_probe in _tape_probe_points(model, n_orig):
        f_probe = float(ev.evaluate_objective(x_probe))
        f_model, magnitude = model_of(x_probe)
        tol = 1e-9 * (1.0 + abs(f_probe) + magnitude)
        if not (np.isfinite(f_probe) and abs(f_probe - f_model) <= tol):
            raise ClassificationMismatchError(
                f"model {model.name!r} was classified with a {kind} objective, but the "
                f"objective is {f_probe!r} at a probe point where its {kind} model from "
                f"the origin gives {f_model!r}. The classifier is wrong for this model; "
                f"refusing to replace the objective by that model."
            )


#: What ``discopt._rust.model_to_repr`` raises for a model it cannot represent
#: (#1520): ``ValueError`` for an unrepresentable construct (a disjunctive row, a
#: bad sense, a shape it cannot lower), ``TypeError`` for an expression type its
#: converter has no arm for (``CustomCall``, an unsupported index component) and
#: ``IndexError`` for a subscript it refuses (a boolean index, an out-of-range
#: component). Every narrowed ``model_to_repr`` call site absorbs exactly these.
MODEL_TO_REPR_DECLINES = (ValueError, TypeError, IndexError)
_MODEL_TO_REPR_DECLINES = MODEL_TO_REPR_DECLINES


def _repr_needs_objective(model: Model) -> bool:
    """True when ``model_to_repr`` cannot be asked about ``model`` at all: it has
    no Python objective and no fast-API builder that could carry one.

    ``model_to_repr`` reads ``model._objective.expression`` unconditionally on
    that path and fails with a bare ``AttributeError`` on ``None`` -- not one of
    :data:`_MODEL_TO_REPR_DECLINES`, and too generic to catch without hiding
    defects -- so callers test for it up front (#1520).
    """
    return getattr(model, "_objective", None) is None and getattr(model, "_builder", None) is None


def _model_repr_or_decline(model: Model, decline: type[Exception]):
    """``model_to_repr(model, model._builder)``, re-raising its documented declines
    as ``decline`` (one of :data:`_EXTRACTION_DECLINES`) so an extraction ladder can
    absorb exactly the declines and nothing else (#1520).

    Read through :func:`discopt._repr_cache.readonly_model_repr` (#2706): every
    caller (the LP and QP extractors) only queries the repr -- each method it calls
    takes ``&self`` -- and none hands it on, so the memo the scaling diagnostics and
    the classifier already filled for this model state is reused instead of
    marshalling the model again. A miss is the same ``model_to_repr`` call, and its
    exceptions propagate unchanged, so the declines below are the same."""
    from discopt._repr_cache import readonly_model_repr

    if _repr_needs_objective(model):
        raise decline("model has no objective, so it has no Rust repr")
    try:
        return readonly_model_repr(model)
    except _MODEL_TO_REPR_DECLINES as exc:
        raise decline(f"model has no Rust repr: {type(exc).__name__}: {exc}") from exc


def _broadcast_count(node, total: Optional[int]) -> int:
    """How often a ``dm.sum`` over ``total`` entries counts each entry of ``node``.

    A term smaller than the summed array is broadcast: in ``dm.sum(x + y)`` over three
    entries a scalar ``y`` counts three times. ``total`` is ``None`` outside a sum.
    Raises :class:`_NotLinearError` where the shape of ``node`` is not known.
    """
    if total is None or total == 1:
        return 1
    size = _static_size(node)
    if size == 0:
        return 0
    if total % size:
        raise _NotLinearError(f"{size} entries do not broadcast to {total}")
    return total // size


def _static_size(node) -> int:
    shape = static_shape(node)
    if shape is None:
        raise _NotLinearError(f"{type(node).__name__} of unknown shape inside a sum")
    return math.prod(shape)


def _extract_linear_coefficients(expr, model: Model, n: int):
    """Walk an expression tree to extract linear coefficients and constant.

    Returns (coefficients, constant) where:
      - coefficients is a numpy array of shape (n,) with coefficient for each variable slot
      - constant is a float scalar

    Dense wrapper over :func:`_extract_linear_coefficients_sparse`; bit-identical to
    it, because the dict accumulates exactly the same additions in the same order
    starting from the same 0.0. Callers that assemble many rows should use the sparse
    form directly and never materialise the full-width vector (#863).

    Raises _NotLinearError if the expression is not linear.
    """
    terms, const = _extract_linear_coefficients_sparse(expr, model, n)
    c = np.zeros(n, dtype=np.float64)
    for _i, _v in terms.items():
        c[_i] = _v
    return c, const


def _extract_linear_coefficients_sparse(expr, model: Model, n: int):
    """As :func:`_extract_linear_coefficients`, but keeping the row SPARSE.

    Returns ``(terms, constant)`` where ``terms`` is ``{flat_index: coefficient}``
    in first-touch order. This is what lets ``_extract_constraints_algebraic``
    assemble a (107,209 x 106,711) matrix without a 91.5 GB dense intermediate
    (#863) — the dense full-width row per constraint was never needed, only its
    nonzeros are.

    Raises _NotLinearError if the expression is not linear.
    """
    terms: dict[int, float] = {}
    const = 0.0

    def _add(i: int, v: float) -> None:
        # The dense predecessor got this bound check for free from numpy (and, for a
        # negative index, silently wrote the WRONG slot via numpy wraparound).
        # _NotLinearError rather than IndexError so the dispatcher falls through to
        # the next extractor exactly as it did on the IndexError before.
        if not 0 <= i < n:
            raise _NotLinearError(f"variable slot {i} outside the model's {n} flat slots")
        terms[i] = terms.get(i, 0.0) + v

    def _walk(root):
        # ``total`` is the number of entries the enclosing ``sum(...)`` adds, where a
        # size>1 (sub)expression contributes a single scalar row (its element sum
        # with a *uniform* scale, times :func:`_broadcast_count`), and None outside
        # one. Outside a sum, encountering a size>1 array node
        # in scalar position means the whole body is vector-valued: the algebraic
        # extractor would collapse it to one summed row (C-29), certifying an
        # infeasible point. Refuse instead so extract_lp_data() routes the body to
        # the per-component autodiff extractor (one LP row per element).
        #
        # **Iterative, not recursive (#1064).** A ``.nl`` body is a left-leaning
        # ``((((a+b)+c)+d)+...)`` chain one node deep per term, so a recursive walk
        # needs one Python frame per term and dies on ordinary corpus instances:
        # ``sporttournament40``, ``edgecross24-057`` and 15 others raised
        # ``RecursionError`` here, which the caller reports as "this row is not
        # linear" -- indistinguishable from a genuinely nonlinear row. Children are
        # pushed in reverse so they pop in source order, keeping the floating-point
        # accumulation into ``terms``/``const`` bit-identical (CLAUDE.md §5 regime 1).
        nonlocal const

        stack: list[tuple[object, float, Optional[int]]] = [(root, 1.0, None)]
        while stack:
            node, scale, total = stack.pop()

            if isinstance(node, Constant):
                val = node.value
                if val.ndim == 0 or val.size == 1:
                    const += scale * _broadcast_count(node, total) * float(val.reshape(()))
                else:
                    raise _NotLinearError("Array constant in unexpected position")
                continue

            if isinstance(node, Variable):
                offset = _compute_var_offset(node, model)
                if node.size == 1:
                    _add(offset, scale * _broadcast_count(node, total))
                elif total is not None:
                    scale *= _broadcast_count(node, total)
                    # Inside sum(): sum(scale * x) = scale * Σ x_j (uniform scale).
                    for j in range(node.size):
                        _add(offset + j, scale)
                else:
                    raise _NotLinearError(
                        "Array variable in scalar position (vector-valued body); "
                        "routing to the per-component extractor"
                    )
                continue

            if isinstance(node, IndexExpression):
                # A chained integer index (`x[k][s]`) names one slot too (#2293).
                chained = resolve_scalar_slot(node, model)
                if chained is not None and not isinstance(node.base, Variable):
                    _add(chained, scale * _broadcast_count(node, total))
                    continue
                if isinstance(node.base, Variable):
                    # One resolver for every index form (#1952, the #941 pattern):
                    # the old fast path computed ``offset + int(idx)``, so ``a[-1]``
                    # named the slot of the variable declared before ``a`` and a
                    # partial index ``A[1]`` on a 2-D variable named ``A[0, 1]``.
                    slot = resolve_scalar_slot(node, model)
                    if slot is None:
                        # Sliced/partial/out-of-range subscript or a gather: this
                        # scalar extractor cannot express it.
                        raise _NotLinearError(
                            f"non-scalar index {node.index!r} on {node.base.name}"
                        )
                    _add(slot, scale * _broadcast_count(node, total))
                    continue
                raise _NotLinearError(f"IndexExpression on non-variable: {type(node.base)}")

            if isinstance(node, BinaryOp):
                if node.op == "+":
                    stack.append((node.right, scale, total))
                    stack.append((node.left, scale, total))
                    continue
                if node.op == "-":
                    stack.append((node.right, -scale, total))
                    stack.append((node.left, scale, total))
                    continue
                if node.op == "*":
                    # One side must be a scalar constant for linearity. A size>1 array
                    # constant here raises _NotLinearError from _eval_const (the scale
                    # would differ per element), which routes to the per-component
                    # extractor rather than collapsing.
                    if _is_const_expr(node.left):
                        cval = _eval_const(node.left)
                        stack.append((node.right, scale * cval, total))
                        continue
                    if _is_const_expr(node.right):
                        cval = _eval_const(node.right)
                        stack.append((node.left, scale * cval, total))
                        continue
                    raise _NotLinearError("Product of two variable expressions")
                if node.op == "/":
                    if _is_const_expr(node.right):
                        cval = _eval_const(node.right)
                        if cval == 0.0:
                            raise _NotLinearError("Division by a constant that evaluates to 0")
                        stack.append((node.left, scale / cval, total))
                        continue
                    raise _NotLinearError("Division by variable expression")
                raise _NotLinearError(f"Non-linear operator: {node.op}")

            if isinstance(node, UnaryOp):
                if node.op == "neg":
                    stack.append((node.operand, -scale, total))
                    continue
                raise _NotLinearError(f"Non-linear unary op: {node.op}")

            if isinstance(node, SumOverExpression):
                for term in reversed(node.terms):
                    stack.append((term, scale, total))
                continue

            if isinstance(node, SumExpression):
                # A FULL reduction sums its operand to a scalar: element-collapse
                # is legitimate here (uniform scale), so allow array nodes beneath
                # this point. An AXIS reduction is array-valued — ``sum(A, axis=1)``
                # is one row per row of ``A`` — so descending would fold rows the
                # model keeps apart and emit ``sum(A) <= b`` for ``sum(A, axis=1)
                # <= b``, a strictly larger feasible set certified as the answer
                # (#1160). Refuse so ``extract_lp_data()`` routes the body to the
                # tape/autodiff extractor, which fans it out into one row per
                # element. Inside a sum an enclosing reduction already
                # sums every element with this same uniform scale, and summing a
                # partial sum's elements is summing the operand's, so the collapse
                # is exact there and stays allowed.
                if total is None and not sum_is_full_reduction(node):
                    raise _NotLinearError(
                        "axis-reduced sum in scalar position (vector-valued body); "
                        "routing to the per-component extractor"
                    )
                scale *= _broadcast_count(node, total)
                # ``dm.sum(C * x)``: one coefficient per entry. The generic descent
                # below refuses the array ``C`` (a non-uniform scale), which sent
                # the vectorized form -- and #1712's ``dm.sum`` fold -- to the
                # per-component extractor, or out of the affine-square proof.
                affine = affine_array_sum(node)
                if affine is not None:
                    var, coefs = affine
                    offset = _compute_var_offset(var, model)
                    for j in range(coefs.size):
                        _add(offset + j, scale * float(coefs[j]))
                    continue
                stack.append((node.operand, scale, _static_size(node.operand)))
                continue

            if isinstance(node, MatMulExpression):
                # Only the scalar dot product ``c @ x`` / ``x @ c`` of a 1-D
                # constant and a 1-D variable of the same length is read here.
                # Any other rank is array-valued: ``c @ X`` with a 2-D ``X`` read
                # ``c[j]`` for every flat entry of ``X`` (an IndexError, or a wrong
                # coefficient when the sizes happened to fit; #1845). Decline so the
                # per-component rungs, which follow numpy's shapes, take the row.
                if isinstance(node.left, Constant) and isinstance(node.right, Variable):
                    mat, var = node.left.value, node.right
                elif isinstance(node.right, Constant) and isinstance(node.left, Variable):
                    mat, var = node.right.value, node.left
                else:
                    raise _NotLinearError("MatMul between non-trivial expressions")
                if mat.ndim != 1 or len(var.shape) != 1 or mat.shape[0] != var.size:
                    raise _NotLinearError("MatMul returning an array in scalar context")
                offset = _compute_var_offset(var, model)
                scale *= _broadcast_count(node, total)
                for j in range(var.size):
                    _add(offset + j, scale * float(mat[j]))
                continue

            raise _NotLinearError(f"Unhandled expression type: {type(node).__name__}")

    _walk(expr)
    return terms, const


def _materialise_Q(terms: dict[tuple[int, int], float], n: int) -> np.ndarray:
    """Assemble a Hessian from ``{(row, col): value}`` accumulated entries (#863).

    Dense while ``(n, n)`` float64 fits ``_QP_DENSE_Q_MAX_BYTES``, scipy CSR beyond
    it. ``dense_Q()`` re-densifies for consumers.

    #863's bit-identity argument used to read "the dict performs the same ``+=``
    additions in the same order starting from the same 0.0", which was true when this
    was written and is **no longer**: #1397 made each cell an exact ``math.fsum`` of
    its contributions, because the cell's *sign* is read downstream as a convexity
    certificate and a running ``+=`` could invert it. So this now assembles values
    that differ from the dense predecessor's in the last ulp — by construction, in the
    direction of the exact sum. The assembly itself is still a plain write and adds no
    error of its own; what changed is the summation upstream, not this function.

    The dict is what makes the sparse arm reachable at all. ``np.zeros((n, n))`` is
    91 GB on ``watercontamination0202`` (106,711 variables); macOS *allows* that
    allocation because zero pages are mapped lazily, so it does not raise — it just
    makes the first full read of the array catastrophic. Measured on that instance,
    a single ``Q @ x`` against the lazily-allocated dense Q (holding 4,017 nonzeros)
    took **16.0 s**. Accumulating entries instead keeps peak memory at O(nnz), so
    the dense matrix never has to exist even transiently.

    Mirrors :func:`_materialise_A`, which did the same for the constraint matrix.
    """
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if (n * n * 8) <= _QP_DENSE_Q_MAX_BYTES and not _FORCE_SPARSE_Q.get():
        Q = np.zeros((n, n), dtype=np.float64)
        for (_i, _j), _v in terms.items():
            Q[_i, _j] = _v
        return Q
    import scipy.sparse as _sp

    if not terms:
        # csr_matrix((data, (row, col))) needs non-empty index arrays to infer dtype.
        return cast(np.ndarray, _sp.csr_matrix((n, n), dtype=np.float64))
    r = np.fromiter((k[0] for k in terms), dtype=np.intp, count=len(terms))
    c = np.fromiter((k[1] for k in terms), dtype=np.intp, count=len(terms))
    v = np.fromiter(terms.values(), dtype=np.float64, count=len(terms))
    # Annotated ndarray because that is what every consumer sees after dense_Q();
    # the sparse arm is deliberately outside the annotation, exactly as the repr
    # extractor's producer is (c525f519).
    return cast(np.ndarray, _sp.csr_matrix((v, (r, c)), shape=(n, n)))


def _quadratic_terms_nonempty(terms: dict[tuple[int, int], float], tol: float = 1e-12) -> bool:
    """``_quadratic_row_has_terms`` on the pre-materialisation accumulator.

    Identical predicate (entries absent from the dict are exactly 0.0 in both arms),
    but it never needs the matrix, so a QCP row can be classified linear-or-quadratic
    without materialising anything (#863).
    """
    return any(abs(_v) > tol for _v in terms.values())


def _extract_quadratic_coefficients(expr, model: Model, n: int):
    """Walk expression tree to extract quadratic and linear coefficients.

    Returns (Q, c, constant) where:
      - Q is the Hessian (f = 0.5 x'Qx + c'x + const): a dense (n, n) numpy array
        while that fits ``_QP_DENSE_Q_MAX_BYTES``, scipy CSR beyond it (#863) --
        consumers densify through :func:`dense_Q`
      - c is (n,) numpy array of linear coefficients
      - constant is a float scalar

    Callers that only need the *predicate* "does this have quadratic terms" or the
    nonzero entries should use :func:`_extract_quadratic_terms` and avoid
    materialising anything.

    Raises _NotQuadraticError if the expression has degree > 2.
    """
    terms, c, const = _extract_quadratic_terms(expr, model, n)
    return _materialise_Q(terms, n), c, const


def _extract_quadratic_terms(expr, model: Model, n: int):
    """As :func:`_extract_quadratic_coefficients`, but keeping the Hessian SPARSE.

    Returns ``(terms, c, constant)`` with ``terms`` a ``{(row, col): value}`` dict in
    first-touch order. The full-width ``(n, n)`` Hessian was never needed by the
    walk, only its nonzeros; see :func:`_materialise_Q` for why it must not be
    allocated on a wide model.
    """
    # #1397: each Hessian cell keeps the LIST of contributions and is summed
    # exactly by ``math.fsum`` at the end, not accumulated with a running ``+=``.
    # A running sum makes the cell's error ``O(n * u * sum|v|)``, and the cell's
    # *sign* is read downstream as a convexity certificate: ``perspective.py``
    # gates on ``Q[j, j] <= _ZERO_TOL`` (1e-12) to decide a term is not a positive
    # square. Measured on ``1e16*x*x - 1.0*x*x - 1e16*x*x + 0.5*x*x``, whose exact
    # ``Q[0,0]`` is -1.0: the running sum loses the -1.0 below ulp(1e16) = 2.0,
    # cancels the two large terms to 0.0, and lands on **+1.0**. A *concave* term
    # was therefore offered as a perspective candidate with ``q = 0.5`` and
    # emitted -- a perspective lift is only valid for a convex square, so the
    # strengthened relaxation cuts off feasible points and the bound is false.
    # Every coefficient is a double, hence an exact binary rational, so the exact
    # sum of a cell is representable and ``fsum`` returns it correctly rounded
    # once: the sign and zero-ness downstream become exact rather than
    # order-dependent. See docs/dev/1397-absolute-tolerance-audit-2026-09-20.md §6.11.
    q_contrib: dict[tuple[int, int], list[float]] = {}
    c = np.zeros(n, dtype=np.float64)
    const = 0.0

    def _qadd(i: int, j: int, v: float) -> None:
        # The dense predecessor got this bound check for free from numpy (and, for a
        # negative index, silently wrote the WRONG cell via numpy wraparound).
        # _NotQuadraticError rather than IndexError so the dispatcher falls through
        # to the next extractor exactly as it did on the IndexError before.
        if not (0 <= i < n and 0 <= j < n):
            raise _NotQuadraticError(f"Hessian cell ({i}, {j}) outside the model's {n} flat slots")
        q_contrib.setdefault((i, j), []).append(v)

    def _get_var_index(node):
        """Get the flat variable index for a variable-like node, or None."""
        if isinstance(node, Variable):
            if node.size != 1:
                return None
            return _compute_var_offset(node, model)
        if isinstance(node, IndexExpression):
            # #941: the bare-int fast path was `offset + int(idx)`, wrong for a
            # negative index. (The `ravel_multi_index` fallback below it already
            # refused negatives, by raising — so only the fast path was unsound.)
            return resolve_scalar_slot(node, model)
        return None

    def _walk(root):
        # See _extract_linear_coefficients._walk: ``total`` counts the entries of
        # the enclosing sum() reduction, where a size>1 array variable legitimately
        # collapses to a single scalar term, and is None outside one. There, an array
        # variable in scalar position means a vector-valued body that must NOT be
        # collapsed to one row (C-29) — refuse so the caller routes to the autodiff extractor.
        #
        # **Iterative, not recursive (#1064).** A ``.nl`` objective is a
        # left-leaning ``((((a+b)+c)+d)+...)`` chain one node deep per term, so a
        # recursive walk needs one Python frame per term and dies on the ordinary
        # case: ``squfl025-040`` (1000 terms) and ``squfl015-080`` (1200) both
        # raised ``RecursionError`` here, which ``_extract_quadratic_coefficients``
        # reports as "not quadratic". A genuinely convex separable MIQP therefore
        # failed to be *recognised* as one — no Hessian, no convex route, no
        # perspective structure — purely because its objective was long. The work
        # stack removes the depth limit; nothing else about the walk changes.
        #
        # Children are pushed in reverse so they pop in source order: the
        # accumulations into ``c``/``const`` are floating-point sums, and reordering
        # them would perturb the last ulp of every extracted coefficient — a
        # bound-neutral change under CLAUDE.md §5 regime 1 must be bit-identical, so
        # the order is preserved deliberately. (``q_terms`` no longer depends on this:
        # #1397 made each Hessian cell an exact ``math.fsum`` of its contributions, so
        # it is order-independent by construction. ``c``/``const`` still are, which is
        # why the order still matters here.)
        nonlocal const

        stack: list[tuple[object, float, Optional[int]]] = [(root, 1.0, None)]
        while stack:
            node, scale, total = stack.pop()

            if isinstance(node, Constant):
                val = node.value
                if val.ndim == 0 or val.size == 1:
                    const += scale * _broadcast_count(node, total) * float(val.reshape(()))
                else:
                    raise _NotQuadraticError("Array constant in unexpected position")
                continue

            if isinstance(node, (Variable, IndexExpression)):
                idx = _get_var_index(node)
                if idx is not None:
                    c[idx] += scale * _broadcast_count(node, total)
                    continue
                if isinstance(node, Variable) and node.size > 1:
                    if total is None:
                        raise _NotQuadraticError(
                            "Array variable in scalar position (vector-valued body); "
                            "routing to the per-component extractor"
                        )
                    offset = _compute_var_offset(node, model)
                    scale *= _broadcast_count(node, total)
                    for j in range(node.size):
                        c[offset + j] += scale
                    continue
                raise _NotQuadraticError(f"Cannot extract index from {node}")

            if isinstance(node, BinaryOp):
                if node.op == "+":
                    stack.append((node.right, scale, total))
                    stack.append((node.left, scale, total))
                    continue
                if node.op == "-":
                    stack.append((node.right, -scale, total))
                    stack.append((node.left, scale, total))
                    continue
                if node.op == "*":
                    # Check: const * expr, expr * const, or var * var
                    if _is_const_expr(node.left):
                        cval = _eval_const(node.left)
                        stack.append((node.right, scale * cval, total))
                        continue
                    if _is_const_expr(node.right):
                        cval = _eval_const(node.right)
                        stack.append((node.left, scale * cval, total))
                        continue
                    scale *= _broadcast_count(node, total)
                    # var * var => quadratic term
                    # Q is the Hessian: f = 0.5 x'Qx, so d²(c*xi*xj)/dxi dxj = c,
                    # but d²(c*xi²)/dxi² = 2c. We store the Hessian directly.
                    idx_l = _get_var_index(node.left)
                    idx_r = _get_var_index(node.right)
                    if idx_l is not None and idx_r is not None:
                        if idx_l == idx_r:
                            _qadd(idx_l, idx_r, 2.0 * scale)
                        else:
                            _qadd(idx_l, idx_r, scale)
                            _qadd(idx_r, idx_l, scale)
                        continue
                    # Handle (const * var) * var or var * (const * var):
                    # e.g., (Q[i,j] * x[i]) * x[j] from left-to-right evaluation
                    cv_l = _try_extract_const_var(node.left, model)
                    if cv_l is not None and idx_r is not None:
                        cval, idx_l2 = cv_l
                        if idx_l2 == idx_r:
                            _qadd(idx_l2, idx_r, 2.0 * scale * cval)
                        else:
                            _qadd(idx_l2, idx_r, scale * cval)
                            _qadd(idx_r, idx_l2, scale * cval)
                        continue
                    cv_r = _try_extract_const_var(node.right, model)
                    if cv_r is not None and idx_l is not None:
                        cval, idx_r2 = cv_r
                        if idx_l == idx_r2:
                            _qadd(idx_l, idx_r2, 2.0 * scale * cval)
                        else:
                            _qadd(idx_l, idx_r2, scale * cval)
                            _qadd(idx_r2, idx_l, scale * cval)
                        continue
                    raise _NotQuadraticError("Product of non-simple variable expressions")
                if node.op == "/":
                    if _is_const_expr(node.right):
                        cval = _eval_const(node.right)
                        if cval == 0.0:
                            raise _NotQuadraticError("Division by a constant that evaluates to 0")
                        stack.append((node.left, scale / cval, total))
                        continue
                    raise _NotQuadraticError("Division by variable expression")
                if node.op == "**":
                    # x**2 => quadratic
                    if _is_const_expr(node.right):
                        pval = _eval_const(node.right)
                        # Exact only (#2191 class): ``x**(2 + 2**-42)`` is not a
                        # quadratic; a 1e-12 window extracted it as one.
                        if pval == 2.0:
                            idx = _get_var_index(node.left)
                            if idx is not None:
                                # x^2 = 0.5 * 2 * x^2
                                _qadd(idx, idx, 2.0 * scale * _broadcast_count(node, total))
                                continue
                        if pval == 1.0:
                            stack.append((node.left, scale, total))
                            continue
                        if pval == 0.0:
                            const += scale * _broadcast_count(node, total)
                            continue
                    raise _NotQuadraticError(f"Power with exponent {node.right}")
                raise _NotQuadraticError(f"Unknown binary op: {node.op}")

            if isinstance(node, UnaryOp):
                if node.op == "neg":
                    stack.append((node.operand, -scale, total))
                    continue
                raise _NotQuadraticError(f"Non-linear unary op: {node.op}")

            if isinstance(node, SumOverExpression):
                for term in reversed(node.terms):
                    stack.append((term, scale, total))
                continue

            if isinstance(node, SumExpression):
                # Full reduction: array collapse legitimate below here. Axis
                # reduction: array-valued, one row per surviving element, so
                # descending would fold separate rows into one (#1160) — see the
                # matching guard in ``_extract_linear_coefficients_sparse``.
                if total is None and not sum_is_full_reduction(node):
                    raise _NotQuadraticError(
                        "axis-reduced sum in scalar position (vector-valued body); "
                        "routing to the per-component extractor"
                    )
                scale *= _broadcast_count(node, total)
                # ``dm.sum(C * x)``: see ``_extract_linear_coefficients_sparse``.
                affine = affine_array_sum(node)
                if affine is not None:
                    var, coefs = affine
                    offset = _compute_var_offset(var, model)
                    for j in range(coefs.size):
                        c[offset + j] += scale * float(coefs[j])
                    continue
                # ``dm.sum(V * x[R] * x[C])``, a builder quadratic objective
                # (#1802): each entry is the scalar ``v * x_r * x_c`` of the
                # var*var arm above, with the same Hessian convention.
                quad = quadratic_array_sum(node)
                if quad is not None:
                    var, rows, cols, vals = quad
                    offset = _compute_var_offset(var, model)
                    for r, cc, v in zip(rows.tolist(), cols.tolist(), vals.tolist()):
                        if r == cc:
                            _qadd(offset + r, offset + r, 2.0 * scale * v)
                        else:
                            _qadd(offset + r, offset + cc, scale * v)
                            _qadd(offset + cc, offset + r, scale * v)
                    continue
                stack.append((node.operand, scale, _static_size(node.operand)))
                continue

            if isinstance(node, MatMulExpression):
                # Linear parts of QP rows: the 1-D dot product only (#1845; see
                # the same arm of the LP walk).
                if isinstance(node.left, Constant) and isinstance(node.right, Variable):
                    mat, var = node.left.value, node.right
                elif isinstance(node.right, Constant) and isinstance(node.left, Variable):
                    mat, var = node.right.value, node.left
                else:
                    raise _NotQuadraticError("MatMul between non-trivial expressions")
                if mat.ndim != 1 or len(var.shape) != 1 or mat.shape[0] != var.size:
                    raise _NotQuadraticError("MatMul returning an array")
                offset = _compute_var_offset(var, model)
                scale *= _broadcast_count(node, total)
                for j in range(var.size):
                    c[offset + j] += scale * float(mat[j])
                continue

            raise _NotQuadraticError(f"Unhandled expression type: {type(node).__name__}")

    _walk(expr)
    # #1397: exact per-cell sums, in first-touch order (dicts preserve insertion
    # order), so the returned contract is unchanged apart from the rounding.
    q_terms = {key: math.fsum(vals) for key, vals in q_contrib.items()}
    return q_terms, c, const


def _try_extract_const_var(expr, model: Model):
    """Try to decompose expr as (constant * variable).

    Returns (constant_value, flat_var_index) if expr is of the form
    Constant * Variable/IndexExpr or Variable/IndexExpr * Constant,
    or just a bare Variable/IndexExpr (constant = 1.0).

    Returns None if the expression is not of this form.
    """
    # Bare variable => coefficient 1.0
    if isinstance(expr, (Variable, IndexExpression)):
        if isinstance(expr, Variable) and expr.size != 1:
            return None
        if isinstance(expr, IndexExpression):
            # resolve_scalar_slot normalises negative indices and refuses partial,
            # out-of-range and gather subscripts (#1952, the #941 pattern); it
            # also resolves a chained integer index, `x[k][s]` (#2293).
            slot = resolve_scalar_slot(expr, model)
            return None if slot is None else (1.0, slot)
        if isinstance(expr, Variable):
            return (1.0, _compute_var_offset(expr, model))
        return None

    # const * var or var * const
    if isinstance(expr, BinaryOp) and expr.op == "*":
        if _is_const_expr(expr.left):
            cval = _eval_const(expr.left)
            inner = _try_extract_const_var(expr.right, model)
            if inner is not None:
                return (cval * inner[0], inner[1])
        if _is_const_expr(expr.right):
            cval = _eval_const(expr.right)
            inner = _try_extract_const_var(expr.left, model)
            if inner is not None:
                return (cval * inner[0], inner[1])

    # neg(var) => -1.0 * var
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        inner = _try_extract_const_var(expr.operand, model)
        if inner is not None:
            return (-inner[0], inner[1])

    return None


def _is_const_expr(expr) -> bool:
    """Check if an expression is a pure constant (no variables)."""
    if isinstance(expr, Constant):
        return True
    if isinstance(expr, (Variable, IndexExpression)):
        return False
    if isinstance(expr, BinaryOp):
        return _is_const_expr(expr.left) and _is_const_expr(expr.right)
    if isinstance(expr, UnaryOp):
        return _is_const_expr(expr.operand)
    if isinstance(expr, SumOverExpression):
        return all(_is_const_expr(t) for t in expr.terms)
    if isinstance(expr, SumExpression):
        return _is_const_expr(expr.operand)
    return False


def _eval_const(expr) -> float:  # type: ignore[return-value]
    """Evaluate a constant expression to a float scalar.

    Raises ``_NotLinearError`` (NOT ``ValueError``) on a non-scalar array
    constant. C-30: a raw ``ValueError`` from ``float(v.item())`` on a size>1
    array (e.g. ``sum(np.array([1,1]) * x)``) used to abort the algebraic walk
    and mis-route to a fallback that dropped the objective sense. Refusing with
    ``_NotLinearError`` routes such bodies to the row- and sense-correct autodiff
    extractor instead.
    """
    if isinstance(expr, Constant):
        v = expr.value
        if v.ndim == 0 or v.size == 1:
            return float(v.reshape(()))
        raise _NotLinearError(
            "Non-scalar array constant cannot be evaluated as a scalar coefficient; "
            "routing to the per-component extractor"
        )
    if isinstance(expr, BinaryOp):
        lv = _eval_const(expr.left)
        r = _eval_const(expr.right)
        if expr.op == "+":
            return lv + r
        if expr.op == "-":
            return lv - r
        if expr.op == "*":
            return lv * r
        if expr.op == "/":
            return lv / r
        if expr.op == "**":
            return float(lv**r)
        raise ValueError(f"Unknown op in const eval: {expr.op}")
    if isinstance(expr, UnaryOp):
        uv = _eval_const(expr.operand)
        if expr.op == "neg":
            return float(-uv)
        if expr.op == "abs":
            return float(abs(uv))
        raise ValueError(f"Unknown unary op in const eval: {expr.op}")
    if isinstance(expr, SumOverExpression):
        return sum(_eval_const(t) for t in expr.terms)
    if isinstance(expr, SumExpression):
        return _eval_const(expr.operand)
    raise ValueError(f"Not a constant expression: {type(expr).__name__}")


def _extract_constraints_algebraic(model: Model, n_orig: int, *, for_qp: bool = False):
    """Extract linear constraint data algebraically (shared by LP and QP paths).

    Returns (A_eq, b_eq, x_l, x_u, n_slack, row_sense) where logical (slack)
    columns are
    appended per :mod:`discopt._relax.std_form` — one per inequality row, plus
    one fixed at zero per equality row under the row-logical layout. ``A_eq`` is
    dense while it fits ``_DENSE_A_MAX_BYTES`` and scipy CSR beyond it (#863) —
    consumers densify via ``dense_A()``.

    ``for_qp`` pins the inequality-only block regardless of the layout flag: the
    QP consumer is POUNCE's interior-point solver, which needs no logical for an
    equality row and would only gain a structurally singular KKT direction from
    one.

    Raises _NotLinearError if any constraint is not linear.
    """
    constraints = [con for con in model._constraints if isinstance(con, Constraint)]

    eq_terms: list[dict[int, float]] = []
    eq_rhs: list[float] = []
    ineq_terms: list[dict[int, float]] = []
    ineq_senses: list[str] = []
    ineq_rhs: list[float] = []

    for con in constraints:
        # Sparse walk: the dense full-width row per constraint was never needed,
        # only its nonzeros (#863).
        terms, const = _extract_linear_coefficients_sparse(con.body, model, n_orig)
        if con.sense == "==":
            eq_terms.append(terms)
            eq_rhs.append(-const)
        elif con.sense == "<=":
            ineq_terms.append(terms)
            ineq_senses.append("le")
            ineq_rhs.append(-const)
        elif con.sense == ">=":
            ineq_terms.append(terms)
            ineq_senses.append("ge")
            ineq_rhs.append(-const)

    n_eq = len(eq_terms)
    n_ineq = len(ineq_terms)

    # One logical column per row, or only per inequality row: the layout decision
    # is :mod:`discopt._relax.std_form`'s, never this extractor's (all four
    # extractors here used to make it independently, and drifted).
    # ``eq_logicals=False`` on the QP route: POUNCE's IPM wants ``A x = b``
    # without a zero-fixed column per equality (see that module's docstring).
    block = _logical_block(
        ["eq"] * n_eq + list(ineq_senses),
        n_orig,
        eq_logicals=False if for_qp else None,
        inf_value=1e20,
    )
    n_slack = block.n_logical
    n_total = n_orig + n_slack

    # COO triples, not np.stack() of dense (n_total,) rows: that stack is
    # 107,209 x 106,711 float64 = 91.5 GB on watercontamination0202, and it needs
    # every row resident simultaneously (#863).
    coo_rows: list[int] = []
    coo_cols: list[int] = []
    coo_vals: list[float] = []
    b_vals: list[float] = []

    for i in range(n_eq):
        _append_row_coo(coo_rows, coo_cols, coo_vals, i, eq_terms[i])
        b_vals.append(eq_rhs[i])

    for i in range(n_ineq):
        r = n_eq + i
        _append_row_coo(coo_rows, coo_cols, coo_vals, r, ineq_terms[i])
        b_vals.append(ineq_rhs[i])

    # body <= 0 becomes body + s = 0; body >= 0 becomes body - s = 0; s >= 0.
    # An equality's logical (row-logical layout only) is fixed at 0 by its box.
    _lrows, _lcols, _lvals = block.entries()
    coo_rows.extend(int(v) for v in _lrows)
    coo_cols.extend(int(v) for v in _lcols)
    coo_vals.extend(float(v) for v in _lvals)

    m_total = n_eq + n_ineq
    A_eq = _materialise_A(coo_rows, coo_cols, coo_vals, m_total, n_total)
    b_eq = np.array(b_vals, dtype=np.float64)

    x_l_orig, x_u_orig = _get_variable_bounds(model)
    x_l = np.concatenate([x_l_orig, block.lb])
    x_u = np.concatenate([x_u_orig, block.ub])

    return A_eq, b_eq, x_l, x_u, n_slack, block.row_sense


def _quadratic_row_has_terms(Q: np.ndarray, tol: float = 1e-12) -> bool:
    """True when ``Q`` holds a nonzero entry above ``tol``.

    Sparse-aware (#875): ``np.abs`` on a scipy sparse matrix returns a sparse matrix,
    and ``np.any`` on one does not mean what it does on an ndarray — the stored
    values are the only candidates, so test those directly. Explicit zeros can be
    stored, hence the ``> tol`` test rather than ``nnz``.
    """
    if _sp_issparse(Q):
        return bool(np.any(np.abs(Q.data) > tol))
    return bool(np.any(np.abs(Q) > tol))


def _empty_matrix(n_cols: int) -> np.ndarray:
    return np.zeros((0, n_cols), dtype=np.float64)


def _materialise_A(
    rows: list[int], cols: list[int], vals: list[float], m: int, n: int
) -> np.ndarray:
    """Assemble a constraint matrix from COO triples (#863).

    Dense while ``(m, n)`` float64 fits ``_DENSE_A_MAX_BYTES`` — bit-identical to the
    ``np.stack`` of dense full-width rows this replaced — and scipy CSR beyond it,
    because a model with both many rows and many columns cannot hold ``(m, n)``
    floats at all: ``watercontamination0202`` is 107,209 x 106,711, which is 91.5 GB.
    ``dense_A()`` re-densifies for consumers.

    The COO form is what makes the sparse arm reachable at all. ``np.stack`` needs
    every dense row resident simultaneously; contributing rows as triples keeps peak
    memory at O(nnz), so the dense matrix never has to exist even transiently.

    Entries absent from the triples are 0.0 in both arms, so dropping explicitly
    zero coefficients (as ``_append_dense_row_coo`` does) cannot change the
    densified result.
    """
    if m == 0:
        return _empty_matrix(n)
    r = np.asarray(rows, dtype=np.intp)
    c = np.asarray(cols, dtype=np.intp)
    v = np.asarray(vals, dtype=np.float64)
    if (m * n * 8) <= _DENSE_A_MAX_BYTES and not _FORCE_SPARSE_A.get():
        A = np.zeros((m, n), dtype=np.float64)
        A[r, c] = v
        return A
    import scipy.sparse as _sp

    # Annotated ndarray because that is what every consumer sees after dense_A();
    # the sparse arm is deliberately outside the annotation, exactly as dense_Q's
    # producer is (c525f519).
    direct = _canonical_csr_from_coo(r, c, v, m, n)
    if direct is not None:
        return cast(np.ndarray, direct)
    return cast(np.ndarray, _sp.csr_matrix((v, (r, c)), shape=(m, n)))


def _canonical_csr_from_coo(r: np.ndarray, c: np.ndarray, v: np.ndarray, m: int, n: int):
    """``csr_matrix((v, (r, c)), shape=(m, n))`` built without the COO pass, or ``None``.

    Taken only when the triples are in range and, grouped by row in input order,
    have strictly increasing columns: then the reference's COO-to-CSR conversion
    keeps that order, has no duplicate to sum, and returns exactly these arrays
    (#2706: the extractors emit each row's entries in ascending column order, with
    the logical block after the structural entries; scipy's generic path was ~0.2
    ms of a 1,950-column LP's extraction). Anything else returns ``None`` and the
    caller runs the reference. ``test_2706_small_lp_overhead`` holds them equal.
    """
    import scipy.sparse as _sp

    if r.size == 0 or r.shape != c.shape or r.shape != v.shape:
        return None
    if int(r.min()) < 0 or int(r.max()) >= m or int(c.min()) < 0 or int(c.max()) >= n:
        return None
    order = np.argsort(r, kind="stable")
    rs, cs = r[order], c[order]
    same_row = rs[1:] == rs[:-1]
    if not bool(np.all(cs[1:][same_row] > cs[:-1][same_row])):
        return None
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(np.bincount(rs, minlength=m), out=indptr[1:])
    return _sp.csr_matrix((v[order], cs, indptr), shape=(m, n))


def _append_row_coo(
    rows: list[int], cols: list[int], vals: list[float], r: int, terms: dict[int, float]
) -> None:
    """Append row ``r``'s entries from a ``{column: coefficient}`` mapping."""
    for _j, _v in terms.items():
        rows.append(r)
        cols.append(_j)
        vals.append(_v)


def _append_dense_row_coo(
    rows: list[int], cols: list[int], vals: list[float], r: int, vec: np.ndarray
) -> None:
    """Append only the nonzeros of the dense coefficient row ``vec`` as row ``r``.

    For the extractors whose row source is already a dense vector (the QCP
    walks). Converting each row as it is produced and
    dropping it holds peak memory at O(nnz) rather than O(m*n).

    ``np.nonzero`` retains NaN/inf (they compare unequal to 0), so the finiteness
    guard in ``_extract_lp_data_from_repr`` still sees them.
    """
    (nz,) = np.nonzero(vec)
    if nz.size == 0:
        return
    rows.extend([r] * int(nz.size))
    cols.extend(nz.tolist())
    vals.extend(np.asarray(vec, dtype=np.float64)[nz].tolist())


def _all_finite(arr) -> bool:
    """``np.isfinite(arr).all()`` for a dense array or a scipy sparse matrix.

    Unstored sparse entries are exactly 0.0, which is finite, so checking ``.data``
    is equivalent to checking the densified matrix — without densifying it.
    """
    if _sp_issparse(arr):
        return bool(np.isfinite(arr.data).all())
    a = np.asarray(arr)
    return bool(a.size == 0 or np.isfinite(a).all())


def _extract_qcp_constraints_algebraic(
    model: Model,
    n_orig: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[QuadraticConstraintData, ...]]:
    """Extract linear and quadratic rows without introducing slack variables."""

    constraints = [con for con in model._constraints if isinstance(con, Constraint)]

    # COO accumulators rather than lists of dense rows (#863): a row is reduced to
    # its nonzeros as soon as it is produced, so an (m, n_orig) dense stack is never
    # built. The per-QUADRATIC-row Hessian is accumulated sparsely for the same
    # reason and materialised once, dense or CSR per ``_materialise_Q``'s budget —
    # a LINEAR row never materialises one at all.
    ub_coo: tuple[list[int], list[int], list[float]] = ([], [], [])
    ub_rhs: list[float] = []
    eq_coo: tuple[list[int], list[int], list[float]] = ([], [], [])
    eq_rhs: list[float] = []
    q_rows: list[QuadraticConstraintData] = []

    for con in constraints:
        q_terms, c_vec, const = _extract_quadratic_terms(con.body, model, n_orig)
        rhs = float(con.rhs) - float(const)
        if _quadratic_terms_nonempty(q_terms):
            Q = _materialise_Q(q_terms, n_orig)
            q_rows.append(
                QuadraticConstraintData(
                    # Preserve sparsity: np.asarray() on a sparse matrix silently
                    # yields a 0-d object array rather than raising (#863).
                    # Consumers densify via dense_Q().
                    Q=Q if _sp_issparse(Q) else np.asarray(Q),  # type: ignore[arg-type]
                    c=np.asarray(c_vec),  # type: ignore[arg-type]
                    sense=con.sense,
                    rhs=rhs,
                )
            )
            continue

        if con.sense == "==":
            _append_dense_row_coo(*eq_coo, len(eq_rhs), c_vec)
            eq_rhs.append(rhs)
        elif con.sense == "<=":
            _append_dense_row_coo(*ub_coo, len(ub_rhs), c_vec)
            ub_rhs.append(rhs)
        elif con.sense == ">=":
            _append_dense_row_coo(*ub_coo, len(ub_rhs), -c_vec)
            ub_rhs.append(-rhs)
        else:
            raise _NotQuadraticError(f"Unknown constraint sense: {con.sense}")

    A_ub = _materialise_A(*ub_coo, len(ub_rhs), n_orig)
    b_ub = np.asarray(ub_rhs, dtype=np.float64)
    A_eq = _materialise_A(*eq_coo, len(eq_rhs), n_orig)
    b_eq = np.asarray(eq_rhs, dtype=np.float64)
    return A_ub, b_ub, A_eq, b_eq, tuple(q_rows)


def extract_lp_data_algebraic(model: Model, *, for_qp: bool = False) -> LPData:
    """Extract LP standard form by walking the expression DAG algebraically.

    Much faster than extract_lp_data() because it avoids JAX tracing/autodiff.
    Returns numpy arrays — the solver converts to jnp at solve time.

    Raises _NotLinearError if the model is not linear.
    """

    from discopt.modeling.core import ObjectiveSense

    n_orig = sum(v.size for v in model._variables)
    assert model._objective is not None
    obj_expr = model._objective.expression

    c, obj_const = _extract_linear_coefficients(obj_expr, model, n_orig)

    A_eq, b_eq, x_l, x_u, n_slack, row_sense = _extract_constraints_algebraic(
        model, n_orig, for_qp=for_qp
    )
    c_full = np.concatenate([c, np.zeros(n_slack, dtype=np.float64)])

    # Handle objective sense: negate for maximization
    if model._objective.sense == ObjectiveSense.MAXIMIZE:
        c_full = -c_full
        obj_const = -obj_const

    return LPData(
        c=np.asarray(c_full),  # type: ignore[arg-type]
        A_eq=A_eq,
        b_eq=b_eq,
        x_l=x_l,
        x_u=x_u,
        obj_const=obj_const,
        row_sense=row_sense,
    )


def extract_qp_data_algebraic(model: Model) -> QPData:
    """Extract QP standard form by walking the expression DAG algebraically.

    Much faster than extract_qp_data() because it avoids jax.hessian tracing.
    Returns numpy arrays — the solver converts to jnp at solve time.

    Raises _NotQuadraticError if the objective is not quadratic.
    """

    from discopt.modeling.core import ObjectiveSense

    n_orig = sum(v.size for v in model._variables)
    assert model._objective is not None
    obj_expr = model._objective.expression

    Q, c_vec, obj_const = _extract_quadratic_coefficients(obj_expr, model, n_orig)

    A_eq, b_eq, x_l, x_u, n_slack, row_sense = _extract_constraints_algebraic(
        model, n_orig, for_qp=True
    )

    if n_slack > 0:
        n_total = n_orig + n_slack
        import scipy.sparse as _sp

        if _sp.issparse(Q):
            # Pad sparsely: densifying here would defeat the whole point (#863).
            Q_full = _sp.block_diag((Q, _sp.csr_matrix((n_slack, n_slack))), format="csr")
        else:
            Q_full = np.zeros((n_total, n_total), dtype=np.float64)
            Q_full[:n_orig, :n_orig] = Q
        c_full = np.concatenate([c_vec, np.zeros(n_slack, dtype=np.float64)])
    else:
        Q_full = Q
        c_full = c_vec

    # Handle objective sense: negate for maximization
    if model._objective.sense == ObjectiveSense.MAXIMIZE:
        Q_full = -Q_full
        c_full = -c_full
        obj_const = -obj_const

    return QPData(
        # Preserve sparsity: np.asarray() on a sparse matrix silently yields a 0-d
        # object array rather than raising, which would smuggle garbage into every
        # consumer (#863). Consumers densify via dense_Q().
        Q=Q_full if _sp_issparse(Q_full) else np.asarray(Q_full),  # type: ignore[arg-type]
        c=np.asarray(c_full),  # type: ignore[arg-type]
        A_eq=A_eq,
        b_eq=b_eq,
        x_l=x_l,
        x_u=x_u,
        obj_const=obj_const,
        row_sense=row_sense,
    )


def extract_qcp_data_algebraic(model: Model) -> QCPData:
    """Extract QCP/QCQP data by walking the expression DAG algebraically."""

    from discopt.modeling.core import ObjectiveSense

    n_orig = sum(v.size for v in model._variables)
    assert model._objective is not None
    obj_expr = model._objective.expression

    Q, c_vec, obj_const = _extract_quadratic_coefficients(obj_expr, model, n_orig)
    A_ub, b_ub, A_eq, b_eq, q_rows = _extract_qcp_constraints_algebraic(model, n_orig)
    x_l, x_u = _get_variable_bounds(model)

    if model._objective.sense == ObjectiveSense.MAXIMIZE:
        Q = -Q
        c_vec = -c_vec
        obj_const = -obj_const

    return QCPData(
        # ``Q`` may now be sparse too (#863) — same np.asarray hazard, same fix.
        Q=Q if _sp_issparse(Q) else np.asarray(Q),  # type: ignore[arg-type]
        c=np.asarray(c_vec),  # type: ignore[arg-type]
        # Preserve sparsity: np.asarray() on a sparse matrix silently yields a 0-d
        # object array rather than raising, which would smuggle garbage into every
        # consumer (#863). Consumers densify via dense_A().
        A_ub=A_ub if _sp_issparse(A_ub) else np.asarray(A_ub),  # type: ignore[arg-type]
        b_ub=np.asarray(b_ub),  # type: ignore[arg-type]
        A_eq=A_eq if _sp_issparse(A_eq) else np.asarray(A_eq),  # type: ignore[arg-type]
        b_eq=np.asarray(b_eq),  # type: ignore[arg-type]
        quadratic_constraints=q_rows,
        x_l=np.asarray(x_l),  # type: ignore[arg-type]
        x_u=np.asarray(x_u),  # type: ignore[arg-type]
        obj_const=obj_const,
    )


def _linear_terms_from_repr(repr_, n: int, constraint: int | None):
    """``(terms, const)`` for one linear row: ``{col: coef}`` and the value at 0.

    ``constraint is None`` selects the objective; otherwise row ``constraint``.

    Read off the expression arena. ``quadratic_form`` returns a symbolic
    ``(quadratic, linear, constant)`` decomposition; a row is linear exactly when
    its quadratic map is empty, and then its linear map *is* the row -- in time
    proportional to the DAG, not to ``n``. The walk prunes exact zeros, so an
    empty quadratic map is a stronger statement than its degree counter.

    There used to be a numeric probe here, recovering the row by evaluating the
    Rust repr at ``n`` unit vectors (``A_ij = g_i(e_j) - g_i(0)``). A model with
    ``m`` rows cost ``m * n`` full constraint evaluations plus ``m * n`` dense
    ``(n,)`` allocations; on ``acopf_case13659pegase_qcqp`` (n = 199,281,
    m = 191,097) that is 3.8e10 evaluations to recover coefficients the arena was
    already holding. It is gone -- see the module header.

    Raises :class:`_NotQuadraticError` when the walk declines. It does NOT fall
    back here: the only caller is :func:`_extract_lp_data_from_repr`, one rung of
    the ``extract_lp_data`` ladder, and the rungs below it -- the algebraic walk,
    then :func:`_extract_lp_data_tape` -- are the fallback. Catching it here
    would shadow the tape rung, which is the one that handles the vector-valued
    bodies this function cannot represent at all (#75).
    """
    ci, cd, const = _linear_form_from_repr(repr_, constraint)
    return {int(j): float(v) for j, v in zip(ci, cd) if v != 0.0}, float(const)


def _linear_form_from_repr(repr_, constraint: int | None):
    """``(columns, coefficients, constant)`` as the arena walk returns them, or raise.

    The shared half of :func:`_linear_terms_from_repr` and
    :func:`_objective_vector_from_repr`: the walk, and the refusal of a row it did
    not prove linear.
    """
    form = (
        repr_.objective_quadratic_form()
        if constraint is None
        else repr_.constraint_quadratic_form(constraint)
    )
    if form is None or len(form[0]) != 0:
        raise _NotQuadraticError(
            f"the arena walk did not prove "
            f"{'the objective' if constraint is None else f'constraint {constraint}'} "
            f"linear (a second-order term, an unsupported construct, a "
            f"vector-valued body, or over the term budget)"
        )
    return form[3], form[4], form[5]


def _objective_vector_from_repr(repr_, n_full: int) -> tuple[np.ndarray, float]:
    """The objective as a dense ``(n_full,)`` cost vector and its value at 0.

    Exactly ``c[j] = v`` for each ``(j, v)`` of :func:`_linear_terms_from_repr`
    (#2706: that dict, built and replayed one entry at a time, was ~0.2 ms of a
    1,950-column LP's extraction). Assigned in one step when the kept columns are
    distinct, which the walk's canonical form makes the rule; a repeated column,
    whose dict entry keeps the last value, takes the dict path so that stays so.
    """
    ci, cd, const = _linear_form_from_repr(repr_, None)
    cols = np.asarray(ci, dtype=np.int64).reshape(-1)
    vals = np.asarray(cd, dtype=np.float64).reshape(-1)
    c_full = np.zeros(n_full, dtype=np.float64)
    keep = vals != 0.0
    idx = cols[keep]
    if idx.size and np.unique(idx).size != idx.size:
        for _j, _v in {int(j): float(v) for j, v in zip(ci, cd) if v != 0.0}.items():
            c_full[_j] = _v
    else:
        c_full[idx] = vals[keep]
    return c_full, float(const)


class _LPRows(NamedTuple):
    """The constraint half of a standard-form extraction, with no objective.

    ``A_eq`` and ``b_eq`` already carry the slack block; ``n_slack`` says how many
    of ``A_eq``'s columns it is, so a caller can pad its own objective to match.
    """

    A_eq: object
    b_eq: np.ndarray
    x_l: np.ndarray
    x_u: np.ndarray
    n_slack: int
    #: ``(m,)`` declared row senses; see ``LPData.row_sense``.
    row_sense: np.ndarray


def _lp_row_coo_bulk(repr_):
    """Every constraint row in one Rust call (#2706), or ``None``.

    Returns ``(row_kinds, rows, cols, vals, b)`` laid out exactly as
    :func:`_lp_row_coo_per_row` lays them out: equality rows first, then
    inequalities, each in declared order, entries in ascending column order (the
    order ``constraint_quadratic_form`` emits), ``b = rhs - g(0)``. The per-row
    path costs a Python round trip, a dict and list appends per row: 1.4 of the
    2.2 ms this extraction took on a 1,950-column, 89-row LP. ``None`` when the
    binding is absent or any row is not linear; the per-row path then runs and
    names the row it declines.
    """
    bulk = getattr(repr_, "constraint_linear_rows", None)
    got = bulk() if bulk is not None else None
    if got is None:
        return None
    indptr, indices, data, g0, sense, rhs = got
    eq_ids = np.flatnonzero(sense == 0)
    ineq_ids = np.flatnonzero(sense != 0)
    perm = np.concatenate([eq_ids, ineq_ids])
    starts = indptr[perm]
    # ``np.repeat`` takes its counts as ``np.intp``, and the binding hands back
    # int64: on a 32-bit build (Pyodide's wasm32) the cast is refused, and every
    # LP, MILP, QP and MIQP failed in the browser page.
    lens = (indptr[perm + 1] - starts).astype(np.intp, copy=False)
    new_ptr = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(lens)])
    pos = (
        np.arange(int(new_ptr[-1]), dtype=np.int64)
        - np.repeat(new_ptr[:-1], lens)
        + np.repeat(starts, lens)
    )
    rows = np.repeat(np.arange(perm.size, dtype=np.int64), lens)
    kinds = ["eq"] * int(eq_ids.size) + ["le" if k == 1 else "ge" for k in sense[ineq_ids].tolist()]
    return kinds, rows, indices[pos], data[pos], rhs[perm] - g0[perm]


def _lp_row_coo_per_row(repr_, n_orig: int, n_con: int, for_qp: bool):
    """Rows, one ``constraint_quadratic_form`` call each, for :func:`_lp_rows_from_repr`.

    Returns ``(n_eq, n_ineq, block, rows, cols, vals, b)``; raises
    :class:`_NotQuadraticError` naming the first row that is not linear.
    """
    eq_terms: list[dict[int, float]] = []
    eq_rhs: list[float] = []
    ineq_terms: list[dict[int, float]] = []
    ineq_senses: list[str] = []
    ineq_rhs: list[float] = []

    for i in range(n_con):
        sense = repr_.constraint_sense(i)
        rhs_val = repr_.constraint_rhs(i)
        row_terms, g_at_zero = _linear_terms_from_repr(repr_, n_orig, i)

        if sense == "==":
            eq_terms.append(row_terms)
            eq_rhs.append(rhs_val - g_at_zero)
        elif sense == "<=":
            ineq_terms.append(row_terms)
            ineq_senses.append("le")
            ineq_rhs.append(rhs_val - g_at_zero)
        elif sense == ">=":
            ineq_terms.append(row_terms)
            ineq_senses.append("ge")
            ineq_rhs.append(rhs_val - g_at_zero)

    n_eq = len(eq_terms)
    n_ineq = len(ineq_terms)

    # Layout owned by :mod:`discopt._relax.std_form`; ``for_qp`` pins the
    # inequality-only block for ``_assemble_qp_from_repr``'s IPM consumer.
    block = _logical_block(
        ["eq"] * n_eq + list(ineq_senses),
        n_orig,
        eq_logicals=False if for_qp else None,
        inf_value=np.inf,
    )

    coo_rows: list[int] = []
    coo_cols: list[int] = []
    coo_vals: list[float] = []
    b_vals: list[float] = []

    for i in range(n_eq):
        _append_row_coo(coo_rows, coo_cols, coo_vals, i, eq_terms[i])
        b_vals.append(eq_rhs[i])

    for i in range(n_ineq):
        r = n_eq + i
        _append_row_coo(coo_rows, coo_cols, coo_vals, r, ineq_terms[i])
        b_vals.append(ineq_rhs[i])
    return n_eq, n_ineq, block, coo_rows, coo_cols, coo_vals, b_vals


def _lp_rows_from_repr(model: Model, repr_, *, for_qp: bool = False) -> _LPRows:
    """Constraints, slacks and bounds off the Rust arena. No objective.

    Split out of :func:`_extract_lp_data_from_repr` because it has two callers
    that want different halves: the LP extractor, which adds a linear objective,
    and :func:`_assemble_qp_from_repr`, which brings a *quadratic* one.

    That second caller is why the split is a correctness fix and not tidying. It
    used to call the whole LP extractor and discard the objective it returned.
    While the objective arm was a numeric probe that silently projected a
    quadratic objective onto its linear part, discarding the answer was merely
    wasteful. The arm reads the arena now and refuses a nonlinear objective
    (:func:`_linear_terms_from_repr`), so routing a QP through it raised on every
    quadratic objective -- every model the QP path exists for.

    Rows are reduced to their nonzeros as they are produced (#863): retaining
    ``n_con`` dense ``(n_orig,)`` vectors and ``np.stack``-ing them is 91.5 GB on
    ``watercontamination0202`` and needs every row resident at once.
    """
    n_orig = repr_.n_vars
    n_con = repr_.n_constraints

    bulk = _lp_row_coo_bulk(repr_)
    if bulk is not None:
        row_kinds, coo_r, coo_c, coo_v, b_arr = bulk
        n_eq = row_kinds.count("eq")
        n_ineq = len(row_kinds) - n_eq
        # Layout owned by :mod:`discopt._relax.std_form`; ``for_qp`` pins the
        # inequality-only block for ``_assemble_qp_from_repr``'s IPM consumer.
        block = _logical_block(
            row_kinds, n_orig, eq_logicals=False if for_qp else None, inf_value=np.inf
        )
    else:
        n_eq, n_ineq, block, coo_rows, coo_cols, coo_vals, b_vals = _lp_row_coo_per_row(
            repr_, n_orig, n_con, for_qp
        )
    n_slack = block.n_logical
    n_total = n_orig + n_slack

    # body <= 0 becomes body + s = 0; body >= 0 becomes body - s = 0; s >= 0.
    # An equality's logical (row-logical layout only) is fixed at 0 by its box.
    _lrows, _lcols, _lvals = block.entries()
    if bulk is not None:
        # #2706: the bulk rows stay arrays. ``_materialise_A`` reads its triples
        # through ``np.asarray``, so the concatenation hands it the same integers
        # and the same float64 values the list round trip did, without a Python
        # object per entry.
        coo_rows_a = np.concatenate(
            [np.asarray(coo_r, dtype=np.intp), np.asarray(_lrows, dtype=np.intp)]
        )
        coo_cols_a = np.concatenate(
            [np.asarray(coo_c, dtype=np.intp), np.asarray(_lcols, dtype=np.intp)]
        )
        coo_vals_a = np.concatenate(
            [np.asarray(coo_v, dtype=np.float64), np.asarray(_lvals, dtype=np.float64)]
        )
        m_total = n_eq + n_ineq
        A_eq = _materialise_A(coo_rows_a, coo_cols_a, coo_vals_a, m_total, n_total)  # type: ignore[arg-type]
        b_eq = np.array(b_arr, dtype=np.float64)
    else:
        coo_rows.extend(int(v) for v in _lrows)
        coo_cols.extend(int(v) for v in _lcols)
        coo_vals.extend(float(v) for v in _lvals)

        m_total = n_eq + n_ineq
        A_eq = _materialise_A(coo_rows, coo_cols, coo_vals, m_total, n_total)
        b_eq = np.array(b_vals, dtype=np.float64)

    x_l_orig, x_u_orig = _get_variable_bounds(model)
    x_l = np.concatenate([x_l_orig, block.lb])
    x_u = np.concatenate([x_u_orig, block.ub])

    # This extractor reduces each constraint to a single scalar row. Vector-/
    # matrix-valued constraints (DAE collocation residuals, `Variable @ Constant`
    # MOL stencils) cannot be represented that way, so a non-finite coefficient
    # here means the repr path silently mis-extracted the model. Decline instead
    # of returning corrupt data: `extract_lp_data` then falls through to the tape
    # and autodiff paths, which expand such constraints into one row per
    # component. (A NaN reaching the LP solver otherwise crashes/hangs HiGHS —
    # issue surfaced via test_mol_collocation_solves.)
    for _name, _arr in (("A_eq", A_eq), ("b_eq", b_eq)):
        if not _all_finite(_arr):
            raise _NotLinearError(
                f"repr-based LP extraction produced non-finite {_name}; the model "
                "has vector-valued constraints that are not scalar-representable"
            )

    return _LPRows(
        A_eq=A_eq, b_eq=b_eq, x_l=x_l, x_u=x_u, n_slack=n_slack, row_sense=block.row_sense
    )


def _extract_lp_data_from_repr(model: Model, *, for_qp: bool = False) -> LPData:
    """Extract LP standard form by reading the coefficients off the Rust arena.

    One :func:`_linear_terms_from_repr` call per row -- that function does the
    reading, and documents what replaced the unit-vector probe this used to run --
    over the constraint block :func:`_lp_rows_from_repr` builds. Works for
    fast-API and ``from_nl`` models alike, where Python expression trees don't
    exist for the algebraic walk to traverse.
    """
    repr_ = _model_repr_or_decline(model, _NotLinearError)
    n_orig = repr_.n_vars

    rows = _lp_rows_from_repr(model, repr_, for_qp=for_qp)
    A_eq, b_eq, x_l, x_u, n_slack = rows.A_eq, rows.b_eq, rows.x_l, rows.x_u, rows.n_slack

    c_full, obj_at_zero = _objective_vector_from_repr(repr_, n_orig + n_slack)

    if repr_.objective_sense == "maximize":
        c_full = -c_full
        obj_at_zero = -obj_at_zero

    if not _all_finite(c_full):
        raise _NotLinearError(
            "repr-based LP extraction produced non-finite c; the model has a "
            "vector-valued objective that is not scalar-representable"
        )

    return LPData(
        c=np.asarray(c_full),  # type: ignore[arg-type]
        # Preserve sparsity: np.asarray() on a sparse matrix silently yields a 0-d
        # object array rather than raising, which would smuggle garbage into every
        # consumer (#863). Consumers densify via dense_A().
        A_eq=A_eq if _sp_issparse(A_eq) else np.asarray(A_eq),  # type: ignore[arg-type]
        b_eq=np.asarray(b_eq),  # type: ignore[arg-type]
        x_l=np.asarray(x_l),  # type: ignore[arg-type]
        x_u=np.asarray(x_u),  # type: ignore[arg-type]
        obj_const=obj_at_zero,
        row_sense=rows.row_sense,
    )


def _extract_qp_data_symbolic(model: Model) -> QPData:
    """Extract QP standard form by reading the coefficients off the expression DAG.

    This is the first rung of the ``extract_qp_data`` ladder.
    The Rust arena already walks the whole DAG to answer ``is_quadratic`` -- a
    *degree* question whose answer is a bool -- and
    ``ModelRepr.objective_quadratic_form`` emits the coefficients that walk
    already sees, as a sparse COO triplet, in O(nodes).

    Why this exists. The probe recovers the same numbers from
    ``f(e_i + e_j) - f(e_i) - f(e_j) + f(0)``, one model evaluation per variable
    *pair*: O(|support|^2). Measured over the 150-instance MINLPLib MIQP family
    (BQP/IQP/MBQP/MIQP), probing costs **71,330 s** and this walk costs
    **5.99 s** -- and the walk declines on none of them. Per instance the worst
    case is ``unitcommit_200_100_1_mod_8`` (n = 25,700): 28,288 s of probing
    against 0.042 s here, for a Q with 4,662 nonzeros whose dense form is 5.3 GB.

    It is also *more accurate*, not merely faster. Every coefficient here is a
    sum of products of literals in the DAG, so there is no subtractive
    cancellation; the probe identities are differences of nearly-equal floats,
    which is what returned ``Q = 0`` for a sum of squares and certified a false
    optimum in #866. On ``chimera_mis-01`` the probe spends 275 s and then fails
    its own #866 verification (-171.42 against a true -174.09), so the work is
    discarded and redone by the tape.

    Verified against ``repr_.evaluate_objective`` at 5 random points on each of
    the 150 instances: 750 comparisons, worst relative error 6.9e-14, zero
    mismatches.

    Raises :class:`_NotQuadraticError` when the walk declines -- the objective
    is not a quadratic form, it uses a construct the walk does not represent, or
    its coefficients would not fit the term budget. The walk never approximates,
    so a decline is the only failure mode and the dispatcher falls through.
    """
    repr_ = _model_repr_or_decline(model, _NotQuadraticError)
    n_orig = repr_.n_vars

    form = _objective_quadratic_form(model, repr_)
    if form is None:
        raise _NotQuadraticError(
            "the objective is not representable as a quadratic form by the "
            "symbolic DAG walk (not degree 2, an unsupported construct, or over "
            "the coefficient budget) — falling through to the next extractor"
        )
    Q, c_vec, obj_const = _quadratic_form_to_coefficients(form, n_orig)
    return _assemble_qp_from_repr(model, repr_, n_orig, Q, c_vec, obj_const)


def _objective_quadratic_form(model: Model, repr_):
    """``repr_.objective_quadratic_form()``, read once for the model as it stands: 1.7 s
    for a dense matrix of 2,500 rows, which :func:`classify_problem` and
    :func:`extract_qp_data` both ask for. Past the time limit it ends the solve."""
    from discopt import _setup_clock
    from discopt._structure_memo import structure_memo

    def read(model: Model):
        # A form of few variables is as quick as the rest of a small model's set-up, which
        # is never stopped. Few nodes say nothing: ``sum(x)**2`` is three.
        small = sum(v.size for v in model._variables) ** 2 <= _setup_clock.FREE_WORK
        left = None if small else _setup_clock.remaining()
        if left is None:
            return repr_.objective_quadratic_form()
        try:
            return repr_.objective_quadratic_form(time_limit_s=max(left, _QUICK_READ_S))
        except TimeoutError:
            _setup_clock.expire("reading the objective")

    return structure_memo(model, "objective_quadratic_form", read)


def _quadratic_form_to_coefficients(form, n: int):
    """Convert a ``(qi, qj, qd, ci, cd, constant)`` COO quadratic form -- what
    ``ModelRepr.objective_quadratic_form`` / ``.constraint_quadratic_form``
    return -- into the ``0.5 x' Q x + c'x + d`` triple every consumer here
    expects.

    The walk returns the FULL coefficient of ``x_i * x_j``; QPData carries the
    ``0.5 x' Q x`` convention with a symmetric Q. So a diagonal coefficient
    doubles (``0.5 * Q[i,i] * x_i^2 == qd * x_i^2`` requires ``Q[i,i] = 2*qd``)
    and an off-diagonal splits across the two symmetric halves
    (``0.5 * 2 * Q[i,j] == qd`` requires ``Q[i,j] = Q[j,i] = qd``).

    The doubling is on THIS arm only. :func:`_tape_quadratic_coefficients`, the
    fallback when the walk declines, returns a Hessian -- and the Hessian of
    ``0.5 x' Q x`` is already ``Q``, diagonal included -- so applying the same
    correction there would double every diagonal a second time. Each function
    documents its own convention because the two arms feed the same consumers.

    Shared by the objective arm and the quadratic-constraint arm so the two
    conventions cannot drift apart.
    """
    qi, qj, qd, ci, cd, const = form
    qi = np.asarray(qi, dtype=np.int64)
    qj = np.asarray(qj, dtype=np.int64)
    qd = np.asarray(qd, dtype=np.float64)

    _is_diag = qi == qj
    rows = np.concatenate([qi[_is_diag], qi[~_is_diag], qj[~_is_diag]])
    cols = np.concatenate([qj[_is_diag], qj[~_is_diag], qi[~_is_diag]])
    vals = np.concatenate([2.0 * qd[_is_diag], qd[~_is_diag], qd[~_is_diag]])

    c_vec = np.zeros(n, dtype=np.float64)
    if len(ci):
        c_vec[np.asarray(ci, dtype=np.int64)] = np.asarray(cd, dtype=np.float64)

    # Dense while it comfortably fits, sparse beyond that (#863) -- consumers
    # accept either, and a dense Q is 5.3 GB at n = 25,700.
    if (n * n * 8) <= _QP_DENSE_Q_MAX_BYTES and not _FORCE_SPARSE_Q.get():
        Q = np.zeros((n, n), dtype=np.float64)
        if len(rows):
            Q[rows, cols] = vals
    else:
        import scipy.sparse as _sp

        Q = cast(np.ndarray, _sp.csr_matrix((vals, (rows, cols)), shape=(n, n)))

    return Q, c_vec, float(const)


def _quadratic_coefficients(
    repr_, n_vars: int, constraint: int | None, tape_factory=None, maximize: bool = False
):
    """``(Q, c, d)`` for the objective (``constraint is None``) or one constraint.

    Reads the coefficients off the expression arena. When the walk declines -- an
    unsupported construct, a vector-valued body, or a form over the term budget --
    falls back to :func:`_tape_quadratic_coefficients`, one AD-tape Hessian for
    that row. Both arms are exact; neither probes.

    ``tape_factory`` is a zero-argument callable returning the shared
    :class:`TapeNLPEvaluator` for this model (or ``None`` when the model is not
    representable). A factory rather than an evaluator for two reasons: it is
    called only when the walk actually declines, so the common path never pays to
    build a tape; and the caller memoises it, so a model with ``m`` declining rows
    builds one tape rather than ``m``. ``tape_factory=None`` means the caller has
    no tape to offer, and a decline is then a loud :class:`_NotQuadraticError`
    rather than a guess.

    This is the QCP/QCQP counterpart of :func:`_extract_qp_data_symbolic`, and the
    per-row cost mattered more here than on the objective: the numeric probe this
    replaced ran **once per constraint**, so a model with ``m`` quadratic rows paid
    ``m`` separate O(|support|^2) pair sweeps.
    """
    form = (
        repr_.objective_quadratic_form()
        if constraint is None
        else repr_.constraint_quadratic_form(constraint)
    )
    if form is not None:
        return _quadratic_form_to_coefficients(form, n_vars)

    tape = tape_factory() if tape_factory is not None else None
    if tape is None:
        raise _NotQuadraticError(
            f"the arena walk declined "
            f"{'the objective' if constraint is None else f'constraint {constraint}'} "
            f"(unsupported construct, vector-valued body, or over the term budget) "
            f"and no AD tape is available to fall back on"
        )
    return _tape_quadratic_coefficients(tape, n_vars, constraint, maximize=maximize)


def _tape_quadratic_coefficients(tape, n_vars: int, constraint: int | None, maximize: bool = False):
    """``(Q, c, d)`` for one row from the AD tape -- the analytical fallback.

    The row is quadratic by classification, so its Hessian is constant and one
    evaluation at the origin gives it exactly.

    In the ``0.5 x' Q x + c'x + d`` convention every consumer here uses, ``Q`` IS
    the Hessian (the Hessian of ``0.5 x' Q x`` is ``Q``), so no factor of two is
    applied on this arm. :func:`_quadratic_form_to_coefficients` documents why the
    arena arm needs one and this arm does not -- the walk emits the FULL
    coefficient of ``x_i x_j``, a second derivative is already doubled on the
    diagonal.

    ``evaluate_lagrangian_hessian(x, obj_factor=0, lambda_=e_i)`` isolates
    ``H(g_i)``: it is the only way to get a single constraint's curvature out of a
    Lagrangian evaluator, and a nonzero ``obj_factor`` here would silently add the
    objective's Hessian into every constraint row.

    ``maximize`` is the MODEL's sense, passed in rather than read off the tape --
    the tape's own flag is private and means "I already negated it", which is the
    opposite question. The objective arm undoes that flip so it returns in the
    model's own sense, matching the arena arm, because the caller applies one
    shared negation to whichever arm ran. :func:`_qp_terms_tape` documents the
    same correction, where omitting it handed a maximisation to a minimiser and
    produced a false optimum. Constraint rows are never flipped.
    """
    x0 = np.zeros(n_vars, dtype=np.float64)
    if constraint is None:
        Q = np.asarray(tape.evaluate_hessian(x0), dtype=np.float64)
        c_vec = np.asarray(tape.evaluate_gradient(x0), dtype=np.float64)
        const = float(tape.evaluate_objective(x0))
        if maximize:
            Q, c_vec, const = -Q, -c_vec, -const
        return Q, c_vec, const

    lam = np.zeros(tape.n_constraints, dtype=np.float64)
    lam[constraint] = 1.0
    Q = np.asarray(tape.evaluate_lagrangian_hessian(x0, 0.0, lam), dtype=np.float64)
    c_vec = np.asarray(tape.evaluate_jacobian(x0), dtype=np.float64)[constraint]
    const = float(np.asarray(tape.evaluate_constraints(x0), dtype=np.float64)[constraint])
    return Q, np.asarray(c_vec, dtype=np.float64), const


def _extraction_tape(model: Model, repr_, n_orig: int):
    """A tape evaluator aligned to ``repr_``, or ``None`` when there isn't one.

    Both guards are load-bearing. ``Q``/``c`` are indexed by this module's flat
    variable order and rows by ``repr_``'s constraint order; a tape disagreeing
    about either would be silently MISALIGNED rather than wrong-loud -- which is
    the failure mode :func:`_qp_terms_tape` already guards the variable half of.
    """
    from discopt._tape_nlp_evaluator import try_build

    ev = try_build(model)
    if ev is None:
        return None
    if ev.n_variables != n_orig or ev.n_constraints != repr_.n_constraints:
        logger.debug(
            "extraction tape rejected: tape is (%d vars, %d cons), repr is (%d, %d)",
            ev.n_variables,
            ev.n_constraints,
            n_orig,
            repr_.n_constraints,
        )
        return None
    return ev


def _assemble_qp_from_repr(model, repr_, n_orig: int, Q, c_vec, d: float) -> QPData:
    """Attach constraints, slack padding and objective sense to a recovered
    ``(Q, c, d)`` and package it as :class:`QPData`.

    Shared by every rung that recovers ``(Q, c, d)`` from the repr, so they
    cannot drift: they differ only in how ``Q`` and ``c`` are recovered, and
    everything downstream of that -- the LP constraint extraction, the
    slack block, the maximize negation (#28) -- is this one function.

    ``Q`` follows the ``0.5 x' Q x + c'x + d`` convention and is symmetric;
    it may be dense or sparse and is passed through unchanged.
    """
    # Constraints only: this caller supplies its own (quadratic) objective, and
    # the arena walk would refuse to read that one as linear. See _lp_rows_from_repr.
    # ``for_qp``: the IPM consumer takes ``A x = b`` and wants no zero-fixed
    # logical per equality row (discopt._relax.std_form).
    try:
        rows = _lp_rows_from_repr(model, repr_, for_qp=True)
    except _NotQuadraticError:
        # An array-valued row (``A @ x <= b``), which the arena reads as one scalar row.
        vectorized = _lp_rows_vectorized(model, {}, for_qp=True)
        if vectorized is None:
            raise
        rows = vectorized
    n_slack = rows.n_slack

    if n_slack > 0:
        n_total = n_orig + n_slack
        import scipy.sparse as _sp

        if _sp.issparse(Q):
            # Pad sparsely: densifying here would defeat the whole point (#863).
            Q_full = _sp.block_diag((Q, _sp.csr_matrix((n_slack, n_slack))), format="csr")
        else:
            Q_full = np.zeros((n_total, n_total), dtype=np.float64)
            Q_full[:n_orig, :n_orig] = Q
        c_full = np.concatenate([c_vec, np.zeros(n_slack, dtype=np.float64)])
    else:
        Q_full = Q
        c_full = c_vec

    # Maximize → minimize -f: the QP backends always minimize, so negate the
    # whole quadratic (Q, c, constant). Without this the repr path returns the
    # raw maximize form — an indefinite Q for a concave-maximize objective — which
    # the QP solver rejects (and the autodiff fallback would have handled
    # correctly), silently yielding a wrong optimum. Mirrors the negation in
    # `_extract_lp_data_from_repr` and `_extract_qp_data_autodiff`. (Surfaced via
    # test_maximize_objective_sign_not_negated, issue #28.)
    if repr_.objective_sense == "maximize":
        Q_full = -Q_full
        c_full = -c_full
        d = -d

    return QPData(
        # Preserve sparsity: np.asarray() on a sparse matrix silently yields a
        # 0-d object array rather than raising, which would smuggle garbage into
        # every consumer (#863). Consumers densify via dense_Q().
        Q=Q_full if _sp_issparse(Q_full) else np.asarray(Q_full),  # type: ignore[arg-type]
        c=np.asarray(c_full),  # type: ignore[arg-type]
        A_eq=rows.A_eq,  # type: ignore[arg-type]
        b_eq=rows.b_eq,  # type: ignore[arg-type]
        x_l=rows.x_l,  # type: ignore[arg-type]
        x_u=rows.x_u,  # type: ignore[arg-type]
        obj_const=d,
        row_sense=rows.row_sense,
    )


def _extract_qcp_data_from_repr(model: Model) -> QCPData:
    """Extract QCP/QCQP data by evaluating the Rust ModelRepr."""

    repr_ = _model_repr_or_decline(model, _NotQuadraticError)

    n_orig = repr_.n_vars

    # One-slot memo. An empty list means "not built yet"; a one-element list means
    # "built", and that one element may legitimately be None (the model is not
    # tape-representable). Distinguishing those two states is the whole point -- a
    # plain ``None`` sentinel would rebuild the tape on every declining row.
    _tape_memo: list = []

    def _tape():
        if not _tape_memo:
            _tape_memo.append(_extraction_tape(model, repr_, n_orig))
        return _tape_memo[0]

    Q, c_vec, obj_const = _quadratic_coefficients(
        repr_, n_orig, None, tape_factory=_tape, maximize=repr_.objective_sense == "maximize"
    )

    # COO accumulators rather than lists of dense rows (#863); see _materialise_A.
    ub_coo: tuple[list[int], list[int], list[float]] = ([], [], [])
    ub_rhs: list[float] = []
    eq_coo: tuple[list[int], list[int], list[float]] = ([], [], [])
    eq_rhs: list[float] = []
    q_rows: list[QuadraticConstraintData] = []

    for i in range(repr_.n_constraints):
        row_Q, row_c, row_const = _quadratic_coefficients(repr_, n_orig, i, tape_factory=_tape)
        sense = repr_.constraint_sense(i)
        rhs = float(repr_.constraint_rhs(i)) - float(row_const)
        if _quadratic_row_has_terms(row_Q):
            q_rows.append(
                QuadraticConstraintData(
                    # Preserve sparsity (see dense_Q / #863): np.asarray() on a scipy
                    # sparse matrix returns a 0-d object array instead of raising.
                    Q=row_Q if _sp_issparse(row_Q) else np.asarray(row_Q),  # type: ignore[arg-type]
                    c=np.asarray(row_c),  # type: ignore[arg-type]
                    sense=sense,
                    rhs=rhs,
                )
            )
            continue
        if sense == "==":
            _append_dense_row_coo(*eq_coo, len(eq_rhs), row_c)
            eq_rhs.append(rhs)
        elif sense == "<=":
            _append_dense_row_coo(*ub_coo, len(ub_rhs), row_c)
            ub_rhs.append(rhs)
        elif sense == ">=":
            _append_dense_row_coo(*ub_coo, len(ub_rhs), -row_c)
            ub_rhs.append(-rhs)

    x_l, x_u = _get_variable_bounds(model)
    A_ub = _materialise_A(*ub_coo, len(ub_rhs), n_orig)
    b_ub = np.asarray(ub_rhs, dtype=np.float64)
    A_eq = _materialise_A(*eq_coo, len(eq_rhs), n_orig)
    b_eq = np.asarray(eq_rhs, dtype=np.float64)

    if repr_.objective_sense == "maximize":
        Q = -Q
        c_vec = -c_vec
        obj_const = -obj_const

    return QCPData(
        # Preserve sparsity (see dense_Q / #863, #875).
        Q=Q if _sp_issparse(Q) else np.asarray(Q),  # type: ignore[arg-type]
        c=np.asarray(c_vec),  # type: ignore[arg-type]
        # Preserve sparsity (see dense_A / #863).
        A_ub=A_ub if _sp_issparse(A_ub) else np.asarray(A_ub),  # type: ignore[arg-type]
        b_ub=np.asarray(b_ub),  # type: ignore[arg-type]
        A_eq=A_eq if _sp_issparse(A_eq) else np.asarray(A_eq),  # type: ignore[arg-type]
        b_eq=np.asarray(b_eq),  # type: ignore[arg-type]
        quadratic_constraints=tuple(q_rows),
        x_l=np.asarray(x_l),  # type: ignore[arg-type]
        x_u=np.asarray(x_u),  # type: ignore[arg-type]
        obj_const=float(obj_const),
    )


def _extract_lp_data_builder_blocks(model: Model, *, for_qp: bool = False) -> LPData | None:
    """LP standard form straight from the fast-API blocks, or ``None`` (#2684).

    Applies only when every constraint row is in ``model._builder_linear_blocks``
    (no expression constraints) and the objective is the builder's linear one
    (``add_linear_objective``). Produces exactly what :func:`_extract_lp_data_from_repr`
    produces for such a model -- the same rows in the same order (equalities, then
    inequalities, each in block and row order), the same logical block, the same
    ``A`` arm (:func:`_materialise_A`) -- but from the blocks' CSR arrays in O(nnz)
    numpy work instead of one arena walk and one Python dict per row. Declines when a
    block names one model column twice (the arena walk sums such terms in its own
    order) or holds a non-finite entry.
    """
    from discopt.export._common import block_flat_columns, variable_flat_offsets

    blocks = getattr(model, "_builder_linear_blocks", None)
    lin_obj = getattr(model, "_builder_linear_objective", None)
    obj = model._objective
    if (
        not blocks
        or model._constraints
        or lin_obj is None
        or obj is None
        or not getattr(obj, "_is_placeholder", False)
    ):
        return None
    import scipy.sparse as _sp

    offsets = variable_flat_offsets(model)
    n_orig = int(sum(v.size for v in model._variables))
    eq_parts: list = []
    ineq_parts: list = []
    eq_rhs: list = []
    ineq_rhs: list = []
    ineq_senses: list[str] = []
    for A, x, sense, b, _name in blocks:
        flat = block_flat_columns(x, offsets)
        if np.unique(flat).size != flat.size:
            return None
        A = _sp.csr_matrix(A)
        if not np.all(np.isfinite(A.data)):
            return None
        # Copies: ``eliminate_zeros`` works in place, and ``A`` is the model's own record.
        M = _sp.csr_matrix(
            (A.data.copy(), flat[A.indices], A.indptr.copy()),
            shape=(A.shape[0], n_orig),
            dtype=np.float64,
        )
        M.eliminate_zeros()
        rhs = np.broadcast_to(np.asarray(b, dtype=np.float64), (A.shape[0],))
        if sense == "==":
            eq_parts.append(M)
            eq_rhs.append(rhs)
        elif sense in ("<=", ">="):
            ineq_parts.append(M)
            ineq_rhs.append(rhs)
            ineq_senses += ["le" if sense == "<=" else "ge"] * A.shape[0]
        else:
            return None
    n_eq = int(sum(p.shape[0] for p in eq_parts))
    parts = eq_parts + ineq_parts
    block = _logical_block(
        ["eq"] * n_eq + ineq_senses,
        n_orig,
        eq_logicals=False if for_qp else None,
        inf_value=np.inf,
    )
    n_slack = block.n_logical
    S = _sp.vstack(parts, format="coo") if parts else None
    m_total = 0 if S is None else int(S.shape[0])
    _lrows, _lcols, _lvals = block.entries()
    coo_rows = np.concatenate([[] if S is None else S.row, np.asarray(_lrows)])
    coo_cols = np.concatenate([[] if S is None else S.col, np.asarray(_lcols)])
    coo_vals = np.concatenate([[] if S is None else S.data, np.asarray(_lvals, dtype=float)])
    # ndarray triples: ``_materialise_A`` only ``np.asarray``s them.
    A_eq = _materialise_A(
        cast(Any, coo_rows), cast(Any, coo_cols), cast(Any, coo_vals), m_total, n_orig + n_slack
    )
    b_eq = (
        np.concatenate(eq_rhs + ineq_rhs).astype(np.float64)
        if m_total
        else np.zeros(0, dtype=np.float64)
    )
    if not _all_finite(b_eq):
        return None

    c_vec, x_obj, constant, sense = lin_obj
    base = offsets.get(id(x_obj))
    if base is None:
        return None
    c_vec = np.asarray(c_vec, dtype=np.float64).ravel()
    c_vec = np.where(c_vec != 0.0, c_vec, 0.0)  # the arena walk drops (-)0.0 terms
    c_full = np.zeros(n_orig + n_slack, dtype=np.float64)
    c_full[base : base + c_vec.size] = c_vec
    obj_at_zero = float(constant)
    if sense == "maximize":
        c_full = -c_full
        obj_at_zero = -obj_at_zero
    if not _all_finite(c_full):
        return None

    x_l_orig, x_u_orig = _get_variable_bounds(model)
    return LPData(
        c=c_full,  # type: ignore[arg-type]
        A_eq=A_eq if _sp_issparse(A_eq) else np.asarray(A_eq),  # type: ignore[arg-type]
        b_eq=b_eq,  # type: ignore[arg-type]
        x_l=np.concatenate([x_l_orig, block.lb]),  # type: ignore[arg-type]
        x_u=np.concatenate([x_u_orig, block.ub]),  # type: ignore[arg-type]
        obj_const=obj_at_zero,
        row_sense=block.row_sense,
    )


def extract_lp_data(model: Model, *, for_qp: bool = False) -> LPData:
    """Extract LP standard form from a model classified as LP.

    Tries Rust repr-based extraction first (for fast-API models), then
    algebraic extraction (for expression-based), then falls back to
    autodiff-based extraction if the DAG walk fails.

    Constraints are converted to equalities with a logical (slack) column per
    :mod:`discopt._relax.std_form` — that module owns the layout, and every rung
    of this ladder produces the same one:
      - body <= 0 becomes body + s = 0, s >= 0
      - body >= 0 becomes body - s = 0, s >= 0
      - body == 0 becomes body + s = 0, s == 0 (row-logical layout only)

    Args:
        model: A Model classified as ProblemClass.LP.
        for_qp: The caller is marshaling for POUNCE's interior-point QP solver,
            which wants no zero-fixed logical on an equality row. Pins the
            inequality-only block whatever the layout flag says.

    Returns:
        LPData with c, A_eq, b_eq, x_l, x_u.
    """
    # The arena walk goes first, unconditionally. It used to be gated on
    # ``_builder is not None`` with a second, ungated copy of the same call further
    # down the ladder -- because it was a numeric probe then, cheap on a fast-API
    # model and something you wanted to defer on anything else. It reads the
    # arena now (see ``_linear_terms_from_repr``), so it is O(nodes) either way
    # and there is exactly one rung. The ``_builder`` gate was never about
    # correctness: ``model_to_repr`` accepts ``_builder=None``.
    # #1520: narrowed. Each rung raises one of ``_EXTRACTION_DECLINES`` when it
    # cannot represent the model (``model_to_repr``'s own refusals are re-raised as
    # one); any other exception is a defect in the rung and propagates.
    # #2684: a model made only of ``add_linear_constraints`` blocks and an
    # ``add_linear_objective`` already holds its rows as CSR matrices. The arena walk
    # below reads the same rows back one Python dict per row: 35 s and +1.9 GB on a
    # 145 x 1,053,137 set-partitioning LP. Same LPData, bit for bit.
    _blk_lp = _extract_lp_data_builder_blocks(model, for_qp=for_qp)
    if _blk_lp is not None:
        return _blk_lp
    try:
        return _extract_lp_data_from_repr(model, for_qp=for_qp)
    except _EXTRACTION_DECLINES as exc:
        # Each rung of this ladder is a *fast path*: a silent fall-through turns
        # "the repr extractor declined" into an unexplained measurement.
        logger.debug("LP repr extraction declined: %s: %s", type(exc).__name__, exc)

    # #1520: narrowed (see above).
    try:
        return extract_lp_data_algebraic(model, for_qp=for_qp)
    except _EXTRACTION_DECLINES as exc:
        logger.debug("LP algebraic extraction declined: %s: %s", type(exc).__name__, exc)

    # The rungs above reduce a constraint to one scalar row. An array-valued body, such
    # as ``A @ x <= b`` or ``sum(x, axis=k) <= v``, is read as sparse matrices in O(nnz)
    # (#1720). The tape below gives the same rows, in 2 s where this takes 0.1 s (300 x
    # 3000, dense), and it declines a body over its node budget (``_MAX_TAPE_NODES``).
    _vec_lp = _extract_lp_data_vectorized(model, for_qp=for_qp)
    if _vec_lp is not None:
        return _vec_lp

    # #75: the last JAX-free rung, for a vector-valued body the affine walk declines. It
    # fans such a body out into one row per component, which is the only thing
    # `jax.jacobian` was still being used for here.
    _tape_lp = _extract_lp_data_tape(model, for_qp=for_qp)
    if _tape_lp is not None:
        return _tape_lp

    return _extract_lp_data_autodiff(model, for_qp=for_qp)


def _var_offsets(model: Model) -> Callable[[Variable], int]:
    return lambda var: _compute_var_offset(var, model)


def _lp_rows_vectorized(model: Model, memo: dict, *, for_qp: bool = False) -> _LPRows | None:
    """The constraint half of :func:`_extract_lp_data_vectorized`, which any linear
    row can use whatever the objective is. ``memo`` is shared with the objective's walk
    (#1987): the bodies share their variable and element nodes."""
    from discopt._relax.affine_array import NotAffineError, affine_of

    n_orig = sum(v.size for v in model._variables)
    if getattr(model, "_builder_linear_blocks", None):
        # Builder-resident rows (#840) are not in ``model._constraints``; walking
        # only that list would silently drop them -- a larger feasible set.
        logger.debug("LP vectorized extraction declined: model has builder-resident rows")
        return None
    eq_blocks: list[tuple[Any, str]] = []
    ineq_blocks: list[tuple[Any, str]] = []
    try:
        for con in model._constraints:
            if not isinstance(con, Constraint):
                continue
            if con.sense not in ("==", "<=", ">="):
                logger.debug("LP vectorized extraction declined: unsupported sense %r", con.sense)
                return None
            aff = affine_of(con.body, _var_offsets(model), n_orig, memo=memo)
            (eq_blocks if con.sense == "==" else ineq_blocks).append((aff, con.sense))
    except NotAffineError as exc:
        logger.debug("LP vectorized extraction declined: %s", exc)
        return None

    import scipy.sparse as _sp

    def _rows(aff) -> Any:
        if aff.M is None:
            return _sp.csr_matrix((aff.size, n_orig), dtype=np.float64)
        return aff.M

    blocks = eq_blocks + ineq_blocks
    if blocks:
        A_orig = _sp.vstack([_rows(aff) for aff, _ in blocks], format="csr")
        body0 = np.concatenate([aff.b for aff, _ in blocks])
    else:
        A_orig = _sp.csr_matrix((0, n_orig), dtype=np.float64)
        body0 = np.zeros(0, dtype=np.float64)

    # NaN/inf coefficients are a defect in the data, not something to hand an LP
    # solver; decline so the fallback (and its own checks) sees the model.
    if not (np.all(np.isfinite(A_orig.data)) and np.all(np.isfinite(body0))):
        logger.debug("LP vectorized extraction declined: non-finite coefficient")
        return None

    n_eq = sum(aff.size for aff, _ in eq_blocks)
    senses = ["eq"] * n_eq + [
        "le" if sense == "<=" else "ge" for aff, sense in ineq_blocks for _ in range(aff.size)
    ]
    m_rows = len(senses)
    block = _logical_block(
        senses,
        n_orig,
        eq_logicals=False if for_qp else None,
        inf_value=np.inf,
    )

    # body <= 0 becomes body + s = 0; body >= 0 becomes body - s = 0; s >= 0.
    # An equality's logical (row-logical layout only) is fixed at 0 by its box.
    coo = A_orig.tocoo()
    slack_rows, slack_cols, slack_vals = block.entries()
    A_eq = _materialise_A(
        np.concatenate([coo.row, slack_rows]),  # type: ignore[arg-type]
        np.concatenate([coo.col, slack_cols]),  # type: ignore[arg-type]
        np.concatenate([coo.data, slack_vals]),  # type: ignore[arg-type]
        m_rows,
        n_orig + block.n_logical,
    )
    x_l_orig, x_u_orig = _get_variable_bounds(model)
    return _LPRows(
        A_eq=A_eq,
        b_eq=-body0,
        x_l=np.concatenate([x_l_orig, block.lb]),
        x_u=np.concatenate([x_u_orig, block.ub]),
        n_slack=block.n_logical,
        row_sense=block.row_sense,
    )


def _extract_lp_data_vectorized(model: Model, *, for_qp: bool = False) -> LPData | None:
    """Extract LP standard form with the array-native affine walk, or ``None`` (#1720).

    :func:`discopt._relax.affine_array.affine_of` maps each constraint body and
    the objective to its exact affine map ``M @ x + b`` with ``M`` a scipy CSR
    matrix, so ``sum(C * x)`` with an ndarray ``C`` and ``sum(x, axis=k) <= v``
    become sparse-matrix products on their nonzeros -- no per-element expansion
    (the tape's node budget) and no dense Jacobian (the JAX rung, which needed
    16 GB for the 1000x1000 transport LP of #1720 and was SIGKILLed).

    An array-valued body fans out into one row per element in C order, rows
    ordered equalities first and then inequalities, each in constraint order --
    the layout :func:`_extract_lp_data_tape` produces, so the two rungs agree row
    for row on any model both accept.

    Exact by construction: the walk evaluates nothing numerically and refuses
    (``NotAffineError``) on any construct it cannot represent, including a
    product of two variable-carrying operands, so a non-affine body is a decline,
    never a linearisation. Returns ``None`` on any decline; the caller falls back.
    """
    from discopt._relax.affine_array import NotAffineError, affine_of
    from discopt.modeling.core import ObjectiveSense

    n_orig = sum(v.size for v in model._variables)
    assert model._objective is not None
    memo: dict = {}
    try:
        obj = affine_of(model._objective.expression, _var_offsets(model), n_orig, memo=memo)
    except NotAffineError as exc:
        logger.debug("LP vectorized extraction declined: %s", exc)
        return None
    if obj.size != 1:
        logger.debug("LP vectorized extraction declined: objective has shape %s", obj.shape)
        return None
    c_vec = (
        np.zeros(n_orig, dtype=np.float64)
        if obj.M is None
        else np.asarray(obj.M.toarray(), dtype=np.float64).reshape(-1)
    )
    obj_const = float(obj.b[0])
    if not (np.all(np.isfinite(c_vec)) and math.isfinite(obj_const)):
        logger.debug("LP vectorized extraction declined: non-finite coefficient")
        return None

    rows = _lp_rows_vectorized(model, memo, for_qp=for_qp)
    if rows is None:
        return None
    c_full = np.concatenate([c_vec, np.zeros(rows.n_slack, dtype=np.float64)])

    # Handle objective sense: negate for maximization (solvers always minimize).
    if model._objective.sense == ObjectiveSense.MAXIMIZE:
        c_full = -c_full
        obj_const = -obj_const

    return LPData(
        c=c_full,  # type: ignore[arg-type]
        A_eq=rows.A_eq,  # type: ignore[arg-type]
        b_eq=rows.b_eq,  # type: ignore[arg-type]
        x_l=rows.x_l,  # type: ignore[arg-type]
        x_u=rows.x_u,  # type: ignore[arg-type]
        obj_const=obj_const,
        row_sense=rows.row_sense,
    )


def _extract_lp_data_tape(model: Model, *, for_qp: bool = False) -> LPData | None:
    """Extract LP standard form from the JAX-free tape evaluator, or ``None``.

    This is the rung that takes **vector-valued constraint bodies** off JAX.
    Every other JAX-free extractor collapses a constraint to one scalar row:
    ``_extract_lp_data_from_repr`` reads one scalar row per constraint off the
    arena, and cannot represent an array-valued body at all, while
    ``_extract_linear_coefficients_sparse`` refuses an array variable in scalar
    position outright (C-29 — collapsing it to one summed row certifies
    infeasible points). So a DAE collocation model or an MOL spatial stencil
    fell all the way through to ``_extract_lp_data_autodiff`` and imported JAX on
    a default solve; measured on a 3-element/3-point Radau collocation model,
    210 ``jax*`` modules.

    ``TapeNLPEvaluator`` already has exactly the fan-out ``jax.jacobian`` was
    being used for: ``_build`` compiles each body with
    ``compile_to_nl_array(...).reshape(-1)``, so an array-valued body is one
    ``Constraint`` and many tape rows, in the same C order the JAX evaluator
    concatenates. ``constraint_row_map()`` gives the ``(start, stop,
    Constraint)`` back, which is what turns tape rows into LP rows with the
    right sense and the right slack column.

    Returns ``None`` — never a guess — when the tape cannot represent the model,
    when its variable layout disagrees with this module's flat order, or when
    the affine check below fails; the caller then falls back to JAX.
    """
    from discopt._tape_nlp_evaluator import try_build
    from discopt.modeling.core import ObjectiveSense

    n_orig = sum(v.size for v in model._variables)
    ev = try_build(model)
    if ev is None:
        return None
    if ev.n_variables != n_orig:
        # Same guard as `_qp_terms_tape`: the columns are this module's flat slot
        # order, so a differing width means the two disagree about the layout and
        # every coefficient would land in the wrong column — silently.
        logger.debug(
            "LP tape extraction skipped: tape has %d variables, model flat width is %d",
            ev.n_variables,
            n_orig,
        )
        return None

    x_zero = np.zeros(n_orig, dtype=np.float64)
    body0 = np.asarray(ev.evaluate_constraints(x_zero), dtype=np.float64).reshape(-1)
    m_rows = int(body0.shape[0])

    # Row -> sense, via the map the tape builds from the same list its rows come
    # from. `""` marks a row no source constraint claimed; that would mean the
    # map and the row list have drifted, so decline rather than emit a row whose
    # sense is a guess.
    row_sense: list[str] = [""] * m_rows
    for start, stop, con in ev.constraint_row_map():
        if con.sense not in ("==", "<=", ">="):
            logger.debug("LP tape extraction declined: unsupported sense %r", con.sense)
            return None
        if stop > m_rows:
            logger.debug("LP tape extraction declined: row map overruns %d tape rows", m_rows)
            return None
        for r in range(start, stop):
            row_sense[r] = con.sense
    if any(s == "" for s in row_sense):
        logger.debug("LP tape extraction declined: row map does not cover every tape row")
        return None

    jac_rows, jac_cols = ev.jacobian_structure()
    jac_vals = np.asarray(ev.evaluate_jacobian_values(x_zero), dtype=np.float64)

    # Soundness gate, not a sanity check. `c`/`A` here are the *affine model* of
    # the objective and bodies at the origin, which is the true model only when
    # both are affine. `classify_problem` says LP/QP, but this extractor is the
    # last rung before JAX and a mis-classification would linearise a nonlinear
    # body and hand the B&B a relaxation that cuts off feasible points — a false
    # `optimal`, with no symptom. Two extra tape evaluations rule that out.
    # Two points, not one: a single point can agree by coincidence (``x*(x -
    # 1/7)`` matches its origin tangent exactly at ``x = 1/7``, which is the
    # first pattern), and the second pattern is not a multiple of the first.
    # Deterministic, not random, so a decline is reproducible.
    for x_probe in _tape_probe_points(model, n_orig):
        body_probe = np.asarray(ev.evaluate_constraints(x_probe), dtype=np.float64).reshape(-1)
        affine_probe = body0.copy()
        if jac_vals.size:
            np.add.at(affine_probe, jac_rows, jac_vals * x_probe[jac_cols])
        tol = 1e-7 * (1.0 + np.abs(body_probe))
        if body_probe.shape != affine_probe.shape or not np.all(
            np.abs(body_probe - affine_probe) <= tol
        ):
            logger.debug("LP tape extraction declined: constraint bodies are not affine")
            return None

    # `c`/`obj_const` are the affine model of the objective at the origin, which
    # is what `jax.grad(obj_fn)(0)` / `obj_fn(0)` give in the JAX arm. No affine
    # gate on the objective, deliberately: `_extract_qp_data_autodiff` calls this
    # function *for the constraints* on a QP, where the objective is quadratic by
    # construction and this `c` is discarded. Gating on it would decline every QP.
    c_vec = np.asarray(ev.evaluate_gradient(x_zero), dtype=np.float64)
    obj_const = float(ev.evaluate_objective(x_zero))
    if not for_qp:
        # The LP objective *is* this affine model, so it gets the same gate as the
        # bodies -- except that a mismatch refuses instead of falling back (see
        # ClassificationMismatchError). ``for_qp`` callers discard ``c``.
        _check_tape_objective_model(
            ev,
            model,
            n_orig,
            "linear",
            lambda x: (obj_const + float(c_vec @ x), float(np.abs(c_vec * x).sum())),
        )

    assert model._objective is not None
    _maximize = model._objective.sense == ObjectiveSense.MAXIMIZE
    if _maximize:
        # Back to the MODEL's sense: `TapeNLPEvaluator._build` negates a MAXIMIZE
        # objective, so the tape already minimises. Undo it here and let the
        # shared negation at the tail apply, so this arm's sense handling is
        # literally the same code as every other extractor's. Eliding this pair
        # is what made `_qp_terms_tape` hand a maximisation to a minimiser.
        c_vec = -c_vec
        obj_const = -obj_const

    # Equalities first, then inequalities with one slack each — the row order
    # every other extractor in this module produces.
    eq_src = [r for r in range(m_rows) if row_sense[r] == "=="]
    ineq_src = [r for r in range(m_rows) if row_sense[r] != "=="]
    n_eq = len(eq_src)
    block = _logical_block(
        ["eq"] * n_eq + ["le" if row_sense[r] == "<=" else "ge" for r in ineq_src],
        n_orig,
        eq_logicals=False if for_qp else None,
        inf_value=np.inf,
    )
    n_slack = block.n_logical
    n_total = n_orig + n_slack

    new_row = np.full(m_rows, -1, dtype=np.int64)
    for k, r in enumerate(eq_src):
        new_row[r] = k
    for k, r in enumerate(ineq_src):
        new_row[r] = n_eq + k

    if m_rows and n_orig and jac_vals.size:
        # Sum duplicate (row, col) entries the way `evaluate_jacobian`'s
        # `np.add.at` does — `_materialise_A` *assigns*, so a repeated structure
        # entry would otherwise drop every contribution but the last.
        key = new_row[jac_rows] * np.int64(n_orig) + jac_cols.astype(np.int64)
        uniq, inverse = np.unique(key, return_inverse=True)
        summed = np.bincount(inverse, weights=jac_vals, minlength=uniq.shape[0])
        coo_rows = (uniq // np.int64(n_orig)).astype(np.intp)
        coo_cols = (uniq % np.int64(n_orig)).astype(np.intp)
        coo_vals = summed.astype(np.float64)
    else:
        coo_rows = np.zeros(0, dtype=np.intp)
        coo_cols = np.zeros(0, dtype=np.intp)
        coo_vals = np.zeros(0, dtype=np.float64)

    # body <= 0 becomes body + s = 0; body >= 0 becomes body - s = 0; s >= 0.
    # An equality's logical (row-logical layout only) is fixed at 0 by its box.
    slack_rows, slack_cols, slack_vals = block.entries()

    coo_rows = np.concatenate([coo_rows, slack_rows])
    coo_cols = np.concatenate([coo_cols, slack_cols])
    coo_vals = np.concatenate([coo_vals, slack_vals])

    b_eq = np.zeros(m_rows, dtype=np.float64)
    if m_rows:
        b_eq[new_row] = -body0

    A_eq = _materialise_A(
        coo_rows,  # type: ignore[arg-type]  # arrays, not lists: nnz can be millions
        coo_cols,  # type: ignore[arg-type]
        coo_vals,  # type: ignore[arg-type]
        m_rows,
        n_total,
    )

    x_l_orig, x_u_orig = _get_variable_bounds(model)
    c_full = np.concatenate([c_vec, np.zeros(n_slack, dtype=np.float64)])
    x_l = np.concatenate([x_l_orig, block.lb])
    x_u = np.concatenate([x_u_orig, block.ub])

    # Handle objective sense: negate for maximization (solvers always minimize).
    if _maximize:
        c_full = -c_full
        obj_const = -obj_const

    return LPData(
        # numpy, not jnp — see `_extract_qp_data_autodiff`'s note.
        c=c_full,  # type: ignore[arg-type]
        A_eq=A_eq,  # type: ignore[arg-type]
        b_eq=b_eq,  # type: ignore[arg-type]
        x_l=x_l,  # type: ignore[arg-type]
        x_u=x_u,  # type: ignore[arg-type]
        obj_const=obj_const,
        row_sense=block.row_sense,
    )


def _extract_lp_data_autodiff(model: Model, *, for_qp: bool = False) -> LPData:
    """Extract LP standard form using autodiff (original slow path).

    Uses ``jax.jacobian`` rather than ``jax.grad`` so that vector-valued
    constraint bodies (DAE collocation residuals, MOL spatial residuals)
    are handled the same way as scalar bodies: each component contributes
    one row in the LP matrix, and inequalities get one slack per row.
    """
    from discopt._optional_jax import require_jax

    require_jax("the legacy autodiff LP/QP extractor (the fallback behind the tape)")
    import jax
    import jax.numpy as jnp

    from discopt._relax.dag_compiler import compile_constraint, compile_objective
    from discopt.modeling.core import ObjectiveSense

    n_orig = sum(v.size for v in model._variables)
    obj_fn = compile_objective(model)

    # Extract c and constant: obj(x) = c'x + d, so grad(obj)(0) = c, obj(0) = d
    x_zero = jnp.zeros(n_orig, dtype=jnp.float64)
    c = jax.grad(obj_fn)(x_zero)
    obj_const = float(obj_fn(x_zero))

    # Extract constraint coefficients
    constraints = [con for con in model._constraints if isinstance(con, Constraint)]

    # First pass: compile each constraint and probe its row count by
    # evaluating at zero. Scalar bodies become a single row; vector bodies
    # contribute one row per component.
    eq_blocks: list[tuple[jnp.ndarray, jnp.ndarray]] = []  # (J, body0)
    ineq_blocks: list[tuple[jnp.ndarray, jnp.ndarray, str]] = []  # (J, body0, sense)

    dense_rows = 0
    for con in constraints:
        con_fn = compile_constraint(con, model)
        # Flatten any vector / matrix constraint body into a length-k vector;
        # each component becomes its own LP row.
        body0 = jnp.asarray(con_fn(x_zero), dtype=jnp.float64).reshape(-1)
        # #1720: refuse before the dense Jacobian exists, not after the kernel
        # kills the process for it. Checked per constraint, before its
        # ``jax.jacobian``, so the refusal costs one body evaluation.
        dense_rows += int(body0.shape[0])
        if dense_rows * n_orig * 8 > _AUTODIFF_DENSE_MAX_BYTES:
            raise LPExtractionTooLargeError(
                f"LP extraction fell through to the dense autodiff extractor, which "
                f"would build a dense Jacobian of at least {dense_rows} x {n_orig} "
                f"float64 (> {_AUTODIFF_DENSE_MAX_BYTES / 2**30:.0f} GiB). Every sparse "
                f"extractor declined this model; run with logging at DEBUG for "
                f"'discopt._relax.problem_classifier' to see why each one did."
            )
        jac_raw = jax.jacobian(lambda x, _f=con_fn: jnp.asarray(_f(x)).reshape(-1))(x_zero)
        jac = jnp.asarray(jac_raw, dtype=jnp.float64).reshape(body0.shape[0], n_orig)
        if con.sense == "==":
            eq_blocks.append((jac, body0))
        elif con.sense == "<=":
            ineq_blocks.append((jac, body0, "le"))
        elif con.sense == ">=":
            ineq_blocks.append((jac, body0, "ge"))

    n_eq_rows = sum(int(j.shape[0]) for j, _ in eq_blocks)
    n_ineq_rows = sum(int(j.shape[0]) for j, _, _ in ineq_blocks)
    # Layout owned by :mod:`discopt._relax.std_form`; ``for_qp`` pins the
    # inequality-only block for the IPM consumer. Rows are equalities first,
    # then inequalities, matching the assembly order below.
    block = _logical_block(
        ["eq"] * n_eq_rows
        + [sense for jac, _, sense in ineq_blocks for _ in range(int(jac.shape[0]))],
        n_orig,
        eq_logicals=False if for_qp else None,
        inf_value=np.inf,
    )
    n_slack = block.n_logical
    n_total = n_orig + n_slack

    A_rows: list[jnp.ndarray] = []
    b_vals: list[float] = []

    def _logical_col(row: int, sense_coef: float) -> jnp.ndarray:
        """The row's logical column as a dense length-``n_slack`` vector."""
        col = jnp.zeros(n_slack)
        j = int(block.col_of_row[row])
        if j < 0:  # legacy layout: an equality row carries no logical
            return col
        return col.at[j - n_orig].set(sense_coef)

    row_idx = 0
    for jac, body0 in eq_blocks:
        for r in range(jac.shape[0]):
            # An equality's logical (row-logical layout only) is fixed at 0 by
            # its box, so the +1 entry adds a column but no freedom.
            A_rows.append(jnp.concatenate([jac[r], _logical_col(row_idx, 1.0)]))
            b_vals.append(-float(body0[r]))
            row_idx += 1

    for jac, body0, sense in ineq_blocks:
        for r in range(jac.shape[0]):
            sign = 1.0 if sense == "le" else -1.0
            # body ≤ 0 → body + s = 0, s ≥ 0; body ≥ 0 → body − s = 0, s ≥ 0.
            A_rows.append(jnp.concatenate([jac[r], _logical_col(row_idx, sign)]))
            b_vals.append(-float(body0[r]))
            row_idx += 1

    m_total = n_eq_rows + n_ineq_rows
    if m_total > 0:
        A_eq = jnp.stack(A_rows)
        b_eq = jnp.array(b_vals, dtype=jnp.float64)
    else:
        A_eq = jnp.zeros((0, n_total), dtype=jnp.float64)
        b_eq = jnp.zeros(0, dtype=jnp.float64)

    # Bounds: original vars keep their bounds, slack vars >= 0
    x_l_orig, x_u_orig = _get_variable_bounds(model)
    c_full = jnp.concatenate([c, jnp.zeros(n_slack)])
    x_l = jnp.concatenate([x_l_orig, jnp.asarray(block.lb)])
    x_u = jnp.concatenate([x_u_orig, jnp.asarray(block.ub)])

    # Handle objective sense: negate for maximization (solvers always minimize).
    # C-30: this autodiff fallback previously dropped the maximize negation that
    # every other extractor applies (extract_lp_data_algebraic:743,
    # _extract_lp_data_from_repr:927, _extract_qp_data_autodiff:1375), so a
    # `maximize` model routed here (e.g. a vector `sum(const*var)` body that the
    # algebraic walk refuses) was silently minimized and returned 0.
    assert model._objective is not None
    if model._objective.sense == ObjectiveSense.MAXIMIZE:
        c_full = -c_full
        obj_const = -obj_const

    return LPData(
        c=c_full,
        A_eq=A_eq,
        b_eq=b_eq,
        x_l=x_l,
        x_u=x_u,
        obj_const=obj_const,
        row_sense=block.row_sense,
    )


def extract_qp_data(model: Model) -> QPData:
    """Extract QP standard form from a model classified as QP.

    Three analytical rungs, in increasing generality and cost: the symbolic walk
    over the Rust expression arena, then the Python-side algebraic walk, then the
    AD tape. Every rung reads the coefficients the model already carries; none of
    them measures the objective. Each declines loudly rather than approximating,
    so falling through costs only the walk that declined.

    There used to be a fourth rung -- a numeric probe -- ahead of the tape, and it
    ran by default. It is gone; see the module header for the measurement and for
    why its position was justified by a comment that had stopped being true.

    Args:
        model: A Model classified as ProblemClass.QP.

    Returns:
        QPData with Q, c, A_eq, b_eq, x_l, x_u.
    """
    # The symbolic walk needs neither a ``_builder`` nor Python-level expression
    # objects, so it covers both the API-built and the ``from_nl`` arms.
    # #1520: narrowed. A rung that cannot represent the model raises one of
    # ``_EXTRACTION_DECLINES``; anything else is a defect and propagates.
    try:
        return _extract_qp_data_symbolic(model)
    except _EXTRACTION_DECLINES as exc:
        # Logged, never silent: a fast path that disappears without evidence that
        # it did is how the probe stayed the default for as long as it did.
        logger.debug("QP symbolic extraction declined: %s: %s", type(exc).__name__, exc)

    # #1520: narrowed (see above).
    try:
        return extract_qp_data_algebraic(model)
    except _EXTRACTION_DECLINES as exc:
        logger.debug("QP algebraic extraction declined: %s: %s", type(exc).__name__, exc)

    return _extract_qp_data_autodiff(model)


def extract_qcp_data(model: Model) -> QCPData:
    """Extract QCP/QCQP data from a model classified as QCP/QCQP/MIQCP/MIQCQP."""
    _builder = getattr(model, "_builder", None)
    if _builder is not None:
        # #1520: narrowed. The repr rung declines with ``_NotQuadraticError`` (a row
        # neither the arena walk nor the tape can read, or no Rust repr); any other
        # exception is a defect and propagates.
        try:
            return _extract_qcp_data_from_repr(model)
        except _EXTRACTION_DECLINES as exc:
            logger.debug("QCP repr extraction failed: %s: %s", type(exc).__name__, exc)

    return extract_qcp_data_algebraic(model)


def _qp_terms_tape(model: Model, n_orig: int) -> tuple[Any, np.ndarray, float] | None:
    """``(Q, c, d)`` of a quadratic objective from the JAX-free tape evaluator.

    Returns ``None`` when the tape cannot represent the model, so the caller
    falls back to the JAX extractor rather than guessing.

    The objective here is quadratic by construction — this function is only
    reached for models ``classify_problem`` put in the QP/MIQP family — so its
    Hessian is constant and one evaluation at the origin gives ``Q`` exactly.
    That is the same identity the JAX branch below uses; only the differentiator
    changes.

    Returned in the MODEL's own sense, exactly as ``_qp_terms_jax`` is, so the
    caller's shared ``MAXIMIZE`` negation applies to both arms identically. The
    tape itself minimises — ``TapeNLPEvaluator._build`` does ``obj = -obj`` for a
    maximisation — so this function has to undo that. Without the undo the caller
    negated an already-negated objective and handed a *maximisation* to a
    minimiser: measured on ``maximize -(x-2)**2`` the tape arm produced
    ``Q=-2, c=+4, d=-4`` where the JAX arm produced ``Q=+2, c=-4, d=+4``. That is
    a false optimum, not a slow path.
    """
    from discopt._tape_nlp_evaluator import try_build
    from discopt.modeling.core import ObjectiveSense

    ev = try_build(model)
    if ev is None:
        return None
    # Guard the flat-slot correspondence: Q/c are indexed by this module's
    # variable order, so a differing width means the two disagree about the
    # layout and the result would be silently misaligned rather than wrong-loud.
    if ev.n_variables != n_orig:
        logger.debug(
            "QP tape extraction skipped: tape has %d variables, model flat width is %d",
            ev.n_variables,
            n_orig,
        )
        return None

    x_zero = np.zeros(n_orig, dtype=np.float64)
    Q: Any
    if (n_orig * n_orig * 8) <= _QP_DENSE_Q_MAX_BYTES and not _FORCE_SPARSE_Q.get():
        Q = np.asarray(ev.evaluate_hessian(x_zero), dtype=np.float64)
    else:
        # #1679: the tape's Hessian is natively lower-triangle COO. Scattering it
        # into a dense (n, n) array ignored ``sparse_qp_matrices`` (and the #863
        # size cap), so the ``solver="pounce"`` QP route handed POUNCE a dense
        # Hessian for every model that reaches this rung -- e.g. an MPC QP whose
        # objective is ``dm.sum(x**2)``. Same values as the dense arm: ``coo`` sums
        # duplicates exactly as ``np.add.at`` does, and the strict lower triangle
        # is mirrored the same way.
        import scipy.sparse as _sp

        rows, cols = ev.hessian_structure()
        vals = ev.evaluate_hessian_values(x_zero, 1.0, np.zeros(ev.n_constraints))
        lower = _sp.coo_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(n_orig, n_orig)
        ).tocsr()
        Q = (lower + _sp.tril(lower, -1).T).tocsr()
    c_vec = np.asarray(ev.evaluate_gradient(x_zero), dtype=np.float64)
    obj_const = float(ev.evaluate_objective(x_zero))

    # "Quadratic by construction" holds only if the classifier was right; a
    # 1e-12 exponent window read ``x**(2 + 2**-42)`` as ``x**2``. Check the model.
    def _quad_model(x):
        Qx = Q @ x
        absQx = abs(Q) @ np.abs(x)
        val = obj_const + float(c_vec @ x) + 0.5 * float(x @ Qx)
        return val, float(np.abs(c_vec * x).sum()) + 0.5 * float(np.abs(x) @ absQx)

    _check_tape_objective_model(ev, model, n_orig, "quadratic", _quad_model)
    assert model._objective is not None
    if model._objective.sense == ObjectiveSense.MAXIMIZE:
        # Undo the tape's internal minimisation flip; see the docstring.
        Q, c_vec, obj_const = -Q, -c_vec, -obj_const
    return Q, c_vec, obj_const


def _qp_terms_jax(model: Model, n_orig: int) -> tuple[np.ndarray, np.ndarray, float]:
    """``(Q, c, d)`` via JAX — the legacy differentiator, kept as the fallback."""
    from discopt._optional_jax import require_jax

    require_jax("the legacy JAX QP-term extractor (the fallback behind the tape)")
    import jax
    import jax.numpy as jnp

    from discopt._relax.dag_compiler import compile_objective

    obj_fn = compile_objective(model)
    x_zero = jnp.zeros(n_orig, dtype=jnp.float64)

    # Q = hessian(obj) — constant for QP
    Q = np.asarray(jax.hessian(obj_fn)(x_zero), dtype=np.float64)

    # c = grad(obj)(0) = Q*0 + c = c (linear part)
    c_vec = np.asarray(jax.grad(obj_fn)(x_zero), dtype=np.float64)

    # Constant term: f(0) = 0.5*0'Q*0 + c'*0 + d = d
    obj_const = float(obj_fn(x_zero))
    return Q, c_vec, obj_const


def _extract_qp_data_autodiff(model: Model) -> QPData:
    """Extract QP standard form using autodiff (original slow path).

    Tape first, JAX only if the tape cannot represent the model. Until #75 this
    function imported ``jax`` unconditionally, which made it a *default* JAX
    consumer on a branch meant to have none: back then ``extract_qp_data`` fell
    through to here whenever the numeric probe that used to sit above it could not
    reproduce the objective, and that refusal was routine on larger instances
    (measured on ``chimera_mis-01``, a 2032-variable MIQP with no nonlinear
    constraint anywhere: the probe recovered -171.42 against a true -174.09, fell
    through, and the solve imported 210 jax modules via ``qubo_local_search`` →
    ``extract_qp_data``). The probe is deleted and the symbolic walk above answers
    that class outright, so this rung is reached far less often -- but it is still
    the general one, and still the fallback for anything the walks decline.

    Entry experiment before the swap (CLAUDE.md §4), tape phase asserted
    jax-free throughout: on 7 QP/MIQP instances (n = 2 … 2032, incl.
    ``chimera_mis-01``) the tape reproduced the JAX ``Q`` to relative error
    **0.0** and ``c`` to at most 9.8e-15, with the Hessian confirmed constant at
    two distinct points. The JAX branch is retained rather than deleted so an
    unrepresentable model still gets an answer.
    """
    from discopt.modeling.core import ObjectiveSense

    n_orig = sum(v.size for v in model._variables)

    terms = _qp_terms_tape(model, n_orig)
    if terms is None:
        terms = _qp_terms_jax(model, n_orig)
    Q, c_vec, obj_const = terms

    # Extract LP data for constraints (they're all linear). ``for_qp``: this is
    # the IPM's QP, which wants no zero-fixed logical per equality row.
    lp_data = extract_lp_data(model, for_qp=True)
    n_slack = lp_data.c.shape[0] - n_orig

    # Extend Q with zeros for slack variables
    Q_full: Any
    if n_slack > 0:
        n_total = n_orig + n_slack
        if _sp_issparse(Q):
            Q_full = cast(Any, Q).tocoo()
            Q_full.resize((n_total, n_total))
            Q_full = Q_full.tocsr()
        else:
            Q_full = np.zeros((n_total, n_total), dtype=np.float64)
            Q_full[:n_orig, :n_orig] = Q
        c_full = np.concatenate([c_vec, np.zeros(n_slack, dtype=np.float64)])
    else:
        Q_full = Q
        c_full = c_vec

    # Handle objective sense: negate for maximization (solvers always minimize)
    assert model._objective is not None
    if model._objective.sense == ObjectiveSense.MAXIMIZE:
        Q_full = -Q_full
        c_full = -c_full
        obj_const = -obj_const

    return QPData(
        # numpy, not jnp: ``QPData`` is *annotated* for the JAX differentiation
        # consumers but populated by the JAX-free extractors (see the module
        # header). The ignores became necessary here only when this rung
        # stopped returning jnp
        # arrays, which is the point of the change.
        Q=Q_full,  # type: ignore[arg-type]
        c=c_full,  # type: ignore[arg-type]
        A_eq=lp_data.A_eq,
        b_eq=lp_data.b_eq,
        x_l=lp_data.x_l,
        x_u=lp_data.x_u,
        obj_const=obj_const,
        row_sense=lp_data.row_sense,
    )
