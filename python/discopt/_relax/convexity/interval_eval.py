"""Interval-valued evaluator for modeling expressions.

Walks a ``discopt.modeling`` expression DAG with :class:`Interval`
variable values and returns a sound interval enclosure of the
expression's value over the input box. Used as a building block by
the interval-AD Hessian propagator underlying the box-local
convexity certificate.

The evaluator trusts the underlying interval arithmetic primitives
for soundness: each supported atom composes them into a correctly
rounded enclosure. Atoms not in the supported set return an
unbounded interval ``[-inf, +inf]`` so downstream consumers refuse to
certify rather than produce a wrong answer.

References
----------
Moore (1966), *Interval Analysis*.
Neumaier (1990), *Interval Methods for Systems of Equations*.
"""

from __future__ import annotations

import contextvars
import math
from typing import Optional, Sequence, Union

import numpy as np

from discopt.modeling.core import (
    BinaryOp,
    Constant,
    Expression,
    FunctionCall,
    IndexExpression,
    MatMulExpression,
    Model,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
)
from discopt.solver_tuning import _env_flag

from . import interval as iv
from .interval import Interval

# ──────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────


def evaluate_interval(
    expr: Expression,
    model: Optional[Model],
    box: Optional[dict] = None,
    _cache: Optional[dict] = None,
    *,
    where_defined: bool = False,
) -> Interval:
    """Return an interval enclosure of ``expr`` over ``box``.

    Args:
        expr: The expression to evaluate.
        model: The :class:`~discopt.modeling.core.Model` the expression
            references. Accepted for symmetry with the rest of the layer and
            threaded through the walk, but never consulted: a variable's
            enclosure comes from ``box`` or from its own ``lb``/``ub``. ``None``
            is therefore valid, and is what a caller with no model in hand --
            e.g. the ``atan2`` sign analysis in
            :mod:`discopt.modeling._atan2`, which runs at expression-build time
            -- passes. Keep it that way: a ``model`` that became load-bearing
            here would silently change those callers' answers
            (``test_enclosure_ignores_model_argument``).
        box: Optional dict ``{Variable: Interval}`` that overrides the
            variable's declared bounds. When ``None`` or a variable is
            missing, the declared ``(lb, ub)`` of the variable is used. A
            :class:`Parameter` is a point at its ``value`` unless the box holds
            an entry under :func:`param_box_key` of its name, which ranges it
            over that interval (the robust counterpart's worst case over an
            uncertainty box, #1836).
        _cache: Memoization dict keyed by ``id(expr)``.
        where_defined: Leave out the points of the box where ``expr`` has no value
            (#2942). Otherwise ``u * log(u)`` has no enclosure on a box with ``u < 0`` in
            it, which says to a proof of convexity that there is something wrong there.
            For a bound on feasible points only, and with a ``_cache`` of its own.

    Returns:
        An :class:`Interval` that contains ``expr(x)`` for every ``x``
        consistent with the variable box.
    """
    if _cache is None:
        _cache = {}
    if where_defined:
        _cache[_WHERE_DEFINED] = True
    return _eval(expr, model, box or {}, _cache)


#: Marks the cache of an evaluation with ``where_defined``; the other keys are ``id``s.
_WHERE_DEFINED = "where_defined"


class _IntervalTrace:
    """What :func:`evaluate_interval_traced` records: the nodes that took a
    no-rule fallback, and the nodes that failed on their domain (#2402). ``point`` is
    the flat point the box is, or ``None`` for a box with an open side."""

    __slots__ = ("no_rule", "domain", "point")

    def __init__(self, point: Optional[np.ndarray] = None) -> None:
        self.no_rule: list[str] = []
        self.domain: list[str] = []
        self.point = point


#: The trace :func:`_no_rule` and :func:`_eval` record into while
#: :func:`evaluate_interval_traced` runs.
_NO_RULE_TRACE: contextvars.ContextVar[Optional[_IntervalTrace]] = contextvars.ContextVar(
    "_NO_RULE_TRACE", default=None
)


def evaluate_interval_traced(
    expr: Expression, model: Optional[Model], box: Optional[dict] = None
) -> tuple[Interval, list[str], list[str]]:
    """:func:`evaluate_interval`, plus the atoms it had NO RULE for (#2402).

    ``[-inf, inf]`` is returned for two different reasons: an atom this
    evaluator has no enclosure rule for (an opaque callable, a matrix product of
    an unsupported form), and an atom whose argument is not provably inside its
    domain (``log`` of an interval reaching 0, ``xlogx`` of one dipping below 0).
    The first is a limitation of the evaluator; the second is a fact about the
    box. The #1551 guard must tell them apart: at a degenerate box only the
    second says the expression is unresolved there.

    Returns ``(enclosure, no_rule, domain)``. ``no_rule`` names every node that
    took a no-rule fallback. ``domain`` names every node that has a rule, whose
    operands are all enclosed finitely, and whose own enclosure is not -- an
    argument outside the atom's domain, or an overflow. Both are recorded, so
    an expression holding a no-rule atom AND a domain failure elsewhere reports
    both. A node whose operand is unbounded is not a domain failure: in
    ``log(custom(x))`` only ``custom`` is reported.

    At a point, an argument whose enclosure reaches past the edge of the atom's domain
    only by rounding is held to the domain (:func:`_held_to_domain`).
    """
    trace = _IntervalTrace(_point_of(model, box or {}))
    token = _NO_RULE_TRACE.set(trace)
    try:
        enc = evaluate_interval(expr, model, box)
    finally:
        _NO_RULE_TRACE.reset(token)
    return enc, trace.no_rule, trace.domain


def _point_of(model: Optional[Model], box: dict) -> Optional[np.ndarray]:
    """The columns of ``model`` in flat order, when ``box`` is one point."""
    if model is None or not model._variables:
        return None
    sides = [box.get(v) for v in model._variables]
    if any(b is None or not np.array_equal(b.lo, b.hi) for b in sides):
        return None
    return np.concatenate([np.asarray(b.lo, dtype=np.float64).ravel() for b in sides])


#: The closed domain of the first argument of the functions that have a value on its edge.
_CLOSED_DOMAIN = {
    "sqrt": (0.0, np.inf),
    "entropy": (0.0, np.inf),
    "centropy": (0.0, np.inf),
    "asin": (-1.0, 1.0),
    "acos": (-1.0, 1.0),
    "acosh": (1.0, np.inf),
}


def _held_to_domain(
    arg: Expression,
    enc: Interval,
    domain: tuple[float, float],
    model: Optional[Model],
    where_defined: bool,
) -> Interval:
    """``enc``, the enclosure of ``arg``, cut at ``domain`` where the exact value lies in it,
    or anywhere with ``where_defined``.

    ``sqrt((x - 1) + 2)`` has the value 0 at ``x = -1``, and outward rounding encloses its
    argument by ``[-4e-16, 4e-16]``: past the domain, so an unbounded enclosure of a
    function that is evaluated without any error. Exact arithmetic decides which side of
    the edge the argument is on. Only the part outside is cut. The rest stays as wide as
    the rounding, so an argument that cancels large terms still has its error.
    """
    trace = _NO_RULE_TRACE.get()
    if not where_defined and (trace is None or trace.point is None):
        return enc
    first, last = domain
    over = ((enc.lo < first) & (enc.hi >= first)) | ((enc.hi > last) & (enc.lo <= last))
    if not np.any(over):
        return enc
    if where_defined:
        return Interval(
            np.where(over, np.maximum(enc.lo, first), enc.lo),
            np.where(over, np.minimum(enc.hi, last), enc.hi),
        )
    from discopt.validation.exact import exact_interval, row_count

    if row_count(arg) != enc.lo.size:
        return enc
    lo, hi = np.array(enc.lo, dtype=np.float64), np.array(enc.hi, dtype=np.float64)
    for k in np.flatnonzero(over):
        value = exact_interval(model, arg, trace.point, trace.point, row=int(k))
        if value is not None and first <= value[0] and value[1] <= last:
            lo.flat[k], hi.flat[k] = max(lo.flat[k], first), min(hi.flat[k], last)
    return Interval(lo, hi)


def _no_rule(shape, what: str) -> Interval:
    """``[-inf, inf]`` because this evaluator has no rule for ``what`` (#2402)."""
    trace = _NO_RULE_TRACE.get()
    if trace is not None:
        trace.no_rule.append(what)
    return _unbounded(shape)


def param_box_key(name: str) -> tuple[str, str]:
    """The ``box`` key that ranges the :class:`Parameter` named *name*.

    ``Parameter`` is not hashable (``Expression.__eq__`` builds a constraint),
    so it is keyed by name; the tuple cannot collide with a ``Variable`` key.
    """
    return ("__parameter__", name)


# ──────────────────────────────────────────────────────────────────────
# Internal dispatch
# ──────────────────────────────────────────────────────────────────────


def _variable_interval(v: Variable, box: dict) -> Interval:
    """Interval enclosure for a (possibly array-shaped) variable."""
    if v in box:
        return box[v]
    lb = np.asarray(v.lb, dtype=np.float64)
    ub = np.asarray(v.ub, dtype=np.float64)
    return Interval(lb, ub)


def _indexed_interval(expr: IndexExpression, box: dict) -> Optional[Interval]:
    """Interval enclosure for ``var[idx]``; ``None`` when the pattern
    is not a direct index of a Variable (caller falls back to a
    general DAG walk)."""
    if not isinstance(expr.base, Variable):
        return None
    base_iv = _variable_interval(expr.base, box)
    try:
        lo = base_iv.lo[expr.index]
        hi = base_iv.hi[expr.index]
    except (IndexError, TypeError):
        return None
    return Interval(np.asarray(lo), np.asarray(hi))


def _reduced_count(arr: np.ndarray, axis: Optional[int]) -> int:
    """How many terms a ``SumExpression`` reduction adds together.

    ``axis=None`` sums every element; an integer axis sums along that axis only.
    A 0-d operand is the identity, so it counts as one term and no widening is
    applied. Used to size the accumulation-error bound, so an over-count would
    only widen (safe) and an under-count would narrow (not safe) -- hence the
    conservative fallback of ``arr.size`` for anything unexpected.
    """
    if arr.ndim == 0:
        return 1
    if axis is None:
        return int(arr.size)
    try:
        return int(arr.shape[axis])
    except (IndexError, TypeError):
        return int(arr.size)


def _eager_children(expr: Expression) -> tuple:
    """The children :func:`_eval_impl` evaluates unconditionally for ``expr``.

    ``SumOverExpression`` terms are not listed: its affine fast path (#1712)
    reads them without evaluating each one, and pre-evaluating 90,000 terms
    would undo it. :func:`_eval` instead tries that path first and pushes the
    terms only when it declines. A child listed here that ``_eval_impl`` would
    not have evaluated only costs time; one missing only costs recursion depth.
    """
    if isinstance(expr, BinaryOp):
        return (expr.left, expr.right)
    if isinstance(expr, UnaryOp):
        return (expr.operand,)
    if isinstance(expr, SumExpression):
        return (expr.operand,)
    if isinstance(expr, FunctionCall):
        return tuple(expr.args)
    if isinstance(expr, MatMulExpression):
        return (expr.left, expr.right)
    if isinstance(expr, IndexExpression) and not isinstance(expr.base, Variable):
        return (expr.base,)
    return ()


def _eval(expr: Expression, model: Optional[Model], box: dict, cache: dict) -> Interval:
    eid = id(expr)
    if eid in cache:
        return cache[eid]
    # #1814: fill the cache children-first with an explicit stack, so every
    # ``_eval`` call ``_eval_impl`` makes on a listed child is a cache hit. The
    # recursion depth then no longer grows with the expression: a loop-built
    # ``x[0] + ... + x[2499]`` is 2500 ``BinaryOp`` levels deep, and the one-frame-
    # per-level walk raised ``RecursionError`` while ``Model.complementarity`` sized
    # its operand at build time, outside any solve-time headroom gate. Every node
    # is still evaluated by ``_eval_impl`` exactly once, so the enclosures are
    # unchanged.
    #
    # A ``SumOverExpression`` is resolved here rather than in ``_eval_impl``: the
    # #1712 affine fast path is tried first, and only when it declines are the
    # terms pushed as children -- a ``dm.sum([e, x[i]])`` chain nests one sum per
    # level, and its terms recursed once per level otherwise.
    stack: list[tuple[Expression, bool]] = [(expr, False)]
    while stack:
        node, expanded = stack.pop()
        nid = id(node)
        if nid in cache:
            continue
        is_sum = isinstance(node, SumOverExpression)
        if not expanded:
            if is_sum:
                fast = _sum_over_fast(node, box)
                if fast is not None:
                    cache[nid] = fast
                    continue
                children: Sequence[Expression] = node.terms
            else:
                children = _eager_children(node)
            pending = [c for c in children if id(c) not in cache]
            if pending:
                stack.append((node, True))
                stack.extend((c, False) for c in reversed(pending))
                continue
        trace = _NO_RULE_TRACE.get()
        n_no_rule = len(trace.no_rule) if trace is not None else 0
        if is_sum:
            cache[nid] = _sum_over_generic(node, model, box, cache)
        else:
            cache[nid] = _eval_impl(node, model, box, cache)
        if trace is not None and len(trace.no_rule) == n_no_rule:
            _record_domain_failure(trace, node, cache)
    return cache[eid]


def _finite(enc: Interval) -> bool:
    return bool(np.all(np.isfinite(enc.lo)) and np.all(np.isfinite(enc.hi)))


def _record_domain_failure(trace: "_IntervalTrace", node: Expression, cache: dict) -> None:
    """Record ``node`` when it has a rule, all its operands are enclosed finitely,
    and its own enclosure is not (#2402 review): an argument outside the atom's
    domain (or an overflow), whatever else the expression holds.

    Leaves are skipped (a variable's own box is not an atom's domain), and so is
    a node whose operand is already unbounded: ``log(custom(x))`` is unbounded
    because of the no-rule ``custom`` below it, which says nothing about ``log``.
    """
    if isinstance(node, (Constant, Parameter, Variable, IndexExpression)):
        return
    children = node.terms if isinstance(node, SumOverExpression) else _eager_children(node)
    if not children or _finite(cache[id(node)]):
        return
    for c in children:
        enc = cache.get(id(c))
        if enc is None or not _finite(enc):
            return
    label = getattr(node, "func_name", None) or getattr(node, "op", None)
    trace.domain.append(f"{type(node).__name__} {label!r}" if label else type(node).__name__)


def _eval_impl(expr: Expression, model: Optional[Model], box: dict, cache: dict) -> Interval:
    # --- Leaves -----------------------------------------------------
    if isinstance(expr, Constant):
        v = np.asarray(expr.value, dtype=np.float64)
        return Interval(v, v)
    if isinstance(expr, Parameter):
        ranged = box.get(param_box_key(expr.name))
        if ranged is not None:
            return ranged
        v = np.asarray(expr.value, dtype=np.float64)
        return Interval(v, v)
    if isinstance(expr, Variable):
        return _variable_interval(expr, box)
    if isinstance(expr, IndexExpression):
        idx_iv = _indexed_interval(expr, box)
        if idx_iv is not None:
            return idx_iv
        # Fallback: recurse into the base expression (non-variable base).
        base = _eval(expr.base, model, box, cache)
        if base.lo.ndim == 0 and not (np.isfinite(base.lo) and np.isfinite(base.hi)):
            # A shapeless opaque base (a ``CustomCall`` with no rule) is a 0-d
            # unbounded enclosure; any element of it is unbounded too.
            return _unbounded(())
        return Interval(np.asarray(base.lo[expr.index]), np.asarray(base.hi[expr.index]))

    # --- Unary ops --------------------------------------------------
    if isinstance(expr, UnaryOp):
        child = _eval(expr.operand, model, box, cache)
        if expr.op == "neg":
            return -child
        if expr.op == "abs":
            return iv.absolute(child)
        return _no_rule(child.lo.shape, f"unary {expr.op!r}")

    # --- Binary ops -------------------------------------------------
    if isinstance(expr, BinaryOp):
        left = _eval(expr.left, model, box, cache)
        right = _eval(expr.right, model, box, cache)
        if expr.op == "+":
            return left + right
        if expr.op == "-":
            return left - right
        if expr.op == "*":
            if _same_factor(expr.left, expr.right):
                # ``u * u`` is a square: the corner products of a general product
                # forget that both factors move together, and go negative.
                return left**2
            return left * right
        if expr.op == "/":
            return left / right
        if expr.op == "**":
            return _eval_power(expr, left, right, model, _WHERE_DEFINED in cache)
        return _no_rule(_broadcast_shape(left.lo.shape, right.lo.shape), f"binary {expr.op!r}")

    # --- Function calls --------------------------------------------
    if isinstance(expr, FunctionCall):
        return _eval_function_call(expr, model, box, cache)

    # --- Aggregations ----------------------------------------------
    if isinstance(expr, SumExpression):
        # ``SumExpression`` IS a reduction: ``dag_compiler`` lowers it to
        # ``jnp.sum(operand, axis=expr.axis)``. This used to return the operand's
        # enclosure UNREDUCED, so ``sum(x)`` over ``x in [0, 10]^2`` came back as
        # ``[0, 10]`` instead of ``[0, 20]`` -- an enclosure that does not contain
        # the value, i.e. unsound in the narrow direction, and silently the wrong
        # shape. Measured via the #1148 residual probe: a point ``x = (6, 6)``
        # against the row ``sum(x) <= 10`` reported a violation of 0.0 where the
        # true violation is 2.0, because the reduction never happened and the
        # elementwise ``6`` cleared the row (#1158 review, HIGH 1).
        #
        # Summation is monotone increasing in every argument, so the enclosure of
        # the sum is the sum of the endpoints -- no interval-arithmetic subtlety.
        # Outward rounding by the ACCUMULATION error, not by one ULP.
        #
        # A single ``nextafter`` per endpoint is the right convention for a binary
        # operation, and it is what ``_eval_matmul`` uses -- but a reduction over
        # n terms accumulates far more than one ULP, so one step does not bound
        # it. Measured on this branch against an exact ``fractions.Fraction``
        # reference (3000 random sums, n in [4, 600], heavy cancellation at ~1e8):
        # the one-ULP form returned an enclosure that did NOT contain the true sum
        # on 2289 of 3000 trials, worst shortfall 1.5e-6. That is the same
        # too-narrow enclosure the reduction fix was written to close, and this
        # evaluator is on the solve path (nonlinear bound tightening, uniform/OA
        # relaxation, the g-convex injection), where it becomes an FBBT tightening
        # that cuts the optimum out of the box (#1158 review 3, MEDIUM 1).
        #
        # The size of that widening is ``_accumulation_factor``'s business, and
        # this reduction shares ``_widen_sum`` with ``_eval_matmul`` (#1161) so the
        # two cannot drift apart -- an earlier revision of this branch carried its
        # own inline copy of the same arithmetic, which is exactly the drift the
        # shared helper exists to prevent. Sharing also picks up the helper's
        # non-finite guard, which the inline copy lacked: an infinite ``|x_i|``
        # produced ``inf - inf = nan`` and silently destroyed the enclosure.
        #
        # Widening is always the SAFE direction: an enclosure may be loose and
        # remain sound, but must never be narrow.
        inner = _eval(expr.operand, model, box, cache)
        lo_arr = np.asarray(inner.lo, dtype=np.float64)
        hi_arr = np.asarray(inner.hi, dtype=np.float64)
        n_terms = _reduced_count(lo_arr, expr.axis)
        lo = _widen_sum(np.sum(lo_arr, axis=expr.axis), lo_arr, n_terms, expr.axis, -1.0)
        hi = _widen_sum(np.sum(hi_arr, axis=expr.axis), hi_arr, n_terms, expr.axis, +1.0)
        lo = np.nextafter(lo, -np.inf)
        if np.all(lo_arr >= 0.0):
            lo = np.maximum(lo, 0.0)  # nonnegative terms: ``sqrt`` needs to see it
        return Interval(lo, np.nextafter(hi, np.inf))

    if isinstance(expr, SumOverExpression):
        fast = _sum_over_fast(expr, box)
        if fast is not None:
            return fast
        return _sum_over_generic(expr, model, box, cache)

    if isinstance(expr, MatMulExpression):
        return _eval_matmul(expr, model, box, cache)

    block = getattr(getattr(expr, "fn", None), "_discopt_implicit_block", None)
    if block is not None:
        # ``implicit(formulation="reduced")``: the forward solve returns NaN for a
        # root outside ``Y`` (`modeling.implicit.implicit_reduced`), so every value
        # the node takes is a root in ``Y``. The block's state enclosure over the
        # inputs' box holds every such root (certified or not); ``Y`` itself is the
        # fallback when an input is unbounded. Shape (m,).
        ulo = np.empty(len(expr.args))
        uhi = np.empty(len(expr.args))
        for j, arg in enumerate(expr.args):
            arg_iv = _eval(arg, model, box, cache)
            if np.asarray(arg_iv.lo).size != 1:
                return Interval(block.y_lo.copy(), block.y_hi.copy())
            ulo[j] = float(np.asarray(arg_iv.lo).reshape(()))
            uhi[j] = float(np.asarray(arg_iv.hi).reshape(()))
        if not (np.all(np.isfinite(ulo)) and np.all(np.isfinite(uhi))):
            return Interval(block.y_lo.copy(), block.y_hi.copy())
        st = block.enclose_state_cached(ulo, uhi)
        return Interval(st.lo.copy(), st.hi.copy())

    return _no_rule((), type(expr).__name__)


# ──────────────────────────────────────────────────────────────────────
# Per-element linear sums (#1712)
# ──────────────────────────────────────────────────────────────────────


def _same_factor(a: Expression, b: Expression) -> bool:
    """Whether ``a`` and ``b`` are one node, or two copies of a node over the same children.

    A pass that rebuilds a product copies ``M @ x`` once per factor. Only one level is
    compared: this runs on every product of every walk, and a miss only loses tightness.
    """
    if a is b:
        return True
    if isinstance(a, MatMulExpression) and isinstance(b, MatMulExpression):
        return a.left is b.left and a.right is b.right
    if isinstance(a, BinaryOp) and isinstance(b, BinaryOp):
        return a.op == b.op and a.left is b.left and a.right is b.right
    return False


def _sum_over_fast(expr: SumOverExpression, box: dict) -> Optional[Interval]:
    """The enclosure of ``expr`` without evaluating its terms, else ``None``.

    An empty sum is the constant 0; otherwise :func:`_scalar_affine_sum`.
    """
    if not expr.terms:
        return Interval(np.zeros(()), np.zeros(()))
    return _scalar_affine_sum(expr.terms, box)


def _sum_over_generic(
    expr: SumOverExpression, model: Optional[Model], box: dict, cache: dict
) -> Interval:
    """``Σ terms`` by :meth:`Interval.__add__`, folded left to right."""
    total = _eval(expr.terms[0], model, box, cache)
    for t in expr.terms[1:]:
        total = total + _eval(t, model, box, cache)
    return total


def _scalar_leaf_bounds(expr: Expression, box: dict, bases: dict) -> Optional[tuple[float, float]]:
    """``(lo, hi)`` of a scalar variable or ``var[idx]`` leaf, else ``None``.

    The values :func:`_variable_interval` / :func:`_indexed_interval` would wrap,
    read without building an :class:`Interval` per leaf. ``bases`` memoizes each
    variable's enclosure for the duration of one sum. ``None`` -- the generic walk
    decides -- also for an inverted pair, so that walk's ``Interval`` validation
    still raises on it exactly as before.
    """
    if isinstance(expr, IndexExpression):
        var = expr.base
        if not isinstance(var, Variable):
            return None
        index = expr.index
    elif isinstance(expr, Variable):
        if expr.shape != ():
            return None
        var, index = expr, None
    else:
        return None
    pair = bases.get(id(var))
    if pair is None:
        whole = _variable_interval(var, box)
        pair = (whole.lo, whole.hi)
        bases[id(var)] = pair
    if index is None:
        lo, hi = pair
    else:
        try:
            lo = pair[0][index]
            hi = pair[1][index]
        except (IndexError, TypeError):
            return None
    if np.ndim(lo) != 0 or np.ndim(hi) != 0:
        return None
    flo, fhi = float(lo), float(hi)
    if flo > fhi:
        return None
    return flo, fhi


def _scalar_coefficient(expr: Expression) -> Optional[float]:
    """The value of a 0-d ``Constant``/``Parameter``, else ``None``."""
    if not isinstance(expr, (Constant, Parameter)):
        return None
    v = np.asarray(expr.value, dtype=np.float64)
    return float(v) if v.ndim == 0 else None


def _scalar_affine_sum(terms: list, box: dict) -> Optional[Interval]:
    """Enclose ``Σ terms`` when every term is ``leaf`` or ``coef * leaf``; else ``None``.

    #1712: ``dm.sum(c[i, j] * x[i, j] for ...)`` -- the per-element idiom a Pyomo
    port writes -- is a ``SumOverExpression`` with one Python node per term, and
    the generic walk paid four ``Interval`` constructions per term (90k terms:
    ~6 s per call, twice per solve via the #1551 certificate guard).

    This is the generic walk's arithmetic, not an approximation of it, so the
    result is **bit-identical** (``test_interval_eval_affine_sum_fast_path``):

    * each product is :meth:`Interval.__mul__`, applied elementwise -- every step
      of it (corners, ``min``/``max``, the ``0 * ±inf`` NaN cleanup, the #957
      underflow test choosing between ``_round_*`` and ``_round_*_exact0``) is
      elementwise, so a vector of terms gets exactly what each term got alone;
    * the sum is :meth:`Interval.__add__` folded left to right, in the same order
      as the generic ``SumOverExpression`` branch, on Python floats (IEEE-754
      double, so ``+`` and :func:`math.nextafter` match numpy's exactly).

    Any term outside the pattern returns ``None`` and the caller walks generically.
    """
    n = len(terms)
    lo_t: list = [None] * n
    hi_t: list = [None] * n
    prod_pos: list[int] = []
    l_lo: list[float] = []
    l_hi: list[float] = []
    r_lo: list[float] = []
    r_hi: list[float] = []
    bases: dict = {}
    for k, t in enumerate(terms):
        leaf = _scalar_leaf_bounds(t, box, bases)
        if leaf is not None:
            lo_t[k], hi_t[k] = leaf
            continue
        if not (isinstance(t, BinaryOp) and t.op == "*"):
            return None
        # Keep the operand order of ``left * right``: ``__mul__``'s corners are
        # formed from (self, other), and although IEEE products commute, matching
        # the order keeps the equivalence argument trivially line-by-line.
        cl = _scalar_coefficient(t.left)
        if cl is not None:
            leaf = _scalar_leaf_bounds(t.right, box, bases)
            if leaf is None:
                return None
            ll, lh, (rl, rh) = cl, cl, leaf
        else:
            cr = _scalar_coefficient(t.right)
            if cr is None:
                return None
            leaf = _scalar_leaf_bounds(t.left, box, bases)
            if leaf is None:
                return None
            (ll, lh), rl, rh = leaf, cr, cr
        prod_pos.append(k)
        l_lo.append(ll)
        l_hi.append(lh)
        r_lo.append(rl)
        r_hi.append(rh)

    if prod_pos:
        p_lo, p_hi = _elementwise_interval_mul(
            np.asarray(l_lo), np.asarray(l_hi), np.asarray(r_lo), np.asarray(r_hi)
        )
        for k, a, b in zip(prod_pos, p_lo.tolist(), p_hi.tolist()):
            lo_t[k] = a
            hi_t[k] = b

    # ``Interval.__add__``: ``_round_down_exact0(lo + lo')``, ``_round_up_exact0(hi + hi')``.
    nxt = math.nextafter
    ninf, pinf = -math.inf, math.inf
    lo = lo_t[0]
    hi = hi_t[0]
    for a, b in zip(lo_t[1:], hi_t[1:]):
        s = lo + a
        lo = 0.0 if s == 0.0 else nxt(s, ninf)
        s = hi + b
        hi = 0.0 if s == 0.0 else nxt(s, pinf)
    return Interval(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))


def _elementwise_interval_mul(
    s_lo: np.ndarray, s_hi: np.ndarray, o_lo: np.ndarray, o_hi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """:meth:`Interval.__mul__` with each element treated as its own scalar interval.

    ``__mul__`` decides its NaN cleanup and its #957 rounding mode with ``any``
    over the whole array; for a 0-d interval that ``any`` is the element itself,
    so here both decisions are taken per element. Kept beside its one caller;
    see :func:`_scalar_affine_sum` for why it must stay line-for-line with
    ``Interval.__mul__``.
    """
    with np.errstate(invalid="ignore"):
        a = s_lo * o_lo
        b = s_lo * o_hi
        c = s_hi * o_lo
        d = s_hi * o_hi
        lo = np.minimum(np.minimum(a, b), np.minimum(c, d))
        hi = np.maximum(np.maximum(a, b), np.maximum(c, d))
        if bool(np.isnan(lo).any()) or bool(np.isnan(hi).any()):
            # A NaN corner can only be ``0 * ±inf``; ``nan_to_num`` is the identity
            # on every other corner, so cleaning all elements equals cleaning the
            # NaN ones.
            a = iv._nan_corner_to_zero(a)
            b = iv._nan_corner_to_zero(b)
            c = iv._nan_corner_to_zero(c)
            d = iv._nan_corner_to_zero(d)
            lo = np.minimum(np.minimum(a, b), np.minimum(c, d))
            hi = np.maximum(np.maximum(a, b), np.maximum(c, d))
    underflowed = (
        ((a == 0.0) & (s_lo != 0.0) & (o_lo != 0.0))
        | ((b == 0.0) & (s_lo != 0.0) & (o_hi != 0.0))
        | ((c == 0.0) & (s_hi != 0.0) & (o_lo != 0.0))
        | ((d == 0.0) & (s_hi != 0.0) & (o_hi != 0.0))
    )
    # Per element: ``exact0`` rounding iff an endpoint is zero and nothing
    # underflowed. Where no endpoint is zero the two roundings coincide.
    exact0 = ((lo == 0.0) | (hi == 0.0)) & ~underflowed
    out_lo = np.where(exact0, iv._round_down_exact0(lo), iv._round_down(lo))
    out_hi = np.where(exact0, iv._round_up_exact0(hi), iv._round_up(hi))
    return np.asarray(out_lo, dtype=np.float64), np.asarray(out_hi, dtype=np.float64)


# ──────────────────────────────────────────────────────────────────────
# Accumulation-error bound for reductions
# ──────────────────────────────────────────────────────────────────────


def _reduction_is_pairwise(terms: np.ndarray, axis: Union[int, tuple[int, ...], None]) -> bool:
    """Whether numpy sums this reduction **pairwise** rather than sequentially.

    numpy's pairwise summation is a property of the *inner loop*, not of
    ``np.sum``: it applies when the reduction walks contiguous memory. Reducing
    along a **slow** (strided) axis accumulates sequentially instead, and its
    error grows like ``n`` rather than ``log2(n)``
    (`numpy.sum notes <https://numpy.org/doc/stable/reference/generated/numpy.sum.html#notes>`_).

    Applying the pairwise bound to a sequential reduction is unsound in the
    narrow direction, and it was measured: a C-contiguous ``(10002, 2)`` array of
    ones with the first row ``1e16`` and the last ``-1e16`` has exact column sums
    of ``10000``, but ``sum(v, axis=0)`` returned ``[-67.89, 67.89]`` — an
    enclosure that excludes the truth — while the transposed fast-axis control
    enclosed it (#1158 review 4, blocking 2).

    Answers **False unless pairwise is provable**: over-widening is loose and
    sound, under-widening is not. A tuple axis reduces over several axes in an
    order numpy does not specify, so it takes the sequential bound too.
    """
    if terms.ndim == 0:
        return True
    if axis is None:
        # A full reduction walks one buffer, pairwise, when that buffer is
        # contiguous; a strided one gives no such guarantee.
        return bool(terms.flags.c_contiguous or terms.flags.f_contiguous)
    if not isinstance(axis, (int, np.integer)):
        return False
    a = int(axis) % terms.ndim
    return bool(terms.strides[a] == terms.itemsize)


def _accumulation_factor(n_terms: int, *, pairwise: bool) -> float:
    """Relative widening that bounds the float error of an ``n``-term reduction.

    A single ``np.nextafter`` per endpoint is the right convention for a *binary*
    operation, but a reduction over ``n`` terms accumulates far more than one ULP,
    so one step does not bound it. The forward error is bounded by
    ``gamma_k * sum |x_i|`` with ``u = eps/2`` the unit roundoff (Higham,
    *Accuracy and Stability of Numerical Algorithms*, §4.2), where ``k`` is
    ``log2(n)`` for **pairwise** summation and ``n - 1`` for **sequential**
    summation. Which one applies is :func:`_reduction_is_pairwise`'s business, and
    it is not a free choice — see there for the measured counterexample.
    ``_relax/convexity/eigenvalue.py`` already takes the rigorous route for its
    own accumulation, so the pattern is the repo's, not an invention.

    The factor returned is ``(log2(n) + 2) * eps`` pairwise and ``(n - 1) * eps``
    sequential — in ``u`` units, ``2*log2(n) + 4`` and ``2*(n - 1)``, each at
    least twice its bound. The headroom is deliberate and covers, on top of the
    summation itself:

    * the rounding of the summands, which for ``_eval_matmul`` are themselves
      *rounded products* of interval endpoints (``<= 0.5 * eps * sum |x_i|``);
    * the rounding of the multiplication by this factor.

    ``sum |x_i|`` is itself an ``n``-term reduction computed in floating point,
    so it can come back *below* the exact magnitude sum, and the widening term is
    only as sound as it is. Two things cover that. Its summands are
    **nonnegative**, so there is no cancellation and its relative error is at most
    ``gamma_n = n*u/(1 - n*u)`` — for any ``n`` this evaluator will ever see,
    ``n*u < 1e-9``, so ``fl(sum |x_i|) >= (1 - 1e-9) * sum |x_i|``, which the
    factor-of-two headroom above absorbs many times over. On top of that,
    :func:`_widen_sum` rounds the magnitude sum **up** by one ULP before scaling,
    so the final rounding is not left to the headroom at all. The caller still
    applies a final outward ``np.nextafter`` to absorb the rounding of the
    subtraction/addition of the widening term.

    Widening is always the SAFE direction: an enclosure may be loose and remain
    sound, but must never be narrow. ``n_terms <= 1`` is the identity reduction
    and gets no widening.
    """
    if n_terms <= 1:
        return 0.0
    eps = float(np.finfo(np.float64).eps)
    pairwise_k = math.log2(n_terms) + 2.0
    if pairwise:
        return pairwise_k * eps
    # ``max`` and not plain ``n - 1``: the two cross at n = 5, so for a handful of
    # terms the sequential bound is the SMALLER of the two, and taking it would
    # make this fix *narrow* strided enclosures relative to the code it replaces.
    # Both values are sound (each is at least twice its Higham bound), but a
    # soundness fix that tightens a bound anywhere is a bound-changing change
    # needing its own differential evidence (CLAUDE.md §5), and there is no reason
    # to buy that for <= 5 terms. With the max, the pairwise path is untouched and
    # the strided path only ever widens.
    return max(float(n_terms - 1), pairwise_k) * eps


def _widen_sum(
    total: np.ndarray,
    terms: np.ndarray,
    n_terms: int,
    axis: Union[int, tuple[int, ...], None],
    sign: float,
) -> np.ndarray:
    """Widen a reduced sum outward by its accumulation-error bound.

    ``sign`` is ``-1.0`` for a lower endpoint and ``+1.0`` for an upper one. A
    non-finite error term (any ``|x_i|`` infinite, or the sum overflowing) widens
    the endpoint all the way to the corresponding infinity rather than producing
    ``inf - inf = nan``, which would silently destroy the enclosure.

    ``axis`` mirrors ``np.sum``'s: ``_eval_matmul`` reduces a whole row and passes
    ``None``, while the ``SumExpression`` reduction passes its declared ``axis``
    (an int, a tuple of ints, or ``None`` for a full reduction). Both go through
    this one helper so the two reductions cannot drift apart (#1161).

    The error bound is sized for the reduction numpy will *actually* perform —
    pairwise along contiguous memory, sequential along a strided axis — because
    the pairwise bound does not hold for a sequential accumulation
    (:func:`_reduction_is_pairwise`). ``sum |x_i|`` is rounded **up** before being
    scaled — a magnitude sum rounded down would shrink the very term that makes
    the enclosure sound — and its own accumulation error is bounded by the
    factor's headroom, since its summands are nonnegative and so cannot cancel
    (see :func:`_accumulation_factor`).
    """
    factor = _accumulation_factor(n_terms, pairwise=_reduction_is_pairwise(terms, axis))
    if factor == 0.0:
        return total
    mag = np.sum(np.abs(terms), axis=axis)
    err = np.nextafter(factor * np.nextafter(mag, np.inf), np.inf)
    widened = total + sign * err
    return np.where(np.isfinite(err), widened, sign * np.inf)


def _unbounded(shape) -> Interval:
    return Interval(
        np.full(shape, -np.inf, dtype=np.float64),
        np.full(shape, np.inf, dtype=np.float64),
    )


def _eval_power(
    expr: BinaryOp,
    left: Interval,
    right: Interval,
    model: Optional[Model] = None,
    where_defined: bool = False,
) -> Interval:
    """Handle ``base ** exponent`` — constant exponent only for v1."""
    if not isinstance(expr.right, (Constant, Parameter)):
        # A variable exponent. ``b**e = exp(e * log(b))`` identically for
        # ``b > 0`` -- the identity the ranged-Parameter arm below already uses
        # -- and the composition is outward-rounded, so it encloses the exact
        # power (#2402). A base that may be ``<= 0`` is real only at integer
        # exponents, which this rule does not reason about: no rule.
        shape = _broadcast_shape(left.lo.shape, right.lo.shape)
        if not (_variable_exponent_enabled() or _NO_RULE_TRACE.get() is not None):
            return _no_rule(shape, "power with a variable exponent")
        if np.any(left.lo <= 0):
            return _no_rule(shape, "power with a variable exponent and a base not > 0")
        return iv.exp(right * iv.log(left))
    if isinstance(expr.right, Parameter) and not np.array_equal(right.lo, right.hi):
        # A Parameter ranged by the box (:func:`param_box_key`): the exponent is
        # the interval ``right``, not ``expr.right.value``. Reading the value
        # collapsed ``2**p`` over ``p in [0, 1]`` to the point ``2**p_bar``, so
        # the robust counterpart took a non-worst case for the whole box
        # (#1836). ``b**e = exp(e * log(b))`` encloses it for ``b > 0``.
        if np.any(left.lo <= 0):
            return _unbounded(_broadcast_shape(left.lo.shape, right.lo.shape))
        return iv.exp(right * iv.log(left))
    # The exponent is a point: a Constant, an unranged Parameter at its value,
    # or a ranged one whose box interval is degenerate.
    raw = np.asarray(right.lo if isinstance(expr.right, Parameter) else expr.right.value)
    if not np.all(np.isfinite(raw)):
        return _no_rule(_broadcast_shape(left.lo.shape, raw.shape), "power with no finite exponent")
    if raw.ndim == 0:
        return _eval_fixed_power(expr.left, left, float(raw), model, where_defined)
    # ``x ** [2, 0.5]``: each entry by its own exponent.
    lo = np.empty(_broadcast_shape(left.lo.shape, raw.shape))
    hi = np.empty_like(lo)
    for n in np.unique(raw):
        entry = _eval_fixed_power(expr.left, left, float(n), model, where_defined)
        np.copyto(lo, entry.lo, where=raw == n)
        np.copyto(hi, entry.hi, where=raw == n)
    return Interval(lo, hi)


def _eval_fixed_power(
    base: Expression, left: Interval, n: float, model: Optional[Model], where_defined: bool
) -> Interval:
    """``base ** n`` for one known ``n``, with ``base`` in ``left``."""
    n_int = int(n)
    # Exact only (#2191): ``x**2.0000001`` is not ``x**2``; a near-integer
    # exponent takes the fractional enclosure below.
    if n == float(n_int):
        if n_int < 0:
            # x**-k = 1 / x**k (a denominator holding 0 gives (-inf, inf)).
            return Interval.point(1.0) / left ** (-n_int)
        return left**n_int
    # Fractional: base must be nonneg; use exp(n log(x)).
    if n > 0 or where_defined:
        left = _held_to_domain(base, left, (0.0, np.inf), model, where_defined)
    if np.any(left.lo < 0):
        return _unbounded(left.lo.shape)
    return iv.exp(Interval.point(n) * iv.log(left))


def function_interval(name: str, args: list[Interval]) -> Optional[Interval]:
    """Enclosure of an **elementwise** function over its argument intervals, or
    ``None`` when ``name`` is not one of them (a reduction, a registered operator)."""
    if name == "max" and len(args) >= 2:
        lo = args[0].lo
        hi = args[0].hi
        for a in args[1:]:
            lo = np.maximum(lo, a.lo)
            hi = np.maximum(hi, a.hi)
        return Interval(lo, hi)
    if name == "min" and len(args) >= 2:
        lo = args[0].lo
        hi = args[0].hi
        for a in args[1:]:
            lo = np.minimum(lo, a.lo)
            hi = np.minimum(hi, a.hi)
        return Interval(lo, hi)

    if name == "centropy" and len(args) == 2:
        return iv.centropy(args[0], args[1])

    if name == "atan2" and len(args) == 2:
        # atan2 maps EVERY argument pair into (-pi, pi], so this enclosure is
        # unconditionally sound and needs no sign analysis of the arguments.
        #
        # It matters because the generic multi-argument arm below returns
        # [-inf, +inf], and an unbounded enclosure becomes an unbounded aux
        # floor in `uniform_relax._build_multivar` -- i.e. no finite dual bound
        # at all, so the solve cannot certify even a trivially bounded
        # objective. A raw `atan2` node only reaches here from `serialize.loads`
        # or the GAMS link on a cut-straddling box (`dm.atan2` rewrites into
        # `atan` instead and never builds one), but a finite [-pi, pi] is
        # strictly better than nothing for those.
        shape = np.broadcast_shapes(args[0].lo.shape, args[1].lo.shape)
        return Interval(np.full(shape, -np.pi), np.full(shape, np.pi))

    if len(args) != 1:
        return None
    arg = args[0]
    if name == "exp":
        return iv.exp(arg)
    if name == "log":
        return iv.log(arg)
    if name == "log2":
        return iv.log(arg) / Interval.point(float(np.log(2.0)))
    if name == "log10":
        return iv.log(arg) / Interval.point(float(np.log(10.0)))
    if name == "sqrt":
        return iv.sqrt(arg)
    if name == "abs":
        return iv.absolute(arg)
    if name == "sin":
        return iv.sin(arg)
    if name == "cos":
        return iv.cos(arg)
    if name == "tan":
        return iv.tan(arg)
    if name == "sinh":
        return iv.sinh(arg)
    if name == "cosh":
        return iv.cosh(arg)
    if name == "tanh":
        return iv.tanh(arg)
    # Monotone inverse-trig / inverse-hyperbolic / error / log1p atoms
    # (issue #136): each has a sound endpoint-image enclosure on its domain.
    if name == "atan":
        return iv.atan(arg)
    if name == "asin":
        return iv.asin(arg)
    if name == "acos":
        return iv.acos(arg)
    if name == "asinh":
        return iv.asinh(arg)
    if name == "acosh":
        return iv.acosh(arg)
    if name == "atanh":
        return iv.atanh(arg)
    if name == "erf":
        return iv.erf(arg)
    if name == "log1p":
        return iv.log1p(arg)
    if name == "expm1":
        return iv.expm1(arg)
    if name == "sigmoid":
        return iv.sigmoid(arg)
    if name == "softplus":
        return iv.softplus(arg)
    if name == "entropy":
        return iv.entropy(arg)
    if name == "sign":
        # ``sign`` is nondecreasing, so its image of ``[lo, hi]`` is contained in
        # ``[sign(lo), sign(hi)]``; the values are exact, so no rounding. A NaN
        # endpoint (an undefined argument) gives no enclosure.
        if np.any(np.isnan(arg.lo)) or np.any(np.isnan(arg.hi)):
            return _unbounded(arg.lo.shape)
        return Interval(np.sign(arg.lo).astype(np.float64), np.sign(arg.hi).astype(np.float64))
    return None


def _eval_function_call(
    expr: FunctionCall, model: Optional[Model], box: dict, cache: dict
) -> Interval:
    if not expr.args:
        return _no_rule((), f"function {expr.func_name!r} with no arguments")
    args = [_eval(a, model, box, cache) for a in expr.args]
    domain = _CLOSED_DOMAIN.get(expr.func_name)
    if domain is not None:
        args[0] = _held_to_domain(expr.args[0], args[0], domain, model, _WHERE_DEFINED in cache)

    known = function_interval(expr.func_name, args)
    if known is not None:
        return known

    if expr.func_name.startswith("specnorm:"):
        # #1903: the canonical spectral-norm node, one scalar argument per element.
        m_str, n_str = expr.func_name[len("specnorm:") :].split("x")
        shape2 = (int(m_str), int(n_str))
        lo_m = np.array([float(np.asarray(a.lo).reshape(())) for a in args]).reshape(shape2)
        hi_m = np.array([float(np.asarray(a.hi).reshape(())) for a in args]).reshape(shape2)
        return _matrix_norm_interval("norm2", Interval(lo_m, hi_m))

    if len(args) != 1:
        return _no_rule(
            _broadcast_shape(*(a.lo.shape for a in args)), f"function {expr.func_name!r}"
        )

    arg = args[0]
    name = expr.func_name
    if name.startswith("norm"):
        return _norm_interval(name, arg)
    if name == "prod":
        return _prod_interval(arg)
    # A registered domain operator (#1248 A). Its enclosure is, by definition,
    # the enclosure of its lowering — the expression the model actually carries —
    # so this is sound by construction and never looser than the term-by-term
    # bound the same box would give.
    reg = _registered_interval(name, expr, model, box, cache)
    if reg is not None:
        return reg
    # Unsupported atoms return an unbounded enclosure; the certificate
    # will refuse to prove convexity for expressions that hit this
    # path, preserving soundness.
    return _no_rule(arg.lo.shape, f"function {name!r}")


def _prod_interval(arg: Interval) -> Interval:
    """Sound SCALAR enclosure of ``prod(arg)`` (#1582).

    A one-argument ``prod`` is a full reduction -- ``jnp.prod`` over the flattened
    operand, the tape's ``*`` fold over elements -- so its enclosure is 0-d. It is
    the product of the per-element intervals, folded left in C order, each step
    widened one ULP outward (the binary-operation convention of ``_eval_matmul``).
    Before #1582 this fell through to the generic "unsupported" arm, which
    returned an unbounded enclosure of the ARGUMENT's shape: sound, but
    array-shaped, which the relaxation layer then rejected as an invariant
    violation, leaving every node of a ``dm.prod`` model without an LP bound.
    """
    lo_arr = np.ravel(np.asarray(arg.lo, dtype=np.float64))
    hi_arr = np.ravel(np.asarray(arg.hi, dtype=np.float64))
    if lo_arr.size == 0:
        return Interval.point(1.0)
    acc = Interval(lo_arr[0], hi_arr[0])
    for k in range(1, lo_arr.size):
        acc = acc * Interval(lo_arr[k], hi_arr[k])
        acc = Interval(np.nextafter(acc.lo, -np.inf), np.nextafter(acc.hi, np.inf))
    return acc


#: Relative outward pad on an SVD-computed singular value. LAPACK's SVD is
#: backward stable, so a computed sigma_1 is within a small multiple of
#: ``(m + n) * eps * sigma_1`` of the true one; 1e-10 covers that with room to
#: spare at any size the modeling layer builds, and is far below every tolerance
#: the solver compares bounds with.
_SVD_PAD = 1e-10


def _spectral_upper(c: np.ndarray, r: np.ndarray, mag: np.ndarray) -> float:
    """Sound upper bound on sigma_1 over the box ``|X - c| <= r`` (``|X| <= mag``).

    ``sigma_1(X) <= sigma_1(c) + sigma_1(X - c) <= sigma_1(c) + sigma_1(r)`` (triangle
    inequality, then monotonicity of sigma_1 in entrywise absolute value:
    ``u^T A v <= |u|^T |A| |v| <= |u|^T B |v|`` for ``|A| <= B``), and directly
    ``sigma_1(X) <= sigma_1(mag)``. The smaller, padded outward.
    """
    if not (np.all(np.isfinite(mag)) and np.all(np.isfinite(c)) and np.all(np.isfinite(r))):
        return float(np.inf)
    hi_a = float(np.linalg.norm(mag, 2))
    hi_b = float(np.linalg.norm(c, 2)) + float(np.linalg.norm(r, 2))
    return min(hi_a, hi_b) * (1.0 + _SVD_PAD) + 1e-300


def _matrix_norm_interval(name: str, arg: Interval) -> Interval:
    """Sound scalar enclosure of the induced matrix norm of a 2-D ``arg`` (#1903).

    ``|X_ij|`` lies in ``[a_lo, a_hi]`` (outward interval abs). Then:

    * ``norm1`` (largest absolute column sum) and ``norminf`` (row sum) are exact
      compositions of interval sums and a max of existing doubles;
    * the spectral norm satisfies ``sigma_1 >= |X_ij|`` and ``sigma_1 >=`` every row
      and column 2-norm (``sigma_1 = max_{|u|=|v|=1} u^T X v``), which bound it below,
      and :func:`_spectral_upper` above.
    """
    a = iv.absolute(arg)
    a_lo = np.asarray(a.lo, dtype=np.float64)
    a_hi = np.asarray(a.hi, dtype=np.float64)
    if name == "norminf" or name in ("norm1", "norm1.0"):
        axis = 1 if name == "norminf" else 0
        lines = a_lo.shape[1 - axis]
        sums = []
        for k in range(lines):
            take = (slice(None), k) if axis == 0 else (k, slice(None))
            acc = Interval(np.asarray(a_lo[take][0]), np.asarray(a_hi[take][0]))
            for lo_v, hi_v in zip(a_lo[take][1:], a_hi[take][1:]):
                acc = acc + Interval(np.asarray(lo_v), np.asarray(hi_v))
            sums.append(acc)
        return Interval(
            np.asarray(max(float(sm.lo) for sm in sums)),
            np.asarray(max(float(sm.hi) for sm in sums)),
        )
    lo_x = np.asarray(arg.lo, dtype=np.float64)
    hi_x = np.asarray(arg.hi, dtype=np.float64)
    c = 0.5 * (lo_x + hi_x)
    r = 0.5 * (hi_x - lo_x)
    upper = _spectral_upper(c, r, a_hi)
    # Row and column 2-norms of the entrywise lower magnitudes, rounded down.
    lines_lo = np.concatenate([np.sqrt((a_lo**2).sum(axis=1)), np.sqrt((a_lo**2).sum(axis=0))])
    lower = max(float(np.max(a_lo)), float(np.max(lines_lo)) * (1.0 - _SVD_PAD))
    if np.all(np.isfinite(c)) and np.all(np.isfinite(r)):
        # The centre's top singular pair gives sigma_1(X) >= u^T X v for every X;
        # its minimum over the box is a lower bound that is EXACT on a point box
        # (sigma_1(c)), which the certificate guard evaluates at the incumbent
        # (#1551). The row/column bounds above are not tight at a point.
        u_mat, _, vt = np.linalg.svd(c, full_matrices=False)
        coef = np.outer(u_mat[:, 0], vt[0])
        coef = coef * ((1.0 - _SVD_PAD) / (np.linalg.norm(u_mat[:, 0]) * np.linalg.norm(vt[0])))
        box_min = float(np.sum(np.minimum(coef * lo_x, coef * hi_x)))
        lower = max(lower, box_min - _SVD_PAD * float(np.sum(np.abs(coef) * a_hi)))
    lower = max(0.0, min(lower, upper))
    return Interval(np.asarray(lower), np.asarray(upper))


def _norm_interval(name: str, arg: Interval) -> Interval:
    """Sound SCALAR enclosure of ``norm{p}(arg)`` (#1493).

    A norm is a reduction, so its enclosure is 0-d whatever ``arg``'s shape.
    The generic arm below used to return an unbounded interval of ``arg``'s
    shape, i.e. an ARRAY enclosure for a scalar node, which the relaxation
    builder then failed on with ``TypeError``.

    For a 0-d or 1-D argument (the vector p-norm of the tape lowering) the
    enclosure is composed from outward-rounded interval operations on
    ``|arg_i|``: exact composition for ``p`` in {1, 2, inf}, and for any other
    ``p >= 1`` the norm of the ends, which it is monotone in, inside the
    norm-equivalence sandwich ``||x||_inf <= ||x||_p <= ||x||_1``. A 2-D
    argument is ``jnp.linalg.norm``'s induced MATRIX norm, which the entrywise
    bounds above do NOT enclose (``||I_3||_2 = 1`` while the entrywise 2-norm is
    ``sqrt(3)``); it gets :func:`_matrix_norm_interval` for ``p`` in {1, 2, inf}
    (#1903) and ``[0, +inf)`` -- true of every norm -- otherwise, as does
    anything of more dimensions.
    """
    lo_arr = np.asarray(arg.lo, dtype=np.float64)
    if (
        lo_arr.ndim == 2
        and lo_arr.size
        and name in ("norm1", "norm1.0", "norm", "norm2", "norm2.0", "norminf")
    ):
        return _matrix_norm_interval(name, arg)
    if lo_arr.ndim >= 2 or lo_arr.size == 0:
        return Interval(np.asarray(0.0), np.asarray(np.inf))
    suffix = name[len("norm") :]
    if suffix == "inf":
        p = np.inf
    elif suffix == "":
        p = 2.0
    else:
        try:
            p = float(suffix)
        except ValueError:
            return Interval(np.asarray(0.0), np.asarray(np.inf))
    a = iv.absolute(arg)
    a_lo = np.asarray(a.lo, dtype=np.float64).reshape(-1)
    a_hi = np.asarray(a.hi, dtype=np.float64).reshape(-1)
    parts = [Interval(np.asarray(lo), np.asarray(hi)) for lo, hi in zip(a_lo, a_hi)]
    if p == np.inf:
        # max selects existing doubles: exact, no rounding.
        return Interval(np.asarray(np.max(a_lo)), np.asarray(np.max(a_hi)))
    if p == 2.0:
        acc = parts[0] ** 2
        for part in parts[1:]:
            acc = acc + part**2
        return iv.sqrt(acc)
    one = parts[0]
    for part in parts[1:]:
        one = one + part
    if p == 1.0:
        return one
    if not (np.isfinite(p) and np.all(np.isfinite(a_hi))):
        # ||x||_inf <= ||x||_p <= ||x||_1 for every p >= 1.
        return Interval(np.asarray(np.max(a_lo)), np.asarray(one.hi))
    return Interval(
        np.maximum(_p_norm_at(a_lo, p).lo, np.max(a_lo)),
        np.minimum(_p_norm_at(a_hi, p).hi, one.hi),
    )


def _p_norm_at(a: np.ndarray, p: float) -> Interval:
    """Enclosure of ``||a||_p`` for one vector ``a >= 0``, scaled by its largest entry."""
    top = float(np.max(a))
    if top == 0.0:
        return Interval.point(np.asarray(0.0))
    scale, order = Interval.point(np.asarray(top)), Interval.point(np.asarray(p))
    acc = Interval.point(np.asarray(1.0))  # the largest entry itself
    for v in np.delete(a, int(np.argmax(a))):
        if v > 0.0:
            ratio = Interval.point(np.asarray(v)) / scale
            acc = acc + (ratio ** int(p) if p == int(p) else iv.exp(order * iv.log(ratio)))
    return scale * iv.exp(iv.log(acc) / order)


def _registered_interval(name, expr, model, box, cache):
    """Enclosure of a registered atom, via its lowering, or ``None``.

    Reached for a ``FunctionCall`` that ``canonical_expr`` reconstructed from a
    named atom node: the reconstruction carries the name but not the tag, so the
    lowering is rebuilt from the registry on the reconstructed argument.
    """
    from discopt.operators import get_registered

    fn = get_registered(name)
    if fn is None or len(expr.args) != 1:
        return None
    # #1520: kept as a sound fallback. ``interval_expr`` is the user's registered
    # lowering (``discopt.operators``), i.e. user code with no documented failure
    # mode; when it raises, the caller keeps the unbounded enclosure, which contains
    # every value and so can never tighten a bound or prove a curvature. Only the
    # user call is guarded: our own enclosure of the lowering declines by value.
    try:
        lowered = fn.interval_expr(expr.args[0])
    except Exception as exc:  # noqa: BLE001 - user-supplied lowering; see above
        from discopt._relax._fallback import warn_fallback_once

        warn_fallback_once(
            f"registered operator {name!r} interval lowering",
            exc,
            "its enclosure stays unbounded (no tightening, no curvature claim)",
        )
        return None
    return evaluate_interval(lowered, model, box, cache)


def _eval_matmul(
    expr: MatMulExpression, model: Optional[Model], box: dict, cache: dict
) -> Interval:
    """Interval matrix–vector or matrix–matrix product.

    ``discopt`` uses ``MatMulExpression`` primarily for constant-matrix
    times variable-vector; the handling below covers that case plus
    the symmetric one.
    """
    left = _matmul_operand(_eval(expr.left, model, box, cache), expr.left)
    right = _matmul_operand(_eval(expr.right, model, box, cache), expr.right)

    # For a matmul of interval matrices A (m × k) by B (k × n) the
    # enclosure is formed from the interval dot products. We express
    # the dot product as the sum of element-wise interval products,
    # which the :class:`Interval` operators already propagate soundly.
    A_lo, A_hi = np.asarray(left.lo), np.asarray(left.hi)
    B_lo, B_hi = np.asarray(right.lo), np.asarray(right.hi)
    if A_lo.ndim == 2 and B_lo.ndim == 1:
        # (m, k) @ (k,) → (m,)
        m, k = A_lo.shape
        lo = np.zeros(m, dtype=np.float64)
        hi = np.zeros(m, dtype=np.float64)
        for i in range(m):
            row_lo = A_lo[i]
            row_hi = A_hi[i]
            prods_lo = np.minimum(
                np.minimum(row_lo * B_lo, row_lo * B_hi),
                np.minimum(row_hi * B_lo, row_hi * B_hi),
            )
            prods_hi = np.maximum(
                np.maximum(row_lo * B_lo, row_lo * B_hi),
                np.maximum(row_hi * B_lo, row_hi * B_hi),
            )
            # Outward rounding by the ACCUMULATION error, not by one ULP: the
            # dot product adds ``k`` terms, each itself a rounded product of
            # interval endpoints, so a single ``nextafter`` per endpoint does
            # not bound the error (#1161). Measured before this change against
            # an exact ``fractions.Fraction`` reference (400 random ``(1, k) @
            # (k,)`` products, ``k in [4, 400)``): the one-ULP form returned an
            # enclosure that did NOT contain the true dot product on 166 of 400
            # trials, worst shortfall 8.5e-07. This evaluator is on the solve
            # path (nonlinear bound tightening, uniform/OA relaxation, the
            # g-convex injection, the interval-AD Hessian propagator), where a
            # too-narrow enclosure becomes an FBBT tightening that cuts the
            # optimum out of the box.
            lo[i] = _widen_sum(prods_lo.sum(), prods_lo, k, None, -1.0)
            hi[i] = _widen_sum(prods_hi.sum(), prods_hi, k, None, +1.0)
        return Interval(np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf))
    out_shape = _matmul_shape(A_lo.shape, B_lo.shape)
    if 1 <= A_lo.ndim <= 2 and 1 <= B_lo.ndim <= 2 and _matmul_enclosure_enabled():
        # #1842: every other 1-D / 2-D product -- ``(k,) @ (k, n)``,
        # ``(m, k) @ (k, n)``, ``(k,) @ (k,)``. With the flag opted out these are
        # unbounded (in the product's shape, below); by default a constant
        # ``sum(M @ M)`` gets a finite enclosure, so the #1842 repro's dual bound
        # leaves the variable box and certifies. Each output entry is the same
        # interval dot product as the branch above, widened by the same
        # accumulation bound, so the enclosure is sound by the same argument; the
        # branch above is left as it was.
        a_lo2 = A_lo.reshape(1, -1) if A_lo.ndim == 1 else A_lo
        a_hi2 = A_hi.reshape(1, -1) if A_hi.ndim == 1 else A_hi
        b_lo2 = B_lo.reshape(-1, 1) if B_lo.ndim == 1 else B_lo
        b_hi2 = B_hi.reshape(-1, 1) if B_hi.ndim == 1 else B_hi
        m, k = a_lo2.shape
        n = b_lo2.shape[1]
        lo = np.zeros((m, n), dtype=np.float64)
        hi = np.zeros((m, n), dtype=np.float64)
        for i in range(m):
            for j in range(n):
                a_l, a_h = a_lo2[i], a_hi2[i]
                b_l, b_h = b_lo2[:, j], b_hi2[:, j]
                corners = (a_l * b_l, a_l * b_h, a_h * b_l, a_h * b_h)
                prods_lo = np.minimum(np.minimum(corners[0], corners[1]), np.minimum(*corners[2:]))
                prods_hi = np.maximum(np.maximum(corners[0], corners[1]), np.maximum(*corners[2:]))
                lo[i, j] = _widen_sum(prods_lo.sum(), prods_lo, k, None, -1.0)
                hi[i, j] = _widen_sum(prods_hi.sum(), prods_hi, k, None, +1.0)
        return Interval(
            np.nextafter(lo, -np.inf).reshape(out_shape),
            np.nextafter(hi, np.inf).reshape(out_shape),
        )
    # Everything else is unbounded, as it always was, but in the PRODUCT's shape
    # (#1842). The old fallback used ``A.shape[:-1]``, which is the product's
    # shape only for ``(m, k) @ (k,)``: for ``(k,) @ (k, n)`` it was 0-d, and
    # ``(c @ M)[0]`` raised ``IndexError: array is 0-dimensional`` in the root
    # relaxation build. Unbounded in either shape is the same enclosure, so this
    # part is bound-neutral and is not behind the flag.
    return _no_rule(out_shape, "matrix product of this form")


def _variable_exponent_enabled() -> bool:
    """``DISCOPT_INTERVAL_VARIABLE_EXPONENT`` -- enclose ``b**e`` with a variable
    exponent ``e`` as ``exp(e * log(b))`` for ``b > 0`` on the solve path (#2402).

    Bound-changing: such a power was ``(-inf, inf)``. The #1551 guard's
    measurement (:func:`evaluate_interval_traced`) uses the rule whatever this
    flag says -- the guard only withdraws, so a sound, tighter enclosure there can
    only make it measure where it used to skip.

    **Graduated (default ON, 2026-12-02).** Sound: 20,000 samples against a
    60-digit ``decimal`` reference, 0 violations. §5 panel over 60 synthetic
    variable-exponent models, ON vs OFF: cert-clean (0 bounds above the oracle,
    incumbents verified) and net-positive (certified 20 -> 60, 0 lost; nodes on
    both-certified 46 -> 46). On the 74 in-repo ``.nl`` models it fires 0 times
    (constant-base ``b**e`` is canonicalized to ``exp`` upstream, #1256) and
    changes nothing. ``=0`` restores ``(-inf, inf)`` on the solve path. Row in
    ``docs/dev/flag-retirement-audit.md``.
    """
    return _env_flag("DISCOPT_INTERVAL_VARIABLE_EXPONENT", default=True)


def _matmul_enclosure_enabled() -> bool:
    """``DISCOPT_MATMUL_INTERVAL_ENCLOSURE`` -- finite enclosures for the general
    1-D / 2-D matmul (#1842). Default ON; ``=0`` is the opt-out to the unbounded
    enclosure.

    Bound-changing: forms that were ``(-inf, inf)`` (``c @ x`` with an ndarray
    ``c``, ``x @ x``, ``x @ Q @ x``, ``X @ Y``, ...) become finite. Sound --
    sampled and corner-checked against an exact ``math.fsum`` reference with 0
    violations. Graduated 2026-10-21 by the CLAUDE.md §5 panel
    (``discopt_benchmarks/scripts/issue1842_matmul_enclosure_panel.py``): 60
    ``@`` models, 430 checks, 0 violations against brute-force / closed-form
    oracles; 4 certificates gained (the #1842 class), 0 lost; nodes on
    both-certified 3586 -> 3560; and on the 66 in-repo ``.nl`` models the
    enclosure never fires (``docs/dev/flag-retirement-audit.md``).
    """
    return _env_flag("DISCOPT_MATMUL_INTERVAL_ENCLOSURE", default=True)


def _matmul_operand(enc: Interval, node: Expression) -> Interval:
    """*enc* broadcast to *node*'s static shape when *enc* came back 0-d.

    A fallback elsewhere in this evaluator (an unrecognised node type, for one)
    may return a 0-d unbounded enclosure for a shaped operand; ``np.matmul``
    rejects a 0-d operand, so the product shape could not be formed (#1842). A
    0-d enclosure holds for every entry, so broadcasting it is the same enclosure.
    """
    if enc.lo.ndim != 0:
        return enc
    try:
        shape = node.shape
    except AttributeError:  # no statically known shape: _matmul_shape copes
        return enc
    if not shape:
        return enc
    return Interval(np.broadcast_to(enc.lo, shape), np.broadcast_to(enc.hi, shape))


def _matmul_shape(a: tuple, b: tuple) -> tuple:
    """Shape of ``A @ B`` under numpy's rules (``ValueError`` if incompatible).

    A 0-d operand, whose shape :func:`_matmul_operand` could not recover, keeps
    the pre-#1842 rule ``A.shape[:-1]`` rather than raising: ``np.matmul``
    rejects a scalar, and the enclosure there is unbounded regardless.
    """
    if len(a) == 0 or len(b) == 0:
        return tuple(a[:-1])
    return tuple(np.matmul(np.zeros(a), np.zeros(b)).shape)


def _broadcast_shape(*shapes: tuple) -> tuple:
    """Shape of an element-wise result over operands of *shapes* (#1842)."""
    return tuple(np.broadcast_shapes(*shapes))


__all__ = ["evaluate_interval"]
