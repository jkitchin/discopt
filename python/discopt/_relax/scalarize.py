"""Symbolic scalarization of array-valued expressions (issue #981).

Why this module exists
----------------------

A :class:`~discopt.modeling.core.Constraint` body may be *array-valued*: ``A @ x
== b`` on a 3-vector is ONE ``Constraint`` object standing for three scalar
rows, and ``(-k) * X[:, 1:]`` is one expression node standing for a whole matrix
of scalar products. The modeling layer, the NLP evaluator (one row per flat
element — see :mod:`discopt.validation.feasibility`) and the Rust IR all handle
that. The *relaxation* engine did not:
:func:`~discopt._relax.uniform_relax.build_uniform_relaxation`
emitted one LP row per ``Constraint`` object and its interval walk assumed every
node enclosed to a scalar. On any model with an array-valued nonlinear body the
build raised ``TypeError: only 0-dimensional arrays can be converted to Python
scalars`` deep inside ``_Builder.bounds``, the caller degraded to no relaxation
at all, and the dual bound collapsed to the trivial objective floor — ``0.0`` for
a sum of squares (measured on ``docs/notebooks/tutorial_dae.ipynb``: relative gap
100 %, so *no* time limit could ever certify).

That is a bound-quality defect, not a soundness one — dropping relaxation rows
only enlarges the feasible set — but it silently disabled global optimality for
every vectorized model: DAE collocation, the ``nn`` layer formulations, and any
user model written in numpy style. Scalarizing at the *expression* level is the
class fix: the product ``(-k) * X[:, 1:]`` becomes ``len(X[:, 1:])`` genuine
scalar bilinear atoms that McCormick can envelope, and the term classifier sees
them as partition candidates so spatial branching can close the gap.

Contract
--------

:func:`scalar_elements` returns the row-major list of scalar
:class:`~discopt.modeling.core.Expression` objects that an array-valued
expression stands for, or ``None`` when static scalarization is not possible
(unknown shape, an opaque :class:`~discopt.modeling.core.CustomCall`, an exotic
index, a >2-D matmul, …). ``None`` means "caller keeps its previous behaviour";
it never means "assume scalar". Callers must treat ``None`` as unknown, never as
an empty row set — dropping rows silently would weaken a bound with no record.

The rewrite is *value-preserving by construction*: every element is built from
the same operator nodes with numpy's own broadcasting index arithmetic, so
``scalar_elements(e)[flat_i]`` evaluates to ``np.ravel(e)[flat_i]`` at every
point. ``test_scalarize.py`` asserts exactly that numerically against the NLP
evaluator on each supported node type.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, cast

import numpy as np

from discopt._flat_index import slots_picked
from discopt.modeling.core import (
    _ELEMENTWISE_FUNCS,
    BinaryOp,
    Constant,
    Expression,
    FunctionCall,
    IndexExpression,
    MatMulExpression,
    Parameter,
    SumExpression,
    SumOverExpression,
    UnaryOp,
    Variable,
    _index_result_shape,
    _known_shape,
)

logger = logging.getLogger(__name__)

#: Sentinel for "no memoized shape on this node" (``None`` is a real answer).
_MISS = object()

__all__ = [
    "has_array_operation",
    "indexed_scalar",
    "scalar_elements",
    "scalar_leaf_value",
    "scalar_matmul_contraction",
    "static_shape",
    "sum_result_shape",
    "sum_is_full_reduction",
    "written_out",
    "MAX_SCALAR_ELEMENTS",
]

#: Refuse to expand a single expression into more scalar elements than this.
#: A relaxation row per element is the point of the exercise, but an accidental
#: 10^7-element broadcast would exhaust memory building expression objects. Above
#: the cap :func:`scalar_elements` returns ``None`` (caller keeps its old path)
#: and logs at WARNING — never a silent truncation, which would drop rows and
#: weaken the bound with no record.
MAX_SCALAR_ELEMENTS = 200_000

#: Element-wise binary operators. ``@`` is handled separately (contraction).
_ELEMENTWISE_BINOPS = frozenset({"+", "-", "*", "/", "**"})


class _Unscalarizable(Exception):
    """Internal: this node cannot be expanded element-wise."""


def static_shape(expr: Expression) -> Optional[tuple[int, ...]]:
    """Static numpy shape of ``expr``, or ``None`` when it is not known.

    Deliberately *not* a call to :func:`discopt.modeling.core._known_shape`, which
    caches ``None`` on any node built over a matmul or a reduction and therefore
    reports "unknown" for the whole tree above it. ``A @ x - k * y`` is exactly
    that shape: its ``BinaryOp`` cached ``None`` at construction because matmul's
    shape is not part of the M8 guard. This function recomputes bottom-up, adding
    the cases this module resolves exactly — ``@`` over 1-D/2-D operands and a
    full reduction (scalar) — so a composite over them keeps a concrete shape.

    Memoized on the node (``_scalarize_shape``): the walk is called once per
    element of every expansion, and a shared subtree would otherwise be re-walked
    combinatorially.
    """
    cached = getattr(expr, "_scalarize_shape", _MISS)
    if cached is not _MISS:
        return cast(Optional[tuple[int, ...]], cached)
    # Memoize the children bottom-up with an explicit stack first, so the
    # recursive ``_static_shape_uncached`` below only ever reads memos one level
    # down. A long left-deep chain (an ``.nl`` objective of ~10^4 summed terms:
    # autocorr_bern*, sporttournament*, hadamard_6) otherwise recursed once per
    # term and raised ``RecursionError`` (#2421).
    _memoize_children(expr)
    shape = _static_shape_uncached(expr)
    try:
        expr._scalarize_shape = shape  # type: ignore[attr-defined]
    except AttributeError:
        # A ``__slots__`` node cannot carry the memo. Correctness is unaffected;
        # only the walk is slower. Narrow on purpose — any other failure escapes.
        pass
    return shape


def _shape_children(expr: Expression) -> tuple[Expression, ...]:
    """The operands :func:`_static_shape_uncached` reads ``static_shape`` of."""
    if isinstance(expr, IndexExpression):
        return (expr.base,)
    if isinstance(expr, (UnaryOp, SumExpression)):
        return (expr.operand,)
    if isinstance(expr, BinaryOp):
        return (expr.left, expr.right) if expr.op in _ELEMENTWISE_BINOPS else ()
    if isinstance(expr, MatMulExpression):
        return (expr.left, expr.right)
    if isinstance(expr, FunctionCall):
        return tuple(expr.args)
    if isinstance(expr, SumOverExpression):
        return tuple(expr.terms)
    return ()


def _memoize_children(root: Expression) -> None:
    """Post-order, non-recursive: memoize :func:`static_shape` on every
    unmemoized descendant of ``root`` (not ``root`` itself)."""
    stack: list[tuple[Expression, bool]] = [(c, False) for c in _shape_children(root)]
    while stack:
        node, expanded = stack.pop()
        if getattr(node, "_scalarize_shape", _MISS) is not _MISS:
            continue
        if expanded:
            shape = _static_shape_uncached(node)
            try:
                node._scalarize_shape = shape  # type: ignore[attr-defined]
            except AttributeError:
                pass  # ``__slots__`` node: see ``static_shape``
            continue
        stack.append((node, True))
        stack.extend((c, False) for c in _shape_children(node))


def scalar_leaf_value(expr: Constant | Parameter) -> Optional[float]:
    """A ``Constant``/``Parameter`` leaf's value as one float, or ``None`` if not scalar.

    The leaf rule every one-row linear extractor needs (issue #1825). Those walkers
    return ``(coeffs, offset)`` for a *single* scalar row, and used to read a leaf
    as ``float(np.sum(value))``. On an array-valued leaf that sum is a different
    constraint: ``x >= np.array([5., 1.])`` is the two rows ``x >= 5`` and
    ``x >= 1``, and the sum made it the one row ``x >= 6``, which excludes the
    optimum ``x = 5``. mbigm computed its M over that too-small region and OBBT
    tightened ``x >= 6`` -- both certified a wrong optimum.

    ``None`` (any leaf with more than one element) makes the extractor decline the
    whole row, which is always sound: the row is left out of the LP, so the LP
    region only grows, and a big-M falls back to interval arithmetic. A
    size-1 array (``np.array([2.])``) broadcasts to one row and is accepted.

    Because every variable leaf those walkers accept is a single scalar slot, a
    body whose leaves all pass this test is itself a scalar, so this one rule
    rejects every array-valued body built from element-wise operators.
    """
    value = np.asarray(expr.value, dtype=np.float64)
    if value.size != 1:
        return None
    return float(value.reshape(()))


def sum_result_shape(expr: SumExpression) -> Optional[tuple[int, ...]]:
    """Static shape of what a ``SumExpression`` node *evaluates to*, or ``None``.

    ``axis=None`` is a full reduction: the node is a scalar whatever the operand
    is, so nothing about the operand needs to be known. An ``axis=k`` reduction
    leaves the operand's other axes standing, so the node is **array-valued** and
    stands for one row per surviving element — ``dm.sum(A, axis=1)`` on a
    ``(2, 3)`` variable is two independent row sums, not one sum of six terms
    (issue #1160).

    ``None`` means "not known", never "scalar": callers must treat it the way
    :func:`scalar_elements` treats it, as "keep your conservative path".
    """
    if expr.axis is None:
        return ()
    operand_shape = static_shape(expr.operand)
    if operand_shape is None:
        return None
    nd = len(operand_shape)
    axes = expr.axis if isinstance(expr.axis, tuple) else (expr.axis,)
    reduced: set[int] = set()
    for a in axes:
        if not isinstance(a, (int, np.integer)):
            return None
        a = int(a)
        if not -nd <= a < nd:
            # numpy would raise here; this module does not guess what the
            # evaluator would have done with an out-of-range axis.
            return None
        if a % nd in reduced:
            # Likewise for a repeated axis (``axis=(0, 0)``): numpy refuses it,
            # so there is no shape to report. Folding the duplicate away and
            # returning the single-reduction shape would hand every caller a
            # shape the evaluator never produces.
            return None
        reduced.add(a % nd)
    # ``axis=()`` reduces nothing, so ``reduced`` is empty and the comprehension
    # below returns the operand's shape unchanged -- which is exactly what
    # ``np.sum(a, axis=())`` evaluates to. `_nl_expr_compiler._sum_along` agrees.
    return tuple(d for i, d in enumerate(operand_shape) if i not in reduced)


def sum_is_full_reduction(expr: SumExpression) -> bool:
    """True only when this ``SumExpression`` node provably evaluates to a scalar.

    The predicate every structural walker needs before it descends into
    ``.operand`` and folds the operand's elements together with one uniform
    scale. That fold is exactly right for a full reduction and *wrong* for an
    axis reduction, where the elements belong to different rows: collapsing
    ``dm.sum(A, axis=1) <= 2`` into ``dm.sum(A) <= 2`` deletes the per-row caps
    and certifies an optimum the real model does not have (issue #1160).

    False on an unknown shape, deliberately — the caller then abstains and the
    body routes to an extractor that fans an array-valued body out into one row
    per element (the tape/autodiff rungs), which is slower and correct.
    """
    return sum_result_shape(expr) == ()


def _static_shape_uncached(expr: Expression) -> Optional[tuple[int, ...]]:
    if isinstance(expr, Constant):
        return tuple(int(d) for d in expr.value.shape)

    if isinstance(expr, (Variable, Parameter)):
        return _known_shape(expr)

    if isinstance(expr, IndexExpression):
        base_shape = static_shape(expr.base)
        if base_shape is None:
            return None
        return _index_result_shape(base_shape, expr.index)

    if isinstance(expr, UnaryOp):
        return static_shape(expr.operand)

    if isinstance(expr, BinaryOp):
        if expr.op not in _ELEMENTWISE_BINOPS:
            return None
        return _broadcast(static_shape(expr.left), static_shape(expr.right))

    if isinstance(expr, FunctionCall):
        if expr.func_name.startswith("norm") and len(expr.args) == 1:
            # ``dm.norm`` is a reduction: scalar whatever its argument's shape (#1493).
            return ()
        if expr.func_name == "prod" and len(expr.args) == 1:
            # A one-argument ``prod`` is a full reduction: scalar (#1582).
            return ()
        if expr.func_name not in _ELEMENTWISE_FUNCS:
            return None
        shape: Optional[tuple[int, ...]] = ()
        for arg in expr.args:
            shape = _broadcast(shape, static_shape(arg))
            if shape is None:
                return None
        return shape

    if isinstance(expr, MatMulExpression):
        return _matmul_shape(static_shape(expr.left), static_shape(expr.right))

    if isinstance(expr, SumExpression):
        # A full reduction is scalar; an axis reduction keeps the operand's other
        # axes. One definition of that, shared with the ``sum_is_full_reduction``
        # guard the relaxation-side walkers use (#1160), so the two can never
        # disagree about what a ``SumExpression`` node stands for.
        return sum_result_shape(expr)

    if isinstance(expr, SumOverExpression):
        # ``dm.sum([x, y])`` is ``x + y``: the terms broadcast.
        total: Optional[tuple[int, ...]] = () if expr.terms else None
        for term in expr.terms:
            total = _broadcast(total, static_shape(term))
            if total is None:
                return None
        return total

    return _known_shape(expr)


def _broadcast(
    ls: Optional[tuple[int, ...]], rs: Optional[tuple[int, ...]]
) -> Optional[tuple[int, ...]]:
    """numpy broadcast of two shapes; ``None`` if either is unknown or they clash."""
    if ls is None or rs is None:
        return None
    if ls == rs or rs == ():
        return ls
    if ls == ():
        return rs
    try:
        return tuple(int(d) for d in np.broadcast_shapes(ls, rs))
    except ValueError:
        return None


def scalar_matmul_contraction(
    expr: MatMulExpression, poll: Optional[Callable[[], None]] = None
) -> Optional[Expression]:
    """Explicit contraction ``sum_k left[k] * right[k]`` of a *scalar-valued* ``@``.

    :func:`scalar_elements` returns a scalar expression unchanged (identity), so
    a scalar-shaped matmul such as ``c @ x`` (1-D @ 1-D) comes back as the same
    opaque :class:`MatMulExpression` node. A structural walker that understands
    only scalar operators needs the contraction spelled out; this is it, built by
    the same value-preserving :func:`_elem_matmul` the array case uses (#1502:
    the objective ``c @ x`` of a trivial integer MILP reached the relaxation as
    one opaque atom with an unbounded aux column, so AMP never produced a dual
    bound).

    ``None`` when the node is not provably scalar-valued or cannot be expanded —
    the caller keeps its conservative path, never "assume scalar".

    ``poll`` is called before each ``k`` and raises to stop: ``x @ Q @ x`` with a dense
    ``Q`` of 1,000 rows is 3 s of building nodes.
    """
    if static_shape(expr) != ():
        return None
    left_shape = static_shape(expr.left)
    inner = int(left_shape[-1]) if left_shape else 0
    if inner > MAX_SCALAR_ELEMENTS:
        logger.warning(
            "scalarize: refusing to expand a %d-term contraction (cap %d); "
            "caller keeps its unexpanded path",
            inner,
            MAX_SCALAR_ELEMENTS,
        )
        return None
    # A scalar result means both operands are 1-D (``_matmul_shape``). Emitted as
    # one flat ``SumOverExpression`` rather than ``_elem_matmul``'s left-nested
    # ``+`` chain, so a long contraction does not become a recursion-depth hazard
    # for the recursive walkers that consume it.
    terms: list[Expression] = []
    try:
        for k in range(inner):
            if poll is not None:
                poll()
            terms.append(BinaryOp("*", _elem(expr.left, (k,)), _elem(expr.right, (k,))))
    except _Unscalarizable as exc:
        logger.debug("scalarize: %s", exc)
        return None
    if not terms:  # an empty contraction is exactly zero
        return Constant(0.0)
    if len(terms) == 1:
        return terms[0]
    return SumOverExpression(terms)


def scalar_elements(expr: Expression) -> Optional[list[Expression]]:
    """Row-major scalar expansion of ``expr``, or ``None`` if not possible.

    A scalar expression returns ``[expr]`` unchanged (identity, not a copy), so
    callers can route every expression through this function without paying for
    the common case.
    """
    shape = static_shape(expr)
    if shape is None:
        return None
    if shape == ():
        return [expr]
    n = int(np.prod(shape)) if shape else 1
    if n > MAX_SCALAR_ELEMENTS:
        logger.warning(
            "scalarize: refusing to expand a %s expression into %d scalar elements "
            "(cap %d); caller keeps its unexpanded path",
            shape,
            n,
            MAX_SCALAR_ELEMENTS,
        )
        return None
    try:
        return [_elem(expr, idx) for idx in np.ndindex(*shape)]
    except _Unscalarizable as exc:
        logger.debug("scalarize: %s", exc)
        return None


def indexed_scalar(expr: IndexExpression) -> Optional[Expression]:
    """The scalar that ``expr`` picks out of a composite array, or ``None``.

    ``(2 * a + b)[1]`` is ``2 * a[1] + b[1]``. ``None`` when ``expr`` is not one
    element or its base cannot be expanded.
    """
    shape, base_shape = static_shape(expr), static_shape(expr.base)
    if shape is None or int(np.prod(shape)) != 1 or not base_shape:
        return None
    try:
        flat = int(slots_picked(expr.index, base_shape).ravel()[0])
        return _elem(expr.base, tuple(int(i) for i in np.unravel_index(flat, base_shape)))
    except (_Unscalarizable, IndexError, TypeError, ValueError) as exc:
        logger.debug("scalarize: %s", exc)
        return None


def expand_array_node(expr: Expression, limit: int) -> Optional[tuple[Expression, int]]:
    """``(equal scalar expression, nodes built)`` for a one-element array operation.

    ``expr`` is a reduction, a matrix product or an element of a composite array; the
    result has that operation written out (``dm.sum(x[i, :])`` is ``x[i, 0] + x[i, 1] +
    ...``). Scalar operands are kept as they are, so an array operation below one of them
    is left for a further call. ``None`` when it cannot be expanded or would build more
    than ``limit`` nodes.
    """
    shape = static_shape(expr)
    if shape is None or int(np.prod(shape)) != 1:
        return None
    if isinstance(expr, IndexExpression) and isinstance(expr.base, (Variable, Parameter)):
        return None  # already an element of a leaf: expanding gives it back
    try:
        cost = _expansion_cost(expr, top=True)
        if cost > limit:
            return None
        if isinstance(expr, IndexExpression):
            out = indexed_scalar(expr)
            return None if out is None else (out, cost)
        if shape:
            return _elem(expr, (0,) * len(shape)), cost
        if isinstance(expr, SumExpression):
            return _elem_sum(expr, ()), cost
        if isinstance(expr, MatMulExpression):
            return _elem_matmul(expr, ()), cost
    except (_Unscalarizable, RecursionError) as exc:
        logger.debug("scalarize: %s", exc)
    return None


def written_out(expr: Expression, limit: int = MAX_SCALAR_ELEMENTS) -> Expression:
    """A scalar ``expr`` without sums over arrays, matrix products and elements of
    composite arrays: ``y + dm.sum(x**2)`` is ``y + (x[0]**2 + x[1]**2)``.

    ``expr`` itself when it has none. One that :func:`expand_array_node` declines, or that
    would take the nodes built past ``limit``, stays.
    """
    if not has_array_operation(expr):
        return expr
    left = limit
    memo: dict[int, tuple[Expression, Expression]] = {}

    def walk(e: Expression) -> Expression:
        nonlocal left
        hit = memo.get(id(e))
        if hit is not None:
            return hit[1]
        out = e
        if isinstance(e, _ARRAY_OPERATIONS):
            step = expand_array_node(e, left)
            if step is not None:
                left -= step[1]
                out = walk(step[0])
        elif isinstance(e, BinaryOp):
            sides = walk(e.left), walk(e.right)
            if sides[0] is not e.left or sides[1] is not e.right:
                out = BinaryOp(e.op, *sides)
        elif isinstance(e, UnaryOp):
            operand = walk(e.operand)
            if operand is not e.operand:
                out = UnaryOp(e.op, operand)
        elif isinstance(e, FunctionCall):
            args = [walk(a) for a in e.args]
            if any(a is not b for a, b in zip(args, e.args)):
                out = FunctionCall(e.func_name, *args)
        elif isinstance(e, SumOverExpression):
            terms = [walk(t) for t in e.terms]
            if any(a is not b for a, b in zip(terms, e.terms)):
                out = SumOverExpression(terms)
        memo[id(e)] = (e, out)
        return out

    return walk(expr)


_ARRAY_OPERATIONS = (SumExpression, MatMulExpression, IndexExpression)


def has_array_operation(expr: Expression) -> bool:
    """Whether ``expr`` holds an operation that :func:`written_out` writes out."""
    stack, seen = [expr], set()
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, _ARRAY_OPERATIONS) and not (
            isinstance(e, IndexExpression) and isinstance(e.base, (Variable, Parameter))
        ):
            return True
        stack.extend(_shape_children(e))
    return False


def _expansion_cost(expr: Expression, top: bool = False) -> int:
    """An upper bound on the nodes :func:`_elem` builds for one element of ``expr``."""
    shape = static_shape(expr)
    if shape is None:
        raise _Unscalarizable(f"unknown static shape for {type(expr).__name__}")
    if shape == () and not top:
        return 1  # kept as it is
    if isinstance(expr, SumExpression):
        inner, outer = static_shape(expr.operand) or (), int(np.prod(shape))
        terms = int(np.prod(inner)) // max(outer, 1)
        return 1 + terms * _expansion_cost(expr.operand)
    if isinstance(expr, MatMulExpression):
        contracted = (static_shape(expr.left) or (0,))[-1]
        return 1 + contracted * (_expansion_cost(expr.left) + _expansion_cost(expr.right) + 2)
    return 1 + sum(_expansion_cost(c) for c in _shape_children(expr))


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #
def _matmul_shape(
    ls: Optional[tuple[int, ...]], rs: Optional[tuple[int, ...]]
) -> Optional[tuple[int, ...]]:
    """numpy ``@`` result shape for 1-D/2-D operands, else ``None``."""
    if ls is None or rs is None:
        return None
    if not (1 <= len(ls) <= 2 and 1 <= len(rs) <= 2):
        return None  # stacked/batched matmul — not handled
    if ls[-1] != rs[0]:
        return None  # inner dimensions disagree; let the evaluator report it
    if len(ls) == 1 and len(rs) == 1:
        return ()
    if len(ls) == 2 and len(rs) == 1:
        return (ls[0],)
    if len(ls) == 1 and len(rs) == 2:
        return (rs[1],)
    return (ls[0], rs[1])


def _broadcast_index(idx: tuple[int, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    """Map a result index onto an operand of ``shape`` under numpy broadcasting.

    Right-aligned; a length-1 operand axis is stretched, so it always reads 0.
    """
    if shape == ():
        return ()
    offset = len(idx) - len(shape)
    return tuple(0 if shape[a] == 1 else idx[offset + a] for a in range(len(shape)))


def _index_key(shape: tuple[int, ...], idx: tuple[int, ...]):
    """The ``[]`` key that selects element ``idx`` of a leaf of ``shape``."""
    return int(idx[0]) if len(shape) == 1 else tuple(int(i) for i in idx)


def _elem(expr: Expression, idx: tuple[int, ...]) -> Expression:
    """Scalar expression for element ``idx`` of ``expr``.

    ``idx`` is indexed against ``expr``'s own shape (already broadcast-resolved by
    the caller). Raises :class:`_Unscalarizable` for any node this module cannot
    expand — never returns an approximation.
    """
    shape = static_shape(expr)
    if shape is None:
        raise _Unscalarizable(f"unknown static shape for {type(expr).__name__}")
    if shape == ():
        return expr  # scalar operand broadcast against a shaped sibling

    if isinstance(expr, Constant):
        return Constant(float(expr.value[idx]))

    if isinstance(expr, (Variable, Parameter)):
        return cast(Expression, expr[_index_key(shape, idx)])

    if isinstance(expr, IndexExpression):
        base_shape = static_shape(expr.base)
        if base_shape is None or base_shape == ():
            raise _Unscalarizable("indexed base has no shaped static form")
        # Resolve the (possibly sliced / fancy) index with numpy itself rather
        # than re-deriving its semantics: walk the base's flat positions through
        # the same key the evaluator applies, then read off which base element
        # this result element came from.
        try:
            base_flat = int(slots_picked(expr.index, base_shape)[idx])
        except (IndexError, TypeError, ValueError) as exc:
            # #1520: narrowed to numpy's documented indexing failures (an index it
            # cannot resolve statically); anything else is a defect.
            raise _Unscalarizable(f"unresolvable index {expr.index!r}: {exc}") from exc
        return _elem(expr.base, tuple(int(i) for i in np.unravel_index(base_flat, base_shape)))

    if isinstance(expr, UnaryOp):
        return UnaryOp(expr.op, _elem_broadcast(expr.operand, idx))

    if isinstance(expr, BinaryOp):
        if expr.op not in _ELEMENTWISE_BINOPS:
            raise _Unscalarizable(f"binary op {expr.op!r} is not element-wise")
        return BinaryOp(
            expr.op,
            _elem_broadcast(expr.left, idx),
            _elem_broadcast(expr.right, idx),
        )

    if isinstance(expr, FunctionCall):
        if expr.func_name not in _ELEMENTWISE_FUNCS:
            raise _Unscalarizable(f"function {expr.func_name!r} is not element-wise")
        return FunctionCall(expr.func_name, *[_elem_broadcast(a, idx) for a in expr.args])

    if isinstance(expr, MatMulExpression):
        return _elem_matmul(expr, idx)

    if isinstance(expr, SumExpression):
        return _elem_sum(expr, idx)

    if isinstance(expr, SumOverExpression):
        return SumOverExpression([_elem_broadcast(t, idx) for t in expr.terms])

    raise _Unscalarizable(f"cannot scalarize {type(expr).__name__}")


def _reduced_axes(expr: SumExpression, nd: int) -> Optional[tuple[int, ...]]:
    """Which operand axes a ``SumExpression`` folds, normalized and sorted.

    ``None`` on anything :func:`sum_result_shape` also refuses (a non-integer, an
    out-of-range or a repeated axis), so the two agree on what a node means --
    the disagreement :func:`sum_is_full_reduction` exists to prevent.
    """
    if expr.axis is None:
        return tuple(range(nd))
    axes = expr.axis if isinstance(expr.axis, tuple) else (expr.axis,)
    out: set[int] = set()
    for a in axes:
        if not isinstance(a, (int, np.integer)):
            return None
        a = int(a)
        if not -nd <= a < nd:
            return None
        if a % nd in out:
            return None
        out.add(a % nd)
    return tuple(sorted(out))


def _elem_sum(expr: SumExpression, idx: tuple[int, ...]) -> Expression:
    """Scalar element ``idx`` of a reduction: the sum over the folded axes.

    ``idx`` indexes the *result*, so it names one value per surviving axis. The
    element is the sum of the operand over every position that agrees with ``idx``
    on those axes -- i.e. re-insert each reduced axis and range over it.

    Without this, ``dm.sum(W.T * prev, axis=1)`` -- the affine row every
    :mod:`discopt.ml` layer emits, and the natural numpy spelling generally --
    reached the relaxation compiler as one **opaque array-valued atom**. Its
    interval enclosure was array-shaped, so the McCormick LP build raised
    ``TypeError: only 0-dimensional arrays can be converted to Python scalars``,
    the node returned ``status="error"``, and the model got no LP relaxation at
    all (#1364). Expanding it into genuine scalar affine terms is what the rest
    of this module already does for products and matmuls.
    """
    operand_shape = static_shape(expr.operand)
    if operand_shape is None:
        raise _Unscalarizable("sum operand has no static shape")
    nd = len(operand_shape)
    if nd == 0:
        # A reduction over a scalar is that scalar.
        return _elem_broadcast(expr.operand, idx)
    reduced = _reduced_axes(expr, nd)
    if reduced is None:
        raise _Unscalarizable(f"unresolvable sum axis {expr.axis!r}")
    if not reduced:
        # ``axis=()`` folds nothing: element-wise identity, as numpy has it.
        return _elem_broadcast(expr.operand, idx)

    surviving = [i for i in range(nd) if i not in reduced]
    if len(idx) != len(surviving):
        raise _Unscalarizable(
            f"index {idx!r} does not match the {len(surviving)} surviving axis/axes"
        )

    lengths = [operand_shape[a] for a in reduced]
    n_terms = int(np.prod(lengths)) if lengths else 1
    if n_terms > MAX_SCALAR_ELEMENTS:
        raise _Unscalarizable(f"reduction over {n_terms} elements exceeds the expansion cap")

    terms: list[Expression] = []
    for combo in np.ndindex(*lengths):
        full = [0] * nd
        for axis, value in zip(reduced, combo):
            full[axis] = int(value)
        for axis, value in zip(surviving, idx):
            full[axis] = int(value)
        terms.append(_elem(expr.operand, tuple(full)))
    if len(terms) == 1:
        return terms[0]
    return SumOverExpression(terms)


def _elem_broadcast(operand: Expression, idx: tuple[int, ...]) -> Expression:
    """``_elem`` of ``operand`` at the broadcast-resolved position of ``idx``."""
    shape = static_shape(operand)
    if shape is None:
        raise _Unscalarizable(f"unknown static shape for {type(operand).__name__}")
    if shape == ():
        return operand
    return _elem(operand, _broadcast_index(idx, shape))


def _elem_matmul(expr: MatMulExpression, idx: tuple[int, ...]) -> Expression:
    """Element ``idx`` of ``left @ right`` as an explicit contraction sum."""
    ls = static_shape(expr.left)
    rs = static_shape(expr.right)
    if ls is None or rs is None:
        raise _Unscalarizable("matmul operand shape unknown")
    inner = ls[-1]

    def left_at(k: int) -> Expression:
        pos = (k,) if len(ls) == 1 else (int(idx[0]), k)
        return _elem(expr.left, pos)

    def right_at(k: int) -> Expression:
        pos: tuple[int, ...]
        if len(rs) == 1:
            pos = (k,)
        else:
            # Column index is the LAST result axis; for (1-D @ 2-D) the result has
            # a single axis which IS the column.
            pos = (k, int(idx[-1]))
        return _elem(expr.right, pos)

    level: list[Expression] = [BinaryOp("*", left_at(k), right_at(k)) for k in range(int(inner))]
    if not level:  # inner dimension 0 — an empty contraction is exactly zero
        return Constant(0.0)
    # Added in pairs, the terms in their order. As a chain, a row of ``A @ x`` with 1,000
    # columns was 1,000 deep, and the recursive walkers ended in ``RecursionError``: the
    # room they are given is measured on the model, where the row is one node.
    while len(level) > 1:
        pairs: list[Expression] = [BinaryOp("+", a, b) for a, b in zip(level[::2], level[1::2])]
        level = pairs + level[2 * len(pairs) :]
    return level[0]
