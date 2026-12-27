"""Exact, or rigorously enclosed, evaluation of constraint rows (#2773).

Every finite float is a rational number, so a constraint body built only from
constants, variables, ``+ - * /``, ``neg``, ``abs`` and integer powers has an exact
value at a float point, and an exact enclosure of its range over a box with finite
float bounds. Two questions that floating-point arithmetic can only answer up to a
noise allowance get exact answers here:

* :func:`exact_row_residual` -- the residual of a row at a point. There is no
  rounding noise in it, so a row the verifier would accept only because of its
  cancellation-noise allowance (``feasibility.CANCELLATION_RTOL``) is judged on
  what it actually is.
* :func:`assignment_proven_infeasible` -- whether some row excludes every point of
  the box with the integer columns fixed at a point's rounding. Interval
  arithmetic over-encloses a range (``x - x`` is not 0), never under-encloses it.
  The enclosure must miss the row's feasible side by more than the verifier's own
  allowance plus the float rounding of the row (:func:`verifier_allowance_bound`),
  not merely by more than zero: a decimal coefficient is a float, so a row the
  modeller wrote as feasible can be exactly infeasible by its representation
  error, and a proof must not drop a point ``verify_point`` accepts.

A row of an array-valued body is evaluated element by element, so a reduction
(``sum``, ``prod``, ``@``, a vector norm) is covered too. An elementwise function
(:data:`_FUNCS`: ``exp``, ``sqrt``, ``sin``, ...) has no exact rational value; it is
enclosed with the outward-rounded library of :mod:`discopt._relax.convexity.interval`
on the exact argument, so the row's value is an interval a few ulps of that term
wide instead of a point. Every verdict below is taken on the end of the interval
that favours the point, so it stays a proof.

Anything else -- an opaque callable, a matrix norm, an unbounded column, division by
an interval holding zero, a function whose argument may leave its domain, a row past
:data:`MAX_NODES` nodes -- answers ``None`` / ``False``, and the caller keeps its
floating-point judgement.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from typing import Optional

import numpy as np

#: Node budget per body; a larger body is not evaluated exactly.
MAX_NODES = 4096
#: Largest integer exponent expanded exactly.
MAX_POW = 64
#: The least positive double: no argument of a function is nearer to the end of its domain.
_LEAST = math.ulp(0.0)
#: How far inside a branch of ``tan`` it is enclosed, relative to the pole: twice what
#: :func:`discopt._relax.convexity.interval.tan` keeps.
POLE_MARGIN = 8 * sys.float_info.epsilon

_Interval = tuple[Fraction, Fraction]


class RowSource:
    """Where a rewritten row came from: ``x = z + shift`` was substituted into ``body``.

    A pass that changes coordinates (:mod:`discopt.modeling._recentre`) folds the
    shift into the row's constants, ``a (z + c) + b -> a z + fl(a c + b)``. The fold
    rounds, and the folded constant no longer shows how large its terms were: the row
    ``exp(a x + b) <= r`` at ``a c ~ 2.6e9`` moved by 1.6e-10 while :func:`rounding_bound`
    read 9e-15 off the folded body, so an exact judgement of the twin refused a point
    the declared model accepts. A row carrying a source is therefore judged as the
    ORIGINAL row at ``z + shift``, in rational arithmetic: nothing is folded.

    ``inner`` is the rewritten body the record belongs to. A pass that replaces the
    body again leaves a record for a different row, which :func:`_resolve` ignores.
    ``model``'s flat columns are the twin's leading ones, in order.

    The record refers to the declared model, so pickling a twin pickles that model too
    (about 1.8 times the size). ``deepcopy`` keeps the reference instead.
    """

    __slots__ = ("model", "body", "shift", "inner")

    def __init__(self, model, body, shift, inner) -> None:
        self.model = model
        self.body = body
        self.shift = np.asarray(shift, dtype=np.float64)
        self.inner = inner

    def __deepcopy__(self, memo) -> "RowSource":
        # A copy of the twin refers to the same declared model, not to a copy of it.
        import copy

        return RowSource(self.model, self.body, self.shift, copy.deepcopy(self.inner, memo))


class BuilderRowSources:
    """The :class:`RowSource` of every row in a twin's ``add_linear_constraints`` blocks.

    ``blocks`` are the twin's blocks when it was built, row for row those of
    ``model``. If either model's blocks were replaced since, the record no longer
    describes the rows, and gives none.
    """

    def __init__(self, model, shift, blocks) -> None:
        self.model = model
        self.shift = np.asarray(shift, dtype=np.float64)
        self.blocks = tuple(blocks)
        self.origin_blocks = tuple(model._builder_linear_blocks)

    def __deepcopy__(self, memo) -> "BuilderRowSources":
        return self  # the copied blocks are other objects, so the copy gets no records

    def declared_rows(self, blocks) -> Optional[list]:
        """The declared model's rows in the order of ``blocks``, or ``None``."""
        for now, then in (
            (blocks, self.blocks),
            (self.model._builder_linear_blocks, self.origin_blocks),
        ):
            if len(now) != len(then) or any(a is not b for a, b in zip(now, then)):
                return None
        rows: list = self.model._builder_linear_constraints(lazy=True)
        return rows


def _resolve(model, con) -> tuple:
    """``(model, body, shift)`` to evaluate ``con`` on: its :class:`RowSource` when it
    has one for its current body, else the constraint itself and no shift."""
    body = getattr(con, "body", None)
    src = getattr(con, "_row_source", None)
    if src is not None and src.inner is body:
        return src.model, src.body, src.shift
    return model, body, None


class _NotExact(Exception):
    """The body has a node this module does not evaluate exactly."""


def _axes_of(node, ndim: int) -> tuple[int, ...]:
    from discopt.modeling.core import sum_axes

    try:
        return sum_axes(node.axis, ndim)
    except (TypeError, ValueError):
        raise _NotExact from None


def _frac(v: float) -> Fraction:
    if not math.isfinite(v):
        raise _NotExact
    return Fraction(v)


def _mul(a: _Interval, b: _Interval) -> _Interval:
    if a[0] == a[1] and b[0] == b[1]:
        p = a[0] * b[0]
        return p, p
    ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return min(ps), max(ps)


def _pow(a: _Interval, n: int) -> _Interval:
    lo, hi = a
    if n == 0:
        return Fraction(1), Fraction(1)
    if n < 0:
        if lo <= 0 <= hi:
            raise _NotExact
        r = _pow(a, -n)
        return 1 / r[1], 1 / r[0]
    if n % 2 == 1 or lo >= 0:
        return lo**n, hi**n
    if hi <= 0:
        return hi**n, lo**n
    return Fraction(0), max(lo**n, hi**n)


class _Data:
    """The decimal numbers (:func:`_is_decimal`) under a node of a row at a point: a number,
    or operands, each with the slope of the node in it."""

    __slots__ = ("number", "parts", "column")

    def __init__(self, number: Optional[Fraction], parts=(), column=None) -> None:
        self.number = number
        self.parts = parts
        #: ``(k, down, up)``: how far column ``k`` may be from the number that stands for it.
        self.column = column


def _under(*parts) -> Optional[_Data]:
    """The numbers under a node with operands ``(data, slope)``, ``None`` for none."""
    some = tuple(p for p in parts if p[0] is not None and p[1] != 0)
    return _Data(None, some) if some else None


def _decimal_share(root: Optional[_Data], rhs: float, falls: bool) -> tuple[Fraction, Fraction]:
    """How far the row ``root - rhs`` moves, over :data:`UNIT_ROUNDOFF` and to first order,
    when every decimal number in it is off by a rounding, and how far it ``falls`` (or
    rises) by the numbers that no float stands for (``_Data.column``).

    A number is off by the same wherever it stands. ``C*x - C*y`` is 0 at ``x == y`` for the
    ``C`` that ``100000000000000.1`` is short for, as it is for the nearest one to it, so a
    miss of 0.4 there is not its rounding."""
    slopes: dict = {}
    columns: dict = {}

    def add(number: Fraction, slope: Fraction) -> None:
        key = abs(number)
        slopes[key] = slopes.get(key, Fraction(0)) + slope * number  # over its size

    if _is_decimal(rhs):
        add(Fraction(rhs), Fraction(-1))
    if root is not None:
        # Every node once, after all that read it.
        order: list[_Data] = []
        seen: set[int] = set()
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((p, False) for p, _ in node.parts)
        weight = {id(root): Fraction(1)}
        for node in reversed(order):
            w = weight[id(node)]
            if node.number is not None:
                add(node.number, w)
            if node.column is not None:
                k, down, up = node.column
                columns[k] = (columns.get(k, (Fraction(0),))[0] + w, down, up)
            for part, slope in node.parts:
                weight[id(part)] = weight.get(id(part), Fraction(0)) + w * slope
    share = sum((abs(v) for v in slopes.values()), Fraction(0))
    moved = (abs(w) * (down if (w > 0) == falls else up) for w, down, up in columns.values())
    return share, sum(moved, Fraction(0))


class _Node:
    """One evaluated node: its exact enclosure, its rounding-error data, and
    (when asked) an enclosure of its partial derivative in every column it reads.

    ``err`` and ``mag`` bound the difference between a float evaluation of the
    node and its exact value, ``|fl - exact| <= err * UNIT_ROUNDOFF * mag`` to
    first order (see :func:`_float_error_margin`).
    """

    __slots__ = ("iv", "err", "mag", "grad", "data", "singular", "rigid", "still")

    def __init__(
        self, iv: _Interval, err: int, mag: Fraction, grad, data: Optional[_Data] = None
    ) -> None:
        self.iv = iv
        self.err = err
        self.mag = mag
        self.grad = grad
        #: The decimal numbers under a node at a point (:func:`_decimal_share`).
        self.data = data
        #: Set on a row's root: some partial derivative may not exist in the box.
        self.singular = False
        #: Set on a row's root: it is at a point, every column an integer or fixed, and no
        #: function is called. No column makes up for a rounding then.
        self.rigid = False
        #: Set on a row's root: it is ``rigid``, with every integer column at an integer.
        self.still = False


#: ``2^-53``, the unit roundoff of IEEE double precision.
UNIT_ROUNDOFF = Fraction(1, 2**53)


def _is_decimal(v: float) -> bool:
    """Whether ``v`` is the nearest number to another one, as 0.1 is, by its many
    digits. A whole number or a short fraction, as 0.375, is what it says."""
    # The odd part of a short fraction's numerator has at most 33 of the 53 bits.
    n = abs(v.as_integer_ratio()[0])
    return not v.is_integer() and (n // (n & -n)).bit_length() > 33


def _is_written(v: float) -> bool:
    """Whether someone wrote ``v``: a decimal of at most twelve digits. Of the numbers that
    come out of a computation, as ``1e6 / 3``, about one in ten thousand looks like one."""
    digits = repr(v).split("e")[0].lstrip("-").replace(".", "").lstrip("0")
    return _is_decimal(v) and len(digits) <= 12


def data_columns(x: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Which columns' values at ``x`` are decimal numbers of the model and not free: the
    column is fixed, or by a bound that someone wrote. ``_enclose`` has the same rule."""
    from discopt.validation.feasibility import FEASIBLE_DISTANCE_TOL

    x = np.array(x, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        decimal = np.isfinite(x) & (x != np.floor(x)) & (x.view(np.int64) & (2**20 - 1) != 0)
    data = np.asarray(decimal & (lb == ub))
    for ends in (lb, ub):
        with np.errstate(invalid="ignore"):
            near = np.flatnonzero(decimal & ~data & (np.abs(x - ends) <= FEASIBLE_DISTANCE_TOL))
        data[near] = [_is_written(e) for e in ends[near].tolist()]
    return data


def _absmax(a: _Interval) -> Fraction:
    return max(abs(a[0]), abs(a[1]))


def _absmin(a: _Interval) -> Fraction:
    if a[0] <= 0 <= a[1]:
        return Fraction(0)
    return min(abs(a[0]), abs(a[1]))


def _gmul(a, b):
    """:func:`_mul` for partial derivatives, whose ends may be infinite. ``0 * inf``
    is 0: the infinite end stands for arbitrarily large FINITE derivatives, and a
    point where the derivative does not exist is flagged by ``_Node.singular``."""
    ps = [Fraction(0) if p == 0 or q == 0 else p * q for p in a for q in b]
    return min(ps), max(ps)


def _add_grads(ga, gb, sign: int = 1):
    if ga is None:
        return None
    out = dict(ga)
    for k, v in gb.items():
        if sign < 0:
            v = (-v[1], -v[0])
        if k in out:
            o = out[k]
            out[k] = (o[0] + v[0], o[1] + v[1])
        else:
            out[k] = v
    return out


def _scale_grads(g, f):
    if g is None:
        return None
    return {k: _gmul(v, f) for k, v in g.items()}


def _hull_grads(gs):
    """Partials of a ``max``/``min``: any argument may be the active one."""
    if any(g is None for g in gs):
        return None
    zero = (Fraction(0), Fraction(0))
    out = {}
    for k in {k for g in gs for k in g}:
        vs = [g.get(k, zero) for g in gs]
        out[k] = (min(v[0] for v in vs), max(v[1] for v in vs))
    return out


#: Operations charged for one library function call in the rounding model: the
#: evaluators' libms are within a few ulps (``interval.ATOM_ULPS``), and one unit
#: here is half an ulp.
FUNC_OPS = 16


def _funcs():
    """``{name: (enclosure, enclosure of the derivative)}`` on :class:`Interval`."""
    from discopt._relax.convexity import interval as iv

    pt = iv.Interval.point
    one = pt(1.0)
    # float(np.log(c)) is within an ulp of ln(c); the quotient is widened past it.
    ln2, ln10 = (iv.log(pt(c)) for c in (2.0, 10.0))
    # 2/sqrt(pi) = 1.1283791670955125738..., enclosed by the neighbouring doubles.
    two_sqrt_pi = iv.Interval.from_bounds(1.1283791670955123, 1.1283791670955128)

    def sech2(u):
        c = iv.cosh(u)
        return one / (c * c)

    def logistic_slope(u):
        return iv.sigmoid(u) * iv.sigmoid(-u)

    return {
        "exp": (iv.exp, iv.exp),
        "expm1": (iv.expm1, iv.exp),
        "log": (iv.log, lambda u: one / u),
        "log2": (lambda u: iv.log(u) / ln2, lambda u: one / (u * ln2)),
        "log10": (lambda u: iv.log(u) / ln10, lambda u: one / (u * ln10)),
        "log1p": (iv.log1p, lambda u: one / (one + u)),
        "sqrt": (iv.sqrt, lambda u: one / (pt(2.0) * iv.sqrt(u))),
        "sin": (iv.sin, iv.cos),
        "cos": (iv.cos, lambda u: -iv.sin(u)),
        "tan": (iv.tan, lambda u: one + iv.tan(u) ** 2),
        "sinh": (iv.sinh, iv.cosh),
        "cosh": (iv.cosh, iv.sinh),
        "tanh": (iv.tanh, sech2),
        "asin": (iv.asin, lambda u: one / iv.sqrt(one - u**2)),
        "acos": (iv.acos, lambda u: -(one / iv.sqrt(one - u**2))),
        "atan": (iv.atan, lambda u: one / (one + u**2)),
        "asinh": (iv.asinh, lambda u: one / iv.sqrt(one + u**2)),
        "acosh": (iv.acosh, lambda u: one / iv.sqrt(u**2 - one)),
        "atanh": (iv.atanh, lambda u: one / (one - u**2)),
        "erf": (iv.erf, lambda u: two_sqrt_pi * iv.exp(-(u**2))),
        "sigmoid": (iv.sigmoid, logistic_slope),
        "softplus": (iv.softplus, iv.sigmoid),
        "entropy": (iv.entropy, lambda u: iv.log(u) + one),
    }


_FUNC_TABLE: dict = {}

#: Functions built from the node operations rather than from the table.
_COMPOSED_FUNCS = frozenset({"abs", "max", "min", "prod", "norm", "norm1", "norm2"})


def _func_table() -> dict:
    if not _FUNC_TABLE:  # built on first use: the interval library is a lazy import
        _FUNC_TABLE.update(_funcs())
    return _FUNC_TABLE


def _float_outward(a: _Interval) -> tuple[float, float]:
    lo, hi = float(a[0]), float(a[1])
    if Fraction(lo) > a[0]:
        lo = math.nextafter(lo, -math.inf)
    if Fraction(hi) < a[1]:
        hi = math.nextafter(hi, math.inf)
    return lo, hi


def _index_positions(shape, index) -> np.ndarray:
    """Flat positions (C order) that ``index`` selects from an array of ``shape``."""
    try:
        return np.asarray(np.arange(math.prod(shape)).reshape(shape)[index])
    except (IndexError, TypeError, ValueError) as exc:
        raise _NotExact from exc


def _shape_of(e) -> tuple[int, ...]:
    """The numpy shape of an expression; :class:`_NotExact` when it has none here."""
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        IndexExpression,
        MatMulExpression,
        Parameter,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        _known_shape,
    )

    known = _known_shape(e)
    if known is not None:
        return tuple(known)
    try:
        if isinstance(e, (Constant, Parameter)):
            return tuple(np.shape(e.value))
        if isinstance(e, BinaryOp):
            return tuple(np.broadcast_shapes(_shape_of(e.left), _shape_of(e.right)))
        if isinstance(e, UnaryOp):
            return _shape_of(e.operand)
        if isinstance(e, IndexExpression):
            return tuple(_index_positions(_shape_of(e.base), e.index).shape)
        if isinstance(e, SumOverExpression):
            return tuple(np.broadcast_shapes(*(_shape_of(t) for t in e.terms)))
        if isinstance(e, SumExpression):
            s = _shape_of(e.operand)
            axes = _axes_of(e, len(s))
            return tuple(d for a, d in enumerate(s) if a not in axes)
        if isinstance(e, MatMulExpression):
            a, b = _shape_of(e.left), _shape_of(e.right)
            if not (1 <= len(a) <= 2 and 1 <= len(b) <= 2) or a[-1] != b[0]:
                raise _NotExact
            return a[:-1] + b[1:]
        if isinstance(e, FunctionCall):
            if e.func_name in ("prod", "norm", "norm1", "norm2"):
                return ()
            if e.func_name in _COMPOSED_FUNCS or e.func_name in _func_table():
                return tuple(np.broadcast_shapes(*(_shape_of(a) for a in e.args)))
    except ValueError as exc:  # shapes that do not broadcast
        raise _NotExact from exc
    raise _NotExact


def row_count(body) -> Optional[int]:
    """How many scalar rows ``body`` holds, or ``None`` when its shape is unknown."""
    try:
        return math.prod(_shape_of(body))
    except (_NotExact, RecursionError):
        return None


def _enclose(
    model, body, lo, hi, with_grad: bool, row: int = 0, shift=None, defined: bool = False, at=None
) -> Optional[_Node]:
    """The :class:`_Node` of element ``row`` (C order) of ``body`` over the flat box
    ``[lo, hi]`` (``+ shift``, exactly, when given: see :class:`RowSource`), or
    ``None`` when it is not evaluated here (see the module note). With ``defined``, over
    the points of the box where the body has a value, and with no error bound; with ``at``
    too, a point of the box, over those on its side of every pole."""
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.function_domains import CLOSED_DOMAINS
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        IndexExpression,
        MatMulExpression,
        Parameter,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
        VarType,
    )
    from discopt.validation.domains import _INFINITE_END
    from discopt.validation.feasibility import FEASIBLE_DISTANCE_TOL

    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    budget = [MAX_NODES]
    one = (Fraction(1), Fraction(1))
    minus_one = (Fraction(-1), Fraction(-1))
    singular = [False]
    moves = [False]
    off = [False]

    at_point = bool(np.array_equal(lo, hi))

    def decimal(value: float) -> Optional[_Data]:
        """``value`` as data, which is only asked for at a point."""
        v = float(value)
        return _Data(_frac(v)) if at_point and _is_decimal(v) else None

    def const(value: float) -> _Node:
        v = _frac(float(value))
        return _Node((v, v), 0, abs(v), {} if with_grad else None, decimal(value))

    def column(var, k_in: int) -> _Node:
        k = model._flat_var_offset(var) + k_in
        if not 0 <= k < lo.size or lo.size != hi.size:
            raise _NotExact
        a, b = _frac(float(lo[k])), _frac(float(hi[k]))
        if a > b:
            raise _NotExact
        ends = float(np.ravel(var.lb)[k_in]), float(np.ravel(var.ub)[k_in])
        fixed = ends[0] == ends[1]
        moves[0] |= a != b or (var.var_type == VarType.CONTINUOUS and not fixed)
        off[0] |= var.var_type != VarType.CONTINUOUS and a.denominator != 1
        c = _frac(0.0 if shift is None else float(shift[k]))
        a, b = a + c, b + c
        at = float(a)
        # A free column could have another value: only one that someone wrote is data, for a
        # column at it or a move that the verifier allows away.
        data = None
        if fixed or any(abs(at - e) <= FEASIBLE_DISTANCE_TOL and _is_written(e) for e in ends):
            data = decimal(at)
        if at_point and not fixed and var.var_type == VarType.CONTINUOUS:
            # ``x = 1.5e16 - 1`` has no number of its own: the next ones are 2 apart.
            half = math.ulp(at) / 2
            if half > FEASIBLE_DISTANCE_TOL:  # else the verifier's distance covers it
                rooms = (Fraction(min(half, max(0.0, r))) for r in (at - ends[0], ends[1] - at))
                data = _under((data, one[0]), (_Data(None, column=(k, *rooms)), one[0]))
        return _Node((a, b), 0, max(abs(a), abs(b)), {k: one} if with_grad else None, data)

    def add(a: _Node, b: _Node) -> _Node:
        return _Node(
            (a.iv[0] + b.iv[0], a.iv[1] + b.iv[1]),
            a.err + b.err + 1,
            a.mag + b.mag,
            _add_grads(a.grad, b.grad),
            _under((a.data, Fraction(1)), (b.data, Fraction(1))),
        )

    def neg(a: _Node) -> _Node:
        grad = _scale_grads(a.grad, minus_one)
        data = _under((a.data, Fraction(-1)))
        return _Node((-a.iv[1], -a.iv[0]), a.err, a.mag, grad, data)

    def mul(a: _Node, b: _Node) -> _Node:
        grad = None
        if with_grad:
            grad = _add_grads(_scale_grads(a.grad, b.iv), _scale_grads(b.grad, a.iv))
        data = _under((a.data, b.iv[0]), (b.data, a.iv[0]))
        return _Node(_mul(a.iv, b.iv), a.err + b.err + 1, a.mag * b.mag, grad, data)

    def within(a: _Node, least, most) -> _Node:
        """``a`` where it is in ``[least, most]``, the domain of what is applied to it."""
        iv = max(a.iv[0], _frac(least)), min(a.iv[1], _frac(most))
        if iv[0] > iv[1]:
            raise _NotExact  # nowhere
        return _Node(iv, a.err, a.mag, a.grad, a.data)

    def here(e, idx) -> Optional[_Interval]:
        """The value at the point ``at`` of ``e`` at the element for position ``idx``."""
        if at is None:
            return None
        s = _shape_of(e)
        own = tuple(0 if d == 1 else i for i, d in zip(idx[len(idx) - len(s) :], s))
        k = int(np.ravel_multi_index(own, s)) if s else 0
        node = _enclose(model, e, at, at, with_grad=False, row=k, shift=shift)
        return None if node is None else node.iv

    def beside(a: _Node, e, idx) -> _Node:
        """``a``, the divisor ``e``, on the side of 0 that the point ``at`` is on."""
        if a.iv[0] < 0 < a.iv[1] and (v := here(e, idx)) is not None:
            if v[0] > 0:
                return within(a, _LEAST, a.iv[1])
            if v[1] < 0:
                return within(a, a.iv[0], -_LEAST)
        return a

    def tangent(a: _Node, e, idx) -> _Node:
        """``tan(a)`` over the branch that the point ``at`` is on. Next to a pole it has any
        size."""
        v = here(e, idx)
        if v is None:
            return func("tan", a)
        k = round(float(v[0]) / math.pi)
        # Inside the margin that the enclosure of ``tan`` keeps from the two poles.
        ends = [(k + side) * math.pi for side in (-0.5, 0.5)]
        ends = [end + s * POLE_MARGIN * abs(end) for end, s in zip(ends, (1, -1))]
        inner = within(a, *ends)
        if not inner.iv[0] <= v[0] <= v[1] <= inner.iv[1]:
            raise _NotExact  # the point is in the margin
        t = func("tan", inner)
        big = _frac(sys.float_info.max)
        low = -big if a.iv[0] < inner.iv[0] else t.iv[0]
        high = big if a.iv[1] > inner.iv[1] else t.iv[1]
        return _Node((low, high), t.err, big, t.grad, t.data)

    def nonzero(a: _Node) -> _Node:
        """A divisor of one sign where it is not 0."""
        if a.iv[0] == 0:
            return within(a, _LEAST, max(a.iv[1], _LEAST))
        return within(a, min(a.iv[0], -_LEAST), -_LEAST) if a.iv[1] == 0 else a

    def div(a: _Node, b: _Node) -> _Node:
        if defined:
            b = nonzero(b)
        if b.iv[0] <= 0 <= b.iv[1]:
            raise _NotExact
        inv = (1 / b.iv[1], 1 / b.iv[0])
        m = _absmin(b.iv)
        grad = None
        if with_grad:
            grad = _add_grads(
                _scale_grads(a.grad, inv),
                _scale_grads(b.grad, _mul(a.iv, _mul(inv, inv))),
                -1,
            )
        data = _under((a.data, inv[0]), (b.data, -a.iv[0] * inv[0] * inv[0]))
        mag = 2 * a.mag * b.mag / (m * m)
        return _Node(_mul(a.iv, inv), a.err + b.err + 1, mag, grad, data)

    def absolute(a: _Node) -> _Node:
        if a.iv[0] >= 0:
            return a
        if a.iv[1] <= 0:
            return neg(a)
        g = None
        if a.grad is not None:
            g = {k: (-_absmax(v), _absmax(v)) for k, v in a.grad.items()}
        return _Node((Fraction(0), max(-a.iv[0], a.iv[1])), a.err, a.mag, g, a.data)

    def power(base: _Node, n: int) -> _Node:
        if defined and n < 0:
            return div(const(1.0), power(base, -n))
        iv = _pow(base.iv, n)
        if n == 0:
            return _Node(iv, 0, Fraction(1), {} if with_grad else None)
        k = abs(n)
        if n > 0:
            mag = base.mag**k
            err = k * base.err + k
        else:
            m = _absmin(base.iv)
            if m == 0:
                raise _NotExact
            mag = base.mag / m ** (k + 1)
            err = k * base.err + k + 1
        grad = None
        if with_grad:
            d = _pow(base.iv, n - 1)
            grad = _scale_grads(base.grad, (min(n * d[0], n * d[1]), max(n * d[0], n * d[1])))
        data = _under((base.data, n * _pow(base.iv, n - 1)[0])) if base.data else None
        return _Node(iv, err, mag, grad, data)

    def func(name: str, a: _Node) -> _Node:
        """``name(a)``: the enclosure over ``a``'s range, the chain rule, and the
        rounding of the argument (``|f'| * err``) plus the call's own."""
        moves[0] = True
        value, slope = _func_table()[name]
        if defined and name in CLOSED_DOMAINS:
            least, most = CLOSED_DOMAINS[name][0]
            below, above = _INFINITE_END.get(name, (False, False))
            least = math.nextafter(least, math.inf) if below else least
            most = math.nextafter(most, -math.inf) if above else most
            a = within(a, least, min(most, sys.float_info.max))
        u_lo, u_hi = _float_outward(a.iv)
        with np.errstate(all="ignore"):
            try:
                u = Interval.from_bounds(u_lo, u_hi)
                y = value(u)
            except ValueError as exc:  # no real enclosure: outside the domain
                raise _NotExact from exc
            iv = (_frac(float(y.lo)), _frac(float(y.hi)))
            mag = _absmax(iv)
            carried = a.err > 0 and a.mag > 0 and not defined
            if not (with_grad or carried or a.data):
                return _Node(iv, a.err + FUNC_OPS, mag, None)
            try:
                d = slope(u)
                d_lo, d_hi = float(d.lo), float(d.hi)
            except ValueError:
                d_lo = d_hi = math.nan
        deriv: tuple
        if math.isfinite(d_lo) and math.isfinite(d_hi):
            deriv = (Fraction(d_lo), Fraction(d_hi))
            if carried:
                mag = max(mag, _absmax(deriv) * a.mag)
        elif carried:
            raise _NotExact  # the argument's rounding is amplified without bound
        else:
            deriv = (-math.inf, math.inf)
            singular[0] = True
        data = _under((a.data, deriv[0])) if math.isfinite(deriv[0]) else None
        return _Node(iv, a.err + FUNC_OPS, mag, _scale_grads(a.grad, deriv), data)

    def real_power(base: _Node, p: _Node) -> _Node:
        """``base ** p`` for a non-integer or varying ``p``: ``exp(p log base)``."""
        if defined:
            base = within(base, 0.0 if p.iv[0] > 0 else _LEAST, sys.float_info.max)
        if base.iv[0] > 0:
            return func("exp", mul(p, func("log", base)))
        # ``0 ** p`` is 0 for p > 0, and ``t ** p`` increases on t >= 0.
        q = p.iv[0]
        if base.iv[0] < 0 or q <= 0 or q != p.iv[1]:
            raise _NotExact
        if base.iv[1] == 0:
            top = const(0.0)
        else:
            end = _Node((base.iv[1], base.iv[1]), base.err, base.mag, None)
            exponent = _Node(p.iv, p.err, p.mag, None)
            top = func("exp", mul(exponent, func("log", end)))
        grad = None
        if with_grad:
            slope: tuple
            if q > 1:
                slope = (Fraction(0), q * top.iv[1] / base.iv[1] if base.iv[1] else Fraction(0))
            else:
                slope = (Fraction(0), math.inf)
                singular[0] = True
            grad = _scale_grads(base.grad, slope)
        if q < 1 and base.err > 0 and base.mag > 0 and not defined:
            raise _NotExact  # unbounded amplification of the base's rounding at 0
        return _Node((Fraction(0), top.iv[1]), top.err, top.mag, grad)

    def total(nodes) -> _Node:
        s_lo = s_hi = mag = Fraction(0)
        data = []
        err = 0
        grad: Optional[dict] = {} if with_grad else None
        for i, a in enumerate(nodes):
            s_lo += a.iv[0]
            s_hi += a.iv[1]
            err += a.err + (1 if i else 0)
            mag += a.mag
            data.append((a.data, Fraction(1)))
            grad = _add_grads(grad, a.grad) if with_grad else None
        return _Node((s_lo, s_hi), err, mag, grad, _under(*data))

    def sub(e, idx) -> _Node:
        """``e`` at the element that broadcasts to position ``idx``."""
        s = _shape_of(e)
        if not s:
            return ev(e, ())
        tail = idx[len(idx) - len(s) :]
        return ev(e, tuple(0 if d == 1 else i for i, d in zip(tail, s)))

    def ev(e, idx) -> _Node:
        budget[0] -= 1
        if budget[0] < 0:
            raise _NotExact
        t = type(e)
        if t is Constant or isinstance(e, Parameter):
            return const(np.asarray(e.value, dtype=np.float64)[idx])
        if isinstance(e, Variable):
            return column(e, int(np.ravel_multi_index(idx, _shape_of(e))) if idx else 0)
        if t is IndexExpression:
            b_shape = _shape_of(e.base)
            if not b_shape:
                raise _NotExact
            flat = int(_index_positions(b_shape, e.index)[idx])
            if isinstance(e.base, Variable):
                return column(e.base, flat)
            return ev(e.base, tuple(int(i) for i in np.unravel_index(flat, b_shape)))
        if t is BinaryOp:
            a, b = sub(e.left, idx), sub(e.right, idx)
            if e.op == "+":
                return add(a, b)
            if e.op == "-":
                return add(a, neg(b))
            if e.op == "*":
                return mul(a, b)
            if e.op == "/":
                return div(a, beside(b, e.right, idx))
            if e.op == "**":
                k = b.iv[0]
                if k == b.iv[1] and k.denominator == 1:
                    if abs(k.numerator) > MAX_POW:
                        raise _NotExact
                    return power(beside(a, e.left, idx) if k < 0 else a, k.numerator)
                return real_power(a, b)
            raise _NotExact
        if t is UnaryOp:
            if e.op == "neg":
                return neg(ev(e.operand, idx))
            if e.op == "abs":
                return absolute(ev(e.operand, idx))
            raise _NotExact
        if t is SumOverExpression:
            return total([sub(term, idx) for term in e.terms])
        if t is SumExpression:
            s = _shape_of(e.operand)
            axes = _axes_of(e, len(s))
            kept = [a for a in range(len(s)) if a not in axes]
            at = dict(zip(kept, idx, strict=True))
            terms = []
            for part in np.ndindex(*(s[a] for a in axes)):
                at.update(zip(axes, part, strict=True))
                terms.append(ev(e.operand, tuple(at[a] for a in range(len(s)))))
            return total(terms)
        if t is MatMulExpression:
            _shape_of(e)  # refuses anything but 1-D / 2-D operands that agree
            n_left = len(_shape_of(e.left)) - 1
            inner = _shape_of(e.right)[0]
            return total(
                [
                    mul(ev(e.left, idx[:n_left] + (k,)), ev(e.right, (k,) + idx[n_left:]))
                    for k in range(inner)
                ]
            )
        if t is FunctionCall:
            name = e.func_name
            if name in ("prod", "norm", "norm1", "norm2"):
                s = _shape_of(e.args[0])
                if len(e.args) != 1 or (len(s) != 1 and name != "prod") or not math.prod(s):
                    raise _NotExact
                elems = [ev(e.args[0], i) for i in np.ndindex(s)]
                if name == "norm1":
                    return total([absolute(a) for a in elems])
                if name != "prod":
                    return func("sqrt", total([power(a, 2) for a in elems]))
                out = elems[0]
                for a in elems[1:]:
                    out = mul(out, a)
                return out
            args = [sub(a, idx) for a in e.args]
            if name in ("max", "min") and args:
                pick = max if name == "max" else min
                chosen = pick(args, key=lambda a: a.iv[0])  # the one, at a point
                return _Node(
                    (pick(a.iv[0] for a in args), pick(a.iv[1] for a in args)),
                    max(a.err for a in args),
                    max(a.mag for a in args),
                    _hull_grads([a.grad for a in args]),
                    chosen.data,
                )
            if len(args) != 1:
                raise _NotExact
            if name == "abs":
                return absolute(args[0])
            if name == "tan" and defined:
                return tangent(args[0], e.args[0], idx)
            if name in _func_table():
                return func(name, args[0])
        raise _NotExact

    try:
        shape = _shape_of(body)
        if not 0 <= row < math.prod(shape):
            return None
        node = ev(body, tuple(int(i) for i in np.unravel_index(row, shape)) if shape else ())
    except (_NotExact, ZeroDivisionError, OverflowError, RecursionError):
        return None
    node.singular = singular[0]
    node.rigid = not moves[0]
    node.still = node.rigid and not off[0]
    return node


def exact_interval(model, body, lo, hi, row: int = 0, shift=None) -> Optional[_Interval]:
    """A rigorous enclosure ``(low, high)`` of element ``row`` of ``body`` over the
    flat box ``[lo, hi]`` of ``model``'s columns, or ``None`` when it is not evaluated
    here (see the module note). With ``lo == hi`` it is the exact value of a rational
    row, and an interval a few ulps wide when the row holds a function call."""
    node = _enclose(model, body, lo, hi, with_grad=False, row=row, shift=shift)
    return None if node is None else node.iv


def range_where_defined(
    model, body, lo, hi, row: int = 0, shift=None, at=None
) -> Optional[_Interval]:
    """:func:`exact_interval` over the points of the box where ``body`` has a value, taken
    for arguments that are doubles: ``log`` ends at the logarithm of the least positive one.
    ``None`` also where a divisor has either sign, so that the quotient has any size. With
    ``at``, a point of the box, only over the points on its side of every pole (a zero of a
    divisor, an end of a branch of ``tan``): ``1/u`` is negative over all of them where it is
    negative at ``at``, however close to 0 that ``u`` is."""
    node = _enclose(
        model, body, lo, hi, with_grad=False, row=row, shift=shift, defined=True, at=at
    )
    return None if node is None else node.iv


def exact_row_residual(model, body, x_flat, row: int = 0) -> Optional[Fraction]:
    """The exact value of element ``row`` of ``body`` at ``x_flat``, or ``None`` when
    it is known only as an interval (:func:`exact_interval`) or not at all."""
    x = np.asarray(x_flat, dtype=np.float64)
    r = exact_interval(model, body, x, x, row)
    return None if r is None or r[0] != r[1] else r[0]


def _sense(con) -> Optional[str]:
    s = getattr(con, "sense", None)
    if not isinstance(s, str):
        s = getattr(s, "value", None)
    return s if s in ("<=", ">=", "==") else None


#: Safety factor on the first-order rounding-error bound (second-order terms, and
#: an evaluator that distributes or reassociates the body differently).
ROUNDING_SAFETY = 4


def rounding_bound(model, body, rhs: float, lo, hi, row: int = 0, shift=None) -> Optional[Fraction]:
    """A bound on ``|fl(row) - row|`` over the box ``[lo, hi]`` for the row
    ``body - rhs``: ``ROUNDING_SAFETY * n * u * mag``, the first-order forward-error
    bound of the row's ``n`` operations (Higham, *Accuracy and Stability of
    Numerical Algorithms*, ch. 3), with ``mag`` the row evaluated on magnitudes
    (and each division on its condition). ``None`` when the body is not rational.

    An exact residual inside this bound is not evidence about the point: the data
    are floats, so a decimal coefficient or right-hand side already carries a
    representation error of this order (``Fraction(0.1) + Fraction(0.2) >
    Fraction(0.3)``), and no float point may satisfy a row exactly at all (at
    ``5e15`` the float spacing is 1).
    """
    found = _rounding(model, body, rhs, lo, hi, row, shift)
    return None if found is None else found[0]


def _rounding(
    model, body, rhs, lo, hi, row, shift, falls: bool = True
) -> Optional[tuple[Fraction, Fraction, bool]]:
    """:func:`rounding_bound`, how much of the row's exact residual at a point the
    rounding of its data explains, where the residual must fall (or rise) to be 0, and
    whether that point cannot move (``_Node.still``).

    The second is the bound at the size of the row's decimal numbers: a whole number is what
    it says, whatever its size. The value of a column is one of them only where the column is
    fixed or at a bound that someone wrote (:func:`_is_written`): ``3 x >= 1e6`` has no point
    with ``x <= 1e6 / 3`` as rounded. Past ``1e12``, where floats are further apart than the
    verifier's distance, a free column may be off by half of what they are."""
    node = _enclose(model, body, lo, hi, with_grad=False, row=row, shift=shift)
    if node is None:
        return None
    rhs_f = Fraction(rhs)
    n_ops = node.err + 1  # the subtraction of the right-hand side
    bound = Fraction(ROUNDING_SAFETY * n_ops * UNIT_ROUNDOFF * (node.mag + abs(rhs_f)))
    # The whole numbers of a row that nearly holds add up to what its decimal ones do.
    share, moved = _decimal_share(node.data, float(rhs), falls)
    explained = Fraction(ROUNDING_SAFETY * n_ops * UNIT_ROUNDOFF * 2 * share) + moved
    return bound, min(bound, explained), node.still


def verifier_allowance_bound(
    model, body, rhs: float, lo, hi, is_int, row: int = 0, shift=None
) -> Optional[Fraction]:
    """An upper bound, over every point of the box ``[lo, hi]``, on how far a point
    may miss the row ``body (sense) rhs`` and still pass
    :func:`~discopt.validation.feasibility.verify_point` (#2773), or ``None`` when
    the body is not rational.

    A proof of emptiness must not exclude a point the verifier accepts: a solver
    that drops such a point can certify a worse one, which is a false bound. The
    verifier judges a row at a point ``x`` (integers snapped) on two things:

    * its allowance ``min(ABS_TOL * max(anchor, scale(x)),
      SMALL_ROW_ABS_FLOOR + FEASIBLE_DISTANCE_TOL * imp(x))``, the ``noise_free``
      cap of ``_row_verdicts`` that ``_rejudge_exactly`` applies, where
      ``scale(x) = max_j |dg/dx_j| |x_j|`` and ``imp(x)`` is the improving-move
      gradient norm, a sum over the continuous columns of at most ``|dg/dx_j|``
      (integer columns sit exactly on an integer after the snap, so they have no
      room). Both are bounded over the box with an exact interval enclosure of
      every partial derivative.
    * the row's rounding, :func:`rounding_bound`: the verifier accepts an exact
      residual up to the cap plus that bound, and a float residual up to the cap.
      A decimal coefficient is a float, so ``0.1 x + 0.2 y <= 0.3`` at ``(1, 1)``,
      whose exact miss ``5.6e-17`` is pure representation error, is never proved
      infeasible.

    Where the verifier's Jacobian is not finite it falls back to the plain
    ``ABS_TOL * anchor`` with no cap and no exact re-judgement. A row with a partial
    derivative that may not exist in the box (``sqrt(x)`` at 0) is bounded by the
    larger of the two; an evaluator that cannot produce a Jacobian at all is not
    covered (see ``_row_scales_and_gradients``).
    """
    from discopt.validation.feasibility import (
        ABS_TOL,
        FEASIBLE_DISTANCE_TOL,
        SMALL_ROW_ABS_FLOOR,
    )

    node = _enclose(model, body, lo, hi, with_grad=True, row=row, shift=shift)
    if node is None or node.grad is None:
        return None
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    mask = np.asarray(is_int, dtype=bool)
    rhs_f = Fraction(rhs)
    scale = Fraction(0)
    imp = Fraction(0)
    for k, d in node.grad.items():
        dmax = _absmax(d)
        xmax = max(abs(Fraction(float(lo[k]))), abs(Fraction(float(hi[k]))))
        if shift is not None:
            # The verifier reads the term scale in the twin's coordinates and, on the
            # mapped point, in the declared ones: bound the larger.
            xmax += abs(Fraction(float(shift[k])))
        if dmax and xmax:  # ``dmax`` may be infinite
            scale = max(scale, dmax * xmax)
        if not (k < mask.size and mask[k]):
            imp += dmax
    anchor = max(Fraction(1), abs(rhs_f))
    cap = min(
        Fraction(ABS_TOL) * max(anchor, scale),
        Fraction(SMALL_ROW_ABS_FLOOR) + Fraction(FEASIBLE_DISTANCE_TOL) * imp,
    )
    if node.singular:
        cap = max(cap, Fraction(ABS_TOL) * anchor)
    if cap == math.inf:
        return None
    rounding = rounding_bound(model, body, rhs, lo, hi, row, shift)
    return None if rounding is None else Fraction(cap + rounding)


def _candidate_rows(model, body, sense: str, rhs: float, lo, hi, n_rows: int):
    """The rows of an array ``body`` worth an exact proof: those a (vectorized,
    outward-rounded) float enclosure already puts on the infeasible side. A row it
    does not separate cannot miss by more than the verifier's allowance, short of
    that enclosure's own few ulps, so skipping it costs a proof and nothing else."""
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval

    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    if lo.size != hi.size or np.any(~(lo <= hi)):
        return []
    box = {}
    for v in model._variables:
        off = model._flat_var_offset(v)
        if off + int(v.size) > lo.size:
            return []
        part = slice(off, off + int(v.size))
        box[v] = Interval(lo[part].reshape(v.shape), hi[part].reshape(v.shape))
    with np.errstate(all="ignore"):
        try:
            enc = evaluate_interval(body, model, box)
        except ValueError:  # a node evaluated outside its domain: no enclosure
            return []
    low, high = np.ravel(enc.lo), np.ravel(enc.hi)
    if low.size != n_rows:
        return []
    above, below = low > rhs, high < rhs
    miss = above if sense == "<=" else below if sense == ">=" else above | below
    return np.flatnonzero(miss).tolist()


def row_proven_infeasible(model, con, lo, hi, is_int=None) -> bool:
    """Whether no point of the box ``[lo, hi]`` passes ``verify_point`` on ``con``,
    proved: the enclosure of one of its rows misses the feasible side by more than
    :func:`verifier_allowance_bound`. ``is_int`` is the model's flat integer mask
    (computed when omitted)."""
    body = getattr(con, "body", None)
    sense = _sense(con)
    if body is None or sense is None:
        return False
    rhs = float(getattr(con, "rhs", 0.0) or 0.0)
    if not math.isfinite(rhs):
        return False
    n_rows = row_count(body)
    if not n_rows:
        return False
    rows = [0] if n_rows == 1 else _candidate_rows(model, body, sense, rhs, lo, hi, n_rows)
    src_model, src_body, shift = _resolve(model, con)
    for row in rows:
        r = exact_interval(src_model, src_body, lo, hi, row, shift)
        if r is None:
            continue
        low, high = r[0] - Fraction(rhs), r[1] - Fraction(rhs)
        if sense == "<=":
            miss = low
        elif sense == ">=":
            miss = -high
        else:
            miss = max(low, -high)
        if miss <= 0:
            continue
        if is_int is None:
            from discopt.validation.feasibility import model_integer_mask

            is_int = model_integer_mask(model)
        allowance = verifier_allowance_bound(src_model, src_body, rhs, lo, hi, is_int, row, shift)
        if allowance is not None and miss > allowance:
            return True
    return False


def assignment_proven_infeasible(model, x_flat, lb, ub, is_int) -> bool:
    """Whether no point of ``model`` has the integer columns at ``x_flat``'s
    rounding: some constraint of ``model`` is proved empty over the box ``[lb, ub]``
    with every integer column fixed at its rounded value (#2773).

    ``lb``/``ub``/``is_int`` are ``model``'s flat column bounds and integrality,
    over the same layout as ``x_flat``. A rounded value outside its column's bounds
    is not judged (``False``): the assignment is then not in the box at all, which
    is the box's business, not a proof about the rows.
    """
    x = np.asarray(x_flat, dtype=np.float64)
    lo = np.array(lb, dtype=np.float64, copy=True)
    hi = np.array(ub, dtype=np.float64, copy=True)
    mask = np.asarray(is_int, dtype=bool)
    if not (x.size == lo.size == hi.size == mask.size):
        return False
    if not np.all(np.isfinite(x[mask])):
        return False
    v = np.round(x[mask])
    if np.any(v < lo[mask]) or np.any(v > hi[mask]):
        return False
    lo[mask] = v
    hi[mask] = v
    from discopt.modeling.core import Constraint

    # Only unconditional rows: an indicator, a disjunction or an SOS set also lives
    # in ``_constraints``, and its inner rows bind only when it is active.
    for con in getattr(model, "_constraints", ()):
        if type(con) is Constraint and row_proven_infeasible(model, con, lo, hi, mask):
            return True
    return False


def _is_supported(body, budget: int = MAX_NODES) -> bool:
    """Whether ``body`` is built only from nodes :func:`exact_interval` evaluates."""
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        IndexExpression,
        MatMulExpression,
        Parameter,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    stack = [body]
    seen = 0
    while stack:
        e = stack.pop()
        seen += 1
        if seen > budget:
            return False
        t = type(e)
        if t is Constant or isinstance(e, (Parameter, Variable)):
            continue
        if t is IndexExpression:
            stack.append(e.base)
        elif t is BinaryOp or t is MatMulExpression:
            stack.append(e.left)
            stack.append(e.right)
        elif t is UnaryOp or t is SumExpression:
            stack.append(e.operand)
        elif t is SumOverExpression:
            stack.extend(e.terms)
        elif t is FunctionCall and (e.func_name in _COMPOSED_FUNCS or e.func_name in _func_table()):
            stack.extend(e.args)
        else:
            return False
    return True


class BoxProver:
    """``prover(lo, hi) -> bool``: whether some unconditional row of
    ``model`` is proved empty over the flat box ``[lo, hi]`` (#2773).

    The rows this module evaluates are found once. ``budget_s`` caps the total time spent
    proving over the prover's life: past it every call answers ``False`` (no
    proof), which only costs the caller the fathom, never soundness. ``calls`` and
    ``proved`` count the calls and the proofs, ``spent_s`` the time (CLAUDE.md §6).
    A proof is against :func:`verifier_allowance_bound`, so it never excludes a
    point the verifier accepts.
    """

    def __init__(self, model, budget_s: float = 2.0) -> None:
        from discopt.modeling.core import Constraint

        self._model = model
        self._rows = [
            c
            for c in getattr(model, "_constraints", ())
            if type(c) is Constraint and _is_supported(c.body)
        ]
        self._is_int = None
        if self._rows:
            from discopt.validation.feasibility import model_integer_mask

            self._is_int = model_integer_mask(model)
        self._budget_s = float(budget_s)
        self._spent_s = 0.0
        self.calls = 0
        self.proved = 0

    @property
    def spent_s(self) -> float:
        """Seconds spent proving so far (the budget binds at ``budget_s``)."""
        return self._spent_s

    def __call__(self, lo, hi) -> bool:
        import time

        if not self._rows or self._spent_s >= self._budget_s:
            return False
        self.calls += 1
        t0 = time.perf_counter()
        try:
            for con in self._rows:
                if row_proven_infeasible(self._model, con, lo, hi, self._is_int):
                    self.proved += 1
                    return True
            return False
        finally:
            self._spent_s += time.perf_counter() - t0
