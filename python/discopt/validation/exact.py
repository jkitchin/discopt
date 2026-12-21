"""Exact rational evaluation of rational constraint bodies (#2773).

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

Anything else -- a transcendental function, an array-valued node, an unbounded
column, division by an interval holding zero, a body past :data:`MAX_NODES`
nodes -- answers ``None`` / ``False``, and the caller keeps its floating-point
judgement.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional

import numpy as np

#: Node budget per body; a larger body is not evaluated exactly.
MAX_NODES = 4096
#: Largest integer exponent expanded exactly.
MAX_POW = 64

_Interval = tuple[Fraction, Fraction]


class _NotExact(Exception):
    """The body has a node this module does not evaluate exactly."""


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


class _Node:
    """One evaluated node: its exact enclosure, its rounding-error data, and
    (when asked) an enclosure of its partial derivative in every column it reads.

    ``err`` and ``mag`` bound the difference between a float evaluation of the
    node and its exact value, ``|fl - exact| <= err * UNIT_ROUNDOFF * mag`` to
    first order (see :func:`_float_error_margin`).
    """

    __slots__ = ("iv", "err", "mag", "grad")

    def __init__(self, iv: _Interval, err: int, mag: Fraction, grad) -> None:
        self.iv = iv
        self.err = err
        self.mag = mag
        self.grad = grad


#: ``2^-53``, the unit roundoff of IEEE double precision.
UNIT_ROUNDOFF = Fraction(1, 2**53)


def _absmax(a: _Interval) -> Fraction:
    return max(abs(a[0]), abs(a[1]))


def _absmin(a: _Interval) -> Fraction:
    if a[0] <= 0 <= a[1]:
        return Fraction(0)
    return min(abs(a[0]), abs(a[1]))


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


def _scale_grads(g, f: _Interval):
    if g is None:
        return None
    return {k: _mul(v, f) for k, v in g.items()}


def _enclose(model, body, lo, hi, with_grad: bool) -> Optional[_Node]:
    """The :class:`_Node` of the scalar ``body`` over the flat box ``[lo, hi]``,
    or ``None`` when the body is not rational (see the module note)."""
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        Parameter,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    budget = [MAX_NODES]
    one = (Fraction(1), Fraction(1))

    def scalar(arr) -> _Node:
        a = np.asarray(arr, dtype=np.float64)
        if a.size != 1:
            raise _NotExact
        v = _frac(float(a.reshape(-1)[0]))
        return _Node((v, v), 0, abs(v), {} if with_grad else None)

    def column(var, k_in: int) -> _Node:
        if not 0 <= k_in < int(var.size):
            raise _NotExact
        k = model._flat_var_offset(var) + k_in
        if not 0 <= k < lo.size or lo.size != hi.size:
            raise _NotExact
        a, b = _frac(float(lo[k])), _frac(float(hi[k]))
        if a > b:
            raise _NotExact
        return _Node((a, b), 0, max(abs(a), abs(b)), {k: one} if with_grad else None)

    def power(base: _Node, n: int) -> _Node:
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
        return _Node(iv, err, mag, grad)

    def ev(e) -> _Node:
        budget[0] -= 1
        if budget[0] < 0:
            raise _NotExact
        t = type(e)
        if t is Constant or isinstance(e, Parameter):
            return scalar(e.value)
        if isinstance(e, Variable):
            if int(e.size) != 1:
                raise _NotExact
            return column(e, 0)
        if t is IndexExpression:
            base = e.base
            if not isinstance(base, Variable):
                raise _NotExact
            idx = e.index
            shape = tuple(base.shape) if base.shape else ()
            if not isinstance(idx, tuple):
                idx = (idx,)
            if len(idx) != len(shape) or not all(
                isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in idx
            ):
                raise _NotExact
            ii = tuple(int(i) + d if int(i) < 0 else int(i) for i, d in zip(idx, shape))
            if any(not 0 <= i < d for i, d in zip(ii, shape)):
                raise _NotExact
            return column(base, int(np.ravel_multi_index(ii, shape)))
        if t is BinaryOp:
            op = e.op
            if op == "**":
                base = ev(e.left)
                p = ev(e.right)
                k = p.iv[0]
                if p.iv[0] != p.iv[1] or k.denominator != 1 or abs(k.numerator) > MAX_POW:
                    raise _NotExact
                return power(base, p.iv[0].numerator)
            a, b = ev(e.left), ev(e.right)
            err = a.err + b.err + 1
            if op == "+":
                return _Node(
                    (a.iv[0] + b.iv[0], a.iv[1] + b.iv[1]),
                    err,
                    a.mag + b.mag,
                    _add_grads(a.grad, b.grad),
                )
            if op == "-":
                return _Node(
                    (a.iv[0] - b.iv[1], a.iv[1] - b.iv[0]),
                    err,
                    a.mag + b.mag,
                    _add_grads(a.grad, b.grad, -1),
                )
            if op == "*":
                grad = None
                if with_grad:
                    grad = _add_grads(_scale_grads(a.grad, b.iv), _scale_grads(b.grad, a.iv))
                return _Node(_mul(a.iv, b.iv), err, a.mag * b.mag, grad)
            if op == "/":
                if b.iv[0] <= 0 <= b.iv[1]:
                    raise _NotExact
                inv = (1 / b.iv[1], 1 / b.iv[0])
                m = _absmin(b.iv)
                grad = None
                if with_grad:
                    inv2 = _mul(inv, inv)
                    grad = _add_grads(
                        _scale_grads(a.grad, inv),
                        _scale_grads(b.grad, _mul(a.iv, inv2)),
                        -1,
                    )
                return _Node(_mul(a.iv, inv), err, 2 * a.mag * b.mag / (m * m), grad)
            raise _NotExact
        if t is UnaryOp:
            a = ev(e.operand)
            if e.op == "neg":
                g = _scale_grads(a.grad, (Fraction(-1), Fraction(-1)))
                return _Node((-a.iv[1], -a.iv[0]), a.err, a.mag, g)
            if e.op == "abs":
                if a.iv[0] >= 0:
                    return a
                if a.iv[1] <= 0:
                    g = _scale_grads(a.grad, (Fraction(-1), Fraction(-1)))
                    return _Node((-a.iv[1], -a.iv[0]), a.err, a.mag, g)
                g = None
                if a.grad is not None:
                    g = {k: (-_absmax(v), _absmax(v)) for k, v in a.grad.items()}
                return _Node((Fraction(0), max(-a.iv[0], a.iv[1])), a.err, a.mag, g)
            raise _NotExact
        if t is SumOverExpression:
            s_lo = s_hi = Fraction(0)
            err = 0
            mag = Fraction(0)
            grad = {} if with_grad else None
            for i, term in enumerate(e.terms):
                a = ev(term)
                s_lo += a.iv[0]
                s_hi += a.iv[1]
                err += a.err + (1 if i else 0)
                mag += a.mag
                grad = _add_grads(grad, a.grad) if with_grad else None
            return _Node((s_lo, s_hi), err, mag, grad)
        raise _NotExact

    try:
        return ev(body)
    except (_NotExact, ZeroDivisionError, OverflowError):
        return None


def exact_interval(model, body, lo, hi) -> Optional[_Interval]:
    """An exact rational enclosure ``(low, high)`` of the scalar ``body`` over the
    flat box ``[lo, hi]`` of ``model``'s columns, or ``None`` when the body is not
    rational (see the module note). With ``lo == hi`` it is the exact value."""
    node = _enclose(model, body, lo, hi, with_grad=False)
    return None if node is None else node.iv


def exact_row_residual(model, body, x_flat) -> Optional[Fraction]:
    """The exact value of the scalar ``body`` at ``x_flat``, or ``None`` when the
    body is not rational."""
    x = np.asarray(x_flat, dtype=np.float64)
    r = exact_interval(model, body, x, x)
    return None if r is None else r[0]


def _sense(con) -> Optional[str]:
    s = getattr(con, "sense", None)
    if not isinstance(s, str):
        s = getattr(s, "value", None)
    return s if s in ("<=", ">=", "==") else None


#: Safety factor on the first-order rounding-error bound (second-order terms, and
#: an evaluator that distributes or reassociates the body differently).
ROUNDING_SAFETY = 4


def rounding_bound(model, body, rhs: float, lo, hi) -> Optional[Fraction]:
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
    node = _enclose(model, body, lo, hi, with_grad=False)
    if node is None:
        return None
    rhs_f = Fraction(rhs)
    n_ops = node.err + 1  # the subtraction of the right-hand side
    return Fraction(ROUNDING_SAFETY * n_ops * UNIT_ROUNDOFF * (node.mag + abs(rhs_f)))


def verifier_allowance_bound(model, body, rhs: float, lo, hi, is_int) -> Optional[Fraction]:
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

    Where the verifier's Jacobian is unavailable it falls back to the plain
    ``ABS_TOL * anchor`` with no cap and no exact re-judgement; this bound does not
    cover that fallback (see ``_row_scales_and_gradients``).
    """
    from discopt.validation.feasibility import (
        ABS_TOL,
        FEASIBLE_DISTANCE_TOL,
        SMALL_ROW_ABS_FLOOR,
    )

    node = _enclose(model, body, lo, hi, with_grad=True)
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
        scale = max(scale, dmax * xmax)
        if not (k < mask.size and mask[k]):
            imp += dmax
    anchor = max(Fraction(1), abs(rhs_f))
    cap = min(
        Fraction(ABS_TOL) * max(anchor, scale),
        Fraction(SMALL_ROW_ABS_FLOOR) + Fraction(FEASIBLE_DISTANCE_TOL) * imp,
    )
    rounding = rounding_bound(model, body, rhs, lo, hi)
    return None if rounding is None else Fraction(cap + rounding)


def row_proven_infeasible(model, con, lo, hi, is_int=None) -> bool:
    """Whether no point of the box ``[lo, hi]`` passes ``verify_point`` on ``con``,
    proved exactly: the exact enclosure of the row misses its feasible side by more
    than :func:`verifier_allowance_bound`. ``is_int`` is the model's flat integer
    mask (computed when omitted)."""
    body = getattr(con, "body", None)
    sense = _sense(con)
    if body is None or sense is None:
        return False
    rhs = float(getattr(con, "rhs", 0.0) or 0.0)
    if not math.isfinite(rhs):
        return False
    r = exact_interval(model, body, lo, hi)
    if r is None:
        return False
    low, high = r[0] - Fraction(rhs), r[1] - Fraction(rhs)
    if sense == "<=":
        miss = low
    elif sense == ">=":
        miss = -high
    else:
        miss = max(low, -high)
    if miss <= 0:
        return False
    if is_int is None:
        from discopt.validation.feasibility import model_integer_mask

        is_int = model_integer_mask(model)
    allowance = verifier_allowance_bound(model, body, rhs, lo, hi, is_int)
    return allowance is not None and miss > allowance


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


def _is_rational(body, budget: int = MAX_NODES) -> bool:
    """Whether ``body`` is built only from nodes :func:`exact_interval` evaluates."""
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        Parameter,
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
            if not isinstance(e.base, Variable):
                return False
            continue
        if t is BinaryOp:
            if e.op not in ("+", "-", "*", "/", "**"):
                return False
            stack.append(e.left)
            stack.append(e.right)
            continue
        if t is UnaryOp:
            if e.op not in ("neg", "abs"):
                return False
            stack.append(e.operand)
            continue
        if t is SumOverExpression:
            stack.extend(e.terms)
            continue
        return False
    return True


class BoxProver:
    """``prover(lo, hi) -> bool``: whether some unconditional rational row of
    ``model`` is proved empty over the flat box ``[lo, hi]`` (#2773).

    The rational rows are found once. ``budget_s`` caps the total time spent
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
            if type(c) is Constraint and _is_rational(c.body)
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
