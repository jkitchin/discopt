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
  arithmetic over-encloses a range (``x - x`` is not 0), never under-encloses it,
  so a row whose exact enclosure misses its feasible side proves the fixed-integer
  box empty. That is a rigorous proof, not a solver verdict.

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


def exact_interval(model, body, lo, hi) -> Optional[_Interval]:
    """An exact rational enclosure ``(low, high)`` of the scalar ``body`` over the
    flat box ``[lo, hi]`` of ``model``'s columns, or ``None`` when the body is not
    rational (see the module note). With ``lo == hi`` it is the exact value."""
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

    def scalar(arr) -> _Interval:
        a = np.asarray(arr, dtype=np.float64)
        if a.size != 1:
            raise _NotExact
        v = _frac(float(a.reshape(-1)[0]))
        return v, v

    def column(var, k_in: int) -> _Interval:
        if not 0 <= k_in < int(var.size):
            raise _NotExact
        k = model._flat_var_offset(var) + k_in
        if not 0 <= k < lo.size or lo.size != hi.size:
            raise _NotExact
        a, b = _frac(float(lo[k])), _frac(float(hi[k]))
        if a > b:
            raise _NotExact
        return a, b

    def ev(e) -> _Interval:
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
                if p[0] != p[1] or p[0].denominator != 1 or abs(p[0].numerator) > MAX_POW:
                    raise _NotExact
                return _pow(base, p[0].numerator)
            a, b = ev(e.left), ev(e.right)
            if op == "+":
                return a[0] + b[0], a[1] + b[1]
            if op == "-":
                return a[0] - b[1], a[1] - b[0]
            if op == "*":
                return _mul(a, b)
            if op == "/":
                if b[0] <= 0 <= b[1]:
                    raise _NotExact
                return _mul(a, (1 / b[1], 1 / b[0]))
            raise _NotExact
        if t is UnaryOp:
            a = ev(e.operand)
            if e.op == "neg":
                return -a[1], -a[0]
            if e.op == "abs":
                if a[0] >= 0:
                    return a
                if a[1] <= 0:
                    return -a[1], -a[0]
                return Fraction(0), max(-a[0], a[1])
            raise _NotExact
        if t is SumOverExpression:
            s_lo = s_hi = Fraction(0)
            for term in e.terms:
                a = ev(term)
                s_lo += a[0]
                s_hi += a[1]
            return s_lo, s_hi
        raise _NotExact

    try:
        return ev(body)
    except (_NotExact, ZeroDivisionError, OverflowError):
        return None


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


def row_proven_infeasible(model, con, lo, hi) -> bool:
    """Whether ``con`` holds at NO point of the box ``[lo, hi]``, proved exactly."""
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
        return low > 0
    if sense == ">=":
        return high < 0
    return low > 0 or high < 0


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
        if type(con) is Constraint and row_proven_infeasible(model, con, lo, hi):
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
    ``proved`` count the calls and the proofs (CLAUDE.md §6).
    """

    def __init__(self, model, budget_s: float = 2.0) -> None:
        from discopt.modeling.core import Constraint

        self._model = model
        self._rows = [
            c
            for c in getattr(model, "_constraints", ())
            if type(c) is Constraint and _is_rational(c.body)
        ]
        self._budget_s = float(budget_s)
        self._spent_s = 0.0
        self.calls = 0
        self.proved = 0

    def __call__(self, lo, hi) -> bool:
        import time

        if not self._rows or self._spent_s >= self._budget_s:
            return False
        self.calls += 1
        t0 = time.perf_counter()
        try:
            for con in self._rows:
                if row_proven_infeasible(self._model, con, lo, hi):
                    self.proved += 1
                    return True
            return False
        finally:
            self._spent_s += time.perf_counter() - t0
