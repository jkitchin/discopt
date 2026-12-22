"""Right-hand sides of tangent cuts that rounding cannot make invalid (#2788).

The tangent of a convex row ``g(x) <= 0`` at ``x*`` is ``grad . x <= grad . x* - g(x*)``.
Both terms on the right can be near ``1e10`` while their difference is near 1: the
difference of the floats is then off by ``1e-5``, and the cut removes points the row
admits. The master problem reports the best point of what is left, and the solve certifies
it (a certified 1 where the optimum is 2, on an affine row summed over an index set).

:func:`tangent_rhs` keeps the plain difference while its rounding cannot matter. Past
that it evaluates the row in exact rational arithmetic (:mod:`discopt.validation.exact`)
and rounds outward; where the row has no exact evaluation it relaxes the plain difference
by a bound on its error. Relaxing a cut is always sound.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional

import numpy as np

#: Largest rounding error of the plain right-hand side that is left as it is, below the
#: ``1e-9`` feasibility tolerance of the LPs the cuts go to.
NEGLIGIBLE = 1e-9

_EPS = float(np.finfo(np.float64).eps)


def _source(evaluator, row: Optional[int]):
    """``(model, body, shift, element, offset, sign)`` of what the evaluator returns as
    ``sign * (body[element] - offset)``: constraint row ``row``, or the objective for
    ``None``. ``None`` when the evaluator does not say."""
    from discopt.modeling.core import ObjectiveSense
    from discopt.validation.exact import _resolve

    model = getattr(evaluator, "_model", None)
    if model is None:
        return None
    if row is None:
        obj = getattr(model, "_objective", None)
        if obj is None:
            return None
        sign = -1 if obj.sense == ObjectiveSense.MAXIMIZE else 1
        return model, model._objective_expression(), None, 0, 0.0, sign
    row_map = getattr(evaluator, "constraint_row_map", None)
    if row_map is None:
        return None
    for start, stop, con in row_map():
        if start <= row < stop:
            offset = np.asarray(getattr(con, "rhs", 0.0), dtype=np.float64)
            if offset.shape != ():
                return None
            src_model, body, shift = _resolve(model, con)
            return src_model, body, shift, row - start, float(offset), 1
    return None


def _exact_rhs(evaluator, row, grad, value, x, sense, err) -> Optional[float]:
    """The right-hand side from an exact evaluation of the row, rounded outward, or
    ``None`` when the row cannot be evaluated that way."""
    from discopt.validation.exact import _enclose

    src = _source(evaluator, row)
    if src is None:
        return None
    model, body, shift, element, offset, sign = src
    node = _enclose(model, body, x, x, with_grad=True, row=element, shift=shift)
    if node is None or node.grad is None:
        return None
    g_lo, g_hi = node.iv[0] - Fraction(offset), node.iv[1] - Fraction(offset)
    if sign < 0:
        g_lo, g_hi = -g_hi, -g_lo
    # The evaluator must be computing this very row (not a scaled or rewritten one).
    if not g_lo - Fraction(8 * err) <= Fraction(value) <= g_hi + Fraction(8 * err):
        return None

    dot = Fraction(0)
    nonzero = [int(k) for k in np.flatnonzero(grad)]
    for j in nonzero:
        dot += Fraction(float(grad[j])) * Fraction(float(x[j]))
    # The gradient is rounded too: with the exact slope ``s_j`` in ``[d_lo, d_hi]``, using
    # ``grad_j`` moves the cut at a point ``p`` by ``(grad_j - s_j) (p_j - x_j)``.
    lb, ub = evaluator.variable_bounds
    slip = Fraction(0)
    for j in set(node.grad) | set(nonzero):
        d_lo, d_hi = node.grad.get(j, (Fraction(0), Fraction(0)))
        if not (isinstance(d_lo, (int, Fraction)) and isinstance(d_hi, (int, Fraction))):
            return None  # an unbounded slope
        if sign < 0:
            d_lo, d_hi = -d_hi, -d_lo
        s = Fraction(float(grad[j]))
        gap = max(abs(d_hi - s), abs(s - d_lo))
        if gap == 0:
            continue
        reach = max(abs(float(lb[j]) - float(x[j])), abs(float(ub[j]) - float(x[j])))
        if not math.isfinite(reach):
            # No finite charge exists. The slip is a last-bit change of the slope of a
            # column nothing bounds, which the LP's own arithmetic does not resolve
            # either; charge it at the size of the point.
            reach = abs(float(x[j]))
        slip += gap * Fraction(reach)

    if sense == "==":
        return float(dot - (g_lo + g_hi) / 2)
    exact = dot - g_lo + slip if sense == "<=" else dot - g_hi - slip
    out = float(exact)
    if sense == "<=" and Fraction(out) < exact:
        out = math.nextafter(out, math.inf)
    elif sense != "<=" and Fraction(out) > exact:
        out = math.nextafter(out, -math.inf)
    return out


def tangent_rhs(
    grad, value: float, x, sense: str = "<=", evaluator=None, row: Optional[int] = None
) -> float:
    """``grad . x - value`` for the cut ``grad . p (sense) rhs``, never rounded to the side
    that cuts off a point of the row.

    ``evaluator`` and ``row`` say where ``value`` and ``grad`` came from (``row=None``: the
    objective) and allow an exact evaluation. Without them a large right-hand side is
    relaxed by a bound on its rounding error. An equality has no safe side and gets the
    nearest value.
    """
    grad = np.asarray(grad, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    plain = float(np.dot(grad, x)) - value
    mag = abs(float(value)) + float(np.dot(np.abs(grad), np.abs(x)))
    err = 2.0 * _EPS * (np.count_nonzero(grad) + 2) * mag
    if not err > NEGLIGIBLE:
        return plain
    if evaluator is not None:
        exact = _exact_rhs(evaluator, row, grad, float(value), x, sense, err)
        if exact is not None and math.isfinite(exact):
            return exact
    if sense == "==":
        return plain
    return plain + err if sense == "<=" else plain - err
