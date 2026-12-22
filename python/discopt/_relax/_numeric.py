"""Numeric helper predicates shared by the relaxation layer.

Two different questions live here, and #1397 is the record of them being confused.
:data:`EFFECTIVE_INF` answers "does this *bound* carry any scale information?" --
the default box is +-9.999e19, so a magnitude at or above 1e19 is the absence of a
bound, not a large one. :func:`roundoff_slack` answers "how much of this *computed*
quantity could be the rounding error of the arithmetic that produced it?" -- where a
1e24 is a genuine 1e24 and must be counted. Do not use one predicate for the other's
question; see :func:`roundoff_slack`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

EFFECTIVE_INF = 1e19

#: Unit round-off of IEEE double (``2**-52``).
FLOAT_EPS = float(np.finfo(np.float64).eps)


def is_effectively_finite(value: float) -> bool:
    """Return True when a bound is finite in the solver sense."""
    return bool(np.isfinite(value) and abs(float(value)) < EFFECTIVE_INF)


def row_bound_excess(g, cl, cu) -> np.ndarray:
    """Per-row amount by which ``g`` leaves ``[cl, cu]``, ``0`` on a satisfied row.

    A side at or beyond :data:`EFFECTIVE_INF` in magnitude (``+-inf``, or the
    ``+-1e20`` sentinel ``_infer_constraint_bounds`` gives the open side of a
    one-sided row) is the absence of a bound and contributes nothing. #2571: the
    plain ``max(cl - g, 0)`` read ``cl = -1e20`` as a real lower bound, so the row
    ``y - x**4 <= 0`` at ``x = 5e5`` (``g = -6.25e22``) showed a violation of
    6.2e22, and the false-primal guard withheld a feasible optimum on every route.
    This is the same 1e19 threshold IPOPT (``nlp_lower_bound_inf``) and pounce
    apply to the rows they solve, so a check agrees with the solve it judges.
    """
    g = np.asarray(g, dtype=np.float64)
    cl = np.asarray(cl, dtype=np.float64)
    cu = np.asarray(cu, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        lo = np.where(cl > -EFFECTIVE_INF, cl - g, 0.0)
        hi = np.where(cu < EFFECTIVE_INF, g - cu, 0.0)
    return np.maximum(np.maximum(lo, hi), 0.0)


#: #1397: operation-count slack in the round-off bound below. A tightened bound is
#: the result of a short chain of multiplies, divides and a sum, so its error is a
#: few ulps of the largest operand; 8 covers the longest chain any caller here
#: builds. This is a *count*, not a tolerance: raising it cannot admit a
#: constraint violation, only defer an ambiguous one to the node NLP.
ROUNDOFF_OPS = 8.0


def roundoff_slack(*terms: float) -> float:
    """#1397: the floating-point round-off bound on a quantity built from *terms*.

    An absolute feasibility tolerance answers "is this violation inside the
    solver's feasibility tolerance?" — a scale-free question about the *model*, and the
    constant is right for it. It does not answer the second question every one of
    its call sites also asks: "is this crossover real, or is it the rounding error
    of the arithmetic that produced it?" That one is **not** scale-free. Summing or
    differencing floats of magnitude ``M`` carries an error of order ``n·u·M``, and
    at ``M = 1e10`` a single ulp is ``1.9e-6`` — already past the whole 1e-6
    tolerance. So on a large box an ordinary rounding crossover was read as a
    *proved* empty interval and the node was pruned, discarding a box that may hold
    the optimum.

    Measured before this helper existed (``scripts/audit_1397_empty_interval_roundoff.py``,
    graded against an ulp-exact oracle rather than against the solver): **11 of 36**
    crossovers of 1, 2 and 8 ulps were pruned, at every magnitude from 1e10 up —
    worst case a crossover of 0.70·u·M at ``M = 1e14``.

    The bound is **added** to the tolerance, never maxed with it: the two cover
    different errors and the guard must cover both. Maxing would discard whichever
    is smaller, which is the #1392 defect. With all-zero terms this returns
    ``0.0``, so an O(1) problem keeps exactly today's behaviour.

    Not a new invention: ``nonlinear_bound_tightening.SeparableQuadraticUpperBoundRule`` already
    builds this same ``(n + 4)·eps·Σ|terms|`` bound by hand as its ``float_err``,
    added after a ±9.999e19 box certified a feasible LP infeasible. This is that
    computation, named, justified once and shared.

    A non-finite term contributes ``0.0``. An ``inf`` slack would widen every guard
    without limit -- swallowing the genuine ``+inf > ub`` emptiness along with the
    artifact, and making a caller's outward widening unbounded -- so where a term
    carries no magnitude at all the conservative answer is today's behaviour.

    Large *finite* terms do count, sentinel-magnitude ones included. The house
    :func:`is_effectively_finite` predicate treats
    ``|v| >= 1e19`` as "no scale information", which is right for a *bound* and
    wrong here: this helper is also handed computed row quantities, where ``b*b``
    for ``|b| = 1e12`` is a genuine 1e24 and filtering it returns a slack of zero.
    Including them costs nothing, because every use of this bound moves a yardstick
    *outward* -- a wider empty-interval threshold prunes less, and a widened ``rhs``
    or square range only enlarges a box. An over-estimated slack therefore
    costs tightening strength; an under-estimated one costs soundness, which §1 does
    not trade.
    """
    return ROUNDOFF_OPS * FLOAT_EPS * float(sum(abs(t) for t in terms if math.isfinite(t)))


def roundoff_slack_arr(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Elementwise :func:`roundoff_slack` over a whole box.

    Same bound, same constant, evaluated per column so a box with one 1e14 variable
    and forty O(1) ones gets the wide slack only on the column that needs it.
    Non-finite magnitudes contribute ``0.0``, for the reason given in
    :func:`roundoff_slack`.
    """

    def _mag(a: np.ndarray) -> np.ndarray:
        absa = np.abs(np.asarray(a, dtype=np.float64))
        return np.where(np.isfinite(absa), absa, 0.0)

    out: np.ndarray = ROUNDOFF_OPS * FLOAT_EPS * (_mag(lo) + _mag(hi))
    return out


#: Round-off units charged for one long, possibly cancelling row computation: numpy's
#: pairwise sum is within ``n/8 + log2(n/128) + 3`` roundings for blocks of up to 128
#: terms, and each term carries one or two roundings of its own (#2788).
ROW_ROUNDOFF_OPS = 16.0


def box_magnitude(lb, ub) -> np.ndarray:
    """``max(|x_j|)`` over each column's box; an open side contributes nothing.

    The magnitude a term ``a_j x_j`` can reach, for :func:`row_roundoff_slack`. An open
    side has no magnitude to charge, as in :func:`roundoff_slack`.
    """

    def _mag(v: np.ndarray) -> np.ndarray:
        absv = np.abs(np.asarray(v, dtype=np.float64))
        return np.where(np.isfinite(absv) & (absv < EFFECTIVE_INF), absv, 0.0)

    out: np.ndarray = np.maximum(_mag(lb), _mag(ub))
    return out


def row_roundoff_slack(magnitude: Any) -> Any:
    """Round-off of a row computation whose operands sum to ``magnitude`` in absolute value.

    #2788: ``b - sum(a_j l_j)`` at ``a_j l_j ~ 1e8`` over 200 terms leaves an error near
    1e-6 whatever the size of the *result*, so a margin relative to the result (or to the
    cut's coefficients) does not cover it. Adding this to a ``<=`` right-hand side is
    always a relaxation.
    """
    return ROW_ROUNDOFF_OPS * FLOAT_EPS * magnitude
