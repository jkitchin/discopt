"""Rounding-safe constants for the GBD optimality cuts (#2798).

A GBD cut rests on the linearization of the Lagrangian ``L = f + mu.g`` at the recourse
point ``p``: for convex ``f`` and ``g`` and sign-feasible ``mu``, every feasible ``z`` has

    f(z) >= L(z) >= L(p) + grad L(p).(z - p).

``mu`` need not be optimal, so the ``mu`` at hand is taken as exact. The rest was formed
in binary64, where ``mu_i g_i`` and ``mu_i dg_i/dx_j`` can cancel: a cut then sat above the
true value function by the rounding of terms much larger than the objective, and the master
bound with it. Three things keep the inequality here:

* The sums and products are exact (:class:`fractions.Fraction`) and rounded once, in the
  safe direction, when a cut row is written.
* An affine row (or objective) is used as ``a.z + c`` with its own coefficients
  (:func:`~discopt._relax.tangent_rounding.exact_affine_rows`), never as a tangent, so
  its value at ``p`` is not evaluated and cannot round.
* What is left is the evaluator's error in the nonlinear bodies and slopes, bounded by
  :class:`~discopt._relax.tangent_rounding.TangentErrors` and weighted by ``|mu_i|``. Its
  documented limits (an uncovered atom, a side no row closes) are inherited.

The cut only has to hold on the feasible set, so an open side of the box is first replaced
by the bound the rows imply. A master slope still has to become a double, and on a side
that stays open the difference has no finite charge. It needs none when the other side is
finite: the slope is rounded towards that side, so the open direction only loosens the cut.
A column open on both sides admits no such choice, and an inexact slope there leaves no
finite constant.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Iterable, NamedTuple, Optional, Sequence

import numpy as np

from discopt._relax.tangent_rounding import (
    TangentErrors,
    close_open_sides,
    exact_affine_objective,
    exact_affine_rows,
)

_ZERO = Fraction(0)

#: A box side at or beyond this is open.
_OPEN = 1e19

#: Rounding charge, relative to the objective's scale, below which a cheap error bound is
#: accepted instead of the tighter enclosure. Far below any gap tolerance.
_CHARGE_TOL = 1e-9

# A gradient component below this is treated as stationary on an *open* box side and
# contributes nothing to a closed-form box minimum. On a finite side it is charged like
# any other component.
#
# It MUST stay below the recourse NLP's own dual tolerance (1e-8). On an unbounded column
# the skip reports 0 where the box minimum of the computed slope is -inf. Below the NLP
# tolerance that is sound rather than lucky: an unbounded column is interior at the
# recourse solution, so KKT stationarity makes its exact gradient component zero and the
# exact contribution zero too; a component the solver did *not* drive to stationarity
# lands above the tolerance and correctly returns ``finite=False``. Raising this above
# 1e-8 breaks that argument.
_STATIONARY_TOL = 1e-9


def _is_open(side: float) -> bool:
    return not math.isfinite(side) or abs(side) >= _OPEN


def round_down(q: Fraction) -> float:
    """The largest double not above ``q``."""
    f = float(q)
    return math.nextafter(f, -math.inf) if Fraction(f) > q else f


def round_up(q: Fraction) -> float:
    """The smallest double not below ``q``."""
    return -round_down(-q)


def exact_dot(a: np.ndarray, x: np.ndarray) -> Fraction:
    """``a.x`` of two double vectors, without rounding."""
    pairs = zip(np.asarray(a, dtype=float).tolist(), np.asarray(x, dtype=float).tolist())
    return sum((Fraction(p) * Fraction(q) for p, q in pairs if p), _ZERO)


def _box_min_linear(
    grad: Sequence[Any] | np.ndarray,
    x_ref: np.ndarray,
    cols: Iterable[int],
    lb: np.ndarray,
    ub: np.ndarray,
) -> tuple[Fraction, bool]:
    """Exact ``min over the box of grad^T (z - x_ref)`` restricted to *cols*.

    Returns ``(value, finite)``. ``finite`` is False when some column with a
    non-stationary gradient component is unbounded in the descent direction, so
    the true minimum is ``-inf`` and no finite underestimator exists; ``value``
    is then meaningless. "Non-stationary" is ``_STATIONARY_TOL``, whose comment
    explains why that threshold is what makes this sound on unbounded columns.
    """
    total = _ZERO
    for j in cols:
        gj = grad[j]
        if not math.isfinite(gj):
            # #1491: an infinite/undefined slope gives no first-order bound.
            return _ZERO, False
        if gj == 0:
            continue
        target = float(lb[j] if gj > 0 else ub[j])
        if _is_open(target):
            if abs(gj) < _STATIONARY_TOL:
                continue
            return _ZERO, False
        total += Fraction(gj) * (Fraction(target) - Fraction(float(x_ref[j])))
    return total, True


class LagrangianBound(NamedTuple):
    """``f(z) >= const + slope.z[master]`` on the feasible set, and ``f >= floor`` on it.

    ``const`` is None when no finite bound exists: the box is open in a descent
    direction, or a rounding error could not be bounded. ``floor`` likewise.
    """

    const: Optional[Fraction]
    floor: Optional[Fraction]
    #: The master slope the cut carries, in doubles; None with ``const``.
    slope: Optional[np.ndarray] = None


class LagrangianBounder:
    """Builds :class:`LagrangianBound` at recourse points of one model."""

    def __init__(
        self,
        evaluator: Any,
        objective: Any,
        master_cols: np.ndarray,
        recourse_cols: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
    ):
        self._ev = evaluator
        self._mcols = [int(j) for j in master_cols]
        self._scols = [int(j) for j in recourse_cols]
        #: The box with its open sides closed by the rows, where they close them.
        self.lb, self.ub = close_open_sides(evaluator, lb, ub)
        self._rows = exact_affine_rows(evaluator) if evaluator.n_constraints else {}
        self._objective = (
            None if objective is None else exact_affine_objective(evaluator, objective)
        )

    def bound(
        self,
        p: np.ndarray,
        v: float,
        grad: np.ndarray,
        mu: Optional[np.ndarray],
        g: Optional[np.ndarray],
        jac: Any,
    ) -> LagrangianBound:
        """The bound at ``p`` from the evaluator's ``v``, ``grad``, ``g`` and ``jac`` there.

        ``mu`` is None when there are no usable multipliers (then ``L = f``).
        """
        n = p.size
        errors = TangentErrors(self._ev, p, (self.lb, self.ub))
        tol = _CHARGE_TOL * max(1.0, abs(v))

        # The objective: value at p, slope, and the evaluator's error in both.
        slope = [_ZERO] * n
        if self._objective is not None:
            c, c0 = self._objective
            value = Fraction(c0) + exact_dot(c, p)
            charge = _ZERO
        else:
            c = grad
            value = Fraction(v)
            err = errors.slack(None, v, grad, tol=tol)
            if not math.isfinite(err):
                return LagrangianBound(None, None)
            charge = Fraction(err)
        for j in np.flatnonzero(c).tolist():
            slope[j] = Fraction(float(c[j]))
        floor = self._floor(value - charge, slope, p)

        if mu is not None and g is not None:
            affine = [_ZERO] * n
            for i in np.flatnonzero(mu).tolist():
                m_i = Fraction(float(mu[i]))
                if i in self._rows:
                    cols, coef, constant = self._rows[i]
                    value += m_i * Fraction(constant)
                    into = affine
                else:
                    row = self._jac_row(jac, i)
                    cols = np.flatnonzero(row)
                    coef = row[cols]
                    # A cheap bound is fine only while |mu_i| times it is negligible.
                    err = errors.slack(i, float(g[i]), row, tol=tol / max(1.0, abs(float(mu[i]))))
                    if not math.isfinite(err):
                        return LagrangianBound(None, floor)
                    charge += abs(m_i) * Fraction(err)
                    value += m_i * Fraction(float(g[i]))
                    into = slope
                for j, a in zip(cols.tolist(), coef.tolist()):
                    into[j] += m_i * Fraction(a)
            for j, h in enumerate(affine):
                if h:
                    value += h * Fraction(float(p[j]))
                    slope[j] += h
            lagrangian_floor = self._floor(value - charge, slope, p)
            if lagrangian_floor is not None:
                floor = lagrangian_floor if floor is None else max(floor, lagrangian_floor)

        m_y, finite = _box_min_linear(slope, p, self._scols, self.lb, self.ub)
        if not finite:
            return LagrangianBound(None, floor)
        const = value - charge + m_y
        s = np.zeros(len(self._mcols))
        for k, j in enumerate(self._mcols):
            s[k] = self._cut_slope(slope[j], float(self.lb[j]), float(self.ub[j]))
            at = Fraction(float(p[j]))
            const -= Fraction(float(s[k])) * at
            # The cut carries the double s[k], not slope[j]: charge the difference over
            # the box. ``_cut_slope`` chose its sign so that the side it meets is finite.
            off = slope[j] - Fraction(float(s[k]))
            if off:
                side = float(self.lb[j] if off > 0 else self.ub[j])
                if _is_open(side):
                    return LagrangianBound(None, floor)
                const += off * (Fraction(side) - at)
        return LagrangianBound(const, floor, s)

    @staticmethod
    def _cut_slope(slope: Fraction, lo: float, hi: float) -> float:
        """``slope`` as a double; rounded down on a column open above, up on one open
        below, and to nearest on a bounded one or one open on both sides."""
        if _is_open(lo) == _is_open(hi):
            return float(slope)
        return round_down(slope) if _is_open(hi) else round_up(slope)

    def _floor(self, value: Fraction, slope: list, p: np.ndarray) -> Optional[Fraction]:
        low, finite = _box_min_linear(slope, p, range(p.size), self.lb, self.ub)
        return value + low if finite else None

    @staticmethod
    def _jac_row(jac: Any, i: int) -> np.ndarray:
        row = jac[i]
        dense = row.toarray() if hasattr(row, "toarray") else row
        return np.asarray(dense, dtype=np.float64).ravel()
