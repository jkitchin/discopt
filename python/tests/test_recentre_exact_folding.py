"""Recentring folds constants exactly, or refuses the model (#2740, second half).

``x**2 - (k+3)*x + (3k - 1) <= 0`` on ``x in [k, k+1]``, ``k = 2**28 + 3``, is exactly
``-1`` at ``x = k``. The pass folded ``-(k+3)*(z+k) + (3k - 1)`` in binary64, which moved
the row to ``+1`` there, and the solve certified ``infeasible``.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from discopt import Model
from discopt.modeling import _recentre as R
from discopt.validation.feasibility import verify_point

K = 2**28 + 3


def _model(integer: bool, maximize: bool) -> Model:
    m = Model("fold")
    x = (m.integer if integer else m.continuous)("x", lb=K, ub=K + 1)
    m.subject_to(x**2 - (K + 3) * x + 3 * K - 1 <= 0)
    if maximize:
        m.maximize(-x)
    else:
        m.minimize(x)
    return m


@pytest.mark.parametrize("integer", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
def test_a_rounded_fold_does_not_certify_infeasible(integer, maximize):
    m = _model(integer, maximize)
    assert verify_point(m, np.array([float(K)])).ok  # the model is feasible
    with pytest.raises(R.RecentreUnsupported, match="not representable"):
        R.recentre(m)
    r = m.solve(threads=1, time_limit=20)
    assert r.status != "infeasible"
    if r.gap_certified:
        assert r.objective == pytest.approx(-K if maximize else K, abs=1.0)


def test_an_infeasible_control_is_not_reported_feasible():
    m = Model("infeasible")
    x = m.continuous("x", lb=K, ub=K + 1)
    m.subject_to(x**2 - (K + 3) * x + 3 * K + 100 <= 0)
    m.maximize(-x)
    assert m.solve(threads=1, time_limit=20).status not in ("optimal", "feasible")


def test_a_cancelling_fold_is_exact():
    """Partial sums that are not doubles cancel to one that is: nothing is refused, and
    the constant is right where binary64 folding gives 1 too few."""
    c = 2.0**53
    m = Model("cancel")
    x = m.continuous("x", lb=1e6, ub=1e6 + 1)
    m.subject_to(((x + c) + 1.0) - c <= 1e6 + 2)
    m.minimize(x)
    rc = R.recentre(m)
    assert rc is not None
    terms = rc.model._constraints[0].body.terms
    const = [float(t.value) for t in terms if isinstance(t, R.Constant)]
    assert const == [1e6 + 1.0 - (1e6 + 2)]


def test_a_decimal_coefficient_still_recentres():
    """``0.1 * 1e6`` is not exact over the double 0.1; its rounding (1e-11) is far under
    :data:`FOLD_TOL`, and refusing it would switch the pass off for most models."""
    m = Model("decimal")
    x = m.continuous("x", lb=1e6, ub=1e6 + 1)
    m.subject_to(0.1 * x + 0.7 * x <= 8e5 + 0.4)
    m.minimize(-x)
    assert R.recentre(m) is not None
    r = m.solve(threads=1, time_limit=20)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-(1e6 + 0.5), abs=1e-4)


def test_an_objective_offset_is_rounded_but_the_same_product_is_refused():
    """``-12 (c + 7.3) y`` folds an offset near 1.2e11 that rounds by about 3e-6. Added
    to the objective it moves no optimal point; multiplied by a variable, or in a row,
    it is an approximation and refuses the model."""
    c = 1e5 + 0.5

    def model(kind: str) -> Model:
        m = Model(kind)
        y = m.continuous("y", lb=c, ub=c + 20)
        w = m.continuous("w", lb=0, ub=1)
        t = 12 * (c + 7.3) * y
        if kind == "offset":
            m.minimize(w - t)
        elif kind == "product":
            m.minimize(w * t)
        elif kind == "both":  # one shared node, once as an offset and once multiplied
            m.minimize(t + w * t)
        else:
            m.subject_to(w - t <= 0)
            m.minimize(w)
        return m

    assert R.recentre(model("offset")) is not None
    for kind in ("product", "both", "row"):
        with pytest.raises(R.RecentreUnsupported, match="not representable"):
            R.recentre(model(kind))


def test_the_fold_tolerance_is_on_the_whole_row():
    """Each rounded coefficient moves the row by less than :data:`FOLD_TOL`; enough of
    them together move it by more, and the model is refused."""

    def model(n: int) -> Model:
        m = Model("long")
        x = m.continuous("x", lb=1e6, ub=1e6 + 1)
        y = m.continuous("y", shape=(n,), lb=0, ub=1e8)
        m.subject_to(sum((0.1 * y[i] + 0.7 * y[i] for i in range(n)), x) <= 2e6)
        m.minimize(x)
        return m

    one = abs(Fraction(0.1) + Fraction(0.7) - Fraction(float(Fraction(0.1) + Fraction(0.7))))
    assert 0 < one * 10**8 < R.FOLD_TOL < 50 * one * 10**8
    assert R.recentre(model(1)) is not None
    with pytest.raises(R.RecentreUnsupported, match="not representable"):
        R.recentre(model(50))


def test_a_rounded_coefficient_on_an_open_variable_is_refused():
    def model(ub: float) -> Model:
        m = Model("open")
        x = m.continuous("x", lb=1e6, ub=1e6 + 1)
        y = m.continuous("y", lb=0, ub=ub)
        m.subject_to(x + 0.1 * y + 0.7 * y <= 2e6)
        m.minimize(x)
        return m

    assert R.recentre(model(10.0)) is not None
    with pytest.raises(R.RecentreUnsupported, match="not representable"):
        R.recentre(model(np.inf))


def test_exact_operations_agree_with_rationals():
    rng = np.random.default_rng(0)
    vals = [float(v) for v in rng.integers(-50, 50, 12)]
    vals += [0.1, 1 / 3, 2.0**53, 2.0**53 + 2, 1e-300, 5e-324, -1e300, 2.0**-30, 1.0, -1.0]
    n = inexact = 0
    for a in vals:
        for b in vals:
            fa, fb = Fraction(a), Fraction(b)
            got = [(R._add(a, b), fa + fb), (R._mul(a, b), fa * fb)]
            if b != 0.0:
                got.append((R._div(a, b), fa / fb))
            for g, want in got:
                if isinstance(g, float) and not np.isfinite(g):
                    continue
                assert Fraction(g) == want, (a, b)
                n += 1
                inexact += isinstance(g, Fraction)
    assert n > 1000 and inexact > 100
