"""Convexity verdicts do not depend on the size of a row's coefficients.

``classify_fractional_epigraph_constraint`` compared a discriminant cubic in the
row's coefficients with ``-1e-10``, and ``classify_perspective_product`` accepted a
square's weight down to ``-1e-10``, so a nonconvex row or objective with small
coefficients was "convex" and the convex routes certified a false optimum. Same
family as #1660.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt import Model
from discopt._relax.convexity.patterns import (
    classify_fractional_epigraph_constraint,
    classify_perspective_product,
)
from discopt._relax.convexity.rules import classify_constraint, classify_expr
from discopt.validation.feasibility import verify_point

SCALES = (1.0, 1e-3, 2e-4, 1e-4, 1e-5, 1e-9, 2.0**-60, 1e6)


def _fractional(s, c0):
    m = Model()
    x = m.continuous("x", lb=0, ub=3)
    y = m.continuous("y", lb=-5, ub=5)
    m.subject_to(s * (x**2 + x + c0) <= s * (x + 1) * y)
    m.minimize(y - 1.3 * x)
    return m


@pytest.mark.parametrize("s", SCALES)
def test_fractional_epigraph_verdict_is_scale_invariant(s):
    # (x^2 + x + c0) / (x + 1) = x + c0 / (x + 1): convex iff c0 >= 0.
    for c0, convex in ((-1.0, False), (-1e-6, False), (0.0, True), (1.0, True)):
        m = _fractional(s, c0)
        assert classify_fractional_epigraph_constraint(m._constraints[0], m) is convex, c0
        if not convex:
            assert not classify_constraint(m._constraints[0], m)


def test_fractional_epigraph_reads_the_rhs():
    m = Model()
    x = m.continuous("x", lb=0, ub=3)
    y = m.continuous("y", lb=-5, ub=5)
    m.subject_to(x**2 + x - (x + 1) * y <= 0)
    con = m._constraints[0]
    assert classify_fractional_epigraph_constraint(con, m) is True
    con.rhs = 1.0  # x^2 + x - 1 over x + 1
    assert classify_fractional_epigraph_constraint(con, m) is False


@pytest.mark.requires_pounce
@pytest.mark.parametrize("s", [1.0, 2e-4, 1e-5])
def test_scaled_fractional_row_certifies_true_optimum(s):
    m = _fractional(s, -1.0)
    assert verify_point(m, np.array([3.0, 2.75])).ok
    r = m.solve(threads=1, time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-1.15, abs=1e-5)
    assert r.bound <= -1.15 + 1e-6


def _perspective(w, n, k):
    m = Model()
    x = m.continuous("x", lb=-n, ub=1.5 * n)
    z = m.continuous("L", lb=1, ub=2)
    m.minimize((w * (x / z) ** 2) * z + k * abs(w) * n * x)
    return m


@pytest.mark.parametrize("w", [-1.0, -5e-11, -(2.0**-34), -1e-300])
def test_perspective_negative_weight_is_not_convex(w):
    m = _perspective(w, 1.0, 0.0)
    product = m._objective.expression.left
    assert classify_perspective_product(product, m, classify_expr, {}) is None
    m = _perspective(-w, 1.0, 0.0)
    product = m._objective.expression.left
    assert classify_perspective_product(product, m, classify_expr, {}) is not None


@pytest.mark.requires_pounce
def test_perspective_negative_weight_bound():
    w, n, k = -5e-11, 1e6, 0.3
    m = _perspective(w, n, k)
    truth = min(w * x * x / z + k * abs(w) * n * x for x in (-n, 1.5 * n) for z in (1, 2))
    r = m.solve(threads=1, time_limit=30)
    assert r.bound is None or not r.bound_valid or r.bound <= truth + 1e-6 * abs(truth)
    assert r.objective == pytest.approx(truth, rel=1e-5)
