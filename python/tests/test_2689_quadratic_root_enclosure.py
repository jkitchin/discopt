"""#2689: univariate quadratic bound tightening lost the small root to cancellation.

``a*x^2 + b*x <= R`` with ``a = 2**-35, b = 2**22``: ``4aR`` is below half an ulp of
``b*b``, so the textbook upper root ``(-b + sqrt(D)) / (2a)`` came out 0 and
``x <= 1`` was tightened to ``x <= 0``; Model.solve certified 0 on a maximum of 1.
"""

import math

import pytest
from discopt import Model
from discopt._relax.nonlinear_bound_tightening import (
    _tighten_univariate_quadratic_interval as tighten,
)

B = 2.0**22
R = 4194305.000000005


@pytest.mark.parametrize("k", [35, 30])
def test_solve_returns_the_true_maximum(k):
    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(2.0**-k * x**2 + B * x <= B + 1)
    m.maximize(x)
    r = m.solve(threads=1)
    assert r.bound >= 1.0 - 1e-9
    assert r.objective == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "a,b,lb,ub",
    [
        (2.0**-35, B, 0.0, 1.0),
        (2.0**-35, B, 0.25, 1.0),
        (2.0**-35, -B, -1.0, 0.0),
        (3 * 2.0**-32, B, 0.0, 1.0),
    ],
)
def test_feasible_endpoint_survives(a, b, lb, ub):
    out = tighten(a, b, R, lb, ub)
    assert out == (lb, ub)


def _contains_roots(a, b, rhs, out):
    d = b * b + 4 * a * rhs  # exact enough for these well-conditioned probes
    lo = (-b - math.sqrt(d)) / (2 * a)
    hi = (-b + math.sqrt(d)) / (2 * a)
    return out[0] <= lo and out[1] >= hi


@pytest.mark.parametrize(
    "a,b,rhs",
    [
        (1.0, 0.0, 4.0),
        (1.0, 2.0, -0.999999),
        (2.0, -3.0, -1.0),
        (0.5, 7.0, -10.0),
        (1.0, 2.0, -1.0),
    ],
)
def test_enclosure_contains_the_roots_and_stays_tight(a, b, rhs):
    out = tighten(a, b, rhs, -100.0, 100.0)
    assert out is not None
    assert _contains_roots(a, b, rhs, out)
    d = b * b + 4 * a * rhs
    lo = (-b - math.sqrt(d)) / (2 * a)
    hi = (-b + math.sqrt(d)) / (2 * a)
    assert out[0] >= lo - 1e-12 * max(1.0, abs(lo)) - 1e-7
    assert out[1] <= hi + 1e-12 * max(1.0, abs(hi)) + 1e-7


def test_x_squared_le_4_tightens_to_minus_two_two():
    lo, hi = tighten(1.0, 0.0, 4.0, -10.0, 10.0)
    assert -2.0 - 1e-14 <= lo <= -2.0 and 2.0 <= hi <= 2.0 + 1e-14


def test_negative_discriminant_still_infeasible():
    assert tighten(1.0, 0.0, -1.0, -10.0, 10.0) is None
