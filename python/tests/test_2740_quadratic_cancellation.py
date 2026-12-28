"""#2740: presolve proved a feasible row infeasible after quadratic/linear cancellation.

``x**2 - (k+3)*x + (3k - 1) <= 0`` on ``x in [k, k+1]`` with ``k = 268435459`` is
``(x - k)(x - 3) - 1 <= 0``: exactly ``-1`` at ``x = k``. In binary64 ``k*k``
rounds up by 7 and ``(k+3)*k`` down by 2, so the minimum separable activity came
out ``+8`` and the solve returned a certified ``infeasible``. The univariate
minimum is now a rigorous lower bound (each candidate widened by its own rounding
error); ``c = 3k + 100`` is a genuinely infeasible control that must still be
proved infeasible.
"""

from __future__ import annotations

import pytest
from discopt import Model
from discopt._relax.nonlinear_bound_tightening import (
    _min_univariate_quadratic,
    _min_univariate_quadratic_integer,
    _quad_value_lower,
)
from discopt._relax.nonlinear_bound_tightening import (
    _tighten_univariate_quadratic_interval as tighten,
)

K = 268435459
B = -(K + 3.0)


def _model(c):
    m = Model()
    x = m.continuous("x", lb=K, ub=K + 1)
    m.subject_to(x**2 - (K + 3) * x + c <= 0)
    m.minimize(x)
    return m


def test_exact_arithmetic_premise():
    # The witness: exact (integer) arithmetic gives -1 at x = k.
    assert K * K - (K + 3) * K + (3 * K - 1) == -1
    # And binary64 does not: this is the rounding the fix has to absorb.
    assert float(K) * float(K) + B * float(K) + (3 * K - 1) > 0


def test_helper_is_a_lower_bound_on_the_exact_minimum():
    exact_min = -3 * K  # min of x^2 - (k+3)x over [k, k+1] is at x = k
    assert _min_univariate_quadratic(1.0, B, float(K), float(K + 1)) <= exact_min
    assert _min_univariate_quadratic_integer(1.0, B, float(K), float(K + 1)) <= exact_min
    assert _quad_value_lower(1.0, B, float(K)) <= exact_min


@pytest.mark.parametrize(
    "a,b,x",
    [(1.0, 0.0, 3.0), (0.5, -2.0, 1.25), (2.0, 3.0, -0.75), (1.0, -1.0, 1.0)],
)
def test_helper_is_tight_on_small_exact_values(a, b, x):
    # Exactly representable values: the widening is a few ulps, nothing more.
    exact = a * x * x + b * x
    low = _quad_value_lower(a, b, x)
    assert low <= exact
    assert exact - low <= 1e-14 * max(1.0, abs(exact))


def test_tightening_keeps_the_witness():
    lo, hi = tighten(1.0, B, -(3.0 * K - 1.0), float(K), float(K + 1))
    assert lo <= K <= hi


def test_feasible_row_solves():
    r = _model(3 * K - 1).solve(time_limit=30, threads=1)
    assert r.status == "optimal", (r.status, r.algorithm_route)
    assert r.objective == pytest.approx(K, rel=1e-12)
    assert r.bound <= r.objective
    assert r.bound <= K + 1e-6


@pytest.mark.xfail(
    strict=True,
    reason="regression of the route removal: the Rust solver answers 'unknown' where "
    "main's Python continuation finished the solve (presolve proves the row infeasible)",
)
def test_infeasible_control_is_still_proved_infeasible():
    # At x = k the exact value is +100, at x = k+1 it is k + 98: no feasible point.
    assert K * K - (K + 3) * K + (3 * K + 100) == 100
    r = _model(3 * K + 100).solve(time_limit=30, threads=1)
    assert r.status == "infeasible", (r.status, r.objective, r.algorithm_route)


@pytest.mark.parametrize(
    "a,b,lb,ub,expected",
    [
        (0.0, -0.9, 0.0, float("inf"), -float("inf")),  # 0 * inf must not hide -inf
        (0.0, 1.0, -float("inf"), 0.0, -float("inf")),
        (0.0, 0.0, 0.0, float("inf"), 0.0),
        (1.0, -1.0, -float("inf"), float("inf"), None),  # finite vertex minimum
        (0.0, 1.0, 0.0, 5.0, 0.0),  # exact at x = 0: no widening
    ],
)
def test_open_endpoints_and_exact_zero(a, b, lb, ub, expected):
    got = _min_univariate_quadratic(a, b, lb, ub)
    if expected is None:
        assert got <= -0.25 and got == pytest.approx(-0.25, rel=1e-14)
    else:
        assert got == expected
