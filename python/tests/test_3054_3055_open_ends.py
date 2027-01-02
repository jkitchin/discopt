"""Models whose variables have no bounds (#3054, #3055).

Their best points may be 1e15 and more away, where what 1/3 is off by decides, so each claim is
judged in exact arithmetic on the numbers as they are stored.
"""

import math
from fractions import Fraction

import discopt.modeling as dm
import pytest

pytestmark = [pytest.mark.smoke, pytest.mark.requires_rust_solver]

INF = math.inf
THIRD = 1 / 3


def value(a, x):
    return sum(Fraction(p) * Fraction(q) for p, q in zip(a, x))


def milp(c, rows, b, lo, hi, whole):
    """``min c x`` over ``rows x >= b``."""
    m = dm.Model("milp")
    x = [
        (m.integer if w else m.continuous)(f"x{j}", lb=low, ub=high)
        for j, (w, low, high) in enumerate(zip(whole, lo, hi))
    ]
    for a, rhs in zip(rows, b):
        m.subject_to(sum(k * v for k, v in zip(a, x) if k) >= rhs)
    m.minimize(sum(k * v for k, v in zip(c, x) if k))
    return m


@pytest.mark.parametrize("bend", ["sin", "line"])
def test_a_point_that_misses_its_rows_proves_no_value(bend):
    """It was "proved" to be worth 6.568e15, at a point that misses a row by 4.6."""
    m = dm.Model("rows")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-INF, ub=INF)
    z = m.continuous("z", lb=0, ub=INF)
    m.subject_to(THIRD * y + z + (dm.sin(3 * x) if bend == "sin" else x / 2) == 6)
    m.subject_to(y + 3 * z >= 10.5)
    m.maximize(-0.7 * y - 2 * z)
    r = m.solve(time_limit=2)
    best = 6305039478318679.0  # where the sine, or x / 2, is 1, in exact arithmetic
    if r.bound is not None:
        assert r.bound >= best * (1 - 1e-9)
    if r.status == "optimal" or r.gap_certified:
        assert r.objective == pytest.approx(best, rel=1e-4)
        own = value([THIRD, 1], [r.value(y), r.value(z)])
        assert 5 - 1e-4 <= own <= 7 + 1e-4


@pytest.mark.parametrize("order", [(2, 0, 1, 3), (0, 1, 2, 3)])
def test_a_cut_on_variables_without_bounds_gives_no_false_bound(order):
    """Cuts with coefficients 3e-15 off gave a bound of 3.0197 in the first order, that of the
    issue. The point here is better."""
    c = [0.9333333333333333, 0.3111111111111111, 1.2666666666666666, 0.09999999999999999]
    rows = [[1, THIRD, 2, 0.3], [0.3, 0.1, 0.3, 0]]
    b = [5.566666666666666, 0.5999999999999999]
    far = [-3002399000980393, 9007197002941173, 3.7222222916666667, 1]
    assert all(value(a, far) >= Fraction(rhs) for a, rhs in zip(rows, b))
    lo, hi, whole = [-INF, -3, -3, -3], [4, INF, 4, 5], [1, 1, 0, 1]
    c, lo, hi, whole, far, *rows = ([v[j] for j in order] for v in (c, lo, hi, whole, far, *rows))
    m = milp(c, rows, b, lo, hi, whole)
    r = m.solve(time_limit=3)
    assert r.bound <= float(value(c, far)) + 1e-9
    assert r.objective >= r.bound - 1e-6


# The costs are sums of the rows in tenths and thirds, and only nearly in binary numbers. So
# 4.525 is the best of small whole numbers in the first, and those near 1e14 reach 4.5.
NEARLY_LEVEL = {
    "better far out": (
        [0.30000000000000004, 5.0, -2.0, 1.3],
        [[1.0, 2.0, 1.0, 2.0], [-0.7, 3.0, -3.0, -0.7], [1.0, 3.0, -0.7, 3.0]],
        [-1.5, 6.0, -0.7999999999999998],
        [-INF, -INF, -INF, -4],
        [INF, INF, 4, INF],
        [1, 1, 1, 0],
        4.5,
    ),
    "best near 0": (
        [0.7666666666666667, 0.0, -0.5666666666666667, 0.14444444444444443],
        [[-1.0, 0.0, -0.7, -3.0], [-0.7, 0.0, -0.7, 0.1], [3.0, 0.0, -1.0, 0.3333333333333333]],
        [0.40000000000000036, 2.5999999999999996, -6.666666666666667],
        [-3, -INF, -INF, -INF],
        [INF, INF, 5, INF],
        [1, 0, 1, 1],
        -116 / 90,
    ),
}


@pytest.mark.parametrize("name", NEARLY_LEVEL)
def test_integers_without_bounds_that_tie_only_nearly(name):
    *data, best = NEARLY_LEVEL[name]
    c, rows, b = data[:3]
    m = milp(*data)
    r = m.solve(time_limit=12)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(best, abs=1e-5)
    x = [float(r.x[f"x{j}"]) for j in range(4)]
    assert all(value(a, x) >= Fraction(rhs) - Fraction(1, 10**6) for a, rhs in zip(rows, b))
    assert float(value(c, x)) == pytest.approx(best, abs=1e-5)


def test_an_objective_without_end_at_a_pole():
    m = dm.Model("tan")
    x = m.continuous("x", lb=1, ub=2)
    m.minimize(dm.tan(x))
    r = m.solve(time_limit=10)
    assert r.status == "unbounded"
    assert r.bound is None


def test_an_objective_just_short_of_a_pole_has_a_bound():
    m = dm.Model("tan")
    x = m.continuous("x", lb=1, ub=1.5)
    m.maximize(dm.tan(x))
    r = m.solve(time_limit=10)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(math.tan(1.5), rel=1e-6)


def test_a_row_that_fails_far_out_bounds_the_model():
    m = dm.Model("max")
    y = m.continuous("y", lb=-INF, ub=INF)
    m.subject_to(dm.maximum(y, -6) + y >= -10)
    m.minimize(y)
    r = m.solve(time_limit=10)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(-5, abs=1e-5)

    m = dm.Model("log")
    x = m.continuous("x", lb=-INF, ub=INF)
    y = m.continuous("y", lb=-INF, ub=INF)
    m.subject_to(dm.log(y**2 + 1) - y >= -1)
    m.minimize(2 * x**2 - 2 * y)
    r = m.solve(time_limit=10)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(-7.34812, abs=1e-3)
