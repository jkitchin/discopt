"""``verify_point`` across a pole.

The allowance of a row, ``ABS_TOL`` times its scale, is what the row's tangent gains over a
relative move of ``ABS_TOL``. Across a pole the tangent says nothing: at ``u = -1.5e-7`` the
slope of ``x1 / u`` is 4e12, and a row that asks for 0.1 was held to -4e6, where the value is
-6.7e5. ``solver="bb"`` certified 2.0999998 for a model whose optimum is 4.185714 with it.
"""

from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation.exact import range_where_defined
from discopt.validation.feasibility import verify_point

BOX = 3.0
NEXT = 1e-7  # the distance from the pole


def _verdict(row, point):
    m = dm.Model("pole")
    x = m.continuous("x", shape=2, lb=-BOX, ub=BOX)
    m.subject_to(row(x))
    m.minimize(x[0])
    return verify_point(m, np.array(point))


#: Rows that hold on one side of the pole of ``u = x0 + x1`` and miss by far on the other.
_ROWS = {
    "reciprocal": lambda x: 1 / (x[0] + x[1]) >= 0.1,
    "quotient": lambda x: x[0] / (x[0] + x[1]) >= 0.1,
    "below": lambda x: -x[0] / (x[0] + x[1]) <= -0.1,
    "cube": lambda x: (x[0] + x[1]) ** -3 >= 0.1,
    "times": lambda x: x[0] * (x[0] + x[1]) ** -1 * dm.exp(x[1]) >= 0.1,
}


@pytest.mark.parametrize("name", sorted(_ROWS))
def test_a_point_on_the_wrong_side_of_a_pole_is_refused(name):
    wrong = _verdict(_ROWS[name], [2 - NEXT, -2.0])
    assert not wrong.ok and "row 0" in wrong.reason, wrong
    right = _verdict(_ROWS[name], [2 + NEXT, -2.0])
    assert right.ok, right


def test_an_equality_next_to_a_pole_is_refused():
    assert not _verdict(lambda x: x[0] / (x[0] + x[1]) == 0.1, [2 - NEXT, -2.0]).ok


def test_the_poles_of_tan():
    above, below = [np.pi / 2 + NEXT, 0.0], [np.pi / 2 - NEXT, 0.0]
    assert not _verdict(lambda x: dm.tan(x[0] + x[1]) >= 0.1, above).ok
    assert _verdict(lambda x: dm.tan(x[0] + x[1]) >= 0.1, below).ok
    assert not _verdict(lambda x: dm.tan(x[0] + x[1]) <= 0.1, below).ok
    assert _verdict(lambda x: dm.tan(x[0] + x[1]) <= 0.1, above).ok


def test_both_sides_of_an_even_power_hold():
    for point in ([2 - NEXT, -2.0], [2 + NEXT, -2.0]):
        assert _verdict(lambda x: (x[0] + x[1]) ** -2 >= 0.1, point).ok


@pytest.mark.parametrize("name", ["reciprocal", "quotient", "cube", "tan"])
def test_the_range_on_the_side_of_a_point_holds_every_value_there(name):
    """Of the points of the box, those the pole does not cut off from ``at``."""
    pole = np.pi / 2 if name == "tan" else 0.0
    body = {
        "reciprocal": lambda x, f: 1 / (x[0] + x[1]),
        "quotient": lambda x, f: x[0] / (x[0] + x[1]),
        "cube": lambda x, f: (x[0] + x[1]) ** -3 + x[1],
        "tan": lambda x, f: f.tan(x[0] + x[1]) * x[0],
    }[name]
    m = dm.Model("range")
    x = m.continuous("x", shape=2, lb=-BOX, ub=BOX)
    m.minimize(x[0])
    g = np.random.default_rng(2946)
    checked = 0
    for _ in range(60):
        at = g.uniform(-1.2, 1.2, 2)
        at[1] = pole - at[0] + g.choice([-1, 1]) * 10.0 ** g.uniform(-6, -2)
        w = 10.0 ** g.uniform(-6, -1, 2)
        lo, hi = at - w, at + w
        got = range_where_defined(m, body(x, dm), lo, hi, at=at)
        p = g.uniform(lo, hi, (2000, 2))
        p = p[(p.sum(axis=1) > pole) == (at.sum() > pole)]
        v = body(p.T, np)
        if got is None or not v.size:
            continue
        # An end next to the pole can be past the largest float.
        least, most, slack = map(Fraction, (v.min(), v.max(), 1e-9 * (1 + np.abs(v).max())))
        assert got[0] - slack <= least and most <= got[1] + slack
        checked += 1
    assert checked >= 30, checked


@pytest.mark.parametrize("route", [{}, {"solver": "bb"}], ids=["default", "bb"])
def test_no_route_certifies_a_point_across_the_pole(route):
    """``bb`` certified 2.0999998."""
    m = dm.Model("across")
    x = m.continuous("x", shape=3, lb=0.1, ub=3)
    u = x[0] + x[1] - 2
    m.subject_to(x[0] / u <= 0.7)
    m.subject_to(x[1] / u >= 0.1)
    m.minimize(x[0] + 2 * x[1])
    r = m.solve(time_limit=30, max_nodes=300, **route)
    optimum = 4.1857142857  # x0 = 0.1 and u = 1/7
    assert r.objective == pytest.approx(optimum, abs=1e-5)
    assert r.bound <= optimum + 1e-6
