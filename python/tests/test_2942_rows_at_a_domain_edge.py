"""``verify_point`` at the edge of a function's domain (#2942).

A row may miss by ``ABS_TOL`` times its scale, and the scale has the products ``|J_ij x_j|``:
a relative move of ``ABS_TOL`` in ``x_j`` closes such a miss, by the tangent. At the edge of a
domain the tangent is steep and says nothing: at ``x0 + x1 = 1e-9`` the slope of
``log(x0 + x1)`` is 1e9, and a row that asks for -1 was held to 2000 where the value is -20.7.
The spatial routes certified such points as optimal.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation.exact import range_where_defined
from discopt.validation.feasibility import verify_point

BOX = 3.0


def _model(row, n=2, lb=-BOX, ub=BOX, integer=False):
    m = dm.Model("edge")
    x = (m.integer if integer else m.continuous)("x", shape=n, lb=lb, ub=ub)
    m.subject_to(row(x))
    m.minimize(x[0])
    return m


@pytest.mark.parametrize(
    "row, point",
    [
        (lambda x: dm.log(x[0] + x[1]) >= -1.01, [2 + 1e-9, -2.0]),
        (lambda x: dm.log(x[0] + x[1]) * x[0] >= -1.01, [2 + 1e-9, -2.0]),
        (lambda x: (x[0] + x[1]) ** 0.3 >= 1, [2 + 1e-9, -2.0]),
        (lambda x: dm.sqrt(x[0] + x[1]) * x[0] >= 1, [2 + 2**-50, -2.0]),
        (lambda x: -dm.log(x[0] + x[1]) <= 1.01, [2 + 1e-9, -2.0]),
        (lambda x: dm.log(x[0] + x[1]) == -1.01, [2 + 1e-9, -2.0]),
    ],
    ids=["log", "log times x", "power", "sqrt times x", "log below", "log equal"],
)
def test_a_point_out_of_reach_of_its_row_is_refused(row, point):
    r = verify_point(_model(row), np.array(point))
    assert not r.ok and "row 0" in r.reason, r


@pytest.mark.parametrize(
    "row, point",
    [
        # sqrt(1e-9) is 3e-5, and 0 is within the move of 2e-6 of x0.
        (lambda x: dm.sqrt(x[0] + x[1]) <= 0, [2 + 1e-9, -2.0]),
        # The logarithm goes from -13 to -oo in the move.
        (lambda x: dm.log(x[0] + x[1]) <= -30, [2 + 1e-9, -2.0]),
        # No edge in reach: a slope of 1e4 that is right to the size of the move.
        (lambda x: dm.exp(4 * x[0]) + x[1] <= np.exp(10.0), [2.5 + 1e-8, 0.0]),
        (lambda x: 1 / x[0] + x[1] <= 1e4, [1e-4 * (1 - 1e-9), 0.0]),
        # Polynomials keep the verdict of the tangent.
        (lambda x: 1e6 * x[0] ** 2 + x[1] <= 4e6, [2 + 1e-8, 0.0]),
        (lambda x: 1e6 * x[0] + x[1] <= 2e6, [2 + 1e-7, 0.0]),
    ],
    ids=["sqrt", "log", "exp", "reciprocal", "square", "linear"],
)
def test_a_point_within_reach_of_its_row_is_kept(row, point):
    r = verify_point(_model(row), np.array(point))
    assert r.ok, r


def test_an_integer_does_not_move():
    """``log(x0 + x1 - 3 + 1e-9)`` at ``x0 + x1 = 3``: the next integers give 0 or no value."""
    m = _model(lambda x: dm.log(x[0] + x[1] - 3 + 1e-9) >= -1.01, integer=True)
    assert not verify_point(m, np.array([1.0, 2.0])).ok
    assert verify_point(m, np.array([2.0, 2.0])).ok


# name -> (row, objective, optimum), the optimum by a grid refined around its best point
_CERTIFIED_WRONG = {
    "sqrt": (
        lambda x: dm.sqrt(x[0] - x[1] + x[2] + 3.3) * x[0] + 0.3 * x[1] >= 2.26,
        lambda x: 0.8 * x[0] - 0.3 * x[1] + 0.3 * x[2] - 0.06 * x[0] * x[1],
        3,
        -0.26345,
    ),
    "log": (
        lambda x: dm.log(-2 * x[0] - x[1] + 1.9) * x[0] >= -1.01,
        lambda x: -0.4 * x[0] + 1.7 * x[1] + 0.16 * x[0] * x[1],
        2,
        -6.98165,
    ),
}


@pytest.mark.parametrize(
    "route",
    [{}, {"lp_spatial": True}, {"solver": "bb"}],
    ids=["default", "lp_spatial", "bb"],
)
@pytest.mark.parametrize("name", sorted(_CERTIFIED_WRONG))
def test_no_route_certifies_a_point_past_its_row(name, route):
    """They certified -2.976 and -7.256."""
    row, objective, n, optimum = _CERTIFIED_WRONG[name]
    m = dm.Model(name)
    x = m.continuous("x", shape=n, lb=-BOX, ub=BOX)
    m.subject_to(row(x))
    m.minimize(objective(x))
    r = m.solve(time_limit=40, **route)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    assert r.objective == pytest.approx(optimum, abs=1e-3)
    assert r.bound <= optimum + 1e-4


_BODIES = {
    "log": lambda x, f: f.log(x[0] + x[1]) * x[0],
    "sqrt": lambda x, f: f.sqrt(x[0] + x[1]) - x[1],
    "power": lambda x, f: (x[0] + x[1]) ** 1.5 + x[0],
    "root of a reciprocal": lambda x, f: (x[0] + x[1]) ** -0.5 * x[1],
    "u log u": lambda x, f: (x[0] + x[1]) * f.log(x[0] + x[1]),
    "log1p": lambda x, f: f.log1p(x[0] * x[1]) + x[0],
    "nested": lambda x, f: f.log(f.sqrt(x[0] + x[1]) - x[0]),
}


@pytest.mark.parametrize("name", sorted(_BODIES))
def test_the_range_where_a_row_has_a_value_holds_every_value(name):
    body = _BODIES[name]
    m = dm.Model("range")
    x = m.continuous("x", shape=2, lb=-BOX, ub=BOX)
    m.minimize(x[0])
    g = np.random.default_rng(2942)
    checked = 0
    for _ in range(40):
        c, w = g.uniform(-BOX, BOX, 2), 10.0 ** g.uniform(-7, 0.3, 2)
        c[1] = -c[0] if g.random() < 0.5 else c[1]  # across the line where the domain ends
        lo, hi = np.maximum(c - w, -BOX), np.minimum(c + w, BOX)
        got = range_where_defined(m, body(x, dm), lo, hi)
        with np.errstate(all="ignore"):
            v = body(g.uniform(lo, hi, (2000, 2)).T, np)
        v = v[np.isfinite(v)]
        if got is None or not v.size:
            continue
        slack = 1e-12 * (1 + np.abs(v).max())
        assert float(got[0]) - slack <= v.min() and v.max() <= float(got[1]) + slack
        checked += 1
    assert checked >= 10
