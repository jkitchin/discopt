"""Variables declared without bounds: their multipliers, and bounds for terms over them.

Found in the slow tests before the release of 0.19: seven convex MINLPTests models reported a
multiplier of 1e-10 on a bound that is 1e20 away, and `min x e^x + cos y + z^3 - z^2`, which
0.18 proved, had no bound at any node.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solver import _without_bound_residue

pytestmark = [pytest.mark.smoke, pytest.mark.requires_rust_solver]


def test_a_residue_on_a_far_bound_is_no_multiplier():
    m = dm.Model("residue")
    m.continuous("free")
    m.continuous("held", lb=1.0, ub=4.0)
    m.continuous("above", lb=0.0)
    m.minimize(0.0 * m._variables[0])
    x = np.array([3.0, 1.0, 2.0])
    lower, upper = _without_bound_residue(
        m, x, np.array([4e-10, 0.7, 3e-9]), np.array([2e-10, 0.0, 1e-3])
    )
    # 3e-9 at a distance of 2 is within complementary slackness, and a multiplier of 1e-3
    # is no residue wherever its bound is.
    assert lower.tolist() == [0.0, 0.7, 3e-9]
    assert upper.tolist() == [0.0, 0.0, 1e-3]


@pytest.mark.parametrize("linear", [False, True])
def test_no_multiplier_on_a_bound_that_was_not_declared(linear):
    m = dm.Model("undeclared")
    x, y = m.continuous("x"), m.continuous("y")
    m.subject_to(x + y <= 5, name="a")
    m.subject_to(2 * x - y <= 3, name="b")
    m.subject_to(3 * x + 9 * y >= -10, name="c")
    m.subject_to(10 * x - y >= -20, name="d")
    m.subject_to(-x + 2 * y <= 8, name="e")
    m.minimize(x if linear else (x - 1) ** 2 + (y - 2) ** 2)
    r = m.solve(time_limit=30)
    assert r.status == "optimal"
    for side in (r.bound_duals_lower, r.bound_duals_upper):
        assert side is not None and {k: float(v) for k, v in side.items()} == {"x": 0.0, "y": 0.0}


def _powers(m, x, y, z):
    m.minimize(x * dm.exp(x) + dm.cos(y) + z**3 - z**2)
    return -1.0 / math.e - 1.0


def _scaled(m, x, y, z):
    m.minimize(-z * dm.exp(-z) + y**2)
    return -1.0 / math.e


def _mixed(m, x, y, z):
    m.minimize(dm.exp(x) + x**4 - x**2 / 2 + (y - 1) ** 2)
    v = np.linspace(-2, 2, 400001)
    return float((np.exp(v) + v**4 - v**2 / 2).min())


@pytest.mark.parametrize("build", [_powers, _scaled, _mixed])
def test_an_objective_over_open_variables_has_a_bound(build):
    m = dm.Model("open")
    x, y = m.continuous("x"), m.continuous("y")
    z = m.continuous("z", lb=1.0)
    best = build(m, x, y, z)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    assert r.bound <= best + 1e-6 and abs(r.objective - best) <= 1e-4
    assert r.node_count <= 5


@pytest.mark.parametrize("solver", [None, "rust"])
@pytest.mark.parametrize("scale", [0.1, 0.3, 0.5, 3.0])
def test_a_scale_in_the_power_stays_out_of_the_range(scale, solver):
    """``(c x)^4 e^(-(c x)^2)`` is ``c^4`` times a column, and the column had the range of the
    whole product: with ``c < 1`` that cuts the optimum off (review of #2993, where the first
    of these models was "optimal" at 0)."""
    checked = 0
    for end in (1.0, 10.0):
        m = dm.Model("scaled")
        x = m.continuous("x", lb=-end, ub=end)
        m.minimize(-((scale * x) ** 4) * dm.exp(-((scale * x) ** 2)))
        top = min((scale * end) ** 2, 2.0)  # `t^2 e^-t` is largest at `t = 2`
        best = -(top**2) * math.exp(-top)
        r = m.solve(time_limit=30) if solver is None else m.solve(time_limit=30, solver=solver)
        assert r.status == "optimal" and r.gap_certified
        assert r.bound <= best + 1e-9 and abs(r.objective - best) <= 1e-6
        checked += 1
    assert checked == 2
