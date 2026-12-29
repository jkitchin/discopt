"""Rows that hold one by one and not together, where a value is near its pole.

``t == x + y + z`` holds within the tolerance at ``z = 2e-15, t = 1e-15``, and there
``z / t`` is 2. No point of the model has ``z > t``, yet every route certified such a point as
the optimum of a model without a solution (performance-plan section 288).
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.validation.feasibility import pole_check, undecided_near_a_pole, verify_point


def _unit(m, names):
    return tuple(m.continuous(n, lb=0, ub=1) for n in names)


def _sum_with_weights():
    m = dm.Model("covered")
    x, y, z, t = _unit(m, "xyzt")
    m.subject_to(t == x + y + z)
    m.subject_to(z / t >= 2)
    m.minimize(x + y + z)
    return m, [0.0, 0.0, 2e-15, 1e-15]


def _numerator_with_a_minus():
    m = dm.Model("minus")
    x, y, z = _unit(m, "xyz")
    t = m.continuous("t", lb=0, ub=3)
    m.subject_to(t == x + y + z)
    m.subject_to(x >= y)
    m.subject_to((z - 0.5 * y) / t >= 2)
    m.minimize(x + y + z)
    return m, [0.0, 0.0, 2e-15, 1e-15]


def _inequality():
    m = dm.Model("inequality")
    x, t = _unit(m, "xt")
    m.subject_to(x / t == 2)
    m.subject_to(x <= t)
    m.minimize(t)
    return m, [2e-15, 1e-15]


def _logarithms():
    m = dm.Model("logarithms")
    z, t = _unit(m, "zt")
    m.subject_to(dm.log(z) - dm.log(t) >= 1)
    m.subject_to(z <= t)
    m.minimize(t + z)
    return m, [3e-15, 1e-15]


def _pole_at_another_place():
    m = dm.Model("shifted")
    z = m.continuous("z", lb=0, ub=1)
    y = m.continuous("y", lb=0.6, ub=1)
    m.subject_to(z / (y - 0.6) >= 2)
    m.subject_to(z <= y - 0.6)
    m.minimize(y + z)
    return m, [2 * ((0.6 + 1e-12) - 0.6), 0.6 + 1e-12]


def _logarithms_at_another_place():
    m = dm.Model("shifted logarithms")
    z = m.continuous("z", lb=0, ub=1)
    y = m.continuous("y", lb=3, ub=9)
    m.subject_to(dm.log(z) - dm.log(y - 3) >= 1)
    m.subject_to(z <= y - 3)
    m.minimize(y + z)
    return m, [(3 + 1e-9) - 3, 3 + 1e-9]  # the second row holds, and the first misses by 1


def _vectors():
    m = dm.Model("vectors")
    x = m.continuous("x", shape=(3,), lb=0, ub=1)
    t = m.continuous("t", shape=(3,), lb=0, ub=1)
    m.subject_to(x / t == 2)
    m.subject_to(x <= t)
    m.minimize(dm.sum(t))
    return m, [2e-15] * 3 + [1e-15] * 3


NO_SOLUTION = [
    _sum_with_weights,
    _numerator_with_a_minus,
    _inequality,
    _logarithms,
    _pole_at_another_place,
    _logarithms_at_another_place,
    _vectors,
]


@pytest.mark.parametrize("build", NO_SOLUTION)
def test_verify_point_judges_the_rows_together(build):
    m, near = build()
    verdict = verify_point(m, near, with_objective=True)
    assert not verdict.ok
    assert "near a pole" in verdict.reason


@pytest.mark.parametrize("options", [{}, {"solver": "bb"}], ids=["default", "bb"])
@pytest.mark.parametrize("build", NO_SOLUTION[:-1])
def test_no_point_of_a_model_without_a_solution(build, options):
    m, _near = build()
    r = m.solve(time_limit=2, **options)
    assert r.x is None and r.objective is None
    assert r.status not in ("optimal", "feasible", "error")
    assert r.status == "infeasible" or not r.gap_certified


def test_a_small_divisor_is_no_fault():
    """The points of the model next to the pole pass, and one of them is its optimum."""
    m = dm.Model("small")
    z, t = _unit(m, "zt")
    m.subject_to(z <= t)
    m.subject_to(z / t >= 0.5)
    m.minimize(t + z)
    passed = [verify_point(m, [0.75 * 0.5**k, 0.5**k]).ok for k in range(1, 60)]
    assert len(passed) == 59 and all(passed)

    m = dm.Model("optimum")
    z, t = _unit(m, "zt")
    m.subject_to(t >= 1e-7)
    m.subject_to(z / t >= 0.5)
    m.minimize(1e6 * (t + z))
    for options in ({}, {"solver": "bb"}):
        r = m.solve(time_limit=10, **options)
        assert r.status == "optimal" and r.gap_certified
        assert r.objective == pytest.approx(0.15, rel=1e-3)


def test_the_check_is_built_only_where_a_value_can_be_infinite():
    m = dm.Model("polynomial")
    x, y = _unit(m, "xy")
    m.subject_to(x * y + x**2 / 4 >= 0.1)
    m.minimize(dm.exp(x) + y)
    assert pole_check(m, make_evaluator(m)) is None

    m, near = _vectors()
    evaluator = make_evaluator(m)
    check = pole_check(m, evaluator)
    assert check.shape == (6, 6)
    assert pole_check(m, evaluator) is check
    x = np.array(near)
    why = undecided_near_a_pole(m, evaluator, x, np.zeros(6), np.ones(6))
    assert "near a pole" in why
    assert undecided_near_a_pole(m, evaluator, x + 0.25, np.zeros(6), np.ones(6)) is None
