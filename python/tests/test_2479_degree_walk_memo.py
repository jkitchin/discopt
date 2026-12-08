"""#2479: the post-solve incumbent repair re-walked the whole objective after the time limit.

``Model.solve`` asks ``_is_fast_linear_quadratic_family`` before the route; the
incumbent repair's ``AffineEvaluator.try_build`` asked it again and then walked the
objective's degree a third time, after the time limit and with no budget. On
``pb302055`` (~1.5M objective nodes) that was seconds of wall added to every solve
with an incumbent. The degree profile is now memoised per model structure, so one
solve walks the objective once. Bound-neutral: the answers are the same walks'.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import discopt.modeling.core as core
import pytest

pytestmark = pytest.mark.smoke


@pytest.fixture
def walks(monkeypatch):
    """Roots handed to ``_expression_degree``, in order."""
    roots = []
    real = core._expression_degree

    def counted(root):
        roots.append(root)
        return real(root)

    monkeypatch.setattr(core, "_expression_degree", counted)
    return roots


def _milp():
    m = dm.Model("milp")
    x = m.continuous("x", shape=(3,), lb=0, ub=10)
    y = m.binary("y")
    m.minimize(2 * x[0] + 3 * x[1] + x[2] + 4 * y)
    m.subject_to(x[0] + x[1] >= 1.5)
    m.subject_to(x[2] <= 8 * y)
    m.subject_to(x[2] >= 0.5)
    return m


def test_one_objective_walk_per_solve_with_an_incumbent(walks):
    m = _milp()
    obj = m._objective.expression
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve()
    assert r.status == "optimal" and r.x, "the solve must publish an incumbent"
    assert walks, "the probe never fired"
    n_obj = sum(root is obj for root in walks)
    # Before #2479: three (pre-route family check, try_build's family check,
    # try_build's objective degree).
    assert n_obj == 1, f"the objective was degree-walked {n_obj} times in one solve"


def test_memo_follows_structure():
    m = dm.Model("s")
    x = m.continuous("x", lb=-5, ub=5)
    z = m.continuous("z", lb=-5, ub=5)
    m.minimize(x + z)
    m.subject_to(x + z >= 1)
    assert core._is_fast_linear_quadratic_family(m)
    assert core._model_degree_profile(m) == (1, True)
    m.minimize(x * z)  # a new objective: quadratic, still the family
    assert core._model_degree_profile(m) == (2, True)
    m.minimize(x**3)  # cubic: out of the family
    assert not core._is_fast_linear_quadratic_family(m)
    m.minimize(x + z)
    assert core._is_fast_linear_quadratic_family(m)
    m.subject_to(x * z <= 2)  # a nonlinear row: out of the family
    assert not core._is_fast_linear_quadratic_family(m)
    assert core._model_degree_profile(m) == (1, False)


def test_body_replaced_in_place_is_a_miss():
    m = dm.Model("b")
    x = m.continuous("x", lb=-5, ub=5)
    m.minimize(x)
    m.subject_to(x >= 1)
    assert core._is_fast_linear_quadratic_family(m)
    m._constraints[0].body = x * x  # #2099: a body can be replaced in place
    assert not core._is_fast_linear_quadratic_family(m)


def test_answers_match_an_unmemoised_walk():
    m = dm.Model("q")
    x = m.continuous("x", shape=(2,), lb=-3, ub=3)
    m.minimize(x[0] * x[1] + x[0])
    m.subject_to(x[0] + x[1] <= 1)
    assert core._model_degree_profile(m) == core._walk_degree_profile(m) == (2, True)
