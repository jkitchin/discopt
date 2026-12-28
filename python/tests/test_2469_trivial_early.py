"""#2469: the early trivial point, reported when the solve ends on a limit with none.

``solve_model`` is stubbed so the limit exit is deterministic: the 181-instance
measurement in the issue is what shows the setup really does spend the budget, and
this file only pins what ``Model.solve`` does with the point it verified up front.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("python_routes")


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    """The #2471 pass runs first and, when it finds a point, this mechanism does not
    run; the heuristics-first phase would report its own point. These tests exercise
    the trivial point alone, so both are off."""
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")


def _model(zero_feasible: bool = True) -> dm.Model:
    """Nonconvex MINLP whose zero point is feasible (or, if not, whose lb/ub points
    are also infeasible), so the trivial heuristic has exactly one answer."""
    m = dm.Model("t2469")
    x = m.continuous("x", lb=-2.0, ub=3.0)
    y = m.continuous("y", lb=-2.0, ub=3.0)
    z = m.integer("z", lb=0, ub=4)
    m.subject_to(x * y + dm.sin(x) * z <= 1.0)
    if zero_feasible:
        m.subject_to(x**2 + y**2 <= 5 + z)
    else:
        # x = 0.5 exactly is needed; none of 0, -2, 3 satisfies it.
        m.subject_to(x * x == 0.25)
        m.subject_to(x >= 0.0)
    m.minimize(x * y * z + dm.cos(y))
    return m


def _stub(monkeypatch, status: str = "time_limit", bound=None) -> list:
    calls: list = []

    def fake_solve_model(model, *args, **kwargs):
        calls.append(kwargs.get("time_limit"))
        r = dm.SolveResult(status=status)
        if bound is not None:
            r._set_bound(float(bound), valid=True, source="bnb_tree")
        return r

    monkeypatch.setattr(S, "solve_model", fake_solve_model)
    return calls


@pytest.fixture
def early_on(monkeypatch):
    monkeypatch.delenv("DISCOPT_TRIVIAL_PRIMAL_EARLY", raising=False)  # default ON
    monkeypatch.delenv("DISCOPT_TRIVIAL_PRIMAL", raising=False)


def test_a_limit_exit_with_no_point_reports_the_verified_trivial_point(monkeypatch, early_on):
    calls = _stub(monkeypatch, bound=-50.0)
    m = _model()
    r = m.solve(time_limit=30.0)
    assert calls, "the stubbed solve_model never ran"
    assert r.status == "time_limit"  # a recovered point never upgrades the status
    # zero is the only trivial point that verifies: obj = 0*0*0 + cos(0) = 1.
    assert r.objective == pytest.approx(1.0)
    assert {k: float(np.asarray(v)) for k, v in r.x.items()} == {"x": 0.0, "y": 0.0, "z": 0.0}
    assert r.bound == pytest.approx(-50.0)  # the solve's bound, untouched
    assert r.gap_certified is False
    assert r.gap == pytest.approx(51.0 / 50.0)
    assert "#2469" in r.algorithm_route


def test_flag_off_leaves_the_result_without_a_point(monkeypatch):
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL_EARLY", "0")
    _stub(monkeypatch)
    r = _model().solve(time_limit=30.0)
    assert r.status == "time_limit" and not r.x and r.objective is None


def test_the_trivial_heuristic_switch_turns_it_off(monkeypatch, early_on):
    _stub(monkeypatch)
    r = _model().solve(time_limit=30.0, heuristics={"trivial": False})
    assert r.status == "time_limit" and not r.x


def test_the_trivial_primal_opt_out_turns_it_off(monkeypatch, early_on):
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL", "0")
    _stub(monkeypatch)
    r = _model().solve(time_limit=30.0)
    assert r.status == "time_limit" and not r.x


def test_an_error_is_never_overridden(monkeypatch, early_on):
    _stub(monkeypatch, status="error")
    r = _model().solve(time_limit=30.0)
    assert r.status == "error" and not r.x


def test_a_wrong_infeasible_claim_is_withdrawn(monkeypatch, early_on):
    _stub(monkeypatch, status="infeasible")
    r = _model().solve(time_limit=30.0)
    assert r.status == "feasible" and r.x and not r.gap_certified


@pytest.mark.usefixtures("no_presolve_apply")
def test_no_trivial_point_verifies_so_nothing_is_attached(monkeypatch, early_on):
    _stub(monkeypatch)
    r = _model(zero_feasible=False).solve(time_limit=30.0)
    assert r.status == "time_limit" and not r.x


def test_a_maximize_reports_the_objective_in_model_units(monkeypatch, early_on):
    _stub(monkeypatch)
    m = dm.Model("t2469max")
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.subject_to(x * y <= 1.0)
    m.maximize(dm.cos(x * y) - x)
    r = m.solve(time_limit=30.0)
    # zero (= lb) gives cos(0) - 0 = 1; ub gives x*y = 4 > 1, infeasible.
    assert r.status == "time_limit"
    assert r.objective == pytest.approx(1.0)


def test_the_early_point_helper_counts_its_verifications(early_on):
    """§6: the probe fired -- the helper verified points through #2436's path."""
    S.TRIVIAL_PRIMAL_STATS.clear()
    found = S._trivial_early_point(_model())
    assert found is not None
    assert S.TRIVIAL_PRIMAL_STATS["tried"] >= 2
    assert S.TRIVIAL_PRIMAL_STATS["accepted"] == 1
