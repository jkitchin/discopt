"""Root FBBT on the declared box runs before the primal phases (performance-plan 171).

``Model.solve`` ran the #2471 early pass, the trivial points, heuristics first and the
LP dive before ``solve_model``'s root FBBT, so a model FBBT refutes paid for them
first: a GDP subproblem with ``x**2 >= 4`` on ``x in [0, 1]`` took about 7 s in
``Enumerate`` before "infeasibility proved by root FBBT".
"""

import discopt._early_primal as early_primal
import discopt.modeling as dm
import discopt.solver as solver_mod
import pytest


def _refutable_minlp():
    # Backward propagation refutes ``x**2 >= 4`` (forward gives ``x**2 <= 1``); the
    # declared-box check before the search does not, so only root FBBT proves it.
    m = dm.Model("fbbt_refutes")
    x = m.continuous("x", lb=0, ub=1)
    y = m.binary("y", shape=(2,))
    m.subject_to(y[0] == 1)
    m.subject_to(y[1] == 0)
    m.subject_to(x**2 >= 4)
    m.minimize(x + y[0] + y[1])
    return m


@pytest.fixture
def phase_calls(monkeypatch):
    calls = {"early": 0, "heur_first": 0}
    real_run, real_hf = early_primal.run, solver_mod._heur_first_point

    def run(*a, **k):
        calls["early"] += 1
        return real_run(*a, **k)

    def hf(*a, **k):
        calls["heur_first"] += 1
        return real_hf(*a, **k)

    monkeypatch.setattr(early_primal, "run", run)
    monkeypatch.setattr(solver_mod, "_heur_first_point", hf)
    return calls


@pytest.mark.usefixtures("python_routes")
def test_refuted_model_skips_the_primal_phases(phase_calls, monkeypatch):
    monkeypatch.delenv("DISCOPT_FBBT_BEFORE_HEURISTICS", raising=False)
    r = _refutable_minlp().solve(time_limit=30)
    assert r.status == "infeasible"
    assert r.gap_certified
    assert r.algorithm_route == "presolve: infeasibility proved by root FBBT"
    assert phase_calls == {"early": 0, "heur_first": 0}


@pytest.mark.usefixtures("python_routes")
def test_opt_out_runs_the_phases_first(phase_calls, monkeypatch):
    # The opt-out keeps the old order, so the test above discriminates.
    monkeypatch.setenv("DISCOPT_FBBT_BEFORE_HEURISTICS", "0")
    r = _refutable_minlp().solve(time_limit=30)
    assert r.status == "infeasible"
    assert r.algorithm_route == "presolve: infeasibility proved by root FBBT"
    assert phase_calls["early"] == 1
    assert phase_calls["heur_first"] == 1


def test_refutes_only_an_empty_box():
    assert solver_mod._declared_box_fbbt_refutes(_refutable_minlp(), 30.0)
    m = dm.Model("feasible")
    x = m.continuous("x", lb=0, ub=3)
    y = m.binary("y")
    m.subject_to(x**2 >= 4 * y)
    m.minimize(x + y)
    assert not solver_mod._declared_box_fbbt_refutes(m, 30.0)
    # No budget, no test.
    assert not solver_mod._declared_box_fbbt_refutes(_refutable_minlp(), 0.0)
