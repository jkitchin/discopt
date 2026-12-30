"""What the default Rust LP/MILP route reports about a solve: the pivots behind an LP
answer (#2898), how an infeasible verdict was proved, and which route skipped the root
presolve (#2900)."""

import logging
import time

import discopt.modeling as dm
import pytest


@pytest.fixture(autouse=True)
def _default_engine(monkeypatch):
    for var in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_BACKEND", "DISCOPT_LP_MILP_BACKEND"):
        monkeypatch.delenv(var, raising=False)


def _transport() -> dm.Model:
    """A transportation LP with balance rows; presolve reduces it, so its answer comes
    from the reduced LP's pivots and a zero-pivot cleanup."""
    supply, demand = [30, 40, 50], [25, 35, 20, 30]
    cost = [[4, 6, 8, 11], [5, 3, 7, 9], [9, 8, 2, 4]]
    m = dm.Model("transport")
    x = m.continuous("x", shape=(3, 4), lb=0, ub=1000)
    out = m.continuous("out", shape=(3,), lb=0, ub=1000)
    for i in range(3):
        m.subject_to(out[i] == dm.sum(x[i, j] for j in range(4)))
        m.subject_to(out[i] <= supply[i])
    for j in range(4):
        m.subject_to(dm.sum(x[i, j] for i in range(3)) == demand[j])
    m.minimize(dm.sum(cost[i][j] * x[i, j] for i in range(3) for j in range(4)))
    return m


def test_presolved_lp_reports_its_pivots_2898():
    r = _transport().solve()
    assert r.status == "optimal" and r.algorithm_route.startswith("rust-lp")
    # No basis of this LP is optimal at the slack start: the demands need shipments.
    assert r.solver_stats["lp/iters"] >= 4


def _parity(m):
    y = m.integer("y", lb=0, ub=10)
    m.minimize(y)
    m.subject_to(2 * y == 3)


def _no_binary_point(m):
    x = m.binary("x", shape=(4,))
    m.minimize(x[0])
    for s in range(16):
        bits = [(s >> i) & 1 for i in range(4)]
        m.subject_to(dm.sum((1 - x[i]) if bits[i] else x[i] for i in range(4)) >= 1)


@pytest.mark.parametrize(
    "build, how", [(_parity, "presolve"), (_no_binary_point, "tree_exhausted")]
)
@pytest.mark.parametrize("backend", [None, "native"])
@pytest.mark.usefixtures("python_routes")
def test_infeasible_milp_names_its_proof_2900(build, how, backend):
    m = dm.Model("inf")
    build(m)
    r = m.solve(milp_backend=backend)
    assert r.status == "infeasible"
    assert r.solver_stats["milp/infeasible_provenance_" + how] == 1.0
    label = how.replace("_", "-")
    assert r.algorithm_route.startswith("native-milp")
    assert r.algorithm_route.endswith(f"; milp/infeasible_provenance={label}")


def test_feasible_milp_has_no_infeasibility_provenance_2900():
    m = dm.Model("ok")
    y = m.integer("y", lb=0, ub=10)
    m.minimize(y)
    m.subject_to(2 * y >= 3)
    r = m.solve()
    assert r.status == "optimal" and "provenance" not in r.algorithm_route
    assert not [k for k in r.solver_stats if "infeasible_provenance" in k]


def test_infeasible_lp_names_its_proof_2900():
    from discopt.solver import _solve_lp_default_engine

    m = _transport()
    m.subject_to(m._variables[1][0] + m._variables[1][1] + m._variables[1][2] <= 100)
    # The route itself: ``Model.solve`` may prove a small LP infeasible before it.
    r = _solve_lp_default_engine(m, time.perf_counter(), 30.0)
    assert r.status == "infeasible"
    keys = [k for k in r.solver_stats if k.startswith("lp/infeasible_provenance_")]
    assert keys == ["lp/infeasible_provenance_farkas_simplex"]
    assert r.algorithm_route.endswith("; lp/infeasible_provenance=farkas-simplex")


@pytest.mark.usefixtures("python_routes")
def test_presolve_skip_message_names_the_engine_2900(caplog):
    with caplog.at_level(logging.INFO, logger="discopt.solver"):
        _transport().solve()
    said = [r.getMessage() for r in caplog.records if "Root presolve skipped" in r.getMessage()]
    assert said == ["Root presolve skipped on the pure LP/MILP route (Rust engine)"]
