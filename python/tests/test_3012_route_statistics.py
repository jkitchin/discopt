"""What a ``SolveResult`` says of the work of the Rust solver (#3012): its MILPs, its local
solves, its time in POUNCE, the pivots of a MILP, the ``algorithm_route`` of a named
``solver=``, and the two meanings of ``root_bound`` as its documentation has them."""

import discopt.modeling as dm
import pytest
from discopt.result_io import deserialize_result, serialize_result

pytestmark = pytest.mark.requires_rust_solver


def _knapsack():
    m = dm.Model("knapsack")
    x = m.binary("x", shape=(12,))
    w = [23, 31, 29, 44, 53, 38, 63, 85, 89, 82, 47, 71]
    for turn in (0, 5):
        row = sum(w[(j + turn) % 12] * x[j] for j in range(12))
        m.subject_to(row <= 0.5 * sum(w) + 0.5)
    m.maximize(sum((w[j] + 7 + j % 5) * x[j] for j in range(12)))
    return m


def _convex_minlp():
    m = dm.Model("convex")
    x = m.continuous("x", shape=(3,), lb=0, ub=4)
    y = m.binary("y", shape=(4,))
    for i in range(3):
        m.subject_to(dm.exp(x[i]) <= 2 + 3 * y[i] + 2 * y[i + 1])
    m.subject_to(sum(y[k] for k in range(4)) <= 2)
    m.minimize(sum((x[i] - 1.3 - 0.2 * i) ** 2 for i in range(3)) + 0.1 * y[0] + 0.05 * y[3])
    return m


def _geometric():
    m = dm.Model("geometric")
    x = m.continuous("x", shape=(3,), lb=0.1, ub=10)
    m.subject_to(1 / (x[0] * x[1] * x[2]) <= 1)
    m.minimize(x[0] * x[1] + 2 * x[1] * x[2] + 3 * x[0] * x[2])
    return m


def _nonconvex():
    m = dm.Model("nonconvex")
    x = m.continuous("x", shape=(2,), lb=-3, ub=3)
    m.subject_to(x[0] * x[1] >= -2)
    m.minimize(dm.sin(3 * x[0]) + x[0] * x[1] + 0.1 * x[1] ** 2)
    return m


def _time_adds_up(r):
    assert 0 <= r.pounce_time <= r.rust_time <= r.wall_time
    assert r.rust_time + r.python_time == pytest.approx(r.wall_time, abs=1e-9)


@pytest.mark.parametrize("solver", [None, "rust"])
def test_a_convex_minlp_counts_its_milp_and_its_nlps(solver):
    r = _convex_minlp().solve(solver=solver)
    assert r.status == "optimal" and "convex" in r.algorithm_route
    stats = r.solver_stats
    assert r.mip_count >= 1
    assert stats["milp_driver/nodes"] >= 1 and stats["milp_driver/iters"] >= 1
    assert r.subnlp_calls == stats["rust/local_calls"] >= 1
    assert 1 <= r.subnlp_incumbent_updates <= r.subnlp_calls
    assert r.subnlp_feasible is None  # not counted, and 0 would say otherwise
    assert stats["rust/nlp_solves"] >= r.subnlp_calls
    assert stats["rust/nlp_iterations"] >= stats["rust/nlp_solves"]
    assert r.pounce_time > 0
    _time_adds_up(r)


@pytest.mark.parametrize("build, route", [(_geometric, "geometric"), (_nonconvex, "spatial")])
def test_nlp_solves_inside_the_crate_are_pounce_time(build, route):
    r = build().solve()
    assert r.status == "optimal" and route in r.algorithm_route
    assert r.solver_stats["rust/nlp_solves"] >= 1 and r.pounce_time > 0
    _time_adds_up(r)


def test_a_solve_with_the_solver_named_is_native_time():
    r = _nonconvex().solve(solver="rust")
    # It was reported as interpreted Python, all of it.
    assert r.rust_time > 0 and r.pounce_time > 0
    _time_adds_up(r)


def test_a_milp_counts_its_pivots_as_the_other_route_of_the_engine_does():
    r, native = _knapsack().solve(), _knapsack().solve(milp_backend="native")
    assert r.status == native.status == "optimal"
    assert r.algorithm_route.startswith("rust-linear")
    assert native.algorithm_route.startswith("native-milp")
    for name in ("lp/iters", "lp/driver_nodes"):
        assert r.solver_stats[name] > 0 and native.solver_stats[name] > 0
    assert r.solver_stats["lp/driver_nodes"] == r.node_count
    assert r.mip_count == 1
    assert r.solver_stats["rust/nlp_solves"] == 0 and r.pounce_time == 0


def test_the_root_bound_of_a_milp_is_what_its_route_says():
    r, native = _knapsack().solve(), _knapsack().solve(milp_backend="native")
    relaxed = _knapsack()
    for v in relaxed._variables:
        v.var_type = dm.VarType.CONTINUOUS
    plain = relaxed.solve().objective
    assert plain > r.objective + 1, "the relaxation has no gap: nothing is tested"
    # With the cuts of the root, and the relaxation without them.
    assert r.objective - 1e-6 <= r.root_bound < plain - 1e-3
    assert r.objective - 1e-6 <= native.root_bound <= plain + 1e-6
    assert native.root_bound > r.root_bound + 1e-3


@pytest.mark.parametrize("method", [None, "oa", "ecp", "lp_nlp_bb", "OA"])
def test_a_named_mip_nlp_solve_names_its_route(method):
    named = {} if method is None else {"mip_nlp_method": method}
    r = _convex_minlp().solve(solver="mip-nlp", **named)
    assert r.status == "optimal" and r.mip_count >= 1
    assert r.algorithm_route.startswith(f"mip-nlp/{(method or 'oa').lower()}: ")


def test_a_count_that_is_missing_survives_a_round_trip():
    r = _convex_minlp().solve()
    again = deserialize_result(serialize_result(r))
    assert again.subnlp_feasible is None and again.subnlp_calls == r.subnlp_calls
