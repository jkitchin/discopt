"""Pooling models are closed at the root where the first local solve ends at a poor point (#3013).

The model here has local optima at 400 and 600 and a relaxation worth 1000. The root is
closed by tightening the box with the value of a point, and with 400 it is not. The products of
such a model have two sides, and linear programs over them find the 600 from the proportions of
the sources. From the quality of the pool they do if they begin at an end of its range too.

A larger model by the quality has a weak relaxation with any point: nothing in it says that all
the pool sends out is one mixture of what came in. The flows from the sources to the products do
(`crates/discopt-core/src/bnb/flows.rs`).

What is left open at the root is split where it helps: the proportions of a pool, and not its flows,
which have the larger gaps. The first splits know that from the child problems of both."""

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.requires_rust_solver

DEMAND = {"x": 600.0, "y": 200.0}
SULPHUR = {"x": 2.5, "y": 1.5}
PRICE = {"x": 9.0, "y": 15.0}


def _flows():
    """The flow of a pool to two products, and that of a source that goes to them directly."""
    m = dm.Model("pooling")
    pool = {k: m.continuous(f"pool_{k}", lb=0, ub=d) for k, d in DEMAND.items()}
    past = {k: m.continuous(f"past_{k}", lb=0, ub=d) for k, d in DEMAND.items()}
    for k, d in DEMAND.items():
        m.subject_to(pool[k] + past[k] <= d)
    income = sum(PRICE[k] * (pool[k] + past[k]) - 10 * past[k] for k in DEMAND)
    return m, pool, past, income


def _by_quality():
    m, pool, past, income = _flows()
    a, b = (m.continuous(n, lb=0, ub=800) for n in "ab")
    p = m.continuous("p", lb=1, ub=3)
    m.subject_to(a + b == pool["x"] + pool["y"])
    m.subject_to(p * pool["x"] + p * pool["y"] == 3 * a + b)
    for k, most in SULPHUR.items():
        m.subject_to(p * pool[k] + 2 * past[k] <= most * (pool[k] + past[k]))
    m.maximize(income - 6 * a - 16 * b)
    return m


def _by_proportion(tight):
    m, pool, past, income = _flows()
    a, b = (m.continuous(n, lb=0, ub=1) for n in "ab")
    m.subject_to(a + b == 1)
    for k, most in SULPHUR.items():
        m.subject_to(3 * a * pool[k] + b * pool[k] + 2 * past[k] <= most * (pool[k] + past[k]))
        if tight:
            m.subject_to(a * pool[k] + b * pool[k] == pool[k])
    m.maximize(income - sum((6 * a + 16 * b) * pool[k] for k in DEMAND))
    return m


FORMS = {
    "p": _by_quality,
    "q": lambda: _by_proportion(False),
    "pq": lambda: _by_proportion(True),
}


def _solve(form):
    r = FORMS[form]().solve(time_limit=60, deterministic=True)
    assert r.status == "optimal" and r.objective == pytest.approx(600, abs=1e-3)
    return r


@pytest.mark.parametrize("form", FORMS)
def test_the_root_is_closed_with_the_better_point(form):
    r = _solve(form)
    assert r.node_count == 1
    assert 600 - 1e-6 <= r.root_bound <= 600.1


@pytest.mark.parametrize("form", FORMS)
def test_the_opt_out_is_the_search_before(form, monkeypatch):
    new = _solve(form)
    monkeypatch.setenv("DISCOPT_SIDES_BESIDE_POINT", "0")
    old = _solve(form)
    assert old.node_count > 1 and old.root_bound > 900
    assert new.node_count <= old.node_count


def _two_pools(whole):
    """Two sources, two pools and three products, with two qualities. The balance of a quality
    reads each product of it, or with ``whole`` the one with all that the pool sends out."""
    quality = {"a": (1.8, 3.3), "b": (2.7, 0.8)}
    cost = {"a": 9.2, "b": 12.0}
    limit = [(2.7, 2.3), (2.4, 1.3), (1.2, 2.5)]
    price, demand = [11.0, 12.5, 12.9], [100.0, 200.0, 600.0]
    m = dm.Model("two_pools")
    y = {
        (pool, j): m.continuous(f"y{pool}{j}", lb=0, ub=d)
        for pool in "PQ"
        for j, d in enumerate(demand)
    }
    x = {(s, pool): m.continuous(f"x{s}{pool}", lb=0, ub=900) for pool in "PQ" for s in cost}
    p = {}
    for pool in "PQ":
        out = [y[pool, j] for j in range(3)]
        m.subject_to(sum(x[s, pool] for s in cost) == sum(out))
        for k in range(2):
            ends = [q[k] for q in quality.values()]
            p[pool, k] = q = m.continuous(f"p{pool}{k}", lb=min(ends), ub=max(ends))
            mixed = q * sum(out) if whole else sum(q * part for part in out)
            m.subject_to(mixed == sum(quality[s][k] * x[s, pool] for s in cost))
    for j, d in enumerate(demand):
        total = y["P", j] + y["Q", j]
        m.subject_to(total <= d)
        for k in range(2):
            m.subject_to(p["P", k] * y["P", j] + p["Q", k] * y["Q", j] <= limit[j][k] * total)
    m.maximize(
        sum(price[j] * v for (_, j), v in y.items()) - sum(cost[s] * v for (s, _), v in x.items())
    )
    return m


@pytest.mark.parametrize("whole", [False, True])
def test_the_flows_through_a_pool_close_the_root(whole, monkeypatch):
    def solve():
        return _two_pools(whole).solve(time_limit=60, max_nodes=50, deterministic=True)

    r = solve()
    assert r.status == "optimal" and r.objective == pytest.approx(68, abs=1e-3)
    assert r.node_count == 1
    assert 68 - 1e-6 <= r.root_bound <= 68.01
    monkeypatch.setenv("DISCOPT_POOL_FLOWS", "0")
    old = solve()
    assert old.status == "node_limit" and old.root_bound > 200


def _two_qualities():
    """One pool with two sources, each product with a second supply, by the proportions."""
    quality, cost = [(0.8, 0.7), (2.6, 1.5)], [15.8, 8.3]
    second, second_cost = (2.4, 1.8), 9.6
    limit = [(2.3, 2.5), (2.5, 2.4), (2.7, 2.3)]
    price, demand = [12.5, 10.1, 13.2], [100.0, 100.0, 200.0]
    m = dm.Model("two_qualities")
    y = [m.continuous(f"y{j}", lb=0, ub=d) for j, d in enumerate(demand)]
    z = [m.continuous(f"z{j}", lb=0, ub=d) for j, d in enumerate(demand)]
    share = [m.continuous(f"q{i}", lb=0, ub=1) for i in range(2)]
    m.subject_to(sum(share) == 1)
    for j, d in enumerate(demand):
        m.subject_to(y[j] + z[j] <= d)
        for k in range(2):
            mixed = sum(quality[i][k] * share[i] * y[j] for i in range(2))
            m.subject_to(mixed + second[k] * z[j] <= limit[j][k] * (y[j] + z[j]))
    income = sum(p * (a + b) - second_cost * b for p, a, b in zip(price, y, z))
    m.maximize(income - sum(cost[i] * share[i] * a for i in range(2) for a in y))
    return m


def test_the_first_splits_are_of_the_proportions(monkeypatch):
    def solve():
        return _two_qualities().solve(time_limit=60, max_nodes=200, deterministic=True)

    r = solve()
    assert r.status == "optimal" and r.objective == pytest.approx(1095, abs=1e-3)
    assert r.node_count <= 25
    monkeypatch.setenv("DISCOPT_SPATIAL_STRONG_BRANCH", "0")
    old = solve()
    assert old.status == "node_limit" and old.objective == pytest.approx(1095, abs=1e-3)
