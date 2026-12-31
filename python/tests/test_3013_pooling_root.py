"""Pooling models are closed at the root where the first local solve ends at a poor point (#3013).

The model here has local optima at 400 and 600 and a relaxation worth 1000. The root is
closed by tightening the box with the value of a point, and with 400 it is not. The products of
such a model have two sides, and linear programs over them find the 600 from the proportions of
the sources. From the quality of the pool they do not, and that form still branches."""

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


@pytest.mark.parametrize("form", ["q", "pq"])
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
