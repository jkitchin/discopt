"""#2903: a time-limited MILP reports its route, its bound and its root bound.

A 481-variable scheduling MILP at ``time_limit=5`` came back with no bound, no
``root_bound`` and no route: the pre-solve passes had spent the budget and nothing said
so. At 10 s it had ``bound`` but no ``root_bound``, because that came only from an
extra LP solve that is skipped once the clock is spent.

Each test reaches its exit by an explicit sleep or limit, never by machine load.
"""

from __future__ import annotations

import time

import discopt._rust as rust
import discopt.modeling as dm
import numpy as np
import pytest

LIMIT = 2.0


def _knapsack(sense: str = "min"):
    """A small MILP with a fractional root; LP value and optimum differ."""
    rng = np.random.default_rng(2903)
    n = 14
    w = rng.integers(10, 40, size=(3, n)).astype(float)
    v = rng.integers(10, 40, size=n).astype(float)
    m = dm.Model("issue2903")
    x = m.binary("x", shape=(n,))
    for i in range(3):
        m.subject_to(dm.sum([w[i, j] * x[j] for j in range(n)]) <= 0.4 * float(w[i].sum()))
    value = dm.sum([v[j] * x[j] for j in range(n)])
    if sense == "max":
        m.maximize(value)
    else:
        m.minimize(-value)
    return m


def _market_split():
    """Equality knapsacks: feasible points are rare, so a tiny node cap finds none."""
    rng = np.random.default_rng(7)
    n = 30
    a = rng.integers(0, 100, size=(4, n)).astype(float)
    m = dm.Model("issue2903_split")
    x = m.binary("x", shape=(n,))
    for i in range(4):
        m.subject_to(dm.sum([a[i, j] * x[j] for j in range(n)]) == float(a[i].sum() // 2))
    m.minimize(dm.sum([float(j + 1) * x[j] for j in range(n)]))
    return m


def _patch_driver(monkeypatch, *, before=None, after=None):
    """Wrap the Rust driver's search calls (integer columns present), counting them."""
    real = rust.solve_milp_csc_py
    calls = []

    def wrapped(*a, **k):
        if len(a[9]) == 0:  # the reporting LP probe
            return real(*a, **k)
        calls.append(1)
        if before is not None:
            before(k)
        out = real(*a, **k)
        if after is not None:
            after()
        return out

    monkeypatch.setattr(rust, "solve_milp_csc_py", wrapped)
    return calls


@pytest.mark.usefixtures("python_routes")
def test_budget_spent_before_any_engine_names_the_phase(monkeypatch):
    from discopt._relax import bigm_hull

    fired = []

    def slow_pass(model, *, deadline=None, **k):
        time.sleep(0.6)
        fired.append(deadline())  # the real pass asks its abandon hook the same way
        return model, bigm_hull.HullReport()

    monkeypatch.setattr(bigm_hull, "add_hull_cuts", slow_pass)
    r = _knapsack().solve(time_limit=0.5)

    assert fired == [True]
    assert r.status == "time_limit"
    assert r.termination == "time_limit"
    assert r.bound is None and r.root_bound is None and r.node_count == 0
    assert r.algorithm_route is not None
    assert r.algorithm_route.startswith("none: no engine ran; time_limit spent before ")
    assert "bigm_hull abandoned" in r.algorithm_route


@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.usefixtures("python_routes")
def test_root_bound_survives_a_skipped_probe(monkeypatch, sense):
    """The search ends with the clock spent, so the reporting LP is skipped."""
    exact = _knapsack(sense).solve()
    assert exact.status == "optimal"

    t0 = []
    calls = _patch_driver(
        monkeypatch, after=lambda: time.sleep(max(0.0, t0[0] + LIMIT - time.perf_counter()))
    )
    model = _knapsack(sense)
    t0.append(time.perf_counter())
    r = model.solve(time_limit=LIMIT)

    assert calls, "the Rust driver never ran"
    assert r.objective == pytest.approx(exact.objective)
    assert r.bound is not None and r.root_bound is not None
    s = 1.0 if sense == "min" else -1.0
    assert s * r.root_bound <= s * r.bound + 1e-9
    assert s * r.root_bound <= s * exact.objective + 1e-6
    assert r.root_gap == pytest.approx(abs(r.objective - r.root_bound) / max(1, abs(r.objective)))


@pytest.mark.usefixtures("python_routes")
def test_no_incumbent_exit_reports_bound_and_root_bound():
    r = _market_split().solve(max_nodes=3, time_limit=60)

    assert r.objective is None, "the fixture found a point; it no longer tests this exit"
    assert r.status == "node_limit"
    assert r.algorithm_route.startswith("native-milp")
    assert r.bound is not None and r.bound_valid and r.bound_source == "bnb_tree"
    assert r.root_bound is not None and r.root_bound <= r.bound
    assert "no root LP bound was proved" not in r.algorithm_route


@pytest.mark.usefixtures("python_routes")
def test_stop_before_the_root_lp_says_so(monkeypatch):
    """No time for the root LP: the result says the root gave no bound."""

    def no_time(k):
        k["time_limit_s"] = 0.0
        k["extend_no_incumbent_s"] = 0.0

    calls = _patch_driver(monkeypatch, before=no_time)
    r = _market_split().solve(time_limit=30)

    assert calls
    assert r.status == "time_limit" and r.objective is None
    assert r.bound is None and r.root_bound is None and not r.bound_valid
    assert "no root LP bound was proved" in r.algorithm_route
    assert r.solver_stats["milp/no_root_bound"] == 1.0


@pytest.mark.requires_highs
def test_highs_route_root_stop_reports_root_bound(monkeypatch):
    """HiGHS stopped at its root: its dual bound is a root bound."""
    from discopt.solvers import lp_milp_highs as lmh

    real = lmh.solve_milp_std
    seen = []

    def root_stop(*a, **k):
        out = real(*a, **k)
        seen.append(out.node_count)
        out.root_bound = None  # what the skipped root LP check leaves
        out.node_count = 0
        return out

    monkeypatch.setattr(lmh, "solve_milp_std", root_stop)
    r = _knapsack().solve(milp_backend="highs", time_limit=30)

    assert seen
    assert r.algorithm_route.startswith("highs-milp")
    assert r.bound is not None and r.root_bound == r.bound
