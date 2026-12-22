"""#2770 -- the in-house MILP engine reports every incumbent it adopted.

``solve_milp(incumbent_pool=k)`` fills ``MILPResult.solution_pool`` with the incumbents
the solve adopted, oldest first (the driver's starting incumbent included), and
``solution_pool_objectives`` with their objectives, strictly decreasing, the last one
the returned ``x``. ``linear_rounding``'s nearest-point MILP relaxes the model's
nonlinear rows, so a closer incumbent can violate one an earlier incumbent satisfies
(pedigree_ex1058); the pool lets the caller check each. ``0`` (the default) is off and
must leave the solve exactly as it was.
"""

import numpy as np
import pytest
from discopt.solvers import SolveStatus, milp_simplex
from discopt.solvers.milp_simplex import solve_milp


def _knapsack(seed: int, n: int = 40, m: int = 5, fix_first: bool = False) -> dict:
    """A multi-knapsack whose search adopts several incumbents. ``fix_first`` fixes
    column 0 at 1, a reduction MILP presolve makes (points come back via postsolve)."""
    rng = np.random.default_rng(seed)
    w = rng.integers(5, 40, (m, n)).astype(float)
    v = rng.integers(5, 60, n).astype(float)
    bounds = [(0.0, 1.0)] * n
    if fix_first:
        bounds[0] = (1.0, 1.0)
    return dict(
        c=-v,
        A_ub=w,
        b_ub=w.sum(axis=1) * 0.35,
        bounds=bounds,
        integrality=np.ones(n),
        time_limit=60.0,
    )


def _mixed(seed: int) -> dict:
    """General integers and continuous columns, inequality and equality rows."""
    rng = np.random.default_rng(seed)
    ni, nc, m_ub, m_eq = 12, 6, 6, 2
    n = ni + nc
    A_ub = rng.integers(-3, 9, (m_ub, n)).astype(float)
    x0 = np.concatenate([rng.integers(0, 4, ni), rng.uniform(0.0, 3.0, nc)])
    b_ub = A_ub @ x0 + rng.uniform(1.0, 6.0, m_ub)
    A_eq = np.zeros((m_eq, n))
    A_eq[:, ni:] = rng.integers(1, 4, (m_eq, nc)).astype(float)
    A_eq[:, :3] = rng.integers(1, 3, (m_eq, 3)).astype(float)
    b_eq = A_eq @ x0
    c = np.concatenate([-rng.integers(1, 9, ni), rng.uniform(-2.0, 2.0, nc)]).astype(float)
    return dict(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=[(0.0, 5.0)] * ni + [(0.0, 8.0)] * nc,
        integrality=np.concatenate([np.ones(ni), np.zeros(nc)]),
        time_limit=60.0,
    )


_CASES = [
    ("knap3", lambda: _knapsack(3)),
    ("knap4", lambda: _knapsack(4)),
    ("knap5_fixed", lambda: _knapsack(5, fix_first=True)),
    ("mixed1", lambda: _mixed(1)),
    ("mixed2", lambda: _mixed(2)),
]


def _check_pool(kw: dict, res) -> int:
    """Every pool invariant in the caller's space; returns the assertions made."""
    checks = 0
    pool, objs = res.solution_pool, res.solution_pool_objectives
    assert pool is not None and objs is not None
    assert len(pool) == len(objs) >= 1
    n = len(kw["c"])
    lo = np.array([b[0] for b in kw["bounds"]])
    hi = np.array([b[1] for b in kw["bounds"]])
    is_int = np.asarray(kw["integrality"]) > 0
    for i, (x, v) in enumerate(zip(pool, objs)):
        x = np.asarray(x)
        assert x.shape == (n,), f"entry {i} has shape {x.shape}"
        assert np.all(x >= lo - 1e-6) and np.all(x <= hi + 1e-6), f"entry {i} out of box"
        assert np.all(np.abs(x[is_int] - np.round(x[is_int])) <= 1e-5), f"entry {i} fractional"
        act = kw["A_ub"] @ x
        assert np.all(act <= kw["b_ub"] + 1e-6 * (1.0 + np.abs(act))), f"entry {i} A_ub"
        if "A_eq" in kw:
            act = kw["A_eq"] @ x
            assert np.all(np.abs(act - kw["b_eq"]) <= 1e-6 * (1.0 + np.abs(act))), f"entry {i} A_eq"
            checks += 1
        assert abs(float(kw["c"] @ x) - v) <= 1e-6 * (1.0 + abs(v)), f"entry {i} misvalued"
        checks += 5
        if i:
            assert v < objs[i - 1], f"objectives not strictly decreasing at {i}"
            checks += 1
    np.testing.assert_array_equal(pool[-1], res.x)
    assert objs[-1] == res.objective
    return checks + 2


@pytest.mark.smoke
@pytest.mark.parametrize("name,make", _CASES, ids=[c[0] for c in _CASES])
def test_pool_off_is_unchanged_and_on_is_bound_neutral(name, make):
    """Default, ``incumbent_pool=0`` and ``incumbent_pool=64`` give the same solve
    (status, point, objective, bound, nodes); only the last carries a pool."""
    kw = make()
    default = solve_milp(**kw)
    off = solve_milp(**kw, incumbent_pool=0)
    on = solve_milp(**kw, incumbent_pool=64)
    assert default.status == SolveStatus.OPTIMAL, name
    for r in (off, on):
        assert r.status == default.status
        np.testing.assert_array_equal(r.x, default.x)
        assert r.objective == default.objective
        assert r.bound == default.bound
        assert r.node_count == default.node_count
    assert default.solution_pool is None and default.solution_pool_objectives is None
    assert off.solution_pool is None and off.solution_pool_objectives is None
    assert _check_pool(kw, on) > 0


@pytest.mark.smoke
def test_pool_holds_several_incumbents():
    """At least one case adopts more than one incumbent: the pool is not vacuous."""
    sizes = {}
    for name, make in _CASES:
        kw = make()
        res = solve_milp(**kw, incumbent_pool=64)
        _check_pool(kw, res)
        sizes[name] = len(res.solution_pool)
    assert max(sizes.values()) >= 2, sizes


@pytest.mark.smoke
@pytest.mark.parametrize("cap", [64, 2])
def test_first_entry_is_the_starting_incumbent(cap):
    """A ``mip_start`` is the driver's starting incumbent, adopted before the search:
    it is the pool's first entry, and a cap of 2 keeps it beside the returned point."""
    kw = _knapsack(4)
    n = len(kw["c"])
    res = solve_milp(**kw, mip_start=np.zeros(n), incumbent_pool=cap)
    assert res.status == SolveStatus.OPTIMAL
    _check_pool(kw, res)
    assert 2 <= len(res.solution_pool) <= cap
    np.testing.assert_array_equal(res.solution_pool[0], np.zeros(n))
    assert res.solution_pool_objectives[0] == 0.0


@pytest.mark.smoke
def test_cap_one_is_the_returned_point():
    kw = _knapsack(4)
    res = solve_milp(**kw, mip_start=np.zeros(len(kw["c"])), incumbent_pool=1)
    assert len(res.solution_pool) == 1
    _check_pool(kw, res)


@pytest.mark.smoke
def test_escalated_solve_merges_both_attempts(monkeypatch):
    """The #1066 escalation runs the driver twice (probe, then strong cuts seeded with
    the probe's point); the merged pool keeps the invariants."""
    monkeypatch.delenv("DISCOPT_MILP_CUT_BUDGET", raising=False)
    if not milp_simplex.milp_cut_budget_enabled():
        pytest.skip("the #1066 escalation is off in this build")
    monkeypatch.setattr(milp_simplex, "_PROBE_MAX_NODES", 1)
    calls = []
    real = milp_simplex._merge_incumbent_pools

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(milp_simplex, "_merge_incumbent_pools", spy)
    kw = _knapsack(4, fix_first=True)
    plain = solve_milp(**kw)
    res = solve_milp(
        **kw, mip_start=np.zeros(len(kw["c"])) + np.eye(len(kw["c"]))[0], incumbent_pool=64
    )
    assert calls, "the escalation did not run: the merge was not exercised"
    assert res.objective == pytest.approx(plain.objective)
    _check_pool(kw, res)
    np.testing.assert_array_equal(res.solution_pool[0], np.eye(len(kw["c"]))[0])


@pytest.mark.smoke
def test_infeasible_gives_an_empty_pool_and_negative_is_refused():
    kw = dict(
        c=np.array([1.0, 1.0]),
        A_ub=np.array([[1.0, 1.0], [-1.0, -1.0]]),
        b_ub=np.array([1.0, -2.0]),
        bounds=[(0.0, 1.0)] * 2,
        integrality=np.ones(2),
    )
    res = solve_milp(**kw, incumbent_pool=8)
    assert res.status == SolveStatus.INFEASIBLE
    assert res.solution_pool == [] and res.solution_pool_objectives == []
    with pytest.raises(ValueError, match="incumbent_pool"):
        solve_milp(**kw, incumbent_pool=-1)


@pytest.mark.smoke
def test_batched_search_records_its_incumbents():
    """The batched tree search adopts incumbents through the tree manager, not the
    HiGHS-design search's funnel; its pool keeps the same invariants."""
    sizes = []
    for name, make in _CASES:
        kw = make()
        res = solve_milp(**kw, batched_search=True, incumbent_pool=64)
        assert res.status == SolveStatus.OPTIMAL, name
        _check_pool(kw, res)
        sizes.append(len(res.solution_pool))
    assert max(sizes) >= 2, sizes


# --- the consumer: DISCOPT_ROUNDING_INCUMBENT_POOL in linear_rounding (#2770) ---


def _row_model():
    """y integer in [0, 4]; the nonlinear row y**2 <= 4 holds at y <= 2 only."""
    import discopt.modeling as dm

    m = dm.Model("pool_consumer")
    y = m.integer("y", lb=0, ub=4)
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(y * y <= 4)
    m.subject_to(y + x >= 0)
    m.minimize(x - y)
    return m


@pytest.mark.parametrize("flag", ["1", "0"])
def test_linear_rounding_takes_an_earlier_incumbent_that_meets_the_rows(monkeypatch, flag):
    """The MILP's last point (y = 4) breaks the nonlinear row; its earlier incumbent
    (y = 1) meets it. ON: the heuristic returns a point from the pool; OFF: none."""
    import numpy as np
    from discopt._relax import primal_heuristics as ph

    monkeypatch.setenv("DISCOPT_ROUNDING_INCUMBENT_POOL", flag)
    calls = []

    def fake_milp(model, ref, int_mask, deadline, *a, pool_out=None, **k):
        calls.append(pool_out is not None)
        if pool_out is not None and ph.rounding_incumbent_pool_enabled():
            pool_out.append(np.array([1.0, 0.0]))
        return np.array([4.0, 0.0])

    monkeypatch.setattr(ph, "_linear_rounding_milp", fake_milp)
    monkeypatch.setattr(ph, "subnlp", lambda *a, **k: None)
    st: dict = {}
    got = ph.linear_rounding(_row_model(), np.array([3.6, 0.0]), stats=st)
    assert calls == [True]
    if flag == "1":
        assert got is not None and st.get("milp_pool_feasible") == 0, st
        assert float(got[0][0]) == 1.0
    else:
        assert got is None and "milp_pool_feasible" not in st, st


def test_rounding_pool_flag_default_on(monkeypatch):
    from discopt._relax import primal_heuristics as ph

    monkeypatch.delenv("DISCOPT_ROUNDING_INCUMBENT_POOL", raising=False)
    assert ph.rounding_incumbent_pool_enabled() is True
    monkeypatch.setenv("DISCOPT_ROUNDING_INCUMBENT_POOL", "0")
    assert ph.rounding_incumbent_pool_enabled() is False
    monkeypatch.setenv(
        "DISCOPT_ROUNDING_INCUMBENT_POOL", "O"
    )  # a typo for 0 is refused, not read as ON
    with pytest.raises(ValueError):
        ph.rounding_incumbent_pool_enabled()
