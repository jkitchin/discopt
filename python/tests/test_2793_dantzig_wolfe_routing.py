"""#2793: the route-pricing oracle (labelling with capacity, time windows, rank-1 cuts)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from _dw_models import routing
from discopt._rust import price_routes_py
from discopt.decomposition import solve_dantzig_wolfe
from discopt.decomposition.dantzig_wolfe import (
    PricingContradiction,
    PricingRequest,
    build_reformulation,
    read_rows,
)


def _brute(n, cost, time, dem, cap, op, cl, conflicts, cuts):
    best = np.inf
    for k in range(1, n):
        for p in itertools.permutations(range(1, n), k):
            if sum(dem[i] for i in p) > cap or any(i in p and j in p for i, j in conflicts):
                continue
            c, t, at, ok = 0.0, op[0], 0, True
            for j in (*p, 0):
                c += cost[at, j]
                t = max(op[j], t + time[at, j])
                ok &= t <= cl[j]
                at = j
            if not ok:
                continue
            for num, den, pen, _ in cuts:
                c += pen * (sum(num[i] for i in p) // den)
            best = min(best, c)
    return best


def test_labelling_matches_enumeration():
    r = np.random.default_rng(0)
    checked = 0
    for _ in range(25):
        n = 6
        cost, time = r.normal(size=(n, n)) * 10, r.integers(1, 20, (n, n)).astype(float)
        dem = r.integers(1, 6, n).astype(float)
        dem[0] = 0
        op = r.integers(0, 30, n).astype(float)
        cl = op + r.integers(10, 60, n)
        op[0], cl[0] = 0.0, 200.0
        conflicts = [(1, 2)] if r.random() < 0.5 else []
        num = [0, 1, 1, 1, 0, 0]
        cuts = [(num, 2, float(r.uniform(0, 8)), None)] if r.random() < 0.6 else []
        args = (n, cost.ravel(), time.ravel(), dem, 12.0, op, cl, conflicts, cuts)
        routes, complete, _ = price_routes_py(*args)
        want = _brute(n, cost, time, dem, 12.0, op, cl, conflicts, cuts)
        assert complete
        got = min((c for c, _ in routes), default=np.inf)
        assert got == pytest.approx(want, abs=1e-8)
        checked += 1
    assert checked == 25


def test_a_label_limit_gives_no_proof():
    n = 9
    cost = -np.ones(n * n)
    zero, wide = np.zeros(n), np.full(n, 1e9)
    _, complete, _ = price_routes_py(
        n, cost, np.ones(n * n), zero, 1.0, zero, wide, [], [], max_labels=20
    )
    assert not complete


@pytest.mark.parametrize("windows", [False, True], ids=["cvrp", "vrptw"])
@pytest.mark.parametrize("seed", [1, 2])
def test_routing_matches_the_default_solve(seed, windows):
    ref = routing(seed, n=7, windows=windows)[0].solve(time_limit=60)
    m, oracle = routing(seed, n=7, windows=windows)
    res = solve_dantzig_wolfe(m, time_limit=30, oracles=[oracle])
    assert res.status == ref.status == "optimal"
    assert res.objective == pytest.approx(ref.objective, abs=1e-5)
    assert set(res.solver_stats["dantzig_wolfe"]["pricing_calls"]) == {"route"}


@pytest.mark.parametrize("memory", [True, False], ids=["limited", "full"])
def test_rank_one_cuts_raise_the_root_bound_and_keep_the_optimum(memory):
    """A root gap of 5; full and limited memory cuts agree with plain branching."""
    out = {}
    for cuts in (False, True):
        m, oracle = routing(5, n=12, K=4)
        res = solve_dantzig_wolfe(
            m, time_limit=60, oracles=[oracle], rank1_cuts=cuts, rank1_memory=memory
        )
        out[cuts] = res, res.solver_stats["dantzig_wolfe"]
    (plain, s0), (cut, s1) = out[False], out[True]
    assert plain.gap_certified and cut.gap_certified
    assert cut.objective == pytest.approx(plain.objective, abs=1e-6)
    assert s1["rank1_cuts"] > 0
    assert s1["root_bound"] > s0["root_bound"] + 1e-6
    assert s1["nodes"] <= s0["nodes"]


def test_oracle_data_that_disagrees_with_the_model_raises():
    m, oracle = routing(1, n=7)
    oracle.capacity = 1e6  # the model's vehicles are smaller
    with pytest.raises(PricingContradiction):
        solve_dantzig_wolfe(m, oracles=[oracle], time_limit=10)


def test_a_block_without_all_usable_arcs_is_declined():
    """With flow rows in the border a block is not a set of tours. Pricing it as one made
    Solomon C101 (15 customers, optimum 141.6) come back certified infeasible."""
    m, oracle = routing(1, n=7)
    rows = read_rows(m)
    visits = [i for i, r in enumerate(rows.rows) if rows.row_name(i).startswith("visit")]
    flows = [i for i in range(len(rows.rows)) if rows.row_name(i).startswith("f")]
    declined = accepted = 0
    for border in (visits, visits + flows):
        ref = build_reformulation(rows, border)
        for g, cls in enumerate(ref.classes):
            blk = cls.block
            req = PricingRequest(g, blk, rows, np.zeros(blk.n), blk.lb, blk.ub, np.inf)
            ok = oracle.supports(req)
            has = set(blk.cols.tolist())
            free = [c for k in range(3) for c in oracle.arcs[k].ravel() if rows.ub[c] > 0]
            vehicles = [k for k in range(3) if has & set(oracle.arcs[k].ravel().tolist())]
            whole = all(
                c in has for k in vehicles for c in oracle.arcs[k].ravel() if rows.ub[c] > 0
            )
            assert free and ok == (whole and bool(vehicles))
            declined += not ok
            accepted += ok
    assert declined and accepted


@pytest.mark.parametrize("aggregate", [True, False])
def test_a_border_that_splits_the_tours_keeps_the_optimum(aggregate):
    """The user's border puts flow rows in the master: no oracle, still the right answer."""
    want = routing(1, n=6, K=2, windows=True)[0].solve(time_limit=60)
    m, oracle = routing(1, n=6, K=2, windows=True)
    for c in m._constraints:
        if c.name and c.name.startswith(("visit", "f0_1", "f1_1")):
            m.mark_coupling(c.name)
    res = solve_dantzig_wolfe(m, time_limit=30, oracles=[oracle], aggregate_identical=aggregate)
    assert res.status == want.status and res.gap_certified
    assert res.objective == pytest.approx(want.objective, abs=1e-5)


def test_limited_memory_cuts_without_aggregation():
    m, oracle = routing(5, n=12, K=4)
    res = solve_dantzig_wolfe(
        m, time_limit=60, oracles=[oracle], rank1_cuts=True, aggregate_identical=False
    )
    assert res.gap_certified and res.objective == pytest.approx(568.0)
