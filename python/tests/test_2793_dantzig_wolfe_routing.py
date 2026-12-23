"""#2793: the route-pricing oracle (labelling with capacity, time windows, rank-1 cuts)."""

from __future__ import annotations

import itertools

import discopt.modeling as dm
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
        routes, bound, _, _ = price_routes_py(*args)
        want = _brute(n, cost, time, dem, 12.0, op, cl, conflicts, cuts)
        assert bound == pytest.approx(want, abs=1e-8)
        got = min((c for c, _ in routes), default=np.inf)
        assert got == pytest.approx(want, abs=1e-8)
        checked += 1
    assert checked == 25


def test_a_label_limit_gives_no_proof():
    n = 9
    cost = -np.ones(n * n)
    zero, wide = np.zeros(n), np.full(n, 1e9)
    _, bound, _, _ = price_routes_py(
        n, cost, np.ones(n * n), zero, 1.0, zero, wide, [], [], max_labels=20
    )
    assert bound is None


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
            m,
            time_limit=60,
            oracles=[oracle],
            cuts=False,  # capacity cuts alone close this gap
            rank1_cuts=cuts,
            rank1_memory=memory,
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


def _feasible_points(m, oracle, rng, count):
    """Random feasible tours of the capacitated model as flat points of its arc columns."""
    K, n, _ = oracle.arcs.shape
    size = sum(int(v.size) for v in m._variables)
    out = []
    while len(out) < count:
        order = rng.permutation(np.arange(1, n)).tolist()
        routes = [[] for _ in range(K)]
        for j in order:
            fits = [
                r for r in routes if sum(oracle.demand[r]) + oracle.demand[j] <= oracle.capacity
            ]
            if not fits:
                break
            fits[int(rng.integers(len(fits)))].append(j)
        else:
            x = np.zeros(size)
            for k, r in enumerate(routes):
                for i, j in zip([0, *r], [*r, 0]):
                    if i != j:
                        x[oracle.arcs[k, i, j]] = 1.0
            out.append(x)
    return out


def test_capacity_cuts_hold_at_every_feasible_point():
    """Cuts separated at random fractional points never cut off a feasible one."""
    rng = np.random.default_rng(3)
    cuts = 0
    for seed in range(4):
        m, oracle = routing(seed, n=9, K=4)
        ref = build_reformulation(read_rows(m), np.arange(8))
        pts = _feasible_points(m, oracle, rng, 60)
        for _ in range(15):
            # A mixture of feasible points, blurred so that sets are entered too rarely.
            x = sum(w * p for w, p in zip(rng.dirichlet(np.ones(6)), rng.permutation(pts)[:6]))
            got = oracle.separate(ref, x * rng.uniform(0.5, 1.0), 20)
            for coef, rhs, _ in got:
                assert all(float(coef @ p) <= rhs + 1e-9 for p in pts)
            cuts += len(got)
    assert cuts > 100


def test_capacity_cuts_raise_the_root_bound_and_keep_the_optimum():
    out = {}
    for on in (False, True):
        m, oracle = routing(5, n=12, K=4)
        res = solve_dantzig_wolfe(m, time_limit=60, oracles=[oracle], cuts=on, rank1_cuts=False)
        out[on] = res, res.solver_stats["dantzig_wolfe"]
    (plain, s0), (cut, s1) = out[False], out[True]
    assert plain.gap_certified and cut.gap_certified
    assert cut.objective == pytest.approx(plain.objective, abs=1e-6)
    assert s1["oracle_cuts"] > 0
    assert s1["root_bound"] > s0["root_bound"] + 1e-6


def test_capacity_cuts_need_rows_that_force_the_visits():
    """With ``<= 1`` visits a set may be skipped, so no number of vehicles must enter it."""
    m, oracle = routing(1, n=7)
    ref = build_reformulation(read_rows(m), np.arange(6))
    x = np.zeros(ref.rows.n)
    x[oracle.arcs[0, [1, 2], [2, 1]]] = 1.0  # a tour that no vehicle enters
    assert oracle.separate(ref, x, 5)
    ref.sense = ["<=" for _ in ref.sense]
    assert oracle.separate(ref, x, 5) == []


def test_a_cutoff_stops_with_a_bound_and_no_route():
    """The relaxation may prove "nothing below the cutoff" without an elementary route."""
    rng = np.random.default_rng(5)
    n = 14
    cost = rng.uniform(1, 10, (n, n)) - rng.uniform(0, 9, n)
    dem = rng.integers(1, 4, n).astype(float)
    args = (n, cost.ravel(), np.zeros(n * n), dem, 9.0, np.zeros(n), np.full(n, 1e9), [], [])
    routes, bound, _, _ = price_routes_py(*args)
    best = routes[0][0]
    assert bound == pytest.approx(best)
    none, low, _, near = price_routes_py(*args, cutoff=best - 1.0)
    assert none == [] and best - 1.0 - 1e-9 <= low <= best + 1e-9
    assert len(near) == n
    some, low, _, _ = price_routes_py(*args, cutoff=best + 1.0)
    assert some and low <= best + 1e-9 and all(c < best + 1.0 for c, _ in some)


@pytest.mark.parametrize("points", [30, 200_000], ids=["short", "long"])
@pytest.mark.parametrize("branching", ["auto", "ryan_foster"])
def test_enumeration_keeps_the_optimum(branching, points, monkeypatch):
    """Listing the columns that can still matter settles nodes with the same optimum. A
    short limit on the list makes it fail at the root and work deeper in the tree."""
    from discopt.decomposition.dantzig_wolfe import enumeration

    monkeypatch.setattr(enumeration, "MOST_POINTS", points)
    listed = 0
    for seed in range(4):
        out = []
        for on in (False, True):
            m, oracle = routing(seed, n=9, K=3, windows=bool(seed % 2))
            res = solve_dantzig_wolfe(
                m,
                time_limit=60,
                oracles=[oracle],
                cuts=False,
                rank1_cuts=False,
                branching=branching,
                enumeration=on,
            )
            out.append((res.status, res.gap_certified, res.objective))
        assert out[0][:2] == out[1][:2] and out[0][1]
        assert out[1][2] == pytest.approx(out[0][2], abs=1e-6)
        listed += res.solver_stats["dantzig_wolfe"]["enumerations"]
    assert listed > 0


def test_enumeration_below_the_root(monkeypatch):
    """Without the root attempt the node's own rows and boxes are in the list and the MILP,
    and a node without an incumbent is left alone."""
    from discopt.decomposition.dantzig_wolfe.enumeration import Enumeration

    listed = 0
    monkeypatch.setattr(Enumeration, "at_root", lambda *a: None)
    late = Enumeration.at_node
    monkeypatch.setattr(
        Enumeration, "at_node", lambda self, node, *a: node.depth and late(self, node, *a)
    )
    for seed in range(4):
        out = []
        for on in (False, True):
            m, oracle = routing(seed, n=9, K=3)
            cost = np.random.default_rng(seed).integers(1, 60, (9, 9)).astype(float)
            x = m._variables[0]
            m.minimize(sum(cost[i, j] * x[k, i, j] for k, i, j in np.ndindex(3, 9, 9) if i != j))
            res = solve_dantzig_wolfe(
                m,
                time_limit=60,
                oracles=[oracle],
                cuts=False,
                rank1_cuts=False,
                diving="none",
                restricted_master_heuristic=False,
                neighborhood=False,
                enumeration=on,
            )
            assert res.gap_certified
            out.append(res.objective)
        assert out[1] == pytest.approx(out[0], abs=1e-6)
        listed += res.solver_stats["dantzig_wolfe"]["enumerations"]
    assert listed > 0


def test_enumeration_needs_no_incumbent():
    """The root is settled by a guess above its bound, with every heuristic off."""
    m, oracle = routing(5, n=12, K=4)
    res = solve_dantzig_wolfe(
        m,
        time_limit=60,
        oracles=[oracle],
        cuts=False,
        rank1_cuts=False,
        diving="none",
        restricted_master_heuristic=False,
        neighborhood=False,
        rounding=False,
    )
    stats = res.solver_stats["dantzig_wolfe"]
    assert res.gap_certified and res.objective == pytest.approx(568.0)
    assert stats["nodes"] == 1 and stats["root_bound"] < 568.0 - 1.0
    assert stats["incumbents"] == {"enumeration": 1}


def test_rank_one_cuts_are_automatic_only_where_they_are_cheap():
    from _dw_models import cutting_stock

    m, oracle = routing(5, n=12, K=4)
    res = solve_dantzig_wolfe(m, time_limit=60, oracles=[oracle], cuts=False, enumeration=False)
    assert res.gap_certified and res.solver_stats["dantzig_wolfe"]["rank1_cuts"] > 0
    res = solve_dantzig_wolfe(cutting_stock(1), time_limit=60)
    assert res.gap_certified and res.solver_stats["dantzig_wolfe"]["rank1_cuts"] == 0
    with pytest.raises(ValueError, match="rank1_cuts"):
        solve_dantzig_wolfe(m, oracles=[oracle], rank1_cuts="sometimes")


def test_a_pricing_oracle_sees_the_users_coordinates():
    """A customer that nearly fills a vehicle has a load variable in [997, 1000]. ``solve``
    used to shift it to [0, 3] first, and the oracle's loads were then outside the block."""
    from discopt.decomposition.dantzig_wolfe.routing import RouteOracle, flat_columns

    dem, Q = np.array([0.0, 997.0, 400.0, 350.0, 300.0]), 1000.0
    pts = np.array([[0, 0], [5, 0], [0, 4], [3, 3], [-4, 1]], float)
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2).round(3)
    n, K = 5, 3
    results = []
    for with_oracle in (True, False):
        m = dm.Model("narrow")
        x = m.binary("x", shape=(K, n, n))
        x.ub = np.broadcast_to(1.0 - np.eye(n), (K, n, n)).copy()
        u = m.continuous("u", shape=(K, n), lb=np.tile(dem, (K, 1)), ub=Q)
        for i in range(1, n):
            m.subject_to(dm.sum(x[:, i, :]) == 1)
        for k in range(K):
            m.subject_to(dm.sum(x[k, 0, 1:]) <= 1)
            for i in range(n):
                m.subject_to(dm.sum(x[k, i, :]) - dm.sum(x[k, :, i]) == 0)
                for j in range(1, n):
                    if i and i != j:
                        m.subject_to(u[k, j] >= u[k, i] + dem[j] - Q * (1 - x[k, i, j]))
        m.minimize(sum(d[i, j] * dm.sum(x[:, i, j]) for i in range(n) for j in range(n)))
        oracle = RouteOracle(flat_columns(x), demand=dem, capacity=Q, load_columns=flat_columns(u))
        opts = dict(decomposition="dantzig_wolfe", dantzig_wolfe_options={"oracles": [oracle]})
        results.append(m.solve(time_limit=60, **(opts if with_oracle else {})))
    assert all(r.gap_certified for r in results)
    assert results[0].objective == pytest.approx(results[1].objective, rel=2e-4)
    assert results[0].solver_stats["dantzig_wolfe"]["pricing_calls"]["route"] > 0
