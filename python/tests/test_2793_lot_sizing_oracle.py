"""#2793: the lot-sizing pricing oracle against an independent MILP solve of each block."""

from __future__ import annotations

import math
from dataclasses import replace

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from _dw_models import lot_sizing
from discopt.decomposition import solve_dantzig_wolfe
from discopt.decomposition.dantzig_wolfe.lotsizing import LotSizingOracle, lot_sizing_form
from discopt.decomposition.dantzig_wolfe.pricing import PricingRequest
from discopt.decomposition.dantzig_wolfe.problem import INF, Block
from scipy.optimize import LinearConstraint, milp


def _block(r, T, scale=1.0):
    """A random block: columns shuffled, rows shuffled, scaled and of either sense, some
    periods without production or without a setup, stock bounds of all kinds."""
    cols: list[tuple[float, float, bool]] = []

    def new(lo, hi, whole=False):
        cols.append((lo, hi, whole))
        return len(cols) - 1

    rows, sense, rhs = [], [], []
    stock = -1
    for t in range(T):
        row = {}
        if t:
            row[stock] = 1.0
        kind = r.random()
        if kind > 0.1:
            free = kind < 0.25
            top = float(r.integers(2, 15)) / scale
            q = new(
                float(r.integers(0, 2)) / scale if r.random() < 0.15 else 0.0,
                top if free or r.random() < 0.5 else INF,
            )
            row[q] = 1.0
            if not free:
                y = new(0.0, 1.0, True)
                k = float(r.choice([1.0, 0.5, 3.0]))
                flip = r.random() < 0.5
                link = {q: k, y: -k * float(r.integers(2, 15)) / scale}
                rows.append({j: -v if flip else v for j, v in link.items()})
                sense.append(">=" if flip else "<=")
                rhs.append(0.0)
        if t < T - 1 or r.random() < 0.6:
            lo = float(r.integers(-3, 3)) / scale if r.random() < 0.3 else 0.0
            stock = new(lo, lo + float(r.integers(0, 12)) / scale if r.random() < 0.7 else INF)
            row[stock] = -1.0
        k = float(r.choice([1.0, -1.0, 2.0]))
        rows.append({j: k * v for j, v in row.items()})
        sense.append("==")
        rhs.append(k * float(r.integers(-2, 9)) / scale)
    n = len(cols)
    perm, order = r.permutation(n), r.permutation(len(rows))
    A = np.zeros((len(rows), n))
    for i, row in enumerate(rows):
        for j, v in row.items():
            A[i, perm[j]] = v
    lb, ub, whole = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    for j, (a, b, w) in enumerate(cols):
        lb[perm[j]], ub[perm[j]], whole[perm[j]] = a, b, w
    return Block(
        index=0,
        cols=np.arange(n),
        lb=lb,
        ub=ub,
        integer=whole,
        c=np.zeros(n),
        A=sp.csr_matrix(A[order]),
        sense=[sense[i] for i in order],
        b=np.array(rhs)[order],
        coupling=sp.csr_matrix((0, n)),
    )


def _request(blk, r):
    lb, ub = blk.lb.copy(), blk.ub.copy()
    for j in np.flatnonzero(blk.integer):  # branching
        if r.random() < 0.25:
            lb[j] = ub[j] = float(r.integers(0, 2))
    d = r.normal(size=blk.n) * 5
    d[blk.integer] += 8
    return PricingRequest(0, blk, None, d, lb, ub, 0.0)


def _reference(req):
    blk, inf = req.block, np.inf
    lo = np.array([-inf if s == "<=" else b for s, b in zip(blk.sense, blk.b)])
    hi = np.array([inf if s == ">=" else b for s, b in zip(blk.sense, blk.b)])
    ub = np.where(req.ub >= INF, inf, req.ub)
    return milp(
        req.d,
        constraints=LinearConstraint(blk.A, lo, hi),
        bounds=(req.lb, ub),
        integrality=blk.integer.astype(int),
        options={"mip_rel_gap": 0.0},
    )


@pytest.mark.parametrize("scale", [1.0, 10.0])
def test_matches_a_milp_solve(scale):
    """Capacities, stock bounds, opening stock, negative costs, fixed setups."""
    r = np.random.default_rng(int(scale))
    oracle = LotSizingOracle()
    solved = empty = declined = 0
    for _ in range(400):
        req = _request(_block(r, int(r.integers(2, 7)), scale), r)
        if not oracle.supports(req):
            declined += 1
            continue
        got, ref = oracle.solve(req), _reference(req)
        if ref.status == 2:
            assert got.bound == math.inf and not got.points
            empty += 1
            continue
        assert ref.status == 0
        # The reference point uses its solver's tolerance; optimal plans lie on the grid.
        plan = np.round(ref.x * scale) / scale
        assert req.admits(plan)
        assert got.bound == pytest.approx(req.value(plan), abs=1e-9)
        assert got.bound <= req.value(plan)
        (x,) = got.points
        assert req.admits(x)
        assert req.value(x) == pytest.approx(req.value(plan), abs=1e-9)
        solved += 1
    assert solved > 100 and empty > 20 and declined < 100, (solved, empty, declined)


def _plain(**change):
    """Two periods: q0 q1 s0 s1 y0 y1."""
    A = np.zeros((4, 6))
    A[0, [0, 2]] = 1, -1
    A[1, [1, 2, 3]] = 1, 1, -1
    A[2, [0, 4]] = 1, -9
    A[3, [1, 5]] = 1, -9
    kw = dict(
        index=0,
        cols=np.arange(6),
        lb=np.zeros(6),
        ub=np.array([INF, INF, 9.0, 9.0, 1.0, 1.0]),
        integer=np.array([0, 0, 0, 0, 1, 1], bool),
        c=np.zeros(6),
        A=sp.csr_matrix(A),
        sense=["==", "==", "<=", "<="],
        b=np.array([3.0, 4.0, 0.0, 0.0]),
        coupling=sp.csr_matrix((0, 6)),
    )
    kw.update({k: v(kw) if callable(v) else v for k, v in change.items()})
    return Block(**kw)


def _with(A, i, j, v):
    B = A.toarray()
    B[i, j] = v
    return sp.csr_matrix(B)


def test_declines_what_it_cannot_prove():
    """Every row and column must be understood; otherwise a bound would be a guess."""
    oracle = LotSizingOracle()

    def takes(blk):
        z = np.zeros(blk.n)
        return oracle.supports(PricingRequest(0, blk, None, z, blk.lb, blk.ub, 0.0))

    assert takes(_plain())
    refused = [
        _plain(A=lambda k: _with(k["A"], 1, 2, 0.5)),  # stock decays
        _plain(A=lambda k: _with(k["A"], 1, 4, 1.0)),  # setup consumes demand
        _plain(A=lambda k: _with(k["A"], 3, 4, 1.0)),  # setups interact
        _plain(b=np.array([3.0, 4.0, 1.0, 0.0])),  # production without a setup
        _plain(b=np.array([math.pi, 4.0, 0.0, 0.0])),  # not integral at any scale
        _plain(lb=np.array([-1.0, 0, 0, 0, 0, 0])),  # negative production
        _plain(ub=np.array([INF, INF, 9.0, 9.0, 2.0, 1.0])),  # two setups
        _plain(integer=np.zeros(6, bool)),  # fractional setups
        _plain(sense=["==", "==", "<=", ">="]),  # setup limits from below
        _plain(sense=["==", "<=", "<=", "<="]),  # demand may be missed
    ]
    assert [takes(b) for b in refused] == [False] * len(refused)
    q = PricingRequest(0, _plain(), None, np.zeros(6), np.zeros(6), _plain().ub, 0.0)
    q.pairs = ((0, 1, True),)
    assert not oracle.supports(q)


def test_reads_the_periods_in_order():
    ps = lot_sizing_form(_plain())
    assert [(p.demand, p.make, p.stock, p.setup, p.most) for p in ps] == [
        (3.0, 0, 2, 4, 9.0),
        (4.0, 1, 3, 5, 9.0),
    ]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lot_sizing_models_are_priced_by_it(seed):
    ref = lot_sizing(seed).solve(time_limit=60)
    res = solve_dantzig_wolfe(lot_sizing(seed), time_limit=30)
    assert res.status == ref.status == "optimal"
    assert res.objective == pytest.approx(ref.objective, abs=1e-4 * abs(ref.objective))
    assert set(res.solver_stats["dantzig_wolfe"]["pricing_calls"]) == {"lot_sizing"}


def test_the_option_turns_it_off():
    m = lot_sizing(0)
    res = m.solve(
        time_limit=30,
        decomposition="dantzig_wolfe",
        dantzig_wolfe_options=dict(lot_sizing_oracle=False),
    )
    assert res.gap_certified
    assert "lot_sizing" not in res.solver_stats["dantzig_wolfe"]["pricing_calls"]
    assert isinstance(m, dm.Model)


def test_probe_gives_the_minimum_for_both_values_of_every_setup():
    r = np.random.default_rng(3)
    oracle, finite, empty = LotSizingOracle(), 0, 0
    for _ in range(80):
        req = _request(_block(r, int(r.integers(2, 6))), r)
        if not oracle.supports(req):
            continue
        for j, ends in oracle.probe(req).items():
            for v, low in enumerate(ends):
                one = replace(req, lb=req.lb.copy(), ub=req.ub.copy())
                if not req.lb[j] <= v <= req.ub[j]:
                    assert low == math.inf
                    continue
                one.lb[j] = one.ub[j] = v
                ref = _reference(one)
                if ref.status == 2:
                    assert low == math.inf
                    empty += 1
                    continue
                best = req.value(np.round(ref.x))
                assert best - 1e-9 <= low + 1e-9 and low <= best
                finite += 1
    assert finite > 100 and empty > 20, (finite, empty)


def _tight(seed, P=4, T=6):
    """Capacitated lot sizing in which the capacity rows bind."""
    r = np.random.default_rng(seed)
    d, st = r.integers(5, 40, (P, T)).astype(float), r.integers(50, 300, P).astype(float)
    h, need = r.integers(1, 5, P).astype(float), np.cumsum(d.sum(0)) / np.arange(1, T + 1)
    cap = float(np.ceil(1.15 * need.max()))
    m = dm.Model(f"clsp{seed}")
    q = m.continuous("q", shape=(P, T), lb=0, ub=cap)
    s = m.continuous("s", shape=(P, T), lb=0, ub=float(d.sum()))
    y = m.binary("y", shape=(P, T))
    for t in range(T):
        m.subject_to(dm.sum(q[:, t]) <= cap, name=f"cap_{t}")
        for p in range(P):
            m.subject_to((s[p, t - 1] if t else 0) + q[p, t] - s[p, t] == d[p, t])
            m.subject_to(q[p, t] <= cap * y[p, t])
    m.minimize(sum(st[p] * y[p, t] + h[p] * s[p, t] for p in range(P) for t in range(T)))
    return m


def test_fixing_setups_keeps_the_optimum():
    fixed = 0
    for seed in range(4):
        got = [
            solve_dantzig_wolfe(_tight(seed), time_limit=60, probing=on, handover=False)
            for on in (False, True)
        ]
        assert all(q.gap_certified for q in got)
        assert got[1].objective == pytest.approx(got[0].objective, rel=2e-4)
        assert got[0].solver_stats["dantzig_wolfe"]["fixings"] == 0
        fixed += got[1].solver_stats["dantzig_wolfe"]["fixings"]
    assert fixed > 20


def test_models_without_probing_oracles_pay_nothing():
    from _dw_models import gap

    calls = []
    for on in (False, True):
        res = solve_dantzig_wolfe(gap(2, agents=4, jobs=14), time_limit=60, probing=on)
        stats = res.solver_stats["dantzig_wolfe"]
        assert res.gap_certified and stats["nodes"] > 1
        calls.append((stats["nodes"], stats["pricing_calls"], stats["fixings"]))
    assert calls[0] == calls[1]


def test_small_models_are_finished_on_the_milp_engine():
    """Same optimum as the tree, at the root; and a cut-off search leaves a valid bound."""
    handed = 0
    for seed in range(4):
        tree = solve_dantzig_wolfe(_tight(seed), time_limit=60, handover=False)
        fast = solve_dantzig_wolfe(_tight(seed), time_limit=60)
        assert tree.gap_certified and fast.gap_certified
        assert fast.objective == pytest.approx(tree.objective, rel=2e-4)
        assert tree.solver_stats["dantzig_wolfe"]["handovers"] == 0
        if fast.solver_stats["dantzig_wolfe"]["handovers"]:
            handed += 1
            assert fast.solver_stats["dantzig_wolfe"]["nodes"] == 1
    assert handed >= 2


def test_the_tree_goes_on_when_the_milp_engine_stops_early(monkeypatch):
    import discopt.modeling.core as core
    from discopt.decomposition.dantzig_wolfe import handover

    want = _tight(1).solve(time_limit=60)
    real, stopped = core.Model.solve, []

    def cut_short(self, **kw):
        res = real(self, **kw)
        # What a stopped search returns: no point, and a bound below the optimum.
        res.status, res.gap_certified, res.x = "time_limit", False, None
        res.bound = 0.97 * want.objective
        stopped.append(kw["max_nodes"])
        return res

    monkeypatch.setattr(core.Model, "solve", cut_short)
    got = solve_dantzig_wolfe(_tight(1), time_limit=60)
    assert stopped == [handover.MOST_NODES]
    assert got.gap_certified and got.solver_stats["dantzig_wolfe"]["nodes"] > 1
    assert got.objective == pytest.approx(want.objective, rel=2e-4)


def test_handing_over_any_linear_model_and_the_maximize_sense():
    from _dw_models import gap, random_mip

    handed = 0
    for build in (lambda s: gap(s, maximize=True), lambda s: random_mip(s)):
        for seed in range(6):
            want = build(seed).solve(time_limit=60)
            got = solve_dantzig_wolfe(build(seed), time_limit=60, handover=True)
            assert got.status == want.status and got.gap_certified
            if want.objective is not None:
                assert got.objective == pytest.approx(want.objective, rel=2e-4, abs=1e-5)
            handed += got.solver_stats.get("dantzig_wolfe", {}).get("handovers", 0)
    assert handed >= 2, handed
