"""#2793: the lot-sizing pricing oracle against an independent MILP solve of each block."""

from __future__ import annotations

import math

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
