"""#2793: knapsack pricing under Ryan-Foster pairs and rank-1 cuts, and the branching order."""

import numpy as np
import pytest
from _dw_models import bin_packing, gap
from discopt import modeling as dm
from discopt.decomposition.dantzig_wolfe import read_rows, solve_dantzig_wolfe
from discopt.decomposition.dantzig_wolfe.columns import ComponentBounds, RankOneCut
from discopt.decomposition.dantzig_wolfe.detect import detect_dw_structures
from discopt.decomposition.dantzig_wolfe.pricing import (
    BranchedKnapsackOracle,
    KnapsackOracle,
    MILPOracle,
    PricingRequest,
)
from discopt.decomposition.dantzig_wolfe.problem import build_reformulation


def _blocks(m):
    rows = read_rows(m)
    return rows, build_reformulation(rows, list(detect_dw_structures(rows)[0].coupling_rows))


def _oracles():
    milp = MILPOracle("rust")
    return BranchedKnapsackOracle(KnapsackOracle(), milp), milp


def test_agrees_with_the_milp():
    r = np.random.default_rng(0)
    seen = {"priced": 0, "empty": 0}
    for seed in range(40):
        m = bin_packing(seed, n=9, K=4) if seed % 2 else gap(seed)
        rows, ref = _blocks(m)
        ours, milp = _oracles()
        blk, R = ref.classes[0].block, ref.b.size
        for _ in range(6):
            lb, ub = blk.lb.copy(), blk.ub.copy()
            for j in range(blk.n):
                u = r.random()
                lb[j], ub[j] = (0, 0) if u < 0.06 else (1, 1) if u < 0.12 else (lb[j], ub[j])
            pairs = tuple(
                (*map(int, r.choice(R, 2, replace=False)), bool(r.integers(2)))
                for _ in range(r.integers(0, 4))
            )
            cuts = tuple(
                (
                    RankOneCut(
                        tuple(map(int, r.choice(R, 3, replace=False))),
                        tuple(map(int, r.integers(1, 3, 3))),
                        int(r.integers(2, 4)),
                        1.0,
                    ),
                    -float(np.round(8 * r.random(), 2)),
                )
                for _ in range(r.integers(1, 5))
            )
            d = np.round(r.normal(-3, 6, blk.n), 2)
            q = PricingRequest(0, blk, rows, d, lb, ub, 0.0, pairs=pairs, features=cuts)
            if not ours.supports(q):  # a pair that names one row twice, for instance
                continue
            a, b = ours.solve(q), milp.solve(q)
            assert a.oracle == "branched_knapsack" and a.empty == b.empty
            if a.empty:
                seen["empty"] += 1
                continue
            seen["priced"] += 1
            assert a.bound == pytest.approx(b.bound, abs=1e-6)
            assert a.bound <= q.value(a.points[0]) <= a.bound + 1e-6
            assert all(q.admits(x) for x in a.points)
    assert seen["priced"] > 100 and seen["empty"] > 3, seen


def test_declines_what_it_does_not_read():
    rows, ref = _blocks(bin_packing(1))
    blk = ref.classes[0].block
    ours, _ = _oracles()

    def request(**kw):
        return PricingRequest(0, blk, rows, np.zeros(blk.n), blk.lb, blk.ub, 0.0, **kw)

    cut = RankOneCut((0, 1, 2), (1, 1, 1), 2, 1.0)
    assert ours.supports(request(pairs=((0, 1, True),), features=((cut, -1.0),)))
    assert not ours.supports(request())  # the plain knapsack oracle's
    assert not ours.supports(request(features=((cut, 1.0),)))
    assert not ours.supports(request(features=((ComponentBounds(0, ((0, 1, 1.0),)), -1.0),)))


def two_sizes(seed):
    """Bins of two sizes at different costs."""
    r = np.random.default_rng(91000 + seed)
    n = int(r.integers(12, 30))
    w = r.integers(10, 60, n)
    free: list[int] = []
    for v in sorted(w.tolist(), reverse=True):
        k = next((k for k, f in enumerate(free) if f >= v), None)
        if k is None:
            free.append(100 - v)
        else:
            free[k] -= v
    small, large = len(free), max(2, len(free) // 2)
    cap, cost = [100] * small + [150] * large, [10] * small + [14] * large
    m = dm.Model()
    x, y = m.binary("x", shape=(n, small + large)), m.binary("y", shape=(small + large,))
    for i in range(n):
        m.subject_to(dm.sum(x[i, :]) == 1)
    for k, (C, _) in enumerate(zip(cap, cost)):
        m.subject_to(sum(int(w[i]) * x[i, k] for i in range(n)) <= C * y[k])
    m.minimize(sum(f * y[k] for k, f in enumerate(cost)))
    return m


@pytest.mark.parametrize("seed, optimum", [(0, 82.0), (7, 120.0)])
def test_the_number_of_blocks_is_branched_on_first(seed, optimum):
    """Branching on which size serves an item left both open after 300 nodes."""
    res = solve_dantzig_wolfe(two_sizes(seed), max_nodes=60)
    assert res.gap_certified and res.objective == pytest.approx(optimum)


@pytest.mark.parametrize("branching", ["ryan_foster", "auto"])
def test_rank1_cuts_and_pairs_need_no_milp(branching):
    m = gap(2, agents=4, jobs=14)
    ref = m.solve().objective
    res = solve_dantzig_wolfe(gap(2, agents=4, jobs=14), rank1_cuts=True, branching=branching)
    assert res.gap_certified and res.objective == pytest.approx(ref)
