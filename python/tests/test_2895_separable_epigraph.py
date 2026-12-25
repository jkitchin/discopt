"""#2895 -- per-term epigraph columns and root LP rounds on the OA master.

``slay09m`` (18 squares in one objective) was open at 60 s because the master bounded the
sum with one tangent per point. A column per square lets tangents taken at different points
combine. The root LP rounds separate the same rows to convergence before the first tree.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import discopt.modeling as dm
import discopt.solvers.oa as oa
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import Model
from discopt._relax.separable_epigraph import separable_epigraph_for
from discopt.solvers import SolveStatus, milp_simplex
from discopt.solvers.oa_root_lp import argument_ranges, run_root_lp_rounds


def _rows(m):
    return [(i, i + 1, con) for i, con in enumerate(m._constraints)]


def _box(m):
    lb = np.concatenate([np.ravel(v.lb) for v in m._variables]).astype(float)
    ub = np.concatenate([np.ravel(v.ub) for v in m._variables]).astype(float)
    return lb, ub


def _sum_model():
    m = Model("sums")
    x = m.continuous("x", shape=(4,), lb=0.5, ub=3.0)
    m.minimize(3 * (x[0] - 2 * x[1] - 1) ** 2 + dm.exp(-x[2]) - 2 * dm.log(x[3]) + 4 * x[0] + 1.5)
    m.subject_to(2 / x[0] + x[1] ** 3 - dm.sqrt(x[2] + 1) + x[3] <= 6)
    m.subject_to(dm.log(x[0]) + dm.sqrt(x[1]) - x[2] >= -4)
    return m


@pytest.mark.smoke
def test_every_feasible_point_extends_to_the_block_and_its_objective_is_exact():
    m = _sum_model()
    lb, ub = _box(m)
    block = separable_epigraph_for(m, _rows(m), lb, ub)
    assert block is not None and block.has_objective and block.rows == {0, 1}
    assert block.n_cols == 8  # three in the objective, three and two in the rows
    rng = np.random.default_rng(2895)
    for x in rng.uniform(lb, ub, size=(12, 4)):
        block.add_point(x)
    block.add_grid(5)
    block.add_midpoints(rng.uniform(lb, ub))
    start = 5
    rows = block.link_rows(start) + block.pool_rows(start)
    cols_o, vals_o, const = block.objective(start)
    checked = 0
    for x in rng.uniform(lb, ub, size=(400, 4)):
        full = np.concatenate([x, [0.0], block.start_values(x)])
        f = 3 * (x[0] - 2 * x[1] - 1) ** 2 + np.exp(-x[2]) - 2 * np.log(x[3]) + 4 * x[0] + 1.5
        assert full[cols_o] @ vals_o + const == pytest.approx(f, abs=1e-9)
        g0 = 2 / x[0] + x[1] ** 3 - np.sqrt(x[2] + 1) + x[3] - 6
        g1 = -(np.log(x[0]) + np.sqrt(x[1]) - x[2]) - 4
        for k, (cols, vals, rhs) in enumerate(rows):
            if (k == 0 and g0 > 0) or (k == 1 and g1 > 0):
                continue
            assert full[cols] @ vals <= rhs + 1e-9
            checked += 1
        assert np.all(block.start_values(x) >= block.t_lo)
    assert checked > 5000


@pytest.mark.smoke
@pytest.mark.parametrize(
    "body",
    [
        lambda x: x[0] ** 2 - x[1] ** 2,  # wrong curvature
        lambda x: x[0] ** 2 + x[0] * x[1] + x[1] ** 2,  # not separable
        lambda x: x[0] ** 2 + x[1],  # one term: its own tangent is enough
        lambda x: dm.sqrt(x[0]) + x[1] ** 2,  # concave term
        lambda x: x[0] ** 3 + x[1] ** 2,  # x0 may be negative
        lambda x: x[0] + 2 * x[1],
    ],
)
def test_sums_outside_the_class_are_refused(body):
    m = Model("no")
    x = m.continuous("x", shape=(2,), lb=-1.0, ub=3.0)
    m.minimize(x[0])
    m.subject_to(body(x) <= 5)
    lb, ub = _box(m)
    assert separable_epigraph_for(m, _rows(m), lb, ub, folded_rows=False) is None


@pytest.mark.smoke
def test_unbounded_arguments_keep_finite_rows():
    m = Model("open")
    x = m.continuous("x", shape=(2,), lb=-1e20, ub=1e20)
    m.minimize((x[0] - 1) ** 2 + dm.exp(x[1]) + (x[0] + x[1]) ** 2)
    lb, ub = _box(m)
    block = separable_epigraph_for(m, [], lb, ub)
    assert block is not None
    block.add_grid(8, target=1e-3)
    assert not block.pool_term and block.open_terms().tolist() == [0, 1, 2]
    assert block.add_point(np.array([2.0, 1.0])) == 3
    for cols, vals, rhs in block.pool_rows(3):
        assert np.isfinite(vals).all() and np.isfinite(rhs)
    assert np.all(block.t_lo == 0.0)


@pytest.mark.smoke
def test_eta_is_replaced_by_the_objective_sum():
    m = _sum_model()
    lb, ub = _box(m)
    block = separable_epigraph_for(m, _rows(m), lb, ub)
    start = 5
    x = np.array([1.0, 2.0, 1.5, 0.7])
    full = np.concatenate([x, [0.0], block.start_values(x)])
    cols_o, vals_o, const = block.objective(start)
    eta = float(full[cols_o] @ vals_o) + const
    cols, vals, rhs = block.without_eta(np.array([0, 4]), np.array([2.0, -1.0]), 3.0, start)
    assert 4 not in cols
    assert full[cols] @ vals - rhs == pytest.approx(2.0 * x[0] - eta - 3.0)
    same = block.without_eta(np.array([0, 1]), np.array([1.0, 1.0]), 3.0, start)
    assert same[0].tolist() == [0, 1] and same[2] == 3.0


@pytest.mark.smoke
def test_grid_is_refined_until_the_objective_is_within_the_target():
    m = Model("fine")
    x = m.continuous("x", shape=(3,), lb=0.0, ub=[1.0, 2.0, 1e20])
    m.minimize(0.5 * x[0] ** 2 + 2 * dm.exp(-x[1]) + 0.25 * (x[2] + 1) ** 2)
    m.subject_to(x[0] + x[1] + x[2] <= 3)
    lb, ub = _box(m)
    block = separable_epigraph_for(m, _rows(m), lb, ub)
    lp = SimpleNamespace(
        c=np.zeros(3),
        A_ub=sp.csr_matrix(np.ones((1, 3))),
        b_ub=np.array([3.0]),
        A_eq=None,
        b_eq=None,
        bounds=list(zip(lb, ub)),
    )
    terms = block.open_terms()
    assert terms.tolist() == [2]
    t_lo = block.t_lo.copy()
    block.set_ranges(terms, *argument_ranges(lp, block.A[terms], block.const[terms]))
    assert (block.u_lo[2], block.u_hi[2]) == pytest.approx((1.0, 4.0))
    assert np.array_equal(block.t_lo, t_lo)  # a range from the LP proves nothing
    target = 1e-4
    k = block.add_grid(4, target=target)
    assert 4 < k <= 256 and len(block.pool_term) == 3 * k
    slope, rhs, term = map(np.asarray, (block.pool_slope, block.pool_rhs, block.pool_term))
    cols_o, vals_o, const = block.objective(3)
    rng = np.random.default_rng(1)
    worst = 0.0
    for p in rng.uniform([0, 0, 0], [1, 2, 3], size=(2000, 3)):
        u = block.A @ p
        t = np.array([np.max(slope[term == i] * u[i] - rhs[term == i]) for i in range(3)])
        true = 0.5 * p[0] ** 2 + 2 * np.exp(-p[1]) + 0.25 * (p[2] + 1) ** 2
        gap = true - (np.concatenate([p, t])[cols_o] @ vals_o + const)
        assert gap >= -1e-9
        worst = max(worst, gap)
    assert 0.2 * target < worst <= target * 1.01


class _Lp:
    c = np.array([-1.0, -1.0])
    A_ub = sp.csr_matrix(np.array([[1.0, -1.0]]))
    b_ub = np.array([1.0])
    A_eq = None
    b_eq = None
    bounds = [(0.0, 3.0), (0.0, 3.0)]


def _tangents_of_the_disc(x):
    r2 = float(x @ x)
    if r2 <= 5.0 + 1e-9:
        return []
    return [(np.array([0, 1]), 2.0 * x, 5.0 + r2)]


@pytest.mark.smoke
def test_root_rounds_converge_to_the_convex_optimum_from_below():
    out = run_root_lp_rounds(_Lp(), _tangents_of_the_disc, max_rounds=60, max_stalls=60)
    assert out.rounds > 3 and out.rows == out.rounds - (out.exit == "converged")
    assert out.first_value == pytest.approx(-6.0)
    assert out.last_value == pytest.approx(-np.sqrt(10.0), abs=1e-6)
    assert all(v <= -np.sqrt(10.0) + 1e-7 for v in out.values)
    assert out.gain == pytest.approx((6 - np.sqrt(10)) / np.sqrt(10), rel=1e-4)


@pytest.mark.smoke
def test_root_rounds_honour_their_limits():
    assert run_root_lp_rounds(_Lp(), _tangents_of_the_disc, max_rounds=2, max_stalls=9).rounds == 2
    late = run_root_lp_rounds(
        _Lp(), _tangents_of_the_disc, max_rounds=9, max_stalls=9, deadline=0.0
    )
    assert late.rounds == 0 and late.exit == "deadline" and late.gain == 0.0


@pytest.mark.smoke
def test_objective_cutoff_prunes_without_a_point():
    # max 5a + 4b + 3c, 2a + 3b + c <= 5, 4a + b + 2c <= 11, 3a + 4b + 2c <= 8: 13 at (2, 0, 1)
    kw = dict(
        c=np.array([-5.0, -4.0, -3.0]),
        A_ub=np.array([[2.0, 3.0, 1.0], [4.0, 1.0, 2.0], [3.0, 4.0, 2.0]]),
        b_ub=np.array([5.0, 11.0, 8.0]),
        bounds=[(0.0, 5.0)] * 3,
        integrality=np.ones(3),
    )
    above = milp_simplex.solve_milp(**kw, objective_cutoff=-10.5)
    assert above.status == SolveStatus.OPTIMAL and above.objective == pytest.approx(-13.0)
    assert above.bound <= -13.0 + 1e-6
    below = milp_simplex.solve_milp(**kw, objective_cutoff=-13.5)
    assert below.status == SolveStatus.INFEASIBLE and below.x is None
    assert below.bound == -13.5
    with pytest.raises(ValueError, match="not both"):
        milp_simplex.solve_milp(**kw, objective_cutoff=0.0, mip_start=np.zeros(3))


def _placement(n=4):
    """Rectangles on a line: squared distances to targets, big-M order. The same shape as
    ``slay``; small enough to enumerate."""
    rng = np.random.default_rng(3)
    size = rng.integers(2, 5, n).astype(float)
    target = rng.uniform(4, 9, n)
    weight = rng.integers(1, 9, n).astype(float)
    m = Model("placement")
    x = m.continuous("x", shape=(n,), lb=0.0, ub=20.0)
    pairs = list(itertools.combinations(range(n), 2))
    z = m.binary("z", shape=(len(pairs),))
    m.minimize(dm.sum([weight[i] * (x[i] - target[i]) ** 2 for i in range(n)]))
    for k, (i, j) in enumerate(pairs):
        half = 0.5 * (size[i] + size[j])
        m.subject_to(x[i] - x[j] + half <= 24 * (1 - z[k]))
        m.subject_to(x[j] - x[i] + half <= 24 * z[k])
    return m, size, target, weight


def _placement_optimum(size, target, weight):
    from scipy.optimize import minimize

    best = np.inf
    n = len(size)
    for order in itertools.permutations(range(n)):
        cons = [
            {
                "type": "ineq",
                "fun": lambda x, a=a, b=b: x[b] - x[a] - 0.5 * (size[a] + size[b]),
            }
            for a, b in itertools.pairwise(order)
        ]
        start = np.empty(n)
        start[list(order)] = np.linspace(0, 20, n)
        r = minimize(
            lambda x: float(weight @ (x - target) ** 2),
            start,
            bounds=[(0, 20)] * n,
            constraints=cons,
            method="SLSQP",
        )
        if r.success:
            best = min(best, r.fun)
    return best


@pytest.mark.parametrize("on", ["1", "0"])
def test_route_certifies_the_enumerated_optimum_in_both_arms(monkeypatch, on):
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", on)
    monkeypatch.setenv("DISCOPT_OA_ROOT_LP_ROUNDS", on)
    m, size, target, weight = _placement()
    best = _placement_optimum(size, target, weight)
    r = oa.solve_lp_nlp_bb(m, time_limit=60.0)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(best, rel=1e-4)
    assert r.bound <= best * (1 + 1e-6)
    stats = r.solver_stats or {}
    if on == "1":
        assert stats["oa/separable_cols"] == 4.0 and stats["oa/separable_tangents"] > 0
        assert stats["oa/root_lp_rounds"] >= 1
    else:
        assert "oa/separable_cols" not in stats and "oa/root_lp_rounds" not in stats


def test_route_with_separable_rows_and_a_maximised_objective(monkeypatch):
    m = Model("rows")
    x = m.integer("x", shape=(3,), lb=0, ub=4)
    y = m.continuous("y", lb=0.0, ub=10.0)
    m.maximize(2 * x[0] + 3 * x[1] + x[2] + y - (y - 3) ** 2 - (x[2] - 1) ** 2)
    m.subject_to((x[0] - 1) ** 2 + 2 * (x[1] - 1) ** 2 + dm.exp(x[2] - 2) <= 7.5)
    m.subject_to(x[0] + x[1] + x[2] <= 6)
    best = max(
        2 * a + 3 * b + c + 3.25 - (c - 1) ** 2
        for a, b, c in itertools.product(range(5), repeat=3)
        if (a - 1) ** 2 + 2 * (b - 1) ** 2 + np.exp(c - 2) <= 7.5 and a + b + c <= 6
    )
    r = oa.solve_lp_nlp_bb(m, time_limit=60.0)
    assert r.gap_certified and r.objective == pytest.approx(best, abs=1e-3)
    assert r.bound >= best - 1e-6
    assert (r.solver_stats or {})["oa/separable_links"] == 2.0


def test_squares_of_fixed_columns_are_constants():
    from discopt.modeling.core import BinaryOp, Constant

    m = Model("fixed")
    x = m.continuous("x", shape=(2,), lb=-1.0, ub=3.0)
    gone = BinaryOp("**", Constant(3.0), Constant(2.0))
    m.minimize(x[0] ** 2 + 2 * gone + x[1] ** 2)
    lb, ub = _box(m)
    block = separable_epigraph_for(m, [], lb, ub)
    assert block is not None and block.has_objective and block.n_cols == 2
    (link,) = block.links
    # ``t0 + t1 + 18 <= eta``, up to the row's roundoff slack.
    assert link.rhs == pytest.approx(-18.0, abs=1e-9)


@pytest.mark.smoke
def test_a_single_term_row_is_folded_into_its_tangents():
    """``16/x0 <= x1``: grid rows over the model's own columns, no link row."""
    m = Model("hyperbola")
    x = m.continuous("x", shape=(3,), lb=2.0, ub=8.0)
    m.minimize(x[1] + x[2])
    m.subject_to(16 / x[0] - x[1] <= 0)
    m.subject_to(x[0] ** 2 + 1 / x[1] - 3 * x[2] <= 40)
    lb, ub = _box(m)
    block = separable_epigraph_for(m, _rows(m), lb, ub)
    assert block is not None and block.rows == {0, 1}
    assert [link.row for link in block.folded.values()] == [0]
    start = 4
    assert len(block.link_rows(start)) == 1
    assert block.add_grid(16) == 16
    (k,) = block.folded
    folded = [i for i, t in enumerate(block.pool_term) if t == k]
    assert len(folded) == 8 and len(block.pool_term) == 8 + 2 * 16
    rows = [block.pool_row(i, start) for i in folded]
    assert all(max(cols) < 3 for cols, _, _ in rows)
    # Every feasible point satisfies them, and together they follow the curve to 2 %.
    grid = np.linspace(2.0, 8.0, 400)
    implied = np.full(grid.size, -np.inf)
    for cols, vals, rhs in rows:
        a = dict(zip(cols.tolist(), vals.tolist(), strict=True))
        implied = np.maximum(implied, (a[0] * grid - rhs) / -a[1])
    assert np.all(implied <= 16 / grid + 1e-6)
    assert np.max((16 / grid - implied) / (16 / grid)) < 2e-2
    # A master point under the curve is cut; one on it is not.
    under = np.array([4.0, 3.0, 5.0, 0.0, *([1e3] * block.n_cols)])
    assert block.understates(under, start)
    got = block.separate(under, start + block.n_cols, start, fractional=False)
    assert any(row[:3] @ under[:3] > rhs + 0.5 for row, rhs in got)
    on = under.copy()
    on[1] = 4.0
    assert not block.understates(on, start)


def _facility(sites=6, customers=8):
    rng = np.random.default_rng(7)
    cost = 50.0 * ((rng.random((sites, 1, 2)) - rng.random((1, customers, 2))) ** 2).sum(-1)
    fixed = rng.uniform(2.0, 6.0, sites)
    m = Model("ufl")
    x = m.continuous("x", shape=(sites, customers), lb=0.0, ub=1e20)
    y = m.binary("y", shape=(sites,))
    square = [cost[i, j] * x[i, j] ** 2 for i in range(sites) for j in range(customers)]
    m.minimize(dm.sum(square) + dm.sum([fixed[i] * y[i] for i in range(sites)]))
    for j in range(customers):
        m.subject_to(dm.sum([x[i, j] for i in range(sites)]) == 1)
        for i in range(sites):
            m.subject_to(x[i, j] <= y[i])
    # An open set S serves customer j at cost 1 / sum_{i in S} 1/c_ij.
    best = min(
        fixed[list(open_)].sum() + (1.0 / (1.0 / cost[list(open_)]).sum(0)).sum()
        for r in range(1, sites + 1)
        for open_ in itertools.combinations(range(sites), r)
    )
    return m, float(best)


def test_indicator_coupled_squares_start_the_rounds_from_a_grid(monkeypatch):
    seen = []
    grid = oa._PerspectiveEpigraph.add_grid

    def spy(self, per_term, ub):
        seen.append((per_term, [float(ub[t[0]]) for t in self.terms]))
        return grid(self, per_term, ub)

    monkeypatch.setattr(oa._PerspectiveEpigraph, "add_grid", spy)
    m, best = _facility()
    r = oa.solve_lp_nlp_bb(m, time_limit=60.0)
    assert r.gap_certified and r.objective == pytest.approx(best, rel=1e-4)
    assert r.bound <= best * (1 + 1e-6)
    assert seen and set(seen[0][1]) == {1.0}  # from x <= y; the box says 1e20
    assert r.solver_stats["oa/root_lp_adopted"] == 1.0
