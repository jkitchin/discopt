"""#2793: Dantzig-Wolfe reformulation and branch-price-and-cut."""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from _dw_models import (
    bin_packing,
    cutting_stock,
    gap,
    lot_sizing,
    nonconvex_blocks,
    random_mip,
)
from discopt.decomposition import solve_lagrangian
from discopt.decomposition.dantzig_wolfe import (
    DantzigWolfeConfig,
    PricingContradiction,
    PricingRequest,
    PricingResult,
    build_reformulation,
    detect_dw_structures,
    read_rows,
    solve_dantzig_wolfe,
)
from discopt.decomposition.dantzig_wolfe import bounds as bd
from discopt.decomposition.dantzig_wolfe.columns import (
    ColumnPool,
    ComponentBounds,
    RankOneCut,
)
from discopt.decomposition.dantzig_wolfe.cuts import packing_rows, separate_rank1
from discopt.decomposition.dantzig_wolfe.detect import resolve_coupling
from discopt.decomposition.dantzig_wolfe.master import RestrictedMaster
from discopt.decomposition.dantzig_wolfe.pricing import KnapsackOracle, MILPOracle, Pricer


def _reform(model, **kw):
    rows = read_rows(model)
    return build_reformulation(rows, resolve_coupling(rows).coupling_rows, **kw)


def _pool(ref):
    return ColumnPool(ref.classes, lambda g, x: float(ref.classes[g].block.c @ x))


def _master(ref, columns, **kw):
    lb, ub = ref.rows.lb[ref.static_cols], ref.rows.ub[ref.static_cols]
    return RestrictedMaster(ref, [], columns, static_lb=lb, static_ub=ub, **kw)


def _check(model_fn, **options):
    """The route against the default solve: same status and optimum, valid bound."""
    ref = model_fn().solve(time_limit=30)
    m = model_fn()
    res = solve_dantzig_wolfe(m, time_limit=30, **options)
    assert res.status == ref.status, (res.status, ref.status)
    if ref.status == "optimal":
        assert res.objective == pytest.approx(ref.objective, abs=1e-5, rel=2e-4)
        assert res.gap_certified
        lo, hi = sorted((res.bound, res.objective))
        assert hi - lo <= 2e-4 * max(1.0, abs(hi))
    return res


# ── bounds ────────────────────────────────────────────────────


def test_clip_duals_zeroes_wrong_signs():
    out = bd.clip_duals(np.array([1.0, -1.0, 1.0, -1.0, 3.0]), ["<=", "<=", ">=", ">=", "=="])
    assert out.tolist() == [0.0, -1.0, 1.0, 0.0, 3.0]


def test_down_sum_is_below_the_exact_sum():
    from fractions import Fraction

    r = np.random.default_rng(0)
    for _ in range(50):
        t = (r.normal(size=30) * 10.0 ** r.integers(-8, 9, 30)).tolist()
        assert Fraction(bd.down_sum(t)) <= sum(map(Fraction, t))


def test_farley_bound_is_valid_and_no_worse_than_lagrangian():
    """On random packings the Farley scaling never exceeds the LP value it bounds."""
    from scipy.optimize import linprog

    r = np.random.default_rng(1)
    checked = 0
    for _ in range(40):
        A = r.integers(0, 4, (3, 8)).astype(float)
        A[:, A.sum(0) == 0] = 1.0
        b, c, K = r.integers(2, 9, 3).astype(float), r.integers(1, 6, 8).astype(float), 20
        lp = linprog(c, A_ub=-A, b_ub=-b, method="highs")
        pi = r.uniform(0, 2, 3)
        z = min(0.0, float(np.min(c - pi @ A)))
        blocks = [(K, z, 0.0)]
        lag = bd.lagrangian_bound(0.0, b, pi, blocks, 0.0)
        far = bd.farley_bound(0.0, b, pi, blocks, [float(c.min())])
        assert far >= lag - 1e-9
        if lp.status == 0 and lp.x.sum() <= K:
            assert max(lag, far) <= lp.fun + 1e-7
            checked += 1
    assert checked > 10


def test_a_missing_pricing_bound_gives_no_bound():
    assert bd.lagrangian_bound(0.0, np.ones(1), np.ones(1), [(2, None, 0.0)], 0.0) == -math.inf


@pytest.mark.parametrize(
    "bound,step,want", [(3.2, 1.0, 4.0), (3.0 + 1e-9, 1.0, 3.0), (3.2, 0, 3.2)]
)
def test_round_up_integral(bound, step, want):
    assert bd.round_up_integral(bound, step, 0.0) == pytest.approx(want, abs=1e-6)


# ── reformulation and detection ───────────────────────────────


def test_identical_blocks_are_aggregated():
    ref = _reform(bin_packing(n=6))
    assert ref.num_blocks == 6 and len(ref.classes) == 1 and ref.classes[0].multiplicity == 6
    assert len(_reform(bin_packing(n=6), aggregate=False).classes) == 6


def test_permuted_identical_blocks_are_aggregated():
    m = dm.Model()
    x = m.binary("x", shape=(2, 3))
    for j in range(3):
        m.subject_to(x[0, j] + x[1, 2 - j] == 1, name=f"c{j}")
        m.mark_coupling(f"c{j}")
    m.subject_to(3 * x[0, 0] + 5 * x[0, 1] + 7 * x[0, 2] <= 10)
    m.subject_to(7 * x[1, 0] + 5 * x[1, 1] + 3 * x[1, 2] <= 10)
    m.minimize(dm.sum(x))
    # Permuting block 2 makes the knapsacks equal but swaps the coupling rows.
    ref = _reform(m)
    assert ref.num_blocks == 2 and len(ref.classes) == 1


@pytest.mark.parametrize(
    "model_fn,blocks",
    [(lambda: bin_packing(n=6), 6), (gap, 3), (cutting_stock, None), (lot_sizing, 3)],
)
def test_detects_the_natural_blocks(model_fn, blocks):
    best = detect_dw_structures(model_fn())[0]
    assert best.num_blocks == (blocks or best.num_blocks) and best.num_blocks >= 2


def test_hypergraph_partitioning_finds_unnamed_structure():
    """Shuffled random blocks whose coupling rows look like every other row."""
    r = np.random.default_rng(3)
    m = dm.Model()
    B, n = 4, 8
    perm = r.permutation(B * n)
    x = m.integer("x", shape=(B * n,), lb=0, ub=4)
    cons = []
    for b in range(B):
        for _ in range(6):
            cols = r.choice(n, 4, replace=False) + b * n
            cons.append((cols, r.integers(1, 9, 4), 12.0 + int(r.integers(5))))
    for _ in range(2):
        cols = np.array([b * n + int(r.integers(n)) for b in range(B)])
        cons.append((cols, r.integers(1, 9, 4), 9.0))
    for t in r.permutation(len(cons)):
        cols, v, rhs = cons[t]
        m.subject_to(sum(int(a) * x[int(perm[j])] for a, j in zip(v, cols)) <= rhs)
    m.maximize(dm.sum(x))
    best = detect_dw_structures(m)[0]
    assert best.num_blocks >= 2 and best.coupling_fraction <= 0.3


def test_kahypar_partitioner():
    pytest.importorskip("kahypar")
    from discopt.decomposition.dantzig_wolfe.detect import _kahypar_cut

    nets = [np.array(c) for c in ([0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7], [3, 4])]
    part = _kahypar_cut(nets, 8, 2)
    assert part is not None and len(set(part[:4].tolist())) == 1 and len(set(part.tolist())) == 2


def test_dec_file_overrides_detection(tmp_path):
    m = gap(agents=2, jobs=4)
    dec = tmp_path / "g.dec"
    caps = "\n".join(f"BLOCK {i + 1}\ncap_{i}" for i in range(2))
    dec.write_text(
        "PRESOLVED\n0\nNBLOCKS\n2\n"
        + caps
        + "\nMASTERCONSS\n"
        + "\n".join(f"assign_{j}" for j in range(4))
        + "\n"
    )
    res = solve_dantzig_wolfe(m, dec_file=str(dec))
    stats = res.solver_stats["dantzig_wolfe"]
    assert stats["detector"] == "dec" and stats["blocks"] == 2 and res.gap_certified


def test_no_structure_is_refused():
    m = dm.Model()
    x = m.binary("x", shape=(3,))
    m.subject_to(x[0] + x[1] + 2 * x[2] <= 2)
    m.maximize(dm.sum(x))
    with pytest.raises(NotImplementedError, match="mark_coupling"):
        solve_dantzig_wolfe(m)


def test_nonlinear_coupling_is_refused():
    m = dm.Model()
    x = m.continuous("x", shape=(4,), lb=0, ub=2)
    m.subject_to(x[0] + x[1] <= 2)
    m.subject_to(x[2] + x[3] <= 2)
    m.subject_to(x[0] * x[2] <= 1, name="nl")
    m.mark_coupling("nl")
    m.maximize(dm.sum(x))
    with pytest.raises(NotImplementedError, match="(?i)linear"):
        solve_dantzig_wolfe(m)


# ── pricing ───────────────────────────────────────────────────


def _requests(model, seed, k=12):
    ref = _reform(model)
    r = np.random.default_rng(seed)
    cls = ref.classes[0]
    blk = cls.block
    for _ in range(k):
        lb, ub = blk.lb.copy(), blk.ub.copy()
        fix = int(r.integers(blk.n))
        if r.random() < 0.4:
            ub[fix] = lb[fix]
        d = np.round(r.normal(size=blk.n) * 10, 2)
        a, b = r.choice(ref.A.shape[0], 2, replace=False)
        pairs = ((int(a), int(b), bool(r.random() < 0.5)),) if r.random() < 0.5 else ()
        yield PricingRequest(0, blk, ref.rows, d, lb, ub, math.inf, pairs=pairs)


@pytest.mark.parametrize("model_fn", [lambda: bin_packing(n=7), lambda: gap(jobs=7)])
def test_knapsack_and_milp_pricing_agree(model_fn):
    knap, milp, both = KnapsackOracle(), MILPOracle(), 0
    for req in _requests(model_fn(), 5):
        if not knap.supports(req):
            continue
        a, b = knap.solve(req), milp.solve(req)
        assert a.empty == b.empty
        if not a.empty:
            va = min(req.value(x) for x in a.points)
            vb = min(req.value(x) for x in b.points)
            assert va == pytest.approx(vb, abs=1e-6)
            assert a.bound <= va + 1e-9 and b.bound <= vb + 1e-6
            assert all(req.admits(x) for x in a.points + b.points)
        both += 1
    assert both >= 5


def test_a_wrong_custom_oracle_raises():
    class Liar:
        name = "liar"

        def supports(self, request):
            return True

        def solve(self, request):
            return PricingResult([np.zeros(request.block.n)], 1.0)

    class Outside(Liar):
        def solve(self, request):
            return PricingResult([np.ones(request.block.n)], None)

    for oracle, text in ((Liar(), "claimed the bound"), (Outside(), "outside block")):
        with pytest.raises(PricingContradiction, match=text):
            solve_dantzig_wolfe(bin_packing(n=6), oracles=[oracle])


def test_a_silent_oracle_gives_no_false_bound():
    """An oracle that proves nothing must leave the solve uncertified, not wrong."""

    class Mute:
        name = "mute"

        def supports(self, request):
            return True

        def solve(self, request):
            return PricingResult([np.zeros(request.block.n)], None, "gave up")

    res = solve_dantzig_wolfe(bin_packing(n=6), oracles=[Mute()], time_limit=5)
    assert not res.gap_certified and res.status not in ("optimal", "infeasible")
    assert res.bound is None or not math.isfinite(res.bound)


def test_pricer_dispatches_to_the_cheapest_oracle():
    ref = _reform(bin_packing(n=5))
    blk = ref.classes[0].block
    req = PricingRequest(0, blk, ref.rows, -np.ones(blk.n), blk.lb, blk.ub, math.inf)
    assert Pricer(ref.rows, []).oracle_for(req).name == "knapsack"
    assert Pricer(ref.rows, [], knapsack=False).oracle_for(req).name == "milp"


# ── master ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "engine", ["rust", pytest.param("highs", marks=pytest.mark.requires_highs)]
)
def test_master_columns_in_place_match_a_fresh_build(engine):
    """Adding columns to the live LP gives the same value and priced-out duals as a build."""
    ref = _reform(bin_packing(n=5))
    blk = ref.classes[0].block
    item = [int(sp.csr_matrix(blk.coupling)[i].indices[0]) for i in range(5)]
    pool = _pool(ref)
    r = np.random.default_rng(2)
    live = _master(ref, [], engine=engine)
    assert live.solve().status == "infeasible"
    done = 0
    for t in range(15):
        x = np.ones(blk.n)
        x[item] = 0.0
        x[item[t] if t < 5 else r.choice(item, 2, replace=False)] = 1.0
        col, fresh = pool.add(0, x)
        if fresh:
            live.add([col])
        a = live.solve()
        b = _master(ref, live.columns, engine=engine).solve()
        assert a.status == b.status
        if a.status == "optimal":
            assert a.value == pytest.approx(b.value, abs=1e-7)
            assert np.all(live.reduced_costs(a) >= -1e-7)
            done += 1
    assert done >= 8


def test_infeasible_master_returns_a_farkas_ray():
    ref = _reform(gap(jobs=5, agents=2))
    pool = _pool(ref)
    cols = [pool.add(g, np.zeros(c.block.n))[0] for g, c in enumerate(ref.classes)]
    m = _master(ref, cols)
    sol = m.solve()
    assert sol.status == "infeasible"
    y, mu = np.asarray(sol.y), np.asarray(sol.mu)
    # Every column has y'a + mu <= 0 and the right-hand side is positive.
    for c in cols:
        assert float(y @ c.a) + mu[c.cls] <= 1e-7
    assert float(y @ ref.b) + float(mu @ m.K) > 1e-7


# ── column-dependent rows ─────────────────────────────────────


def test_component_bounds_and_rank_one_values():
    ref = _reform(bin_packing(n=5))
    pool = _pool(ref)
    blk = ref.classes[0].block
    x = blk.lb.copy()
    j = int(blk.coupling[0].indices[0])
    x[j] = 1.0
    x[np.setdiff1d(np.arange(blk.n), np.unique(blk.coupling.indices))] = 1.0
    col, _ = pool.add(0, x)
    assert ComponentBounds(0, ((j, 1, 1.0),)).value(col) == 1.0
    assert ComponentBounds(0, ((j, -1, 0.0),)).value(col) == 0.0
    assert RankOneCut((0, 1, 2), (1, 1, 1), 2, 1.0).value(col) == 0.0


def test_subset_row_separation_on_the_triangle():
    """Three pairs at 1/2 violate the subset-row cut of their three rows."""
    ref = _reform(bin_packing(n=3, K=3))
    assert len(packing_rows(ref)) == 3
    pool = _pool(ref)
    blk = ref.classes[0].block
    C = sp.csr_matrix(blk.coupling)
    y = np.setdiff1d(np.arange(blk.n), np.unique(C.indices))
    cols = []
    for pair in ((0, 1), (1, 2), (0, 2)):
        x = np.zeros(blk.n)
        x[[C[i].indices[0] for i in pair]] = 1.0
        x[y] = 1.0
        cols.append(pool.add(0, x)[0])
    got = separate_rank1(packing_rows(ref), cols, np.full(3, 0.5), 5, set())
    assert got and got[0].feature.num == (1, 1, 1) and got[0].rhs == 1.0
    assert sum(0.5 * got[0].feature.value(c) for c in cols) == pytest.approx(1.5)


# ── the whole solve ───────────────────────────────────────────


@pytest.mark.parametrize(
    "model_fn",
    [
        lambda: bin_packing(0),
        lambda: bin_packing(1, equality=False),
        lambda: gap(0),
        lambda: gap(1, maximize=True),
        lambda: cutting_stock(0),
        lambda: lot_sizing(0),
    ],
    ids=["binpack-eq", "binpack-ge", "gap-min", "gap-max", "cutstock", "lotsize"],
)
def test_matches_the_default_solve(model_fn):
    _check(model_fn)


# Seeds 4 and 10 need 40-90 nodes (4-11 s); the rest cover the same shapes in under 2 s.
@pytest.mark.parametrize("seed", [s for s in range(14) if s not in (4, 10)])
def test_random_blocks_match_the_default_solve(seed):
    _check(lambda: random_mip(seed))


@pytest.mark.parametrize(
    "options",
    [
        dict(stabilization="none"),
        dict(stabilization="in_out"),
        dict(stabilization="box_step"),
        dict(stabilization="bundle"),
        dict(branching="ryan_foster"),
        dict(branching="vanderbeck", knapsack_oracle=False),
        dict(rank1_cuts=True),
        dict(cuts=False, diving="strong", restricted_master_heuristic=False),
        dict(aggregate_identical=False, node_selection="depth_first", diving="pure"),
        dict(heuristic_pricing=False, columns_per_block=1, early_branching_rounds=2),
        dict(max_master_columns=30, column_age_limit=1, backend="threads"),
        pytest.param(dict(master_engine="highs"), marks=pytest.mark.requires_highs),
    ],
    ids=lambda o: "-".join(o),
)
def test_every_option_gives_the_same_optimum(options):
    _check(lambda: bin_packing(7, n=9), **options)
    _check(lambda: gap(4), **options)


def test_heuristics_off_still_solves():
    _check(
        lambda: gap(2),
        diving="none",
        rounding=False,
        restricted_master_heuristic=False,
        neighborhood=False,
    )


def test_unknown_option_is_refused():
    with pytest.raises(ValueError, match="unknown Dantzig-Wolfe option"):
        solve_dantzig_wolfe(gap(), alpha=0.3)
    with pytest.raises(ValueError, match="stabilization"):
        DantzigWolfeConfig(stabilization="magic")


def test_infeasible_is_certified():
    m = dm.Model()
    x = m.binary("x", shape=(2, 4))
    for j in range(4):
        m.subject_to(x[0, j] + x[1, j] == 1, name=f"a{j}")
        m.mark_coupling(f"a{j}")
    for i in range(2):
        m.subject_to(3 * dm.sum(x[i, :]) <= 5)  # one item each: two of four
    m.minimize(dm.sum(x))
    res = solve_dantzig_wolfe(m)
    assert res.status == "infeasible" and res.gap_certified


def test_time_limit_leaves_a_valid_bound():
    m = gap(3, agents=5, jobs=25)
    opt = gap(3, agents=5, jobs=25).solve(time_limit=30)
    res = solve_dantzig_wolfe(m, time_limit=0.6)
    assert res.wall_time < 5.0
    if res.bound is not None:
        assert res.bound <= opt.objective + 1e-6


def test_root_bound_matches_the_converged_lagrangian_bound():
    """Both routes maximize the same dual function."""
    m = gap(5, agents=3, jobs=8)
    res = solve_dantzig_wolfe(m, max_nodes=1, cuts=False, integral_objective_rounding=False)
    other = gap(5, agents=3, jobs=8)
    for j in range(8):
        other.mark_coupling(f"assign_{j}")
    lag = solve_lagrangian(other, method="bundle", max_iterations=300)
    root = res.solver_stats["dantzig_wolfe"]["root_bound_before_cuts"]
    assert root == pytest.approx(lag.bound, rel=2e-4)


# ── nonlinear blocks ──────────────────────────────────────────


@pytest.mark.requires_pounce
def test_nonconvex_blocks_match_the_default_solve():
    res = _check(lambda: nonconvex_blocks(1))
    stats = res.solver_stats["dantzig_wolfe"]
    assert stats["pricing_calls"].get("minlp", 0) > 0
    assert stats["pricing_certificate"] in ("exact", "dual_bound")


def test_neighborhood_heuristic_completes_a_mixed_integer_point():
    """Lot sizing: the optimum is no combination of single columns per product, so the other
    heuristics miss it at the root; fixing the settled setups finds a better point."""
    off = dict(diving="none", rounding=False, max_nodes=1, handover=False)
    base = solve_dantzig_wolfe(lot_sizing(2, P=4, T=6), neighborhood=False, **off)
    res = solve_dantzig_wolfe(lot_sizing(2, P=4, T=6), **off)
    assert res.objective < base.objective - 1.0
    assert res.solver_stats["dantzig_wolfe"]["incumbents"].get("neighborhood", 0) >= 1


def test_a_long_python_sum_is_read():
    """One ``+`` node per term: a recursive reader overflowed near 1000 terms."""
    n = 1500
    m = dm.Model("long")
    x = m.binary("x", shape=(n,))
    m.subject_to(sum(x[j] for j in range(n)) <= 7)
    m.minimize(sum(-(1.0 + j % 3) * x[j] for j in range(n)))
    rows = read_rows(m)
    assert rows.linear and rows.rows[0].cols.size == n and rows.rows[0].rhs == 7
    np.testing.assert_array_equal(rows.c, [-(1.0 + j % 3) for j in range(n)])


def test_artificial_columns_replace_the_farkas_start():
    off = dict(max_nodes=1, stabilization="none", cuts=False)
    stats = [
        solve_dantzig_wolfe(gap(0), initial_artificials=on, **off).solver_stats["dantzig_wolfe"]
        for on in (False, True)
    ]
    assert stats[0]["farkas_rounds"] > 0 and stats[1]["farkas_rounds"] == 0
    assert stats[1]["root_rounds"] < stats[0]["root_rounds"]
    assert stats[0]["root_bound"] == pytest.approx(stats[1]["root_bound"], abs=1e-6)


def test_detection_prefers_blocks_that_can_tighten_the_bound():
    """Many jobs per agent: the assignment blocks leave a small border but reach only the
    LP bound. The knapsacks must win."""
    m = dm.Model("wide")
    A, J = 3, 40
    x = m.binary("x", shape=(A, J))
    for j in range(J):
        m.subject_to(dm.sum(x[:, j]) == 1)
    for a in range(A):
        m.subject_to(sum((3 + (a * j) % 7) * x[a, j] for j in range(J)) <= 90)
    m.minimize(dm.sum(x))
    best = detect_dw_structures(read_rows(m))[0]
    assert best.num_blocks == A and len(best.coupling_rows) == J


@pytest.mark.requires_highs
@pytest.mark.parametrize("claim", ["bound", "infeasible"])
def test_highs_supplies_pricing_columns_but_never_a_bound(monkeypatch, claim):
    """HiGHS's MIP bound and ``infeasible`` have no proof: a wrong one must not certify."""
    from discopt.solvers import SolveStatus, lp_backend

    real, calls = lp_backend.get_milp_solver, []

    def lying(*a, **k):
        res = real(backend="highs")(*a, **k)
        calls.append(1)
        if claim == "infeasible":
            res.status, res.x, res.bound = SolveStatus.INFEASIBLE, None, None
        elif res.bound is not None:
            res.bound += 5.0
        return res

    monkeypatch.setattr(
        lp_backend,
        "get_milp_solver",
        lambda *a, backend="auto", **k: lying if backend == "highs" else real(*a, backend=backend),
    )
    m = gap(3, 3, 9)
    ref = m.solve(time_limit=30)
    res = m.solve(
        decomposition="dantzig_wolfe",
        time_limit=30,
        dantzig_wolfe_options=dict(pricing_engine="highs", knapsack_oracle=False),
    )
    assert calls
    assert res.gap_certified
    assert res.objective == pytest.approx(ref.objective, abs=1e-6)


def test_a_pricing_bound_is_lowered_to_a_known_point_below_it():
    from types import SimpleNamespace

    from discopt.decomposition.dantzig_wolfe.pricing import Pricer, PricingResult

    req = SimpleNamespace(d=np.array([1e6]), lb=np.zeros(1), ub=np.ones(1), cls=0)
    res = PricingResult([], 2.5, oracle="milp")
    Pricer.check_bound(SimpleNamespace(custom=[]), req, res, 2.0)
    assert res.bound == 2.0


@pytest.mark.parametrize("error", [5.0, -math.inf], ids=["above a point", "no bound"])
def test_a_wrong_or_missing_root_bound_certifies_nothing(monkeypatch, error):
    from discopt.decomposition.dantzig_wolfe import bounds

    real, calls = bounds.lagrangian_bound, []

    def lying(*a):
        calls.append(1)
        return real(*a) + error

    monkeypatch.setattr(bounds, "lagrangian_bound", lying)
    monkeypatch.setattr(bounds, "farley_bound", lambda *a: -math.inf)
    res = gap(3, 3, 9).solve(decomposition="dantzig_wolfe", time_limit=5)
    assert calls and res.objective is not None
    assert not res.gap_certified
    assert res.status in ("feasible", "time_limit")
    assert res.bound is None


@pytest.mark.parametrize("ray_check", [True, False])
def test_a_false_infeasible_master_certifies_nothing(monkeypatch, ray_check):
    """``PersistentLp``'s ``infeasible`` has no certificate. It may only offer a ray: the
    master checks the ray, and past it (``ray_check=False``) a safe bound decides."""
    from discopt.decomposition.dantzig_wolfe.master import RestrictedMaster, RustLP
    from discopt.decomposition.dantzig_wolfe.solver import BranchPriceAndCut

    calls, verdicts = [], []
    farkas = BranchPriceAndCut._farkas_round

    def spy(self, *a):
        out = farkas(self, *a)
        verdicts.append(out[0])
        return out

    def lying(self, time_limit):
        calls.append(1)
        return "infeasible", np.zeros(self.n), np.random.default_rng(len(calls)).normal(size=self.m)

    monkeypatch.setattr(RustLP, "solve", lying)
    monkeypatch.setattr(BranchPriceAndCut, "_farkas_round", spy)
    if not ray_check:
        monkeypatch.setattr(RestrictedMaster, "_checked_ray", lambda self, y: y)
    res = gap(3, 3, 9).solve(
        decomposition="dantzig_wolfe",
        time_limit=5,
        dantzig_wolfe_options=dict(master_engine="rust"),
    )
    assert calls and bool(verdicts) != ray_check
    assert "infeasible" not in verdicts
    assert res.status != "infeasible"
    assert not res.gap_certified or res.objective == pytest.approx(202.0)


def test_detection_does_not_depend_on_the_clock(monkeypatch):
    """#912: a slow machine must not pick another decomposition."""
    from discopt.decomposition.dantzig_wolfe import detect

    rows = read_rows(gap(3, 3, 9))
    want = [(s.detector, s.coupling_rows) for s in detect_dw_structures(rows)]
    ticks = iter(range(0, 10**9, 1000))
    monkeypatch.setattr(detect.time, "monotonic", lambda: float(next(ticks)))
    assert [(s.detector, s.coupling_rows) for s in detect_dw_structures(rows)] == want
    # The count does stop it.
    monkeypatch.setattr(detect, "DETECT_WORK", {detect.ROW: 1, detect.PIN: 1})
    assert len(detect_dw_structures(rows)) <= len(want)


def test_the_partitioner_stops_on_its_work_count():
    from discopt._work_budget import WorkBudget
    from discopt.decomposition.dantzig_wolfe import detect

    rows = read_rows(gap(3, 4, 20))
    full, cut = WorkBudget({}), WorkBudget({detect.PIN: 50})
    detect.partition_columns(rows, 4, full, use_kahypar=False)
    detect.partition_columns(rows, 4, cut, use_kahypar=False)
    assert cut.stopped_on == "work:pin"
    assert cut.spent(detect.PIN) < full.spent(detect.PIN)
