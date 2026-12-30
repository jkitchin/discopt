"""#2441 item 7: DINS, GINS, crossover and ALNS, ported from SCIP's ``heur_dins.c``,
``heur_gins.c``, ``heur_crossover.c`` and ``heur_alns.c`` (+ its bandits).

Layer 1 (soundness), layer 2 (each neighbourhood fixes exactly the set its
definition names) and layer 3 (edge cases) of
``docs/dev/minlp-primal-heuristics-plan.md``. Before this change
``discopt._relax.lns`` and ``discopt.heuristics.{dins,gins,crossover,alns}`` did not
exist. The invariants are checked against hand-computed sets, not against the
module's own helpers.
"""

from __future__ import annotations

import math
import os

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax import lns
from discopt.modeling import from_nl
from discopt.validation.feasibility import verify_point

CORPUS = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


def _corpus(name):
    return from_nl(os.path.join(CORPUS, f"{name}.nl"))


N = 12


def _knap():
    """A knapsack with a convex continuous part: poor incumbents are easy to state."""
    rng = np.random.default_rng(0)
    m = dm.Model("lns_knap")
    x = m.binary("x", shape=(N,))
    y = m.continuous("y", shape=(N,), lb=0, ub=4)
    w = rng.uniform(1, 3, N)
    v = rng.uniform(1, 5, N)
    m.subject_to(dm.sum(w[i] * x[i] for i in range(N)) <= 0.4 * w.sum())
    for i in range(N):
        m.subject_to(y[i] <= 4 * x[i])
    m.minimize(dm.sum(-v[i] * x[i] + 0.3 * (y[i] - 2) ** 2 - 0.5 * y[i] for i in range(N)))
    return m, x, y


def _pt(x, y, xs, ys=None):
    xs = np.asarray(xs, dtype=float)
    return {x.name: xs, y.name: (2.5 * xs if ys is None else np.asarray(ys, dtype=float))}


def _flat(m, d):
    return np.concatenate([np.ravel(d[v.name]) for v in m._variables])


def _singletons(x, y, k=4):
    out = []
    for i in range(k):
        e = np.zeros(N)
        e[i] = 1
        out.append(_pt(x, y, e))
    return out


# --------------------------------------------------------------------------- layer 1


@pytest.mark.parametrize("name", ["dins", "gins", "crossover", "alns"])
def test_every_reported_point_is_verified_and_improves(name):
    m, x, y = _knap()
    inc = _pt(x, y, np.zeros(N))
    pool = _singletons(x, y)
    r = heuristics.available()[name](m, incumbent=inc, pool=pool, start=None, time_limit=30)
    if r.status == "found":
        assert r.verified and verify_point(m, r.x_flat).ok
        inc_obj = verify_point(m, _flat(m, inc), with_objective=True).objective
        assert r.objective < inc_obj
    else:
        assert r.x_flat is None


def test_infeasible_incumbent_raises():
    m, x, y = _knap()
    bad = _pt(x, y, np.ones(N))  # breaks the capacity row
    with pytest.raises(ValueError, match="incumbent is not feasible"):
        heuristics.crossover(m, incumbent=bad, pool=[], time_limit=5)


def test_infeasible_pool_points_are_dropped():
    m, x, y = _knap()
    inc = _pt(x, y, np.zeros(N))
    pool = [_pt(x, y, np.ones(N))] + _singletons(x, y, 3)
    r = heuristics.crossover(m, incumbent=inc, pool=pool, time_limit=10)
    assert r.stats["pool"] == 4
    assert len(r.stats["pool_dropped"]) == 1


@pytest.mark.parametrize("name", ["dins", "alns"])
def test_model_box_and_rows_are_restored(name):
    m = _corpus("nvs03")
    before = [(np.array(v.lb, copy=True), np.array(v.ub, copy=True)) for v in m._variables]
    n_rows = len(m._constraints)
    r0 = m.solve(time_limit=20)
    heuristics.available()[name](m, incumbent=r0, time_limit=10)
    assert len(m._constraints) == n_rows
    for v, (lb, ub) in zip(m._variables, before):
        np.testing.assert_array_equal(v.lb, lb)
        np.testing.assert_array_equal(v.ub, ub)


@pytest.mark.parametrize("name", ["crossover", "alns"])
def test_improved_point_passes_scips_check(name):
    """The point is checked by SCIP's ``checkSol`` (absolute 1e-6) on the same model
    stated independently in PySCIPOpt, not through discopt's verifier."""
    pyscipopt = pytest.importorskip("pyscipopt")
    m, x, y = _knap()
    r = heuristics.available()[name](
        m, incumbent=_pt(x, y, np.zeros(N)), pool=_singletons(x, y), time_limit=30
    )
    assert r.status == "found", r.reason
    rng = np.random.default_rng(0)
    w = rng.uniform(1, 3, N)
    v = rng.uniform(1, 5, N)
    s = pyscipopt.Model()
    s.hideOutput()
    xs = [s.addVar(f"x{i}", vtype="B") for i in range(N)]
    ys = [s.addVar(f"y{i}", lb=0, ub=4) for i in range(N)]
    t = s.addVar("t", lb=None)
    s.addCons(pyscipopt.quicksum(w[i] * xs[i] for i in range(N)) <= 0.4 * w.sum())
    for i in range(N):
        s.addCons(ys[i] <= 4 * xs[i])
    s.addCons(
        pyscipopt.quicksum(-v[i] * xs[i] + 0.3 * (ys[i] - 2) ** 2 - 0.5 * ys[i] for i in range(N))
        <= t
    )
    s.setObjective(t)
    sol = s.createSol()
    xv, yv = r.x_flat[:N], r.x_flat[N:]
    for i in range(N):
        s.setSolVal(sol, xs[i], float(xv[i]))
        s.setSolVal(sol, ys[i], float(yv[i]))
    s.setSolVal(sol, t, float(r.objective))
    assert s.checkSol(sol, completely=True, original=True)


# --------------------------------------------------------------------------- layer 2


def _cols(n_bin, n_int, lb_int=0.0, ub_int=10.0):
    # binaries, general integers, then one continuous column
    lb = np.r_[np.zeros(n_bin), np.full(n_int, lb_int), -5.0]
    ub = np.r_[np.ones(n_bin), np.full(n_int, ub_int), 5.0]
    is_int = np.r_[np.ones(n_bin + n_int, bool), False]
    is_bin = np.r_[np.ones(n_bin, bool), np.zeros(n_int + 1, bool)]
    order = np.arange(n_bin + n_int)
    return lns.Columns(lb, ub, is_int, is_bin, order)


def test_dins_fixes_binaries_where_incumbent_relaxation_and_root_agree():
    cols = _cols(6, 0)
    inc = np.array([1, 0, 1, 0, 1, 0, 0.3])
    lp = np.array([1, 0, 0.5, 0, 1, 0.2, 0.0])
    root = np.array([1, 0, 1, 1, 1, 0, 0.0])
    nb, why = lns.dins_neighborhood(cols, inc, lp, root, min_fixing_rate=0.0)
    assert nb is not None, why
    fixed = {j for j in range(6) if nb.hi[j] - nb.lo[j] < 0.5}
    assert fixed == {0, 1, 4}  # 2: lp differs, 3: root differs, 5: lp differs
    for j in fixed:
        assert nb.lo[j] == inc[j]
    assert nb.hamming is None  # 3 free binaries <= 18


def test_dins_delta_drops_binaries_where_the_pool_disagrees():
    cols = _cols(4, 0)
    inc = np.array([1, 0, 1, 0, 0.0])
    other = np.array([1, 1, 1, 0, 0.0])
    st = lns.DinsState()
    nb, _ = lns.dins_neighborhood(
        cols, inc, inc, inc, pool=[inc, other], nsols_found=2, state=st, min_fixing_rate=0.0
    )
    fixed = {j for j in range(4) if nb.hi[j] - nb.lo[j] < 0.5}
    assert fixed == {0, 2, 3}


def test_dins_integer_bounds_follow_scips_rule():
    # lp - mip >= 0.5 -> [mip, floor(2 lp - mip)]; mip >= lp -> [ceil(2 lp - mip), mip]
    assert lns.dins_integer_bounds(5.0, 3.0, 0, 10) == (3.0, 7.0)
    assert lns.dins_integer_bounds(2.0, 5.0, 0, 10) == (0.0, 5.0)
    assert lns.dins_integer_bounds(4.2, 4.0, 0, 10) == (4.0, 4.0)
    assert lns.dins_integer_bounds(9.0, 6.0, 0, 10) == (6.0, 10.0)


def test_dins_adds_a_hamming_row_past_the_neighborhood_size():
    cols = _cols(30, 0)
    inc = np.r_[np.zeros(30), 0.0]
    lp = np.r_[np.zeros(10), np.full(20, 0.5), 0.0]
    nb, why = lns.dins_neighborhood(cols, inc, lp, inc, min_fixing_rate=0.3)
    assert nb is not None, why
    idx, ref, rhs = nb.hamming
    assert set(idx.tolist()) == set(range(10, 30)) and rhs == 18.0
    assert np.all(ref == 0)


def test_gins_fixes_exactly_the_columns_beyond_the_distance():
    # A chain x0 - x1 - ... - x9 (row i couples i and i+1).
    n = 10
    rows = np.repeat(np.arange(n - 1), 2)
    colsj = np.ravel(np.c_[np.arange(n - 1), np.arange(1, n)])
    g = lns.VariableGraph(n, rows, colsj, n - 1)
    d = g.bfs([4])
    np.testing.assert_array_equal(d, np.abs(np.arange(n) - 4))
    np.testing.assert_array_equal(
        g.bfs([4], 2), np.where(np.abs(np.arange(n) - 4) <= 2, np.abs(np.arange(n) - 4), -1)
    )
    lb, ub = np.zeros(n), np.full(n, 3.0)
    cols = lns.Columns(lb, ub, np.ones(n, bool), np.zeros(n, bool), np.arange(n))
    inc = np.arange(n) % 4 * 1.0
    root = np.zeros(n)
    grad = np.ones(n)
    nb, why, rh = lns.gins_neighborhood(
        g, cols, inc, root, grad, max_distance=2, min_fixing_rate=0.3
    )
    assert nb is not None, why
    free = {j for j in range(n) if nb.hi[j] - nb.lo[j] >= 0.5}
    # the free set is a graph ball: contiguous, within distance 2 of its centre
    lo_, hi_ = min(free), max(free)
    assert free == set(range(lo_, hi_ + 1)) and hi_ - lo_ <= 4
    for j in set(range(n)) - free:
        assert nb.lo[j] == nb.hi[j] == inc[j]


def test_gins_potential_is_the_objective_change_over_the_ball():
    inc = np.array([1.0, 2.0, 0.0])
    root = np.array([0.5, 2.5, 7.0])
    c = np.array([2.0, -1.0, 0.0])
    assert lns.gins_potential(np.array([0, 1, 2]), inc, root, c) == pytest.approx(1.0 + 0.5)


def test_crossover_fixes_exactly_the_agreement_set():
    cols = _cols(5, 1)
    a = np.array([1, 0, 1, 1, 0, 4, 0.0])
    b = np.array([1, 0, 0, 1, 0, 4, 1.0])
    c = np.array([1, 1, 1, 1, 0, 4, 2.0])
    pool = [lns.PoolSolution(p, float(k), f"s{k}") for k, p in enumerate((a, b, c))]
    nb, why, sel = lns.crossover_neighborhood(cols, pool, min_fixing_rate=0.0)
    assert sel == [0, 1, 2], why
    fixed = {j for j in range(6) if nb.hi[j] - nb.lo[j] < 0.5}
    assert fixed == {0, 3, 4, 5}
    # the same tuple is not tried twice
    nb2, why2, _ = lns.crossover_neighborhood(
        cols,
        pool,
        state=lns.CrossoverState(tried={tuple(sorted(id(p) for p in pool))}),
        min_fixing_rate=0.0,
    )
    assert nb2 is None


def test_cutoff_asks_for_minimprove_of_the_gap():
    assert lns.cutoff_value(10.0, 0.0, 0.01) == pytest.approx(9.9)
    assert lns.cutoff_value(10.0, None, 0.01) == pytest.approx(9.9)
    assert lns.cutoff_value(-10.0, None, 0.01) == pytest.approx(-10.1)
    assert lns.cutoff_value(10.0, 10.0, 0.01) < 10.0  # sumepsilon below the incumbent


def test_exp3ix_matches_scips_update():
    b = lns.Exp3IX(3, seed=1)
    b.update(1, 0.25)
    g = math.sqrt(math.log(3) / (4 * 1 * 3))
    w1 = math.exp(-2 * g * (0.75 / (1 / 3 + g)))
    np.testing.assert_allclose(b.weights, [1.0, w1, 1.0])
    assert b.iter == 2


def test_ucb_tries_every_arm_first_then_the_upper_bound():
    b = lns.Ucb(3, seed=2)
    seen = []
    for _ in range(3):
        a = b.select()
        seen.append(a)
        b.update(a, 1.0 if a == 2 else 0.0)
    assert sorted(seen) == [0, 1, 2]
    assert b.select() == 2


def test_eps_greedy_and_exp3_prefer_the_rewarded_arm():
    for kind in ("g", "e", "i"):
        b = lns.make_bandit(kind, 3, seed=3)
        for _ in range(200):
            a = b.select()
            b.update(a, 1.0 if a == 0 else 0.0)
        p = b.probabilities()
        assert int(np.argmax(p)) == 0, (kind, p)
    with pytest.raises(ValueError):
        lns.make_bandit("x", 3)


def test_alns_fixing_rate_moves_like_scips():
    fr = lns.FixingRate()
    fr.update("optimal", 0)
    assert fr.target == pytest.approx(0.7) and fr.increment == pytest.approx(0.15)
    fr.update("nodelimit", 0)
    assert fr.target == pytest.approx(0.85)
    fr.update("nodelimit", 1)  # found something: unchanged
    assert fr.target == pytest.approx(0.85)


def test_alns_neighborhood_meets_its_target_rate():
    m, x, y = _knap()
    cols = lns.Columns.of(m)
    inc = _flat(m, _pt(x, y, np.zeros(N)))
    lp = inc.copy()
    lp[:N] = 0.5
    pool = [lns.PoolSolution(inc, 0.0)]
    ctx = lns.LnsContext(
        model=m, cols=cols, pool=pool, x_lp=lp, x_root=lp, lower_bound=None, nodes=0
    )
    al = lns.Alns()
    for arm in ("rins", "localbranching", "rens", "dins"):
        nb, why = al.neighborhood(arm, ctx)
        assert nb is not None, (arm, why)
        tgt = al.rates[arm].target
        assert tgt - lns.ALNS_FIXTOL - 1 / N <= nb.fixing_rate <= tgt + lns.ALNS_UNFIXTOL, arm


def test_alns_stall_budget_follows_scips_formula():
    al = lns.Alns()
    # no call yet, every arm still uninitialised: initfactor 1/7
    assert al.stall_nodes(10_000) == int(min(5000, int(0.1 * 10_000) + 500) * (1 / 7))
    # the offset alone funds the first call (500 / 7 >= 50 target nodes) ...
    assert al.may_run(0)
    # ... and nodes spent in earlier sub-solves are paid back first
    al.usednodes = 500
    assert not al.may_run(0)


# --------------------------------------------------------------------------- layer 3


@pytest.mark.parametrize("name", ["dins", "gins", "crossover", "alns"])
def test_declines_without_incumbent_or_integers(name):
    fn = heuristics.available()[name]
    m, x, y = _knap()
    assert fn(m, time_limit=5).status == "declined"
    c = dm.Model("cont")
    z = c.continuous("z", lb=-1, ub=1)
    c.minimize(z * z)
    assert fn(c, incumbent={z.name: np.array(0.5)}, time_limit=5).status == "declined"


@pytest.mark.parametrize("name", ["dins", "gins", "crossover", "alns"])
def test_unknown_option_raises(name):
    m, x, y = _knap()
    with pytest.raises(TypeError, match="unknown options"):
        heuristics.available()[name](m, incumbent=_pt(x, y, np.zeros(N)), bogus=1)


def test_crossover_declines_with_too_few_solutions():
    m, x, y = _knap()
    r = heuristics.crossover(m, incumbent=_pt(x, y, np.zeros(N)), time_limit=5)
    assert r.status == "declined" and "pool solutions" in r.reason


def test_alns_rejects_unknown_arms():
    with pytest.raises(ValueError, match="unknown ALNS arm"):
        lns.Alns(["rins", "mutation"])


def test_sub_solve_is_marked_and_never_nests():
    m, x, y = _knap()
    seen = []
    import discopt.solver as S

    orig = S.solve_model

    def spy(*a, **k):
        seen.append((lns.in_sub_solve(), k.get("_lns_enabled")))
        return orig(*a, **k)

    S.solve_model = spy
    try:
        heuristics.crossover(
            m, incumbent=_pt(x, y, np.zeros(N)), pool=_singletons(x, y), time_limit=10
        )
    finally:
        S.solve_model = orig
    assert seen and all(s == (True, False) for s in seen)
    assert not lns.in_sub_solve()


# --------------------------------------------------------------------------- solve


@pytest.mark.parametrize("key,default_on", [("dins", False), ("gins", True), ("alns", True)])
def test_registered_and_defaults(key, default_on):
    """GINS and ALNS graduated on their §5 panel (2026-12-08); DINS stays OFF, as in
    SCIP, and is a documented opt-in."""
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, SolverTuning

    assert key in heuristics.available()
    assert key in heuristics.SOLVE_KEYS
    assert (key in DEFAULT_OFF_HEURISTICS) is not default_on
    assert SolverTuning().heuristic_runs(key) is default_on
    assert not SolverTuning().with_heuristics({key: False}).heuristic_runs(key)
    assert SolverTuning().with_heuristics({key: True}).heuristic_runs(key)


def test_crossover_is_standalone_only():
    """Crossover failed its entry experiment (one improved instance of 21): it is a
    standalone function and an ALNS arm, not an in-solve heuristic."""
    from discopt.solver_tuning import HEURISTIC_KEYS

    assert "crossover" in heuristics.available()
    assert "crossover" not in HEURISTIC_KEYS
    assert "crossover" not in lns.TREE_FREQ
    assert "crossover" in lns.ALNS_ARMS
    with pytest.raises(ValueError, match="unknown heuristic"):
        dm.Model("x").solve(heuristics={"crossover": True})


# --------------------------------------------------------------------------- in-tree schedule


class _FakeSub:
    """A sub-solver that records its calls and finds nothing."""

    def __init__(self, nodes=10, wall=0.0):
        self.calls = []
        self.nodes, self.wall = nodes, wall

    def __call__(self, model, nb, *, cutoff, time_limit, max_nodes):
        self.calls.append((nb.name, cutoff, max_nodes))
        return lns.SubSolve("node_limit", nodes=self.nodes, wall=self.wall)


def _tree_driver(keys):
    m, x, y = _knap()
    d = lns.InTreeLns(m, keys)
    inc = _flat(m, _pt(x, y, np.zeros(N)))
    lp = inc.copy()
    lp[: N // 2] = 0.0
    lp[N // 2 : N] = 0.5
    pool = [lns.PoolSolution(inc, 0.0, "inc")]
    return m, d, inc, lp, pool


def test_in_tree_schedule_follows_scips_frequencies():
    _, d, *_ = _tree_driver(["gins", "alns", "dins"])
    due: dict[str, list[int]] = {k: [] for k in d.keys}
    for n in range(1, 61):  # one checkpoint per node
        d.last_nodes = n - 1
        for k in d.keys:
            if d._crossed(k, n):
                due[k].append(n)
    assert due["gins"][:3] == [8, 18, 28]
    assert due["alns"][:2] == [20, 40]
    assert due["dins"][:2] == [15, 30]
    # a checkpoint that jumps over a multiple still fires once
    d.last_nodes = 9
    assert d._crossed("alns", 25) and not d._crossed("alns", 19)


def test_dins_waits_for_its_nodes_and_its_budget():
    m, d, inc, lp, pool = _tree_driver(["dins"])
    sub = _FakeSub()
    kw = dict(time_limit_per_call=1.0, verify=lambda x: None, solve=sub)
    d.run(15, lp, lp, pool, incumbent_node=0, lower_bound=None, **kw)
    assert sub.calls == []  # 15 - 0 < 200 waiting nodes
    d.run(300, lp, lp, pool, incumbent_node=0, lower_bound=-10.0, **kw)
    assert len(sub.calls) == 1
    name, cutoff, max_nodes = sub.calls[0]
    assert name == "dins" and cutoff == pytest.approx(0.99 * 0.0 + 0.01 * -10.0)
    assert max_nodes == lns.dins_node_limit(lns._Budget(), 300)
    # the budget runs out: the sub-solves' nodes are charged against it
    d.budget["dins"].usednodes = 10**6
    d.run(315, lp, lp, pool, incumbent_node=0, lower_bound=None, **kw)
    assert len(sub.calls) == 1


def test_node_equivalents_charge_wall_in_host_nodes():
    s = lns.SubSolve("node_limit", nodes=10, wall=2.0)
    assert lns.node_equivalents(s, 0.0) == 10
    assert lns.node_equivalents(s, 0.01) == 200
    assert lns.node_equivalents(s, 1.0) == 10


def test_gins_failure_backs_off():
    m, d, inc, lp, pool = _tree_driver(["gins"])
    sub = _FakeSub()
    d.run(
        8,
        lp,
        lp,
        pool,
        incumbent_node=-1000,
        lower_bound=None,
        time_limit_per_call=1.0,
        verify=lambda x: None,
        solve=sub,
    )
    b = d.budget["gins"]
    assert b.nfailures == 1 and b.nextnode == 8 + 100 * (2 << 1)


def test_tree_step_offers_only_verified_improvements(monkeypatch):
    """The Python tree's checkpoint: every point it offers verifies and improves."""
    # the step records the first incumbent at this checkpoint; drop ALNS's
    # waiting nodes so the node-100 slot fires.
    monkeypatch.setattr(lns, "ALNS_WAITINGNODES", 0)
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solver import _tree_lns_step

    m, x, y = _knap()
    ev = make_evaluator(m)
    d = lns.InTreeLns(m, ["alns"], evaluator=ev)
    inc = _flat(m, _pt(x, y, np.zeros(N)))
    st = {"root": None, "pool": [], "inc": None, "inc_node": 0}
    offered = []

    def inject(xx, obj, *, source):
        offered.append((source, obj))
        assert verify_point(m, xx).ok
        return True

    import time as _t

    inc_obj = float(ev.evaluate_objective(inc))
    _tree_lns_step(
        d, st, m, ev, 100, inc.copy(), inc, inc_obj, -1e9, _t.perf_counter() + 30, inject
    )
    assert d.log, "ALNS was not called"
    for src, obj in offered:
        assert src == "alns" and obj < inc_obj


@pytest.mark.usefixtures("python_routes")
def test_on_runs_inside_the_native_solve_and_is_attributed(monkeypatch):
    # The Python tree (the native kernel this measured is gone) certifies tspn05 in 21
    # nodes and ~3 s; ALNS's 25 waiting nodes are dropped so its node-20 slot fires
    # (1 call, measured three times). tspn08 took 15 s here and 48 s on CI.
    monkeypatch.setattr(lns, "ALNS_WAITINGNODES", 0)
    r = _corpus("tspn05").solve(time_limit=60)  # ALNS is on by default
    h = (r.solver_stats or {}).get("heuristics", {}).get("alns")
    assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(191.2552078, rel=1e-6)  # minlplib.solu =best=


def test_dins_off_by_default_and_the_opt_out_holds():
    r = _corpus("tspn05").solve(time_limit=30)
    assert "dins" not in (r.solver_stats or {}).get("heuristics", {})
    r = _corpus("tspn05").solve(time_limit=30, heuristics={"gins": False, "alns": False})
    assert not {"dins", "gins", "alns"} & set((r.solver_stats or {}).get("heuristics", {}))


@pytest.mark.slow
def test_in_tree_lns_is_deterministic_under_deterministic_true(monkeypatch):
    # #912: GINS and ALNS run by default, also under ``deterministic=True``, where their
    # budgets are node counts and ALNS's reward uses nodes, not wall. With ALNS's
    # waiting nodes dropped the hook fires 3 times in tspn08's first 45 nodes
    # (measured); two solves must agree on the tree, the objective and the LNS calls.
    # ``slow``: two native solves take ~12 s on a dev machine, ~3x that on CI.
    monkeypatch.setattr(lns, "ALNS_WAITINGNODES", 0)
    runs = []
    for _ in range(2):
        r = _corpus("tspn08").solve(time_limit=300, deterministic=True, max_nodes=45)
        h = (r.solver_stats or {}).get("heuristics", {}).get("alns")
        assert h is not None and h["calls"] >= 2, r.solver_stats.get("heuristics")
        runs.append((r.status, r.node_count, r.objective, h["calls"], h["found"]))
    assert runs[0] == runs[1], runs
