"""#2441 item 6: constraint-consensus multistart, ported from SCIP's ``heur_multistart.c``.

Layer 1 (soundness), layer 2 (the method's invariants) and layer 3 (adversarial
models and SCIP's own successes) of ``docs/dev/minlp-primal-heuristics-plan.md``.
Before this change ``discopt._relax.consensus_multistart`` and
``discopt.heuristics.consensus_multistart`` did not exist.

The consensus invariants are checked against hand-computed steps (Chinneck 2004: a
violated linear row's feasibility vector lands exactly on the row), and the
filter, distance and clustering rules against SCIP's formulas evaluated by hand.
Every point is checked by ``verify_point``, and one by SCIP's ``checkSol``.
"""

from __future__ import annotations

import math
import os
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax import consensus_multistart as cm
from discopt._relax.primal_heuristics import cached_evaluator
from discopt.modeling import from_nl
from discopt.validation.feasibility import verify_point

HERE = os.path.dirname(__file__)
CORPUS = os.path.join(HERE, "data", "minlplib_nl")
#: MINLPLib ``powerflow0014p`` (118 columns, 277 rows, no integers), vendored for the
#: regression below.
POWERFLOW = os.path.join(HERE, "data", "issue_2441", "powerflow0014p.nl")
POWERFLOW_BEST = 8082.58169  # minlplib.solu =best=


def _corpus(name):
    return from_nl(os.path.join(CORPUS, f"{name}.nl"))


def _circle():
    """Nonconvex: a point on the annulus ``1 <= x^2 + y^2 <= 4`` closest to (3, 0.5)."""
    m = dm.Model("cm_circle")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    m.subject_to(x * x + y * y >= 1)
    m.subject_to(x * x + y * y <= 4)
    m.minimize((x - 3) ** 2 + (y - 0.5) ** 2)
    return m


def _bilinear():
    """``x*y >= 2`` with ``x + y <= 4`` on ``[0, 5]^2``: two separate feasible pieces of
    the box corners are infeasible."""
    m = dm.Model("cm_bilinear")
    x = m.continuous("x", lb=0, ub=5)
    y = m.continuous("y", lb=0, ub=5)
    m.subject_to(x * y >= 2)
    m.subject_to(x + y <= 4)
    m.minimize(x - 2 * y)
    return m


def _infeasible():
    """``x^2 + y^2 <= 1`` and ``x + y >= 3``: no point exists."""
    m = dm.Model("cm_infeasible")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.continuous("y", lb=-2, ub=2)
    m.subject_to(x * x + y * y <= 1)
    m.subject_to(x + y >= 3)
    m.minimize(x)
    return m


def _linear(rows, lb=-10.0, ub=10.0):
    """``n``-column model with linear rows ``(a, sense, b)`` and a zero objective."""
    n = len(rows[0][0])
    m = dm.Model("cm_linear")
    xs = [m.continuous(f"x{j}", lb=lb, ub=ub) for j in range(n)]
    for a, sense, b in rows:
        body = sum(float(c) * xs[j] for j, c in enumerate(a))
        m.subject_to(body <= b if sense == "<=" else body >= b)
    m.minimize(0 * xs[0])
    return m


def _run(m, deadline=None, **kw):
    st = cm.MultistartStats()
    d = time.perf_counter() + 60.0 if deadline is None else deadline
    pts = list(cm.consensus_multistart(m, d, stats=st, **kw))
    return pts, st


def _rows_and_box(m):
    ev = cached_evaluator(m)
    lb, ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    return cm._Rows(ev, m), lb, ub


# --------------------------------------------------------------------------- layer 1


@pytest.mark.parametrize("build", [_circle, _bilinear, _infeasible])
def test_every_point_the_heuristic_reports_is_verified(build):
    m = build()
    r = heuristics.consensus_multistart(m, time_limit=30)
    if r.status == "found":
        assert r.verified
        assert verify_point(m, r.x_flat).ok
    else:
        assert r.x_flat is None


def test_the_infeasible_model_yields_no_verified_point():
    m = _infeasible()
    pts, st = _run(m)
    assert pts == [] and st.stop == "box refuted by propagation"
    pts, st = _run(m, propagate=False)
    assert st.improved == cm.N_RND_POINTS  # the consensus ran on every point
    assert not any(verify_point(m, p).ok for p in pts)
    assert heuristics.consensus_multistart(m, time_limit=30).status != "found"


@pytest.mark.parametrize("name", ["st_e11", "dispatch", "ex4_1_5", "chance"])
def test_corpus_points_verify(name):
    m = _corpus(name)
    r = heuristics.consensus_multistart(m, time_limit=30)
    assert r.status == "found", r.reason
    assert verify_point(m, r.x_flat).ok
    assert r.stats["nlp_solves"] <= cm.MAX_N_CLUSTER


def test_point_passes_scips_absolute_check():
    """SCIP reads the ``.nl`` itself and checks the point with ``checkSol``: an
    instrument that shares no code with discopt's verifier."""
    pyscipopt = pytest.importorskip("pyscipopt")
    path = os.path.join(CORPUS, "st_e11.nl")
    m = from_nl(path)
    r = heuristics.consensus_multistart(m, time_limit=30)
    assert r.status == "found", r.reason
    s = pyscipopt.Model()
    s.hideOutput()
    s.readProblem(path)
    sol = s.createSol()
    linear = 0.0
    epigraph = None
    checked = 0
    for v in s.getVars():
        if v.name == "objconstant":
            val = float(v.getLbOriginal())
        elif v.name == "nlobjvar":
            epigraph = v
            continue
        else:
            val = float(r.x_flat[int(v.name[1:])])
            checked += 1
        s.setSolVal(sol, v, val)
        linear += float(v.getObj()) * val
    if epigraph is not None:
        s.setSolVal(sol, epigraph, (float(r.objective) - linear) / float(epigraph.getObj()))
    assert checked == r.x_flat.size
    assert s.checkSol(sol, printreason=False, completely=True, original=True)


# --------------------------------------------------------------------------- layer 2


def test_one_step_lands_on_a_single_violated_linear_row():
    """Chinneck's feasibility vector is exact for a linear row: one step reaches it."""
    m = _linear([((1.0, 2.0), ">=", 6.0)])
    rows, lb, ub = _rows_and_box(m)
    x0 = np.array([0.0, 0.0])
    x, minfeas, cost, steps = cm.improve_point(rows, x0, lb, ub)
    assert steps == 1
    # Projection of 0 onto x + 2y = 6 is 6/5 * (1, 2).
    np.testing.assert_allclose(x, [1.2, 2.4], atol=1e-12)
    assert minfeas >= -1e-9
    assert cost == rows.cost.sum() > 0  # one violated row charged once


def test_step_is_the_average_of_the_violated_rows_projections():
    rows_spec = [((1.0, 0.0), ">=", 2.0), ((0.0, 1.0), "<=", -4.0), ((1.0, 1.0), "<=", 100.0)]
    m = _linear(rows_spec)
    rows, lb, ub = _rows_and_box(m)
    x, _, _, steps = cm.improve_point(rows, np.zeros(2), lb, ub, max_iter=1)
    assert steps == 1
    # Row 1 proposes (+2, 0), row 2 proposes (0, -4); row 3 is satisfied.
    np.testing.assert_allclose(x, [1.0, -2.0], atol=1e-12)


def test_rhs_violation_moves_against_the_gradient_lhs_along_it():
    m = _linear([((1.0,), "<=", -1.0)])
    rows, lb, ub = _rows_and_box(m)
    x, _, _, _ = cm.improve_point(rows, np.array([3.0]), lb, ub, max_iter=1)
    assert x[0] == pytest.approx(-1.0)
    m = _linear([((1.0,), ">=", 1.0)])
    rows, lb, ub = _rows_and_box(m)
    x, _, _, _ = cm.improve_point(rows, np.array([-3.0]), lb, ub, max_iter=1)
    assert x[0] == pytest.approx(1.0)


def test_consensus_reaches_a_feasible_point_of_a_linear_system():
    rows_spec = [
        ((1.0, 1.0), ">=", 1.0),
        ((1.0, -1.0), "<=", 0.5),
        ((-1.0, 2.0), "<=", 3.0),
    ]
    m = _linear(rows_spec)
    rows, lb, ub = _rows_and_box(m)
    x, minfeas, _, steps = cm.improve_point(rows, np.array([-8.0, 9.0]), lb, ub)
    assert steps >= 1
    assert minfeas >= -1e-6
    for a, sense, b in rows_spec:
        v = float(np.dot(a, x))
        assert (v <= b + 1e-6) if sense == "<=" else (v >= b - 1e-6)


def test_points_stay_in_the_box():
    m = _linear([((1.0, 1.0), ">=", 50.0)], lb=0.0, ub=3.0)  # unreachable in the box
    rows, lb, ub = _rows_and_box(m)
    x, minfeas, _, _ = cm.improve_point(rows, np.array([0.5, 0.5]), lb, ub)
    assert np.all(x >= lb) and np.all(x <= ub)
    assert minfeas < 0


def test_vanishing_gradient_ends_the_point():
    m = dm.Model("cm_flat")
    x = m.continuous("x", lb=-2, ub=2)
    m.subject_to(x * x >= 1)
    m.minimize(x)
    rows, lb, ub = _rows_and_box(m)
    out, minfeas, cost, steps = cm.improve_point(rows, np.array([0.0]), lb, ub)
    assert steps == 0 and out[0] == 0.0
    assert minfeas == pytest.approx(-1.0)
    assert cost > 0  # the row was charged before the stop


def test_hopeless_point_is_abandoned_after_min_impr_iter_steps():
    """A point whose ``minfeas`` is still at most -1e4 at step 10 is dropped (SCIP's
    ``MINFEAS``): 11 moves, then the check at ``r = 10`` breaks."""
    m = _linear([((1.0,), ">=", 1e6)], lb=0.0, ub=1.0)
    rows, lb, ub = _rows_and_box(m)
    _, minfeas, _, steps = cm.improve_point(rows, np.array([0.5]), lb, ub)
    assert minfeas <= cm.MIN_FEAS
    assert steps == cm.MIN_IMPR_ITER + 1


def test_gradient_limit_stops_the_consensus():
    m = _circle()
    _, full = _run(m, max_n_cluster=0)
    _, cut = _run(m, max_n_cluster=0, grad_limit=1e-3)
    assert full.improved == full.sampled == cm.N_RND_POINTS
    assert cut.improved < full.improved  # the budget ran out after the first violated point
    assert cut.grad_cost > 1e-3


def test_sampling_respects_box_integers_and_infinite_bounds():
    rng = np.random.default_rng(0)
    lb = np.array([0.0, -1e20, 2.0, -np.inf, 1.0])
    ub = np.array([1.0, 5.0, 1e20, np.inf, 1.0])
    is_int = np.array([False, True, False, False, False])
    pts = cm.sample_points(lb, ub, is_int, 50, rng, max_bound_size=10.0)
    assert len(pts) == 50
    p = np.stack(pts)
    assert np.all((p[:, 0] >= 0) & (p[:, 0] <= 1))
    assert np.all((p[:, 1] <= 5) & (p[:, 1] >= -5)) and np.all(p[:, 1] == np.round(p[:, 1]))
    assert np.all((p[:, 2] >= 2) & (p[:, 2] <= 12))
    assert np.all(np.abs(p[:, 3]) <= 5)
    assert np.all(p[:, 4] == 1.0)


def test_objective_filter_and_draw_cap():
    rng = np.random.default_rng(0)
    st = cm.MultistartStats()
    pts = cm.sample_points(
        np.zeros(1), np.ones(1), np.zeros(1, bool), 10, rng,
        objective=lambda x: float(x[0]), best_obj=0.1, stats=st,
    )  # fmt: skip
    assert all(p[0] <= 0.1 + 1e-9 for p in pts)
    assert st.draws <= 30 and len(pts) < 10  # ~10% of draws pass: 30 draws are not enough


def test_filter_keeps_a_prefix_above_the_geometric_mean():
    pts = [np.array([float(k)]) for k in range(4)]
    feas = [-5.0, 0.0, -1.0, -100.0]
    out, fs, useful = cm.filter_points(pts, feas)
    assert fs == [0.0, -1.0, -5.0, -100.0]
    # shifted geometric mean: shift 1 - (-100) = 101
    mean = math.prod((f + 101.0) ** 0.25 for f in fs) - 101.0
    expected = 0
    for f in fs:
        if f < -1e-6 and f <= 1.05 * mean:
            break
        expected += 1
    assert useful == expected == 3
    _, _, all_useful = cm.filter_points(pts, [0.0, 1.0, 2.0, 0.5])
    assert all_useful == 4


def test_relative_distance_replaces_infinite_bounds():
    lb = np.array([0.0, -1e20, 0.0])
    ub = np.array([10.0, 1e20, 0.5])
    x = np.array([0.0, -2e4, 0.0])
    y = np.array([5.0, 2e4, 0.5])
    # col 0: 5/10; col 1: projected on [-1e4, 1e4], 2e4/2e4; col 2: 0.5/max(1, 0.5)
    d = cm.rel_distance(x, y, lb, ub, 2e4)
    assert d == pytest.approx((0.5 + 1.0 + 0.5) / 3)


def test_greedy_clusters():
    lb, ub = np.zeros(1), np.full(1, 10.0)
    pts = [np.array([v]) for v in (0.0, 1.0, 5.0, 1.4, 9.0, 5.5, 8.0, 3.0)]
    cl = cm.cluster_points_greedy(pts, lb, ub, max_rel_dist=0.15, max_n_cluster=3)
    # 1.4 is 0.14 from 0.0 (in), 3.0 is 0.16 from 1.4 but a cluster is measured from
    # the point that opened it; 3.0 is left out once three clusters exist.
    assert cl == [[0, 1, 3], [2, 5], [4, 6]]
    for members in cl:
        for j in members:
            assert cm.rel_distance(pts[members[0]], pts[j], lb, ub, 2e4) <= 0.15


def test_at_most_max_n_cluster_sub_nlps_and_determinism():
    m = _bilinear()
    p1, s1 = _run(m)
    p2, s2 = _run(m)
    assert s1.nlp_solves == s1.clusters <= cm.MAX_N_CLUSTER
    assert s1.cluster_sizes == s2.cluster_sizes and len(p1) == len(p2)
    for a, b in zip(p1, p2):
        np.testing.assert_array_equal(a, b)
    assert sum(s1.cluster_sizes) <= s1.useful <= s1.improved


def test_consensus_raises_the_feasibility_of_the_samples():
    """Chinneck's claim on a nonconvex model: after the consensus more sampled points
    satisfy every row than before it."""
    m = _circle()
    _, st = _run(m, max_n_cluster=0)
    before = sum(1 for f in st.minfeas_before if f >= -1e-6)
    after = sum(1 for f in st.minfeas_after if f >= -1e-6)
    assert after > before


# --------------------------------------------------------------------------- layer 3


def test_declines_a_model_with_integers_by_default():
    m = dm.Model("cm_int")
    k = m.integer("k", lb=0, ub=5)
    x = m.continuous("x", lb=0, ub=5)
    m.subject_to(k * x >= 3)
    m.minimize(k + x)
    assert heuristics.consensus_multistart(m, time_limit=10).status == "declined"
    pts, st = _run(m)
    assert pts == [] and "only_nlps" in st.stop
    r = heuristics.consensus_multistart(m, time_limit=30, only_nlps=False)
    assert r.status == "found", r.reason
    assert float(r.x_flat[0]) == round(float(r.x_flat[0]))


def test_unbounded_box():
    m = dm.Model("cm_free")
    x = m.continuous("x", lb=-1e20, ub=1e20)
    y = m.continuous("y", lb=0, ub=1e20)
    m.subject_to(x * y >= 1)
    m.subject_to(x + y <= 3)
    m.minimize((x - 1) ** 2 + y)
    r = heuristics.consensus_multistart(m, time_limit=30)
    if r.status == "found":
        assert verify_point(m, r.x_flat).ok
    else:
        assert r.status == "not_found"


def test_model_without_rows_samples_and_solves():
    m = dm.Model("cm_unconstrained")
    x = m.continuous("x", lb=-2, ub=2)
    m.minimize((x * x - 1) ** 2 + 0.1 * x)
    r = heuristics.consensus_multistart(m, time_limit=30)
    assert r.status == "found"
    assert r.stats["feasible_after_consensus"] == r.stats["improved"]


def test_deadline_honoured():
    m = from_nl(POWERFLOW)
    t0 = time.perf_counter()
    pts, st = _run(m, deadline=time.perf_counter() + 0.3)
    assert time.perf_counter() - t0 < 3.0
    assert st.improved < cm.N_RND_POINTS or st.stop in ("deadline", "done")


def test_unknown_option_and_bad_parameters_raise():
    with pytest.raises(TypeError, match="unknown options"):
        heuristics.consensus_multistart(_circle(), time_limit=5, bogus=1)
    with pytest.raises(ValueError, match="min_impr_iter"):
        _run(_circle(), min_impr_iter=0)
    with pytest.raises(ValueError, match="max_bound_size"):
        _run(_circle(), max_bound_size=0.0)


def test_regression_powerflow0014p_finds_the_best_known_point():
    """Regression (#2441 item 6 entry experiment): on MINLPLib ``powerflow0014p`` the
    stratified ``continuous_multistart`` ran its whole 12 s with 6 local solves and
    found no point; SCIP's multistart finds the best known point (8082.58169) from
    three cluster means in 0.2 s. Before this change the heuristic did not exist."""
    m = from_nl(POWERFLOW)
    r = heuristics.consensus_multistart(m, time_limit=30)
    assert r.status == "found", r.reason
    assert r.objective == pytest.approx(POWERFLOW_BEST, rel=1e-6)
    assert r.stats["nlp_solves"] <= cm.MAX_N_CLUSTER


# --------------------------------------------------------------------------- solve


def test_default_on():
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, SolverTuning

    assert "consensus_multistart" not in DEFAULT_OFF_HEURISTICS
    assert SolverTuning().heuristic_runs("consensus_multistart")


@pytest.mark.usefixtures("python_routes")
def test_runs_by_default_inside_the_solve():
    r = _corpus("st_e11").solve(time_limit=30)
    h = (r.solver_stats or {}).get("heuristics", {}).get("consensus_multistart")
    assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")


def test_off_opts_out():
    r = _corpus("st_e11").solve(time_limit=30, heuristics={"consensus_multistart": False})
    assert "consensus_multistart" not in (r.solver_stats or {}).get("heuristics", {})


def test_env_off_opts_out(monkeypatch):
    from discopt.solver_tuning import SolverTuning

    monkeypatch.setenv("DISCOPT_HEUR_CONSENSUS_MULTISTART", "0")
    assert not SolverTuning().heuristic_runs("consensus_multistart")


def test_on_runs_inside_the_solve_and_is_attributed():
    r = _corpus("st_e11").solve(time_limit=30, heuristics={"consensus_multistart": True})
    h = (r.solver_stats or {}).get("heuristics", {}).get("consensus_multistart")
    assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")
    assert h["found"] >= 1
    assert r.status == "optimal"


def test_on_runs_at_the_python_trees_root(monkeypatch):
    """With the native kernel off the solve runs on the Python tree, whose root hosts
    the second call site (ahead of the stratified multistart)."""
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    r = _corpus("st_e11").solve(time_limit=30, heuristics={"consensus_multistart": True})
    h = (r.solver_stats or {}).get("heuristics", {}).get("consensus_multistart")
    assert h is not None and h["calls"] == 1 and h["offered"] >= 1, r.solver_stats
    assert r.status == "optimal"


def test_registered():
    assert "consensus_multistart" in heuristics.available()
    assert "consensus_multistart" in heuristics.SOLVE_KEYS


def test_best_candidate_follows_the_objective_sense(monkeypatch):
    """The wrapper keeps the best verified candidate in the model's sense: on a
    maximization the larger objective, not the smaller."""
    m = dm.Model("cm_max")
    x = m.continuous("x", lb=0, ub=4)
    m.subject_to(x <= 3)
    m.maximize(x)

    def fake(model, deadline, **kw):
        yield np.array([1.0])
        yield np.array([2.5])
        yield np.array([2.0])

    monkeypatch.setattr(cm, "consensus_multistart", fake)
    r = heuristics.consensus_multistart(m, time_limit=10)
    assert r.status == "found" and r.objective == pytest.approx(2.5)
    m.minimize(x)
    r = heuristics.consensus_multistart(m, time_limit=10)
    assert r.status == "found" and r.objective == pytest.approx(1.0)
