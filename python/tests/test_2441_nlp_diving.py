"""#2441 item 4: NLP diving, ported from SCIP's ``heur_nlpdiving.c``.

Layer 1 (soundness), layer 2 (the method's invariants) and layer 3 (adversarial
models and SCIP's own successes) of ``docs/dev/minlp-primal-heuristics-plan.md``.
Before this change ``discopt._relax.nlp_diving`` and
``discopt.heuristics.nlp_diving`` did not exist.

The invariants are read off the dive's own trace (``DiveStats.trace``) and checked
against instruments that do not share its code path: ``verify_point`` for every
point, the model's declared box for every bound change, and hand-computed SCIP
scores for the selection rules.
"""

from __future__ import annotations

import math
import os
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax import nlp_diving as nd
from discopt.modeling import from_nl
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.usefixtures("python_routes")

CORPUS = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


def _corpus(name):
    return from_nl(os.path.join(CORPUS, f"{name}.nl"))


def _knapsack():
    """Binaries in a capacity row with a convex objective: the relaxation is fractional."""
    m = dm.Model("nd_knap")
    y = [m.binary(f"y{i}") for i in range(4)]
    x = m.continuous("x", lb=0, ub=4)
    m.subject_to(3 * y[0] + 4 * y[1] + 5 * y[2] + 6 * y[3] <= 10)
    m.subject_to(x * x >= y[0] + y[1] + y[2] + y[3] - 0.5)
    m.minimize(-(2 * y[0] + 3 * y[1] + 4 * y[2] + 5 * y[3]) + 0.1 * x * x)
    return m


def _general_int():
    """General integers with a nonconvex row: ``a*b >= 7``, ``a + b <= 6``."""
    m = dm.Model("nd_gen")
    a = m.integer("a", lb=0, ub=5)
    b = m.integer("b", lb=0, ub=5)
    z = m.continuous("z", lb=0, ub=10)
    m.subject_to(a * b >= 7)
    m.subject_to(a + b <= 6)
    m.subject_to(z >= a - b)
    m.minimize(z + 0.1 * a)
    return m


def _infeasible():
    """``y0 + y1 >= 1.5`` with ``y0*y1 <= 0.5`` and binaries: no point exists."""
    m = dm.Model("nd_infeasible")
    y0 = m.binary("y0")
    y1 = m.binary("y1")
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(y0 + y1 >= 1.5)
    m.subject_to(y0 * y1 + x * x <= 0.5)
    m.minimize(x)
    return m


def _dive(m, deadline=None, **kw):
    st = nd.DiveStats()
    d = time.perf_counter() + 60.0 if deadline is None else deadline
    pts = list(nd.nlp_diving(m, d, stats=st, **kw))
    return pts, st


SMALL = [_knapsack, _general_int]
#: Corpus instances the dive solves fast, several with propagation cutoffs and a
#: backtrack (nvs03) and one that ends in a cutoff (clay0303hfsg).
CORPUS_DIVES = ["nvs03", "flay03m", "ex1224", "syn05hfsg", "nvs05", "clay0303hfsg"]


# --------------------------------------------------------------------------- layer 1


@pytest.mark.parametrize("build", SMALL + [_infeasible])
def test_every_point_the_heuristic_reports_is_verified(build):
    m = build()
    r = heuristics.nlp_diving(m, time_limit=60)
    if r.status == "found":
        assert r.verified
        assert verify_point(m, r.x_flat).ok
    else:
        assert r.x_flat is None


def test_the_infeasible_model_yields_no_verified_point():
    m = _infeasible()
    pts, st = _dive(m)
    assert not any(verify_point(m, p).ok for p in pts)
    assert heuristics.nlp_diving(m, time_limit=60).status != "found"


@pytest.mark.parametrize("name", CORPUS_DIVES)
def test_corpus_points_verify(name):
    m = _corpus(name)
    r = heuristics.nlp_diving(m, time_limit=60)
    if name == "clay0303hfsg":  # its dive ends in a cutoff (see the backtrack test)
        assert r.status == "not_found", r.reason
        return
    assert r.status == "found", r.reason
    assert verify_point(m, r.x_flat).ok


@pytest.mark.parametrize("name", ["nvs01", "nvs05"])
def test_integral_points_pass_scips_absolute_check(name):
    """Regression: the dive's last NLP point is integral only within tolerance;
    snapping its integers moved an equality with ~1e4 terms by 6.4e-6 (nvs01) and
    2.9e-5 (nvs05). ``verify_point`` (scaled tolerance) accepted it, SCIP's
    ``SCIPcheckSol`` (absolute 1e-6) did not. The point is now re-solved with the
    integers fixed before it is offered."""
    pyscipopt = pytest.importorskip("pyscipopt")
    path = os.path.join(CORPUS, f"{name}.nl")
    m = from_nl(path)
    r = heuristics.nlp_diving(m, time_limit=60)
    assert r.status == "found", r.reason
    assert r.stats["polish_nlps"] >= 1
    s = pyscipopt.Model()
    s.hideOutput()
    s.readProblem(path)
    sol = s.createSol()
    x = dict(zip([v.name for v in m._variables], r.x_flat.tolist()))
    checked = 0
    for v in s.getVars():
        if v.name == "nlobjvar":
            s.setSolVal(sol, v, r.objective)
        elif v.name == "objconstant":
            s.setSolVal(sol, v, v.getLbOriginal())
        else:
            s.setSolVal(sol, v, x["x" + v.name[1:]])
            checked += 1
    assert checked == len(x)
    assert s.checkSol(sol, completely=True, original=True)


def test_model_bounds_are_restored():
    m = _corpus("nvs03")
    before = [(v.lb.copy(), v.ub.copy()) for v in m._variables]
    _dive(m)
    for v, (lo, hi) in zip(m._variables, before):
        np.testing.assert_array_equal(v.lb, lo)
        np.testing.assert_array_equal(v.ub, hi)


# --------------------------------------------------------------------------- layer 2


def _root_box(m):
    from discopt._relax.primal_heuristics import _get_variable_bounds

    return _get_variable_bounds(m)


@pytest.mark.parametrize("build", SMALL + [lambda: _corpus(n) for n in CORPUS_DIVES])
def test_each_step_tightens_one_integer_inside_the_root_box(build):
    """Every bound change names one integer column and a side inside the node box;
    each probing step (a depth) changes one column, a backtrack's retry included."""
    m = build()
    lb, ub = _root_box(m)
    from discopt.validation.feasibility import model_integer_mask

    is_int = np.asarray(model_integer_mask(m), dtype=bool)
    _, st = _dive(m)
    changes = [e for e in st.trace if e[4] != "backtrack"]
    assert len(changes) >= 1 or st.stop == "NLP relaxation integral", st.stop
    for depth, col, lo, hi, _ev in changes:
        assert is_int[col]
        assert lb[col] - 1e-9 <= lo <= hi <= ub[col] + 1e-9, (col, lo, hi, lb[col], ub[col])
        assert lo == math.floor(lo) and hi == math.floor(hi)
        assert depth >= 1
    # One bound change per step: changes = steps + one retry per backtrack.
    n_bt = sum(1 for e in st.trace if e[4] == "backtrack")
    assert len(changes) <= st.steps + n_bt
    assert n_bt == st.backtracks


@pytest.mark.parametrize("name", ["nvs03", "clay0303hfsg"])
def test_backtracking_takes_the_other_side_exactly_once(name):
    """After a cutoff the dive returns to the box before the remembered change and
    imposes the complementary side on the same column, once; a second cutoff ends
    the dive (SCIP's ``backtracked`` flag)."""
    m = _corpus(name)
    _, st = _dive(m)
    assert st.backtracks >= 1
    tr = st.trace
    for i, (target, col, *_rest, ev) in enumerate(tr):
        if ev != "backtrack":
            continue
        # The original change on ``col`` (the latest before the backtrack).
        orig = [e for e in tr[:i] if e[1] == col and e[4] != "backtrack"][-1]
        retry = tr[i + 1]
        assert retry[1] == col and retry[4] != "backtrack"
        assert retry[0] == target + 1
        # Complementary sides of the integer split: [l, v] vs [v+1, u].
        o_lo, o_hi, r_lo, r_hi = orig[2], orig[3], retry[2], retry[3]
        assert (r_lo == o_hi + 1) or (r_hi == o_lo - 1), (orig, retry)
        # No second backtrack before the next completed step.
        assert all(e[4] != "backtrack" for e in tr[i + 1 : i + 2])


def test_nvs03_backtrack_then_finds_its_point():
    m = _corpus("nvs03")
    pts, st = _dive(m)
    assert st.backtracks == 1 and st.cutoffs["propagation"] == 1
    assert any(verify_point(m, p).ok for p in pts)


def test_an_integral_relaxation_is_offered_at_once():
    m = _corpus("nvs09")
    pts, st = _dive(m)
    assert st.stop == "NLP relaxation integral" and st.steps == 0
    assert len(pts) == 1 and verify_point(m, pts[0]).ok


def test_double_rule_matches_scips_formula():
    """``chooseDoubleVar`` by hand on three binaries and one general integer."""
    rng = np.random.default_rng(0)
    cands = np.array([0, 1, 2, 3])
    x_nlp = np.array([0.4, 0.9, 0.2, 2.6])
    x_lp = np.array([0.7, 1.0, 0.0, 1.2])
    lb = np.zeros(4)
    ub = np.array([1.0, 1.0, 1.0, 5.0])
    binary = np.array([True, True, True, False])
    no = np.zeros(4, dtype=bool)  # every column locked both ways
    ch = nd._choose_double(cands, x_nlp, x_lp, lb, ub, binary, no, no, None, rng)
    # frac: col0 0.33*0.7+0.67*0.4 = 0.499 -> down, 0.499;
    #       col1 0.33*1+0.67*0.9 = 0.933 -> up, 0.067;
    #       col2 0.33*0+0.67*0.2 = 0.134 -> down, 0.134;
    #       col3 non-binary, |2.6-1.2| = 1.4 -> x1000.
    assert ch.col == 1 and ch.roundup
    assert ch.boundval == pytest.approx(1.0 - 0.5)  # ceil 1, shifted by -0.5
    # Prefer-cover: col 1 outside the cover is x1000, col 2 wins.
    cover = np.array([True, False, True, True])
    ch = nd._choose_double(cands, x_nlp, x_lp, lb, ub, binary, no, no, cover, rng)
    assert ch.col == 2 and not ch.roundup and ch.boundval == pytest.approx(0.5)


def test_double_rule_skips_columns_agreeing_and_integral():
    rng = np.random.default_rng(0)
    ch = nd._choose_double(
        np.array([0, 1]),
        np.array([1.0, 0.3]),
        np.array([1.0, 0.3]),
        np.zeros(2),
        np.ones(2),
        np.array([True, True]),
        np.zeros(2, dtype=bool),
        np.zeros(2, dtype=bool),
        None,
        rng,
    )
    assert ch.col == 1


def test_fractional_rule_prefers_unroundable_and_reports_roundable():
    rng = np.random.default_rng(0)
    cands = np.array([0, 1])
    x = np.array([0.45, 0.2])
    lb, ub = np.zeros(2), np.ones(2)
    binary = np.ones(2, dtype=bool)
    may_down = np.array([True, False])
    may_up = np.array([True, False])
    ch = nd._choose_fractional(cands, x, lb, ub, binary, may_down, may_up, np.zeros(2), None, rng)
    assert ch.col == 1 and not ch.roundup and not ch.mayround
    # Both roundable: the shortcut flag is set.
    ch = nd._choose_fractional(
        cands, x, lb, ub, binary, np.ones(2, bool), np.ones(2, bool), np.ones(2), None, rng
    )
    assert ch.mayround


def test_locks_from_row_structure():
    m = dm.Model("locks")
    a = m.integer("a", lb=0, ub=5)
    b = m.integer("b", lb=0, ub=5)
    c = m.integer("c", lb=0, ub=5)
    d = m.integer("d", lb=0, ub=5)
    m.subject_to(a + 2 * b <= 7)  # a, b locked up
    m.subject_to(c * c >= 2)  # c locked both ways (nonlinear)
    m.minimize(a + b + c + d)  # d appears in no row: free both ways
    from discopt._relax.primal_heuristics import cached_evaluator

    ev = cached_evaluator(m)
    lb, ub = (np.asarray(v, dtype=float) for v in ev.variable_bounds)
    down, up = nd._locks(m, ev, lb, ub)
    assert list(down) == [True, True, False, True]
    assert list(up) == [False, False, False, True]


def test_round_solution_follows_the_locks():
    x = np.array([0.5, 1.5, 2.5])
    cands = np.array([0, 1, 2])
    down = np.array([True, False, True])
    up = np.array([False, True, True])
    out = nd._round_solution(x, cands, down, up, np.array([0.0, 0.0, -1.0]))
    assert list(out) == [0.0, 2.0, 3.0]
    assert nd._round_solution(x, cands, np.zeros(3, bool), up, np.zeros(3)) is None


# --------------------------------------------------------------------------- layer 3


def test_unbounded_integer_box():
    m = dm.Model("nd_unbounded")
    n = m.integer("n", lb=-1e20, ub=1e20)
    x = m.continuous("x", lb=-10, ub=10)
    m.subject_to(x * x >= 2.3)
    m.subject_to(n >= x + 0.5)
    m.minimize(n + x * x)
    r = heuristics.nlp_diving(m, time_limit=30)
    if r.status == "found":
        assert verify_point(m, r.x_flat).ok


def test_a_model_without_integers_is_declined():
    m = dm.Model("nd_cont")
    x = m.continuous("x", lb=0, ub=1)
    m.minimize((x - 0.3) ** 2)
    r = heuristics.nlp_diving(m, time_limit=10)
    assert r.status == "declined"


def test_the_deadline_is_honoured():
    m = _corpus("cvxnonsep_nsig30")
    t0 = time.perf_counter()
    _dive(m, deadline=time.perf_counter() + 0.5)
    # One NLP or LP call may run to its own cap past the check; each is capped at
    # the time left.
    assert time.perf_counter() - t0 < 6.0


def test_iteration_budget_bounds_work_without_a_deadline():
    m = _corpus("cvxnonsep_nsig30")
    _, st = _dive(m, deadline=float("inf"))
    assert st.stop == "depth/iteration limit"
    assert st.feasible_nlps + 1 >= nd.MAX_FEAS_NLPS


def test_fractional_rule_runs_without_the_lp():
    m = _corpus("flay03m")
    pts, st = _dive(m, var_select="fractional")
    assert not st.lp_built and st.lp_solves == 0
    assert any(verify_point(m, p).ok for p in pts)


def test_unknown_option_raises():
    with pytest.raises(TypeError, match="unknown options"):
        heuristics.nlp_diving(_knapsack(), time_limit=5, bogus=1)
    with pytest.raises(ValueError, match="var_select"):
        _dive(_knapsack(), var_select="guided")


# --------------------------------------------------------------------------- solve


def test_default_on():
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, SolverTuning

    assert "nlp_diving" not in DEFAULT_OFF_HEURISTICS
    assert SolverTuning().heuristic_runs("nlp_diving")


@pytest.mark.usefixtures("python_routes")
def test_runs_by_default_inside_the_solve():
    r = _corpus("tspn05").solve(time_limit=30)
    h = (r.solver_stats or {}).get("heuristics", {}).get("nlp_diving")
    assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")


def test_off_opts_out():
    r = _corpus("tspn05").solve(time_limit=30, heuristics={"nlp_diving": False})
    assert "nlp_diving" not in (r.solver_stats or {}).get("heuristics", {})


def test_on_runs_inside_the_solve_and_is_attributed():
    # tspn05 solves on the native spatial kernel, whose seed hosts the dive.
    r = _corpus("tspn05").solve(time_limit=30, heuristics={"nlp_diving": True})
    h = (r.solver_stats or {}).get("heuristics", {}).get("nlp_diving")
    assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")
    assert r.status == "optimal"


def test_registered():
    assert "nlp_diving" in heuristics.available()
    assert "nlp_diving" in heuristics.SOLVE_KEYS


@pytest.mark.parametrize("name", ["flay03m", "syn05hfsg", "nvs03"])
def test_warm_probing_lp_matches_a_cold_solve(name):
    """The probing LP starts each step from the previous basis (SCIP's warm probing
    LP); its optimum on a narrowed box must equal a cold solve of the same LP."""
    from discopt.solvers import SolveStatus
    from discopt.solvers.lp_simplex import solve_lp

    m = _corpus(name)
    lb, ub = _root_box(m)
    lp = nd._ProbingLP.build(m, lb, ub, math.inf)
    assert lp is not None
    rng = np.random.default_rng(1)
    from discopt.validation.feasibility import model_integer_mask

    ints = np.flatnonzero(np.asarray(model_integer_mask(m), dtype=bool) & (ub - lb > 0.5))
    blb, bub = lb.copy(), ub.copy()
    compared = 0
    first = lp.solve(blb, bub, math.inf)
    assert first is not None
    for j in rng.permutation(ints)[:6]:
        blb[j] = bub[j] = float(np.round(first[0][j]))
        warm = lp.solve(blb, bub, math.inf)
        bounds = [
            (
                max(float(lo), blb[k]) if k < lb.size else lo,
                min(float(hi), bub[k]) if k < lb.size else hi,
            )
            for k, (lo, hi) in enumerate(_bounds_of(m, lb, ub))
        ]
        cold = solve_lp(lp.c[: lp.n_cols], A_ub=_a_of(lp), b_ub=lp.b, bounds=bounds)
        if cold.status == SolveStatus.INFEASIBLE:
            assert warm is None
            break
        if warm is None:  # the 100-pivot cap: not optimal, never a wrong optimum
            continue
        assert warm[1] == pytest.approx(cold.objective, rel=1e-7, abs=1e-7)
        compared += 1
    assert compared >= 1


def _bounds_of(m, lb, ub):
    from discopt._relax.discretization import DiscretizationState
    from discopt._relax.milp_relaxation import build_milp_relaxation
    from discopt._relax.term_classifier import classify_nonlinear_terms

    relax, _ = build_milp_relaxation(
        m, classify_nonlinear_terms(m), DiscretizationState(), bound_override=(lb, ub)
    )
    return list(relax._bounds)


def _a_of(lp):
    import scipy.sparse as sp

    a = sp.csc_matrix((lp.data, lp.indices, lp.indptr), shape=(lp.m, lp.n_cols + lp.m))
    return a[:, : lp.n_cols]


def test_best_candidate_follows_the_objective_sense(monkeypatch):
    """``heuristics.nlp_diving`` keeps the best of the dive's verified points in the
    model's own sense. It used to compare objectives with ``<`` alone, which keeps
    the worse point of a maximization."""
    m = dm.Model("dive_max")
    a = m.integer("a", lb=0, ub=5)
    b = m.continuous("b", lb=0, ub=5)
    m.subject_to(a + b <= 6)
    m.maximize(a + 0.5 * b)
    yielded = []

    def fake_dive(model, deadline, **kw):
        for pt in (np.array([1.0, 1.0]), np.array([5.0, 1.0])):  # objective 1.5, then 5.5
            yielded.append(pt)
            yield pt

    monkeypatch.setattr(nd, "nlp_diving", fake_dive)
    res = heuristics.nlp_diving(m, time_limit=10)
    assert len(yielded) == 2  # the fake dive ran, so the comparison was exercised
    assert res.status == "found" and res.verified
    assert res.objective == pytest.approx(5.5)
