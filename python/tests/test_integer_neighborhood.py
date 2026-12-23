"""The search over nearby integer assignments (``integer_neighborhood``).

Soundness (every point verified, the model untouched, the switch off by default),
the property that defines the search (no assignment is completed twice), and the
places it runs in a solve. Before this change the heuristic, its key and its module
did not exist.
"""

from __future__ import annotations

import itertools
import math
import os

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax import lns
from discopt._relax.integer_neighborhood import IntegerNeighborhoodSearch
from discopt._relax.primal_heuristics import cached_evaluator
from discopt.modeling import from_nl
from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, SolverTuning
from discopt.validation.feasibility import verify_point

KEY = "integer_neighborhood"
CORPUS = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")
N = 6
TARGET = np.array([1, 0, 1, 1, 0, 0])


def _model(general: bool = True):
    """Choose 3 of 6 binaries (and an integer) with a nonconvex continuous part.

    Small enough to enumerate: 20 choices times the integer's 5 values.
    """
    m = dm.Model("nbh")
    x = m.binary("x", shape=(N,))
    y = m.continuous("y", shape=(N,), lb=0, ub=2)
    k = m.integer("k", lb=0, ub=4) if general else None
    m.subject_to(dm.sum(x[i] for i in range(N)) == 3)
    for i in range(N):
        m.subject_to(y[i] <= 2 * x[i])
    m.subject_to(dm.sum(y[i] * y[i] for i in range(N)) >= 1.5)
    w = np.where(TARGET == 1, 1.0, 3.0) + 0.1 * np.arange(N)
    obj = dm.sum(w[i] * x[i] + (y[i] - 1) ** 2 + 0.2 * dm.sin(3 * y[i]) for i in range(N))
    if k is not None:
        obj = obj + (k - 3) ** 2 + 0.1 * k * y[0]
    m.minimize(obj)
    return m


def _start(m):
    """A feasible point far from the best assignment."""
    x = 1.0 - TARGET
    parts = [x, x] + ([np.array([0.0])] if len(m._variables) == 3 else [])
    flat = np.concatenate(parts)
    assert verify_point(m, flat).ok
    return flat


def _verify(m):
    ev = cached_evaluator(m)
    return lambda x: float(ev.evaluate_objective(x)) if verify_point(m, x).ok else None


def _search(m, **kw):
    ev = cached_evaluator(m)
    s = IntegerNeighborhoodSearch(m, ev, deterministic=True, **kw)
    x0 = _start(m)
    return s, x0, float(ev.evaluate_objective(x0))


@pytest.mark.parametrize("general", [False, True])
def test_no_assignment_is_completed_twice(general, monkeypatch):
    from discopt._relax import primal_heuristics as ph

    m = _model(general)
    s, x0, f0 = _search(m)
    done: list[tuple] = []
    orig = ph.subnlp

    def spy(model, x, **kw):
        done.append(tuple(np.round(np.asarray(x)[s.ints]).astype(int)))
        return orig(model, x, **kw)

    monkeypatch.setattr(ph, "subnlp", spy)
    fresh: list[tuple] = []
    visit = s._visit

    def spy_visit(x):
        assert s._key(x) not in s.seen, "an assignment was tried again"
        fresh.append(s._key(x))
        visit(x)

    best, _ = s.run(x0, f0, verify=_verify(m), work=1)  # adopts the incumbent
    monkeypatch.setattr(s, "_visit", spy_visit)
    got, used = s.run(x0, f0, verify=_verify(m), work=80)
    assert len(done) > 5 and len(fresh) > 5, (len(done), len(fresh))  # the probe fired
    assert len(set(fresh)) == len(fresh)
    assert s.stats["milps"] > 0
    assert (got or best) is not None


@pytest.mark.parametrize("general", [False, True])
def test_reaches_the_best_assignment_of_a_small_model(general):
    m = _model(general)
    # the best assignment by enumeration, each completed by a sub-NLP
    from discopt._relax.primal_heuristics import subnlp

    ev, best, n = cached_evaluator(m), math.inf, 0
    for c in itertools.combinations(range(N), 3):
        for k in range(5) if general else [None]:
            x = _start(m)
            x[:N] = 0.0
            x[list(c)] = 1.0
            x[N : 2 * N] = x[:N]
            if k is not None:
                x[-1] = k
            r = subnlp(m, x, evaluator=ev)
            assert r is not None
            best, n = min(best, r[1]), n + 1
    assert n == (100 if general else 20)
    s, x0, f0 = _search(m)
    got, _ = s.run(x0, f0, verify=_verify(m), work=200)
    assert got is not None
    assert verify_point(m, got[0]).ok
    assert got[1] == pytest.approx(best, abs=1e-5)


def test_resumes_and_repeats_exactly_under_a_work_budget():
    """No wall clock decides anything: bursts of work reproduce the same search."""
    runs = []
    for _ in range(2):
        m = _model()
        s, x0, f0 = _search(m)
        x, f, trace = x0, f0, []
        for _ in range(6):
            got, used = s.run(x, f, verify=_verify(m), work=5)
            assert 1 <= used <= 5
            if got is not None:
                x, f = got
            trace.append((used, f, len(s.seen)))
        runs.append((trace, x.tolist()))
    assert runs[0] == runs[1]
    assert runs[0][0][-1][2] > runs[0][0][0][2]  # it went on, it did not restart


def test_a_better_outside_incumbent_becomes_the_base():
    m = _model()
    s, x0, f0 = _search(m)
    s.run(x0, f0, verify=_verify(m), work=2)
    far = x0.copy()
    far[:N] = far[N : 2 * N] = TARGET
    far[-1] = 3
    f = _verify(m)(far)
    assert f is not None and f < s.obj
    s.run(far, f, verify=_verify(m), work=1)
    assert s.obj <= f and s._key(far) in s.seen


def test_exclusion_row_forbids_exactly_the_visited_assignment():
    """With every other neighbour allowed, the MILP moves off each visited point."""
    m = _model()
    s, x0, f0 = _search(m)
    s.run(x0, f0, verify=_verify(m), work=1)
    lb, ub = s._box()
    seen = set(s.seen)
    for _ in range(6):
        x = s._milp(30, lb, ub)
        assert x is not None
        assert s._key(x) not in seen
        assert abs(x[:N].sum() - 3) < 1e-6  # the linear rows hold exactly
        seen.add(s._key(x))
        s._visit(x)


def test_linear_rows_are_kept_exactly():
    m = _model()
    s, *_ = _search(m)
    assert s.nonlinear.size == 1  # only the sum of squares
    assert s.A.shape[0] == s.m - 1
    assert s.int_rows.size == 1  # the cardinality row holds integers only


@pytest.mark.parametrize("backend", ["rust", "auto"])
def test_standalone_result_is_verified_and_the_model_untouched(backend, monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", backend)
    m = _model()
    before = [(np.array(v.lb), np.array(v.ub)) for v in m._variables], len(m._constraints)
    x0 = _start(m)
    d, o = {}, 0
    for v in m._variables:
        d[v] = x0[o : o + v.size].reshape(np.shape(v.lb))
        o += v.size
    r = heuristics.integer_neighborhood(m, incumbent=d, max_work=60, deterministic=True)
    assert r.status == "found", r.reason
    x = np.concatenate([np.ravel(r.x[v]) for v in m._variables])
    assert verify_point(m, x).ok
    assert r.objective < float(cached_evaluator(m).evaluate_objective(x0))
    assert r.stats["work"] <= 60 and r.stats["milps"] > 0
    after = [(np.array(v.lb), np.array(v.ub)) for v in m._variables], len(m._constraints)
    assert after[1] == before[1]
    for a, b in zip(after[0], before[0]):
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


def test_declines_and_refuses():
    m = _model()
    assert heuristics.integer_neighborhood(m).status != "found"
    c = dm.Model("cont")
    z = c.continuous("z", lb=0, ub=1)
    c.minimize(z * z)
    assert heuristics.integer_neighborhood(c, incumbent={z: 0.5}).status != "found"
    with pytest.raises(TypeError, match="unknown options"):
        heuristics.integer_neighborhood(m, incumbent={}, bogus=1)


def test_registered_and_off_by_default():
    assert KEY in heuristics.available() and KEY in heuristics.SOLVE_KEYS
    assert KEY in DEFAULT_OFF_HEURISTICS and KEY in lns.TREE_KEYS
    assert not SolverTuning().heuristic_runs(KEY)
    assert SolverTuning().with_heuristics({KEY: True}).heuristic_runs(KEY)


def test_env_switch(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_INTEGER_NEIGHBORHOOD", "1")
    assert SolverTuning().heuristic_runs(KEY)


def _driver(m):
    d = lns.InTreeLns(m, [KEY])
    x0 = _start(m)
    pool = [lns.PoolSolution(x0, float(cached_evaluator(m).evaluate_objective(x0)), "inc")]
    return d, x0, pool


def _scoped(deterministic, start_ago=0.0, left=60.0):
    import contextlib
    import time

    from discopt import solver_tuning as st

    @contextlib.contextmanager
    def ctx():
        now = time.perf_counter()
        t1 = st.SOLVE_START.set(now - start_ago)
        t2 = st.ROLE1_DEADLINE.set(now + left)
        t3 = st.set_current(SolverTuning(deterministic=deterministic))
        try:
            yield
        finally:
            st.reset_current(t3)
            st.ROLE1_DEADLINE.reset(t2)
            st.SOLVE_START.reset(t1)

    return ctx()


def test_tree_budget_counts_nodes_under_deterministic():
    m = _model()
    d, x0, pool = _driver(m)
    kw = dict(time_limit_per_call=math.inf, verify=_verify(m))
    with _scoped(True):
        assert d.run(2, x0, x0, pool, 0, None, **kw) == [] and not d.log  # 0.3 * 2 < 1
        got = d.run(20, x0, x0, pool, 0, None, **kw)
    assert d.log[0]["nodes"] == 6  # 0.3 * 20 units of work, whatever the wall
    assert d.budget[KEY].usednodes == 6
    for c in got:
        assert c.obj < pool[0].obj and verify_point(m, c.x).ok


def test_tree_budget_is_a_share_of_the_solve_so_far():
    m = _model()
    d, x0, pool = _driver(m)
    kw = dict(time_limit_per_call=2.0, verify=_verify(m))
    with _scoped(False, start_ago=1.0):  # a short solve pays nothing
        assert d.run(2, x0, x0, pool, 0, None, **kw) == [] and not d.log
    with _scoped(False, start_ago=10.0):  # one node, but 10 s of root
        d.run(4, x0, x0, pool, 0, None, **kw)
    assert len(d.log) == 1 and d.int_wall > 0.0
    b = d.budget[KEY]
    b.ncalls, b.nbest = 9, 0  # nothing found in nine calls: the share falls
    assert lns.int_nbh_share(b) == pytest.approx(0.12)


def _bound_run(gaps, *, wait, left=60.0):
    """Checkpoints 1.5 s of solve time apart, the bound ``gap`` below the incumbent at
    each (``None``: no bound); the number of calls after each. The clock is moved
    through ``SOLVE_START``, so no second is waited."""
    m = _model()
    d, x0, pool = _driver(m)
    d.wait_for_bound = wait
    out = []
    for i, g in enumerate(gaps):
        lb = None if g is None else pool[0].obj - g
        with _scoped(False, start_ago=10.0 + 1.5 * i, left=left):
            d.run(10 * (i + 1), x0, x0, pool, 0, lb, time_limit_per_call=2.0, verify=_verify(m))
        out.append(len(d.log))
        if d.log:
            break
    return out


def test_waits_while_the_bound_is_closing_the_gap():
    # no bound yet: the native kernel waits, the Python tree does not
    assert _bound_run([None], wait=True) == [0]
    assert _bound_run([None], wait=False) == [1]
    # half the gap closes at every checkpoint: about to finish, never started
    assert _bound_run([8, 4, 2, 1], wait=True) == [0, 0, 0, 0]
    # the bound does not move: started as soon as that is known
    assert _bound_run([8, 8], wait=True) == [0, 1]
    # it moves, but far too slowly to finish
    assert _bound_run([8, 7.99], wait=True) == [0, 1]
    # closing, but not before the deadline
    assert _bound_run([8, 7], wait=True, left=5.0) == [0, 1]
    # and the gap is closed already
    assert _bound_run([0, 0], wait=True) == [0, 0]


def test_runs_in_the_native_solve_and_is_attributed(monkeypatch):
    # tspn05 finishes at once, which is what the search stays out of by itself
    monkeypatch.setattr(lns.BoundSpeed, "finishing", lambda self, *a: False)
    monkeypatch.setattr(lns, "INT_NBH_MIN_SLICE_S", 0.0)
    m = from_nl(os.path.join(CORPUS, "tspn05.nl"))
    r = m.solve(time_limit=60, heuristics={KEY: True})
    h = (r.solver_stats or {}).get("heuristics", {}).get(KEY)
    assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(191.2552078, rel=1e-6)


def test_a_deterministic_solve_repeats():
    """Under ``deterministic`` the search is budgeted in work, so the solve repeats."""
    runs = []
    for _ in range(2):
        m = from_nl(os.path.join(CORPUS, "tspn05.nl"))
        r = m.solve(time_limit=300, deterministic=True, heuristics={KEY: True})
        h = (r.solver_stats or {}).get("heuristics", {}).get(KEY)
        assert h is not None and h["calls"] >= 1, r.solver_stats.get("heuristics")
        runs.append((r.node_count, r.objective, r.bound, h["calls"]))
    assert runs[0] == runs[1]


def test_off_makes_no_call():
    r = from_nl(os.path.join(CORPUS, "tspn05.nl")).solve(time_limit=30)
    assert KEY not in (r.solver_stats or {}).get("heuristics", {})


def test_held_point_is_completed_to_the_reformulated_columns():
    """The Python tree starts the search from the point ``Model.solve`` holds, on the
    declared columns, though its own model may have extra ones."""
    from discopt import solver

    m = _model()
    x0 = _start(m)
    tok = solver._HEUR_FIRST_SEED.set((m, x0))
    try:
        got = solver._held_presolve_x(m, cached_evaluator(m))
        assert got is not None and got.shape == x0.shape
        np.testing.assert_allclose(got, x0)
        other = dm.Model("other")
        a = other.continuous("a", lb=0, ub=1)
        other.minimize(a * a)
        assert solver._held_presolve_x(other, cached_evaluator(other)) is None
    finally:
        solver._HEUR_FIRST_SEED.reset(tok)
    assert solver._held_presolve_x(m, cached_evaluator(m)) is None
