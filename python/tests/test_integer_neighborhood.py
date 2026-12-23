"""The search over nearby integer assignments (``integer_neighborhood``).

Soundness (every point verified, the model untouched), the property that defines the
search (no assignment is completed twice), and that it is standalone only.
"""

from __future__ import annotations

import itertools
import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt._relax.integer_neighborhood import IntegerNeighborhoodSearch
from discopt._relax.primal_heuristics import cached_evaluator
from discopt.validation.feasibility import verify_point

KEY = "integer_neighborhood"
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


def _as_dict(m, flat):
    d, o = {}, 0
    for v in m._variables:
        d[v] = flat[o : o + v.size].reshape(np.shape(v.lb))
        o += v.size
    return d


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
    r = heuristics.integer_neighborhood(
        m, incumbent=_as_dict(m, x0), max_work=60, deterministic=True
    )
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


def test_is_standalone_only():
    """``Model.solve`` neither runs it nor accepts it as a key."""
    assert KEY in heuristics.available()
    assert KEY not in heuristics.SOLVE_KEYS
    with pytest.raises(ValueError, match=KEY):
        _model().solve(heuristics={KEY: True})


def test_time_limit_ends_the_search():
    import time

    m = _model()
    t = time.perf_counter()
    r = heuristics.integer_neighborhood(m, incumbent=_as_dict(m, _start(m)), time_limit=0.5)
    assert time.perf_counter() - t < 5.0
    assert r.stats["work"] < 500 and r.stats["nlps"] > 0


def test_improves_a_solve_and_seeds_the_next_one():
    """The documented workflow: solve, improve, warm start."""
    m = _model()
    r = heuristics.integer_neighborhood(m, incumbent=_as_dict(m, _start(m)), deterministic=True)
    assert r.status == "found" and r.verified, r.reason
    res = m.solve(time_limit=60, initial_solution=r.x)
    assert res.objective <= r.objective + 1e-6 * max(1.0, abs(r.objective))
