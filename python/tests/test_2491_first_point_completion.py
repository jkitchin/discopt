"""#2491: the heuristics-first phase's completion NLPs stop at their first
row-feasible iterate (``solvers._nlp_feasible_stop``), and a second pass gives the
heuristics the first pass stopped on time more time (``DISCOPT_HEUR_FIRST_EXTEND``)."""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt.heuristics import HeuristicResult
from discopt.solvers import _nlp_feasible_stop as FS


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")


class _Inner:
    def __init__(self, g):
        self.g = np.asarray(g, dtype=float)
        self.buf = np.zeros_like(self.g)
        self.stopped = False

    def constraints(self, x):
        # Return a reused buffer, as the tape evaluator does.
        self.buf[:] = self.g
        return self.buf

    def intermediate(self, *a, **k):
        return not self.stopped


def _cb(g, after_s=0.0, tol=1e-7):
    inner = _Inner(g)
    cb = FS.FeasibleStopCallbacks(
        inner, np.array([0.0, -np.inf]), np.array([0.0, 1.0]), np.zeros(2), np.ones(2), tol, after_s
    )
    return inner, cb


def test_stop_fires_on_a_feasible_point_and_keeps_it():
    inner, cb = _cb([0.0, 0.5])
    cb.constraints(np.array([0.2, 0.3]))
    assert cb.intermediate() is False
    np.testing.assert_array_equal(cb.x_feasible, [0.2, 0.3])


@pytest.mark.parametrize(
    "g, x",
    [
        ([1e-6, 0.5], [0.2, 0.3]),  # an equality row off by 1e-6 > tol
        ([0.0, 1.5], [0.2, 0.3]),  # an upper side broken
        ([0.0, 0.5], [0.2, 1.1]),  # a column outside its box
        ([np.nan, 0.5], [0.2, 0.3]),
    ],
)
def test_stop_does_not_fire_off_the_feasible_set(g, x):
    _, cb = _cb(g)
    cb.constraints(np.array(x))
    assert cb.intermediate() is True and cb.x_feasible is None


def test_stop_waits_for_after_s_and_reads_a_copy_of_the_rows():
    inner, cb = _cb([0.0, 0.5], after_s=60.0)
    cb.constraints(np.array([0.2, 0.3]))
    assert cb.intermediate() is True
    inner, cb = _cb([0.0, 0.5])
    cb.constraints(np.array([0.2, 0.3]))
    inner.buf[:] = 5.0  # the evaluator reuses its buffer for the next point
    assert cb.intermediate() is False


def test_inner_stop_still_ends_the_solve():
    inner, cb = _cb([3.0, 0.5])
    inner.stopped = True
    assert cb.intermediate() is False and cb.x_feasible is None


def test_option_only_inside_the_phase(monkeypatch):
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_COMPLETION", raising=False)
    assert FS.OPTION not in FS.completion_options({})
    assert "hessian_approximation" not in FS.subnlp_lbfgs({})
    with FS.first_point_phase():
        assert FS.completion_options({})[FS.OPTION] == (FS.TOL, FS.AFTER_S)
        assert FS.subnlp_lbfgs({})["hessian_approximation"] == "limited-memory"
        assert FS.subnlp_lbfgs({"hessian_approximation": "exact"}) == {
            "hessian_approximation": "exact"
        }
        monkeypatch.setenv("DISCOPT_HEUR_FIRST_COMPLETION", "0")
        assert FS.completion_options({}) == {} and FS.subnlp_lbfgs({}) == {}
    assert FS.OPTION not in FS.completion_options({})


def _slow_nlp():
    """A feasible region reached early, an objective that takes many iterations."""
    m = dm.Model("slow")
    n = 40
    x = m.continuous("x", shape=(n,), lb=-10.0, ub=10.0)
    for i in range(n - 1):
        m.subject_to(x[i] ** 2 + x[i + 1] ** 2 <= 50.0)
    m.minimize(dm.sum(100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2 for i in range(n - 1)))
    return m


def test_pounce_returns_the_stopped_point(monkeypatch):
    pytest.importorskip("pounce")
    from discopt._relax.primal_heuristics import _check_constraint_feasibility
    from discopt.solvers.nlp_pounce import solve_nlp

    m = _slow_nlp()
    ev = H._evaluator(m)
    x0 = np.full(40, -1.2)
    full = solve_nlp(ev, x0, options={"print_level": 0})
    stopped = solve_nlp(ev, x0, options={"print_level": 0, FS.OPTION: (1e-7, 0.0)})
    assert not full.stopped_feasible
    assert stopped.stopped_feasible
    assert stopped.iterations < full.iterations
    assert _check_constraint_feasibility(ev, np.asarray(stopped.x), tol=1e-6)


def test_cyipopt_backend_drops_the_option():
    pytest.importorskip("cyipopt")
    from discopt.solvers.nlp_ipopt import solve_nlp

    m = _slow_nlp()
    r = solve_nlp(H._evaluator(m), np.full(40, -1.2), options={FS.OPTION: (1e-7, 0.0)})
    assert r.x is not None and not r.stopped_feasible


# ------------------------------------------------------------------ second pass
def _mixed():
    m = dm.Model("mixed")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * x + y >= 1.5)
    m.minimize((x - 0.3) ** 2 + y)
    return m


def _fake(status, calls, name, found_on=None, clock=None):
    """A heuristic that returns ``status``; with ``clock``, it uses its whole cap."""

    def f(model, *, start=None, time_limit=None, deterministic=False, **k):
        calls.append((name, round(float(time_limit), 3)))
        if clock is not None:
            clock[0] += float(time_limit)
        if found_on is not None and len([c for c in calls if c[0] == name]) == found_on:
            x = np.array([1.0, 1.0])
            return HeuristicResult(name, "found", x_flat=x, objective=1.49, reason="")
        return HeuristicResult(name, status, reason=status)

    return f


def _fake_clock(monkeypatch):
    """``time.perf_counter`` plus an offset the fakes advance: a fake that "uses its
    cap" moves the clock by it, in no real time."""
    real = time.perf_counter
    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: real() + clock[0])
    return clock


@pytest.mark.parametrize("extend", ["1", "0"])
def test_second_pass_reruns_only_heuristics_that_get_more_time(monkeypatch, extend):
    """The second pass reruns a heuristic stopped on time (or never started) only when
    its cap grows: under ``deterministic`` the same cap repeats the same run."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_EXTEND", extend)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")  # main's pre-phase (#2492)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    calls: list = []
    clock = _fake_clock(monkeypatch)
    # (status, uses its whole cap)
    plan = {
        "nl_dive": ("time_limit", True),  # 4.5 s of 9
        "subnlp": ("time_limit", False),  # 1.35 s cap, stops at once
        "undercover": ("time_limit", True),  # 2.25 s
        "oa_rounding": ("declined", False),
        "linear_rounding": ("declined", False),
        "nonconvex_pump": ("time_limit", True),  # what is left: 2.25 s
        "round_and_fix": ("time_limit", False),  # never started
    }
    for name, (st, uses) in plan.items():
        found_on = 2 if name == "nonconvex_pump" else None
        monkeypatch.setattr(
            H, name, _fake(st, calls, name, found_on=found_on, clock=clock if uses else None)
        )
    out = S._heur_first_point(_mixed(), 30.0)
    names = [c[0] for c in calls]
    assert names[:6] == list(plan)[:6]
    assert calls[5][1] == pytest.approx(2.25, abs=0.05)
    if extend == "0":
        assert out is None and len(names) == 6
        return
    # nl_dive (4.5 -> 4.5), subnlp (1.35 -> 1.35) and undercover (2.25 -> 2.25) are
    # skipped; the pump gets the whole 9 s extension (2.25 before) and finds the point.
    assert names[6:] == ["nonconvex_pump"]
    assert calls[6][1] == pytest.approx(9.0, abs=0.05)
    assert out is not None and out[2] == "nonconvex_pump"
    assert S.HEUR_FIRST_STATS["subnlp:rerun_skipped"] >= 1


@pytest.mark.parametrize("lp_dive", ["off", "on"])
def test_lp_dive_replaces_the_second_pass(monkeypatch, lp_dive):
    """#2535: with the LP dive on, a model with an integer column gets no second pass
    (the dive runs in its time, ``_lp_dive_follows``); off, the pass runs as before."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", lp_dive)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    calls: list = []
    clock = _fake_clock(monkeypatch)
    for name, _ in S._HEUR_FIRST_SCHEDULE:
        monkeypatch.setattr(H, name, _fake("time_limit", calls, name, clock=clock))
    assert S._lp_dive_follows(_mixed()) is (lp_dive == "on")
    out = S._heur_first_point(_mixed(), 30.0)
    assert out is None
    first = len({c[0] for c in calls})
    if lp_dive == "on":
        assert len(calls) == first
    else:
        assert len(calls) > first


@pytest.mark.parametrize("elapsed, second", [(5.0, True), (12.0, False)])
def test_second_pass_ends_by_the_solve_clock(monkeypatch, elapsed, second):
    """The second pass ends by 70% of ``time_limit`` from the solve's start. nl_dive
    uses the whole 9 s phase, so the others never start; a solve whose setup took 5 s
    of 30 then has 21 - 5 - 9 = 7 s for them, one at 12 s has none."""
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")  # main's pre-phase (#2492)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    calls: list = []
    clock = _fake_clock(monkeypatch)
    sched = S._HEUR_FIRST_SCHEDULE
    for name, _ in sched:
        monkeypatch.setattr(H, name, _fake("time_limit", calls, name))

    def phase_eater(model, *, start=None, time_limit=None, deterministic=False, **k):
        calls.append(("nl_dive", round(float(time_limit), 3)))
        clock[0] += 9.0
        return HeuristicResult("nl_dive", "time_limit", reason="time_limit")

    monkeypatch.setattr(H, "nl_dive", phase_eater)
    out = S._heur_first_point(_mixed(), 30.0, solve_t0=time.perf_counter() - elapsed)
    assert out is None
    assert calls[0][0] == "nl_dive"
    if not second:
        assert len(calls) == 1
        return
    # nl_dive's cap would shrink (4.5 -> 3.5 s): skipped. subnlp never ran: 0.15 * 7 s.
    assert calls[1][0] == "subnlp"
    assert calls[1][1] == pytest.approx(0.15 * (21.0 - elapsed - 9.0), abs=0.1)


def test_each_heuristic_runs_under_its_own_deadline(monkeypatch):
    """Under ``deterministic`` a sub-NLP's wall cap becomes the role-1 remainder, so
    each phase heuristic gets its own deadline, not the phase's (#2491)."""
    import discopt.solver as S
    from discopt.solver_tuning import ROLE1_DEADLINE

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_EXTEND", "0")
    # Main's pre-phase (LP-only undercover, the LP pump; #2492) runs before the
    # schedule under test; it is not the subject here.
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    seen: list = []

    def spy_for(name):
        def f(model, *, start=None, time_limit=None, deterministic=False, **k):
            now = time.perf_counter()
            seen.append((name, ROLE1_DEADLINE.get() - now, model._solve_deadline - now, time_limit))
            return HeuristicResult(name, "not_found", reason="spy")

        return f

    for name, _ in S._HEUR_FIRST_SCHEDULE:
        monkeypatch.setattr(H, name, spy_for(name))
    m = _mixed()
    assert S._heur_first_point(m, 30.0) is None
    # ``rens`` needs a relaxation start (#2516); this one is the midpoint.
    want = [n for n, _ in S._HEUR_FIRST_SCHEDULE if n not in S._HEUR_FIRST_NEEDS_RELAXATION]
    assert [s[0] for s in seen] == want
    for name, role1_left, solve_left, cap in seen:
        assert role1_left <= cap + 1e-3 and solve_left <= cap + 1e-3, name
    assert "_solve_deadline" not in m.__dict__
