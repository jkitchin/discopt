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


def _fake(status, calls, name, found_on=None):
    def f(model, *, start=None, time_limit=None, deterministic=False, **k):
        calls.append((name, round(float(time_limit), 3)))
        if found_on is not None and len([c for c in calls if c[0] == name]) == found_on:
            x = np.array([1.0, 1.0])
            return HeuristicResult(name, "found", x_flat=x, objective=1.49, reason="")
        return HeuristicResult(name, status, reason=status)

    return f


@pytest.mark.parametrize("extend", ["1", "0"])
def test_second_pass_reruns_only_the_heuristics_stopped_on_time(monkeypatch, extend):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_EXTEND", extend)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    calls: list = []
    statuses = {
        "nl_dive": "not_found",
        "subnlp": "time_limit",
        "linear_rounding": "declined",
        "undercover": "time_limit",
        "nonconvex_pump": "not_found",
        "round_and_fix": "time_limit",
    }
    for name, st in statuses.items():
        monkeypatch.setattr(
            H, name, _fake(st, calls, name, found_on=2 if name == "round_and_fix" else None)
        )
    t = time.perf_counter()
    out = S._heur_first_point(_mixed(), 30.0)
    names = [c[0] for c in calls]
    assert names[:6] == list(statuses)
    if extend == "0":
        assert out is None and len(names) == 6
        return
    # The second pass: subnlp, undercover, round_and_fix, in order, each under its
    # own share of the 9 s extension; round_and_fix finds the point.
    assert names[6:] == ["subnlp", "undercover", "round_and_fix"]
    assert calls[6][1] == pytest.approx(0.15 * 9.0, abs=0.05)
    assert calls[7][1] == pytest.approx(0.25 * 9.0, abs=0.05)
    assert out is not None and out[2] == "round_and_fix"
    assert time.perf_counter() - t < 5.0


@pytest.mark.parametrize("elapsed, second", [(15.0, True), (21.0, False)])
def test_second_pass_ends_by_the_solve_clock(monkeypatch, elapsed, second):
    """The second pass ends by 70% of ``time_limit`` from the solve's start: a solve
    whose setup took 15 s of 30 gets about 6 s, one at 21 s gets none."""
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    calls: list = []
    for name, _ in S._HEUR_FIRST_SCHEDULE:
        monkeypatch.setattr(H, name, _fake("time_limit", calls, name))
    out = S._heur_first_point(_mixed(), 30.0, solve_t0=time.perf_counter() - elapsed)
    assert out is None
    n = len(S._HEUR_FIRST_SCHEDULE)
    if not second:
        assert len(calls) == n
        return
    assert len(calls) > n
    # nl_dive's share of what is left: 0.5 * (0.7 * 30 - 15) = 3 s, not 0.5 * 9 s.
    assert calls[n][0] == "nl_dive"
    assert calls[n][1] == pytest.approx(0.5 * (0.7 * 30.0 - elapsed), abs=0.1)


def test_each_heuristic_runs_under_its_own_deadline(monkeypatch):
    """Under ``deterministic`` a sub-NLP's wall cap becomes the role-1 remainder, so
    each phase heuristic gets its own deadline, not the phase's (#2491)."""
    import discopt.solver as S
    from discopt.solver_tuning import ROLE1_DEADLINE

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_EXTEND", "0")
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
    assert [s[0] for s in seen] == [n for n, _ in S._HEUR_FIRST_SCHEDULE]
    for name, role1_left, solve_left, cap in seen:
        assert role1_left <= cap + 1e-3 and solve_left <= cap + 1e-3, name
    assert "_solve_deadline" not in m.__dict__
