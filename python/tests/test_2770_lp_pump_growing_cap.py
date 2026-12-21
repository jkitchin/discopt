"""#2770: the LP pump's completions under ``DISCOPT_LP_PUMP_GROWING_CAP``: a cap that
starts at ``_SUBNLP_FIRST_S`` and grows by ``_SUBNLP_GROWTH`` per completion without
a point, and a memory, inside ``pump_memory_scope``, that lets a rerun skip the
assignments an earlier call completed without a point.

Measured standalone on nuclear25a: four assignments end in an NLP error at the 5 s
cap and the fifth completes in 0.94 s (point at 22.3 s); at the phase's budgets (a
2.7 s call, then a 5.4 s rerun) the flag finds it in the rerun, OFF repeats the first
assignment (``performance-plan.md`` section 192.14)."""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt import heuristics as H
from discopt._relax import lp_feasibility_pump as LPP
from discopt._relax import primal_heuristics as ph


def _knapsack(k=8):
    """Its LP optimum is fractional, so the pump projects, rounds and completes."""
    m = dm.Model("pump_k")
    ys = [m.integer(f"y{i}", lb=0, ub=3) for i in range(k)]
    x = m.continuous("x", lb=0, ub=2)
    m.subject_to(sum((i + 1.3) * y for i, y in enumerate(ys)) + x * x >= 17.7)
    m.subject_to(sum(ys) <= 5)
    m.minimize(sum((i % 3 + 1.1) * y for i, y in enumerate(ys)) + x)
    return m


def _failing_subnlp(monkeypatch):
    budgets: list[float] = []

    def fake(model, x0, *a, time_budget=None, **kw):
        budgets.append(round(float(time_budget), 4))
        return None

    monkeypatch.setattr(ph, "subnlp", fake)
    return budgets


@pytest.mark.parametrize("flag", ["1", "0"])
def test_each_failed_completion_grows_the_next_cap(monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_LP_PUMP_GROWING_CAP", flag)
    budgets = _failing_subnlp(monkeypatch)
    H.lp_feasibility_pump(_knapsack(), time_limit=60.0, max_rounds=200)
    assert len(budgets) >= 3, budgets
    if flag == "0":
        assert set(budgets) == {LPP._SUBNLP_MAX_S}
        return
    want = [
        min(LPP._SUBNLP_MAX_S, LPP._SUBNLP_FIRST_S * LPP._SUBNLP_GROWTH**k)
        for k in range(len(budgets))
    ]
    assert budgets == pytest.approx(want, abs=1e-3)


def test_a_rerun_in_one_scope_skips_what_the_first_call_tried(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_PUMP_GROWING_CAP", "1")
    m = _knapsack()
    with LPP.pump_memory_scope():
        first = _failing_subnlp(monkeypatch)
        r1 = H.lp_feasibility_pump(m, time_limit=60.0, max_rounds=40)
        n1 = len(first)
        r2 = H.lp_feasibility_pump(m, time_limit=60.0, max_rounds=40)
    assert n1 >= 2
    # The same sequence again: every assignment of the first call is skipped, and the
    # caps continue from where the first call left them.
    assert r2.stats.get("subnlps_skipped", 0) >= n1, (r1.stats, r2.stats)
    if len(first) > n1:
        assert first[n1] == pytest.approx(
            min(LPP._SUBNLP_MAX_S, LPP._SUBNLP_FIRST_S * LPP._SUBNLP_GROWTH**n1), abs=1e-3
        )


def test_without_a_scope_each_call_starts_afresh(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_PUMP_GROWING_CAP", "1")
    m = _knapsack()
    budgets = _failing_subnlp(monkeypatch)
    H.lp_feasibility_pump(m, time_limit=60.0, max_rounds=40)
    n1 = len(budgets)
    r2 = H.lp_feasibility_pump(m, time_limit=60.0, max_rounds=40)
    assert n1 >= 1 and not r2.stats.get("subnlps_skipped")
    assert budgets[n1] == pytest.approx(LPP._SUBNLP_FIRST_S, abs=1e-3)


def test_an_assignment_that_gave_a_point_is_not_remembered(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_PUMP_GROWING_CAP", "1")
    m = _knapsack()
    calls = []
    real = ph.subnlp

    def spy(model, x0, *a, **kw):
        calls.append(1)
        return real(model, x0, *a, **kw)

    monkeypatch.setattr(ph, "subnlp", spy)
    with LPP.pump_memory_scope():
        r1 = H.lp_feasibility_pump(m, time_limit=60.0)
        r2 = H.lp_feasibility_pump(m, time_limit=60.0)
    assert r1.status == "found", (r1.status, r1.reason)
    assert r2.status == "found", (r2.status, r2.reason, r2.stats)


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_PUMP_GROWING_CAP", raising=False)
    assert LPP.lp_pump_growing_cap_enabled() is False


def test_prestart_rerun_reruns_the_pump_not_locks(monkeypatch):
    """``DISCOPT_HEUR_FIRST_PRESTART_RERUN`` reruns the LP pump only, first in the
    second pass: rerun first, ``locks`` took 7.2 s of nuclear25a's 9 s second pass and
    the pump's rerun was skipped (#2770)."""
    import time

    import discopt.solver as S
    from discopt.heuristics import HeuristicResult

    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_PRESTART_RERUN", "1")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "1")
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    monkeypatch.setenv("DISCOPT_HEUR_START_WORKER", "0")
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    real = time.perf_counter
    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: real() + clock[0])
    calls: list = []

    def to_cap(name):
        def f(model, *, start=None, time_limit=None, deterministic=False, **k):
            calls.append(name)
            clock[0] += float(time_limit)
            return HeuristicResult(name, "time_limit", reason="time limit reached")

        return f

    def decline_for(name):
        def f(model, *, start=None, time_limit=None, deterministic=False, **k):
            calls.append(name)
            return HeuristicResult(name, "declined", reason="fake")

        return f

    for name, _ in S._HEUR_FIRST_SCHEDULE:
        monkeypatch.setattr(H, name, decline_for(name))
    monkeypatch.setattr(H, "locks", to_cap("locks"))
    monkeypatch.setattr(H, "lp_feasibility_pump", to_cap("lp_feasibility_pump"))
    m = dm.Model("mixed")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * x + y >= 1.5)
    m.minimize((x - 0.3) ** 2 + y)
    S._heur_first_point(m, 30.0)
    assert calls[:2] == ["locks", "lp_feasibility_pump"], calls
    assert calls.count("locks") == 1 and calls.count("lp_feasibility_pump") == 2, calls
