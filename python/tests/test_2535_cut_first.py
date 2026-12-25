"""#2535: the second pass runs first the heuristics the first pass's end cut short.

routingdelay_bigm at 30 s: the shared start left the first pass 5.1 s, so ``nl_dive``
had its 2.56 s share and ``oa_rounding`` 0.49 s of its share of 1.0 (the pass's
end). The second pass, in schedule order, gave ``nl_dive`` 4.36 s again and
``oa_rounding`` the 0.84 s left; no point. ``oa_rounding`` finds it in 2.95 s.
"""

from __future__ import annotations

import time

import pytest
from discopt import heuristics as H
from test_2491_first_point_completion import _fake, _mixed


def _frozen_clock(monkeypatch):
    """``time.perf_counter`` that only the fakes advance. The asserted shares are
    fractions of the time left, so real time spent before the first heuristic (cold
    caches when other modules ran first: 0.12 s measured) must not count."""
    base = time.perf_counter()
    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: base + clock[0])
    return clock


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    # A child that answers first replaces the shared start these tests fake (#2492).
    monkeypatch.setenv("DISCOPT_HEUR_START_WORKER", "0")


@pytest.mark.smoke
@pytest.mark.parametrize("on", ["1", "0"])
def test_second_pass_runs_the_cut_short_first(monkeypatch, on):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_CUT_FIRST", on)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")  # main's pre-phase (#2492)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    clock = _frozen_clock(monkeypatch)

    def slow_start(m, ev, be, dl):
        clock[0] += 3.9  # the shared start leaves the pass 5.1 s of 9
        return H._clipped_midpoint(m), "x"

    monkeypatch.setattr(H, "_relaxation_start", slow_start)
    calls: list = []
    for name in ("nl_dive", "subnlp", "undercover"):
        monkeypatch.setattr(H, name, _fake("time_limit", calls, name, clock=clock))
    monkeypatch.setattr(
        H, "oa_rounding", _fake("time_limit", calls, "oa_rounding", found_on=2, clock=clock)
    )
    for name in ("linear_rounding", "nonconvex_pump", "round_and_fix"):
        monkeypatch.setattr(H, name, _fake("time_limit", calls, name, clock=clock))
    out = S._heur_first_point(_mixed(), 30.0)
    names = [c[0] for c in calls]
    assert names[:4] == ["nl_dive", "subnlp", "undercover", "oa_rounding"], names
    assert calls[0][1] == pytest.approx(2.55, abs=0.05)  # its share: not cut
    assert calls[3][1] == pytest.approx(0.51, abs=0.05)  # the pass's end: cut
    second = calls[4:]
    if on == "1":
        assert second[0] == ("oa_rounding", pytest.approx(9.0, abs=0.05)), second
        assert out is not None and out[2] == "oa_rounding"
    else:
        assert second[0][0] == "nl_dive", second
        oa = [c for c in second if c[0] == "oa_rounding"]
        assert oa and oa[0][1] < 1.0, second


@pytest.mark.smoke
def test_never_started_heuristics_join_the_cut_short_ones(monkeypatch):
    """A heuristic the first pass had no time to start got none of its share, less
    than one the pass's end cut short; both run in the second pass before one that had
    its whole share (#2596 review)."""
    import discopt.solver as S
    from discopt.heuristics import HeuristicResult

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_CUT_FIRST", "1")
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")  # main's pre-phase (#2492)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    clock = _frozen_clock(monkeypatch)

    def slow_start(m, ev, be, dl):
        clock[0] += 3.9  # the shared start leaves the pass 5.1 s of 9
        return H._clipped_midpoint(m), "x"

    monkeypatch.setattr(H, "_relaxation_start", slow_start)
    calls: list = []

    def oa_rounding(model, *, start=None, time_limit=None, deterministic=False, **k):
        # Uses its whole cap in the first pass (the pass's end), none in the second.
        calls.append(("oa_rounding", round(float(time_limit), 3)))
        if len([c for c in calls if c[0] == "oa_rounding"]) == 1:
            clock[0] += float(time_limit)
        return HeuristicResult("oa_rounding", "time_limit", reason="time_limit")

    # nl_dive uses its whole share; subnlp and undercover decline; oa_rounding takes
    # the rest of the pass, so linear_rounding, the pump and round_and_fix never start.
    monkeypatch.setattr(H, "nl_dive", _fake("time_limit", calls, "nl_dive", clock=clock))
    for name in ("subnlp", "undercover"):
        monkeypatch.setattr(H, name, _fake("declined", calls, name))
    monkeypatch.setattr(H, "oa_rounding", oa_rounding)
    for name in ("linear_rounding", "nonconvex_pump", "round_and_fix"):
        monkeypatch.setattr(H, name, _fake("time_limit", calls, name, clock=clock))
    S._heur_first_point(_mixed(), 30.0)
    names = [c[0] for c in calls]
    assert names[:4] == ["nl_dive", "subnlp", "undercover", "oa_rounding"], names
    second = names[4:]
    assert second[:3] == ["oa_rounding", "linear_rounding", "nonconvex_pump"], calls
    assert "nl_dive" not in second, calls  # the pump took what was left
