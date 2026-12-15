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
