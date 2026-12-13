"""SCIP-parity phase 5: the heuristics-first second pass (#2491) reruns a pre-start
heuristic (#2492's LP feasibility pump) that stopped at its cap
(``DISCOPT_HEUR_FIRST_PRESTART_RERUN``).

Measured on the corpus mpbp instances at ``time_limit=30``: the pump stops at its
2.7 s pre-start cap, the second pass reran only the scheduled heuristics, and the
solve ended with no point, though the pump alone finds one in about 5 s on mpbp_15,
mpbp_21 and mpbp_30 (``performance-plan.md`` section 153)."""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt.heuristics import HeuristicResult


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")


def _mixed():
    m = dm.Model("mixed")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * x + y >= 1.5)
    m.minimize((x - 0.3) ** 2 + y)
    return m


def _fake_clock(monkeypatch):
    real = time.perf_counter
    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: real() + clock[0])
    return clock


@pytest.mark.parametrize("flag", ["1", "0"])
def test_pump_stopped_on_time_is_rerun_first_with_twice_its_cap(monkeypatch, flag):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_PRESTART_RERUN", flag)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "1")
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    clock = _fake_clock(monkeypatch)
    calls: list = []

    def pump(model, *, start=None, time_limit=None, deterministic=False, **k):
        calls.append(("lp_feasibility_pump", round(float(time_limit), 3)))
        if sum(1 for c in calls if c[0] == "lp_feasibility_pump") == 2:
            return HeuristicResult(
                "lp_feasibility_pump", "found", x_flat=np.array([1.0, 1.0]), objective=1.49
            )
        clock[0] += float(time_limit)  # uses its whole cap
        return HeuristicResult("lp_feasibility_pump", "time_limit", reason="time_limit")

    def decline_for(name):
        def f(model, *, start=None, time_limit=None, deterministic=False, **k):
            calls.append((name, round(float(time_limit), 3)))
            return HeuristicResult(name, "declined", reason="fake")

        return f

    monkeypatch.setattr(H, "lp_feasibility_pump", pump)
    for name, _ in S._HEUR_FIRST_SCHEDULE:
        monkeypatch.setattr(H, name, decline_for(name))
    # Every scheduled heuristic declines, so only the pump can be starved.
    out = S._heur_first_point(_mixed(), 30.0)
    pumps = [c for c in calls if c[0] == "lp_feasibility_pump"]
    assert calls[0] == ("lp_feasibility_pump", pytest.approx(0.3 * 9.0, abs=0.05))
    if flag == "0":
        assert out is None and len(pumps) == 1
        return
    assert len(pumps) == 2
    assert pumps[1][1] == pytest.approx(2.0 * 0.3 * 9.0, abs=0.05)
    assert out is not None and out[2] == "lp_feasibility_pump"


def test_flag_default_off(monkeypatch):
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_PRESTART_RERUN", raising=False)
    assert S._heur_first_prestart_rerun_enabled() is False
