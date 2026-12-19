"""#2668: the concurrent LP dive and the heuristics-first phase.

1. When the phase ends early with no point, the solve stops waiting for the dive at
   its own deadline moved earlier by the part of the phase's slot the phase did not
   use (``_lp_dive_wait_deadline``); the dive no longer holds the solve until 85% of
   ``time_limit`` whenever the phase gives up.
2. ``tuning=SolverTuning(heur_lp_dive="off")`` reaches the pre-``solve_model`` work
   (the phase and the dive beside it), and a ``tuning=`` that differs from the
   ambient tuning only in ``heur_*`` switches does not route the solve off the native
   kernel, as ``heuristics=`` does not.
3. ``lp_dive`` is recorded in ``solver_stats["heuristics"]``.
"""

from __future__ import annotations

import threading
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _heuristic_ledger
from discopt import solver as S
from discopt import solver_tuning as st
from discopt.solver_tuning import SolverTuning


def _small_minlp():
    m = dm.Model("t2668")
    x = m.continuous("x", lb=0.0, ub=4.0)
    z = m.integer("z", lb=0, ub=3)
    m.subject_to(x * x + z >= 2.5)
    m.minimize((x - 1.0) ** 2 + z)
    return m


# --- 1. the wait deadline ---------------------------------------------------------


def test_wait_deadline_is_the_dive_deadline_when_the_phase_used_its_slot():
    # gastrans582: the phase spends its whole slot, the dive keeps its deadline.
    assert S._lp_dive_wait_deadline(25.5, 21.0, 21.4) == 25.5
    assert S._lp_dive_wait_deadline(25.5, 21.0, 21.0) == 25.5


def test_wait_deadline_returns_the_unused_slot_to_the_search():
    # #2668 at 8 s: slot ends at 4.8 s, the phase gave up at 0.6 s.
    got = S._lp_dive_wait_deadline(6.8, 4.8, 0.6)
    assert got == pytest.approx(6.8 - 4.2)
    # Never before the phase's end.
    assert S._lp_dive_wait_deadline(3.0, 10.0, 1.0) == 1.0
    # No finite slot: the dive's own deadline.
    assert S._lp_dive_wait_deadline(6.8, None, 0.6) == 6.8


def test_slot_end_matches_the_phase_budgets(monkeypatch):
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    # 8 s: 2.4 s first pass + 2.4 s second pass, within 70% of the limit.
    assert S._heur_first_slot_end(8.0, 100.0, 100.0) == pytest.approx(104.8)
    # 30 s: 9 + 9 = 18 s, capped by 0.7 * 30 = 21 s from the solve's start.
    assert S._heur_first_slot_end(30.0, 104.0, 100.0) == pytest.approx(121.0)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_EXTEND", "0")
    assert S._heur_first_slot_end(8.0, 100.0, 100.0) == pytest.approx(102.4)
    assert S._heur_first_slot_end(0.0, 100.0, 100.0) is None


def test_result_stops_waiting_at_the_given_deadline(monkeypatch):
    started = threading.Event()

    def slow_dive(model, budget, deadline, stop=None, **kw):
        started.set()
        stop.wait(budget)
        return None

    monkeypatch.setattr(S, "_lp_dive_scoped", slow_dive)
    S.LP_DIVE_STATS.clear()
    with _heuristic_ledger.scope() as led:
        dive = S._ConcurrentLpDive(_small_minlp(), budget=30.0)
        assert started.wait(5.0)
        t = time.perf_counter()
        assert dive.result(time.perf_counter() + 0.2) is None
        waited = time.perf_counter() - t
    assert waited < 5.0, waited
    assert dive.stop.is_set()
    assert S.LP_DIVE_STATS["stopped_early"] == 1
    assert led.per["lp_dive"]["calls"] == 1
    assert led.per["lp_dive"]["found"] == 0


def test_result_without_deadline_waits_for_the_dive(monkeypatch):
    m = _small_minlp()
    x = np.array([1.0, 2.0])

    def quick_dive(model, budget, deadline, stop=None, **kw):
        time.sleep(0.1)
        return x, 2.0, "lp_dive"

    monkeypatch.setattr(S, "_lp_dive_scoped", quick_dive)
    with _heuristic_ledger.scope() as led:
        dive = S._ConcurrentLpDive(m, budget=30.0)
        # A deadline later than the dive's own changes nothing.
        out = dive.result(dive.deadline + 10.0)
    assert out is not None
    np.testing.assert_allclose(out[0], x)
    assert out[2] == "lp_dive"
    assert led.per["lp_dive"]["calls"] == 1
    assert led.per["lp_dive"]["found"] == 1


# --- 2. tuning= reaches the pre-solve work and keeps the route ---------------------


def _record_dive_gate(monkeypatch):
    # The #2471 early pass finds a point on this model, and then the phase (and the
    # dive beside it) does not run; switch it off so the gate is reached.
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    seen = []

    def fake_start(model, time_limit, t_solve0):
        seen.append(st.current().heur_lp_dive)
        return None

    monkeypatch.setattr(S, "_start_concurrent_lp_dive", fake_start)
    return seen


def test_tuning_heur_switch_reaches_the_dive_gate(monkeypatch):
    seen = _record_dive_gate(monkeypatch)
    _small_minlp().solve(time_limit=20, tuning=SolverTuning(heur_lp_dive="off"))
    assert seen == ["off"]


def test_tuning_with_other_fields_also_reaches_the_dive_gate(monkeypatch):
    seen = _record_dive_gate(monkeypatch)
    _small_minlp().solve(
        time_limit=20, tuning=SolverTuning(heur_lp_dive="off", root_fixpoint=False)
    )
    assert seen == ["off"]


def test_heuristics_kwarg_wins_over_tuning(monkeypatch):
    seen = _record_dive_gate(monkeypatch)
    _small_minlp().solve(
        time_limit=20,
        tuning=SolverTuning(heur_lp_dive="off"),
        heuristics={"lp_dive": "on"},
    )
    assert seen == ["on"]


def test_heuristic_only_tuning_keeps_the_kernel_route():
    base = _small_minlp().solve(time_limit=20, heuristics={"lp_dive": False})
    r = _small_minlp().solve(time_limit=20, tuning=SolverTuning(heur_lp_dive="off"))
    assert r.status == base.status == "optimal"
    assert r.objective == pytest.approx(base.objective, abs=1e-6)
    route = (r.algorithm_route or "").split(":")[0]
    assert route == (base.algorithm_route or "").split(":")[0]


def test_tuning_with_a_non_heuristic_field_is_still_explicit(monkeypatch):
    seen = []
    real = S._native_kernel_bypass_reasons

    def spy(*a, **kw):
        out = real(*a, **kw)
        seen.append(list(out))
        return out

    monkeypatch.setattr(S, "_native_kernel_bypass_reasons", spy)
    _small_minlp().solve(time_limit=20, tuning=SolverTuning(root_fixpoint=False))
    assert seen and all("tuning" in r for r in seen)
    seen.clear()
    _small_minlp().solve(time_limit=20, tuning=SolverTuning(heur_lp_dive="off"))
    assert seen and all("tuning" not in r for r in seen)


def test_tuning_scope_does_not_leak():
    before = st.current()
    _small_minlp().solve(time_limit=20, tuning=SolverTuning(heur_lp_dive="off"))
    assert st.current() == before
