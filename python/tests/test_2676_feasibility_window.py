"""#2676: the LP dive's window on a feasibility problem (``performance-plan.md`` section 203).

A model with a constant objective is solved by its first verified point, so the dive beside
the heuristics-first phase may run to ``_LP_DIVE_FEASIBILITY_END`` of the limit instead of
``_LP_DIVE_CONCURRENT_END``. Every other model keeps the old window.
"""

from __future__ import annotations

import time

import pytest
from discopt import Model
from discopt import solver as S

FLAG = "DISCOPT_LP_DIVE_FEASIBILITY_WINDOW"


def _model(constant: bool) -> Model:
    m = Model("feasibility_window_2676")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    m.subject_to(x * x == y)
    if constant:
        m.minimize(0.0)
    else:
        m.minimize((x - 2.2) ** 2)
    return m


class _Started(Exception):
    pass


def _window(monkeypatch, model: Model, limit: float) -> float:
    """The dive's end, in seconds from the solve's start, that the gate asks for."""
    seen = []

    def dive(_model, budget):
        seen.append(time.perf_counter() + budget)
        raise _Started

    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    monkeypatch.setenv("DISCOPT_LP_DIVE_PROCESS", "0")
    monkeypatch.setattr(S, "_ConcurrentLpDive", dive)
    t0 = time.perf_counter()
    with pytest.raises(_Started):
        S._start_concurrent_lp_dive(model, limit, t0)
    assert len(seen) == 1
    return seen[0] - t0


@pytest.mark.parametrize(
    "constant, flag, share",
    [
        (True, None, S._LP_DIVE_FEASIBILITY_END),
        (True, "0", S._LP_DIVE_CONCURRENT_END),
        (False, None, S._LP_DIVE_CONCURRENT_END),
        (False, "1", S._LP_DIVE_CONCURRENT_END),
    ],
)
def test_only_a_constant_objective_gets_the_wider_window(monkeypatch, constant, flag, share):
    if flag is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, flag)
    assert _window(monkeypatch, _model(constant), 30.0) == pytest.approx(share * 30.0, abs=0.2)


def test_the_window_ends_before_the_limit_with_the_process_grace():
    """A dive process killed at the end of its grace still leaves a 30 s solve time to
    verify and return."""
    assert S._LP_DIVE_CONCURRENT_END < S._LP_DIVE_FEASIBILITY_END < 1.0
    assert S._LP_DIVE_FEASIBILITY_END * 30.0 + S._LP_DIVE_PROCESS_GRACE_S < 30.0


def test_the_flag_refuses_an_unrecognized_value(monkeypatch):
    monkeypatch.setenv(FLAG, "maybe")
    with pytest.raises(ValueError, match="not recognized"):
        S._start_concurrent_lp_dive(_model(True), 30.0, time.perf_counter())
