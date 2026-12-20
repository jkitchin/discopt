"""#2504: a ``round_and_fix`` round that reaches the deadline in its screen poses no NLP.

The poll at the top of the pump's loop gates whether a round starts. A
perturbation round that started just before the deadline then went on to pose its
NLP (on the floor wall cap), verify the result and restore the model's bounds: on
watercontamination0202 at ``time_limit=10`` one started at 9.70 s and the call
returned at 10.96 s. Now such a round stops after its screen. Round 0 keeps its
exemption (#966's policy: the first rounding always gets its solve).

No wall clock: the module's ``_now`` seam is a fake clock, and the stubbed fixing
screen is what moves it past the deadline.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import primal_heuristics as ph
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.solvers import NLPResult, SolveStatus

pytestmark = pytest.mark.unit

_DEADLINE = 5.0


def _small_minlp() -> dm.Model:
    m = dm.Model("rf_gate_2504")
    y = m.binary("y", shape=(3,))
    x = m.continuous("x", lb=0.0, ub=10.0)
    m.minimize(x + y[0] + 2 * y[1] + 3 * y[2])
    m.subject_to(x + y[0] + y[1] + y[2] >= 1.0)
    return m


def _rig(monkeypatch, *, start_clock: float, screen_jumps_to: float | None):
    """Fake clock + screen + repair; returns the call records and the backend."""
    clock = [start_clock]
    rec = {"screens": 0, "nlp": 0, "repairs": 0}

    def screen(model, int_mask, x0, tol):
        rec["screens"] += 1
        # The screen of the first perturbation round (the second screen) is where
        # the deadline passes.
        if screen_jumps_to is not None and rec["screens"] == 2:
            clock[0] = screen_jumps_to
        return False

    def repair(evaluator, x0, deadline=None):
        rec["repairs"] += 1
        return None

    def backend(evaluator, x0, options=None):
        rec["nlp"] += 1
        return NLPResult(
            status=SolveStatus.INFEASIBLE,
            x=np.asarray(x0, dtype=float),
            objective=0.0,
            multipliers=None,
            bound_multipliers_lower=None,
            bound_multipliers_upper=None,
            iterations=1,
            wall_time=0.0,
        )

    monkeypatch.setattr(ph, "_now", lambda: clock[0])
    monkeypatch.setattr(ph, "_heur_fixing_screen_enabled", lambda: True)
    monkeypatch.setattr(ph, "_refuted_by_integer_rows", screen)
    monkeypatch.setattr(ph, "_implied_box", lambda ev, deadline=None: (None,) * 4 + (False,))
    monkeypatch.setattr(ph, "_repair_to_feasible", repair)
    return rec, backend


def _run(backend, deadline, stats):
    m = _small_minlp()
    return ph.round_and_fix(
        m,
        np.array([0.4, 0.6, 0.5, 1.0]),
        backend=backend,
        evaluator=make_evaluator(m),
        deadline=deadline,
        stats=stats,
    )


def test_a_round_past_the_deadline_after_its_screen_poses_nothing(monkeypatch):
    rec, backend = _rig(monkeypatch, start_clock=0.0, screen_jumps_to=_DEADLINE + 1.0)
    stats: dict = {}
    out = _run(backend, _DEADLINE, stats)
    assert out is None
    assert rec["screens"] == 2, "the second round's screen never ran: nothing was tested"
    assert rec["nlp"] == 1, "a round whose screen reached the deadline still posed its NLP"
    assert stats.get("posed") == 1
    assert stats.get("stopped_after_screen") == 1


def test_round_zero_keeps_its_exemption(monkeypatch):
    """Entered already past the deadline, round 0 still poses its NLP (#966)."""
    rec, backend = _rig(monkeypatch, start_clock=_DEADLINE + 1.0, screen_jumps_to=None)
    stats: dict = {}
    _run(backend, _DEADLINE, stats)
    assert rec["nlp"] == 1
    assert rec["screens"] == 1
    assert "stopped_after_screen" not in stats


def test_rounds_inside_the_deadline_are_unchanged(monkeypatch):
    rec, backend = _rig(monkeypatch, start_clock=0.0, screen_jumps_to=None)
    stats: dict = {}
    _run(backend, _DEADLINE, stats)
    assert rec["nlp"] == 5 and stats.get("posed") == 5  # max_rounds
    assert "stopped_after_screen" not in stats


def test_no_deadline_is_unchanged(monkeypatch):
    rec, backend = _rig(monkeypatch, start_clock=1e9, screen_jumps_to=None)
    stats: dict = {}
    _run(backend, None, stats)
    assert rec["nlp"] == 5
    assert "stopped_after_screen" not in stats
