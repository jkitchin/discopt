"""#2387: NLP-BB's root-cut stage never runs past the caller's deadline.

The stage's budget is ``max(2, min(10, 0.2 * time_limit))`` seconds from when it
starts. ``_solve_nlp_bb`` measures time from the whole solve's ``t_start``, so a
convex-route fallback that reached it with 3 s left still granted the stage 10 s:
squfl030-150persp at ``time_limit=60`` returned after 71.7 s, stack-sampled in
``generate_root_cuts`` from 60 s to 71 s. The budget is now clipped to what is left,
and with nothing left the stage is not entered: its set-up alone (FBBT separation
bounds, the OA root LP) ran 0.7 s past the deadline on squfl030-150persp.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import pytest
from discopt import solver
from discopt.solvers import _root_cuts


def _convex_minlp():
    m = dm.Model()
    x = m.continuous("x", shape=(3,), lb=-2, ub=3)
    y = m.binary("y", shape=(2,))
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= 4 * y[0] + 1)
    m.subject_to(x[2] ** 2 <= 2 + y[1])
    m.subject_to(y[0] + y[1] <= 1)
    m.minimize(-x.sum() + y[0] + 0.5 * y[1])
    return m


def _budget_granted(monkeypatch, *, time_limit, spent):
    seen = []

    def record(*args, time_budget_s, **kwargs):
        seen.append(time_budget_s)
        raise _root_cuts.RootCutsNotApplicable("recorded")

    monkeypatch.setattr(_root_cuts, "generate_root_cuts", record)
    monkeypatch.setattr(_root_cuts, "nlpbb_root_cuts_enabled", lambda: True)
    solver._solve_nlp_bb(
        _convex_minlp(),
        time_limit,
        1e-4,
        16,
        "best_first",
        100,
        time.perf_counter() - spent,
        "pounce",
        precomputed_is_convex=True,
    )
    assert len(seen) <= 1
    return seen[0] if seen else None


def test_stage_budget_is_clipped_to_the_time_left(monkeypatch):
    budget = _budget_granted(monkeypatch, time_limit=60.0, spent=57.0)
    assert budget is not None, "the root-cut stage was not reached"
    assert 0.0 < budget <= 3.0


def test_stage_budget_is_unchanged_with_time_to_spare(monkeypatch):
    budget = _budget_granted(monkeypatch, time_limit=60.0, spent=0.0)
    assert budget == pytest.approx(10.0)  # not None: the stage was reached


def test_stage_is_not_entered_once_the_deadline_has_passed(monkeypatch):
    assert _budget_granted(monkeypatch, time_limit=10.0, spent=12.0) is None
