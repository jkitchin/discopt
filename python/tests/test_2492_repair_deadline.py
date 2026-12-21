"""The published incumbent's repair (#1537 E) honours the solve's deadline (#2492).

The repair runs after the solve, and before this change nothing bounded it: on
MINLPLib ``waterno2_12`` its 8 sparse least-squares Newton iterations took 8.6 s
and a ``Model.solve(time_limit=30)`` returned at 39.2 s (``waterno2_09``: 6.0 s,
36.4 s). Now no iteration starts at or after the deadline and the bound-snap
candidate is skipped once it has passed. The best iterate found by then is kept;
with none, the repair declines with reason ``"deadline"`` and the solver's point
is published unrepaired, as for every other decline.
"""

from __future__ import annotations

import time

import discopt.validation.feasibility as F
import numpy as np
from discopt._tape_nlp_evaluator import make_evaluator
from test_1537e_incumbent_repair import _BAD, _minimax


def test_a_passed_deadline_declines_without_a_newton_step(monkeypatch):
    solves = {"n": 0}
    orig = F._min_norm_lstsq

    def counted(a, b):
        solves["n"] += 1
        return orig(a, b)

    monkeypatch.setattr(F, "_min_norm_lstsq", counted)
    m = _minimax(1.0)
    rep = F.repair_point(m, _BAD, evaluator=make_evaluator(m), deadline=time.perf_counter())
    assert rep.x is None
    assert rep.reason == "deadline"
    assert rep.excess_before > 0.0
    assert rep.iterations == 0
    assert solves["n"] == 0


def test_no_deadline_and_a_far_deadline_repair_identically():
    m = _minimax(1.0)
    free = F.repair_point(m, _BAD, evaluator=make_evaluator(m))
    m2 = _minimax(1.0)
    far = F.repair_point(
        m2, _BAD, evaluator=make_evaluator(m2), deadline=time.perf_counter() + 3600.0
    )
    assert free.x is not None and far.x is not None, (free.reason, far.reason)
    assert np.array_equal(free.x, far.x)
    assert free.iterations == far.iterations


def test_the_loop_stops_at_the_deadline_and_keeps_its_best_iterate(monkeypatch):
    # The clock passes the deadline after the first least-squares step: exactly
    # one iteration runs, and the second (bound-snap) candidate is not tried.
    steps = {"n": 0}
    orig = F._min_norm_lstsq
    clock = {"t": 0.0}

    def stepping(a, b):
        steps["n"] += 1
        clock["t"] = 10.0
        return orig(a, b)

    monkeypatch.setattr(F, "_min_norm_lstsq", stepping)
    monkeypatch.setattr(F, "_past", lambda d: d is not None and clock["t"] >= d)
    m = _minimax(1.0)
    rep = F.repair_point(m, _BAD, evaluator=make_evaluator(m), deadline=5.0)
    assert steps["n"] == 1
    assert rep.iterations == 1
    # One Newton step already repairs this point; it is kept, not thrown away.
    assert rep.x is not None, rep.reason
    assert rep.excess_after < rep.excess_before
    check = F.verify_point(_minimax(1.0), rep.x, with_objective=True)
    assert check.ok, check.reason


def test_past_reads_the_clock():
    assert not F._past(None)
    assert F._past(time.perf_counter())
    assert not F._past(time.perf_counter() + 3600.0)


def test_model_solve_gives_the_repair_its_deadline(monkeypatch):
    seen: list = []
    orig = F.repair_point

    def spy(*a, **k):
        seen.append((time.perf_counter(), k.get("deadline")))
        return orig(*a, **k)

    monkeypatch.setattr(F, "repair_point", spy)
    m = _minimax(1.0)
    t0 = time.perf_counter()
    m.solve(time_limit=20.0)
    t1 = time.perf_counter()
    assert seen, "the solve never reached the incumbent repair"
    from discopt.modeling.core import last_solve_kept_back_seconds

    kept = last_solve_kept_back_seconds()
    assert 0.0 <= kept < 1.0
    for _, deadline in seen:
        assert deadline is not None
        # The solve's own deadline, start + time_limit -- or, for a repair inside the
        # search, the primary's, which ends the time ``Model.solve`` keeps back for
        # the work after the search earlier (#2723).
        assert t0 + 20.0 - kept <= deadline <= t1 + 20.0
