"""#2504: a standalone heuristic whose start used its whole ``time_limit`` does not start.

``_Run`` prepares a start by solving the NLP relaxation (``_relaxation_start``) when
the caller passes none. On watercontamination0303 at ``time_limit=10`` that solve
returned at 10.4 s; ``round_and_fix`` (whose round 0 is not deadline-gated) and
``integer_local_search`` then started anyway and each ran about 1 s more, returning
at 11.4-11.5 s with nothing found. Now the call returns ``time_limit`` once the start
is ready, without running the heuristic.

No wall clock decides these tests: the stubbed relaxation spins until the deadline
it is handed has passed, so "the start used the whole budget" holds by construction,
and the heuristic's NLP backend is replaced by a recorder that must stay unused.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
from discopt import heuristics as H


def _model() -> dm.Model:
    m = dm.Model("start_spent_2504")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.integer("y", lb=0, ub=5)
    z = m.continuous("z", lb=0.0, ub=10.0)
    m.minimize(x + 2 * y + z)
    m.subject_to(x * y >= 2.0)
    m.subject_to(z * z + x >= 1.5)
    return m


def _install(monkeypatch):
    """Stub the relaxation start to spend its whole deadline; record NLP solves."""
    rec = {"starts": 0, "nlp": 0}

    def spent_start(model, evaluator, backend, deadline):
        rec["starts"] += 1
        assert deadline is not None
        while time.perf_counter() < deadline:
            pass
        return H._clipped_midpoint(model), "nlp_relaxation"

    def recording_backend(*args, **kwargs):
        # Counted, then refused; the per-heuristic count is what the tests check.
        rec["nlp"] += 1
        raise RuntimeError("an NLP was solved after the start used the whole time_limit")

    monkeypatch.setattr(H, "_relaxation_start", spent_start)
    monkeypatch.setattr(H, "_backend", lambda options: recording_backend)
    return rec


def test_round_and_fix_does_not_start_after_its_start_used_the_budget(monkeypatch):
    rec = _install(monkeypatch)
    res = H.round_and_fix(_model(), time_limit=0.02, deterministic=True)
    assert rec["starts"] == 1, "the relaxation start was not prepared: nothing was tested"
    assert res.status == "time_limit"
    assert res.stats.get("start_spent_budget") == 1
    assert res.stats.get("start") == "nlp_relaxation"
    assert res.x is None and not res.verified
    assert rec["nlp"] == 0


def test_every_registered_heuristic_with_a_prepared_start_stops(monkeypatch):
    rec = _install(monkeypatch)
    covered = []
    statuses: dict[str, str] = {}
    for name, fn in H.available().items():
        before, nlp_before = rec["starts"], rec["nlp"]
        res = fn(_model(), time_limit=0.02, deterministic=True)
        if rec["starts"] == before:
            # Prepares no relaxation start (need_start=False); it may solve NLPs.
            continue
        assert rec["nlp"] == nlp_before, f"{name} solved an NLP after its start used the budget"
        covered.append(name)
        # A heuristic missing a required input (``rins`` without an incumbent)
        # declines, which is not starting late. Some (``subnlp``, ``linear_rounding``)
        # checked for an expired start themselves before #2504's guard, so the
        # ``start_spent_budget`` marker is asserted only where the guard is the stop.
        statuses[name] = res.status
        assert res.status in ("time_limit", "declined"), (name, res.status, res.reason)
        if name in ("round_and_fix", "integer_local_search"):
            assert res.stats.get("start_spent_budget") == 1, name
    # The probe fired: the heuristics this issue measured are among those checked.
    assert {"round_and_fix", "integer_local_search", "subnlp"} <= set(covered), covered


def test_a_given_start_is_never_refused(monkeypatch):
    """The heuristics-first phase of ``Model.solve`` passes the start; that path is
    unchanged even when the deadline has already passed."""
    rec = {"starts": 0}

    def counting_start(model, evaluator, backend, deadline):
        rec["starts"] += 1
        return H._clipped_midpoint(model), "midpoint"

    monkeypatch.setattr(H, "_relaxation_start", counting_start)
    m = _model()
    res = H.round_and_fix(m, start=np.array([2.0, 1.0, 1.0]), time_limit=0.0, deterministic=True)
    assert rec["starts"] == 0
    assert "start_spent_budget" not in res.stats
    assert res.stats.get("start") == "given"


def test_start_ready_inside_the_budget_runs_the_heuristic(monkeypatch):
    """A start that leaves time keeps the old behaviour: the heuristic runs."""
    calls = {"n": 0}

    def quick_start(model, evaluator, backend, deadline):
        calls["n"] += 1
        return H._clipped_midpoint(model), "midpoint"

    monkeypatch.setattr(H, "_relaxation_start", quick_start)
    res = H.round_and_fix(_model(), time_limit=60, deterministic=True)
    assert calls["n"] == 1
    assert "start_spent_budget" not in res.stats
    assert res.status in ("found", "not_found")
