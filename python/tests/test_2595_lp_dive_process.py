"""#2595: the LP dive beside the heuristics-first phase runs in a child process
(``DISCOPT_LP_DIVE_PROCESS``, default ON), so it does not share the GIL with the phase.

Each test that starts a child pays one Python start and one ``import discopt``."""

from __future__ import annotations

import logging
import os
import time

import discopt.solver as S
import numpy as np
import pytest
from discopt import Model

pytestmark = [
    pytest.mark.requires_highs,
    pytest.mark.skipif(os.name == "nt", reason="the process dive is not built on Windows"),
]


def _model() -> Model:
    """A small MINLP the dive solves (``x * x == y``, ``y`` integer)."""
    m = Model("lp_dive_process_2595")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    z = m.binary("z")
    w = m.continuous("w", lb=-5.0, ub=5.0)
    u = m.continuous("u", lb=-5.0, ub=5.0)
    m.subject_to(x * x == y)
    m.subject_to(x + z <= 3.0)
    m.subject_to(w - x == 0.5)
    m.subject_to(u + w + z == 1.0)
    m.minimize((x - 2.2) ** 2 + z + 0.1 * u)
    return m


def _gone(dive: S._ProcessLpDive) -> bool:
    return dive.proc.returncode is not None and not os.path.exists(dive._tmp)


def test_flag_default_and_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_DIVE_PROCESS", raising=False)
    assert S._lp_dive_process_enabled()
    for v in ("0", "off", "false", "no"):
        monkeypatch.setenv("DISCOPT_LP_DIVE_PROCESS", v)
        assert not S._lp_dive_process_enabled()


def test_gate_starts_a_process_by_default_and_a_thread_on_opt_out(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    monkeypatch.delenv("DISCOPT_LP_DIVE_PROCESS", raising=False)
    d = S._start_concurrent_lp_dive(_model(), 30.0, time.perf_counter())
    try:
        assert isinstance(d, S._ProcessLpDive)
    finally:
        d.cancel()
    assert _gone(d)
    monkeypatch.setenv("DISCOPT_LP_DIVE_PROCESS", "0")
    d2 = S._start_concurrent_lp_dive(_model(), 30.0, time.perf_counter())
    try:
        assert isinstance(d2, S._ConcurrentLpDive)
    finally:
        d2.cancel()


def test_a_model_that_does_not_pickle_dives_in_a_thread(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    monkeypatch.delenv("DISCOPT_LP_DIVE_PROCESS", raising=False)

    def refuse(self):
        raise TypeError("cannot pickle this model")

    monkeypatch.setattr(Model, "__getstate__", refuse)
    d = S._start_concurrent_lp_dive(_model(), 30.0, time.perf_counter())
    try:
        assert isinstance(d, S._ConcurrentLpDive)
    finally:
        d.cancel()


def test_a_child_that_cannot_start_dives_in_a_thread(monkeypatch):
    """``Popen`` raising ``OSError`` (no Python at ``sys.executable``, no fds left)
    falls back to the thread and leaves no temporary directory."""
    import subprocess
    import tempfile

    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    monkeypatch.delenv("DISCOPT_LP_DIVE_PROCESS", raising=False)
    made = []
    real_mkdtemp = tempfile.mkdtemp

    def mkdtemp(*a, **k):
        made.append(real_mkdtemp(*a, **k))
        return made[-1]

    def refuse(*a, **k):
        raise OSError("no python here")

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    d = S._start_concurrent_lp_dive(_model(), 30.0, time.perf_counter())
    try:
        assert isinstance(d, S._ConcurrentLpDive)
    finally:
        d.cancel()
    assert made and not any(os.path.exists(p) for p in made)


def test_a_frozen_interpreter_keeps_the_thread(monkeypatch):
    import sys

    monkeypatch.delenv("DISCOPT_LP_DIVE_PROCESS", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert not S._lp_dive_process_enabled()


def test_the_childs_point_is_verified_on_the_model_and_its_logs_come_back(caplog):
    """The child dives on its own copy; the parent re-verifies the point on the
    declared model, re-emits the child's log records, adds its outcome counts, and
    leaves no process or temporary directory behind."""
    m = _model()
    before = S.HEUR_FIRST_STATS["lp_dive:found"]
    with caplog.at_level(logging.INFO, logger="discopt"):
        d = S._ProcessLpDive(m, 20.0, *_blobs(m))
        out = d.result()
    assert out is not None and out[2] == "lp_dive"
    from discopt.validation.feasibility import verify_point

    vr = verify_point(m, out[0], with_objective=True)
    assert vr.ok and abs(vr.objective - out[1]) <= 1e-9
    assert S.HEUR_FIRST_STATS["lp_dive:found"] == before + 1
    assert any(
        "[lp_dive process]" in r.getMessage() and "found" in r.getMessage() for r in caplog.records
    ), [r.getMessage() for r in caplog.records]
    assert _gone(d)


def test_cancel_kills_the_child_at_once():
    m = _model()
    d = S._ProcessLpDive(m, 30.0, *_blobs(m))
    t = time.perf_counter()
    d.cancel()
    assert time.perf_counter() - t < 2.0
    assert _gone(d)
    assert d.result() is None  # nothing left to wait for


def test_result_stops_waiting_at_an_earlier_deadline():
    m = _model()
    d = S._ProcessLpDive(m, 30.0, *_blobs(m))
    n0 = S.LP_DIVE_STATS["stopped_early"]
    t = time.perf_counter()
    # Before the child can have imported discopt: the wait ends there and kills it.
    assert d.result(t + 0.05) is None
    assert time.perf_counter() - t < 2.0
    assert S.LP_DIVE_STATS["stopped_early"] == n0 + 1
    assert _gone(d)


def test_the_child_exits_when_the_parent_closes_its_stdin():
    """The orphan watch: a parent that dies closes the child's stdin."""
    m = _model()
    d = S._ProcessLpDive(m, 30.0, *_blobs(m))
    try:
        d.proc.stdin.close()
        d.proc.wait(timeout=20.0)
        assert d.proc.returncode == 3
    finally:
        d._cleanup()


def test_a_child_that_fails_is_reported_not_swallowed(monkeypatch, caplog):
    """A child that cannot run (here: told the parent's discopt lives elsewhere)
    ends without a result; the parent logs a WARNING with the child's stderr."""
    monkeypatch.setattr(S, "_DISCOPT_DIR", "/nonexistent/discopt")
    m = _model()
    with caplog.at_level(logging.WARNING, logger="discopt"):
        d = S._ProcessLpDive(m, 20.0, *_blobs(m))
        assert d.result() is None
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "exited without a result" in text and "imported discopt from" in text, text
    assert _gone(d)


def test_solve_takes_the_process_dives_point(monkeypatch, python_routes):
    """End to end: with the phase finding nothing, ``Model.solve`` gets its point from
    the dive process and its own bounds are untouched."""
    started = []
    real_start = S._start_concurrent_lp_dive

    def start(*a, **k):
        d = real_start(*a, **k)
        started.append(d)
        return d

    monkeypatch.setattr(S, "_start_concurrent_lp_dive", start)
    monkeypatch.setattr(S, "_heur_first_point", lambda *a, **k: None)
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    monkeypatch.delenv("DISCOPT_LP_DIVE_PROCESS", raising=False)
    m = _model()
    bounds = [(np.array(v.lb, copy=True), np.array(v.ub, copy=True)) for v in m._variables]
    r = m.solve(time_limit=20.0)
    assert len(started) == 1 and isinstance(started[0], S._ProcessLpDive)
    assert _gone(started[0])
    assert r.objective is not None
    for (lb0, ub0), v in zip(bounds, m._variables):
        np.testing.assert_array_equal(lb0, np.asarray(v.lb))
        np.testing.assert_array_equal(ub0, np.asarray(v.ub))


def _blobs(m: Model) -> tuple[bytes, bytes]:
    import pickle

    from discopt import solver_tuning

    return pickle.dumps(m), pickle.dumps(solver_tuning.current())


@pytest.mark.parametrize(
    "name",
    ["DISCOPT_LP_DIVE_PROCESS", "DISCOPT_LP_DIVE_OBBT_PRESOLVE", "DISCOPT_LP_DIVE_ASSIGNMENT_OBBT"],
)
@pytest.mark.parametrize("raw", ["O", "2", "maybe"])
def test_dive_flags_refuse_an_unrecognized_value(monkeypatch, name, raw):
    """Review on #2771: ``=O`` was read as ON. Each dive flag refuses a value it does not
    recognize, and the dive's entry points raise in the solve's own process (a raise
    inside the dive would be logged and dropped, or happen in the child)."""
    from discopt._lp_dive import check_dive_flags, strict_flag

    for ok, want in (("1", True), ("on", True), ("0", False), ("No", False)):
        monkeypatch.setenv(name, ok)
        assert strict_flag(name) is want
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match="not recognized"):
        check_dive_flags()
    monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    with pytest.raises(ValueError, match="not recognized"):
        S._start_concurrent_lp_dive(_model(), 30.0, time.perf_counter())
    with pytest.raises(ValueError, match="not recognized"):
        S._lp_dive_point(_model(), 30.0, time.perf_counter())


def test_a_from_nl_model_dives_in_the_child():
    """Review on #2771: a ``from_nl`` model pickles with its parse detached
    (``_DetachedNlRepr``, which refuses any use). The child must dive on it without
    touching the parse: a regression there would only log a WARNING and find nothing."""
    import pickle
    from pathlib import Path

    from discopt.modeling import from_nl
    from discopt.modeling.core import _DetachedNlRepr
    from discopt.validation.feasibility import verify_point

    m = from_nl(str(Path(__file__).parent / "data" / "minlplib_nl" / "ex1221.nl"))
    blob, tuning = _blobs(m)
    assert isinstance(pickle.loads(blob)._nl_repr, _DetachedNlRepr)
    d = S._ProcessLpDive(m, 20.0, blob, tuning)
    out = d.result()
    assert out is not None and out[2] == "lp_dive"
    vr = verify_point(m, out[0], with_objective=True)
    assert vr.ok and abs(vr.objective - out[1]) <= 1e-9
    assert _gone(d)
