"""The heuristics-first phase's shared start in a worker process (#2492).

``DISCOPT_HEUR_START_WORKER`` (default ON) solves the phase's NLP-relaxation start in a child
process (``discopt._heur_worker``) beside the pre-start heuristics. These tests pin
the mechanism: the child's answer matches the in-process one, the child ends when
it is killed or when the parent closes its pipe, an unpicklable model keeps the
in-process start, and an answer that arrives late replaces the midpoint for the
heuristics not yet started.
"""

from __future__ import annotations

import os
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _heur_worker as W
from discopt import heuristics as H
from discopt import solver

pytestmark = pytest.mark.unit


def _model() -> dm.Model:
    m = dm.Model("start_worker")
    x = m.continuous("x", shape=(3,), lb=-2.0, ub=3.0)
    b = m.binary("b")
    m.subject_to(x[0] * x[1] + dm.exp(x[2]) <= 2.0 + b)
    m.subject_to(x[0] + x[1] + x[2] >= 0.5)
    m.minimize((x[0] - 1.0) ** 2 + (x[1] + 0.5) ** 2 + x[2] ** 2 + b)
    return m


def _need_cores(monkeypatch):
    monkeypatch.setattr(W, "_cores", lambda: 4)


def test_child_answer_matches_in_process(monkeypatch):
    _need_cores(monkeypatch)
    m = _model()
    w = W.StartWorker.launch(m, time.time() + 60.0)
    assert w is not None
    try:
        got = w.wait(time.perf_counter() + 60.0)
        assert got is not None, w.error
        x_c, src_c = got
        x_p, src_p = H._relaxation_start(
            m, H._evaluator(m), H._backend({}), time.perf_counter() + 60.0
        )
        assert src_c == src_p == "nlp_relaxation"
        np.testing.assert_allclose(x_c, x_p, rtol=1e-6, atol=1e-6)
        assert w.info["boot_s"] >= 0.0
    finally:
        w.kill()
    assert w.proc.poll() is not None


def test_kill_ends_the_child_at_once(monkeypatch):
    _need_cores(monkeypatch)
    w = W.StartWorker.launch(_model(), time.time() + 60.0)
    assert w is not None
    t = time.perf_counter()
    w.kill()
    assert w.proc.poll() is not None and time.perf_counter() - t < 5.0


def test_closed_pipe_ends_the_child(monkeypatch):
    """The watchdog: a parent that closes stdin (or dies) leaves no orphan."""
    import pickle
    import struct
    import subprocess
    import sys

    proc = subprocess.Popen(
        [sys.executable, "-m", "discopt._heur_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=W._package_root(),
    )
    assert proc.stdin is not None
    blob = pickle.dumps({"model": _model(), "tuning": None, "wall_deadline": time.time() + 60})
    proc.stdin.write(struct.pack("<Q", len(blob)) + blob)
    proc.stdin.flush()
    proc.stdin.close()
    assert proc.wait(timeout=30.0) in (0, 3)


def test_unpicklable_model_keeps_the_in_process_start(monkeypatch, caplog):
    _need_cores(monkeypatch)
    m = _model()
    m._unpicklable = lambda: None  # a lambda does not pickle
    with caplog.at_level("INFO", logger="discopt.solver"):
        assert W.StartWorker.launch(m, time.time() + 60.0) is None
    assert "does not pickle" in caplog.text


def test_too_few_cores_declines(monkeypatch):
    monkeypatch.setattr(W, "_cores", lambda: 2)
    assert W.StartWorker.launch(_model(), time.time() + 60.0) is None


def test_launch_gate(monkeypatch):
    _need_cores(monkeypatch)
    monkeypatch.setenv("DISCOPT_HEUR_START_WORKER", "0")
    pre = [("locks", 0.4)]
    m = _model()
    t0 = time.perf_counter()
    assert solver._heur_start_worker_launch(m, 9.0, t0, None, pre, None) is None  # opt-out
    monkeypatch.delenv("DISCOPT_HEUR_START_WORKER")  # default ON
    # nothing to overlap
    assert solver._heur_start_worker_launch(m, 9.0, t0, None, [], None) is None
    assert solver._heur_start_worker_launch(m, 9.0, t0, lambda *a: None, pre, None) is None
    w = solver._heur_start_worker_launch(m, 9.0, t0, None, pre, None)
    assert w is not None
    w.kill()


def test_late_answer_replaces_the_midpoint_once():
    mid = np.zeros(3)
    box = []

    def late():
        return box[0] if box else None

    ctx = solver._HeurFirstPass(start=mid, src="midpoint", uc_lp_tried=False, late=late)
    assert ctx.src == "midpoint" and ctx.start is mid  # not arrived yet
    box.append((np.ones(3), "nlp_relaxation"))
    assert ctx.src == "nlp_relaxation"
    np.testing.assert_array_equal(ctx.start, np.ones(3))
    box[0] = (np.full(3, 2.0), "nlp_relaxation")
    np.testing.assert_array_equal(ctx.start, np.ones(3))  # upgraded once, then fixed


def test_converged_answer_replaces_an_iterate():
    ctx = solver._HeurFirstPass(
        start=np.zeros(2),
        src="nlp_relaxation_iterate",
        uc_lp_tried=False,
        late=lambda: (np.ones(2), "nlp_relaxation"),
    )
    assert ctx.src == "nlp_relaxation"
    np.testing.assert_array_equal(ctx.start, np.ones(2))


def test_no_upgrade_unless_strictly_better():
    """waterno2_24 (section 186): the in-process iterate is kept over the worker's
    own iterate, and nothing replaces a converged start or takes the midpoint."""
    for cur, got in [
        ("nlp_relaxation_iterate", "nlp_relaxation_iterate"),
        ("nlp_relaxation_iterate", "midpoint"),
        ("midpoint", "midpoint"),
        ("nlp_relaxation", "nlp_relaxation"),
    ]:
        asked = []

        def late(got=got):
            asked.append(1)
            return (np.ones(2), got)

        ctx = solver._HeurFirstPass(start=np.zeros(2), src=cur, uc_lp_tried=False, late=late)
        assert ctx.src == cur
        np.testing.assert_array_equal(ctx.start, np.zeros(2))
        assert len(asked) <= 1  # asked at most once


def test_no_late_without_a_worker():
    ctx = solver._HeurFirstPass(start=np.zeros(2), src="nlp_relaxation", uc_lp_tried=True)
    assert ctx.src == "nlp_relaxation" and ctx.uc_lp_tried


def test_phase_runs_and_reaps_the_worker(monkeypatch):
    """The phase itself, with the flag on: the worker starts, the phase uses its
    answer (or the midpoint), and the child is killed when the phase ends."""
    _need_cores(monkeypatch)
    monkeypatch.setenv("DISCOPT_HEUR_START_WORKER", "1")
    # The worker overlaps the pre-start heuristics; keep one that cannot end the
    # phase before the start (a locks point would return first).
    monkeypatch.setattr(
        solver,
        "_heur_first_after_pre",
        _spy_after_pre(solver._heur_first_after_pre),
    )
    killed: list = []
    orig_kill = W.StartWorker.kill

    def kill(self):
        orig_kill(self)
        killed.append(self.proc.poll())

    monkeypatch.setattr(W.StartWorker, "kill", kill)
    solver.HEUR_START_WORKER_STATS.clear()
    m = _model()
    t0 = time.perf_counter()
    out = solver._heur_first_scoped(m, 10.0, t0, t0 + 10.0, convex_checked=True)
    st = dict(solver.HEUR_START_WORKER_STATS)
    assert st.get("started") == 1, st
    assert any(k.startswith(("at_start", "in_process")) for k in st)
    assert len(killed) == 1 and killed[0] is not None  # reaped
    if out is not None:
        from discopt.validation.feasibility import verify_point

        assert verify_point(m, out[0]).ok


def _spy_after_pre(fn):
    def run(*a, **k):
        a = list(a)
        a[9] = []  # no pre-start heuristic runs; the start is next
        return fn(*a, **k)

    return run


_NL = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


@pytest.mark.parametrize("name", ["ex1225", "chance"])
def test_from_nl_model_answers_in_the_child(monkeypatch, name):
    """A pickled ``from_nl`` model carries a ``_DetachedNlRepr`` in place of its Rust
    repr; the child's start must still run on it (the panel gains on deb8 and
    nuclear14a were ``.nl`` models). Guards against it decaying into an error."""
    _need_cores(monkeypatch)
    m = dm.from_nl(os.path.join(_NL, f"{name}.nl"))
    w = W.StartWorker.launch(m, time.time() + 60.0)
    assert w is not None
    try:
        got = w.wait(time.perf_counter() + 60.0)
        assert got is not None, (w.error, w.info)
        assert w.error is None
        assert got[1] in ("nlp_relaxation", "nlp_relaxation_iterate", "midpoint")
        assert got[0].shape == H._clipped_midpoint(m).shape
    finally:
        w.kill()


def test_child_error_is_a_reply_not_a_traceback(monkeypatch, caplog):
    """A child that raises answers with the error; the parent logs one line."""
    _need_cores(monkeypatch)
    with caplog.at_level("WARNING", logger="discopt.solver"):
        w = W.StartWorker.launch("not a model", time.time() + 60.0)
        assert w is not None
        try:
            assert w.wait(time.perf_counter() + 60.0) is None
            w.done.wait(60.0)
        finally:
            w.kill()
    assert w.error is not None and w.error.startswith("the child raised")
    assert "error" in w.info
    assert "the child raised" in caplog.text


def test_child_runs_single_threaded(monkeypatch):
    _need_cores(monkeypatch)
    seen = {}
    real = W.subprocess.Popen

    def spy(*a, **k):
        seen.update(k.get("env") or {})
        return real(*a, **k)

    monkeypatch.setattr(W.subprocess, "Popen", spy)
    w = W.StartWorker.launch(_model(), time.time() + 60.0)
    assert w is not None
    w.kill()
    assert seen.get("RAYON_NUM_THREADS") == "1"
