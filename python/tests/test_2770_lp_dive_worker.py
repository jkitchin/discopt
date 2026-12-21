"""The concurrent LP dive in a worker process (#2770).

``DISCOPT_LP_DIVE_WORKER`` runs the LP dive that starts with the heuristics-first
phase in a child process (``discopt._heur_worker``) instead of a thread of the
solve's process, so the phase's Python-callback NLPs no longer share a GIL with it.
These tests pin the mechanism: the gate picks the process or the thread, the
child's point is the in-process dive's and is verified on the declared model, a
``from_nl`` model's dive runs in the child without its Rust repr, a dive that finds
nothing answers without an error, and ``cancel`` / an early wait deadline end the
child.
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
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.unit

_NL = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


def _model() -> dm.Model:
    m = dm.Model("dive_worker")
    x = m.continuous("x", shape=(3,), lb=-2.0, ub=3.0)
    b = m.binary("b", shape=(2,))
    m.subject_to(x[0] * x[1] + dm.exp(x[2]) <= 2.0 + b[0])
    m.subject_to(x[0] + x[1] + x[2] >= 0.5 + b[1])
    m.minimize((x[0] - 1.0) ** 2 + (x[1] + 0.5) ** 2 + x[2] ** 2 - b[0] - b[1])
    return m


def _infeasible() -> dm.Model:
    """Integer-infeasible: no assignment of ``b`` satisfies both rows."""
    m = dm.Model("dive_worker_infeasible")
    x = m.continuous("x", lb=0.0, ub=1.0)
    b = m.binary("b")
    m.subject_to(x * x + b >= 1.5)
    m.subject_to(x + b <= 0.5)
    m.minimize(x + b)
    return m


def _need_cores(monkeypatch):
    monkeypatch.setattr(W, "_cores", lambda: 4)


def test_gate_picks_process_or_thread(monkeypatch):
    _need_cores(monkeypatch)
    m = _model()
    monkeypatch.setenv("DISCOPT_LP_DIVE_WORKER", "0")
    d = solver._start_concurrent_lp_dive(m, 30.0, time.perf_counter())
    assert isinstance(d, solver._ConcurrentLpDive)
    d.cancel()
    monkeypatch.setenv("DISCOPT_LP_DIVE_WORKER", "1")
    d = solver._start_concurrent_lp_dive(m, 30.0, time.perf_counter())
    assert isinstance(d, solver._ProcessLpDive)
    d.cancel()
    assert d.worker.proc.poll() is not None
    # Where no child can start, the thread is the fallback.
    monkeypatch.setattr(W, "_cores", lambda: 2)
    d = solver._start_concurrent_lp_dive(m, 30.0, time.perf_counter())
    assert isinstance(d, solver._ConcurrentLpDive)
    d.cancel()


def test_child_point_matches_in_process_and_is_verified(monkeypatch):
    _need_cores(monkeypatch)
    m = _model()
    d = solver._ProcessLpDive.launch(m, 20.0)
    assert d is not None
    out = d.result()
    assert out is not None, (d.worker.error, d.worker.info)
    x, obj, name = out
    assert name == "lp_dive"
    vr = verify_point(m, x, with_objective=True)
    assert vr.ok and vr.objective == pytest.approx(obj)
    r = H.lp_dive(m, time_limit=20.0, deterministic=True)
    assert r.status == "found"
    assert obj == pytest.approx(float(r.objective), rel=1e-6, abs=1e-6)
    assert d.worker.proc.poll() is not None  # reaped once answered


def test_nothing_found_is_not_an_error(monkeypatch):
    _need_cores(monkeypatch)
    d = solver._ProcessLpDive.launch(_infeasible(), 20.0)
    assert d is not None
    assert d.result() is None
    assert d.worker.done.is_set() and d.worker.error is None, d.worker.info


@pytest.mark.parametrize("name", ["nvs03", "ex1225"])
def test_from_nl_model_dives_in_the_child(monkeypatch, name):
    """A pickled ``from_nl`` model carries a ``_DetachedNlRepr``; the dive must still
    run on it, not decay into a child error."""
    _need_cores(monkeypatch)
    m = dm.from_nl(os.path.join(_NL, f"{name}.nl"))
    d = solver._ProcessLpDive.launch(m, 20.0)
    assert d is not None
    out = d.result()
    assert d.worker.error is None, d.worker.info
    assert "status" in d.worker.info
    if out is not None:
        assert verify_point(m, out[0]).ok
        assert np.asarray(out[0]).shape == H._clipped_midpoint(m).shape


def test_early_wait_deadline_cancels_the_child(monkeypatch):
    _need_cores(monkeypatch)
    solver.LP_DIVE_STATS.clear()
    d = solver._ProcessLpDive.launch(_model(), 60.0)
    assert d is not None
    # Before the child can even boot: the solve stops waiting and kills it.
    assert d.result(time.perf_counter()) is None
    assert d.worker.proc.poll() is not None
    assert solver.LP_DIVE_STATS["stopped_early"] == 1


def test_unpicklable_model_falls_back_to_the_thread(monkeypatch):
    _need_cores(monkeypatch)
    monkeypatch.setenv("DISCOPT_LP_DIVE_WORKER", "1")
    m = _model()
    m._unpicklable = lambda: None  # a lambda does not pickle
    d = solver._start_concurrent_lp_dive(m, 30.0, time.perf_counter())
    assert isinstance(d, solver._ConcurrentLpDive)
    d.cancel()
