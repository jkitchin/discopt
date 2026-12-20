"""#2492: the interpreter's switch interval while a concurrent LP dive runs.

The heuristics-first phase's NLPs call back into Python on every evaluation, so
beside the dive's thread each callback waited up to CPython's 5 ms switch interval
for the GIL (the convoy effect): on deb8 the phase's start NLP took 2.9 s alone and
8.3-8.8 s beside the dive (``performance-plan.md`` section 183).
``DISCOPT_LP_DIVE_GIL_HANDOFF`` shortens the interval for the dive thread's life.
"""

from __future__ import annotations

import sys
import threading

import discopt.modeling as dm
import discopt.solver as S
import pytest


@pytest.fixture(autouse=True)
def _clean_state():
    before = sys.getswitchinterval()
    assert S._GIL_HANDOFF_STATE == [0, None, None]
    yield
    sys.setswitchinterval(before)
    S._GIL_HANDOFF_STATE[:] = [0, None, None]


def _model():
    m = dm.Model("dive_gil")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x + y >= 1.0)
    m.minimize(x * x + y)
    return m


def _blocking_dive(monkeypatch, raise_exc: bool = False):
    """Patch the dive body to block until released; returns (entered, release)."""
    entered, release = threading.Event(), threading.Event()

    def fake(model, budget, deadline, stop=None, threads=4, **kw):
        entered.set()
        release.wait(10.0)
        if raise_exc:
            raise RuntimeError("dive failed")
        return None

    monkeypatch.setattr(S, "_lp_dive_scoped", fake)
    return entered, release


def test_flag_default_and_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_DIVE_GIL_HANDOFF", raising=False)
    assert S._lp_dive_gil_handoff_enabled() is True  # graduated on its section 5 panel
    for v in ("1", "on", "true"):
        monkeypatch.setenv("DISCOPT_LP_DIVE_GIL_HANDOFF", v)
        assert S._lp_dive_gil_handoff_enabled() is True
    for v in ("0", "off", "false", "no"):
        monkeypatch.setenv("DISCOPT_LP_DIVE_GIL_HANDOFF", v)
        assert S._lp_dive_gil_handoff_enabled() is False


def test_interval_is_short_while_the_dive_runs_and_restored_after(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_DIVE_GIL_HANDOFF", "1")
    sys.setswitchinterval(0.005)
    entered, release = _blocking_dive(monkeypatch)
    d = S._ConcurrentLpDive(_model(), 5.0)
    assert entered.wait(10.0)
    assert sys.getswitchinterval() == pytest.approx(S._LP_DIVE_SWITCH_INTERVAL_S)
    release.set()
    d.thread.join(10.0)
    assert not d.thread.is_alive()
    assert sys.getswitchinterval() == pytest.approx(0.005)
    assert S._GIL_HANDOFF_STATE == [0, None, None]


def test_a_cancelled_dive_keeps_the_interval_until_its_thread_ends(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_DIVE_GIL_HANDOFF", "1")
    sys.setswitchinterval(0.005)
    entered, release = _blocking_dive(monkeypatch)
    d = S._ConcurrentLpDive(_model(), 5.0)
    assert entered.wait(10.0)
    d.cancel()  # does not wait: the thread is still in its last call
    assert sys.getswitchinterval() == pytest.approx(S._LP_DIVE_SWITCH_INTERVAL_S)
    release.set()
    d.thread.join(10.0)
    assert sys.getswitchinterval() == pytest.approx(0.005)


def test_a_dive_that_raises_still_restores(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_DIVE_GIL_HANDOFF", "1")
    sys.setswitchinterval(0.005)
    seen: list = []
    monkeypatch.setattr(threading, "excepthook", lambda a: seen.append(a.exc_type))
    entered, release = _blocking_dive(monkeypatch, raise_exc=True)
    d = S._ConcurrentLpDive(_model(), 5.0)
    assert entered.wait(10.0)
    release.set()
    d.thread.join(10.0)
    assert seen == [RuntimeError]
    assert sys.getswitchinterval() == pytest.approx(0.005)
    assert S._GIL_HANDOFF_STATE == [0, None, None]


def test_opt_out_leaves_the_interval_alone(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_DIVE_GIL_HANDOFF", "0")
    sys.setswitchinterval(0.005)
    entered, release = _blocking_dive(monkeypatch)
    d = S._ConcurrentLpDive(_model(), 5.0)
    assert entered.wait(10.0)
    assert sys.getswitchinterval() == pytest.approx(0.005)
    release.set()
    d.thread.join(10.0)
    assert sys.getswitchinterval() == pytest.approx(0.005)
    assert S._GIL_HANDOFF_STATE == [0, None, None]


def test_overlapping_dives_restore_once_when_the_last_ends():
    sys.setswitchinterval(0.005)
    S._gil_handoff_acquire()
    S._gil_handoff_acquire()
    assert sys.getswitchinterval() == pytest.approx(S._LP_DIVE_SWITCH_INTERVAL_S)
    S._gil_handoff_release()
    assert sys.getswitchinterval() == pytest.approx(S._LP_DIVE_SWITCH_INTERVAL_S)
    S._gil_handoff_release()
    assert sys.getswitchinterval() == pytest.approx(0.005)
    assert S._GIL_HANDOFF_STATE == [0, None, None]


def test_an_interval_set_by_someone_else_meanwhile_stands():
    sys.setswitchinterval(0.005)
    S._gil_handoff_acquire()
    sys.setswitchinterval(0.002)  # the host program's own choice, mid-dive
    S._gil_handoff_release()
    assert sys.getswitchinterval() == pytest.approx(0.002)
    assert S._GIL_HANDOFF_STATE == [0, None, None]
