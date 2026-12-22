"""#2770: the process LP dive (#2595) runs on the heuristics-first start worker's
launcher, pipe protocol and watchdog (``discopt._heur_worker``, job kind
``"lp_dive"``), not on a second ``Popen`` path of its own.

``test_2595_lp_dive_process.py`` pins the dive's behaviour and passes unchanged on
this transport; these tests cover what it does not: the transport itself, a dive
that raises inside the child, a child that misses its grace, and a job cut short.
"""

from __future__ import annotations

import logging
import os
import pickle
import struct
import subprocess
import sys
import time

import discopt.solver as S
import pytest
from discopt import Model, solver_tuning
from discopt import _heur_worker as W

pytestmark = [
    pytest.mark.unit,
    pytest.mark.requires_highs,
    pytest.mark.skipif(os.name == "nt", reason="the process dive is not built on Windows"),
]


def _model() -> Model:
    m = Model("lp_dive_worker_2770")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    z = m.binary("z")
    m.subject_to(x * x == y)
    m.subject_to(x + z <= 3.0)
    m.minimize((x - 2.2) ** 2 + z)
    return m


def _tuning() -> bytes:
    return pickle.dumps(solver_tuning.current())


def test_the_process_dive_runs_on_the_shared_worker():
    m = _model()
    d = S._ProcessLpDive(m, 20.0, pickle.dumps(m), _tuning())
    try:
        assert isinstance(d.worker, W.LpDiveWorker)
        assert d.proc is d.worker.proc
        out = d.result()
        assert out is not None and out[2] == "lp_dive"
        assert d.worker.reply is not None and d.worker.reply[0] == "ok"
    finally:
        d.cancel()
    assert d.proc.returncode is not None and not os.path.exists(d._tmp)


def test_a_dive_that_raises_in_the_child_is_a_reply_and_a_warning(caplog):
    """The model blob unpickles to a string, so ``_lp_dive_scoped`` raises in the
    child: the reply carries the traceback and the parent logs it at WARNING."""
    m = _model()
    with caplog.at_level(logging.WARNING, logger="discopt"):
        d = S._ProcessLpDive(m, 20.0, pickle.dumps("not a model"), _tuning())
        assert d.result() is None
    assert d.worker.reply is not None and d.worker.reply[0] == "error"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "the dive process raised" in text and "AttributeError" in text, text
    assert d.proc.returncode is not None and not os.path.exists(d._tmp)


def test_a_child_past_its_grace_is_killed(monkeypatch, caplog):
    """A child that has not answered by its deadline plus the grace is killed and
    reported; the solve does not wait for it."""
    monkeypatch.setattr(S, "_LP_DIVE_PROCESS_GRACE_S", 0.0)
    m = _model()
    with caplog.at_level(logging.WARNING, logger="discopt"):
        # A 0.05 s budget ends long before the child has imported discopt.
        d = S._ProcessLpDive(m, 0.05, pickle.dumps(m), _tuning())
        t = time.perf_counter()
        assert d.result() is None
    assert time.perf_counter() - t < 6.0
    assert "past its deadline and was killed" in caplog.text
    assert d.proc.returncode is not None and not os.path.exists(d._tmp)


def test_a_job_cut_short_exits_the_child_with_code_3():
    """The parent closing stdin before the job is whole (it was killed, or died
    while writing) ends the child as the watchdog does, not with a traceback."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "discopt._heur_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=W._package_root(),
    )
    assert proc.stdin is not None
    proc.stdin.write(struct.pack("<Q", 1000) + b"partial")
    proc.stdin.close()
    assert proc.wait(timeout=30.0) == 3
    assert proc.stderr is not None and b"Traceback" not in proc.stderr.read()
