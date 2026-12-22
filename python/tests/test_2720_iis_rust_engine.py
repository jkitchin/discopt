"""#2720: the Rust IIS engine's wall time.

* A portfolio member told to stop abandons the Rust solve in flight instead of
  finishing it (``_iis_backend._CutWorker``).
* A MILP whose root LP is infeasible is settled there: the root node reuses the root
  LP's basis and the HiGHS-design search does not solve the same LP again.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time

import discopt._iis_backend as backend
import pytest


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setattr(backend, "_cut_worker", None)
    return backend.arm_cut()


def test_a_cut_abandons_the_solve_in_flight(armed):
    release = threading.Event()
    threading.Timer(0.2, armed).start()
    t = time.perf_counter()
    try:
        # Stands for a solve that would run for a minute.
        assert backend.interruptible(lambda: release.wait(60), "cut") == "cut"
        assert time.perf_counter() - t < 10.0
        assert backend.was_cut()
        # Nothing is solved after a cut: the abandoned solve still holds the model.
        assert backend.interruptible(lambda: pytest.fail("ran after the cut"), "cut") == "cut"
    finally:
        release.set()


def test_an_armed_process_returns_and_raises_as_the_solve_does(armed):
    assert backend.interruptible(lambda: 7, "cut") == 7
    with pytest.raises(ValueError, match="boom"):
        backend.interruptible(lambda: (_ for _ in ()).throw(ValueError("boom")), "cut")
    assert not backend.was_cut()


def test_an_unarmed_process_solves_on_the_calling_thread(monkeypatch):
    monkeypatch.setattr(backend, "_cut_worker", None)
    assert backend.interruptible(threading.get_ident, "cut") == threading.get_ident()
    assert not backend.was_cut()


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="needs SIGUSR1")
def test_sigusr1_reaches_a_member_inside_a_long_solve():
    """The member's own wiring (``_arm_cut_signal``), on a real signal, in a process of
    its own (arming replaces ``time.perf_counter``)."""
    code = r"""
import os, signal, threading, time
from discopt import _iis_milp, _iis_backend
t0 = time.time()
_iis_milp._arm_cut_signal(t0 + 100.0)
threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGUSR1)).start()
out = _iis_backend.interruptible(lambda: time.sleep(60), "cut")
print(out, time.time() - t0 < 10.0, time.perf_counter() > 0, flush=True)
os._exit(0)
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=50, check=True
    )
    assert out.stdout.split() == ["cut", "True", "True"]


def test_an_infeasible_root_lp_is_not_solved_again():
    """Three pairwise conflicts and ``x1 + x2 + x3 + x4 >= 2.6``: each row alone is
    satisfiable and propagation fixes nothing, but the LP (at most 2.5) is empty."""
    code = r"""
import json, time, numpy as np, scipy.sparse as sp
from discopt import _rust
from discopt._iis_backend import make_backend
A = sp.csc_matrix(np.array([[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 1]], float))
lo, hi = np.array([-1e20, -1e20, -1e20, 2.6]), np.array([1.0, 1.0, 1.0, 1e20])
lb, ub, isint = np.zeros(4), np.ones(4), np.array([False, False, False, True])
b = make_backend("rust", A, lo, hi, lb, ub, isint)
st = b.run("off", time.perf_counter() + 30)
print(json.dumps([st, _rust.profile_counters_py()]))
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(DISCOPT_PROFILE="1", DISCOPT_PROFILE_QUIET="1")
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    status, ctr = json.loads(out.stdout.strip().splitlines()[-1])
    assert status == "infeasible"
    assert ctr["HighsRouteRootInfeasible"] == 1
    assert ctr["HighsMipSearchRuns"] == 0
