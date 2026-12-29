"""#2720: the Rust IIS engine's wall time.

* A portfolio member told to stop abandons the Rust solve in flight instead of
  finishing it (``_iis_backend._CutWorker``).
* A MILP whose root LP is infeasible is settled there: the root node reuses the root
  LP's basis and the HiGHS-design search does not solve the same LP again.
* A probe near the last feasible ones is decided by completing one of their points
  (``RustBackend._complete``) instead of a search.
* A model with no objective skips the root pump and repair dive, one with no integer
  column the pre-root heuristics and cuts; a proof-only probe stops once its tree cannot
  prove infeasibility; a returned point is snapped onto the integers it is a rounding
  error away from.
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
import numpy as np
import pytest
import scipy.sparse as sp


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


def _mixed_backend():
    """``x0, x1`` integer in [0, 3], ``y`` continuous in [0, 10]; rows ``x0 + y >= 4.5``,
    ``x1 - y >= -2.5`` and ``x0 + x1 + y <= 8``."""
    A = sp.csc_matrix(np.array([[1.0, 0, 1], [0, 1, -1], [1, 1, 1]]))
    lo, hi = np.array([4.5, -2.5, -np.inf]), np.array([np.inf, np.inf, 8.0])
    lb, ub = np.zeros(3), np.array([3.0, 3.0, 10.0])
    isint = np.array([True, True, False])
    b = backend.make_backend("rust", A, lo, hi, lb, ub, isint)
    b._try_s = 0.0  # an attempt is always worth it here
    return b, A, lo, hi, lb, ub, isint


def _stop():
    return time.perf_counter() + 30


def test_a_probe_is_decided_from_a_recent_probes_point():
    b, A, lo, hi, lb, ub, isint = _mixed_backend()
    relaxed = np.array([-np.inf, -2.5, -np.inf])
    b.configure(relaxed, hi, lb, ub, isint)
    assert b.run("choose", _stop()) == backend.OPTIMAL
    # A point of the relaxed set that violates the restored row, and whose integers
    # admit a completion in ``y`` alone (3 + y >= 4.5, y <= 4.5, 5 + y <= 8).
    b._points = [np.array([3.0, 2.0, 0.0])]
    b._search = lambda *a: pytest.fail("searched although a recent point completes")
    b.configure(lo, hi, lb, ub, isint)
    assert b.run("choose", _stop()) == backend.OPTIMAL
    assert (b.n_reuse_tries, b.n_reuse_hits) == (1, 1)
    x = b.point()
    assert x[:2].tolist() == [3.0, 2.0]
    ax = A @ x
    assert np.all(ax >= lo - 1e-6) and np.all(ax <= hi + 1e-6)
    assert np.all(x >= lb) and np.all(x <= ub)


def test_a_recent_point_that_does_not_complete_decides_nothing():
    b, _, lo, hi, lb, ub, isint = _mixed_backend()
    b._feas_s = 1.0
    b._points = [np.array([0.0, 0.0, 0.0])]  # 0 + y >= 4.5 and y <= 2.5: no completion
    assert b.run("choose", _stop()) == backend.OPTIMAL
    assert (b.n_reuse_tries, b.n_reuse_hits) == (1, 0)
    # An infeasible set stays infeasible, whatever points are at hand.
    b._feas_s = 1.0
    b.configure(np.array([15.0, -2.5, -np.inf]), hi, lb, ub, isint)
    assert b.run("choose", _stop()) == backend.INFEASIBLE
    assert (b.n_reuse_tries, b.n_reuse_hits) == (2, 0)


def test_the_presolve_free_probe_never_reuses_a_point():
    """It is the strict route a presolve-on claim is checked against (#1634)."""
    b, *_ = _mixed_backend()
    b._feas_s = 1.0
    b._points = [np.array([3.0, 2.0, 1.5])]
    assert b.run("off", _stop()) == backend.OPTIMAL
    assert b.n_reuse_tries == 0


def test_point_reuse_opt_out(monkeypatch):
    monkeypatch.setenv("DISCOPT_IIS_RUST_REUSE", "0")
    b, *_ = _mixed_backend()
    b._feas_s = 1.0
    b._points = [np.array([3.0, 2.0, 1.5])]
    assert b.run("choose", _stop()) == backend.OPTIMAL
    assert b.n_reuse_tries == 0
    monkeypatch.setenv("DISCOPT_IIS_RUST_REUSE", "yes")
    with pytest.raises(ValueError, match="DISCOPT_IIS_RUST_REUSE"):
        _mixed_backend()


def _solve_counted(code: str, **env_extra: str) -> tuple:
    """``code`` (which sets ``out``) in a process of its own, with the profile counters."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(DISCOPT_PROFILE="1", DISCOPT_PROFILE_QUIET="1", **env_extra)
    head = "import json, time, numpy as np, scipy.sparse as sp\nfrom discopt import _rust\n"
    tail = "\nprint(json.dumps([out, _rust.profile_counters_py()]))"
    p = subprocess.run(
        [sys.executable, "-c", head + code + tail],
        env=env,
        capture_output=True,
        text=True,
        timeout=100,
        check=True,
    )
    out, ctr = json.loads(p.stdout.strip().splitlines()[-1])
    return out, ctr


# An equality knapsack system with a planted point: the root LP is fractional.
_FEASIBILITY = r"""
from discopt.solvers.milp_handle import MilpHandle
rng = np.random.default_rng(SEED)
A = rng.integers(1, 30, (4, 24)).astype(float)
b = A @ rng.integers(0, 2, 24)
one = np.ones(24)
h = MilpHandle(COST * one, sp.csc_matrix(A), b, b, 0 * one, one, np.ones(24, bool))
r = h.solve(time_limit=60)
out = [r.status, float(np.abs(A @ r.x - b).max()) if r.status == "optimal" else None]
"""


def _root_heuristics(ctr) -> int:
    return ctr["FeasPumpRuns"] + ctr["DiveRuns"]


def test_a_model_with_no_objective_goes_straight_to_the_search():
    controls = 0
    for seed in range(3):
        code = _FEASIBILITY.replace("SEED", str(seed))
        zero, cost = code.replace("COST", "0.0"), code.replace("COST", "1.0")
        # The rule is decided before the search, and that took a third of the time of the test.
        cost = cost.replace("time_limit=60", "time_limit=60, max_nodes=1")
        out, ctr = _solve_counted(zero)
        assert out[0] == "optimal" and out[1] <= 1e-6
        assert ctr["FeasibilitySearchFirst"] == 1
        off, ctr_off = _solve_counted(zero, DISCOPT_MILP_FEASIBILITY_SEARCH_FIRST="0")
        assert off[0] == "optimal" and ctr_off["FeasibilitySearchFirst"] == 0
        assert _root_heuristics(ctr) <= _root_heuristics(ctr_off)
        controls += _root_heuristics(ctr) < _root_heuristics(ctr_off)
        _, ctr_cost = _solve_counted(cost)
        assert ctr_cost["FeasibilitySearchFirst"] == 0
    assert controls > 0, "the opt-out never ran the heuristics the rule skips"


def test_a_model_with_no_integer_column_runs_no_pre_root_heuristic():
    code = _FEASIBILITY.replace("SEED", "0").replace("COST", "1.0")
    lp, ctr = _solve_counted(code.replace("np.ones(24, bool)", "np.zeros(24, bool)"))
    assert lp[0] == "optimal"
    assert ctr["PreRootHeurRuns"] == 0
    _, ctr_mip = _solve_counted(code)
    assert ctr_mip["PreRootHeurRuns"] >= 1  # the control


# Empty by 1.5e-6 whatever the binaries are: too much for a point, too little for a proof
# (the #2142 margin), so no leaf of the tree over the binaries is ever decided.
_UNPROVABLE = r"""
from discopt.solvers.milp_handle import MilpHandle
k = 6
A = np.zeros((2, k + 2)); A[0, :2] = [1, -1]; A[1, 2:] = 2.0
lo = np.array([1 + 1.5e-6, k - 0.5]); hi = np.array([1 + 1.5e-6, k + 0.5])
lb = np.zeros(k + 2); ub = np.r_[1.0, 0.0, np.ones(k)]
isint = np.r_[False, False, np.ones(k, bool)]
h = MilpHandle(np.zeros(k + 2), sp.csc_matrix(A), lo, hi, lb, ub, isint)
r = h.solve(time_limit=30, presolve=False, stop_when_unprovable=STOP)
out = [r.status, r.nodes]
"""


def test_a_proof_only_search_stops_once_nothing_can_be_proved():
    full, _ = _solve_counted(_UNPROVABLE.replace("STOP", "False"))
    cut, _ = _solve_counted(_UNPROVABLE.replace("STOP", "True"))
    # Undecided either way: stopping early may not turn into a verdict.
    assert full[0] not in ("infeasible", "optimal")
    assert cut[0] == full[0]
    assert cut[1] < full[1]


def test_only_the_presolve_off_confirmation_asks_for_a_proof_only_search():
    b, *_ = _mixed_backend()
    asked = []
    solve = b.handle.solve
    b._compact_on = False

    class Handle:
        def solve(self, **kw):
            asked.append(kw.pop("stop_when_unprovable", False))
            return solve(**kw)

    b.handle = Handle()
    b._reuse_on = False
    for proof_only, presolve in ((False, "off"), (True, "choose"), (True, "off")):
        b.proof_only = proof_only
        assert b.run(presolve, _stop()) == backend.OPTIMAL
    assert asked == [False, False, True]


def test_a_point_is_snapped_only_when_no_row_gets_worse():
    b, A, lo, hi, *_ = _mixed_backend()
    x = np.array([3.0, 2.0 - 5e-10, 3.0 + 5e-10])
    assert b._snap(x).tolist() == [3.0, 2.0, 3.0]
    # ``x0 + y >= 4.5`` holds with equality here and rounding ``x0`` down would break it.
    x = np.array([2.0 + 5e-7, 2.0, 2.5 - 5e-7])
    assert b._snap(x) is x
