"""#2750: wide-LP results misreported where the time went and why no bound came back.

1. A model whose deepest expression exceeds ``_DEEP_SOLVE_DEPTH_GATE`` (a row with
   ~1,000 terms) is solved on the deep-recursion worker thread. The ``_timing``
   totals are thread-local and were never carried back, so the native LP time was
   reported as ``python_time`` with ``rust_time = 0.0``.
2. ``solver="pounce"`` LP/QP solves (``convex_ipm_pounce``) called
   ``pounce.qp.solve_qp`` outside any ``charge("pounce")`` region, so
   ``rust_time = pounce_time = 0``.
3. An LP stopped on its time limit with no bound was told "a nonlinear term with no
   envelope is the usual cause". A linear model has no envelope to miss.
"""

from __future__ import annotations

import logging
import threading
import time

import discopt._rust as _rust
import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _setup_clock, _timing
from discopt._relax.convexity.rules import _run_with_deep_recursion

pytestmark = pytest.mark.smoke


def _deep_lp(n_rows: int = 4, n: int = 2000) -> dm.Model:
    """An LP whose rows are scalar sums of ~1,000 terms: deeper than the gate.

    Each row picks a random subset of the columns; a sum over every element of
    ``x`` collapses to one vector node and stays shallow."""
    rng = np.random.default_rng(0)
    m = dm.Model("deep_lp")
    x = m.continuous("x", shape=(n,), lb=0, ub=1)
    for _ in range(n_rows):
        idx = np.flatnonzero(rng.random(n) < 0.5)
        m.subject_to(dm.sum([x[int(j)] for j in idx]) == 1)
    m.minimize(rng.uniform(1, 2, n) @ x)
    return m


def test_worker_time_is_carried_back_to_the_caller():
    def _work():
        assert threading.current_thread() is not threading.main_thread()
        with _timing.charge("rust"):
            time.sleep(0.05)
        return 7

    before = _timing.snapshot()
    # Above the current recursion limit, so ``fn`` runs on the worker thread.
    assert _run_with_deep_recursion(_work, depth_need=10**5) == 7
    assert _timing.since(before)["rust"] >= 0.05


def test_carried_back_time_is_not_also_claimed_by_the_enclosing_region():
    def _work():
        with _timing.charge("rust"):
            time.sleep(0.05)

    before = _timing.snapshot()
    with _timing.charge("pounce"):
        _run_with_deep_recursion(_work, depth_need=10**5)
    spent = _timing.since(before)
    assert spent["rust"] >= 0.05
    # The enclosing region's self time excludes the worker's charged time.
    assert spent["pounce"] < 0.04


@pytest.mark.usefixtures("python_routes")
def test_deep_lp_native_time_is_reported_as_rust(monkeypatch):
    from discopt._relax.factorable_reform import _max_expr_node_count
    from discopt.solver import _DEEP_SOLVE_DEPTH_GATE

    monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
    m = _deep_lp()
    assert _max_expr_node_count(m) > _DEEP_SOLVE_DEPTH_GATE

    spy = {"calls": 0, "seconds": 0.0, "threads": set()}
    real = _rust.solve_lp_warm_csc_py

    def _spied(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return real(*args, **kwargs)
        finally:
            spy["calls"] += 1
            spy["seconds"] += time.perf_counter() - t0
            spy["threads"].add(threading.current_thread().name)

    monkeypatch.setattr(_rust, "solve_lp_warm_csc_py", _spied)
    r = m.solve(time_limit=120)
    assert r.status == "optimal"
    assert spy["calls"] >= 1, "the probe never saw a native LP solve"
    assert threading.main_thread().name not in spy["threads"], "did not run on the worker"
    assert r.rust_time > 0.0
    # The native call's wall bounds its Rust self time from above (no callbacks).
    assert r.rust_time >= 0.99 * spy["seconds"]


def test_pounce_lp_ipm_time_is_charged_to_pounce(monkeypatch):
    pqp = pytest.importorskip("pounce.qp")
    spy = {"calls": 0, "seconds": 0.0}
    real = pqp.solve_qp

    def _spied(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return real(*args, **kwargs)
        finally:
            spy["calls"] += 1
            spy["seconds"] += time.perf_counter() - t0

    monkeypatch.setattr(pqp, "solve_qp", _spied)
    rng = np.random.default_rng(1)
    m = dm.Model("lp_ipm")
    x = m.continuous("x", shape=(200,), lb=0, ub=1)
    m.subject_to((rng.random((40, 200)) < 0.2).astype(float) @ x >= 1)
    m.minimize(rng.uniform(1, 2, 200) @ x)
    r = m.solve(solver="pounce", time_limit=60)
    assert r.status == "optimal"
    assert r.algorithm_route.startswith("pounce:lp-ipm")
    assert spy["calls"] >= 1, "the probe never saw a pounce.qp.solve_qp call"
    assert r.pounce_time >= 0.99 * spy["seconds"]
    assert r.rust_time >= r.pounce_time > 0.0


def test_lp_time_limit_is_not_blamed_on_a_missing_envelope(caplog, monkeypatch):
    # The message of a solve that the limit ends in the LP, and not in the set-up.
    monkeypatch.setattr(_setup_clock, "FREE_WORK", np.inf)
    rng = np.random.default_rng(0)
    m = dm.Model("w")
    x = m.continuous("x", shape=(4000,), lb=0, ub=1)
    m.subject_to((rng.random((200, 4000)) < 0.05).astype(float) @ x == 1)
    m.minimize(rng.uniform(1, 2, 4000) @ x)
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        r = m.solve(time_limit=0.001)
    assert r.status == "time_limit" and r.bound is None
    msgs = [rec.getMessage() for rec in caplog.records if "No valid dual bound" in rec.getMessage()]
    assert len(msgs) == 1, msgs
    assert "stopped on its time limit" in msgs[0]
    assert "envelope" not in msgs[0] and "epigraph" not in msgs[0]
