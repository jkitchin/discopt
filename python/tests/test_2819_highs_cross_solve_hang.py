"""#2819: a HiGHS run that ignores its limits must not cost the caller theirs.

With presolve off, HiGHS (1.12.0 to 1.16.1) can loop at the root node of a MILP without
polling ``time_limit`` or the interrupt callback. The #1634 presolve-free cross-check of
the HiGHS MILP route then never returned, and ``Model.solve(time_limit=20)`` was still
running after 200 s. The route now gives such a run a grace period and abandons it; the
certificate it was meant to confirm is withdrawn.

The hang is stubbed: ``run_checked`` on a presolve-off instance blocks without reading
any stop signal. It blocks for ``HANG`` seconds rather than forever, so that on the old
code these tests fail instead of hanging.
"""

from __future__ import annotations

import threading
import time

import discopt.modeling as dm
import pytest
from discopt import _timing
from discopt.solver import _highs_std_form
from discopt.solvers import lp_milp_highs

pytestmark = pytest.mark.requires_highs

HANG = 12.0
#: Every bounded wait below adds up to about 1 s; the margin is for a loaded runner.
PROMPT = 8.0


@pytest.fixture(autouse=True)
def _route(monkeypatch):
    pytest.importorskip("highspy")
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "highs")
    monkeypatch.setattr(lp_milp_highs, "STOP_GRACE_MIN", 0.3)


@pytest.fixture
def hang(monkeypatch):
    """Make every presolve-off HiGHS run block; yields the list of blocked instances."""
    real = lp_milp_highs.run_checked
    release = threading.Event()
    blocked: list = []

    def _run(h):
        if h.getOptionValue("presolve")[1] == "off":
            blocked.append(h)
            release.wait(HANG)
        return real(h)

    monkeypatch.setattr(lp_milp_highs, "run_checked", _run)
    yield blocked
    release.set()
    for th in threading.enumerate():
        if th.name == "discopt-highs-run":
            th.join(30.0)


def _model(infeasible: bool = False) -> dm.Model:
    # Fractional coefficients: outside ``presolve_exact_class``, so the check runs.
    m = dm.Model("i2819")
    x = m.integer("x", lb=0, ub=5)
    y = m.integer("y", lb=0, ub=5)
    m.minimize(1.37 * x + 2.11 * y)
    m.subject_to(0.7 * x + 1.3 * y >= (99.0 if infeasible else 2.9))
    return m


def _std(**kw):
    sf = _highs_std_form(_model())[2]
    base = dict(time_limit=30.0, gap_tolerance=1e-4, max_nodes=1000)
    return lp_milp_highs._solve_milp_std(sf, **{**base, **kw})


@pytest.mark.parametrize("concurrent", ["1", "0"])
def test_solve_returns_when_the_cross_solve_hangs(monkeypatch, hang, concurrent):
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", concurrent)
    truth = min(1.37 * x + 2.11 * y for x in range(6) for y in range(6) if 0.7 * x + 1.3 * y >= 2.9)
    t0 = time.perf_counter()
    r = _model().solve(time_limit=0.7)
    wall = time.perf_counter() - t0
    assert hang, "the cross-solve never ran"
    assert wall < PROMPT, wall
    assert r.solver_stats["milp/presolve_cross_abandoned"] == 1.0
    # The point is kept; the certificate that was never confirmed is not.
    assert r.status == "feasible" and not r.gap_certified
    assert r.objective == pytest.approx(truth)
    assert r.bound is None or r.bound <= truth + 1e-9


@pytest.mark.parametrize("concurrent", ["1", "0"])
def test_the_cross_solve_cap_holds_without_a_time_limit(monkeypatch, hang, concurrent):
    """No limit from the caller: the cap on the cross-solve is what ends the wait."""
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", concurrent)
    monkeypatch.setattr(lp_milp_highs, "PRESOLVE_CROSS_MIN_BUDGET", 0.3)
    sf = _highs_std_form(_model())[2]
    t0 = time.perf_counter()
    out = lp_milp_highs.solve_milp_std(sf, time_limit=None, gap_tolerance=1e-4, max_nodes=1000)
    assert hang and time.perf_counter() - t0 < PROMPT
    assert out.status == "feasible" and not out.gap_certified
    assert "abandoned" in out.message


def test_an_unconfirmed_infeasible_is_not_certified(hang):
    """``infeasible`` has no incumbent to fall back on, so the withdrawal is an error."""
    sf = _highs_std_form(_model(infeasible=True))[2]
    primary = lp_milp_highs.HighsOutcome("infeasible", gap_certified=True)
    out = lp_milp_highs._cross_check_presolve(
        sf,
        primary,
        dict(time_limit=0.5, gap_tolerance=1e-4, max_nodes=1000, n_struct=2, root_check=True),
    )
    assert hang
    assert out.status == "error" and not out.gap_certified


def test_a_presolve_off_solve_outside_the_cross_check_is_bounded(hang):
    """The #2187 presolve-free stage runs the same configuration."""
    t0 = time.perf_counter()
    out = _std(presolve=False, time_limit=0.3)
    assert hang and time.perf_counter() - t0 < PROMPT
    assert out.status == "time_limit" and out.x is None and out.bound is None
    assert out.stats["milp/highs_run_abandoned"] == 1.0


def test_a_stop_signal_starts_the_grace_period(hang):
    stop = lp_milp_highs._CrossStop()
    threading.Timer(0.2, stop.event.set).start()
    t0 = time.perf_counter()
    out = _std(cross_check=True, stop=stop, time_limit=None)
    assert hang and time.perf_counter() - t0 < PROMPT
    assert out.stats["milp/highs_run_abandoned"] == 1.0


def test_a_run_that_stops_within_the_grace_period_keeps_its_answer(monkeypatch):
    real = lp_milp_highs.run_checked

    def _late(h):
        time.sleep(0.6)
        return real(h)

    monkeypatch.setattr(lp_milp_highs, "run_checked", _late)
    monkeypatch.setattr(lp_milp_highs, "STOP_GRACE_MIN", 30.0)
    # The limit passes during the sleep, so the answer arrives inside the grace period.
    out = _std(cross_check=True, time_limit=0.3)
    assert "milp/highs_run_abandoned" not in out.stats
    assert out.highs_status


def test_a_run_on_the_worker_is_billed_and_raises_in_the_caller(monkeypatch):
    before = _timing.snapshot()
    out = _std(cross_check=True)
    assert out.status == "optimal" and out.gap_certified
    assert _timing.since(before)["highs"] > 0.0

    def _boom(h):
        raise RuntimeError("callback failed")

    monkeypatch.setattr(lp_milp_highs, "run_checked", _boom)
    with pytest.raises(RuntimeError, match="callback failed"):
        _std(cross_check=True)
