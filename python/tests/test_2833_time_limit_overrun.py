"""``solve(time_limit)`` overran by seconds on large models, for three reasons (#2833).

1. The HiGHS MILP route gave the engine all the time left and only then built the row
   evaluator and domain guards ``verify_point`` judges the incumbent with. That first
   build walks every row: about 2 s past a 30 s limit on MINLPLib's ``mbtd``. It is now
   done before the engine starts; the check itself is unchanged.
2. The convex-MINLP route's whole-model scans (nonsmooth node, binary-multilinear and
   finite-domain witness) read no clock: ``milinfract`` at ``time_limit=28`` returned at
   33.2 s from inside them. They now stop at the solve's deadline and the route declines.
3. HiGHS itself returned 1.7-2.4 s past the limit it was given on ``mbtd`` and
   ``ising2_5-300_5555``: at the root it reads the clock only between separation rounds.
   The wait for it is now bounded, and the incumbent and bound it last reported are kept.

The tests of 1 and 2 check order and deadlines structurally, not wall time. Those of 3
hold a run back artificially and use a wide margin.
"""

from __future__ import annotations

import threading
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _affine_evaluator as ae
from discopt import solver
from discopt._relax import binary_multilinear_reform as bml
from discopt._relax import finite_domain_substitution as fds
from discopt._relax.presolve_deadline import WalkDeadlineReached
from discopt.validation import domains

pytestmark = pytest.mark.unit

SCANS = [
    solver._model_contains_nonsmooth_node,
    bml.has_binary_multilinear_work,
    fds.has_finite_domain_work,
]


def _product_model() -> dm.Model:
    m = dm.Model("bml")
    x = m.binary("x", shape=(6,))
    m.minimize(x[0] * x[1] * x[2] + x[3] * x[4] - x[5])
    m.subject_to(x[0] * x[3] + x[1] * x[4] + x[2] * x[5] >= 1)
    return m


def _milp() -> dm.Model:
    m = dm.Model("milp")
    x = m.integer("x", shape=(4,), lb=0, ub=5)
    m.maximize(5 * x[0] + 4 * x[1] + 3 * x[2] + 7 * x[3])
    m.subject_to(2 * x[0] + 3 * x[1] + x[2] + 4 * x[3] <= 15)
    m.subject_to(4 * x[0] + x[1] + 2 * x[2] + 3 * x[3] <= 11)
    return m


# -- cause 2: the scans ------------------------------------------------------


@pytest.mark.parametrize("scan", SCANS, ids=lambda f: f.__name__)
def test_scan_stops_past_deadline(scan):
    with pytest.raises(WalkDeadlineReached):
        scan(_product_model(), time.perf_counter() - 1.0)


@pytest.mark.parametrize("scan", SCANS, ids=lambda f: f.__name__)
def test_scan_answer_unchanged_with_time_to_spare(scan):
    m = _product_model()
    assert scan(m, time.perf_counter() + 3600.0) == scan(m)


def test_route_declines_when_the_scan_runs_out():
    m = _product_model()
    m._solve_deadline = time.perf_counter() - 1.0
    method, reason, opts = solver._convex_minlp_auto_route(m)
    assert method is None and opts == {}
    assert "time limit ran out in the nonsmooth-node scan" in reason


def test_full_budget_probe_answers_no_when_the_scan_runs_out():
    m = _product_model()
    assert solver._exact_milp_full_budget(m, None)
    assert not solver._exact_milp_full_budget(m, time.perf_counter() - 1.0)


@pytest.mark.usefixtures("other_routes")
def test_unfinished_scan_adopts_nothing_and_the_solve_stands(monkeypatch):
    """The reformulation block reads an unfinished scan as "no reform", not a crash."""
    calls = []

    def out_of_time(model, abort_deadline=None):
        calls.append(abort_deadline)
        raise WalkDeadlineReached("test")

    monkeypatch.setattr(bml, "has_binary_multilinear_work", out_of_time)
    r = _product_model().solve(time_limit=60.0)
    assert calls and all(d is not None for d in calls)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(-1.0)


# -- cause 1: the post-solve checks ------------------------------------------


@pytest.mark.requires_highs
def test_highs_route_builds_the_verifier_before_the_engine(monkeypatch):
    from discopt.solvers import lp_milp_highs

    events: list[str] = []
    real_solve = lp_milp_highs.solve_milp_std
    real_build = ae.AffineEvaluator.try_build.__func__
    real_check = domains.DomainCheck.__init__
    real_verify = solver._highs_milp_verifier_resolve

    def solve(*a, **k):
        events.append("engine")
        return real_solve(*a, **k)

    def build(cls, model):
        events.append("evaluator")
        return real_build(cls, model)

    def check(self, *a, **k):
        events.append("domains")
        return real_check(self, *a, **k)

    def verify(*a, **k):
        events.append("verify")
        out = real_verify(*a, **k)
        events.append("verified")
        return out

    monkeypatch.setattr(lp_milp_highs, "solve_milp_std", solve)
    monkeypatch.setattr(ae.AffineEvaluator, "try_build", classmethod(build))
    monkeypatch.setattr(domains.DomainCheck, "__init__", check)
    monkeypatch.setattr(solver, "_highs_milp_verifier_resolve", verify)
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "highs")

    r = _milp().solve(time_limit=60.0)
    assert r.status == "optimal" and r.gap_certified

    engine = events.index("engine")
    assert "evaluator" in events[:engine] and "domains" in events[:engine]
    # The incumbent is still verified, on what was built before the engine ran.
    assert events[events.index("verify") : events.index("verified") + 1] == ["verify", "verified"]


def test_nothing_is_built_for_a_spent_budget(monkeypatch):
    def fail(model):
        raise AssertionError("built with no time left")

    monkeypatch.setattr(ae, "post_solve_evaluator", fail)
    solver._build_post_solve_checks(_milp(), 0.0)
    with pytest.raises(AssertionError):
        solver._build_post_solve_checks(_milp(), 1.0)


# -- cause 3: a HiGHS run that is slow to look at the clock -------------------

HOLD = 20.0
PROMPT = 10.0  # the bounded waits below add up to about 2 s


def _knapsack_std(n: int = 12):
    """Fractional data, so the presolve-free cross-solve runs too."""
    rng = np.random.default_rng(3)
    c, a = rng.integers(20, 90, n) + 0.37, rng.integers(10, 60, n) + 0.61
    m = dm.Model("k")
    x = m.binary("x", shape=(n,))
    m.maximize(dm.sum([float(c[i]) * x[i] for i in range(n)]))
    m.subject_to(dm.sum([float(a[i]) * x[i] for i in range(n)]) <= float(a.sum() / 3))
    grid = np.array(np.meshgrid(*[[0, 1]] * n)).reshape(n, -1)
    best = float((c @ grid)[a @ grid <= a.sum() / 3 + 1e-9].max())
    return m, best


@pytest.fixture
def held(monkeypatch):
    """Hold back every HiGHS run whose presolve setting is in the yielded set, after it
    has reported its progress."""
    from discopt.solvers import lp_milp_highs

    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "highs")
    real, release = lp_milp_highs.run_checked, threading.Event()
    which: set[str] = set()

    def run(h):
        status = real(h)
        if h.getOptionValue("presolve")[1] in which:
            release.wait(HOLD)
        return status

    monkeypatch.setattr(lp_milp_highs, "run_checked", run)
    yield which
    release.set()
    for th in threading.enumerate():
        if th.name == "discopt-highs-run":
            th.join(30.0)


@pytest.mark.requires_highs
@pytest.mark.parametrize("concurrent", ["1", "0"])
def test_a_late_primary_keeps_its_incumbent_and_bound(monkeypatch, held, concurrent):
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", concurrent)
    held.add("choose")
    m, best = _knapsack_std()
    t0 = time.perf_counter()
    r = m.solve(time_limit=1.0)
    assert time.perf_counter() - t0 < PROMPT
    assert r.solver_stats["milp/highs_run_abandoned"] == 1.0
    # As from any time-limit exit: the point and the bound, no certificate.
    assert r.status == "feasible" and not r.gap_certified
    assert r.objective == pytest.approx(best)
    assert r.bound is not None and r.bound >= best - 1e-6


@pytest.mark.requires_highs
def test_the_cross_solve_is_not_waited_for_once_no_certificate_needs_it(monkeypatch, held):
    """Both runs late: the short grace applies to the cross-solve too, and its bound stays."""
    from discopt.solvers import lp_milp_highs

    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "1")
    monkeypatch.setattr(lp_milp_highs, "STOP_GRACE_MIN", HOLD)
    held.update(("choose", "off"))
    m, best = _knapsack_std()
    t0 = time.perf_counter()
    r = m.solve(time_limit=1.0)
    assert time.perf_counter() - t0 < PROMPT
    assert r.solver_stats["milp/presolve_cross_abandoned"] == 1.0
    assert r.objective == pytest.approx(best) and not r.gap_certified
    assert r.bound is not None and r.bound >= best - 1e-6


@pytest.mark.requires_highs
def test_a_late_primary_keeps_the_start_it_was_given(held):
    """No search result yet: the supplied start is an incumbent HiGHS has reported."""
    from discopt.solver import _highs_std_form
    from discopt.solvers import lp_milp_highs

    held.add("choose")
    m, best = _knapsack_std()
    sf = _highs_std_form(m)[2]
    start = np.zeros(12)
    start[0] = 1.0
    out = lp_milp_highs._solve_milp_std(
        sf, time_limit=0.5, gap_tolerance=1e-4, max_nodes=0, initial_point=start, n_struct=12
    )
    assert out.stats["milp/highs_run_abandoned"] == 1.0
    assert out.x is not None and out.objective <= float(sf.c[0]) + sf.obj_const + 1e-9
    assert -best - 1e-6 <= out.objective


@pytest.mark.requires_highs
def test_progress_does_not_leak_into_a_second_run():
    import highspy
    from discopt.solvers import lp_milp_highs

    stop = lp_milp_highs._CrossStop()
    stop.dual_bound, stop.nodes, stop.point = 1.0, 5, np.zeros(3)
    stop.attach(highspy.Highs(), highspy)
    assert (stop.dual_bound, stop.nodes, stop.point) == (None, 0, None)


@pytest.mark.requires_highs
def test_the_highs_route_solves_without_threads(monkeypatch):
    """Pyodide cannot start one. The model needs the cross-solve, which wants its own."""

    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "highs")
    monkeypatch.setenv("DISCOPT_MILP_CONCURRENT_CROSS", "1")
    m, best = _knapsack_std()
    monkeypatch.setattr(threading.Thread, "start", refuse)
    r = m.solve(time_limit=60.0)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(best)
    assert r.solver_stats["milp/presolve_cross_check_ran"] == 1.0
