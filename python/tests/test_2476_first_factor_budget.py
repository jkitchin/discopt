"""A budgeted POUNCE solve whose first factorization cannot fit is not started (#2476).

POUNCE checks ``max_wall_time`` only between factorizations and cannot interrupt
one, so the first factorization of a solve ran to completion whatever the cap:
MINLPLib ``telecomsp_metro``'s polish sub-NLP ran 9.9 s under a 1 s cap and
returned ``TIME_LIMIT`` at iteration 0. ``discopt.solvers._factor_budget``
predicts that factorization from the KKT pattern (FERAL's symbolic analysis) and
``nlp_pounce.solve_nlp`` returns the same ``TIME_LIMIT`` without starting.

The model here has a dense 300 x 300 constraint Jacobian, so its KKT factor is a
dense 900 x 900 front: cheap enough for CI, but far over a 1 ms cap.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _rust
from discopt.solvers import SolveStatus, _factor_budget, nlp_pounce

pytestmark = [pytest.mark.smoke, pytest.mark.requires_pounce]


@pytest.fixture(autouse=True)
def _fresh_guard(monkeypatch):
    monkeypatch.delenv("DISCOPT_NLP_FACTOR_BUDGET", raising=False)
    _factor_budget.reset()
    yield
    _factor_budget.reset()


@pytest.fixture(scope="module")
def dense_nlp():
    from discopt._tape_nlp_evaluator import make_evaluator

    n = rows = 300
    a = np.random.default_rng(0).uniform(0.5, 1.5, size=(rows, n))
    m = dm.Model("dense_jacobian")
    x = m.continuous("x", shape=(n,), lb=-1.0, ub=1.0)
    m.minimize(dm.sum((x - 0.3) ** 2))
    m.subject_to(a @ (x * x) <= 0.25 * a.sum(axis=1))
    return make_evaluator(m), np.zeros(n)


def _structure(evaluator, cl=None, cu=None):
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds, _IpoptCallbacks

    cb = _IpoptCallbacks(evaluator)
    lb, ub = evaluator.variable_bounds
    if cl is None:
        cl, cu = _infer_constraint_bounds(evaluator)
    return cb, np.asarray(lb), np.asarray(ub), np.asarray(cl), np.asarray(cu)


def test_unaffordable_first_factorization_is_not_started(dense_nlp, monkeypatch):
    """Fails before #2476: POUNCE was called and ran its whole factorization."""
    ev, x0 = dense_nlp

    def _must_not_run(*a, **k):
        raise AssertionError("POUNCE was started on a solve its budget cannot cover")

    monkeypatch.setattr(nlp_pounce, "_run_solve", _must_not_run)
    res = nlp_pounce.solve_nlp(ev, x0, options={"max_wall_time": 1e-3})
    assert res.status == SolveStatus.TIME_LIMIT
    assert res.iterations == 0
    assert res.raw_status is None
    np.testing.assert_array_equal(res.x, x0)
    assert _factor_budget.STATS == {
        "analyses": 1,
        "cache_hits": 0,
        "declined": 1,
        "calibrations": 0,
    }
    # The same structure is analysed once.
    nlp_pounce.solve_nlp(ev, x0, options={"max_wall_time": 1e-3})
    assert _factor_budget.STATS["analyses"] == 1
    assert _factor_budget.STATS["cache_hits"] == 1
    assert _factor_budget.STATS["declined"] == 2


def test_declined_outcome_is_what_pounce_returns(dense_nlp, monkeypatch):
    """With the guard off, POUNCE reaches the same verdict: TIME_LIMIT, no step."""
    ev, x0 = dense_nlp
    monkeypatch.setenv("DISCOPT_NLP_FACTOR_BUDGET", "0")
    res = nlp_pounce.solve_nlp(ev, x0, options={"max_wall_time": 1e-3})
    assert res.status == SolveStatus.TIME_LIMIT
    assert res.iterations == 0
    assert _factor_budget.STATS["analyses"] == 0
    assert _factor_budget.STATS["declined"] == 0


def test_affordable_budget_runs_without_analysis(dense_nlp):
    """The dense bound (order**3 flops) fits a 60 s budget: no analysis, a normal solve."""
    ev, x0 = dense_nlp
    res = nlp_pounce.solve_nlp(ev, x0, options={"max_wall_time": 60.0})
    assert res.status == SolveStatus.OPTIMAL
    assert res.iterations > 0
    assert _factor_budget.STATS["analyses"] == 0
    assert _factor_budget.STATS["declined"] == 0


def test_no_budget_means_no_guard(dense_nlp, monkeypatch):
    ev, x0 = dense_nlp
    calls = []
    monkeypatch.setattr(_factor_budget, "predict", lambda *a, **k: calls.append(1))
    nlp_pounce.solve_nlp(ev, x0, options={"max_iter": 1})
    assert calls == []


def test_estimate_matches_the_matrix_pounce_factors(dense_nlp):
    """The KKT layout is POUNCE's: same order and nonzero count as it reports."""
    ev, x0 = dense_nlp
    res = nlp_pounce.solve_nlp(ev, x0, options={"max_iter": 1})
    reported = res.linear_solver
    assert reported is not None and reported.get("last_nnz_a")
    cb, lb, ub, cl, cu = _structure(ev)
    pred = _factor_budget.predict(cb, lb, ub, cl, cu, budget=0.0)
    assert pred is not None
    assert pred["nnz"] == reported["last_nnz_a"]
    assert pred["factor_flops"] > 0.0
    assert pred["seconds"] == pred["factor_flops"] / pred["rate"]


def test_estimate_mirrors_pounce_relax_bounds_fallback():
    """Fixed columns stay in POUNCE's KKT when dropping them leaves too few free ones."""
    from discopt._tape_nlp_evaluator import make_evaluator

    m = dm.Model("mostly_fixed")
    x = m.continuous("x", shape=(6,), lb=-2.0, ub=2.0)
    m.minimize(dm.sum(x * x))
    m.subject_to(x[0] + x[1] + x[4] == 1.0)
    m.subject_to(x[2] * x[3] + x[5] == 0.5)
    m.subject_to(x[0] - x[5] == 0.0)
    m.subject_to(x[1] ** 2 + x[2] ** 2 <= 3.0)
    ev = make_evaluator(m)
    lb, ub = (np.asarray(b, dtype=np.float64).copy() for b in ev.variable_bounds)
    for j in range(4):  # 4 fixed, 2 free < 3 equality rows: POUNCE relaxes bounds
        lb[j] = ub[j] = 0.25
    ev_fixed = _FixedBounds(ev, lb, ub)
    x0 = np.full(6, 0.25)
    res = nlp_pounce.solve_nlp(ev_fixed, x0, options={"max_iter": 1})
    reported = res.linear_solver
    assert reported is not None and reported.get("last_nnz_a")
    cb, lb_, ub_, cl, cu = _structure(ev_fixed)
    pred = _factor_budget.predict(cb, lb_, ub_, cl, cu, budget=0.0)
    assert pred is not None
    # 6 columns kept + 1 slack + 3 equality duals + 1 inequality dual.
    assert pred["dim"] == 11
    assert pred["nnz"] == reported["last_nnz_a"]


class _FixedBounds:
    """An evaluator with overridden variable bounds; everything else forwarded."""

    def __init__(self, inner, lb, ub):
        self._inner = inner
        self.variable_bounds = (lb, ub)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_rate_calibrates_upward_from_reports(monkeypatch):
    assert _factor_budget.rate() == _factor_budget.DEFAULT_RATE
    # Too small to time: ignored.
    _factor_budget.record({"total_factor_flops": 1e6, "total_factor_secs": 1e-4})
    assert _factor_budget.rate() == _factor_budget.DEFAULT_RATE
    # A slow machine's rate (2 x 4e9 < DEFAULT_RATE) must not make the guard
    # stricter than it is uncalibrated: a bigger factorization can run faster than
    # any observed, so a calibrated-down rate could decline a solve that fits.
    _factor_budget.record({"total_factor_flops": 4e10, "total_factor_secs": 10.0})
    assert _factor_budget.STATS["calibrations"] == 1
    assert _factor_budget.rate() == _factor_budget.DEFAULT_RATE
    # A fast one loosens it.
    _factor_budget.record({"total_factor_flops": 1e11, "total_factor_secs": 1.0})
    assert _factor_budget.rate() == pytest.approx(_factor_budget.RATE_HEADROOM * 1e11)
    # A slower report afterwards does not lower it.
    _factor_budget.record({"total_factor_flops": 4e10, "total_factor_secs": 20.0})
    assert _factor_budget.rate() == pytest.approx(_factor_budget.RATE_HEADROOM * 1e11)
    assert _factor_budget.STATS["calibrations"] == 2
    # Under ``deterministic`` nothing measured enters the decision.
    import discopt.solver_tuning as st

    monkeypatch.setattr(st, "deterministic_active", lambda: True)
    assert _factor_budget.rate() == _factor_budget.DEFAULT_RATE


def test_analysis_time_comes_off_pounces_cap(dense_nlp, monkeypatch):
    """A solve that goes ahead gets ``max_wall_time`` minus the analysis's time."""
    import time

    ev, x0 = dense_nlp
    pause = 0.2

    def slow_fit(*a, **k):
        time.sleep(pause)
        return {"seconds": 0.0, "factor_flops": 0.0, "rate": 1.0, "dim": 0, "nnz": 0}

    monkeypatch.setattr(_factor_budget, "predict", slow_fit)
    seen = {}
    real_run = nlp_pounce._run_solve

    def spy(problem, *a, **k):
        seen.update(dict(problem.options_snapshot()[1]))
        return real_run(problem, *a, **k)

    monkeypatch.setattr(nlp_pounce, "_run_solve", spy)
    nlp_pounce.solve_nlp(ev, x0, options={"max_wall_time": 5.0, "max_iter": 1})
    assert 5.0 - pause - 1.0 < seen["max_wall_time"] <= 5.0 - pause


def test_analysis_that_spends_the_cap_declines(dense_nlp, monkeypatch):
    import time

    ev, x0 = dense_nlp

    def slow_fit(*a, **k):
        time.sleep(0.05)
        return {"seconds": 0.0, "factor_flops": 0.0, "rate": 1.0, "dim": 0, "nnz": 0}

    monkeypatch.setattr(_factor_budget, "predict", slow_fit)
    monkeypatch.setattr(
        nlp_pounce, "_run_solve", lambda *a, **k: pytest.fail("POUNCE started with no cap left")
    )
    res = nlp_pounce.solve_nlp(ev, x0, options={"max_wall_time": 0.01})
    assert res.status == SolveStatus.TIME_LIMIT
    assert res.iterations == 0


def test_malformed_structure_is_refused():
    with pytest.raises(ValueError):
        _rust.ipm_kkt_work(
            np.zeros(2, dtype=bool),
            np.zeros(1, dtype=bool),
            np.array([0], dtype=np.int64),
            np.array([5], dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
