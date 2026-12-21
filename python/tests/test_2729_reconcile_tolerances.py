"""#2729: objective reconciliation re-judges the certificate at the caller's tolerances.

``_reconcile_objective_with_model`` replaced the objective with this model's value
at the returned point and then re-tested the certificate at fixed ``1e-4``/``1e-6``.
At a ``2**27`` offset the mapped point is worth ``1/3 + 9.93e-9`` against a bound of
``0.333333333332``, and ``gap_tolerance=1e-9, abs_gap_tolerance=1e-10`` was still
reported ``optimal``, ``gap=0``, ``gap_certified=True``.
"""

import numpy as np
import pytest
from discopt.modeling import Model
from discopt.modeling.core import SolveResult

C = float(2**27)
TIGHT = dict(gap_tolerance=1e-9, abs_gap_tolerance=1e-10)


def _shifted(c, maximize=False):
    m = Model("shift")
    x = m.continuous("x", lb=c, ub=c + 1)
    if maximize:
        m.maximize(-(x - c))
    else:
        m.minimize(x - c)
    m.subject_to(3 * (x - c) >= 1)
    return m


def _assert_honest(r, maximize):
    if r.gap_certified:
        # A certificate must be supported by the published pair at the request.
        assert abs(r.objective - r.bound) <= 1e-10 + 1e-9 * abs(r.objective)
    else:
        assert r.status == "feasible"
        assert r.bound is not None
        assert r.gap is None or r.gap > 0.0
        assert r.solver_stats.get("gap_criterion") is None
    sign = -1.0 if maximize else 1.0
    assert sign * r.objective >= 1.0 / 3.0 - 1e-12


@pytest.mark.parametrize("maximize", [False, True])
def test_shifted_lp_certificate_is_judged_at_the_requested_tolerances(maximize):
    r = _shifted(C, maximize).solve(threads=1, time_limit=10, **TIGHT)
    _assert_honest(r, maximize)


def test_shifted_lp_withdraws_the_unattainable_certificate():
    r = _shifted(C).solve(threads=1, time_limit=10, **TIGHT)
    # No binary64 x at 2**27 meets the request (spacing 2**-25), so the claim goes.
    if abs(r.objective - 1.0 / 3.0) > 1e-10:
        assert not r.gap_certified
        assert r.status == "feasible"
        assert r.gap == pytest.approx(abs(r.objective - r.bound) / abs(r.objective), rel=1e-6)


def test_control_at_ordinary_tolerances_stays_certified():
    r = _shifted(C).solve(threads=1, time_limit=10)
    assert r.status == "optimal" and r.gap_certified


def _unit_model():
    m = Model("unit")
    x = m.continuous("x", lb=0, ub=1)
    m.minimize(x)
    return m


def test_sub_threshold_change_still_rejudges_the_certificate():
    # Reported 0.5 - 1e-9 (inside the 1e-9*(1+|f|) logging threshold); the model's
    # value at x = 0.5 is 0.5, which is 1e-9 from the bound -- above abs 1e-10 and
    # rel 1e-9 * 0.5.
    m = _unit_model()
    r = SolveResult(status="optimal", objective=0.5 - 1e-9, bound=0.5 - 1e-9, gap_certified=True)
    r.x = {"x": np.asarray(0.5)}
    r.gap = 0.0
    m._reconcile_objective_with_model(r, 1e-9, 1e-10)
    assert r.objective == 0.5
    assert not r.gap_certified
    assert r.status == "feasible"
    assert r.gap is not None and r.gap > 0.0


def test_sub_threshold_change_at_ordinary_tolerances_is_left_alone():
    m = _unit_model()
    r = SolveResult(status="optimal", objective=0.5 - 1e-9, bound=0.5 - 1e-9, gap_certified=True)
    r.x = {"x": np.asarray(0.5)}
    m._reconcile_objective_with_model(r, 1e-4, None)
    assert r.objective == 0.5 - 1e-9
    assert r.gap_certified and r.status == "optimal"


def test_undefined_gap_stays_undefined():
    m = _unit_model()
    r = SolveResult(status="optimal", objective=0.4, bound=0.4, gap_certified=True)
    r.x = {"x": np.asarray(0.5)}
    r.gap = None
    m._reconcile_objective_with_model(r, 1e-4, None)
    assert r.objective == 0.5
    assert not r.gap_certified
