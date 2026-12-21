"""#2728: a non-finite noise allowance must not hide a violation.

``sqrt(x)`` at ``x = 0`` has an infinite derivative; ``|J| @ |x|`` is then
``inf * 0 = NaN``. ``viol - NaN`` made the whole ``net`` maximum NaN, the
comparison ``net.max() > excess`` was False, and a 5e-8 violation in another
row recorded an excess of 0 under ``constr_viol_tol=1e-9``.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation import feasibility
from scipy import sparse


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_noise_floor_gives_no_allowance_to_a_nonfinite_row(bad):
    J = sparse.csr_matrix(np.array([[bad, 0.0], [0.0, 128.0]]))
    x = np.array([0.0, 1.0])
    r = np.array([-2.0, 5e-8])
    rhs = np.array([2.0, 128.0 - 5e-8])
    noise = feasibility._noise_floor(J, x, r, rhs)
    assert np.all(np.isfinite(noise))
    assert noise[0] == 0.0
    assert noise[1] > 0.0
    step = np.array([0.0, 1e-3])
    noise_s = feasibility._noise_floor(J, x, r, rhs, step)
    assert np.all(np.isfinite(noise_s))


def _model(sqrt_first, sqrt_rhs=2.0):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    b = m.binary("b")
    m.minimize(0.0)
    if sqrt_first:
        m.subject_to(dm.sqrt(x) <= sqrt_rhs)
    m.subject_to(128 * b <= 128 - 5e-8)
    if not sqrt_first:
        m.subject_to(dm.sqrt(x) <= sqrt_rhs)
    return m


def _excess(m, point):
    from discopt._tape_nlp_evaluator import make_evaluator

    return feasibility.absolute_feasibility_excess(m, np.array(point), evaluator=make_evaluator(m))


@pytest.mark.parametrize("sqrt_first", [True, False])
def test_singular_row_does_not_hide_a_violation_elsewhere(sqrt_first):
    exc, where, n = _excess(_model(sqrt_first), [0.0, 1.0])
    assert n > 0
    assert exc == pytest.approx(5e-8, rel=1e-3), where


@pytest.mark.parametrize("sqrt_first", [True, False])
def test_feasible_boundary_point_of_the_singular_row(sqrt_first):
    exc, where, _ = _excess(_model(sqrt_first), [0.0, 0.0])
    assert exc == 0.0, where


def test_violated_singular_row_is_reported():
    # sqrt(0) <= -1e-7 is violated by 1e-7 at the singular point.
    exc, where, _ = _excess(_model(True, sqrt_rhs=-1e-7), [0.0, 0.0])
    assert exc == pytest.approx(1e-7, rel=1e-3), where


def test_solve_does_not_certify_the_violating_start():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    b = m.binary("b")
    m.minimize(0.0)
    m.subject_to(128 * b <= 128 - 5e-8)
    m.subject_to(dm.sqrt(x) <= 2)
    r = m.solve(
        initial_solution={x: 0.0, b: 1.0},
        pounce_options={"constr_viol_tol": 1e-9},
        threads=1,
        time_limit=10,
    )
    excess = r.solver_stats.get("certificate/requested_feasibility_excess")
    if float(r.x["b"]) == 1.0:
        assert not r.gap_certified
        assert excess == pytest.approx(5e-8, rel=1e-3)
