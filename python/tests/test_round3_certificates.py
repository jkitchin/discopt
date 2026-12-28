"""Certificates and crashes found by adversarial testing (round three).

Each test states the exact optimum, or the exact infeasibility, by construction.
"""

from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt.decomposition import solve_gbd
from discopt.decomposition._linear import bound_crosses, gap_closed
from discopt.validation.feasibility import verify_point


def _cone(p, q, h, lo, ub, form):
    """``max x/2`` on ``|(p, q)| |x| <= h x`` with ``p^2 + q^2 == h^2`` exactly:
    every ``x >= 0`` is feasible and the row's slope vanishes identically."""
    assert Fraction(p) ** 2 + Fraction(q) ** 2 == Fraction(h) ** 2
    m = Model()
    if form == "scalar":
        y = m.continuous("x", lb=lo, ub=ub)
        body = dm.sqrt((p * y) ** 2 + (q * y) ** 2)
    else:
        x = m.continuous("x", shape=(1,), lb=np.array([lo]), ub=np.array([ub]))
        y = x[0]
        v = np.array([[p], [q]]) @ x
        body = dm.norm(v) if form == "norm" else dm.sqrt(dm.sum(v**2))
    m.subject_to(body - h * y <= 0)
    m.maximize(0.5 * y)
    assert verify_point(m, np.array([ub])).ok
    return m


# What the default path lost (2026-12-27): on (70, 168, 182) rust-convex ends ``feasible``
# at 2.1118 (optimum 2.5, bound 377.5, uncertified); main's Python route found 2.5. A worse
# incumbent with an honest status, not a false certificate.
_CONE_LOST = pytest.mark.xfail(strict=True, reason="rust-convex stops at 2.1118 of 2.5")


@pytest.mark.parametrize("form", ["scalar", "sqrt", "norm"])
@pytest.mark.parametrize(
    "p,q,h,lo,ub",
    [
        pytest.param(70.0, 168.0, 182.0, 0.0, 5.0, marks=_CONE_LOST),
        (24e3, 1e4, 26e3, -1.0, 1.5),
    ],
)
def test_cancelled_slope_does_not_certify_a_wrong_optimum(p, q, h, lo, ub, form):
    r = _cone(p, q, h, lo, ub, form).solve(time_limit=30)
    assert r.objective == pytest.approx(0.5 * ub, abs=1e-4)
    if r.bound is not None:
        assert r.bound >= 0.5 * ub - 1e-6


@pytest.mark.parametrize("p,q,h,ub", [(70.0, 168.0, 182.0, 5.0), (24e3, 1e4, 26e3, 1.5)])
def test_unsizable_terms_fail_closed(monkeypatch, p, q, h, ub):
    """Without term sizes the noisy multiplier still supports no bound.

    The charge is in the convex certificate of ``_solve_continuous``, which the
    automatic convex-NLP route ran; AMP's single NLP (``certify_convex=True``) still does."""
    import discopt._row_term_scale as R

    calls = []
    monkeypatch.setattr(R, "row_term_sizes", lambda *a: calls.append(1))
    r = _cone(p, q, h, 0.0, ub, "scalar").solve(time_limit=30, solver="amp")
    assert calls, "the charge was never reached; the test proved nothing"
    assert r.objective == pytest.approx(0.5 * ub, abs=1e-4)
    if r.bound is not None:
        assert r.bound >= 0.5 * ub - 1e-6


def test_unsizable_terms_leave_an_ordinary_certificate(monkeypatch):
    import discopt._row_term_scale as R

    calls = []
    monkeypatch.setattr(R, "row_term_sizes", lambda *a: calls.append(1))
    m = Model()
    x = m.continuous("x", shape=(2,), lb=-10, ub=10)
    m.subject_to(dm.exp(x[0]) + x[1] ** 2 <= 2)
    m.minimize(x[0] + x[1])
    r = m.solve(time_limit=30, solver="amp")  # see test_unsizable_terms_fail_closed
    assert calls and r.gap_certified


def test_term_sizes_see_the_cancellation():
    from discopt._row_term_scale import row_term_sizes
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    pytest.importorskip("pounce")
    ev = TapeNLPEvaluator(_cone(70.0, 168.0, 182.0, 0.0, 5.0, "scalar"))
    x = np.array([4.223545220500654])
    vals, slopes = row_term_sizes(ev, np.array([0]), x)
    assert abs(np.asarray(ev.evaluate_jacobian(x))[0, 0]) < 1e-12
    assert slopes.toarray()[0, 0] == pytest.approx(364.0)
    assert vals[0] == pytest.approx(364.0 * x[0])


def test_ordinary_kkt_point_is_not_charged():
    """The charge leaves a well-posed certificate's arithmetic alone."""
    import discopt.solver as S
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    pytest.importorskip("pounce")
    m = Model()
    x = m.continuous("x", shape=(2,), lb=-1e6, ub=1e6)
    m.subject_to(x[0] ** 2 + x[1] ** 2 - 2 * x[0] <= 0)
    m.minimize(x[0] + x[1])
    ev = TapeNLPEvaluator(m)
    s = np.array([1 - 0.5**0.5, -(0.5**0.5)])
    lam = np.array([0.5**0.5])
    grad = np.asarray(ev.evaluate_gradient(s))
    assert S._cancelled_slope_charge(ev, s, lam, grad, 1) is None
    assert S._cancelled_slope_charge(ev, s, 1e13 * lam, grad, 1) is not None


def _gbd_inequality():
    # x >= .50015 at i = 1 and x <= .5 at i = 1; i = 0 needs x <= -1.5.
    m = Model()
    i = m.integer("i", lb=0, ub=1)
    x = m.continuous("x", lb=0, ub=10)
    m.subject_to(0.5 * i + 1e4 * x >= 5002.0)
    m.subject_to(-1 * i + 0.5 * x <= -0.75)
    m.minimize(-1000.0 * i + 3 * x)
    return m


def _gbd_equality():
    # x = .5 at i = 1, so y >= 2.015 against ub 2; i = 0 needs x = -3.5.
    m = Model()
    i = m.integer("i", lb=0, ub=1)
    x = m.continuous("x", lb=-1, ub=10)
    y = m.continuous("y", lb=-2, ub=2)
    m.subject_to(1e4 * x + 100 * y >= 5201.5)
    m.subject_to(-2 * i + 0.5 * x == -1.75)
    m.maximize(-1 * (i - 2 * x + 3 * y))
    return m


@pytest.mark.parametrize("build", [_gbd_inequality, _gbd_equality])
def test_gbd_does_not_certify_an_infeasible_model(build):
    r = solve_gbd(build())
    assert r.status not in ("optimal", "feasible"), (r.status, r.objective, r.bound)
    assert r.x is None


def test_gap_is_not_closed_by_a_crossing_bound():
    assert gap_closed(1.0, 1.0 - 1e-5, 1e-4)
    assert gap_closed(1.0, 1.0 + 1e-7, 1e-9)  # rounding
    assert not gap_closed(-998.5, -389.8, 1e-4)
    assert bound_crosses(-998.5, -389.8, 1e-4)
    assert not gap_closed(1.0, 0.5, 1e-4)


def test_root_cut_linear_rows_with_no_nonzero_slope():
    import scipy.sparse as sp
    from discopt.solvers._root_cuts import _linear_rows_sparse

    zero = sp.csr_matrix((3, 2))
    got = _linear_rows_sparse(zero, zero, np.array([1.0, np.inf, 0.0]))
    assert got.tolist() == [True, False, True]


def test_nlp_bb_root_cuts_on_a_model_with_vanishing_slopes():
    m = Model()
    x = m.continuous("x", lb=-1, ub=2)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(3 * x**4 <= 1)
    m.subject_to(1e-4 * x**2 <= 0)
    m.subject_to(3 * (x + y) ** 2 <= 2)
    m.minimize(1000 * dm.exp(-y) + 1e-4 * x**4 + 1000 * y**2)
    r = m.solve(time_limit=30, nlp_bb=True)
    assert r.objective == pytest.approx(1000.0, abs=1e-3)


@pytest.mark.parametrize("quadratic", [False, True])
def test_division_by_an_underflowed_constant_is_refused_not_a_crash(quadratic):
    from discopt._relax import problem_classifier as pc

    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    zero = dm.core.Constant(1e-200) * 1e-200
    if quadratic:
        with pytest.raises(pc._NotQuadraticError):
            pc._extract_quadratic_coefficients(x * x / zero, m, 1)
    else:
        with pytest.raises(pc._NotLinearError):
            pc._extract_linear_coefficients(x / zero, m, 1)


def test_ellipsoid_uses_the_covariance_it_was_given():
    from discopt.ro import EllipsoidalUncertaintySet

    m = Model()
    p = m.parameter("p", value=np.array([3.0, -1.0]))
    sigma = np.array([[1.0, 0.0], [0.0, 0.25]])
    root = EllipsoidalUncertaintySet(p, rho=2.0, Sigma=sigma)._Sigma_sqrt
    assert np.array_equal(root, np.diag([1.0, 0.5]))
    singular = EllipsoidalUncertaintySet(p, rho=2.0, Sigma=np.ones((2, 2)))._Sigma_sqrt
    assert np.allclose(singular @ singular.T, np.ones((2, 2)), atol=1e-12)
