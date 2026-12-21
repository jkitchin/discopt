"""#2780: a symbolic ``expm1`` keeps its digits near zero.

``discopt.np.expm1`` used to build ``exp(z) - 1``. That rounds ``exp(z)`` near 1
before subtracting, so a row dividing the difference by ``h**2`` was wrong by more
than its own limit, ``verify_point`` shared the error, and ``Model.solve`` certified
an infeasible point.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import discopt.np as dnp
import numpy as np
import pytest
from discopt import Model
from discopt._relax.convexity import interval as iv
from discopt._rust import model_to_repr
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling.core import FunctionCall
from discopt.validation.feasibility import verify_point

SMALL = [s * v for v in (1e-300, 1e-17, 1e-13, 1e-8, 1e-5, 1e-3, 0.3, 0.999) for s in (1, -1)]
LARGE = [1.0, -1.0, 1.001, -1.001, 5.0, -5.0, 40.0, -40.0, 700.0, -745.0, -1e6, -1e300]


def _row(x):
    h = 1e-8
    z = h * x
    return (dnp.expm1(z) - z) / (h * h)


def _model():
    m = Model()
    b = m.binary("b")
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(x >= b)
    m.subject_to(_row(x) <= 0.4)
    m.maximize(b)
    return m


@pytest.mark.smoke
@pytest.mark.parametrize("shape", [(), (2,)], ids=["scalar", "array"])
def test_symbolic_expm1_matches_math_expm1_with_its_derivatives(shape):
    """Value, gradient and curvature on the tape, and the value in the Rust IR."""
    m = Model()
    x = m.continuous("x", shape, lb=-1e301, ub=1e301)
    e = dnp.expm1(x)
    assert isinstance(e, FunctionCall) and e.func_name == "expm1"
    m.subject_to((e if shape == () else dm.sum(e)) <= 0.0)
    m.minimize(0.0 * (x if shape == () else x[0]))
    ev, rust = make_evaluator(m), model_to_repr(m)
    k = max(1, int(np.prod(shape)))
    checks = 0
    for a in SMALL + LARGE:
        pt = np.full(k, float(a))
        want, slope = k * math.expm1(a), math.exp(a)
        values = [float(ev.evaluate_constraints(pt)[0])]
        if shape == ():  # the Rust scalar evaluator has no array reductions
            values.append(rust.evaluate_constraint(0, pt))
        for got in values:
            assert got == pytest.approx(want, rel=4e-15, abs=0.0), a
            checks += 1
        grad = np.asarray(ev.evaluate_jacobian(pt)).ravel()
        hess = np.asarray(ev.evaluate_lagrangian_hessian(pt, 0.0, np.ones(1)))
        assert grad == pytest.approx(np.full(k, slope), rel=1e-14, abs=1e-300), a
        assert np.diag(hess) == pytest.approx(np.full(k, slope), rel=1e-14, abs=1e-300), a
        checks += 2
    assert checks == (4 if shape == () else 3) * len(SMALL + LARGE)


@pytest.mark.smoke
def test_verify_point_rejects_the_infeasible_point():
    assert not verify_point(_model(), np.array([1.0, 1.0])).ok
    assert verify_point(_model(), np.array([0.0, 0.5])).ok


@pytest.mark.smoke
@pytest.mark.parametrize("opts", [{}, {"pounce_options": {"constr_viol_tol": 1e-10}}])
@pytest.mark.filterwarnings("ignore:ipopt_options/pounce_options keep")
def test_certified_optimum_is_feasible(opts):
    r = _model().solve(threads=1, time_limit=30, **opts)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.0, abs=1e-6)
    x = float(r.x["x"])
    assert float(r.x["b"]) == pytest.approx(0.0, abs=1e-6)
    assert float(_row(np.float64(x))) <= 0.4 + 1e-6


@pytest.mark.unit
def test_interval_enclosure_holds_the_reference_value():
    mp = pytest.importorskip("mpmath")
    checks = 0
    with mp.workdps(400):
        for a in SMALL + LARGE:
            r = iv.expm1(iv.Interval.point(float(a)))
            assert mp.mpf(float(r.lo)) <= mp.expm1(mp.mpf(a)) <= mp.mpf(float(r.hi)), a
            assert float(r.lo) >= -1.0
            checks += 1
    assert checks == len(SMALL + LARGE)


@pytest.mark.unit
def test_expm1_takes_the_routes_exp_minus_one_takes():
    """An opaque atom would decline both native kernels ``exp(t) - 1`` reaches."""
    from discopt._relax.spatial_producer import build_spatial_kernel_spec
    from discopt.solvers._convex_kernel import build_convex_spec

    for f in (lambda t: dm.exp(t) - 1.0, dm.expm1):
        m = Model()
        x = m.continuous("x", 3, lb=-1, ub=2)
        m.subject_to(x[0] * x[1] - x[2] * f(x[1]) >= 0.3)
        m.minimize(x[0] * x[2] - x[1])
        reasons: list[str] = []
        assert build_spatial_kernel_spec(m, reasons=reasons) is not None, reasons
        r = m.solve(time_limit=30)
        assert r.status == "optimal" and r.objective == pytest.approx(-4.0, abs=1e-4)

        c = Model()
        y = c.continuous("y", 2, lb=-2, ub=3)
        b = c.binary("b")
        c.subject_to(f(y[0]) + y[1] <= 4 + b)
        c.maximize(y[0] + y[1] - 0.3 * b)
        assert build_convex_spec(c) is not None


@pytest.mark.unit
def test_rust_sigmoid_keeps_its_lower_tail():
    """The same cancellation: ``0.5 + 0.5*tanh(x/2)`` is exactly 0 at ``x = -40``."""
    m = Model()
    x = m.continuous("x", lb=-1000, ub=1000)
    m.subject_to(dm.sigmoid(x) <= 0.0)
    m.minimize(x)
    rust = model_to_repr(m)
    for a in (-700.0, -100.0, -40.0, -1.0, 0.0, 1.0, 40.0):
        want = math.exp(a) / (1.0 + math.exp(a)) if a < 0 else 1.0 / (1.0 + math.exp(-a))
        assert rust.evaluate_constraint(0, np.array([a])) == pytest.approx(want, rel=1e-14)
