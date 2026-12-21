"""#2690: three absolute tolerances in the convex-kernel producer were unsound.

* the convexity sign test allowed ``coeff*curv >= -1e-15`` (admitted ``-z**2``);
* the perspective denominator matched the scale within 1e-12 per coefficient
  (``s + 2**-40*w`` with ``w <= 2**40`` read as ``s``);
* linear-row packing dropped coefficients below 1e-13 (``-2**-44*w`` with
  ``w <= 2**28`` dropped, leaving ``x <= 0``).
"""

import numpy as np
import pytest
from discopt import Model
from discopt.solvers._convex_kernel import NotConvexKernel, _csr_from_rows, build_convex_spec


def _square(k):
    m = Model()
    z = m.integer("z", lb=0, ub=2)
    e = m.continuous("e", lb=0, ub=4)
    m.subject_to(e - 2.0 ** (-2 * k) * (2**k * z) ** 2 <= 0)
    m.maximize(1 + e - z)
    return m


def _perspective(k):
    m = Model()
    y = m.binary("y")
    w = m.continuous("w", lb=0, ub=2 ** (k or 40))
    x = m.continuous("x", lb=0, ub=2)
    s = 1 + y
    d = s if k is None else s + 2.0 ** (-k) * w
    m.subject_to(s * (x / d) ** 2 <= 1)
    m.maximize(x - y)
    return m


def _linear(f):
    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    y = m.binary("y")
    w = m.continuous("w", lb=0, ub=2**28)
    m.subject_to(x**2 <= 1)
    m.subject_to((f * 2.0**-16) * x - (f * 2.0**-44) * w <= 0)
    m.maximize(x + y)
    return m


@pytest.mark.parametrize("k", [25, 0])
def test_negatively_signed_square_is_declined(k):
    assert build_convex_spec(_square(k)) is None


def test_correctly_signed_scaled_square_is_accepted():
    m = Model()
    z = m.integer("z", lb=0, ub=2)
    e = m.continuous("e", lb=0, ub=4)
    m.subject_to(2.0**-50 * (2**25 * z) ** 2 - e <= 0)
    m.maximize(z - e)
    assert build_convex_spec(m) is not None


@pytest.mark.parametrize("k", [40, 32])
def test_mismatched_perspective_denominator_is_declined(k):
    assert build_convex_spec(_perspective(k)) is None


def test_genuine_perspective_is_accepted():
    assert build_convex_spec(_perspective(None)) is not None


def test_tiny_numerator_constant_is_declined():
    m = Model()
    y = m.binary("y")
    x = m.continuous("x", lb=0, ub=2)
    s = 1 + y
    m.subject_to(s * ((x + 1e-13) / s) ** 2 <= 1)
    m.maximize(x - y)
    assert build_convex_spec(m) is None


@pytest.mark.parametrize("f", [1, 2])
def test_csr_keeps_every_nonzero(f):
    row = np.zeros(3)
    row[0] = f * 2.0**-16
    row[2] = -f * 2.0**-44
    ptr, cols, vals, rhs = _csr_from_rows([(row, 0.0)], 3)
    assert cols.tolist() == [0, 2]
    assert vals.tolist() == [row[0], row[2]]
    assert rhs.tolist() == [0.0]


def test_csr_refuses_non_finite():
    with pytest.raises(NotConvexKernel):
        _csr_from_rows([(np.array([1.0, np.inf]), 0.0)], 2)
    with pytest.raises(NotConvexKernel):
        _csr_from_rows([(np.array([1.0, 0.0]), np.nan)], 2)


@pytest.mark.parametrize(
    "build,arg,kw,expected",
    [
        (_square, 25, {}, 3.0),
        (_perspective, 40, {}, 2.0),
        (_linear, 1, {"abs_gap_tolerance": 1e-6}, 2.0),
    ],
)
def test_solve_reaches_the_exact_maximum(build, arg, kw, expected, monkeypatch):
    # #2730: an explicit abs_gap_tolerance no longer diverts the #1059 route to the
    # kernel; the route is switched off so these cases still exercise the kernel.
    if "abs_gap_tolerance" in kw:
        monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = build(arg).solve(**kw)
    assert r.bound >= expected - 1e-6
    assert r.objective == pytest.approx(expected, abs=1e-6)
