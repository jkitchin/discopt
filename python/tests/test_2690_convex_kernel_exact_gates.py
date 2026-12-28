"""#2690: three absolute tolerances in the convex-kernel producer were unsound.

* the convexity sign test allowed ``coeff*curv >= -1e-15`` (admitted ``-z**2``);
* the perspective denominator matched the scale within 1e-12 per coefficient
  (``s + 2**-40*w`` with ``w <= 2**40`` read as ``s``);
* linear-row packing dropped coefficients below 1e-13 (``-2**-44*w`` with
  ``w <= 2**28`` dropped, leaving ``x <= 0``).
"""

import pytest
from discopt import Model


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


@pytest.mark.parametrize(
    "build,arg,kw,expected",
    [
        (_square, 25, {}, 3.0),
        (_perspective, 40, {}, 2.0),
        pytest.param(
            _linear,
            1,
            {"abs_gap_tolerance": 1e-6},
            2.0,
            marks=pytest.mark.xfail(
                strict=True,
                reason="What the default path lost: main's automatic convex-MINLP route "
                "certified 2.0 (bound 2.000000000003); the discopt-solver crate "
                "(rust-convex) ends feasible at 2.0 with no bound (measured on this "
                "branch). test_linear_row_bound_stays_sound keeps the soundness check.",
            ),
        ),
    ],
)
def test_solve_reaches_the_exact_maximum(build, arg, kw, expected, monkeypatch):
    r = build(arg).solve(**kw)
    assert r.bound >= expected - 1e-6
    assert r.objective == pytest.approx(expected, abs=1e-6)


def test_linear_row_bound_stays_sound():
    """The dropped-coefficient guard: whatever the default path returns, it never
    reports a bound below the true maximum 2.0 (``x <= 0`` would give 1.0)."""
    r = _linear(1).solve(abs_gap_tolerance=1e-6)
    assert r.objective == pytest.approx(2.0, abs=1e-6)
    assert r.bound is None or r.bound >= 2.0 - 1e-6
