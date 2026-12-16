"""Python reverse-AD FBBT treats ``x * x`` as ``x ** 2``, like the Rust rule.

ce2e5f7aa graduated ``DISCOPT_FBBT_SQUARE_MUL`` in the Rust FBBT, so ``x * x <= 4``
on ``[-3, 3]`` tightens to ``[-2, 2]`` there, while the Python reverse pass
(``interval_ad_reverse.tighten_box``, behind ``presolve_reverse_ad``) kept the
product rule and abstained, which broke
``discopt_benchmarks/tests/test_interval_ad_reverse_regression.py::
test_parity_with_rust_fbbt_on_squared_constraint``. These tests pin the rule,
the ``=0`` opt-out, and soundness (no feasible point is ever cut).
"""

import numpy as np
import pytest
from discopt import Model
from discopt._relax.convexity.interval import Interval
from discopt._relax.convexity.interval_ad_reverse import tighten_box

INF = np.float64(np.inf)


def _box(lb, ub, lo, hi):
    m = Model()
    x = m.continuous("x", lb=lb, ub=ub)
    e = x * x
    b = tighten_box([(e, Interval(np.float64(lo), np.float64(hi)))], m, max_iter=20)[x]
    return float(np.asarray(b.lo)), float(np.asarray(b.hi))


def test_square_mul_tightens_straddling_box(monkeypatch):
    monkeypatch.delenv("DISCOPT_FBBT_SQUARE_MUL", raising=False)
    lo, hi = _box(-3.0, 3.0, -INF, 4.0)
    assert lo == pytest.approx(-2.0, abs=1e-12) and lo <= -2.0
    assert hi == pytest.approx(2.0, abs=1e-12) and hi >= 2.0


def test_square_mul_opt_out_keeps_product_rule(monkeypatch):
    monkeypatch.setenv("DISCOPT_FBBT_SQUARE_MUL", "0")
    assert _box(-3.0, 3.0, -INF, 4.0) == (-3.0, 3.0)


def test_square_mul_matches_power_two(monkeypatch):
    monkeypatch.delenv("DISCOPT_FBBT_SQUARE_MUL", raising=False)
    m = Model()
    x = m.continuous("x", lb=-3.0, ub=3.0)
    mul = tighten_box([(x * x, Interval(-INF, np.float64(4.0)))], m, max_iter=20)[x]
    pw = tighten_box([(x**2, Interval(-INF, np.float64(4.0)))], m, max_iter=20)[x]
    assert float(np.asarray(mul.lo)) == float(np.asarray(pw.lo))
    assert float(np.asarray(mul.hi)) == float(np.asarray(pw.hi))


def test_square_mul_never_cuts_a_feasible_point(monkeypatch):
    monkeypatch.delenv("DISCOPT_FBBT_SQUARE_MUL", raising=False)
    rng = np.random.default_rng(2491)
    checked = 0
    for _ in range(300):
        a, b = np.sort(rng.uniform(-10, 10, 2))
        t_lo, t_hi = np.sort(rng.uniform(-5, 60, 2))
        if rng.random() < 0.3:
            t_lo = -INF
        lo, hi = _box(a, b, t_lo, t_hi)
        for xv in rng.uniform(a, b, 40):
            if t_lo <= xv * xv <= t_hi:
                assert lo <= xv <= hi, (a, b, t_lo, t_hi, xv, lo, hi)
                checked += 1
    assert checked > 1000, checked
