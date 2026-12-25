"""The Python spatial builder rounds its product boxes, the log-space form of a product
and the objective floor outward (#2610): each has to hold every point of the model."""

import math
import random
from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.milp_relaxation import _extract_positive_product
from discopt._relax.separable_poly_bound import _structure, float_minorant
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.uniform_relax import _interval_mul

pytestmark = pytest.mark.smoke


def test_a_product_box_holds_the_exact_products():
    rng = random.Random(1)
    inexact = 0
    for _ in range(2000):
        a, b = (sorted(rng.uniform(-3, 3) for _ in range(2)) for _ in range(2))
        lo, hi = _interval_mul(tuple(a), tuple(b))
        for x in a:
            for y in b:
                assert Fraction(lo) <= Fraction(x) * Fraction(y) <= Fraction(hi)
                inexact += Fraction(x) * Fraction(y) != Fraction(x * y)
    assert inexact > 1000
    assert _interval_mul((0.0, 2.0), (0.0, math.inf)) == (0.0, math.inf)


def test_the_column_of_a_partial_product_holds_its_corner():
    m = dm.Model("p")
    x, y, z = (m.continuous(n, lb=0.1, ub=0.3) for n in "xyz")
    m.minimize(x * y * z)
    s = build_spatial_kernel_spec(m)
    assert s is not None
    ptr, cols = s["blf_a_ptr"], s["blf_a_cols"]
    first = next(k for k in range(len(s["blf_w"])) if ptr[k + 1] - ptr[k] == 1 and cols[ptr[k]] < 3)
    w = int(s["blf_w"][first])
    assert Fraction(float(s["global_lo"][w])) <= Fraction(0.1) ** 2
    assert Fraction(float(s["global_hi"][w])) >= Fraction(0.3) ** 2


def test_the_coefficient_of_a_positive_product_is_enclosed():
    m = dm.Model("c")
    x, y = (m.continuous(n, lb=0.1, ub=3) for n in "xy")
    box = np.full(2, 0.1), np.full(2, 3.0)
    (lo, hi), powers = _extract_positive_product((0.1 * x) * (0.3 * y) * y, m, 2, *box)
    assert powers == {0: 1.0, 1: 2.0}
    assert Fraction(lo) < Fraction(0.1) * Fraction(0.3) < Fraction(hi)
    assert _extract_positive_product((0.5 * x) * (3 * y), m, 2, *box)[0] == (1.5, 1.5)


def test_the_log_space_form_holds_the_sum_of_the_logarithms():
    """``s = sum a_j z_j`` with ``z_j`` the box of ``ln x_j``."""
    m = dm.Model("log")
    x, y, z = (m.continuous(n, lb=0.1, ub=3) for n in "xyz")
    m.minimize(x**0.5 * y**1.5 * z)
    s = build_spatial_kernel_spec(m)
    lo, hi = s["global_lo"], s["global_hi"]
    logs = [k for k in range(3, 8) if abs(lo[k] - math.log(0.1)) < 1e-9]
    assert len(logs) == 3
    for k in logs:
        assert lo[k] < math.log(0.1) and hi[k] > math.log(3.0)
    total = [k for k in range(3, 9) if abs(lo[k] - 3 * math.log(0.1)) < 1e-9]
    assert len(total) == 1
    for end, out in ((lo, 1), (hi, -1)):
        exact = sum(Fraction(a) * Fraction(float(end[k])) for a, k in zip((0.5, 1.5, 1.0), logs))
        assert out * (exact - Fraction(float(end[total[0]]))) >= 0


def test_the_objective_floor_is_below_the_objective():
    rng = random.Random(7)
    inexact = checked = 0
    for k in range(60):
        a, b, c, d, g = (rng.uniform(-v, v) for v in (3.0, 1e4, 0.7, 11.0, 0.3))
        m = dm.Model("f")
        lo, hi = [(-9.0, 9.0), (0.0, 9.0), (-9.0, 0.0)][k % 3]
        x, y = m.continuous("x", lb=lo, ub=hi), m.continuous("y", lb=lo, ub=hi)
        m.minimize((a * x + b) ** 2 + c * (x + d) * y + g * x)
        const, uni = float_minorant(m, 1.0, np.full(2, lo), np.full(2, hi))
        inexact += any(
            Fraction(float(v)) != v for row in _structure(m, 1.0)[1].values() for v in row
        )
        for _ in range(30):
            px = rng.uniform(lo, hi)
            for py in (px, -px):
                if not lo <= py <= hi:
                    continue
                fx, fy = Fraction(px), Fraction(py)
                f = (Fraction(a) * fx + Fraction(b)) ** 2
                f += Fraction(c) * (fx + Fraction(d)) * fy + Fraction(g) * fx
                q = Fraction(const) + sum(
                    Fraction(v) * (fx, fy)[j] ** p
                    for j, row in uni.items()
                    for p, v in enumerate(row)
                )
                assert q <= f, k
                checked += 1
    assert checked > 1000 and inexact > 50


@pytest.mark.parametrize("ub", [0.03, 0.1])
@pytest.mark.parametrize("scale", [1e-22, 1e-29])
def test_an_atom_past_1e20_does_not_empty_the_box(ub, scale):
    """``exp(1/y)`` is above 1e20 near the optimum, and 1e20 is the LP layer's infinity.

    The kernel read the column's open upper end as the number 1e20, called every box
    with ``exp(1/y) > 1e20`` empty, and certified the start point: ``optimal`` at -9.161
    for ``ub = 0.03``, ``scale = 1e-22``. ``y = 0.005`` satisfies the row for every
    ``x`` and ``z``, so the optimum is that of ``2x - 2.5z + xz``: -9.4.

    A longer limit gives the start search time to hit -9.4 by itself and hides the
    fault, so the limit is short and only what is claimed is asserted.
    """
    m = dm.Model("pole")
    y = m.continuous("y", lb=0.0, ub=ub)
    z = m.continuous("z", lb=0.1, ub=4.0)
    x = m.continuous("x", lb=0.1, ub=4.0)
    m.subject_to(scale * dm.exp(1 / y) >= x * z)
    m.minimize(2 * x - 2.5 * z + 1e4 * (y - 0.005) ** 2 + x * z)
    r = m.solve(time_limit=3, gap_tolerance=1e-3)
    assert r.status != "infeasible"
    assert r.bound is None or r.bound <= -9.4 + 1e-6


def test_a_column_that_must_pass_1e20_is_not_fixed_there():
    """The root box puts ``exp(1/y)`` above 1e20: that is no fixing at 1e20.

    Presolve substituted ``w = 1e20``, which turned the row into ``x*z <= 0.01`` and
    certified -2.6443. The optimum is at ``(y, z, x) = (0.0166, 0.1, 4)``.
    """
    m = dm.Model("pole")
    y = m.continuous("y", lb=0.0, ub=0.0166)
    z = m.continuous("z", lb=0.1, ub=4.0)
    x = m.continuous("x", lb=0.1, ub=4.0)
    m.subject_to(1e-22 * dm.exp(1 / y) >= x * z)
    m.minimize(-0.791456 * x - 0.690015 * z - 0.977717 * y + x * z)
    r = m.solve(time_limit=1)
    best = -0.791456 * 4 - 0.0690015 - 0.977717 * 0.0166 + 0.4
    assert r.status != "infeasible"
    assert r.bound is None or r.bound <= best + 1e-6
