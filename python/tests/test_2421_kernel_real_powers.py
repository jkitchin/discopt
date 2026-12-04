"""#2421: the kernel producer admits real-exponent powers ``(a*x + b)**p``.

The producer builds the relaxation twice, on a sign-matched probe box and on the real
box, and declines when a row it does not claim differs between them. A power whose
envelope is not registered as a kernel term, or whose emitter writes a different
number of rows on the two boxes (a vertical tangent at ``t = 0`` for ``0 < p < 1``),
made every such model decline. Now every power of one affine original is registered
as an ``AffinePow`` term carrying its real exponent (``term_pexp``), and the 1-D
emitter pads to a fixed row shape under ``keep_row_shape``
(``DISCOPT_KERNEL_REAL_POW``; ``=0`` restores the #2142 producer).

Each model here was declined before the change (measured on the parent commit) and
is now admitted; the kernel's whole solve must agree with the Python tree.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec

pytestmark = pytest.mark.smoke


def _frac_half():
    m = dm.Model("pow_half")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(x * y - 2 * x**0.5 - y)
    m.subject_to(x + y <= 5)
    return m


def _frac_three_halves():
    m = dm.Model("pow_three_halves")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(x * y - x**1.5 + y)
    m.subject_to(x + y >= 1)
    return m


def _neg_square():
    m = dm.Model("pow_neg_two")
    x = m.continuous("x", lb=0.5, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(x * y + x**-2 - y)
    return m


CASES = [(_frac_half, 0.5), (_frac_three_halves, 1.5), (_neg_square, -2.0)]


def _box(m):
    lb = np.concatenate([np.ravel(v.lb) for v in m._variables]).astype(np.float64)
    ub = np.concatenate([np.ravel(v.ub) for v in m._variables]).astype(np.float64)
    return lb, ub


@pytest.fixture(autouse=True)
def _flag_on(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_REAL_POW", "1")


@pytest.mark.parametrize("build,p", CASES)
def test_producer_admits_real_power(build, p):
    m = build()
    spec = build_spatial_kernel_spec(m, bounds=_box(m))
    assert spec is not None
    assert np.array_equal(spec["term_pexp"][spec["term_kind"] == 4], [p])


@pytest.mark.parametrize("build,p", CASES)
def test_kernel_solve_matches_python_tree(build, p, monkeypatch):
    r_k = build().solve(time_limit=60)
    assert r_k.algorithm_route.startswith("native-spatial")
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    r_p = build().solve(time_limit=60)
    assert not r_p.algorithm_route.startswith("native-spatial")
    assert r_k.status == r_p.status == "optimal"
    assert r_k.objective == pytest.approx(r_p.objective, abs=1e-5, rel=1e-6)
    # The kernel's bound is valid against the Python tree's certified optimum.
    assert r_k.bound <= r_p.objective + 1e-6 * max(1.0, abs(r_p.objective))


def test_pole_in_box_still_declines():
    """A negative power whose base straddles 0 has a pole in the box: no envelope."""
    m = dm.Model("pole")
    x = m.continuous("x", lb=-1.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(x * y + (x + 2) ** -1 + (x - 0.5) ** -2)
    assert build_spatial_kernel_spec(m, bounds=_box(m)) is None


@pytest.mark.parametrize("build,p", CASES)
def test_opt_out_restores_the_2142_producer(build, p, monkeypatch):
    """``=0``: only a negative integer power is recorded, without row padding. All
    three models decline, as each did on the parent commit (measured)."""
    monkeypatch.setenv("DISCOPT_KERNEL_REAL_POW", "0")
    m = build()
    assert build_spatial_kernel_spec(m, bounds=_box(m)) is None
