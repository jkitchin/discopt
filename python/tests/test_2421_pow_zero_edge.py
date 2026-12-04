"""#2421: a positive real power over a base box ``[0, hi]``, and the log-space band
decided on the producer's real box.

``_pow_bounds`` enclosed ``t**e`` (``e > 0`` non-integer) on ``[0, hi]`` as
``(-inf, inf)``: the aux was a free column, a product with it had no McCormick rows,
and the native-kernel producer declined the model for the free lifted column. Under
``DISCOPT_POW_ZERO_EDGE`` the enclosure is the exact ``[0, hi**e]``.

The log-space band (``_emit_logspace_band``) needs every factor strictly positive.
The producer's probe box always is, its real box need not be, so the band was in
one build only (a shape decline). Under ``DISCOPT_KERNEL_LINFORM_UNI`` both builds
decide it on the real box (``logspace_box``).
"""

from __future__ import annotations

import itertools

import discopt._relax.spatial_producer as sp
import discopt._relax.uniform_relax as ur
import discopt.modeling as dm
import numpy as np
import pytest
import scipy.optimize as sopt
import scipy.sparse as sps

EDGE = "DISCOPT_POW_ZERO_EDGE"
UNI = "DISCOPT_KERNEL_LINFORM_UNI"


@pytest.fixture(autouse=True)
def _flags_off(monkeypatch):
    # Default ON since the section-5 panel; each test sets the arm.
    for f in (EDGE, UNI, "DISCOPT_KERNEL_ODD_POW_HULL", "DISCOPT_KERNEL_SUBBOX_PROBE"):
        monkeypatch.setenv(f, "0")
    # ``DISCOPT_KERNEL_POLE_AUX`` (section 123.7) admits the zero-edge box on its own.
    monkeypatch.setenv("DISCOPT_KERNEL_POLE_AUX", "0")


def test_pow_zero_edge_default_on(monkeypatch):
    monkeypatch.delenv(EDGE, raising=False)
    assert ur._pow_zero_edge_enabled()


def _band_zero_model():
    # The log-space band on x**0.5 * y**1.5 * z, with x's lower bound 0.
    m = dm.Model("band_zero")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=1, ub=3)
    z = m.continuous("z", lb=0.2, ub=2)
    m.subject_to(x + y + z <= 6)
    m.minimize(-(x**0.5) * y**1.5 * z + 0.3 * x)
    return m


def _true_min(m, n=41):
    """Grid minimum of the band model over its feasible box (an upper bound on the
    optimum, so a valid lower bound must not exceed it)."""
    best = np.inf
    for x, y, z in itertools.product(
        np.linspace(0, 4, n), np.linspace(1, 3, n), np.linspace(0.2, 2, n)
    ):
        if x + y + z <= 6:
            best = min(best, -(x**0.5) * y**1.5 * z + 0.3 * x)
    return best


def _lp_bound(rel):
    lp = rel.model
    bnds = np.asarray(lp._bounds, dtype=float)
    r = sopt.linprog(
        np.asarray(lp._c, dtype=float).ravel(),
        A_ub=sps.csr_matrix(lp._A_ub),
        b_ub=np.asarray(lp._b_ub, dtype=float).ravel(),
        bounds=[(a if np.isfinite(a) else None, b if np.isfinite(b) else None) for a, b in bnds],
        method="highs",
    )
    return r


@pytest.mark.parametrize("e", [0.5, 1.5, 0.3, 2.5])
def test_pow_bounds_on_a_zero_edge(monkeypatch, e):
    assert ur._pow_bounds(0.0, 4.0, e) == (-np.inf, np.inf)
    neg_off = ur._pow_bounds(0.0, 4.0, -e)
    monkeypatch.setenv(EDGE, "1")
    lo, hi = ur._pow_bounds(0.0, 4.0, e)
    assert lo == 0.0 and 4.0**e <= hi <= 4.0**e * (1 + 1e-12)
    assert ur._pow_bounds(0.0, 0.0, e) == (0.0, 0.0)
    # Every sampled value lies in the enclosure.
    t = np.linspace(0.0, 4.0, 1001)
    assert ((t**e >= lo) & (t**e <= hi)).all()
    # A base below 0 keeps the legacy enclosure (``t**e`` undefined there), and a
    # negative exponent is the pole rule's, unchanged.
    assert ur._pow_bounds(-1.0, 4.0, e) == (-np.inf, np.inf)
    assert ur._pow_bounds(0.0, 4.0, -e) == neg_off


def test_zero_edge_power_aux_is_bounded_and_the_lp_is_valid(monkeypatch):
    m = _band_zero_model()
    off = ur.build_uniform_relaxation(m)
    off_free = np.isinf(np.asarray(off.model._bounds, dtype=float)).any(axis=1)
    assert off_free.any()  # the x**0.5 aux (and its product) is free
    monkeypatch.setenv(EDGE, "1")
    on = ur.build_uniform_relaxation(m)
    assert not np.isinf(np.asarray(on.model._bounds, dtype=float)).any()
    r_on, r_off = _lp_bound(on), _lp_bound(off)
    assert r_on.status == 0 and r_off.status == 0
    best = _true_min(m)
    # Sound (no bound above a feasible value) and at least as tight as OFF.
    assert r_on.fun + on.obj_offset <= best + 1e-7
    assert r_on.fun + on.obj_offset >= r_off.fun + off.obj_offset - 1e-9


def test_logspace_box_decides_the_band(monkeypatch):
    m = _band_zero_model()
    probe = (np.array([1.0, 1.0, 0.2]), np.array([4.0, 3.0, 2.0]))
    real = (np.array([0.0, 1.0, 0.2]), np.array([4.0, 3.0, 2.0]))
    kw = {"keep_row_shape": True, "keep_tangent_shape": True}
    with_band = ur.build_uniform_relaxation(m, box=probe, **kw)
    real_rel = ur.build_uniform_relaxation(m, box=real, **kw)
    decided = ur.build_uniform_relaxation(m, box=probe, logspace_box=real, **kw)
    assert with_band.model._A_ub.shape[1] > real_rel.model._A_ub.shape[1]
    assert decided.model._A_ub.shape == real_rel.model._A_ub.shape
    # A real box where every factor is positive keeps the band.
    same = ur.build_uniform_relaxation(m, box=probe, logspace_box=probe, **kw)
    assert (sps.csr_matrix(same.model._A_ub) != sps.csr_matrix(with_band.model._A_ub)).nnz == 0


def test_band_zero_model_is_admitted_with_both_flags(monkeypatch):
    m = _band_zero_model()
    monkeypatch.setenv(UNI, "1")
    assert sp.build_spatial_kernel_spec(m) is None  # free x**0.5 aux
    monkeypatch.setenv(EDGE, "1")
    assert sp.build_spatial_kernel_spec(m) is not None


def test_solve_agrees_on_either_arm(monkeypatch):
    out = {}
    for arm in ("0", "1"):
        monkeypatch.setenv(EDGE, arm)
        monkeypatch.setenv(UNI, arm)
        r = _band_zero_model().solve(time_limit=60)
        assert r.status == "optimal", (arm, r.status)
        out[arm] = r
    assert out["1"].algorithm_route.startswith("native-spatial"), out["1"].algorithm_route
    assert out["0"].objective == pytest.approx(out["1"].objective, abs=1e-5)
    assert out["1"].objective <= _true_min(_band_zero_model()) + 1e-6
