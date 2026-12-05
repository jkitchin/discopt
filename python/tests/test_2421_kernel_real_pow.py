"""#2421: real-exponent powers of an affine single-column base reach the native kernel.

``w = (c*x + k)**p`` built by ``_build_power`` with ``p`` a non-integer (``x**0.6``,
``x**1.5``) or a negative integer had no kernel term: its 4 ``_emit_1d`` rows fell to
the fixed rows, differed between the producer's probe box and the real box, and
declined the whole model (37 of the #2421 instances). Under ``DISCOPT_KERNEL_REAL_POW``
the producer claims those rows as an ``AffinePow`` term (kind 4) whose real exponent
travels in ``term_pexp``; the Rust row fixtures are in ``mccormick_patch.rs``.

Both producer builds also hold a placeholder (``keep_tangent_shape``) where
``_emit_1d`` emits no row on one box only: a vertical tangent (``t**0.6`` at
``t = 0``) and a degenerate (fixed) base box. The kernel leaves the same slots empty.
"""

from __future__ import annotations

import discopt._relax.spatial_producer as sp
import discopt._relax.uniform_relax as ur
import discopt.modeling as dm
import numpy as np
import pytest
import scipy.optimize as sopt
import scipy.sparse as sps

FLAG = "DISCOPT_KERNEL_REAL_POW"

# min 2x - x**1.5 over [0, 5] (concave: endpoint x = 5) plus 0.3y - y**0.6 over
# [0, 9] (convex: stationary at y = 2**2.5, value -0.4 * 2**1.5).
SMALL_OPT = (10.0 - 5.0**1.5) + (-0.4 * 2.0**1.5)


def _small():
    m = dm.Model("realpow_small")
    x = m.continuous("x", lb=0, ub=5)
    y = m.continuous("y", lb=0, ub=9)
    m.minimize(2 * x - x**1.5 + 0.3 * y - y**0.6)
    return m


def _spy_builds(monkeypatch):
    builds = []
    orig = ur.build_uniform_relaxation

    def spy(*a, **k):
        rel = orig(*a, **k)
        builds.append(rel)
        return rel

    monkeypatch.setattr(ur, "build_uniform_relaxation", spy)
    return builds


def test_flag_defaults_on_and_opts_out(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert sp._real_pow_enabled() is True
    assert sp.build_spatial_kernel_spec(_small()) is not None
    # ``=0``: the atoms' box-dependent rows are unclaimed fixed rows -> decline, and
    # no ``term_pexp`` is emitted on any spec.
    monkeypatch.setenv(FLAG, "0")
    assert sp._real_pow_enabled() is False
    assert sp.build_spatial_kernel_spec(_small()) is None


def test_relaxation_records_the_atoms():
    rel = ur.build_uniform_relaxation(_small())
    specs = sorted((v, c, k, p) for (_w, v, c, k, p) in rel.affine_real_pow_kernel_specs)
    assert specs == [(0, 1.0, 0.0, 1.5), (1, 1.0, 0.0, 0.6)]
    # Positive integer powers are not recorded (monomials / affine squares).
    m = dm.Model("ints")
    x = m.continuous("x", lb=1, ub=3)
    m.minimize(x**3 + (2 * x - 1) ** 2 + x**-1)
    rel = ur.build_uniform_relaxation(m)
    assert [p for (*_r, p) in rel.affine_real_pow_kernel_specs] == [-1.0]


def test_flag_on_emits_real_exponent_terms(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    builds = _spy_builds(monkeypatch)
    spec = sp.build_spatial_kernel_spec(_small())
    assert spec is not None
    kind4 = spec["term_kind"] == 4
    assert int(kind4.sum()) == 2
    assert sorted(spec["term_pexp"][kind4].tolist()) == [0.6, 1.5]
    assert len(spec["term_pexp"]) == len(spec["term_kind"])
    # y**0.6 at y in [0, 9]: the tangent at t = 0 is vertical, dropped on the real
    # box only; the placeholder keeps the row count equal to the probe build's.
    probe, real = builds
    assert probe.shape_placeholder_rows == []
    assert len(real.tangent_placeholder_rows) == 1
    assert probe.model._A_ub.shape == real.model._A_ub.shape


def test_keep_tangent_shape_holds_rows_and_leaves_the_lp_unchanged():
    m = _small()
    plain = ur.build_uniform_relaxation(m)
    shaped = ur.build_uniform_relaxation(m, keep_tangent_shape=True)
    assert plain.tangent_placeholder_rows == []
    ph = shaped.tangent_placeholder_rows
    assert len(ph) == 1 and ph == shaped.shape_placeholder_rows
    A0 = sps.csr_matrix(plain.model._A_ub)
    A1 = sps.csr_matrix(shaped.model._A_ub)
    b0 = np.asarray(plain.model._b_ub).ravel()
    b1 = np.asarray(shaped.model._b_ub).ravel()
    assert A1.shape[0] == A0.shape[0] + len(ph)
    assert all(A1.getrow(r).nnz == 0 and b1[r] == 0.0 for r in ph)
    keep = np.setdiff1d(np.arange(A1.shape[0]), ph)
    assert (A1[keep] != A0).nnz == 0
    np.testing.assert_array_equal(b1[keep], b0)


def test_fixed_base_holds_four_placeholders(monkeypatch):
    """A base fixed on the real box (presolve does this) emits no ``_emit_1d`` row
    there; the probe box emits 4. Under the flag both builds keep the same rows."""
    monkeypatch.setenv(FLAG, "1")
    m = _small()
    builds = _spy_builds(monkeypatch)
    spec = sp.build_spatial_kernel_spec(m, bounds=(np.array([2.0, 0.0]), np.array([2.0, 9.0])))
    assert spec is not None
    probe, real = builds
    assert probe.shape_placeholder_rows == []
    # 4 for x**1.5 at the fixed x, 1 for y**0.6's vertical tangent.
    assert len(real.tangent_placeholder_rows) == 5


def test_placeholder_outside_an_affine_pow_term_declines(monkeypatch):
    """Only ``AffinePow`` is known to leave a dropped ``_emit_1d`` row out on the
    kernel side; a placeholder in any other term's rows declines.

    Pinned to ``DISCOPT_KERNEL_LINFORM_UNI=0``: under it (default ON since #2421's
    later panel) ``sqrt`` is a ``UniTerm``, which leaves the same slot empty, and the
    model is admitted (last assertion)."""
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("DISCOPT_KERNEL_LINFORM_UNI", "0")
    m = dm.Model("sqrt_fixed")
    x = m.continuous("x", lb=1, ub=9)
    z = m.continuous("z", lb=0, ub=9)
    m.subject_to(z >= dm.sqrt(x))
    m.minimize(z - 0.1 * x)
    fixed = (np.array([4.0, 0.0]), np.array([4.0, 9.0]))
    builds = _spy_builds(monkeypatch)
    assert sp.build_spatial_kernel_spec(m, bounds=fixed) is None
    assert builds[-1].tangent_placeholder_rows  # the decline is the guard, not a mismatch
    monkeypatch.setenv("DISCOPT_KERNEL_LINFORM_UNI", "1")
    assert sp.build_spatial_kernel_spec(m, bounds=fixed) is not None


def test_singular_tangent_declines_a_vertical_tangent(monkeypatch):
    """Under ``singular_tangent`` the cold build re-anchors the vertical tangent at an
    interior point the kernel does not reproduce: decline, as for ``sqrt``."""
    from discopt import solver_tuning

    monkeypatch.setenv(FLAG, "1")
    tuning = solver_tuning.current().replace(singular_tangent=True, singular_tangent_lazy=False)
    token = solver_tuning.set_current(tuning)
    try:
        assert sp.build_spatial_kernel_spec(_small()) is None
        # A base box away from 0 has no vertical tangent: admitted under it too.
        box = (np.array([0.0, 1.0]), np.array([5.0, 9.0]))
        assert sp.build_spatial_kernel_spec(_small(), bounds=box) is not None
    finally:
        solver_tuning.reset_current(token)


def test_kernel_root_lp_is_the_cold_build_lp(monkeypatch):
    """Root LP of the kernel (propagation off) = the cold build's LP at the same box."""
    from discopt import _rust
    from discopt.solver_tuning import current

    monkeypatch.setenv(FLAG, "1")
    m = _small()
    spec = sp.build_spatial_kernel_spec(m)
    assert spec is not None
    for k in [k for k in spec if k.startswith("meta_")]:
        spec.pop(k)
    res = _rust.solve_spatial_tree_py(
        **spec, max_nodes=1, run_propagation=False, run_obbt=False, time_limit_s=30.0
    )
    rel = ur.build_uniform_relaxation(
        m,
        rlt_lineq=bool(current().rlt_lineq),
        rlt_ineq=bool(current().rlt_ineq),
        skip_separable_floor=True,
        skip_convex_lift=True,
    )
    lp = rel.model
    bnds = np.asarray(lp._bounds, dtype=float)
    r = sopt.linprog(
        np.asarray(lp._c, dtype=float).ravel(),
        A_ub=sps.csr_matrix(lp._A_ub),
        b_ub=np.asarray(lp._b_ub, dtype=float).ravel(),
        bounds=list(zip(bnds[:, 0], bnds[:, 1])),
        method="highs",
    )
    assert r.status == 0
    assert rel.obj_offset == 0.0
    assert res["root_bound"] == pytest.approx(r.fun, abs=1e-7)


def test_kernel_certifies_the_small_model(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    res = sp.solve_with_native_kernel(_small(), max_nodes=20000, time_limit_s=60.0)
    assert res is not None and res["status"] == "optimal"
    assert res["incumbent"] == pytest.approx(SMALL_OPT, abs=1e-5)
    assert res["bound"] <= SMALL_OPT + 1e-6
    assert res["bound"] == pytest.approx(SMALL_OPT, abs=1e-4)


def test_solve_routes_to_the_kernel_and_agrees(monkeypatch):
    """End to end: ``Model.solve`` gives the same certified optimum on either arm."""
    out = {}
    for arm in ("0", "1"):
        monkeypatch.setenv(FLAG, arm)
        r = _small().solve(time_limit=60)
        assert r.status == "optimal", (arm, r.status)
        out[arm] = r
        assert r.objective == pytest.approx(SMALL_OPT, abs=1e-5)
    assert out["0"].algorithm_route.startswith("spatial-bb")
    assert out["1"].algorithm_route.startswith("native-spatial")
