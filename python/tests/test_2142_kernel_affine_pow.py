"""#2142: negative integer powers of an affine single-column base reach the native kernel.

``w = (c*x + k)**p`` with ``p < 0`` (the hull eps-perspective's ``1/yhat``) is relaxed
by ``_emit_1d``; the kernel regenerates the same 4 rows per box as an ``AffinePow``
term (kind 4, ``mccormick_patch::Univariate::Pow``; its row fixtures are Rust tests).
The producer compares its probe-box and real-box builds row for row, so both builds
hold a vacuous placeholder wherever a row is dropped (``keep_row_shape``), and a
placeholder on the PROBE box declines. ``DISCOPT_KERNEL_AFFINE_POW=0`` is the
debugging opt-out that restores the pre-#2142 producer.
"""

from __future__ import annotations

import collections

import discopt._relax.spatial_producer as sp
import discopt._relax.uniform_relax as ur
import discopt.modeling as dm
import numpy as np
import pytest
import scipy.optimize as sopt
import scipy.sparse as sps

# y = 1, x = (3 + sqrt 7)/2, z = 0.5/x: -x + 1.5 + 0.2 z (y = 0 gives -1.2326).
SMALL_OPT = -(3.0 + 7.0**0.5) / 2.0 + 1.5 + 0.2 * 0.5 / ((3.0 + 7.0**0.5) / 2.0)


def _small():
    """``x / (0.5 y + 0.5)``: the ratio's denominator is a reciprocal factor of an
    affine base in the binary ``y``, box ``t in [0.5, 1]``."""
    m = dm.Model("affpow_small")
    x = m.continuous("x", lb=0, ub=4)
    y = m.binary("y")
    z = m.continuous("z", lb=0, ub=4)
    m.subject_to(x / (0.5 * y + 0.5) + z <= 3)
    m.subject_to(z * x >= 0.5)
    m.minimize(-x + 1.5 * y + 0.2 * z)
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


def test_keep_row_shape_holds_dropped_rows_and_leaves_the_lp_unchanged():
    m = dm.Model("big_product")
    x = m.continuous("x", lb=1, ub=1e10)
    y = m.continuous("y", lb=1, ub=1e10)
    m.subject_to(x * y >= 2)
    m.minimize(x + y)
    plain = ur.build_uniform_relaxation(m)
    shaped = ur.build_uniform_relaxation(m, keep_row_shape=True)
    assert plain.shape_placeholder_rows == []
    # (xH, yH) has cc = -1e20 >= _BIG: _emit_mccormick skips it.
    assert len(shaped.shape_placeholder_rows) >= 1
    A0 = sps.csr_matrix(plain.model._A_ub)
    A1 = sps.csr_matrix(shaped.model._A_ub)
    b0 = np.asarray(plain.model._b_ub).ravel()
    b1 = np.asarray(shaped.model._b_ub).ravel()
    assert A1.shape[0] == A0.shape[0] + len(shaped.shape_placeholder_rows)
    ph = shaped.shape_placeholder_rows
    assert all(A1.getrow(r).nnz == 0 and b1[r] == 0.0 for r in ph)
    keep = np.setdiff1d(np.arange(A1.shape[0]), ph)
    assert (A1[keep] != A0).nnz == 0
    np.testing.assert_array_equal(b1[keep], b0)


def test_small_model_gets_an_affine_pow_term(monkeypatch):
    builds = _spy_builds(monkeypatch)
    spec = sp.build_spatial_kernel_spec(_small())
    assert spec is not None
    kind4 = spec["term_kind"] == 4
    assert int(kind4.sum()) == 1
    assert spec["term_p"][kind4].tolist() == [-1]
    assert spec["term_coeff"][kind4].tolist() == [0.5]
    assert spec["term_cst"][kind4].tolist() == [0.5]
    assert len(builds) == 2 and all(not b.shape_placeholder_rows for b in builds)


def test_opt_out_restores_the_decline(monkeypatch):
    # #2421's ``UniTerm`` family (``DISCOPT_KERNEL_LINFORM_UNI``) is built on these
    # placeholders, so this one opt-out switches it off too.
    monkeypatch.setenv("DISCOPT_KERNEL_AFFINE_POW", "0")
    builds = _spy_builds(monkeypatch)
    assert sp.build_spatial_kernel_spec(_small()) is None
    assert builds and all(not b.shape_placeholder_rows for b in builds)


def test_kernel_root_lp_is_the_cold_build_lp():
    """Root LP of the kernel (propagation off) = the cold build's LP at the same box."""
    from discopt import _rust
    from discopt.solver_tuning import current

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
    assert res["root_bound"] == pytest.approx(r.fun, abs=1e-7)


def test_kernel_certifies_the_small_model():
    res = sp.solve_with_native_kernel(_small(), max_nodes=5000, time_limit_s=60.0)
    assert res is not None and res["status"] == "optimal"
    assert res["incumbent"] == pytest.approx(SMALL_OPT, abs=1e-6)
    assert res["bound"] <= SMALL_OPT + 1e-6
    assert res["bound"] == pytest.approx(SMALL_OPT, abs=1e-5)


def test_probe_box_placeholder_declines(monkeypatch):
    """A row the PROBE build drops cannot be claimed or compared: decline.

    Pinned to ``DISCOPT_KERNEL_SUBBOX_PROBE=0``: since #2421 that decline is retried
    on a probe box inside the real box, where the rows stay finite, and the model is
    admitted (last assertion)."""
    monkeypatch.setenv("DISCOPT_KERNEL_SUBBOX_PROBE", "0")
    m = dm.Model("probe_drop")
    x = m.continuous("x", lb=0, ub=1)
    z = m.continuous("z", lb=0, ub=1)
    # On the probe box x in [1, 7], z in [1, 8]: x**40 ~ 1e33, so the product's
    # McCormick rows reach _BIG there and nowhere on the real box.
    m.subject_to(x**40 * z <= 0.5)
    m.minimize(-x - z)
    builds = _spy_builds(monkeypatch)
    assert sp.build_spatial_kernel_spec(m) is None
    # The probe build holds the dropped rows as placeholders. Under #2421's
    # ``_linform_uni`` they are TANGENT placeholders, which the probe check lets
    # through to the real build; the decline then comes at the term claims.
    assert builds and builds[0].shape_placeholder_rows
    monkeypatch.setenv("DISCOPT_KERNEL_SUBBOX_PROBE", "1")
    assert sp.build_spatial_kernel_spec(m) is not None


@pytest.mark.parametrize("pinned_base", ["1", "0"])
def test_cstr_hull_spec_has_affine_pow_terms(monkeypatch, pinned_base, python_routes):
    """GDPlib cstr under hull: every ``yhat**-1`` atom (``yhat = (1 - eps) y + eps``,
    one per eps-perspective row) over a free selector becomes a kind-4 ``AffinePow``
    term with ``p = -1``.

    Pinned to the eps-perspective lowering (``DISCOPT_HULL_EXACT_PERSPECTIVE=0``): the
    ``yhat**-1`` atoms exist only there. The default homogenized hull is division-free
    and is pinned by
    ``test_1917_hull_plain_equality.test_cstr_hull_reaches_the_native_kernel``.

    Counts re-measured 2026-12-20 (GDPlib cstr unchanged since May 2026). Each of the 5
    selectors has 5 such rows. ``YP_is_cstr[1]_active`` is fixed to 1 by a model
    equality, so its 5 atoms take ``_emit_1d``'s fixed-base branch: 4 held, empty slots
    each (20 tangent placeholders in the default probe) and no term.

    * ``DISCOPT_KERNEL_PINNED_BASE`` on (the default, #2679): those slots are claimed,
      the default probe/real pair is accepted, and the 4 free selectors give 20 terms.
    * ``=0``: the default probe declines on them; the sub-box retry (builds 3 and 4)
      moves the pinned selector's box off its value, so all 5 give terms (25).
    """
    monkeypatch.setenv("DISCOPT_HULL_EXACT_PERSPECTIVE", "0")
    monkeypatch.setenv("DISCOPT_KERNEL_PINNED_BASE", pinned_base)
    pytest.importorskip("pyomo")
    cstr = pytest.importorskip("gdplib.cstr")
    from discopt._relax.gdp_reformulate import reformulate_gdp
    from discopt.pyomo.gdp import convert_pyomo_gdp

    low = reformulate_gdp(convert_pyomo_gdp(cstr.build_model()).model, "hull")
    builds = _spy_builds(monkeypatch)
    spec = sp.build_spatial_kernel_spec(low)
    assert spec is not None, "the producer declined cstr under hull"
    kinds = collections.Counter(spec["term_kind"].tolist())
    k4 = spec["term_kind"] == 4
    assert set(spec["term_p"][k4].tolist()) == {-1}
    names = [v.name for v in low._variables if int(v.size) == 1]
    assert len(names) == len(low._variables), "cstr's lowering has only scalar columns"
    bases = collections.Counter(names[int(i)] for i in spec["term_i"][k4])
    assert all(n.endswith("_active") for n in bases) and set(bases.values()) == {5}
    assert np.allclose(spec["term_coeff"][k4], 1 - 1e-8)
    assert np.allclose(spec["term_cst"][k4], 1e-8)
    assert len(builds[0].shape_placeholder_rows) == 20  # the pinned selector's slots
    pinned = {names[c] for cs in builds[0].fixed_base_cols.values() for c in cs}
    assert pinned == {"YP_is_cstr[1]_active"}
    if pinned_base == "1":
        assert kinds[4] == 20
        assert "YP_is_cstr[1]_active" not in bases
        assert len(builds) == 2  # the default probe/real pair is accepted
        assert len(builds[1].shape_placeholder_rows) == 64
    else:
        assert kinds[4] == 25
        assert len(builds) == 4
        probe, real = builds[2], builds[3]  # the sub-box retry the spec came from
        assert probe.shape_placeholder_rows == []
        assert len(real.shape_placeholder_rows) == 64
