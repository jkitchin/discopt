"""#2420: univariate atoms other than ``sqrt`` reach the native spatial kernel.

By default (``DISCOPT_KERNEL_UNIVARIATE_ATOMS=0`` opts out) the producer turns every
``exp``, ``log``, ``entropy`` (``dm.xlogx``), ``tanh``, ``sin`` and ``cos`` atom whose
argument is an affine form over original columns into a ``UniTerm`` (``uni_*`` spec
arrays); the Rust kernel regenerates the atom's ``_emit_1d`` rows on every node box
(``mccormick_patch::univariate_form_rows``, row fixtures in the Rust tests). These tests
pin the Python side: the opt-out's decline and byte-identical specs, the spec layout, the
root and sub-box node LPs against cold Python builds of the same box, and a certified
solve against an independently computed optimum.

Composition (``DISCOPT_KERNEL_COMPOSED_ATOMS``, default ON, ``=0`` opts out): the same
atoms over arguments that hold lifted columns, and integer powers / ``sqrt`` of affine
forms (``uni_atom`` 6 / 7, the exponent in ``uni_param``). Pinned here: the opt-out's
decline, lifted ``uni_cols``, feasible-point sampling of the composed node LP, the
power / sqrt node LPs against cold builds (odd S-hull included), and certified solves.
"""

from __future__ import annotations

import os
from pathlib import Path

import discopt._relax.spatial_producer as sp
import discopt._relax.uniform_relax as ur
import discopt.modeling as dm
import numpy as np
import pytest
import scipy.optimize as sopt
import scipy.sparse as sps
from discopt import _rust
from discopt.solver_tuning import current

pytestmark = pytest.mark.smoke

FLAG = "DISCOPT_KERNEL_UNIVARIATE_ATOMS"
COMPOSED = "DISCOPT_KERNEL_COMPOSED_ATOMS"
BOX = ((0.5, 3.0), (0.2, 2.0), (-1.0, 1.5))
# SLSQP multistart (200 starts per value of y, ftol 1e-14) at y = 0,
# x = (0.88210, 0.76066, -0.12892); the Python tree certifies the same value.
OPT = -1.5502237236763052

_NO_CUTS = dict(
    cut_ptr=np.zeros(1, dtype=np.int64),
    cut_cols=np.zeros(0, dtype=np.int64),
    cut_coeffs=np.zeros(0),
    cut_rhs=np.zeros(0),
)


def test_loaded_code_is_this_tree():
    """CLAUDE.md section 8: the package and the compiled extension under test are
    this tree's, and both carry the #2420 composition."""
    import discopt

    here = os.path.realpath(Path(__file__).parents[1] / "discopt")
    assert os.path.realpath(discopt.__file__).startswith(here)
    assert os.path.realpath(_rust.__file__).startswith(here)
    assert hasattr(sp, "_composed_atoms_enabled")
    assert "uni_branch_through" in (_rust.solve_spatial_tree_py.__text_signature__ or "")


def _model(box=BOX):
    """One atom of each kind: ``exp``/``log`` over two-column forms, ``xlogx``,
    ``tanh`` straddling its inflection at the root (no rows until a branch splits
    it), ``cos`` and a concave ``sin`` in a constraint."""
    m = dm.Model("uni2420")
    x0 = m.continuous("x0", lb=box[0][0], ub=box[0][1])
    x1 = m.continuous("x1", lb=box[1][0], ub=box[1][1])
    x2 = m.continuous("x2", lb=box[2][0], ub=box[2][1])
    y = m.binary("y")
    m.minimize(
        dm.exp(0.5 * x0 - x1)
        + dm.xlogx(x1)
        - dm.log(x0 + x2 + 2.0)
        + 0.5 * dm.tanh(x2)
        + 0.3 * y
        - dm.cos(x2)
    )
    m.subject_to(x0 + x1 + x2 <= 2.5 + y)
    m.subject_to(dm.sin(x0) >= 0.4)
    return m


def _spec(model):
    spec = sp.build_spatial_kernel_spec(model)
    assert spec is not None, "the kernel must take this model"
    return {k: v for k, v in spec.items() if not k.startswith("meta_")}


def _cold_lp(model):
    rel = ur.build_uniform_relaxation(
        model,
        rlt_lineq=bool(current().rlt_lineq),
        rlt_ineq=bool(current().rlt_ineq),
        skip_separable_floor=True,
        skip_convex_lift=True,
    )
    lp = rel.model
    bnds = np.asarray(lp._bounds, dtype=float)
    return sopt.linprog(
        np.asarray(lp._c, dtype=float).ravel(),
        A_ub=sps.csr_matrix(lp._A_ub),
        b_ub=np.asarray(lp._b_ub, dtype=float).ravel(),
        bounds=list(zip(bnds[:, 0], bnds[:, 1])),
        method="highs",
    )


def test_flag_off_declines(monkeypatch):
    """``=0`` (the opt-out) restores the pre-#2420 decline."""
    monkeypatch.setenv(FLAG, "0")
    assert sp.build_spatial_kernel_spec(_model()) is None


def test_flag_off_build_is_unpadded(monkeypatch):
    """Recording a form changes no row; padding happens only under the flag."""
    plain = ur.build_uniform_relaxation(_model())
    padded = ur.build_uniform_relaxation(_model(), pad_univariate_forms=True)
    assert plain.shape_placeholder_rows == []
    assert {s[0] for s in plain.univariate_form_specs} == {
        "exp",
        "log",
        "entropy",
        "tanh",
        "sin",
        "cos",
    }
    # tanh straddles 0 at the root: its block is empty unpadded, 4 placeholders padded.
    n_plain = {s[0]: s[5] for s in plain.univariate_form_specs}
    assert n_plain["tanh"] == 0
    assert all(s[5] == 4 for s in padded.univariate_form_specs)
    ph = padded.shape_placeholder_rows
    A0 = sps.csr_matrix(plain.model._A_ub)
    A1 = sps.csr_matrix(padded.model._A_ub)
    assert A1.shape[0] == A0.shape[0] + len(ph) and len(ph) >= 4
    b1 = np.asarray(padded.model._b_ub).ravel()
    assert all(A1.getrow(r).nnz == 0 and b1[r] == 0.0 for r in ph)
    keep = np.setdiff1d(np.arange(A1.shape[0]), ph)
    assert (A1[keep] != A0).nnz == 0
    np.testing.assert_array_equal(b1[keep], np.asarray(plain.model._b_ub).ravel())


def test_flag_leaves_a_spec_without_these_atoms_unchanged(monkeypatch):
    """A model the kernel took before #2420 gets a byte-identical spec either way."""
    m = dm.Model("plain")
    x = m.continuous("x", lb=0.0, ub=4.0)
    z = m.continuous("z", lb=0.0, ub=4.0)
    m.subject_to(z * x >= 0.5)
    m.subject_to(dm.sqrt(x + 1.0) + z <= 3.0)
    m.minimize(-x + 0.2 * z)
    monkeypatch.setenv(FLAG, "0")
    off = sp.build_spatial_kernel_spec(m)
    monkeypatch.setenv(FLAG, "1")
    on = sp.build_spatial_kernel_spec(m)
    assert off is not None and on is not None
    assert set(off) == set(on) and not any(k.startswith("uni_") for k in on)
    for k in off:
        if isinstance(off[k], np.ndarray):
            np.testing.assert_array_equal(off[k], on[k], err_msg=k)
        else:
            assert off[k] == on[k], k


def test_spec_has_one_uni_term_per_atom(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(_model())
    codes = sp._KERNEL_UNIVARIATE_CODES
    assert sorted(spec["uni_atom"].tolist()) == sorted(codes.values())
    ptr = spec["uni_ptr"]
    forms = {}
    for t, code in enumerate(spec["uni_atom"].tolist()):
        a, b = int(ptr[t]), int(ptr[t + 1])
        forms[code] = (
            dict(zip(spec["uni_cols"][a:b].tolist(), spec["uni_coeffs"][a:b].tolist())),
            float(spec["uni_const"][t]),
        )
    assert forms[codes["exp"]] == ({0: 0.5, 1: -1.0}, 0.0)
    assert forms[codes["log"]] == ({0: 1.0, 2: 1.0}, 2.0)
    assert forms[codes["entropy"]] == ({1: 1.0}, 0.0)
    assert forms[codes["sin"]] == ({0: 1.0}, 0.0)
    assert len(set(spec["uni_w"].tolist())) == len(codes)


def test_kernel_root_lp_is_the_cold_build_lp(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(_model())
    res = _rust.solve_spatial_tree_py(
        **spec, max_nodes=1, run_propagation=False, run_obbt=False, time_limit_s=30.0
    )
    r = _cold_lp(_model())
    assert r.status == 0
    assert res["root_bound"] == pytest.approx(r.fun, abs=1e-7)


def test_kernel_node_lp_is_the_cold_build_lp_on_sub_boxes(monkeypatch):
    """The kernel's regenerated rows on a sub-box give the LP a cold Python build of
    that box gives (including a box where both prove infeasibility)."""
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(_model())
    glo = np.asarray(spec["global_lo"], dtype=float)
    ghi = np.asarray(spec["global_hi"], dtype=float)
    rng = np.random.default_rng(0)
    n_cmp = n_infeas = 0
    for _ in range(12):
        box = tuple(tuple(float(v) for v in np.sort(rng.uniform(a, b, 2))) for a, b in BOX)
        lo, hi = glo.copy(), ghi.copy()
        for j, (a, b) in enumerate(box):
            lo[j], hi[j] = a, b
        out = _rust.solve_spatial_node_py(**spec, lo=lo, hi=hi, **_NO_CUTS)
        r = _cold_lp(_model(box))
        if r.status == 2:
            assert out["status"] == "infeasible"
            n_infeas += 1
            continue
        assert r.status == 0 and out["status"] == "optimal"
        assert out["obj"] == pytest.approx(r.fun, abs=1e-8 * max(1.0, abs(r.fun)))
        assert out["bound"] <= out["obj"] + 1e-9
        n_cmp += 1
    assert n_cmp >= 8 and n_infeas >= 1, (n_cmp, n_infeas)


def test_kernel_certifies_the_model(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    res = sp.solve_with_native_kernel(_model(), max_nodes=20000, time_limit_s=60.0)
    assert res is not None and res["status"] == "optimal"
    assert res["bound"] <= OPT + 1e-6
    assert res["incumbent"] == pytest.approx(OPT, abs=1e-5)
    r = _model().solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(OPT, abs=1e-6)
    assert r.bound <= OPT + 1e-6


def test_log_argument_must_stay_positive_at_the_root(monkeypatch):
    """``log``/``entropy`` arguments touching 0 decline (pole / vertical tangent)."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("logpole")
    x = m.continuous("x", lb=0.0, ub=2.0)
    m.minimize(-dm.log(x + 0.5) + x)
    assert sp.build_spatial_kernel_spec(m) is not None
    m = dm.Model("logpole0")
    x = m.continuous("x", lb=0.0, ub=2.0)
    m.minimize(-dm.log(x) + x)
    assert sp.build_spatial_kernel_spec(m) is None


def test_binding_rejects_malformed_uni_arrays(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(_model())
    kw = dict(max_nodes=1, run_propagation=False, run_obbt=False, time_limit_s=5.0)
    partial = {k: v for k, v in spec.items() if k != "uni_const"}
    with pytest.raises(ValueError, match="all six or none"):
        _rust.solve_spatial_tree_py(**partial, **kw)
    bad = dict(spec, uni_atom=np.where(spec["uni_atom"] == 0, 9, spec["uni_atom"]))
    with pytest.raises(ValueError, match="unknown univariate atom code 9"):
        _rust.solve_spatial_tree_py(**bad, **kw)
    bad = dict(spec, uni_cols=np.full_like(spec["uni_cols"], 10**6))
    with pytest.raises(ValueError, match="out of range"):
        _rust.solve_spatial_tree_py(**bad, **kw)
    ptr = spec["uni_ptr"].copy()
    ptr[1] = ptr[0]
    with pytest.raises(ValueError, match="empty form"):
        _rust.solve_spatial_tree_py(**dict(spec, uni_ptr=ptr), **kw)


def test_row_over_a_saturated_enclosure_is_not_taken_as_fixed(monkeypatch):
    """ex8_1_2's shape: ``cos(x)`` is ``[-1, 1]`` on the probe box and on the real box
    (both wider than its period), so the powers of ``10.8 - 4.2 cos(x)`` built over it
    have the same rows in both builds. Taken as fixed rows they were frozen at their
    root values and never refined (ex8_1_2: 100,000 nodes, bound -6.66, optimum
    -1.07). The narrow sub-box build moves the enclosure and the producer declines.
    Under ``DISCOPT_KERNEL_COMPOSED_ATOMS`` (default) the powers are kernel
    ``UniTerm``s over the ``cos`` column instead, regenerated per node: taken, and
    certified."""
    monkeypatch.setenv(FLAG, "1")

    def saturated():
        m = dm.Model("saturated_cos")
        x = m.continuous("x", lb=0.0, ub=6.28318)
        t = 10.8095 - 4.21479 * dm.cos(x)
        m.minimize(600800.0 / t**6 - 1071.5 / t**3)
        return m

    monkeypatch.setenv(COMPOSED, "0")
    assert sp.build_spatial_kernel_spec(saturated()) is None
    monkeypatch.delenv(COMPOSED)
    spec = _spec(saturated())
    assert sorted(spec["uni_param"].tolist()) == [-6.0, -3.0, 0.0]
    xs = np.linspace(0.0, 6.28318, 2_000_001)
    ts = 10.8095 - 4.21479 * np.cos(xs)
    opt = float(np.min(600800.0 / ts**6 - 1071.5 / ts**3))
    r = saturated().solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(opt, abs=1e-6)
    assert r.bound <= opt + 1e-6
    # The cos atom alone, under a linear row, is still taken.
    m = dm.Model("plain_cos")
    x = m.continuous("x", lb=0.0, ub=6.28318)
    y = m.continuous("y", lb=-2.0, ub=2.0)
    m.subject_to(y >= dm.cos(x) + 0.1 * x)
    m.minimize(y)
    assert sp.build_spatial_kernel_spec(m) is not None


def test_spatial_split_of_an_integer_column_makes_progress():
    """A spatial pick on an integer column carried a real split point that
    ``push_children`` read as ``floor + 0.5``: at 0.375 in ``[0, 1]`` one child was
    empty and the other the parent box, re-solved to the node limit (100,000 nodes,
    ``node_limit``). Here ``sin(1.7 x0)`` has no curvature verdict on ``x0 in [0, 1]``
    (the sound enclosure's margin crosses 0), so the kernel splits ``x0`` spatially."""
    import math

    m = dm.Model("int_sin")
    x0 = m.integer("x0", lb=-2, ub=3)
    x1 = m.integer("x1", lb=-5, ub=7)
    m.minimize(-dm.sin(1.7 * x0) + 0.03 * x0 - dm.sin(0.5 * x1) + 0.03 * x1)
    opt = sum(
        min(-math.sin(a * k) + 0.03 * k for k in range(lo, hi + 1))
        for lo, hi, a in [(-2, 3, 1.7), (-5, 7, 0.5)]
    )
    r = m.solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.node_count)
    assert r.node_count < 1000
    assert r.objective == pytest.approx(opt, abs=1e-9)
    assert r.bound <= opt + 1e-6


# --- #2420 fixed row slots: a power block keeps its 4 rows on every box -------


def _odd_cube_model():
    """``x**3`` over ``[-1.5, 2.5]`` straddles 0, where the cold build emits the
    two-facet odd-power hull (``_emit_odd_power_hull``), while the producer's
    sign-matched probe box gets the 4-row convex hull."""
    m = dm.Model("odd_cube")
    x = m.continuous("x", lb=-1.5, ub=2.5)
    y = m.continuous("y", lb=-1.0, ub=1.0)
    m.minimize(x**3 - 3.0 * x + (y - 0.3) ** 2)
    m.subject_to(x + y <= 1.2)
    return m


def _odd_cube_opt():
    # y = min(0.3, 1.2 - x) eliminates y; the rest is a 1-D minimisation.
    def h(x):
        y = min(0.3, 1.2 - x)
        return x**3 - 3.0 * x + (y - 0.3) ** 2

    best = min(
        (
            sopt.minimize_scalar(h, bounds=b, method="bounded", options={"xatol": 1e-12})
            for b in [(-1.5, 0.9), (0.9, 2.5)]
        ),
        key=lambda r: r.fun,
    )
    return float(best.fun)


def test_odd_power_straddling_zero_reaches_the_kernel(monkeypatch):
    """Before #2420 the probe build's 4 rows against the real build's 2 shifted every
    later row index and the producer declined (mathopt5_1). Padded to 4 slots, the
    term is a kernel monomial, which regenerates the two-facet hull per box."""
    monkeypatch.setenv(FLAG, "0")
    assert sp.build_spatial_kernel_spec(_odd_cube_model()) is None
    monkeypatch.delenv(FLAG)
    spec = _spec(_odd_cube_model())
    pows = [int(p) for k, p in zip(spec["term_kind"], spec["term_p"]) if int(k) == 1]
    assert 3 in pows, pows
    opt = _odd_cube_opt()
    r = _odd_cube_model().solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(opt, abs=1e-6)
    assert r.bound <= opt + 1e-6


def test_power_of_a_fixed_column_keeps_its_slots(monkeypatch):
    """``z**2`` with ``z`` fixed: ``_emit_1d`` emits nothing on the real box
    (``width < _MIN_WIDTH``) and 4 rows on the probe box. Padded, the two builds
    agree on every row index; flag off they do not and the producer declines."""

    def model():
        m = dm.Model("fixed_sq")
        x = m.continuous("x", lb=0.0, ub=4.0)
        z = m.continuous("z", lb=1.0, ub=1.0)
        m.minimize((x - 1.5) ** 2 + z**2 + x * z)
        return m

    monkeypatch.setenv(FLAG, "0")
    assert sp.build_spatial_kernel_spec(model()) is None
    monkeypatch.delenv(FLAG)
    _spec(model())
    r = model().solve(time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(2.25, abs=1e-6)  # x = 1, z = 1
    assert r.bound <= 2.25 + 1e-6


def test_a_shadowed_monomial_column_is_claimed(monkeypatch):
    """``x*x*y`` and ``x**2`` lift ``x**2`` into two columns; ``monomial_map`` kept
    only the later one, so the earlier one's envelope rows were taken for fixed
    rows and the producer declined. Both are now kernel monomials."""

    def model():
        m = dm.Model("shadow")
        x = m.continuous("x", lb=-2.0, ub=3.0)
        y = m.continuous("y", lb=-1.0, ub=2.0)
        m.minimize(x * x * y + y)
        m.subject_to(x**2 + y <= 3.0)
        return m

    rel = ur.build_uniform_relaxation(model(), pad_univariate_forms=True, keep_row_shape=True)
    assert len(rel.shadowed_powers) == 1
    ((i, p, col),) = rel.shadowed_powers
    assert (i, p) == (0, 2) and col != rel.monomial_map[(0, 2)]
    spec = _spec(model())
    outs = {int(o) for k, o in zip(spec["term_kind"], spec["term_out"]) if int(k) == 1}
    assert outs == {col, rel.monomial_map[(0, 2)]}
    # y (x^2 + 1) is least at y = -1 and the largest x^2 the constraint allows, 4.
    r = model().solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-5.0, abs=1e-6)
    assert r.bound <= -5.0 + 1e-6


# -- composition: atoms whose argument holds lifted columns -------------------------

# SLSQP multistart (2000 starts, ftol 1e-14) at (x, y) = (-2, 1.80594386); the
# Python tree certifies the same value.
COMPOSED_OPT = -1.1169962230107493


def _composed_model():
    """``sin`` over ``x - x*y`` and ``exp`` over ``x*y``: both arguments hold the
    lifted column of the product ``x*y``."""
    m = dm.Model("composed2420")
    x = m.continuous("x", lb=-2.0, ub=3.0)
    y = m.continuous("y", lb=-1.0, ub=2.0)
    m.minimize(-dm.sin(x - x * y) + 0.5 * dm.exp(0.5 * x * y) + 0.1 * x)
    m.subject_to(x + y <= 2.0)
    return m


def _composed_value(x, y):
    return -np.sin(x - x * y) + 0.5 * np.exp(0.5 * x * y) + 0.1 * x


def test_composed_atom_is_declined_without_the_flag(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(COMPOSED, "0")
    assert sp.build_spatial_kernel_spec(_composed_model()) is None


def test_composed_atom_becomes_a_uni_term_over_a_lifted_column(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(COMPOSED, "1")
    spec = _spec(_composed_model())
    n_orig = int(spec["n_orig"])
    ptr = spec["uni_ptr"]
    lifted = [
        k
        for k in range(len(spec["uni_w"]))
        if any(int(c) >= n_orig for c in spec["uni_cols"][ptr[k] : ptr[k + 1]])
    ]
    assert len(spec["uni_w"]) == 2 and len(lifted) == 2


def test_composed_node_lp_admits_every_sampled_point(monkeypatch):
    """Feasible-point sampling: with the originals pinned at a feasible point (and on
    a sub-box around it), the kernel's node LP is feasible and its value is at most
    the model's objective there -- no regenerated composed row cuts the point."""
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(COMPOSED, "1")
    spec = _spec(_composed_model())
    glo = np.asarray(spec["global_lo"], dtype=float)
    ghi = np.asarray(spec["global_hi"], dtype=float)
    rng = np.random.default_rng(7)
    checks = 0
    for _ in range(60):
        x, y = rng.uniform(-2.0, 3.0), rng.uniform(-1.0, 2.0)
        if x + y > 2.0:
            continue
        for half in (0.0, 0.05, 0.5):
            lo, hi = glo.copy(), ghi.copy()
            lo[:2] = np.maximum(glo[:2], [x - half, y - half])
            hi[:2] = np.minimum(ghi[:2], [x + half, y + half])
            out = _rust.solve_spatial_node_py(**spec, lo=lo, hi=hi, **_NO_CUTS)
            assert out["status"] == "optimal", (x, y, half, out["status"])
            assert out["obj"] <= _composed_value(x, y) + 1e-7, (x, y, half)
            checks += 1
    assert checks >= 90, checks


def test_kernel_certifies_the_composed_model(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(COMPOSED, "1")
    r = _composed_model().solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(COMPOSED_OPT, abs=1e-6)
    assert r.bound <= COMPOSED_OPT + 1e-6


POW_BOX = ((-1.5, 2.0), (0.2, 1.8))
# SLSQP multistart (2000 starts, ftol 1e-14) at the corner (x, y) = (-1.5, 0.2).
POW_OPT = -17.896234067442737


def _pow_form_model(box=POW_BOX):
    """Integer powers and ``sqrt`` of affine forms over two columns: an odd cube
    straddling 0 at the root (the S-hull), a negative power, a square and a sqrt."""
    m = dm.Model("powform2420")
    x = m.continuous("x", lb=box[0][0], ub=box[0][1])
    y = m.continuous("y", lb=box[1][0], ub=box[1][1])
    m.minimize(
        (x + 2 * y - 1.5) ** 3 + (x - y + 12) ** -2 + 0.3 * (x + y) ** 2 - dm.sqrt(x + y + 2)
    )
    m.subject_to(x * y <= 1.0)
    return m


def test_power_and_sqrt_forms_are_uni_terms(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(COMPOSED, "0")
    assert sp.build_spatial_kernel_spec(_pow_form_model()) is None
    monkeypatch.setenv(COMPOSED, "1")
    spec = _spec(_pow_form_model())
    pairs = sorted(zip(spec["uni_atom"].tolist(), spec["uni_param"].tolist()))
    # ``(x + y)**2`` is a multi-column affine square: #2419's square ``BlfTerm``
    # claims it first, and the power form steps aside.
    assert pairs == [(6, -2.0), (6, 3.0), (7, 0.0)]
    assert spec["blf_square"].tolist().count(1) == 1
    # Without that family the composed power form takes the square instead.
    monkeypatch.setenv("DISCOPT_KERNEL_LINFORM_SQUARE", "0")
    spec = _spec(_pow_form_model())
    pairs = sorted(zip(spec["uni_atom"].tolist(), spec["uni_param"].tolist()))
    assert pairs == [(6, -2.0), (6, 2.0), (6, 3.0), (7, 0.0)]
    assert 1 not in spec["blf_square"].tolist()


def test_power_form_node_lp_is_the_cold_build_lp_on_sub_boxes(monkeypatch):
    """The regenerated power / sqrt rows (odd S-hull included) give the LP a cold
    Python build of the same box gives."""
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(COMPOSED, "1")
    spec = _spec(_pow_form_model())
    glo = np.asarray(spec["global_lo"], dtype=float)
    ghi = np.asarray(spec["global_hi"], dtype=float)
    rng = np.random.default_rng(3)
    n_cmp = n_hull = 0
    for _ in range(30):
        box = tuple(tuple(float(v) for v in np.sort(rng.uniform(a, b, 2))) for a, b in POW_BOX)
        lo, hi = glo.copy(), ghi.copy()
        for j, (a, b) in enumerate(box):
            lo[j], hi[j] = a, b
        out = _rust.solve_spatial_node_py(**spec, lo=lo, hi=hi, **_NO_CUTS)
        r = _cold_lp(_pow_form_model(box))
        if r.status == 2:
            assert out["status"] == "infeasible"
            continue
        assert r.status == 0 and out["status"] == "optimal"
        assert out["obj"] == pytest.approx(r.fun, abs=1e-8 * max(1.0, abs(r.fun)))
        n_cmp += 1
        t_lo, t_hi = box[0][0] + 2 * box[1][0] - 1.5, box[0][1] + 2 * box[1][1] - 1.5
        n_hull += t_lo < 0.0 < t_hi
    assert n_cmp >= 20 and n_hull >= 3, (n_cmp, n_hull)


def test_kernel_certifies_the_power_form_model(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv(COMPOSED, "0")
    ref = _pow_form_model().solve(time_limit=60)
    assert "native-spatial" not in str(ref.algorithm_route)
    monkeypatch.setenv(COMPOSED, "1")
    r = _pow_form_model().solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route)
    assert ref.gap_certified and r.status == "optimal" and r.gap_certified
    assert ref.objective == pytest.approx(POW_OPT, abs=1e-5)
    assert r.objective == pytest.approx(POW_OPT, abs=1e-5)
    assert r.bound <= POW_OPT + 1e-6
