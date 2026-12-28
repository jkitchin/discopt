"""#2420: univariate atoms other than ``sqrt`` reach the native spatial kernel.

Merged onto #2421's ``UniTerm`` core (``DISCOPT_KERNEL_LINFORM_UNI``, default ON;
``=0`` opts out): the producer turns every ``exp``, ``log``, ``entropy``
(``dm.xlogx``), ``tanh``, ``sin`` and ``cos`` atom, and every power / ``sqrt`` of an
affine form, into a ``UniTerm`` (``uni_ptr``/``uni_cols``/``uni_coeffs`` and
``uni_meta = [w, atom, p, cst]`` per term); the Rust kernel regenerates the atom's
``_emit_1d`` rows on every node box. #2420's own entry points
(``DISCOPT_KERNEL_UNIVARIATE_ATOMS``, ``DISCOPT_KERNEL_COMPOSED_ATOMS``, the padded
row slots) were retired by the merge; the instances and properties they pinned are
pinned here against the merged producer: spec layout, the root and sub-box node LPs
against cold Python builds of the same box, feasible-point sampling of composed
atoms (arguments over lifted columns), and certified solves against independently
computed optima.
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

FLAG = "DISCOPT_KERNEL_LINFORM_UNI"
#: ``mccormick_patch::Univariate`` codes in ``uni_meta`` (``uniform_relax._KERNEL_UNI_ATOMS``).
POW, EXP, LOG, SQRT, SIN, COS, XLOGX, TANH = 0, 1, 2, 5, 7, 8, 9, 11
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
    this tree's, and both carry the #2420 port (``uni_branch_through``)."""
    import discopt

    here = os.path.realpath(Path(__file__).parents[1] / "discopt")
    assert os.path.realpath(discopt.__file__).startswith(here)
    assert os.path.realpath(_rust.__file__).startswith(here)
    assert hasattr(sp, "_uni_branch_through_enabled")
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


def _uni_terms(spec):
    """``(w, atom, p, {col: coeff}, cst)`` per ``UniTerm``."""
    ptr, meta = spec["uni_ptr"], spec["uni_meta"]
    out = []
    for t in range(len(ptr) - 1):
        a, b = int(ptr[t]), int(ptr[t + 1])
        w, atom, p, cst = (float(v) for v in meta[4 * t : 4 * t + 4])
        form = dict(zip(spec["uni_cols"][a:b].tolist(), spec["uni_coeffs"][a:b].tolist()))
        out.append((int(w), int(atom), p, form, cst))
    return out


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
    # ON carries the (empty) ``uni_*`` arrays; every other key is byte-identical.
    assert set(on) - set(off) == {k for k in on if k.startswith("uni_")}
    assert on["uni_ptr"].tolist() == [0] and on["uni_meta"].size == 0
    for k in off:
        if isinstance(off[k], np.ndarray):
            np.testing.assert_array_equal(off[k], on[k], err_msg=k)
        else:
            assert off[k] == on[k], k


def test_spec_has_one_uni_term_per_atom(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(_model())
    terms = _uni_terms(spec)
    assert sorted(t[1] for t in terms) == sorted([EXP, LOG, XLOGX, TANH, SIN, COS])
    forms = {atom: (form, cst) for _w, atom, _p, form, cst in terms}
    assert forms[EXP] == ({0: 0.5, 1: -1.0}, 0.0)
    assert forms[LOG] == ({0: 1.0, 2: 1.0}, 2.0)
    assert forms[XLOGX] == ({1: 1.0}, 0.0)
    assert forms[TANH] == ({2: 1.0}, 0.0)
    assert forms[SIN] == ({0: 1.0}, 0.0)
    assert len({t[0] for t in terms}) == len(terms)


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


def test_log_argument_touching_its_pole_is_sound(monkeypatch):
    """#2420 declined a ``log`` argument touching 0; #2421's pole hold
    (``DISCOPT_KERNEL_POLE_AUX``) admits it, with no rows until a node box lies
    inside the domain. Either route must certify the true optimum, 1 at x = 1."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("logpole")
    x = m.continuous("x", lb=0.0, ub=2.0)
    m.minimize(-dm.log(x + 0.5) + x)
    assert sp.build_spatial_kernel_spec(m) is not None
    m = dm.Model("logpole0")
    x = m.continuous("x", lb=0.0, ub=2.0)
    m.minimize(-dm.log(x) + x)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(1.0, abs=1e-6)
    assert r.bound <= 1.0 + 1e-6


def test_binding_rejects_malformed_uni_arrays(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(_model())
    kw = dict(max_nodes=1, run_propagation=False, run_obbt=False, time_limit_s=5.0)
    meta = spec["uni_meta"].copy()
    meta[1] = 99.0
    with pytest.raises(ValueError, match="bad uni atom"):
        _rust.solve_spatial_tree_py(**dict(spec, uni_meta=meta), **kw)
    ptr = spec["uni_ptr"].copy()
    ptr[-1] = len(spec["uni_cols"]) + 5
    with pytest.raises(ValueError, match="out of range"):
        _rust.solve_spatial_tree_py(**dict(spec, uni_ptr=ptr), **kw)


@pytest.mark.parametrize("shared", [True, False])
def test_row_over_a_saturated_enclosure_is_not_taken_as_fixed(monkeypatch, shared):
    """ex8_1_2's shape: ``cos(x)`` is ``[-1, 1]`` on the probe box and on the real box
    (both wider than its period), so the powers of ``10.8 - 4.2 cos(x)`` built over it
    have the same rows in both builds. Taken as fixed rows they were frozen at their
    root values and never refined (ex8_1_2: 100,000 nodes, bound -6.66, optimum
    -1.07). The narrow sub-box build moves the enclosure and the producer declines.
    On the merged producer the powers are kernel ``UniTerm``s instead, regenerated per
    node: taken, and certified. They read the ``cos`` column, or with
    ``DISCOPT_SHARED_POLES`` one column that two exact rows tie to it."""
    monkeypatch.setenv("DISCOPT_SHARED_POLES", str(int(shared)))
    monkeypatch.setenv(FLAG, "1")

    def saturated():
        m = dm.Model("saturated_cos")
        x = m.continuous("x", lb=0.0, ub=6.28318)
        t = 10.8095 - 4.21479 * dm.cos(x)
        m.minimize(600800.0 / t**6 - 1071.5 / t**3)
        return m

    monkeypatch.setenv(FLAG, "0")
    assert sp.build_spatial_kernel_spec(saturated()) is None
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(saturated())
    terms = _uni_terms(spec)
    (cos_w,) = [w for w, atom, *_ in terms if atom == COS]
    pows = sorted((p, tuple(form)) for _w, atom, p, form, _c in terms if atom == POW)
    base = cos_w
    if shared:
        ((base,),) = {form for _p, form in pows}
        rows = [
            (dict(zip(spec["fixed_cols"][a:b].tolist(), spec["fixed_coeffs"][a:b])), float(rhs))
            for a, b, rhs in zip(
                spec["fixed_row_ptr"][:-1], spec["fixed_row_ptr"][1:], spec["fixed_rhs"]
            )
        ]
        up = ({cos_w: -4.21479, base: -1.0}, -10.8095)
        assert base != cos_w and up in rows
        assert ({j: -a for j, a in up[0].items()}, -up[1]) in rows
    assert pows == [(-6.0, (base,)), (-3.0, (base,))]
    assert bool(spec["uni_branch_through"])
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


@pytest.mark.usefixtures("other_routes")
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


@pytest.mark.usefixtures("other_routes")
def test_odd_power_straddling_zero_reaches_the_kernel(monkeypatch):
    """Before #2420 the probe build's 4 rows against the real build's 2 shifted every
    later row index and the producer declined (mathopt5_1). The merged producer
    takes the term as a kernel monomial (#2421's odd-power hull), which regenerates
    the two-facet hull per box."""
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
    (``width < _MIN_WIDTH``) and 4 rows on the probe box. The merged producer takes
    the fixed base's rows (``fixed_base_rows``) and the model certifies."""

    def model():
        m = dm.Model("fixed_sq")
        x = m.continuous("x", lb=0.0, ub=4.0)
        z = m.continuous("z", lb=1.0, ub=1.0)
        m.minimize((x - 1.5) ** 2 + z**2 + x * z)
        return m

    _spec(model())
    r = model().solve(time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(2.25, abs=1e-6)  # x = 1, z = 1
    assert r.bound <= 2.25 + 1e-6


@pytest.mark.usefixtures("other_routes")
def test_a_shadowed_monomial_column_is_claimed(monkeypatch):
    """``x*x*y`` and ``x**2``: before #2420 one lifted ``x**2`` column's envelope
    rows were taken for fixed rows and the producer declined. The merged producer
    claims every lifted power, so no envelope row is left to the fixed rows."""

    def model():
        m = dm.Model("shadow")
        x = m.continuous("x", lb=-2.0, ub=3.0)
        y = m.continuous("y", lb=-1.0, ub=2.0)
        m.minimize(x * x * y + y)
        m.subject_to(x**2 + y <= 3.0)
        return m

    _spec(model())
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
    monkeypatch.setenv(FLAG, "0")
    assert sp.build_spatial_kernel_spec(_composed_model()) is None


def test_composed_atom_becomes_a_uni_term_over_a_lifted_column(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(_composed_model())
    n_orig = int(spec["n_orig"])
    terms = _uni_terms(spec)
    lifted = [t for t in terms if any(int(c) >= n_orig for c in t[3])]
    assert len(terms) == 2 and len(lifted) == 2
    assert bool(spec["uni_branch_through"])


def test_composed_node_lp_admits_every_sampled_point(monkeypatch):
    """Feasible-point sampling: with the originals pinned at a feasible point (and on
    a sub-box around it), the kernel's node LP is feasible and its value is at most
    the model's objective there -- no regenerated composed row cuts the point."""
    monkeypatch.setenv(FLAG, "1")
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
    monkeypatch.setenv(FLAG, "0")
    assert sp.build_spatial_kernel_spec(_pow_form_model()) is None
    monkeypatch.setenv(FLAG, "1")
    spec = _spec(_pow_form_model())
    pairs = sorted((atom, p) for _w, atom, p, _f, _c in _uni_terms(spec))
    # ``(x + y)**2`` is a multi-column affine square: #2419's square ``BlfTerm``
    # claims it first, and the power form steps aside.
    assert pairs == [(POW, -2.0), (POW, 3.0), (SQRT, 0.0)]
    assert spec["blf_square"].tolist().count(1) == 1
    # Without that family the composed power form takes the square instead.
    monkeypatch.setenv("DISCOPT_KERNEL_LINFORM_SQUARE", "0")
    spec = _spec(_pow_form_model())
    pairs = sorted((atom, p) for _w, atom, p, _f, _c in _uni_terms(spec))
    assert pairs == [(POW, -2.0), (POW, 2.0), (POW, 3.0), (SQRT, 0.0)]
    assert 1 not in spec["blf_square"].tolist()


def test_power_form_node_lp_is_the_cold_build_lp_on_sub_boxes(monkeypatch):
    """The regenerated power / sqrt rows (odd S-hull included) give the LP a cold
    Python build of the same box gives."""
    monkeypatch.setenv(FLAG, "1")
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
    monkeypatch.setenv(FLAG, "0")
    ref = _pow_form_model().solve(time_limit=60)
    assert "native-spatial" not in str(ref.algorithm_route)
    monkeypatch.setenv(FLAG, "1")
    r = _pow_form_model().solve(time_limit=60)
    assert "native-spatial" in str(r.algorithm_route)
    assert ref.gap_certified and r.status == "optimal" and r.gap_certified
    assert ref.objective == pytest.approx(POW_OPT, abs=1e-5)
    assert r.objective == pytest.approx(POW_OPT, abs=1e-5)
    assert r.bound <= POW_OPT + 1e-6
