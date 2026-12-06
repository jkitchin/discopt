"""#2421: the rest of the producer's probe/real-box declines.

Three default-OFF flags, each with its own model class here:

* ``DISCOPT_KERNEL_LINFORM_UNI`` -- 1-D atoms over an affine form of ANY columns
  (``log(x + 2y)``, ``(x - y)**2``, ``exp(aux)``, ``sin(x - y)``) and the log-space band
  (``w = coef*exp(s)``, ``z = ln x``) become ``UniTerm``s
  (``mccormick_patch::univariate_form_rows``).
* ``DISCOPT_KERNEL_ODD_POW_HULL`` -- an odd power over a root base box that
  straddles 0 gets the cold build's two-piece hull in the kernel too.
* ``DISCOPT_KERNEL_SUBBOX_PROBE`` -- a decline the probe box decides is retried on
  a probe inside the real box (``log(x - y)`` valid on the real box only).

Each case checks the decline without the flag, the admission with it, that the
kernel's root LP (propagation off) is the cold build's LP at the same box, and an
end-to-end certified optimum that agrees with the Python tree.
"""

from __future__ import annotations

import discopt._relax.spatial_producer as sp
import discopt._relax.uniform_relax as ur
import discopt.modeling as dm
import numpy as np
import pytest
import scipy.optimize as sopt
import scipy.sparse as sps

UNI = "DISCOPT_KERNEL_LINFORM_UNI"
ODD = "DISCOPT_KERNEL_ODD_POW_HULL"
SUB = "DISCOPT_KERNEL_SUBBOX_PROBE"
FLAGS = (UNI, ODD, SUB)


@pytest.fixture(autouse=True)
def _flags_off(monkeypatch):
    # The flags are default ON since their section-5 panel; each test sets the arm.
    for f in FLAGS:
        monkeypatch.setenv(f, "0")
    # ``DISCOPT_KERNEL_POLE_AUX`` (section 123.7) admits a probe box that crosses a
    # domain edge on its own (held slots); off, so each arm here is its flag alone.
    monkeypatch.setenv("DISCOPT_KERNEL_POLE_AUX", "0")


def test_flags_default_on(monkeypatch):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    assert sp._linform_uni_enabled()
    assert sp._odd_pow_hull_enabled()
    assert sp._subbox_probe_enabled()


def _uni_model():
    m = dm.Model("linform_uni")
    x = m.continuous("x", lb=1, ub=4)
    y = m.continuous("y", lb=0.5, ub=3)
    z = m.continuous("z", lb=-2, ub=2)
    m.subject_to(dm.log(x + 2 * y) + (x - y) ** 2 >= 1.2)
    m.subject_to(dm.exp(0.1 * z * y) <= 5)
    m.minimize(-dm.log(x + y) + 0.5 * (x - 2 * y) ** 2 + z)
    return m


def _band_model():
    # x**0.5 * y**1.5 * z over a positive box: the log-space band on the product.
    m = dm.Model("logspace_band")
    x = m.continuous("x", lb=0.5, ub=4)
    y = m.continuous("y", lb=1, ub=3)
    z = m.continuous("z", lb=0.2, ub=2)
    m.subject_to(x + y + z <= 6)
    m.minimize(-(x**0.5) * y**1.5 * z + 0.3 * x)
    return m


def _odd_model():
    # x**3 over [-1, 2] (straddles 0 on the real box, never on the default probe).
    m = dm.Model("odd_straddle")
    x = m.continuous("x", lb=-1, ub=2)
    y = m.continuous("y", lb=0, ub=3)
    m.subject_to(y >= x**3 - 1)
    m.minimize(y - 2 * x)
    return m


def _domain_model():
    # log(x - y) is defined on the real box (x - y >= 1) but not on [1, 7+k].
    m = dm.Model("probe_domain")
    x = m.continuous("x", lb=5, ub=10)
    y = m.continuous("y", lb=0, ub=4)
    m.subject_to(x * y <= 20)
    m.minimize(-dm.log(x - y) - 0.2 * y + 0.05 * x * x)
    return m


# (model, flags it also needs, the flag under test)
def _trig_model():
    # sin and cos of x - y over boxes of one curvature (sin > 0 on [0.1, 2.5],
    # cos < 0 on [1.7, 3.0]); the default probe box crosses zeros of both.
    m = dm.Model("trig")
    x = m.continuous("x", lb=0.6, ub=2.5)
    y = m.continuous("y", lb=0, ub=0.5)
    z = m.continuous("z", lb=2.2, ub=3.0)
    m.subject_to(dm.sin(x - y) >= 0.3)
    m.subject_to(x + z <= 4.5)
    m.minimize(-dm.sin(x - y) + dm.cos(z - y) + 0.1 * x)
    return m


def _repeated_power_model():
    # x**4 in two products: each makes its own ``x**4`` aux, and ``monomial_map``
    # keeps only one (ex7_3_6).
    m = dm.Model("repeated_power")
    x = m.continuous("x", lb=0.5, ub=1.5)
    y = m.continuous("y", lb=1, ub=2)
    z = m.continuous("z", lb=0, ub=1)
    m.subject_to(x**4 * y - x**4 * z >= 0.2)
    m.minimize(x**4 * z + y - 0.5 * x)
    return m


CASES = [
    pytest.param(_uni_model, (), UNI, id="linform"),
    pytest.param(_repeated_power_model, (), UNI, id="repeated-power"),
    pytest.param(_trig_model, (SUB,), UNI, id="sin-cos"),
    pytest.param(_band_model, (), UNI, id="logspace-band"),
    pytest.param(_odd_model, (), ODD, id="odd-hull"),
    pytest.param(_domain_model, (UNI,), SUB, id="subbox-probe"),
]


def _on(monkeypatch, flags):
    for f in flags:
        monkeypatch.setenv(f, "1")


@pytest.mark.parametrize("make, base, flag", CASES)
def test_declined_without_the_flag_admitted_with_it(monkeypatch, make, base, flag):
    _on(monkeypatch, base)
    assert sp.build_spatial_kernel_spec(make()) is None
    _on(monkeypatch, (flag,))
    spec = sp.build_spatial_kernel_spec(make())
    assert spec is not None
    if UNI in base + (flag,):
        assert len(spec["uni_ptr"]) - 1 >= 1
        assert len(spec["uni_meta"]) == 4 * (len(spec["uni_ptr"]) - 1)


@pytest.mark.parametrize("make, base, flag", CASES)
def test_kernel_root_lp_is_the_cold_build_lp(monkeypatch, make, base, flag):
    """Root LP of the kernel (propagation off) = the cold build's LP at the same box,
    so the kernel regenerates exactly the rows the producer claimed."""
    from discopt import _rust
    from discopt.solver_tuning import current

    _on(monkeypatch, base + (flag,))
    m = make()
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
    sign = float(rel.obj_sense_sign)
    assert res["root_bound"] == pytest.approx(r.fun, abs=1e-6, rel=1e-7), sign


@pytest.mark.parametrize("make, base, flag", CASES)
def test_solve_routes_to_the_kernel_and_agrees(monkeypatch, make, base, flag):
    off = make().solve(time_limit=60)
    assert off.status == "optimal"
    _on(monkeypatch, base + (flag,))
    on = make().solve(time_limit=60)
    assert on.status == "optimal"
    assert on.algorithm_route.startswith("native-spatial"), on.algorithm_route
    assert on.objective == pytest.approx(off.objective, abs=1e-5, rel=1e-5)


def test_admitted_specs_are_unchanged_by_the_flags(monkeypatch):
    """A model the producer already admitted gets the same spec with every flag on
    (the uni arrays are added, empty)."""

    def small():
        m = dm.Model("realpow_small")
        x = m.continuous("x", lb=0, ub=5)
        y = m.continuous("y", lb=0, ub=9)
        m.minimize(2 * x - x**1.5 + 0.3 * y - y**0.6 + x * y / 10)
        return m

    base = sp.build_spatial_kernel_spec(small())
    assert base is not None
    _on(monkeypatch, FLAGS)
    flagged = sp.build_spatial_kernel_spec(small())
    assert flagged is not None
    extra = set(flagged) - set(base)
    # ``uni_branch_through`` since the #2420 merge (``DISCOPT_KERNEL_UNI_BRANCH_THROUGH``).
    assert extra == {"uni_ptr", "uni_cols", "uni_coeffs", "uni_meta", "uni_branch_through"}
    assert list(flagged["uni_ptr"]) == [0]
    for k, v in base.items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(v, flagged[k], err_msg=k)
        else:
            assert v == flagged[k], k


def test_subbox_probe_is_inside_the_box_sign_definite_and_distinct():
    lb = np.array([0.0, -3.0, -5.0, 2.0, 0.0, -np.inf, 1.5, -2.0])
    ub = np.array([4.0, 1.0, -1.0, 2.0, 0.0, 3.0, np.inf, -2.0])
    lo, hi = sp._subbox_probe(lb, ub)
    checked = 0
    for k in range(len(lb)):
        assert hi[k] > lo[k]
        assert lo[k] > 0.0 or hi[k] < 0.0, k  # sign-definite, no zero bound
        if lb[k] < ub[k]:
            assert lb[k] <= lo[k] and hi[k] <= ub[k], k  # inside the real box
            checked += 1
    assert checked == 5
    assert len(set(np.round(lo, 12))) == len(lo)


def test_odd_hull_needs_the_real_pow_placeholders(monkeypatch):
    """The hull's tangent placeholders are the #2421 ``keep_tangent_shape`` machinery:
    with ``DISCOPT_KERNEL_REAL_POW=0`` the odd-hull flag cannot admit."""
    _on(monkeypatch, (ODD,))
    monkeypatch.setenv("DISCOPT_KERNEL_REAL_POW", "0")
    assert sp.build_spatial_kernel_spec(_odd_model()) is None


def _norm_model():
    # A Euclidean norm, sqrt((x - u)**2 + (y - v)**2): the default build lifts it to
    # an exact OA aux; the kernel would relax it as sqrt of an aux (secant only).
    m = dm.Model("norm")
    # The two boxes are apart, so the norm's argument stays >= 2 (no vertical
    # tangent of sqrt at 0).
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    u = m.continuous("u", lb=2, ub=3)
    v = m.continuous("v", lb=2, ub=3)
    m.subject_to(x + y >= 1)
    m.subject_to(u + v <= 5)
    m.minimize(dm.sqrt((x - u) ** 2 + (y - v) ** 2) + 0.1 * x)
    return m


def test_a_lift_certified_atom_declines(monkeypatch):
    """tspn05: the kernel's bound stalled (no certificate in 30 s) where the Python
    tree, with the norm's convex lift, certifies in 21 nodes. A ``UniTerm`` on a
    column the default build lifts declines. (The default probe box puts the norm's
    argument at 0, so the sub-box probe is needed for the admission below.)"""
    monkeypatch.setenv(UNI, "1")
    monkeypatch.setenv(SUB, "1")
    # ``DISCOPT_KERNEL_NORM_OA`` (default ON) admits this norm as a ``NormTerm``;
    # the lift decline is what this test observes.
    monkeypatch.setenv("DISCOPT_KERNEL_NORM_OA", "0")
    m = _norm_model()
    rel = ur.build_uniform_relaxation(m, skip_convex_lift=True, record_lift_cols=True)
    sqrt_ws = {spec[0] for spec in rel.linform_uni_kernel_specs if spec[3] == 5}
    assert sqrt_ws and sqrt_ws <= rel.lift_certified_cols
    # Recording changes nothing in the LP.
    plain = ur.build_uniform_relaxation(m, skip_convex_lift=True)
    assert plain.lift_certified_cols == frozenset()
    assert (sps.csr_matrix(plain.model._A_ub) != sps.csr_matrix(rel.model._A_ub)).nnz == 0
    assert sp.build_spatial_kernel_spec(m) is None
    # The decline is this rule: without the recorded columns the spec is admitted.
    orig = ur.build_uniform_relaxation

    def no_record(*a, **k):
        k["record_lift_cols"] = False
        return orig(*a, **k)

    monkeypatch.setattr(ur, "build_uniform_relaxation", no_record)
    assert sp.build_spatial_kernel_spec(m) is not None


def test_kernel_route_passes_the_callers_nlp_options(monkeypatch):
    """The native-kernel route's NLP solves (seed, multistart, repair) take the
    caller's ``pounce_options``, with each solve's wall cap only shortened by a
    caller's ``max_wall_time``. They used to drop them (#1533's alias test caught it
    once this module's flags routed its double-well model to the kernel). Passed as
    ``ipopt_options``: since #1615 (main) a non-empty ``pounce_options`` routes the
    solve to the Python tree instead (``_native_kernel_ignored_levers``)."""
    import discopt.solver as solver
    from discopt.solvers import nlp_pounce

    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    calls: list[dict] = []
    real = nlp_pounce.solve_nlp

    def spy(*args, **kwargs):
        calls.append(dict(kwargs.get("options") or {}))
        return real(*args, **kwargs)

    monkeypatch.setattr(nlp_pounce, "solve_nlp", spy)
    m = dm.Model("well")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    m.minimize((x**2 - 1) ** 2 + y**2 + 0.3 * x)
    m.subject_to(x + y >= -2)
    r = m.solve(ipopt_options={"tol": 1e-9, "max_wall_time": 100.0}, time_limit=20)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert calls, "no NLP solve was observed"
    assert all(c.get("tol") == 1e-9 for c in calls), calls
    assert all(c.get("max_wall_time", 0.0) <= 12.0 for c in calls), calls
    # The helper: caller over base, cap only shortened.
    o = solver._kernel_nlp_options({"tol": 1e-9, "max_wall_time": 0.5}, {"tol": 1e-7}, 4.0)
    assert o == {"tol": 1e-9, "max_wall_time": 0.5}
    assert solver._kernel_nlp_options(None, {"max_iter": 5}, 2.0)["max_wall_time"] == 2.0
    assert solver._kernel_heuristic_options({"max_wall_time": 9.0}) == {"max_wall_time": 3.0}
    assert solver._kernel_heuristic_options(None) is None
