"""#2430: sign-flip symmetry of the native kernel spec (``DISCOPT_KERNEL_SIGN_SYMMETRY``).

``discopt._relax.spatial_symmetry`` finds column sets whose negation maps the kernel
spec onto itself and bounds one private column of each at 0. These tests check the
detector on models with a known reflection and on near misses that must find none, an
orbit test that is independent of the detector's own verification (lift random points
through the spec's terms and compare row slacks and objective under each flip), and
certified solves OFF vs ON.
"""

from __future__ import annotations

import itertools
import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.spatial_symmetry import (
    SIGN_SYMMETRY_STATS,
    break_sign_symmetries,
    detect_sign_symmetries,
)

pytestmark = pytest.mark.usefixtures("no_shor_step")


def _spec(model) -> dict:
    spec = build_spatial_kernel_spec(model)
    assert spec is not None
    return {k: v for k, v in spec.items() if not k.startswith("meta_")}


def _kissing(n_pts=3, dim=2):
    """Points on the unit sphere in R^dim, maximize the smallest squared distance:
    the kissing-number structure of MINLPLib ``knp*``. Negating one coordinate of
    every point at once maps the model onto itself."""
    m = dm.Model("kiss")
    pts = [[m.continuous(f"p{i}_{d}", lb=-1, ub=1) for d in range(dim)] for i in range(n_pts)]
    t = m.continuous("t", lb=0, ub=4)
    m.maximize(t)
    for p in pts:
        m.subject_to(sum(v**2 for v in p) == 1)
    for a, b in itertools.combinations(pts, 2):
        m.subject_to(sum((u - v) ** 2 for u, v in zip(a, b)) >= t)
    return m, pts


def _flipped_orig(gens, n_orig):
    return sorted(tuple(int(j) for j in fl if j < n_orig) for _f, fl in gens)


def test_detects_the_coordinate_reflections_of_a_kissing_model():
    m, _pts = _kissing(3, 2)
    spec = _spec(m)
    gens, info = detect_sign_symmetries(spec)
    assert info["declined"] is None and info["n_dropped"] == 0
    assert info["n_checks"] > 0
    # Columns 0..5 are p0_0, p0_1, p1_0, ...: one generator per coordinate axis.
    assert _flipped_orig(gens, int(spec["n_orig"])) == [(0, 2, 4), (1, 3, 5)]
    # Each private column is flipped by its own generator only.
    privs = [f for f, _ in gens]
    for f, fl in gens:
        assert f in set(fl.tolist())
        assert all(f not in set(fl2.tolist()) for f2, fl2 in gens if f2 != f)
    assert len(privs) == 2
    # In R^3, one reflection per axis.
    gens3, _ = detect_sign_symmetries(_spec(_kissing(4, 3)[0]))
    assert len(gens3) == 3


def _circle(extra=None, ylo=-1.0, ycost=0.0):
    """min t s.t. t >= x, x^2 + y^2 == 1: negating y is the only symmetry."""
    m = dm.Model("circle")
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=ylo, ub=1)
    t = m.continuous("t", lb=-2, ub=2)
    m.minimize(t + ycost * y)
    m.subject_to(t >= x)
    m.subject_to(x**2 + y**2 == 1)
    if extra is not None:
        extra(m, x, y, t)
    return m


def test_detects_a_lone_reflection():
    spec = _spec(_circle())
    gens, info = detect_sign_symmetries(spec)
    assert _flipped_orig(gens, int(spec["n_orig"])) == [(1,)]


@pytest.mark.parametrize(
    "case",
    [
        "asymmetric_box",
        "cost_on_flipped",
        "row_without_mirror",
        "odd_power",
        "bilinear_with_constant",
        "atom",
    ],
)
def test_near_misses_find_no_flip_of_y(case):
    kw: dict = {}
    if case == "asymmetric_box":
        kw["ylo"] = -0.5
    elif case == "cost_on_flipped":
        kw["ycost"] = 0.1
    elif case == "row_without_mirror":
        kw["extra"] = lambda m, x, y, t: m.subject_to(y <= 0.5)
    elif case == "odd_power":
        kw["extra"] = lambda m, x, y, t: m.subject_to(y**3 + x <= 1.5)
    elif case == "bilinear_with_constant":
        kw["extra"] = lambda m, x, y, t: m.subject_to((y + 0.5) * x <= 0.75)
    elif case == "atom":
        kw["extra"] = lambda m, x, y, t: m.subject_to(dm.exp(y) <= 2.5)
    spec = _spec(_circle(**kw))
    gens, info = detect_sign_symmetries(spec)
    assert info["declined"] is None
    assert all(1 not in set(fl.tolist()) for _f, fl in gens), (case, gens)


def _lift(spec, rng, n_samples):
    """Random points of the spec's box with every lifted column set by its own
    definition (bilinear, monomial, affine square, affine-form product)."""
    n = int(spec["n_cols"])
    lo = np.asarray(spec["global_lo"], dtype=float)
    hi = np.asarray(spec["global_hi"], dtype=float)
    kinds = np.asarray(spec["term_kind"])
    out_cols = {int(c) for c in spec["term_out"]} | {int(w) for w in spec["blf_w"]}
    assert set(int(k) for k in kinds) <= {0, 1, 2}, "test models use kinds 0-2 only"
    ap, bp = spec["blf_a_ptr"], spec["blf_b_ptr"]
    pts = []
    for _ in range(n_samples):
        x = rng.uniform(lo, hi)
        x[[j for j in range(n) if j in out_cols]] = 0.0
        for _sweep in range(3):  # terms may feed each other
            for k in range(len(kinds)):
                i, o, p = int(spec["term_i"][k]), int(spec["term_out"][k]), int(spec["term_p"][k])
                if kinds[k] == 0:
                    x[o] = x[i] * x[int(spec["term_j"][k])]
                elif kinds[k] == 1:
                    x[o] = x[i] ** p
                else:
                    x[o] = (spec["term_coeff"][k] * x[i] + spec["term_cst"][k]) ** 2
            for k, w in enumerate(spec["blf_w"]):
                a = slice(ap[k], ap[k + 1])
                b = slice(bp[k], bp[k + 1])
                av = (
                    np.dot(spec["blf_a_coeffs"][a], x[spec["blf_a_cols"][a]])
                    + spec["blf_a_const"][k]
                )
                bv = (
                    np.dot(spec["blf_b_coeffs"][b], x[spec["blf_b_cols"][b]])
                    + spec["blf_b_const"][k]
                )
                x[int(w)] = av * bv
        pts.append(x)
    return pts


def _slacks(spec, x):
    rp = spec["fixed_row_ptr"]
    return np.array(
        [
            spec["fixed_rhs"][r]
            - np.dot(
                spec["fixed_coeffs"][rp[r] : rp[r + 1]], x[spec["fixed_cols"][rp[r] : rp[r + 1]]]
            )
            for r in range(len(rp) - 1)
        ]
    )


@pytest.mark.parametrize("shape", [(3, 2), (4, 3)])
def test_every_flip_maps_rows_and_objective_onto_themselves(shape):
    """The orbit test: for lifted random points ``x``, the flipped point is again a
    lifted point (the terms agree) whose row slacks are a permutation of ``x``'s and
    whose objective is ``x``'s. So a feasible point maps to a feasible point of equal
    value, which is what makes bounding the private columns sound."""
    m, _ = _kissing(*shape)
    spec = _spec(m)
    gens, _ = detect_sign_symmetries(spec)
    assert gens
    rng = np.random.default_rng(2430)
    c = np.asarray(spec["c"], dtype=float)
    n_compared = 0
    for x in _lift(spec, rng, 25):
        sx = np.sort(_slacks(spec, x))
        for _f, fl in gens:
            y = x.copy()
            y[fl] = -y[fl]
            (relift,) = _lift({**spec, "global_lo": y, "global_hi": y}, rng, 1)
            np.testing.assert_allclose(relift, y, rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.sort(_slacks(spec, y)), sx, rtol=0, atol=1e-12)
            assert float(c @ y) == pytest.approx(float(c @ x), abs=1e-12)
            n_compared += 1
    assert n_compared >= 25 * len(gens)


def test_break_bounds_private_columns_and_never_mutates_the_input():
    m, _ = _kissing(3, 2)
    spec = _spec(m)
    lo_before = np.array(spec["global_lo"], dtype=float, copy=True)
    applied = SIGN_SYMMETRY_STATS["applied"]
    out, info = break_sign_symmetries(spec)
    np.testing.assert_array_equal(np.asarray(spec["global_lo"], dtype=float), lo_before)
    privs = [f for f, _ in info["generators"]]
    assert len(privs) == 2
    lo = np.asarray(out["global_lo"])
    assert all(lo[f] == 0.0 for f in privs)
    changed = np.nonzero(lo != lo_before)[0].tolist()
    assert sorted(changed) == sorted(privs)
    assert SIGN_SYMMETRY_STATS["applied"] == applied + 1


def _small(which):
    return _circle() if which == "circle" else _kissing(*which)[0]


@pytest.mark.parametrize("which", ["circle", (2, 2), (2, 3)])
def test_certified_solves_agree_off_and_on(monkeypatch, which):
    results = {}
    for arm in ("0", "1"):
        monkeypatch.setenv("DISCOPT_KERNEL_SIGN_SYMMETRY", arm)
        before = SIGN_SYMMETRY_STATS["applied"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = _small(which).solve(time_limit=60)
        assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
        assert r.status == "optimal" and r.gap_certified, (arm, r.status, r.bound)
        # Probe fired (CLAUDE.md section 6) on the ON arm and not on the OFF arm.
        assert (SIGN_SYMMETRY_STATS["applied"] > before) == (arm == "1")
        results[arm] = r
    assert results["1"].objective == pytest.approx(results["0"].objective, rel=1e-6, abs=1e-7)


def test_bound_stays_valid_on_a_symmetric_tree(monkeypatch):
    """Three points on the circle (optimum 3, an equilateral triangle): the tree does
    not close within the node budget in either arm, and both upper bounds stay at
    or above the optimum; the broken tree's is no looser. Measured at 500 nodes: 3.0157
    unbroken, 3.0009 broken. (3,000 until #2826: 15.2 s on CI, over the fast budget, and
    the broken tree now closes in 843 nodes.)"""
    bounds = {}
    for arm in ("0", "1"):
        monkeypatch.setenv("DISCOPT_KERNEL_SIGN_SYMMETRY", arm)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = _kissing(3, 2)[0].solve(max_nodes=500, deterministic=True, time_limit=120)
        assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
        assert r.status == "node_limit", (arm, r.status)
        assert r.objective == pytest.approx(3.0, rel=1e-6)
        assert r.bound >= 3.0 - 1e-7, (arm, r.bound)
        bounds[arm] = r.bound
    assert bounds["1"] <= bounds["0"] + 1e-9, bounds
