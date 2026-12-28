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


def _small(which):
    return _circle() if which == "circle" else _kissing(*which)[0]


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
