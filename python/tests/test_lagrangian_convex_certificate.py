"""The bound of a nonconvex quadratic model whose Lagrangian is convex at some multipliers.

What the Shor certificate (``test_shor_relaxation_step.py``) rests on. What must hold:

* the charge of the joint quadratic test covers the curvature the matrix lacks;
* the bound is valid for ANY multipliers and any anchor, right or wrong, so a local
  optimum that is not global is never certified.

Every randomized test counts the comparisons it made and fails when it made none.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _lagrangian_certificate as lc
from discopt import solver as _solver
from discopt._relax.convexity import lagrangian as lag


def _parts(model):
    ev = _solver._make_evaluator(model)
    cl, cu = (np.asarray(b, float) for b in _solver._infer_constraint_bounds(model, ev))
    lb, ub = (np.asarray(b, float) for b in ev.variable_bounds)
    structure = lag.analyze_quadratic(model, [int(k) for k in ev._constraint_flat_sizes])
    return ev, structure, cl, cu, lb, ub


def _trust_region_outside():
    """``min (x - 1/2)^2`` with ``x^2 >= 1``: optimum 1/4 at 1, a local one of 9/4 at -1.

    No part of it has the right curvature (``x^2 >= 1`` is a nonconvex set), but
    ``1 + lam`` is the joint curvature: 1/2 at the global optimum, -1/2 at the local one.
    """
    m = dm.Model("outside")
    x = m.continuous("x", lb=-3.0, ub=3.0)
    m.minimize((x - 0.5) ** 2)
    m.subject_to(x**2 >= 1.0)
    return m


def _hyperbola():
    """``min x^2 + y^2`` with ``x y = 1``: the matrix is singular at the optimum 2."""
    m = dm.Model("hyperbola")
    x = m.continuous("x", lb=-1.0, ub=4.0)
    y = m.continuous("y", lb=-1.0, ub=4.0)
    m.minimize(x**2 + y**2)
    m.subject_to(x * y == 1.0)
    return m


def _circle():
    """A linear objective on ``x^2 + y^2 = 2``, a nonconvex set with a positive multiplier."""
    m = dm.Model("circle")
    x = m.continuous("x", lb=-3.0, ub=3.0)
    y = m.continuous("y", lb=-3.0, ub=3.0)
    m.minimize(x + y)
    m.subject_to(x**2 + y**2 == 2.0)
    return m


def _pooling():
    m = dm.Model("pool")
    x = m.continuous("x", lb=0.0, ub=2.0, shape=(3,))
    m.minimize(x[0] - x[1] - x[2])
    m.subject_to(x[0] * x[1] == 1.0)
    m.subject_to(x[1] + x[2] <= 2.0)
    return m


# ── The joint quadratic test ──────────────────────────────────────────────


@pytest.mark.smoke
def test_charge_covers_every_tangent():
    """``q(y) >= tangent of q at s - charge`` on random boxes, matrices and weights."""
    rng = np.random.default_rng(2904)
    checked = short = 0
    for _ in range(60):
        n = int(rng.integers(2, 7))
        quads = {}
        for r in range(3):
            idx = np.sort(rng.choice(n, size=int(rng.integers(1, n + 1)), replace=False))
            B = rng.normal(size=(idx.size, idx.size)) * 10.0 ** rng.integers(-3, 4)
            quads[r] = lag.QuadraticPart(idx, 0.5 * (B + B.T))
        st = lag.LagrangianStructure(None, quads)
        lam = rng.normal(size=3)
        lo = rng.normal(size=n) * 10.0 ** rng.integers(-2, 3, size=n)
        hi = lo + 10.0 ** rng.uniform(-3, 3, size=n)
        charge = lag.fold_charge(st, lam, lo, hi)
        assert charge is not None and charge >= 0.0
        M = np.zeros((n, n))
        for r, p in quads.items():
            M[np.ix_(p.idx, p.idx)] += lam[r] * p.Q
        # The corners in the direction of the most negative eigenvector are the worst case.
        v = np.linalg.eigh((hi - lo)[:, None] * M * (hi - lo)[None, :])[1][:, 0]
        ends = [(np.where(v > 0, lo, hi), np.where(v > 0, hi, lo))]
        ends += [tuple(rng.uniform(lo, hi, size=(2, n))) for _ in range(20)]
        for s, y in ends:
            rise = -(y - s) @ M @ (y - s)
            scale = np.abs(y - s) @ np.abs(M) @ np.abs(y - s)
            assert rise <= charge + 1e-12 * scale
            checked += 1
            short += rise > 0.0
    assert checked == 60 * 21 and short > 100


@pytest.mark.smoke
def test_charge_is_small_on_a_singular_matrix_and_scale_free():
    """``x^2 + y^2 - 2 x y`` is semidefinite but not definite: only round-off is charged,
    and rescaling a variable together with its box does not change it."""
    q = np.array([[1.0, -1.0], [-1.0, 1.0]])
    charges = []
    for scale in (1.0, 1e5):
        d = np.array([1.0, 1.0 / scale])
        st = lag.LagrangianStructure(
            None,
            {0: lag.QuadraticPart(np.arange(2), d[:, None] * q * d[None, :])},
        )
        width = np.array([4.0, 4.0 * scale])
        charges.append(lag.fold_charge(st, np.ones(1), np.zeros(2), width))
    assert 0.0 < charges[0] < 1e-12
    assert charges[1] == pytest.approx(charges[0], rel=0.5)


@pytest.mark.smoke
@pytest.mark.parametrize(
    "q, expected",
    [
        ([[2.0, 1.0], [1.0, 2.0]], 0.0),  # definite: nothing to charge at any width
        ([[1.0, 1.0], [1.0, 1.0]], None),  # singular: round-off times infinity
        ([[1.0, 2.0], [2.0, 1.0]], None),  # indefinite
        ([[-1.0, 0.0], [0.0, 1.0]], None),  # a negative entry alone in its block
        ([[1.0, 0.0], [0.0, 1.0]], 0.0),
    ],
)
def test_charge_over_an_unbounded_box(q, expected):
    st = lag.LagrangianStructure(None, {0: lag.QuadraticPart(np.arange(2), np.array(q))})
    inf = np.full(2, np.inf)
    assert lag.fold_charge(st, np.ones(1), -inf, inf) == expected


# ── Which models are tried ────────────────────────────────────────────────


@pytest.mark.smoke
def test_analyze_declines_what_cannot_work():
    assert _parts(_circle())[1] is not None
    assert _parts(_trust_region_outside())[1] is not None
    # x0 x1 with neither squared: no multiplier but zero gives a semidefinite matrix.
    assert _parts(_pooling())[1] is None

    m = dm.Model("convex")
    x = m.continuous("x", lb=-1.0, ub=1.0)
    m.minimize(x**2)
    m.subject_to(x**2 <= 0.5)
    assert _parts(m)[1] is None  # the convex route's

    # Only the objective is curved: no multiplier reaches its curvature.
    m = dm.Model("box_qp")
    x = m.continuous("x", lb=-1.0, ub=1.0, shape=(2,))
    m.minimize(x[0] ** 2 - x[1] ** 2)
    m.subject_to(x[0] + x[1] <= 1.0)
    assert _parts(m)[1] is None

    m = dm.Model("sine_row")
    x = m.continuous("x", lb=-4.0, ub=4.0)
    m.minimize(x**2)
    m.subject_to(dm.sin(x) == 0.5)
    assert _parts(m)[1] is None


# ── Soundness of the bound ────────────────────────────────────────────────


@pytest.mark.smoke
@pytest.mark.parametrize(
    "build, optimum",
    [
        (_trust_region_outside, 0.25),
        (_hyperbola, 2.0),
        (_circle, -2.0),
    ],
)
def test_bound_is_valid_for_any_multipliers(build, optimum):
    ev, st, cl, cu, lb, ub = _parts(build())
    rng = np.random.default_rng(7)
    finite = 0
    for k in range(150):
        lam = rng.normal(size=cl.size) * 10.0 ** rng.integers(-2, 2)
        x = rng.uniform(lb, ub)
        bound = lc.lagrangian_bound(st, ev, x, lam, lb, ub, cl, cu)
        assert bound <= optimum + 1e-9, (k, lam, x, bound)
        finite += np.isfinite(bound)
    assert finite > 50


def test_bound_is_valid_on_random_quadratic_models():
    """Indefinite rows with both kinds of sense: never above a sampled feasible value."""
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(25):
        m = dm.Model("random")
        x = m.continuous("x", lb=-1.0, ub=1.0, shape=(3,))

        def quad(q, x=x):
            return dm.sum(
                [
                    float(q[i, j]) * (x[i] ** 2 if i == j else x[i] * x[j])
                    for i in range(3)
                    for j in range(3)
                ]
            )

        q0, q1, q2 = rng.normal(size=(3, 3, 3))
        c0, c1, c2 = rng.normal(size=(3, 3))
        m.minimize(quad(q0) + dm.sum([float(c0[i]) * x[i] for i in range(3)]))
        m.subject_to(quad(q1) + dm.sum([float(c1[i]) * x[i] for i in range(3)]) <= 0.3)
        m.subject_to(quad(q2) + dm.sum([float(c2[i]) * x[i] for i in range(3)]) >= -0.3)
        ev, st, cl, cu, lb, ub = _parts(m)
        assert st is not None
        pts = rng.uniform(-1.0, 1.0, size=(4000, 3))
        val = [np.einsum("ki,ij,kj->k", pts, q, pts) for q in (q0, q1, q2)]
        ok = (val[1] + pts @ c1 <= 0.3) & (val[2] + pts @ c2 >= -0.3)
        best = float(np.min((val[0] + pts @ c0)[ok]))
        for _ in range(6):
            lam = np.array([rng.uniform(0, 3), -rng.uniform(0, 3)])
            bound = lc.lagrangian_bound(st, ev, pts[ok][0], lam, lb, ub, cl, cu)
            assert np.isfinite(bound) and bound <= best + 1e-9
            checked += 1
    assert checked == 150


# ── The certificate ───────────────────────────────────────────────────────


@pytest.mark.smoke
@pytest.mark.parametrize(
    "x, value, expected",
    [
        (1.0, 0.25 - 1e-6, 0.25 - 1e-6),  # the bound meets the global optimum
        (1.0, 0.25 + 1e-12, 0.25),  # above it by rounding: reported as the objective
        (-1.0, 0.25 - 1e-6, None),  # a local optimum of 9/4, far above the bound
        (1.0, 0.26, None),  # a premise failed: refused, never quietly lowered
        (0.5, 0.0, None),  # violates x^2 >= 1
    ],
)
def test_certify_compares_the_known_bound_with_the_point(x, value, expected):
    m = _trust_region_outside()
    ev, _st, _cl, _cu, lb, ub = _parts(m)
    point = type("R", (), {"x": np.array([x])})()
    known = lc.KnownBound(value, np.array([-0.5]))
    got = lc.certify(m, ev, point, lb, ub, gap_tolerance=1e-4, known=known)
    if expected is None:
        assert got is None
    else:
        assert got.bound == pytest.approx(expected, abs=1e-15) and got.bound <= 0.25
