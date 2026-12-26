"""Global optimality from one local solve, when the Lagrangian is convex at its multipliers.

``DISCOPT_LAGRANGIAN_CONVEX`` (default off). What must hold:

* the charge of the joint quadratic test covers the curvature the matrix lacks;
* the bound is valid for ANY multipliers and any anchor, right or wrong, so a local
  optimum that is not global is never certified;
* the flag changes nothing when it is off, and a model it declines still solves.

Every randomized test counts the comparisons it made and fails when it made none.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _lagrangian_certificate as lc
from discopt import solver as _solver
from discopt._relax.convexity import lagrangian as lag
from discopt._relax.convexity import termwise

FLAG = "DISCOPT_LAGRANGIAN_CONVEX"
ROUTE = "lagrangian-convex"

pytestmark = pytest.mark.usefixtures("no_shor_step")


def _parts(model):
    ev = _solver._make_evaluator(model)
    cl, cu = (np.asarray(b, float) for b in _solver._infer_constraint_bounds(model, ev))
    lb, ub = (np.asarray(b, float) for b in ev.variable_bounds)
    structure = lag.analyze(model, [int(k) for k in ev._constraint_flat_sizes])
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
    """``min x^2 + y^2`` with ``x y = 1``: the matrix is singular at the optimum 2.

    The negative lower bounds keep it off the geometric-programming route."""
    m = dm.Model("hyperbola")
    x = m.continuous("x", lb=-1.0, ub=4.0)
    y = m.continuous("y", lb=-1.0, ub=4.0)
    m.minimize(x**2 + y**2)
    m.subject_to(x * y == 1.0)
    return m


def _circle(maximize=False):
    """A linear objective on ``x^2 + y^2 = 2``, a nonconvex set with a positive multiplier."""
    m = dm.Model("circle")
    x = m.continuous("x", lb=-3.0, ub=3.0)
    y = m.continuous("y", lb=-3.0, ub=3.0)
    if maximize:
        m.maximize(x + y)
    else:
        m.minimize(x + y)
    m.subject_to(x**2 + y**2 == 2.0)
    return m


def _exp_equality():
    """A convex equality no quadratic test can read: ``min y - x``, ``e^x + e^-y = 2``."""
    m = dm.Model("exp_equality")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    y = m.continuous("y", lb=-2.0, ub=2.0)
    m.minimize(y - x)
    m.subject_to(dm.exp(x) + dm.exp(-y) == 2.0)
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
        st = lag.LagrangianStructure(0, np.full(3, lag.UNKNOWN), None, quads)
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
            0,
            np.full(1, lag.UNKNOWN),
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
    st = lag.LagrangianStructure(
        0, np.full(1, lag.UNKNOWN), None, {0: lag.QuadraticPart(np.arange(2), np.array(q))}
    )
    inf = np.full(2, np.inf)
    assert lag.fold_charge(st, np.ones(1), -inf, inf) == expected


# ── Which models are tried ────────────────────────────────────────────────


@pytest.mark.smoke
def test_convex_sides_follow_the_curvature():
    st = lag.LagrangianStructure(
        0,
        np.array([lag.AFFINE, lag.CONVEX, lag.CONCAVE, lag.UNKNOWN]),
        None,
        {3: lag.QuadraticPart(np.arange(1), np.eye(1))},
    )
    cl, cu = np.zeros(4), np.ones(4)
    lo, hi = lag.convex_sides(st, cl, cu)
    assert lo.tolist() == [0.0, -np.inf, 0.0, -np.inf]
    assert hi.tolist() == [1.0, 1.0, np.inf, np.inf]
    lo, hi = lag.convex_sides(st, cl, cu, fold=True)
    assert lo.tolist() == [0.0, -np.inf, 0.0, 0.0]
    assert hi.tolist() == [1.0, 1.0, np.inf, 1.0]


@pytest.mark.smoke
def test_analyze_declines_what_cannot_work():
    assert _parts(_circle())[1] is not None
    assert _parts(_trust_region_outside())[1] is not None
    assert _parts(_exp_equality())[1] is not None
    # x0 x1 with neither squared: no multiplier but zero gives a semidefinite matrix.
    assert _parts(_pooling())[1] is None

    m = dm.Model("convex")
    x = m.continuous("x", lb=-1.0, ub=1.0)
    m.minimize(x**2)
    m.subject_to(x**2 <= 0.5)
    assert _parts(m)[1] is None  # the convex route's

    m = dm.Model("sine_row")
    x = m.continuous("x", lb=-4.0, ub=4.0)
    m.minimize(x**2)
    m.subject_to(dm.sin(x) == 0.5)
    assert _parts(m)[1] is None

    m = dm.Model("sine_objective")
    x = m.continuous("x", lb=-4.0, ub=4.0)
    m.minimize(dm.sin(x))
    m.subject_to(x**2 == 4.0)
    assert _parts(m)[1] is None


# ── Soundness of the bound ────────────────────────────────────────────────


@pytest.mark.smoke
@pytest.mark.parametrize(
    "build, optimum",
    [
        (_trust_region_outside, 0.25),
        (_hyperbola, 2.0),
        (_circle, -2.0),
        (_exp_equality, 0.0),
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
        assert st is not None and st.can_fold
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


@pytest.mark.smoke
def test_a_bound_above_a_feasible_value_is_refused(monkeypatch):
    """A bound the point contradicts means a premise failed: no certificate, never a
    bound quietly lowered to the incumbent."""
    m = _circle()
    ev, st, _cl, _cu, lb, ub = _parts(m)
    point = type("R", (), {"x": np.array([-1.0, -1.0]), "multipliers": np.array([0.5])})()
    assert lc.certify(st, m, ev, point, lb, ub, gap_tolerance=1e-4).bound <= -2.0
    monkeypatch.setattr(lc, "lagrangian_bound", lambda *a, **k: -1.9999)
    assert lc.certify(st, m, ev, point, lb, ub, gap_tolerance=1e-4) is None


# ── The multiplier split between a row and the bound it implies ───────────


@pytest.mark.smoke
def test_a_bound_implied_by_a_row_gives_its_multiplier_back():
    """``x^2 <= 1.21`` and ``x <= 1.1`` are both active: either can hold the slope of
    ``-2.2 x``. On the row it is curvature, on the bound it is not."""

    class Ev:
        n_constraints, n_variables = 1, 1

        @staticmethod
        def evaluate_jacobian(x):
            return np.array([[2.0 * x[0]]])

    args = (np.array([1.21]), np.array([-2.2]), np.array([-1.1]), np.array([1.1]))
    sides = (np.array([-np.inf]), np.array([1.21]))
    lam = lc._multipliers_on_rows(Ev(), np.array([1.1]), np.array([0.3]), *args, *sides)
    assert lam == pytest.approx([1.0])
    # Nothing to move when the bound carries nothing.
    assert lc._multipliers_on_rows(Ev(), np.array([1.1]), np.array([1.0]), *args, *sides) is None


# ── The route ─────────────────────────────────────────────────────────────


@pytest.mark.smoke
@pytest.mark.parametrize(
    "build, optimum",
    [
        (_circle, -2.0),
        (lambda: _circle(maximize=True), 2.0),
        (_hyperbola, 2.0),
        (_exp_equality, 0.0),
    ],
)
def test_certifies_without_branching(build, optimum, monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    m = build()
    r = m.solve(time_limit=30)
    assert ROUTE in r.algorithm_route
    assert r.status == "optimal" and r.gap_certified and r.bound_valid
    assert r.bound_source == "lagrangian_dual"
    assert r.node_count == 0
    assert r.objective == pytest.approx(optimum, abs=1e-6)
    assert r.bound == pytest.approx(optimum, abs=1e-3)
    sign = -1.0 if optimum == 2.0 and "circle" in m.name else 1.0
    assert sign * r.bound <= sign * r.objective + 1e-12


@pytest.mark.smoke
@pytest.mark.parametrize("start, certified", [(1.2, True), (-1.2, False)])
def test_a_local_optimum_that_is_not_global_is_not_certified(start, certified):
    m = _trust_region_outside()
    r = lc.solve_by_lagrangian(
        m,
        30.0,
        None,
        time.perf_counter(),
        "pounce",
        initial_point=np.array([start]),
        warm_start=None,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
    )
    if certified:
        assert r is not None and r.objective == pytest.approx(0.25, abs=1e-6)
        assert r.bound <= r.objective
    else:
        assert r is None


@pytest.mark.smoke
@pytest.mark.parametrize("kind, optimum", [("compl", -0.5 + 1.75**0.5), ("sos1", 2.0**0.5)])
def test_conditions_that_are_not_rows_are_respected(kind, optimum, monkeypatch):
    """``max x + y`` on the circle is 2 without the extra condition, which no multiplier
    of the algebraic rows knows about."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model(kind)
    z = m.continuous("z", lb=-3.0, ub=3.0, shape=(2,))
    m.maximize(z[0] + z[1])
    m.subject_to(z[0] ** 2 + z[1] ** 2 == 2.0)
    if kind == "compl":
        m.complementarity(z[0] + 0.5, z[1] + 0.5)
    else:
        m.sos1(z)
    r = m.solve(time_limit=30)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(optimum, abs=1e-5)


@pytest.mark.smoke
def test_not_started_once_the_time_is_spent(monkeypatch):
    monkeypatch.setattr(_solver, "_make_evaluator", lambda *a: pytest.fail("started late"))
    t_start = time.perf_counter() - 31.0
    args = dict(initial_point=None, warm_start=None, gap_tolerance=1e-4, abs_gap_tolerance=None)
    assert lc.solve_by_lagrangian(_circle(), 30.0, None, t_start, "pounce", **args) is None


@pytest.mark.smoke
def test_off_by_default_and_declined_models_still_solve(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setattr(lc, "solve_by_lagrangian", lambda *a, **k: pytest.fail("flag is off"))
    r = _circle().solve(time_limit=30)
    assert ROUTE not in r.algorithm_route
    assert r.objective == pytest.approx(-2.0, abs=1e-3)
    monkeypatch.undo()

    monkeypatch.setenv(FLAG, "1")
    r = _pooling().solve(time_limit=30)
    assert ROUTE not in r.algorithm_route
    assert r.status == "optimal" and r.objective == pytest.approx(-1.5, abs=1e-3)


@pytest.mark.smoke
def test_the_flag_refuses_a_value_it_does_not_know(monkeypatch):
    monkeypatch.setenv(FLAG, "O")
    with pytest.raises(ValueError, match=FLAG):
        lc.lagrangian_convex_enabled()


@pytest.mark.smoke
@pytest.mark.parametrize("recorded", [None, "sentinel"])
def test_the_recorded_proof_region_survives(recorded):
    """The search that follows a refusal reads the region its own classification left."""
    m = _circle()
    m.__dict__.pop(termwise._REGION_ATTR, None)
    if recorded is not None:
        m.__dict__[termwise._REGION_ATTR] = recorded
    lc.solve_by_lagrangian(
        m,
        30.0,
        None,
        time.perf_counter(),
        "pounce",
        initial_point=None,
        warm_start=None,
        gap_tolerance=1e-4,
        abs_gap_tolerance=None,
    )
    assert m.__dict__.get(termwise._REGION_ATTR) == recorded
