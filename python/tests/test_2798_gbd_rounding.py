"""GBD optimality cuts and the objective floor carry their rounding (#2798).

``f`` and ``mu.g`` cancel in the Lagrangian a cut is built from. Formed in binary64, the
cut's constant could exceed the value function by the rounding of the large terms, and the
master bound, which is reported as valid and can certify, exceeded the optimum with it.
Oracles here are exact rationals.
"""

from __future__ import annotations

from fractions import Fraction as F

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.decomposition.benders import gbd
from discopt.decomposition.benders._lagrangian_bound import (
    LagrangianBounder,
    _box_min_linear,
    exact_dot,
    round_down,
    round_up,
)

pytest.importorskip("pounce")


def _cancelling(where: str, seed: int, k: float = 1e6, n: int = 40):
    """``K sum(p) - K sum(q) - const`` around 0 with fixed ``p, q ~ 1e4``; returns the
    model and its exact optimum (at ``b = 0``, ``y = 1``)."""
    rng = np.random.default_rng(seed)
    p, q = rng.uniform(1e4, 1.1e4, n), rng.uniform(1e4, 1.1e4, n)
    exact = F(k) * (sum(map(F, p.tolist())) - sum(map(F, q.tolist())))
    shift = float(exact)
    m = Model()
    b = m.binary("b", shape=(2,))
    u = m.continuous("u", shape=(n,), lb=p, ub=p)
    w = m.continuous("w", shape=(n,), lb=q, ub=q)
    y = m.continuous("y", lb=-4, ub=4)
    big = k * dm.sum(u) - k * dm.sum(w) - shift
    base = (y - 1) ** 2 + b[0] + 2 * b[1]
    if where == "objective":
        m.minimize(base + big)
    else:
        t = m.continuous("t", lb=-100, ub=100)
        m.minimize(base + t)
        m.subject_to((big if where == "affine row" else big + (y - 1) ** 2) <= t)
    m.subject_to(b[0] + b[1] <= 2)
    return m, exact - F(shift)


@pytest.mark.parametrize("where", ["objective", "affine row", "nonlinear row"])
def test_gbd_bound_does_not_exceed_the_exact_optimum(where):
    checked = 0
    for seed in range(4):
        m, opt = _cancelling(where, seed)
        r = gbd.solve_gbd(m, max_iterations=10)
        assert r.bound is not None
        assert F(r.bound) <= opt + F(1, 10**6), (seed, float(F(r.bound) - opt))
        checked += 1
    assert checked == 4


def _random_case(rng, n=6, rows=4):
    """A convex model with cancelling rows, a point, and multipliers of either size."""
    m = Model()
    b = m.binary("b", shape=(2,))
    y = m.continuous("y", shape=(n,), lb=-1e4, ub=1e4)
    m.minimize(dm.sum(y) * 1e5 + (y[0] - 1) ** 2 - b[0])
    a = rng.uniform(-1e5, 1e5, (rows, n))
    for i in range(rows):
        body = dm.sum([float(a[i, j]) * y[j] for j in range(n)]) + float(a[i, 0]) * b[1]
        m.subject_to(body <= 3.0 if i % 2 else body + 0.3 * y[1] ** 2 <= 3.0)
    point = np.concatenate([rng.integers(0, 2, 2).astype(float), rng.uniform(-1e4, 1e4, n)])
    return m, a, point, rng.uniform(0, 1e6, rows)


def test_the_constant_and_the_floor_hold_in_exact_arithmetic():
    """``const + s.x <= L(z)`` and ``floor <= max(f(z), L(z))`` at box points, minimizers
    included. The floor is the better of a bound on ``f`` and one on ``L``, and on the
    feasible set, where it is used, ``L <= f``."""
    rng = np.random.default_rng(2798)
    checked = 0
    for _ in range(20):
        m, a, p, mu = _random_case(rng)
        ev = make_evaluator(m)
        lb, ub = np.r_[0.0, 0.0, [-1e4] * 6], np.r_[1.0, 1.0, [1e4] * 6]
        mcols, scols = np.array([0, 1]), np.arange(2, 8)
        jac = np.asarray(ev.evaluate_jacobian(p))
        grad = np.asarray(ev.evaluate_gradient(p))
        g = np.asarray(ev.evaluate_constraints(p))
        low = LagrangianBounder(ev, m._objective.expression, mcols, scols, lb, ub).bound(
            p, float(ev.evaluate_objective(p)), grad, mu, g, jac
        )
        assert low.const is not None and low.floor is not None and low.slope is not None
        s = low.slope

        def objective(z):
            z = [F(float(v)) for v in z]
            return F(10**5) * sum(z[2:]) + (z[2] - 1) ** 2 - z[0]

        def lagrangian(z):
            total = objective(z)
            z = [F(float(v)) for v in z]
            y = z[2:]
            for i in range(len(mu)):
                gi = sum(F(float(a[i, j])) * y[j] for j in range(6))
                gi += F(float(a[i, 0])) * z[1] - 3
                gi += 0 if i % 2 else F(0.3) * y[1] ** 2
                total += F(float(mu[i])) * gi
            return total

        slope = grad + jac.T @ mu
        corner = np.where(slope > 0, lb, ub)
        for z in (p, corner, np.r_[p[:2], corner[2:]], rng.uniform(lb, ub)):
            assert low.const + exact_dot(s, z[:2]) <= lagrangian(z)
            assert low.floor <= max(objective(z), lagrangian(z))
            checked += 1
        # Not vacuous: at p the only gap is the recourse box minimum.
        m_y, finite = _box_min_linear(slope, p, scols, lb, ub)
        assert finite
        gap = lagrangian(p) + m_y - (low.const + exact_dot(s, p[:2]))
        assert float(gap) <= 1e-6 * float(abs(m_y))
    assert checked == 80


def test_an_unbounded_rounding_error_withholds_the_bound(monkeypatch):
    from discopt._relax.tangent_rounding import TangentErrors

    m, _ = _cancelling("nonlinear row", 0, k=1.0)
    assert gbd.solve_gbd(m, max_iterations=5).bound is not None
    monkeypatch.setattr(TangentErrors, "slack", lambda *a, **k: float("inf"))
    r = gbd.solve_gbd(m, max_iterations=5)
    assert r.bound is None and not r.gap_certified


def test_box_minimum_is_exact_and_charges_small_slopes_on_finite_sides():
    lb, ub = np.array([-1e12, -1e20]), np.array([1e12, 1e20])
    # 1e-10 is "stationary" only where the side is open; on a finite one it moves the
    # minimum by 1e-10 * 1e12.
    val, finite = _box_min_linear(np.array([1e-10, 1e-10]), np.zeros(2), range(2), lb, ub)
    assert finite and val == F(1e-10) * F(-1e12)
    _, finite = _box_min_linear(np.array([0.0, 1.0]), np.zeros(2), range(2), lb, ub)
    assert not finite


def test_directed_rounding():
    third = F(1, 3)
    assert F(round_down(third)) < third < F(round_up(third))
    assert round_down(F(0.1)) == round_up(F(0.1)) == 0.1


# ── open sides ───────────────────────────────────────────────────────────────


def _open_bound(lo, hi, mu, rows=False):
    """The bound of ``min 0.1 (z + w) + (y - 1)^2`` with ``0.3 (z + s w) <= y`` at one
    point. The slopes are ``0.1 +- 0.3 mu``. ``s`` keeps the row from implying a bound on
    either open column."""
    s = -1.0 if (lo > -1e19) != (hi < 1e19) else 1.0
    m = Model()
    z = m.integer("z", lb=lo, ub=hi)
    w = m.integer("w", lb=lo, ub=hi)
    y = m.continuous("y", lb=-50, ub=50)
    m.minimize(0.1 * z + 0.1 * w + (y - 1) ** 2)
    m.subject_to(0.3 * z + 0.3 * s * w - y <= 0)
    if rows:
        for v in (z, w):
            m.subject_to(v + y <= 40)
            m.subject_to(v - y >= -90)
    ev = make_evaluator(m)
    p = np.array([3.0, 2.0, 0.9])
    low = LagrangianBounder(
        ev, m._objective.expression, np.array([0, 1]), np.array([2]), *ev.variable_bounds
    ).bound(
        p,
        float(ev.evaluate_objective(p)),
        np.asarray(ev.evaluate_gradient(p)),
        np.r_[mu, np.zeros(ev.n_constraints - 1)],
        np.asarray(ev.evaluate_constraints(p)),
        np.asarray(ev.evaluate_jacobian(p)),
    )
    exact = [F(0.1) + F(mu) * F(0.3), F(0.1) + F(mu) * F(0.3 * s)]
    return low, exact


@pytest.mark.parametrize("lo, hi", [(0, 1e20), (-1e20, 10)])
def test_a_one_sided_master_slope_is_rounded_towards_the_finite_side(lo, hi):
    """The rounding of the slope times the distance had no bound on the open side."""
    inexact = 0
    for mu in (0.7, 1.1, 1.3, 1.9, 2.3, 3.7):
        low, exact = _open_bound(lo, hi, mu)
        assert low.const is not None and low.slope is not None
        for s, h in zip(low.slope.tolist(), exact):
            # In the open direction the cut never rises above the exact one.
            assert F(s) <= h if hi >= 1e19 else F(s) >= h
            assert abs(F(s) - h) <= F(1, 10**15)
            inexact += F(s) != h
    assert inexact > 0


def test_a_free_master_column_with_an_inexact_slope_has_no_constant():
    low, exact = _open_bound(-1e20, 1e20, 1.1)
    assert F(float(exact[0])) != exact[0]
    assert low.const is None and low.slope is None
    # mu = 0 leaves the slope 0.1, which is the double itself: nothing to charge.
    assert _open_bound(-1e20, 1e20, 0.0)[0].const is not None
    # Rows that bound the columns give the rounding a finite charge.
    assert _open_bound(-1e20, 1e20, 1.1, rows=True)[0].const is not None


def test_rows_close_an_open_first_stage():
    """``z + y <= 40`` and ``z - y >= -90`` with ``|y| <= 50`` bound the free ``z``,
    and ``y = -50`` is a recourse at every such ``z``."""
    m = Model()
    z = m.integer("z", lb=-1e20, ub=1e20)
    y = m.continuous("y", lb=-50, ub=50)
    m.minimize(0.1 * z + 0.7 * y + (y - 1) ** 2)
    m.subject_to(z + y <= 40)
    m.subject_to(z - y >= -90)
    r = gbd.solve_gbd(m, max_iterations=100)
    best = None
    for zi in range(-140, 91):
        lo, hi = F(-50), min(F(50), F(40 - zi), F(zi + 90))
        if lo <= hi:
            yi = min(max(1 - F(0.7) / 2, lo), hi)
            val = F(0.1) * zi + F(0.7) * yi + (yi - 1) ** 2
            best = val if best is None else min(best, val)
    assert r.gap_certified and r.bound is not None
    assert F(r.bound) <= best + F(1, 10**6)
    assert abs(r.objective - float(best)) <= 1e-4 * max(1.0, abs(float(best)))


def test_a_tangent_is_charged_over_the_distance_the_rows_allow():
    """Shared with outer approximation: the slope error of a tangent on a declared-open
    variable is charged to the implied bound, not over a unit distance."""
    from discopt._relax.tangent_rounding import TangentErrors, close_open_sides

    def errors(row):
        m = Model()
        x = m.continuous("x", lb=0, ub=1e20)
        m.minimize(dm.exp(x))
        m.subject_to(2 * x <= row)
        return TangentErrors(make_evaluator(m), np.array([1.5]))

    assert errors(2000.0)._dist[0] == pytest.approx(998.5)
    assert errors(20.0)._dist[0] == pytest.approx(8.5)
    # A finite side is left alone, whatever the rows imply.
    m = Model()
    x = m.continuous("x", lb=0, ub=30)
    m.minimize(dm.exp(x))
    m.subject_to(2 * x <= 20)
    ev = make_evaluator(m)
    lb, ub = close_open_sides(ev, *ev.variable_bounds)
    assert (lb[0], ub[0]) == (0.0, 30.0)


@pytest.mark.parametrize("change", ["bound", "parameter"])
def test_a_re_solve_does_not_reuse_the_old_implied_box(change):
    """The evaluator is cached across solves; the box it implied for ``z`` must not be."""
    m = Model()
    z = m.integer("z", lb=0, ub=1e20)
    y = m.continuous("y", lb=0, ub=10 if change == "bound" else 200)
    cap = m.parameter("cap", value=10.0)
    m.minimize((z - 50) ** 2 + 0.1 * y)
    m.subject_to(z - (y if change == "bound" else cap + 0 * y) <= 0)
    first = gbd.solve_gbd(m)
    assert first.objective == pytest.approx(1601 if change == "bound" else 1600, abs=1e-3)
    if change == "bound":
        y.ub = np.asarray(100.0)
    else:
        cap.value = 100.0
    again = gbd.solve_gbd(m)
    best = 5.0 if change == "bound" else 0.0
    # z = 50 is feasible now, so a bound above its value is false.
    assert again.bound is None or again.bound <= best + 1e-5
    if again.gap_certified:
        assert again.objective == pytest.approx(best, abs=1e-3)


@pytest.mark.parametrize("lo, hi", [(0, 90), (-1e20, 1e20)])
def test_infeasible_recourse_without_a_cut_keeps_the_incumbent(lo, hi):
    """An integer first stage has no no-good cut; the point already found is returned,
    whether its box was declared or implied by the rows."""
    m = Model()
    z = m.integer("z", lb=lo, ub=hi)
    y = m.continuous("y", lb=-50, ub=50)
    m.minimize(-0.1 * z + 0.7 * y + (y - 1) ** 2)
    m.subject_to(0.3 * z - y <= 0)
    m.subject_to(z + y <= 40)
    m.subject_to(z - y >= -90)
    r = gbd.solve_gbd(m, max_iterations=100)
    assert r.x is not None and not r.gap_certified
    assert r.solver_stats == {"gbd/uncut_infeasible_recourse": 1.0}
    zv, yv = float(r.x["z"]), float(r.x["y"])
    assert 0.3 * zv - yv <= 1e-6 and zv + yv <= 40 + 1e-6 and zv - yv >= -90 - 1e-6
    # z = 0, y = 0.65 is feasible, so the bound may not exceed its value.
    assert r.bound is None or r.bound <= 0.5775 + 1e-5


def test_the_implied_box_follows_a_row_changed_in_place_or_replaced():
    from discopt._relax.tangent_rounding import implied_box

    def model(ub):
        m = Model()
        z = m.continuous("z", lb=-1e20, ub=1e20)
        m.minimize((z - 50) ** 2)
        m.subject_to(z <= ub)
        return m, z

    m, _ = model(10)
    assert implied_box(make_evaluator(m))[1][0] == pytest.approx(10)
    m._constraints[0].sense = ">="
    lo, hi = implied_box(make_evaluator(m))
    assert lo[0] == pytest.approx(10) and hi[0] >= 1e19

    # A row freed and replaced: the new one often lands on the old one's address.
    reused = 0
    for _ in range(200):
        m, z = model(1000)
        ev = make_evaluator(m)
        m.subject_to(z <= 10)
        old = id(m._constraints[-1])
        assert implied_box(ev)[1][0] == pytest.approx(10)
        m._constraints.pop()
        m.subject_to(z <= 500)
        reused += id(m._constraints[-1]) == old
        assert implied_box(ev)[1][0] == pytest.approx(500)
    # The key pins the old row, so its address cannot be taken while the box is cached.
    assert reused == 0
