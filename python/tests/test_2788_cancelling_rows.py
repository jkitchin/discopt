"""#2788 and the same defect elsewhere: a row whose terms are near 1e8-1e10 and cancel.

Such a row's slack (1e-5) is far below the rounding of its largest terms. Every place
that computed a right-hand side, a fractional part or an integer bound by subtracting
those terms in plain floats could cut off a feasible point, and the solve then certified
the best of what was left: 1 where the optimum is 2. Each test plants a point that is
feasible in exact arithmetic, so no reference solver is involved.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

import numpy as np
import pytest
from discopt import Model
from discopt import modeling as dm
from discopt._relax.sound_tangent import tangent_rhs
from discopt.validation.feasibility import verify_point

B, N = 1e4, 100


def _issue_model(form: str = "over"):
    """The issue's model. ``z = w = 1`` with every ``x``, ``y``, ``t`` at its lower bound
    meets the row by 1e-5, so the maximum of ``z + w`` is 2."""
    m = Model()
    x = m.continuous("x", shape=(N,), lb=B, ub=B * 1.125)
    t = m.continuous("t", shape=(N - 1,), lb=1, ub=2)
    y = m.continuous("y", shape=(N,), lb=-B, ub=-B * 0.875)
    z = m.binary("z")
    w = m.continuous("w", lb=-2, ub=1)
    if form == "sep":
        big = dm.sum(B * x[i] for i in range(N)) + dm.sum(B * y[i] for i in range(N))
    else:
        big = dm.sum(B * x[i] + B * y[i] for i in range(N))
    small = dm.sum(0.03 * t[i] for i in range(N - 1))
    m.subject_to(big + small + 0.03 * (z**2 if form == "z2" else z) <= 3.00001)
    m.subject_to(w**2 <= 2)
    m.maximize(z + w)
    witness = np.concatenate([np.full(N, B), np.ones(N - 1), np.full(N, -B), [1.0, 1.0]])
    return m, witness


def _planted(seed: int, quadratic: bool):
    """A random member of the class: ``sum a x + d t + sum a y + d z <= r`` with a planted
    point that leaves a slack of ``1e-5 d`` to ``0.1 d``."""
    rng = random.Random(seed)
    scale = 10 ** rng.uniform(1, 4.3)
    k = rng.choice((3, 10, 30, 100))
    d = 10 ** rng.uniform(-3, 0)
    width = 10 ** rng.uniform(-3, -0.5)
    nb = rng.choice((1, 1, 3))
    m = Model()
    rep = rng.choice(("rep", "rand")) == "rep"
    a = [scale if rep else rng.uniform(0.3, 1) * scale for _ in range(k)]
    lo = [scale if rep else rng.uniform(0.3, 1) * scale for _ in range(k)]
    x = [m.continuous(f"x{i}", lb=lo[i], ub=lo[i] * (1 + width)) for i in range(k)]
    t = [m.continuous(f"t{i}", lb=1, ub=2) for i in range(k - 1)]
    y = [m.continuous(f"y{i}", lb=-lo[i], ub=-lo[i] * (1 - width)) for i in range(k)]
    z = [m.binary(f"z{i}") for i in range(nb)]
    w = m.continuous("w", lb=-2, ub=1)
    parts = [
        [a[i] * x[i] for i in range(k)],
        [d * v for v in t],
        [a[i] * y[i] for i in range(k)],
        [d * v for v in z],
    ]
    rng.shuffle(parts)
    exact = Fraction(d) * (k - 1 + nb)
    rhs = math.nextafter(float(exact) + d * 10 ** rng.uniform(-5, -1), math.inf)
    assert exact < Fraction(rhs)
    m.subject_to(dm.sum([p for part in parts for p in part]) <= rhs)
    if quadratic:
        m.subject_to(w**2 <= 2)
    m.maximize(dm.sum(z) + w)
    witness = np.array(lo + [1.0] * (k - 1) + [-v for v in lo] + [1.0] * nb + [1.0])
    return m, witness, nb + 1.0


def _assert_bound_admits(model, witness, value, **solve):
    assert verify_point(model, witness).ok, "the planted point must be feasible"
    r = model.solve(threads=1, **solve)
    assert r.status != "infeasible", r.algorithm_route
    if r.bound is not None and r.bound_valid:
        assert r.bound >= value - 1e-6, (r.bound, r.algorithm_route)
    assert not (r.gap_certified and r.objective < value - 1e-4), (r.objective, r.algorithm_route)
    return r


@pytest.mark.parametrize("form", ["over", "sep", "z2"])
def test_default_solve_does_not_cut_off_the_optimum(form):
    m, witness = _issue_model(form)
    _assert_bound_admits(m, witness, 2.0, time_limit=10, max_nodes=200)


@pytest.mark.parametrize("method", ["oa", "lp_nlp_bb", "ecp"])
def test_explicit_oa_methods_do_not_cut_off_the_optimum(method):
    m, witness = _issue_model()
    _assert_bound_admits(m, witness, 2.0, time_limit=5, solver="mip-nlp", mip_nlp_method=method)


def test_oa_tangents_admit_the_planted_point_exactly():
    from discopt._relax.cutting_planes import generate_oa_cuts_from_evaluator
    from discopt._tape_nlp_evaluator import make_evaluator

    rng = np.random.default_rng(2788)
    checked = 0
    for seed in range(40):
        m, witness, _ = _planted(seed, True)
        ev = make_evaluator(m)
        lb, ub = ev.variable_bounds
        senses = [c.sense for c in m._constraints]
        for _ in range(3):
            for cut in generate_oa_cuts_from_evaluator(ev, rng.uniform(lb, ub), senses):
                lhs = sum(
                    Fraction(float(c)) * Fraction(float(v))
                    for c, v in zip(cut.coeffs, witness, strict=True)
                )
                assert lhs <= Fraction(cut.rhs), (seed, float(lhs - Fraction(cut.rhs)))
                checked += 1
    assert checked >= 200


def test_tangent_rhs_keeps_the_plain_value_where_rounding_is_harmless():
    rng = np.random.default_rng(1)
    for _ in range(200):
        g, x, v = rng.normal(size=8), rng.normal(size=8), float(rng.normal())
        for sense in ("<=", ">=", "=="):
            assert tangent_rhs(g, v, x, sense) == float(np.dot(g, x)) - v


def test_tangent_rhs_without_an_evaluator_relaxes_outward():
    g, x = np.array([1e5, 1e5, 0.1]), np.array([1e5 + 0.1, -1e5, 0.3])
    exact = sum(Fraction(float(a)) * Fraction(float(b)) for a, b in zip(g, x, strict=True))
    assert tangent_rhs(g, 0.0, x, "<=") >= exact
    assert tangent_rhs(g, 0.0, x, ">=") <= exact


@pytest.mark.parametrize("form", ["over", "sep"])
def test_nlp_bb_root_cuts_admit_the_optimum(form):
    """GMI cuts of the in-house root LP: ``f0`` was read off a sum of terms near 1e8, and
    the cut excluded the optimum by 0.9998."""
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solvers._root_cuts import _RootLP, generate_root_cuts

    m, witness = _issue_model(form)
    ev = make_evaluator(m)
    lb, ub = ev.variable_bounds
    is_bin = np.zeros(lb.size, bool)
    is_bin[-2] = True
    root = _RootLP(m, ev, lb, ub, is_bin, is_bin, True)
    assert root.b_le.tolist() == [3.00001], "the linear row's side is the declared one"
    res = generate_root_cuts(m, ev, lb, ub, is_bin, is_bin)
    for a, rhs in res.cuts:
        lhs = sum(Fraction(float(c)) * Fraction(float(v)) for c, v in zip(a, witness, strict=True))
        assert lhs <= Fraction(float(rhs)) + Fraction(1, 10**9), float(lhs) - float(rhs)
    assert res.lp_bound is None or res.lp_bound >= 2.0 - 1e-6


@pytest.mark.parametrize("seed", [178, 327, 398, 413, 500, 882])
def test_rust_milp_presolve_keeps_the_optimum(monkeypatch, seed):
    """Presolve fixed 299 columns one at a time, rounding the row's side each time, and
    then rounded the binary's bound from what was left."""
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
    m, witness, value = _planted(seed, quadratic=False)
    _assert_bound_admits(m, witness, value, time_limit=5)


@pytest.mark.parametrize("kernel", ["1", "0"])
@pytest.mark.parametrize("seed", [178, 324, 398, 837, 1263])
def test_convex_kernel_and_nlp_bb_keep_the_optimum(monkeypatch, seed, kernel):
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL", kernel)
    m, witness, value = _planted(seed, quadratic=True)
    _assert_bound_admits(m, witness, value, time_limit=5)


@pytest.mark.parametrize("coeff", [9e-13, 5e-14])
def test_gp_keeps_a_term_with_a_tiny_coefficient(coeff):
    """``coeff * x**1.5 * y**1.7`` is far from negligible at ``x = y = 1e4``; dropping it
    gave a log-space optimum that violated the row, and the solve returned ``error``."""
    m = Model()
    x = m.continuous("x", lb=1, ub=1e5)
    y = m.continuous("y", lb=1, ub=1e5)
    m.subject_to(coeff * x**1.5 * y**1.7 + x / y <= 1.009)
    m.maximize(x)
    r = m.solve(time_limit=10)
    assert r.status == "optimal", (r.status, r.algorithm_route)
    # The best x for each y solves the row in one variable: check against a fine scan.
    best = 0.0
    for v in np.geomspace(1.0, 1e5, 4001):
        lo, hi = 1.0, 1e5
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if coeff * mid**1.5 * v**1.7 + mid / v <= 1.009 else (lo, mid)
        best = max(best, lo)
    assert r.objective == pytest.approx(best, rel=1e-4)


def test_cmir_charges_a_snapped_coefficient_on_a_wide_column():
    """``(1 - 5e-10) x + 0.5 y <= 4e9 + 0.6``: read with coefficient 1, the row loses 2 at
    ``x = 4e9``, and the separated cut removed feasible points."""
    from discopt._relax.cmir_cuts import separate_cmir

    rng = np.random.default_rng(5)
    cuts = 0
    for _ in range(3000):
        top = float(np.floor(10 ** rng.uniform(6, 10)))
        eps = float(rng.choice([5e-10, 9e-10, 2e-10]))
        a = np.array([1.0 - eps, 1.0, -1.0])
        lb, ub = np.array([0.0, 0.0, 0.0]), np.array([top, 3.0, 5.0])
        is_int = np.array([True, True, False])
        point = np.array([top, float(rng.integers(0, 4)), 0.0])
        rhs = float(Fraction(a[0]) * Fraction(point[0]) + Fraction(point[1])) + 0.01
        xs = np.array([top, min(3.0, point[1] + rng.uniform(0.1, 0.9)), 0.0])
        for c, r in separate_cmir(a[None, :], np.array([rhs]), xs, lb, ub, is_int):
            cuts += 1
            lhs = sum(Fraction(float(p)) * Fraction(float(q)) for p, q in zip(c, point))
            assert lhs <= Fraction(float(r)), (top, eps, float(lhs - Fraction(float(r))))
    assert cuts >= 20, cuts
