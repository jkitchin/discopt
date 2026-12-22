"""#2388: exact termwise curvature of rational-log and entropy blocks.

Soundness tests for :mod:`discopt._relax.convexity.termwise`:

* the rational-log endpoint test agrees with sampled Hessian eigenvalues on
  random boxes, on both accepted and refused blocks;
* accepted entropy blocks have PSD (or NSD) sampled Hessians, and mixed-sign
  blocks are refused;
* the classifier upgrade fires only behind ``DISCOPT_TERMWISE_CONVEXITY``;
* the proof box (linear-row FBBT) contains every point of the linear rows;
* a chem-like model certifies on the convex route at the MINLPLib optimum, with
  the bound never above it.

Every randomized test counts the assertions it executed and fails when it ran
none (CLAUDE.md §6).
"""

from __future__ import annotations

from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.convexity.lattice import Curvature
from discopt._relax.convexity.rules import classify_expr
from discopt._relax.convexity.termwise import (
    PROOF_BOX_WIDEN,
    entropy_block_curvature,
    proof_box,
    rational_log_concave,
    to_rational,
)

FLAG = "DISCOPT_TERMWISE_CONVEXITY"


# ──────────────────────────────────────────────────────────────────────
# Rational-log blocks
# ──────────────────────────────────────────────────────────────────────


def _rl_parts(c, t, x):
    """``R``, ``grad R`` and ``Hess R`` of ``(a0 + a1 x + (b0 + b1 x) t)/(d0 + d1 x)``
    at arrays of points; the point axis comes first."""
    a0, a1, b0, b1, d0, d1 = c
    q = d0 + d1 * x
    num = a0 + a1 * x + (b0 + b1 * x) * t
    r = num / q
    r_t = (b0 + b1 * x) / q
    # d/dx of num/q = (num_x q - num d1)/q^2
    num_x = a1 + b1 * t
    r_x = (num_x * q - num * d1) / q**2
    r_tt = np.zeros_like(r)
    r_tx = (b1 * q - (b0 + b1 * x) * d1) / q**2
    # d2/dx2 of num/q with num_xx = 0: (-2 d1 (num_x q - num d1)) / q^3
    r_xx = -2.0 * d1 * (num_x * q - num * d1) / q**3
    hess = np.stack([r_tt, r_tx, r_tx, r_xx], axis=-1).reshape(-1, 2, 2)
    return r, np.stack([r_t, r_x], axis=-1), hess


def _log_hess_max_eig(c, t, x):
    """Largest eigenvalue of ``R^2 Hess(log R) = R Hess R - g g^T``, over ``R^2``
    scaled to the magnitude of the terms (a dimensionless number), per point.

    One batched ``eigvalsh``: a call per point took most of a 15 s CI budget."""
    r, g, h = _rl_parts(c, t, x)
    m = r[:, None, None] * h - g[:, :, None] * g[:, None, :]
    scale = np.abs(r) * np.abs(h).max(axis=(1, 2)) + np.abs(g).max(axis=1) ** 2 + 1e-300
    return np.linalg.eigvalsh(m).max(axis=1) / scale


def _rl_model(c, tbox, xbox):
    m = dm.Model("rl")
    t = m.continuous("t", lb=tbox[0], ub=tbox[1])
    x = m.continuous("x", lb=xbox[0], ub=xbox[1])
    a0, a1, b0, b1, d0, d1 = c
    arg = (a0 + a1 * x + (b0 + b1 * x) * t) / (d0 + d1 * x)
    return m, t, x, arg


def _box(tbox, xbox):
    return (np.array([tbox[0], xbox[0]], float), np.array([tbox[1], xbox[1]], float))


def _premises_hold(c, tbox, xbox):
    a0, a1, b0, b1, d0, d1 = c
    for x in xbox:
        if not (d0 + d1 * x > 0) or not (b0 + b1 * x > 0 or b0 + b1 * x < 0):
            return False
    if (b0 + b1 * xbox[0]) * (b0 + b1 * xbox[1]) <= 0:
        return False
    return all(a0 + a1 * x + (b0 + b1 * x) * t > 0 for t in tbox for x in xbox)


def test_rational_log_endpoint_test_matches_sampled_hessian():
    """Accepted -> every sampled Hessian is NSD. Refused with the premises holding
    -> some sampled point has a positive eigenvalue (the test is iff)."""
    rng = np.random.default_rng(2388)
    accepted = refused = refused_witnessed = 0
    checked = 0
    u, v = (
        a.ravel()
        for a in np.meshgrid([0.0, 0.25, 0.5, 0.75, 1.0], np.linspace(0.0, 1.0, 201), indexing="ij")
    )
    for _ in range(3000):
        c = tuple(float(v) for v in rng.uniform(-3, 3, size=6))
        tl, xl = rng.uniform(-2, 2, size=2)
        tbox = (float(tl), float(tl + rng.uniform(0.1, 3)))
        xbox = (float(xl), float(xl + rng.uniform(0.1, 3)))
        if not _premises_hold(c, tbox, xbox):
            continue
        m, _t, _x, arg = _rl_model(c, tbox, xbox)
        ok = rational_log_concave(arg, m, lambda b=_box(tbox, xbox): b)
        eigs = _log_hess_max_eig(
            c, tbox[0] + u * (tbox[1] - tbox[0]), xbox[0] + v * (xbox[1] - xbox[0])
        )
        assert eigs.shape == (5 * 201,)
        worst = float(eigs.max())
        if ok:
            accepted += 1
            assert worst <= 1e-9, (c, tbox, xbox, worst)
        else:
            refused += 1
            # The test is exact (iff): a refusal means N < 0 somewhere at a t
            # endpoint. A grid can miss a thin violation region, so this is
            # counted, not asserted per case.
            refused_witnessed += worst > 0.0
        checked += 1
    print(
        f"rational-log: {checked} checked, {accepted} accepted, {refused} refused "
        f"({refused_witnessed} with a sampled positive eigenvalue)"
    )
    assert accepted >= 50 and refused >= 50, (accepted, refused)
    assert refused_witnessed >= 0.9 * refused, (refused_witnessed, refused)


def test_rational_log_refuses_violated_premises():
    """``R`` reaching zero, a pole inside the box, or ``b`` changing sign: no proof."""
    cases = [
        # R = t (b=1, a=0) on t in [-1, 1]: R <= 0 inside.
        ((0.0, 0.0, 1.0, 0.0, 1.0, 0.0), (-1.0, 1.0), (0.0, 1.0)),
        # pole: q = x on x in [-1, 1].
        ((5.0, 0.0, 1.0, 0.0, 0.0, 1.0), (1.0, 2.0), (-1.0, 1.0)),
        # b = x changes sign on [-1, 1].
        ((5.0, 0.0, 0.0, 1.0, 1.0, 0.0), (0.0, 1.0), (-1.0, 1.0)),
    ]
    n = 0
    for c, tbox, xbox in cases:
        m, _t, _x, arg = _rl_model(c, tbox, xbox)
        assert not rational_log_concave(arg, m, lambda b=_box(tbox, xbox): b)
        n += 1
    assert n == len(cases)


def test_rational_log_refuses_unbounded_box():
    m = dm.Model("rl_unbounded")
    t = m.continuous("t", lb=0.0)
    x = m.continuous("x", lb=1.0, ub=2.0)
    arg = (1.0 + t * x) / (1.0 + x)
    box = (np.array([0.0, 1.0]), np.array([np.inf, 2.0]))
    assert not rational_log_concave(arg, m, lambda: box)


def test_arki_saturation_term_is_proved_concave(monkeypatch):
    """The arki0019 term shape: ``log(100 + 0.77 x (3115.6 + t)/(c + x) - t)``."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("arki_like")
    t = m.continuous("t", lb=0.0, ub=100.0)
    x = m.continuous("x", lb=5e-5, ub=100.0)
    term = dm.log(100 + 0.77 * x * (3115.6025 + t) / (0.000697151847870123 + x) - t)
    assert classify_expr(term, m) == Curvature.CONCAVE
    monkeypatch.setenv(FLAG, "0")
    assert classify_expr(term, m) == Curvature.UNKNOWN


# ──────────────────────────────────────────────────────────────────────
# Entropy blocks
# ──────────────────────────────────────────────────────────────────────


def _num_hessian(f, z, h=1e-4):
    n = z.size
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei = np.zeros(n)
            ej = np.zeros(n)
            ei[i] = h
            ej[j] = h
            out[i, j] = (f(z + ei + ej) - f(z + ei - ej) - f(z - ei + ej) + f(z - ei - ej)) / (
                4 * h * h
            )
    return 0.5 * (out + out.T)


def test_entropy_blocks_sampled_curvature():
    """``p (c + sum rho_j log(kappa_j p / q_j))`` on random positive affine forms:
    an accepted block's sampled Hessian has the certified sign; a mixed-sign block
    is refused."""
    rng = np.random.default_rng(23880)
    convex = concave = refused = 0
    for _ in range(80):
        m = dm.Model("ent")
        xs = [m.continuous(f"x{i}", lb=1.0, ub=3.0) for i in range(3)]
        pa = rng.uniform(0.1, 1.0, size=3)
        p_expr = pa[0] * xs[0] + pa[1] * xs[1] + pa[2] * xs[2] + 0.5
        n_logs = int(rng.integers(1, 3))
        rhos = rng.uniform(0.2, 2.0, size=n_logs) * rng.choice([-1.0, 1.0], size=n_logs)
        qs = rng.uniform(0.1, 1.0, size=(n_logs, 3))
        kappas = rng.uniform(0.5, 2.0, size=n_logs)
        inverted = rng.random(n_logs) < 0.5
        cst = float(rng.uniform(-5, 5))
        s_expr = cst
        for r, qv, k, inv in zip(rhos, qs, kappas, inverted):
            q_expr = qv[0] * xs[0] + qv[1] * xs[1] + qv[2] * xs[2] + 0.2
            arg = q_expr / (k * p_expr) if inv else (k * p_expr) / q_expr
            s_expr = s_expr + float(r) * dm.log(arg)
        block = p_expr * s_expr
        box = (np.ones(3), 3.0 * np.ones(3))
        verdict = entropy_block_curvature(block, m, lambda b=box: b)
        oriented = [r * (-1 if inv else 1) for r, inv in zip(rhos, inverted)]
        if verdict is None:
            refused += 1
            assert min(oriented) < 0 < max(oriented), (rhos, inverted)
            continue

        def f(z, pa=pa, rhos=rhos, qs=qs, kappas=kappas, inverted=inverted, cst=cst):
            p = pa @ z + 0.5
            s = cst
            for r, qv, k, inv in zip(rhos, qs, kappas, inverted):
                q = qv @ z + 0.2
                s += r * np.log(q / (k * p) if inv else (k * p) / q)
            return p * s

        for _ in range(10):
            z = rng.uniform(1.1, 2.9, size=3)
            ev = np.linalg.eigvalsh(_num_hessian(f, z))
            tol = 1e-4 * (1 + np.abs(ev).max())
            if verdict == Curvature.CONVEX:
                assert ev.min() >= -tol, ev
            else:
                assert ev.max() <= tol, ev
        if verdict == Curvature.CONVEX:
            convex += 1
            assert min(oriented) > 0
        else:
            concave += 1
            assert max(oriented) < 0
    print(f"entropy: {convex} convex, {concave} concave, {refused} refused")
    assert convex >= 5 and concave >= 5 and refused >= 5, (convex, concave, refused)


def test_entropy_refuses_nonpositive_denominator():
    m = dm.Model("ent_bad")
    x = m.continuous("x", lb=1.0, ub=2.0)
    y = m.continuous("y", lb=-1.0, ub=2.0)
    block = x * dm.log(x / y)
    box = (np.array([1.0, -1.0]), np.array([2.0, 2.0]))
    assert entropy_block_curvature(block, m, lambda: box) is None


def test_chem_term_classifies_only_with_flag(monkeypatch):
    m = dm.Model("chem_term")
    # ub=inf as chem.nl has it: the existing entropy matcher (``factorable_reform.
    # _entropy_log_intrinsic``) needs a finite box and already proves the term
    # under ``dm.continuous``'s finite 9.999e19 default bound.
    x = m.continuous("x", lb=0.001, ub=np.inf)
    y = m.continuous("y", lb=0.01, ub=np.inf)
    term = (dm.log(x / y) - 6.05576803624071) * x
    monkeypatch.setenv(FLAG, "0")
    assert classify_expr(term, m) == Curvature.UNKNOWN
    monkeypatch.setenv(FLAG, "1")
    assert classify_expr(term, m) == Curvature.CONVEX


# ──────────────────────────────────────────────────────────────────────
# Exact extraction and the proof box
# ──────────────────────────────────────────────────────────────────────


def test_to_rational_is_exact():
    m = dm.Model("exact")
    x = m.continuous("x", lb=0, ub=1)
    num, den = to_rational((0.1 * x + 0.2) / (0.3 + x), m)
    assert num[((0, 1),)] == Fraction(0.1) and num[()] == Fraction(0.2)
    assert den[()] == Fraction(0.3) and den[((0, 1),)] == Fraction(1)


def test_proof_box_contains_linear_rows_feasible_points(monkeypatch):
    """The linear-row FBBT box contains every sampled point of the linear rows."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("box")
    t = m.continuous("t")
    xs = [m.continuous(f"x{i}", lb=0.0) for i in range(4)]
    m.subject_to(t == sum(xs))
    m.subject_to(t <= 10.0)
    m.subject_to(xs[0] + 2 * xs[1] >= 1.0)
    lo, hi = proof_box(m, {})
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert hi[0] >= 10.0 and lo[0] <= 0.5
    rng = np.random.default_rng(7)
    n = 0
    for _ in range(2000):
        x = rng.dirichlet(np.ones(4)) * rng.uniform(0, 10)
        if x[0] + 2 * x[1] < 1.0:
            continue
        pt = np.concatenate([[x.sum()], x])
        assert np.all(pt >= lo) and np.all(pt <= hi), pt
        n += 1
    assert n > 500
    # widening: every finite bound is moved outward
    assert lo[1] < 0.0 and lo[1] >= -2 * PROOF_BOX_WIDEN


# ──────────────────────────────────────────────────────────────────────
# End to end: chem
# ──────────────────────────────────────────────────────────────────────

_CHEM_C = [
    -6.05576803624071,
    -17.1307680362407,
    -34.0207680362407,
    -5.88076803624071,
    -24.6877680362407,
    -14.9527680362407,
    -24.0667680362407,
    -10.6747680362407,
    -26.6287680362407,
    -22.1447680362407,
]
_CHEM_OPT = -47.70651483  # MINLPLib chem, =opt=


def _chem():
    m = dm.Model("chem")
    # ub=inf, as in chem.nl (see test_chem_term_classifies_only_with_flag).
    x = [m.continuous(f"x{i + 1}", lb=0.001, ub=np.inf) for i in range(10)]
    x11 = m.continuous("x11", lb=0.01, ub=np.inf)
    m.subject_to(x[0] + 2 * x[1] + 2 * x[2] + x[5] + x[9] == 2)
    m.subject_to(x[3] + 2 * x[4] + x[5] + x[6] == 1)
    m.subject_to(x[2] + x[6] + x[7] + 2 * x[8] + x[9] == 1)
    m.subject_to(x11 == sum(x))
    m.minimize(sum((c + dm.log(xi / x11)) * xi for c, xi in zip(_CHEM_C, x)))
    return m


def test_chem_certifies_on_convex_route(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    res = _chem().solve(time_limit=60)
    assert res.status == "optimal"
    assert res.gap_certified
    assert res.bound <= _CHEM_OPT + 1e-6
    assert abs(res.objective - _CHEM_OPT) <= 1e-5
    assert "convex" in str(res.algorithm_route)


def test_chem_flag_off_is_not_convex_route(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    from discopt._relax.convexity import classify_model

    is_convex, _ = classify_model(_chem(), use_certificate=True)
    assert not is_convex


def test_flag_defaults_on_with_opt_out(monkeypatch):
    """Graduated on the #2388 panel: unset is ON, ``=0`` opts out."""
    from discopt._relax.convexity.termwise import termwise_enabled

    monkeypatch.delenv(FLAG, raising=False)
    assert termwise_enabled()
    for off in ("0", "false", "no", "off"):
        monkeypatch.setenv(FLAG, off)
        assert not termwise_enabled()


# ──────────────────────────────────────────────────────────────────────
# arki0011-0014 rules: log of a product, CES aggregators, separable quadratics
# ──────────────────────────────────────────────────────────────────────


def _sampled_eigs(f, rng, lo, hi, n_dim, n=12):
    out = []
    for _ in range(n):
        z = rng.uniform(lo, hi, size=n_dim)
        ev = np.linalg.eigvalsh(_num_hessian(f, z, h=1e-4 * float(np.mean(z))))
        out.append((ev.min(), ev.max(), np.abs(ev).max()))
    return out


def test_log_of_product_rule(monkeypatch):
    """``log(c * prod f_i^{p_i})`` with ``c > 0`` and concave positive ``f_i``:
    CONCAVE with the flag, UNKNOWN without; sampled Hessians are NSD."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("logprod")
    x = m.continuous("x", lb=0.5, ub=np.inf)
    y = m.continuous("y", lb=0.9, ub=np.inf)
    z = m.continuous("z", lb=0.1, ub=np.inf)
    cases = [
        (dm.log(x * y), lambda v: np.log(v[0] * v[1])),
        (dm.log(2.0 * x * (y + z)), lambda v: np.log(2.0 * v[0] * (v[1] + v[2]))),
        (dm.log((x**0.5) * y), lambda v: np.log(v[0] ** 0.5 * v[1])),
        (dm.log(dm.sqrt(x) * (y + 2 * z)), lambda v: np.log(np.sqrt(v[0]) * (v[1] + 2 * v[2]))),
    ]
    rng = np.random.default_rng(11)
    checked = 0
    for expr, f in cases:
        assert classify_expr(expr, m) == Curvature.CONCAVE, expr
        for lo_ev, hi_ev, mag in _sampled_eigs(f, rng, 1.0, 5.0, 3):
            assert hi_ev <= 1e-4 * (1 + mag)
            checked += 1
    monkeypatch.setenv(FLAG, "0")
    assert classify_expr(dm.log(x * y), m) == Curvature.UNKNOWN
    assert checked == 4 * 12


def test_log_of_product_refuses_unsigned_or_negative_factor(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("logprod_bad")
    x = m.continuous("x", lb=0.5, ub=2.0)
    w = m.continuous("w", lb=-1.0, ub=2.0)
    assert classify_expr(dm.log(x * w), m) == Curvature.UNKNOWN
    assert classify_expr(dm.log(-1.0 * x * x), m) == Curvature.UNKNOWN
    # exp(x) is convex, not concave: log(exp(x) * w2) is outside the rule
    w2 = m.continuous("w2", lb=1.0, ub=2.0)
    assert classify_expr(dm.log((x * x + 1.0) * w2), m) == Curvature.UNKNOWN


def _ces(xs, a, exps, q):
    """``(sum_i a_i prod_j x_j^{e_ij})^{-q}`` as an expression and a function."""
    s_expr = None
    for ai, ei in zip(a, exps):
        t = ai
        for j, e in ei:
            t = t * (xs[j] ** e)
        s_expr = t if s_expr is None else s_expr + t

    def f(v):
        s = 0.0
        for ai, ei in zip(a, exps):
            t = ai
            for j, e in ei:
                t *= v[j] ** e
            s += t
        return s ** (-q)

    return s_expr ** (-q), f


def test_ces_rule_matches_sampled_hessian(monkeypatch):
    """Dyadic exponents (exact in binary64) satisfying ``q * sum(-e) <= 1``:
    CONCAVE, and every sampled Hessian NSD. Violating it by a real margin:
    refused, and sampled Hessians show positive curvature."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("ces")
    xs = [m.continuous(f"x{i}", lb=0.5, ub=np.inf) for i in range(3)]
    rng = np.random.default_rng(5)
    accepted = refused_witnessed = 0
    good = [
        ([0.3, 0.05], [[(0, -0.25)], [(1, -0.5), (2, -0.5)]], 1.0),
        ([1.0, 2.0], [[(0, -1.5)], [(1, -0.75), (2, -0.75)]], 0.5),
        ([0.7, 0.2, 1.0], [[(0, -0.5)], [(1, -0.25), (2, -0.75)], [(2, -1.0)]], 1.0),
    ]
    for a, exps, q in good:
        expr, f = _ces(xs, a, exps, q)
        assert classify_expr(expr, m) == Curvature.CONCAVE
        for lo_ev, hi_ev, mag in _sampled_eigs(f, rng, 0.6, 20.0, 3):
            assert hi_ev <= 1e-4 * (1 + mag), (a, exps, q, hi_ev)
        accepted += 1
    bad = [
        # homogeneous of degree 2, so convex along rays: not concave
        ([1.0, 1.0], [[(0, -1.0), (1, -1.0)], [(2, -2.0)]], 1.0),
        ([1.0, 1.0], [[(0, -2.0)], [(1, -2.0)]], 1.0),
    ]
    for a, exps, q in bad:
        expr, f = _ces(xs, a, exps, q)
        assert classify_expr(expr, m) == Curvature.UNKNOWN
        eigs = _sampled_eigs(f, rng, 0.6, 20.0, 3, n=40)
        refused_witnessed += any(hi_ev > 1e-6 * (1 + mag) for _, hi_ev, mag in eigs)
    assert accepted == len(good) and refused_witnessed == len(bad)


def test_ces_rule_refuses_binary64_overshoot(monkeypatch):
    """arki0011's ``0.45 + 0.55`` is ``1 + 5.6e-17`` exactly: refused. The
    function as written is not concave, so no exact rule may say it is."""
    monkeypatch.setenv(FLAG, "1")
    assert Fraction(0.45) + Fraction(0.55) > 1
    m = dm.Model("ces_arki")
    x0 = m.continuous("x0", lb=1.626096, ub=np.inf)
    x1 = m.continuous("x1", lb=0.336, ub=np.inf)
    x2 = m.continuous("x2", lb=5.9, ub=np.inf)
    expr = (0.290697 * x0**-0.24 + 0.0491363 * x1**-0.45 * x2**-0.55) ** -1
    assert classify_expr(expr, m) == Curvature.UNKNOWN
    # the same row with an exponent pair that sums to exactly 1 is proved
    ok = (0.290697 * x0**-0.24 + 0.0491363 * x1**-0.25 * x2**-0.75) ** -1
    assert classify_expr(ok, m) == Curvature.CONCAVE


def test_proof_box_memo_sees_an_in_place_row_swap(monkeypatch):
    """PR #2390 review: a presolve pass can replace a linear row in place, same
    count, by a different one. The memo keys on the row objects, so the box is
    recomputed rather than reused stale."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("swap")
    t = m.continuous("t")
    x = m.continuous("x", lb=0.0)
    m.subject_to(t <= 10.0)
    m.subject_to(x - t <= 0.0)
    first = proof_box(m, {})
    assert first[1][1] <= 10.0 + 2e-3  # 1e-4 relative row slack plus the widening
    from discopt.modeling.core import Constraint

    old = m._constraints[0]
    m._constraints[0] = Constraint(body=old.body - 5.0, sense="<=", rhs=0.0)  # t <= 15
    second = proof_box(m, {})
    assert second[1][0] >= 15.0 and second[1][1] >= 15.0, second


def test_certificate_refuses_a_point_outside_the_proof_box(monkeypatch):
    """PR #2390 review: once a termwise proof is used, the convex certificate
    takes tangents only inside the box the proof covers, and refuses a point
    outside it."""
    from discopt._relax.convexity import classify_model
    from discopt._relax.convexity.termwise import certificate_region
    from discopt._relax.nlp_evaluator import NLPEvaluator
    from discopt.solver import _convex_nlp_certificate, _termwise_certificate_region

    monkeypatch.setenv(FLAG, "1")
    m = _chem()
    assert classify_model(m, use_certificate=True)[0]
    ev = NLPEvaluator(m)
    n = ev.n_variables
    refuse, box = _termwise_certificate_region(m, n)
    assert not refuse and box is not None
    x = np.full(n, 0.1)
    x[0] = box[0][0] / 2.0  # below the proved region (x1 >= 0.001, widened by 1e-6)
    zeros = np.zeros(ev.n_constraints)
    lb = np.array([float(v.lb) for v in m._variables])
    ub = np.full(n, np.inf)
    cert = _convex_nlp_certificate(ev, x, zeros, lb, ub, zeros, zeros, None, convexity_box=box)
    assert cert is None
    # a model on which no termwise proof was used has no region
    monkeypatch.setenv(FLAG, "0")
    plain = _chem()
    classify_model(plain, use_certificate=True)
    assert certificate_region(plain, n) is None


def _rowtol_model():
    m = dm.Model("rowtol")
    x = [m.continuous(f"x{i}", lb=0.0) for i in range(4)]
    m.subject_to(1e-3 * x[0] <= 1e-3)  # x0 <= 1, coefficient 1e-3
    m.subject_to(x[1] - 1e-3 * x[0] <= 0.0)  # chain: x1 <= x0 / 1000
    m.subject_to(1e3 * x[2] + x[3] == 2.0)  # equality with a large coefficient
    return m


def _rowtol_points(rng, eps, n):
    """Points violating each row by up to ``eps`` and the bounds by at most 1e-9."""
    for _ in range(n):
        x0 = (1e-3 + eps * rng.random()) / 1e-3
        x1 = 1e-3 * x0 + eps * rng.random()
        x2 = rng.uniform(0.0, (2.0 + eps) / 1e3)
        x3 = 2.0 - 1e3 * x2 + eps * rng.uniform(-1, 1)
        yield np.array([x0, x1, x2, max(x3, -1e-9)])


def test_proof_box_contains_points_that_violate_rows_slightly(monkeypatch):
    """PR #2390 review: a point violating ``a.x <= b`` by ``eps`` can sit
    ``eps / |a_j|`` past an FBBT bound, more after a chain of rows. With
    ``eps = 1e-7`` and ``|a_j| = 1e-3`` on a bound of 1 that is 1e-4, a hundred
    times the 1e-6 variable-space widening. The rows are propagated with
    ``ROW_SLACK``, so every such point is inside the box; with the slack set to 0
    some fall outside, which shows the probe can fail."""
    import discopt._relax.convexity.termwise as T

    monkeypatch.setenv(FLAG, "1")
    eps = 1e-7
    lo, hi = proof_box(_rowtol_model(), {})
    inside = 0
    for pt in _rowtol_points(np.random.default_rng(3), eps, 4000):
        assert np.all(pt >= lo) and np.all(pt <= hi), (pt, lo, hi)
        inside += 1
    assert inside == 4000
    monkeypatch.setattr(T, "ROW_SLACK", 0.0)
    lo0, hi0 = proof_box(_rowtol_model(), {})
    outside = sum(
        not (np.all(pt >= lo0) and np.all(pt <= hi0))
        for pt in _rowtol_points(np.random.default_rng(3), eps, 4000)
    )
    assert outside > 0


def test_lp_sign_premise_covers_points_within_row_tolerance():
    """PR #2390 review (the ``_refine_sign`` sibling): a sign proved by the LP
    over the *exact* linear rows does not hold at a point that meets a row only
    to tolerance. With ``x - y >= 1e-6`` the exact LP proves ``x - y > 0``, so
    ``log(x - y)`` was called concave, yet a point 1e-5 inside the solver's
    tolerance has ``x - y < 0``. The rows are relaxed by ``ROW_SLACK``, so that
    premise is refused; with a margin the slack cannot erase it is still proved."""
    from discopt._relax.convexity.linear_context import build_linear_context
    from discopt._relax.convexity.termwise import ROW_SLACK

    def model(rhs):
        m = dm.Model("lpsign")
        x = m.continuous("x", lb=0.0, ub=10.0)
        y = m.continuous("y", lb=0.0, ub=10.0)
        m.subject_to(x - y >= rhs)
        return m, x, y

    from discopt._relax.convexity.rules import _LINEAR_CONTEXT_KEY

    # The LP premise is consulted only with the model's linear context in the
    # cache, as classify_model stashes it; without one these asserts are vacuous.
    m, x, y = model(1e-6)
    ctx = build_linear_context(m)
    lo, _ = ctx.affine_range(np.array([1.0, -1.0]), 0.0)
    assert lo <= 1e-6 - 1e-5  # a point violating the row by 1e-5 is covered
    assert classify_expr(dm.log(x - y), m, {_LINEAR_CONTEXT_KEY: ctx}) == Curvature.UNKNOWN
    m2, x2, y2 = model(1.0)
    ctx2 = build_linear_context(m2)
    lo2, _ = ctx2.affine_range(np.array([1.0, -1.0]), 0.0)
    assert lo2 <= 1.0 - ROW_SLACK + 1e-9 and lo2 > 0
    assert classify_expr(dm.log(x2 - y2), m2, {_LINEAR_CONTEXT_KEY: ctx2}) == Curvature.CONCAVE
    # ...and without the context the rule has no premise at all
    assert classify_expr(dm.log(x2 - y2), m2) == Curvature.UNKNOWN


def test_oa_cuts_are_dropped_at_an_anchor_outside_the_proof_region(monkeypatch):
    """PR #2390 review: an OA anchor beyond the row slack (a failed or
    feasibility-subproblem NLP point used anyway) gets no tangent once a termwise
    proof is in use; inside the region, and on a model with no termwise proof,
    the cuts are unchanged."""
    from discopt._relax.convexity import classify_model
    from discopt._relax.cutting_planes import (
        ANCHOR_OUTSIDE_PROOF_REGION,
        generate_oa_cuts_from_evaluator_report,
        separate_oa_cuts_report,
    )
    from discopt._relax.nlp_evaluator import NLPEvaluator

    monkeypatch.setenv(FLAG, "1")
    m = _chem()
    assert classify_model(m, use_certificate=True)[0]
    ev = NLPEvaluator(m)
    n = ev.n_variables
    # Inside the region means inside the box AND on chem's linear rows (to the
    # row slack): take a solved point. A box-only point such as all-0.2 is not.
    sol = _chem().solve(time_limit=30)
    inside = np.concatenate([np.atleast_1d(sol.x[v.name]) for v in m._variables]).astype(float)
    outside = inside.copy()
    outside[0] = -1.0  # below x1 >= 0.001
    assert (
        generate_oa_cuts_from_evaluator_report(
            ev, np.full(n, 0.2), constraint_senses=["=="] * ev.n_constraints
        )
        .skipped[0]
        .reason
        == ANCHOR_OUTSIDE_PROOF_REGION
    )  # off the rows
    senses = ["=="] * ev.n_constraints
    r_in = generate_oa_cuts_from_evaluator_report(ev, inside, constraint_senses=senses)
    r_out = generate_oa_cuts_from_evaluator_report(ev, outside, constraint_senses=senses)
    assert r_in.cuts and not r_out.cuts
    assert {s.reason for s in r_out.skipped} == {ANCHOR_OUTSIDE_PROOF_REGION}
    s_out = separate_oa_cuts_report(ev, outside, constraint_senses=senses)
    assert not s_out.cuts
    assert {s.reason for s in s_out.skipped} == {ANCHOR_OUTSIDE_PROOF_REGION}
    # no termwise proof on the model: the same outside anchor keeps its cuts
    monkeypatch.setenv(FLAG, "0")
    plain = _chem()
    classify_model(plain, use_certificate=True)
    ev0 = NLPEvaluator(plain)
    assert generate_oa_cuts_from_evaluator_report(ev0, outside, constraint_senses=senses).cuts


# ──────────────────────────────────────────────────────────────────────
# PR #2390 review (sergey-gusev94): serialization, objective cuts, box-only
# bare classification, row-aware regions, and three smaller defects
# ──────────────────────────────────────────────────────────────────────


def test_a_solved_model_still_serializes(monkeypatch):
    """The proof-box memo and the recorded region are per-solve records, not
    model state: ``serialize.dumps`` refused the model before."""
    import discopt

    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("ser")
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    m.subject_to(x + y >= 1)
    m.minimize(-dm.log(x + y) + x)
    m.solve()
    assert discopt.serialize.dumps(m)


def test_objective_oa_cut_is_refused_outside_the_proof_region(monkeypatch):
    """``generate_objective_oa_cut`` at an anchor outside the region the
    objective's convexity was proved on would cut off ``(2, 2)``; it now
    returns no cut there, and the usual cut at an anchor inside."""
    from discopt._relax.convexity import classify_model
    from discopt._relax.cutting_planes import generate_objective_oa_cut
    from discopt._relax.nlp_evaluator import NLPEvaluator

    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("objcut")
    x = m.continuous("x", lb=0, ub=3)
    y = m.continuous("y", lb=0, ub=3)
    m.subject_to(x >= 2)
    m.subject_to(y >= 2)
    m.minimize(-dm.log(1 + x * y))
    assert classify_model(m)[0]
    ev = NLPEvaluator(m)
    assert generate_objective_oa_cut(ev, np.zeros(2), 3, z_index=2) is None
    cut = generate_objective_oa_cut(ev, np.array([2.5, 2.5]), 3, z_index=2)
    assert cut is not None
    # the tangent at an in-region point keeps the feasible point (2, 2, f(2, 2))
    assert float(np.dot(cut.coeffs, [2.0, 2.0, -np.log(5.0)])) <= cut.rhs + 1e-9


def test_bare_classification_stays_box_only_for_the_relaxation(monkeypatch):
    """A bare ``classify_expr(expr, model)`` (no LinearContext) must not use the
    linear rows: ``uniform_relax`` evaluates its verdict on any node box. The
    relaxer on the declared box gave an upper bound of 10 for a maximization
    whose optimum is 20; ``main`` and this fix give 20."""
    from discopt._relax.mccormick_lp import MccormickLPRelaxer

    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("bare")
    t = m.continuous("t", lb=-1, ub=1)
    s = m.continuous("s", lb=-0.5, ub=1.2)
    r = m.continuous("r", lb=-0.5, ub=1.2)
    z = m.continuous("z", lb=0, ub=1)
    m.subject_to(t - z >= 0.6)
    m.maximize(1 / (t + s) + 1 / (t + r))
    assert classify_expr(1 / (t + s), m) == Curvature.UNKNOWN
    res = MccormickLPRelaxer(m).solve_at_node(
        np.array([-1, -0.5, -0.5, 0.0]), np.array([1, 1.2, 1.2, 1.0])
    )
    assert res.status == "optimal"
    assert -res.lower_bound >= 20.0 - 1e-6  # an upper bound on the maximum, 20


def test_the_anchor_guard_checks_the_relaxed_rows_not_only_the_box(monkeypatch):
    """``x, y in [0, 4]``, ``x - y >= 1``: ``-log((x - y)**2)`` is concave-of-...
    proved through the row. ``(1.25, 2)`` is inside every box but violates the
    row; a tangent there excluded the feasible ``(2.5, 1)``. Now refused."""
    from discopt._relax.convexity import classify_model
    from discopt._relax.convexity.termwise import certificate_region
    from discopt._relax.cutting_planes import (
        ANCHOR_OUTSIDE_PROOF_REGION,
        generate_oa_cuts_from_evaluator_report,
    )
    from discopt._relax.nlp_evaluator import NLPEvaluator

    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("rows")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.subject_to(x - y >= 1)
    m.subject_to(-dm.log((x - y) * (x - y)) <= 0)
    m.minimize(x + y)
    _, mask = classify_model(m)
    assert mask[1]
    region = certificate_region(m, 2)
    assert region is not None
    anchor = np.array([1.25, 2.0])
    assert np.all(anchor >= region.lo) and np.all(anchor <= region.hi)  # inside the box
    assert not region.contains(anchor)  # ...but not the region
    ev = NLPEvaluator(m)
    rep = generate_oa_cuts_from_evaluator_report(ev, anchor, constraint_senses=["<=", "<="])
    assert not rep.cuts and {s.reason for s in rep.skipped} == {ANCHOR_OUTSIDE_PROOF_REGION}
    assert region.contains(np.array([2.5, 1.0]))


def test_a_sign_the_declared_box_settles_records_no_region(monkeypatch):
    """``-log(x - 1)`` with ``x in [2, 9]`` rests on the declared box alone, so
    no region is recorded and the anchor guard stays off for the model."""
    from discopt._relax.convexity import classify_model
    from discopt._relax.convexity.termwise import certificate_region

    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("declared")
    x = m.continuous("x", lb=2, ub=9)
    m.minimize(-dm.log(x - 1))
    assert classify_model(m)[0]
    assert certificate_region(m, 1) is None


def test_proof_box_survives_rows_beyond_the_float_range(monkeypatch):
    """``1e-200 * x <= 1e200`` bounds ``x`` by 1e400, past the float range; the
    outward rounding raised ``OverflowError``. Now the bound is infinite."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("overflow")
    x = m.continuous("x")
    y = m.continuous("y", lb=-1, ub=1)
    m.subject_to(1e-200 * x <= 1e200)
    m.subject_to(x + y >= -5)
    lo, hi = proof_box(m, {})
    assert np.all(np.isfinite(lo) | np.isneginf(lo)) and hi[0] == np.inf


def test_entropy_block_checks_the_domain_of_every_log(monkeypatch):
    """``p * (log(p / q) + log((-p) / p))``: the second log is of the constant -1
    and undefined, so the block is refused (it was called CONVEX). A zero-weight
    log term must still have a positive argument."""
    m = dm.Model("entdom")
    p = m.continuous("p", lb=1.0, ub=2.0)
    q = m.continuous("q", lb=1.0, ub=2.0)
    w = m.continuous("w", lb=-1.0, ub=1.0)
    box = (np.array([1.0, 1.0, -1.0]), np.array([2.0, 2.0, 1.0]))
    assert entropy_block_curvature(p * dm.log(p / q), m, lambda: box) == Curvature.CONVEX
    bad = p * (dm.log(p / q) + dm.log((-1.0 * p) / p))
    assert entropy_block_curvature(bad, m, lambda: box) is None
    zero_w = p * (dm.log(p / q) + 0.0 * dm.log(w))
    assert entropy_block_curvature(zero_w, m, lambda: box) is None


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v", "-s"])
