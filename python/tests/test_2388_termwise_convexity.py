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
    """``R``, ``grad R`` and ``Hess R`` of ``(a0 + a1 x + (b0 + b1 x) t)/(d0 + d1 x)``."""
    a0, a1, b0, b1, d0, d1 = c
    q = d0 + d1 * x
    num = a0 + a1 * x + (b0 + b1 * x) * t
    r = num / q
    r_t = (b0 + b1 * x) / q
    # d/dx of num/q = (num_x q - num d1)/q^2
    num_x = a1 + b1 * t
    r_x = (num_x * q - num * d1) / q**2
    r_tt = 0.0
    r_tx = (b1 * q - (b0 + b1 * x) * d1) / q**2
    # d2/dx2 of num/q with num_xx = 0: (-2 d1 (num_x q - num d1)) / q^3
    r_xx = -2.0 * d1 * (num_x * q - num * d1) / q**3
    return r, np.array([r_t, r_x]), np.array([[r_tt, r_tx], [r_tx, r_xx]])


def _log_hess_max_eig(c, t, x):
    """Largest eigenvalue of ``R^2 Hess(log R) = R Hess R - g g^T``, over ``R^2``
    scaled to the magnitude of the terms (a dimensionless number)."""
    r, g, h = _rl_parts(c, t, x)
    m = r * h - np.outer(g, g)
    scale = abs(r) * np.abs(h).max() + np.abs(g).max() ** 2 + 1e-300
    return float(np.linalg.eigvalsh(m).max()) / scale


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
    grid = np.linspace(0.0, 1.0, 201)
    for _ in range(3000):
        c = tuple(float(v) for v in rng.uniform(-3, 3, size=6))
        tl, xl = rng.uniform(-2, 2, size=2)
        tbox = (float(tl), float(tl + rng.uniform(0.1, 3)))
        xbox = (float(xl), float(xl + rng.uniform(0.1, 3)))
        if not _premises_hold(c, tbox, xbox):
            continue
        m, _t, _x, arg = _rl_model(c, tbox, xbox)
        ok = rational_log_concave(arg, m, lambda b=_box(tbox, xbox): b)
        eigs = [
            _log_hess_max_eig(
                c, tbox[0] + u * (tbox[1] - tbox[0]), xbox[0] + v * (xbox[1] - xbox[0])
            )
            for u in (0.0, 0.25, 0.5, 0.75, 1.0)
            for v in grid
        ]
        if ok:
            accepted += 1
            assert max(eigs) <= 1e-9, (c, tbox, xbox, max(eigs))
        else:
            refused += 1
            # The test is exact (iff): a refusal means N < 0 somewhere at a t
            # endpoint. A grid can miss a thin violation region, so this is
            # counted, not asserted per case.
            refused_witnessed += max(eigs) > 0.0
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


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v", "-s"])
