"""#2389: the convex certificate's tangent bound on free columns.

At a converged KKT point of a convex model with unbounded variables, the slope of
the Lagrangian ``g_j = df/dx_j + sum_r lam_r J_rj`` is rounding residue on every
column, and the tangent bound ``min_box L(s) + g . (y - s)`` is ``-inf`` as soon as
one non-zero component faces an infinite side. No float multiplier removes it:
``0.1 * 10.0`` is ``1 + 5.6e-17`` exactly, so the slope of ``t`` in ``-t`` with the
row ``0.1 t - u - w <= 0`` is ``-5.6e-17`` at ``lam = 10``, and ``1 / fl(0.1)`` is
not a float. ``DISCOPT_CERT_FREE_REPAIR=1`` repairs the multipliers in exact
rational arithmetic on those columns (:func:`discopt.solver._exact_free_repair_bound`).

The family here is ``min -t + (u - a)^2 + (w - b)^2`` subject to
``c t - u - w <= 0``, ``u + w <= p`` and ``u - w <= q`` with ``t, u, w`` free: every
column is unbounded, the three rows are active, and the optimum is closed-form.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import solver as S


@pytest.fixture(autouse=True)
def _no_recentre(monkeypatch):
    monkeypatch.setenv("DISCOPT_RECENTRE", "0")


def _family(a: float, b: float, c: float, p: float, q: float, k: int = 1):
    """The model, its exact optimum, and the optimal (t, u, w) of one block."""
    assert q < a - b and p < a + b + 1.0 / c, "rows must be active"
    m = dm.Model("free2389")
    t = m.continuous("t", lb=-np.inf, ub=np.inf, shape=(k,))
    u = m.continuous("u", lb=-np.inf, ub=np.inf, shape=(k,))
    w = m.continuous("w", lb=-np.inf, ub=np.inf, shape=(k,))
    for i in range(k):
        m.subject_to(c * t[i] - u[i] - w[i] <= 0)
        m.subject_to(u[i] + w[i] <= p)
        m.subject_to(u[i] - w[i] <= q)
    m.minimize(sum(-t[i] + (u[i] - a) ** 2 + (w[i] - b) ** 2 for i in range(k)))
    uo, wo = (p + q) / 2.0, (p - q) / 2.0
    opt_block = -p / c + (uo - a) ** 2 + (wo - b) ** 2
    return m, k * opt_block, (p / c, uo, wo)


def _kkt(a, b, c, uo, wo):
    """Float multipliers of the three rows at the optimum (as an IPM returns)."""
    l0 = 1.0 / c
    # u: 2(u - a) - l0 + l1 + l2 = 0 ; w: 2(w - b) - l0 + l1 - l2 = 0
    gu, gw = 2.0 * (uo - a), 2.0 * (wo - b)
    l1 = l0 - (gu + gw) / 2.0
    l2 = (gw - gu) / 2.0
    return np.array([l0, l1, l2])


def _cert(m, x, lam):
    ev = S._make_evaluator(m)
    cl, cu = S._infer_constraint_bounds(m, ev)
    n = ev.n_variables
    return S._convex_nlp_certificate(
        ev,
        np.asarray(x, dtype=np.float64),
        np.asarray(lam, dtype=np.float64),
        np.full(n, -np.inf),
        np.full(n, np.inf),
        np.asarray(cl, dtype=np.float64),
        np.asarray(cu, dtype=np.float64),
        float(ev.evaluate_objective(np.asarray(x, dtype=np.float64))),
        gap_tolerance=1e-6,
    )


ARGS = (0.7, 0.1, 0.1, 0.3, 0.05)


def test_flag_off_withholds_and_flag_on_certifies(monkeypatch):
    """The issue's failure, reduced: before the repair the bound is ``-inf`` and the
    certificate is withheld; with it the bound is finite, valid and tight."""
    m, opt, (to, uo, wo) = _family(*ARGS)
    x = np.array([to, uo, wo])
    lam = _kkt(ARGS[0], ARGS[1], ARGS[2], uo, wo)
    monkeypatch.setenv("DISCOPT_CERT_FREE_REPAIR", "0")
    off = _cert(m, x, lam)
    assert off is None or off.bound is None, off
    monkeypatch.setenv("DISCOPT_CERT_FREE_REPAIR", "1")
    on = _cert(m, x, lam)
    assert on is not None and on.bound is not None, on
    assert on.bound <= opt + 1e-12, (on.bound, opt)
    assert on.bound >= opt - 1e-9 * (1.0 + abs(opt)), (on.bound, opt)


def _repair_inputs(m, s, lam):
    """The arguments :func:`_rigorous_bound_parts` hands the repair at ``s``."""
    ev = S._make_evaluator(m)
    cl, cu = (np.asarray(v, dtype=np.float64) for v in S._infer_constraint_bounds(m, ev))
    n, mm = ev.n_variables, ev.n_constraints
    s = np.asarray(s, dtype=np.float64)
    gf = np.asarray(ev.evaluate_gradient(s), dtype=np.float64)
    jac = S._cert_jacobian(ev, s, mm, n)
    lam_r = np.asarray(lam, dtype=np.float64)
    g, err, s_mag = S._lagrangian_slope(gf, jac, lam_r)
    lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
    f_s = float(ev.evaluate_objective(s))
    c_s = np.asarray(ev.evaluate_constraints(s), dtype=np.float64)
    return (f_s, c_s, gf, jac, lam_r, s, lo, hi, cl, cu, g, err, s_mag, 2 * mm + 2)


def _probe_for(m):
    ev = S._make_evaluator(m)

    def probe(p):
        return (
            float(ev.evaluate_objective(p)),
            np.asarray(ev.evaluate_constraints(p), dtype=np.float64),
            np.asarray(ev.evaluate_gradient(p), dtype=np.float64),
            S._cert_jacobian(ev, p, ev.n_constraints, ev.n_variables),
        )

    return probe


def test_plain_tangent_bound_is_minus_inf_on_the_family():
    """The probe fires: on the family's KKT point the unrepaired tangent bound is
    ``-inf`` (so the finite bound above comes from the repair)."""
    m, _opt, (to, uo, wo) = _family(*ARGS)
    args = _repair_inputs(m, [to, uo, wo], _kkt(ARGS[0], ARGS[1], ARGS[2], uo, wo))
    f_s, c_s, gf, jac, lam_r, s, lo, hi, cl, cu, g, err, s_mag, n_val = args
    assert np.any(g != 0.0)
    b = S._outward_tangent_bound(f_s, abs(f_s), n_val, g, s, lo, hi, 0.0, err)
    assert b == -np.inf
    assert np.isfinite(S._exact_free_repair_bound(*args))


@pytest.mark.parametrize("seed", range(40))
def test_repaired_bound_never_exceeds_the_optimum(seed):
    """Soundness on the class: at ANY support point and ANY positive multipliers
    (far from KKT included), the repaired tangent bound is a valid lower bound --
    it is the tangent of a convex Lagrangian, exact up to the outward charge."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 2.0)
    b = rng.uniform(-1.0, 0.4)
    c = float(rng.choice([0.1, 0.3, 1.0 / 3.0, 0.7, 1.3]))
    p = rng.uniform(-1.0, a + b)
    q = rng.uniform(-1.0, a - b - 0.05)
    m, opt, (to, uo, wo) = _family(a, b, c, p, q)
    lam = _kkt(a, b, c, uo, wo)
    scale = float(rng.choice([0.0, 1e-12, 1e-6, 1e-2, 1.0]))
    s = np.array([to, uo, wo]) + scale * rng.standard_normal(3)
    lam_p = np.abs(lam * (1.0 + scale * rng.standard_normal(3))) + 1e-3 * scale
    bound = S._exact_free_repair_bound(*_repair_inputs(m, s, lam_p))
    # Far from KKT the exact multipliers may need a dual-infeasible sign; the
    # repair then declines (-inf), which is honest. Near KKT it must not decline.
    if scale <= 1e-6:
        assert np.isfinite(bound), (seed, bound)
    assert bound <= opt + 1e-12 * (1.0 + abs(opt)), (seed, bound, opt)
    if scale <= 1e-12:
        assert bound >= opt - 1e-8 * (1.0 + abs(opt)), (seed, bound, opt)


def test_repair_refuses_a_sign_flip():
    """``min t`` with only ``0.1 t - u - w <= 0`` is unbounded below; cancelling
    ``t``'s slope needs ``lam = -10`` on a ``<=`` row, which is dual-infeasible, so
    the repair must return ``-inf``, never a bound."""
    m = dm.Model("unbounded2389")
    t = m.continuous("t", lb=-np.inf, ub=np.inf)
    u = m.continuous("u", lb=-np.inf, ub=np.inf)
    w = m.continuous("w", lb=-np.inf, ub=np.inf)
    m.subject_to(0.1 * t - u - w <= 0)
    m.subject_to(u + w <= 0.3)
    m.minimize(t + (u - w) ** 2)
    args = _repair_inputs(m, [0.0, 0.1, 0.1], [1.0, 1.0])
    assert S._exact_free_repair_bound(*args) == -np.inf


def test_repair_is_exact_on_a_chain():
    """Many blocks (75 free columns, 75 rows: peeled ``t`` columns and 2x2 cores):
    the bound is tight. The repair itself raises if a repaired column keeps a
    non-zero exact slope, so a tight bound here also means that check ran."""
    m, opt, (to, uo, wo) = _family(*ARGS, k=25)
    x = np.concatenate([np.full(25, to), np.full(25, uo), np.full(25, wo)])
    lam1 = _kkt(ARGS[0], ARGS[1], ARGS[2], uo, wo)
    ev = S._make_evaluator(m)
    lam = np.zeros(ev.n_constraints)
    lam[0::3], lam[1::3], lam[2::3] = lam1
    bound = S._exact_free_repair_bound(*_repair_inputs(m, x, lam))
    assert bound <= opt + 1e-12 * abs(opt) and bound >= opt - 1e-9 * abs(opt), (bound, opt)


def test_end_to_end_certifies_with_the_flag(monkeypatch):
    """The whole convex route: without the repair the solve withholds the
    certificate (``bound=None``); with it the solve is certified optimal at the
    closed-form optimum, and the bound is on the right side of it."""
    m, opt, _ = _family(*ARGS, k=3)
    monkeypatch.setenv("DISCOPT_CERT_FREE_REPAIR", "1")
    r = m.solve(time_limit=60)
    assert r.bound is not None and r.bound <= opt + 1e-9, (r.status, r.bound, opt)
    assert r.objective >= opt - 1e-9
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound, r.objective)


def test_retry_drops_a_pivot_that_would_flip_sign(caplog):
    """An IPM leaves ~1e-12 on inactive rows, which makes them adjustable pivots;
    the exact solve can then need a negative multiplier on a ``<=`` row (measured
    on arki0011). The repair must drop that row and re-choose, not give up."""
    a, b, c, p, q = ARGS
    m = dm.Model("retry2389")
    t = m.continuous("t", lb=-np.inf, ub=np.inf)
    u = m.continuous("u", lb=-np.inf, ub=np.inf)
    w = m.continuous("w", lb=-np.inf, ub=np.inf)
    m.subject_to(u + w <= 50.0)  # inactive; first, so the core picks it
    m.subject_to(c * t - u - w <= 0)
    m.subject_to(u + w <= p)
    m.subject_to(u - w <= q)
    m.minimize(-t + (u - a) ** 2 + (w - b) ** 2)
    _, opt, (to, uo, wo) = _family(*ARGS)
    lam = np.concatenate([[1e-12], _kkt(a, b, c, uo, wo)])
    caplog.set_level("DEBUG", logger="discopt.solver")
    bound = S._exact_free_repair_bound(*_repair_inputs(m, [to, uo, wo], lam))
    assert np.isfinite(bound), [r.getMessage() for r in caplog.records]
    assert opt - 1e-9 <= bound <= opt + 1e-12, (bound, opt)


def _curved(a: float, b: float, c: float, p: float, k: int = 1):
    """``min -t + (u - a)^2 + (w - b)^2`` s.t. ``c t - u - w <= 0``, ``u + w <= p``:
    three free columns, two rows. ``u - w`` is held by curvature alone, so no
    multiplier zeroes its slope; a curvature support must."""
    assert p < a + b + 1.0 / c
    m = dm.Model("curved2389")
    t = m.continuous("t", lb=-np.inf, ub=np.inf, shape=(k,))
    u = m.continuous("u", lb=-np.inf, ub=np.inf, shape=(k,))
    w = m.continuous("w", lb=-np.inf, ub=np.inf, shape=(k,))
    for i in range(k):
        m.subject_to(c * t[i] - u[i] - w[i] <= 0)
        m.subject_to(u[i] + w[i] <= p)
    m.minimize(sum(-t[i] + (u[i] - a) ** 2 + (w[i] - b) ** 2 for i in range(k)))
    uo, wo = (p + a - b) / 2.0, (p - a + b) / 2.0
    opt = -p / c + (uo - a) ** 2 + (wo - b) ** 2
    lam = np.array([1.0 / c, 1.0 / c - 2.0 * (uo - a)])
    return m, k * opt, np.array([p / c, uo, wo]), lam


def test_curvature_support_certifies_a_curvature_held_direction():
    """Rows alone leave ``u - w`` with a rounding-size slope toward an infinite
    side; with the evaluator's probe the support weights zero it exactly."""
    m, opt, x, lam = _curved(0.7, 0.1, 0.1, 0.3)
    # Rounding-size noise on the point, as an IPM leaves it.
    x = x + np.array([0.0, 3e-13, -2e-13])
    args = _repair_inputs(m, x, lam)
    assert S._exact_free_repair_bound(*args) == -np.inf  # rows alone cannot
    bound = S._exact_free_repair_bound(*args, _probe_for(m))
    assert np.isfinite(bound)
    assert opt - 1e-9 * (1 + abs(opt)) <= bound <= opt + 1e-12 * (1 + abs(opt)), (bound, opt)


@pytest.mark.parametrize("seed", range(40))
def test_curvature_supports_never_exceed_the_optimum(seed):
    """Soundness of the support combination on the class: random support points
    and multipliers, near KKT and far from it."""
    rng = np.random.default_rng(1000 + seed)
    a = rng.uniform(0.5, 2.0)
    b = rng.uniform(-1.0, 0.4)
    c = float(rng.choice([0.1, 0.3, 1.0 / 3.0, 0.7, 1.3]))
    p = rng.uniform(-1.0, a + b)
    m, opt, x, lam = _curved(a, b, c, p)
    scale = float(rng.choice([0.0, 1e-12, 1e-6, 1e-2, 1.0]))
    s = x + scale * rng.standard_normal(3)
    lam_p = np.abs(lam * (1.0 + scale * rng.standard_normal(2))) + 1e-3 * scale
    bound = S._exact_free_repair_bound(*_repair_inputs(m, s, lam_p), _probe_for(m))
    if scale <= 1e-12:
        assert np.isfinite(bound), (seed, bound)
    assert bound <= opt + 1e-12 * (1.0 + abs(opt)), (seed, bound, opt)
    if scale <= 1e-12:
        assert bound >= opt - 1e-8 * (1.0 + abs(opt)), (seed, bound, opt)


def test_curvature_end_to_end(monkeypatch):
    """The whole convex route on the curvature-held family: off withholds,
    on certifies at the closed-form optimum."""
    m, opt, _, _ = _curved(0.7, 0.1, 0.1, 0.3, k=3)
    monkeypatch.setenv("DISCOPT_CERT_FREE_REPAIR", "0")
    off = m.solve(time_limit=60)
    assert off.bound is None or off.bound <= opt + 1e-9
    m, opt, _, _ = _curved(0.7, 0.1, 0.1, 0.3, k=3)
    monkeypatch.setenv("DISCOPT_CERT_FREE_REPAIR", "1")
    r = m.solve(time_limit=60)
    assert r.bound is not None and r.bound <= opt + 1e-9, (r.status, r.bound, opt)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound, r.objective)


def test_one_sided_column_toward_its_finite_side_is_not_forced_to_zero():
    """``z >= 0`` with slope +1 at ``z = 0`` is optimal as it is (its multiplier is
    the bound's); requiring its slope to be ZERO would need a real correction of the
    row multipliers and certify nothing (arki0011: support weights of 8e4). It must
    keep its sign only."""
    a, b, c, p, q = ARGS
    m = dm.Model("onesided2389")
    t = m.continuous("t", lb=-np.inf, ub=np.inf)
    u = m.continuous("u", lb=-np.inf, ub=np.inf)
    w = m.continuous("w", lb=-np.inf, ub=np.inf)
    z = m.continuous("z", lb=0.0, ub=np.inf)
    m.subject_to(c * t - u - w <= 0)
    m.subject_to(u + w + z <= p)
    m.subject_to(u - w <= q)
    m.minimize(-t + (u - a) ** 2 + (w - b) ** 2 + 100.0 * z)
    _, opt, (to, uo, wo) = _family(*ARGS)
    lam = _kkt(a, b, c, uo, wo)
    args = list(_repair_inputs(m, [to, uo, wo, 0.0], lam))
    args[6] = np.array([-np.inf, -np.inf, -np.inf, 0.0])  # lo: z >= 0
    bound = S._exact_free_repair_bound(*args)
    assert np.isfinite(bound), bound
    assert opt - 1e-9 <= bound <= opt + 1e-12, (bound, opt)


@pytest.mark.parametrize("use_lp", [True, False], ids=["lp-basis", "peel-fallback"])
def test_flipped_sign_keeping_column_is_re_solved(caplog, monkeypatch, use_lp):
    """A one-sided ``z >= 0`` whose slope +2.5e-11 points at its finite side is left
    out of the equations, but the correction of a perturbed row multiplier turns it
    to -2.5e-11, toward ``+inf`` (arki0012/13: -6e-12 and -5e-10). The repair must
    then make it an equation and solve again (here with a curvature support on
    ``z``), not decline."""
    a, b, c, p, q = ARGS
    _, opt_family, (to, uo, wo) = _family(*ARGS)
    lam = _kkt(a, b, c, uo, wo)
    k = 0.5
    cz = -lam[1] - 2 * k - 2.5e-11  # exact slope of z at z = 0 under lam: -2.5e-11
    m = dm.Model("flip2389")
    t = m.continuous("t", lb=-np.inf, ub=np.inf)
    u = m.continuous("u", lb=-np.inf, ub=np.inf)
    w = m.continuous("w", lb=-np.inf, ub=np.inf)
    z = m.continuous("z", lb=0.0, ub=np.inf)
    m.subject_to(c * t - u - w <= 0)
    m.subject_to(u + w + z <= p)
    m.subject_to(u - w <= q)
    m.minimize(-t + (u - a) ** 2 + (w - b) ** 2 + k * (z + 1) ** 2 + cz * z)
    opt = opt_family + k  # z = 0 stays optimal: its slope there is -2.5e-11 ~ 0
    lam_p = lam.copy()
    lam_p[1] += 5e-11
    args = list(_repair_inputs(m, [to, uo, wo, 0.0], lam_p))
    args[6] = np.array([-np.inf, -np.inf, -np.inf, 0.0])
    monkeypatch.setattr(S, "_FREE_REPAIR_USE_LP", use_lp)
    caplog.set_level("DEBUG", logger="discopt.solver")
    bound = S._exact_free_repair_bound(*args, _probe_for(m))
    msgs = [r.getMessage() for r in caplog.records]
    if use_lp:
        # The LP states z's sign condition directly: no flip, no re-solve.
        assert any("LP basis solved exactly" in g for g in msgs), msgs
    else:
        assert any("flipped; re-solving" in g for g in msgs), msgs
    assert np.isfinite(bound), bound
    # z's true optimum is a hair inside z > 0 (slope -2.5e-11, curvature 1): the
    # optimum is below the z = 0 value by at most 3.2e-22, far under this slack.
    assert opt - 1e-9 <= bound <= opt + 1e-12, (bound, opt)


def test_polish_resolve_plumbing(monkeypatch, python_routes):
    """The convex route's one polish re-solve (#2389). arki0012's pounce point
    stopped with real slopes of 2.4e-8 toward ``+inf``, where no sign-feasible
    multiplier exists; a warm-started tol 1e-12 re-solve brought them to 3.2e-15
    and the repair certified at a gap of 1.2e-10 (a 19k-variable solve, too slow
    for a unit test). Pinned here: off without the flag; with it, a warm start
    from the withheld point under ``_ENDGAME_POLISH_NLP_OPTIONS`` with the
    certificate on; and only a certified result replaces the withheld one."""
    import time as _time

    m, _opt, _, _ = _curved(0.7, 0.1, 0.1, 0.3, k=3)
    monkeypatch.setenv("DISCOPT_CERT_FREE_REPAIR", "0")
    withheld = m.solve(time_limit=60)
    assert withheld.status in ("feasible", "iteration_limit") and withheld.bound is None
    t0 = _time.perf_counter()
    assert S._convex_polish_resolve(m, withheld, 60.0, None, t0, "pounce", 1e-6) is None

    seen = {}

    def fake(model, time_limit, opts, t_start, nlp_solver, **kw):
        seen.update(opts=opts, kw=kw)
        return seen["reply"]

    monkeypatch.setattr(S, "_solve_continuous", fake)
    monkeypatch.setenv("DISCOPT_CERT_FREE_REPAIR", "1")
    # Only a "free-slope" refusal is re-solved; #849's "residual" refusal and an
    # unknown reason are not, and the re-solve is never called for them.
    for reason in ("residual", "unassessable", "bound", None):
        assert S._convex_polish_resolve(m, withheld, 60.0, None, t0, "pounce", 1e-6, reason) is None
    assert "opts" not in seen
    seen["reply"] = withheld  # not certified: must not replace anything
    assert (
        S._convex_polish_resolve(
            m, withheld, 60.0, {"max_iter": 7}, t0, "pounce", 1e-6, "free-slope"
        )
        is None
    )
    assert seen["opts"]["tol"] == S._ENDGAME_POLISH_NLP_OPTIONS["tol"]
    assert seen["opts"]["max_iter"] == 7  # the caller's options are kept
    assert seen["kw"]["certify_convex"] is True
    x0 = np.asarray(seen["kw"]["initial_point"])
    assert x0.size == 9 and np.all(np.isfinite(x0))

    class _Certified:
        status = "optimal"
        convex_fast_path = False

    seen["reply"] = _Certified()
    out = S._convex_polish_resolve(m, withheld, 60.0, None, t0, "pounce", 1e-6, "free-slope")
    assert out is seen["reply"] and out.convex_fast_path is True


def test_curvature_supports_respect_the_termwise_proof_region():
    """#2388 records the region a convexity proof holds on, and a tangent anchored
    outside it is not a valid underestimator. The repair's curvature supports are
    anchors too: with a region that contains the base point and nothing else, the
    curvature-held family must not use a single support (so it declines), while
    with no region it certifies."""
    m, opt, x, lam = _curved(0.7, 0.1, 0.1, 0.3)
    x = x + np.array([0.0, 3e-13, -2e-13])
    ev = S._make_evaluator(m)
    cl, cu = (np.asarray(v, dtype=np.float64) for v in S._infer_constraint_bounds(m, ev))
    n = ev.n_variables
    cons = np.asarray(ev.evaluate_constraints(x), dtype=np.float64)
    grad = np.asarray(ev.evaluate_gradient(x), dtype=np.float64)
    box = (np.full(n, -np.inf), np.full(n, np.inf))
    f_x = float(ev.evaluate_objective(x))

    class _OnlyBase:
        lo, hi = box

        def __init__(self):
            self.asked = 0

        def contains(self, p):
            self.asked += 1
            return bool(np.array_equal(np.asarray(p, dtype=np.float64), x))

    free, _, _ = S._rigorous_bound_parts(ev, x, lam, cons, grad, *box, cl, cu, f_x, [])
    assert np.isfinite(free) and free <= opt + 1e-12, (free, opt)
    region = _OnlyBase()
    token = S._CERT_PROOF_REGION.set(region)
    try:
        held, _, _ = S._rigorous_bound_parts(ev, x, lam, cons, grad, *box, cl, cu, f_x, [])
    finally:
        S._CERT_PROOF_REGION.reset(token)
    assert region.asked > 0  # the probe consulted the region
    assert held == -np.inf, held


@pytest.mark.usefixtures("no_presolve_apply")
def test_polish_does_not_resolve_a_residual_refusal(monkeypatch, python_routes):
    """PR #2393 review: ``min x s.t. (x-3)^2 <= 0`` has a single feasible point, so
    Slater fails and #849's residual gate withholds the certificate (test_945 pins
    that on ``x in [1, 10]``). With the box opened to ``[1, inf)`` the polish
    re-solve used to run anyway and come back certified (bound 2.9999999997): valid,
    but exactly the outcome #849 refuses. The polish now runs only for a "free-slope"
    refusal (residuals fine, tangent bound facing an unbounded side)."""
    import discopt.modeling as dm

    monkeypatch.setenv("DISCOPT_CERT_FREE_REPAIR", "1")
    calls = []
    orig = S._convex_polish_resolve

    def spy(*a, **k):
        calls.append(k.get("withheld_reason"))
        return orig(*a, **k)

    monkeypatch.setattr(S, "_convex_polish_resolve", spy)
    m = dm.Model("brf_squared_row_open")
    x = m.continuous("x", lb=1.0, ub=np.inf)
    m.subject_to((x - 3.0) ** 2 <= 0.0)
    m.minimize(x)
    res = m.solve()
    assert float(np.asarray(res.x["x"])) >= 3.0 - 1e-6
    assert res.status != "optimal", (res.status, res.bound)
    assert calls == ["residual"], calls  # consulted, and refused for #849's reason


def test_two_sided_row_keeps_the_ipm_sign_unless_affine():
    """PR #2393 review: the repair chooses multiplier signs freely, so "a row with
    two finite sides takes either sign" must rest on the row being affine (what
    convexity certification implies), not be assumed. Row ``u - w <= q`` made
    two-sided (``-10 <= . <= 0``), with an IPM residue of the WRONG sign (-1e-12):
    with the row known affine the repair may set the needed positive multiplier;
    not known affine (mask False, or no mask) it keeps the IPM's sign and declines."""
    a, b, c, p, q = ARGS
    m, opt, (to, uo, wo) = _family(*ARGS)
    lam = _kkt(a, b, c, uo, wo).copy()
    lam[2] = -1e-12
    args = list(_repair_inputs(m, [to, uo, wo], lam))
    cl = args[8].copy()
    cl[2] = -10.0
    args[8] = cl
    affine = S._exact_free_repair_bound(*args, None, np.array([True, True, True]))
    assert opt - 1e-9 <= affine <= opt + 1e-12, (affine, opt)
    assert S._exact_free_repair_bound(*args, None, np.array([True, True, False])) == -np.inf
    assert S._exact_free_repair_bound(*args, None, None) == -np.inf
