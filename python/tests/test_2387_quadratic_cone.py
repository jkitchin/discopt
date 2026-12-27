"""Regression tests for #2387: generic quadratic-cone detection (``_relax/quadratic_cone``).

MINLPLib's ``sssd*persp`` and ``ndcc*persp`` rows (``x b + x t - t b <= 0``) are
cones whose negative part is not one product of nonnegative factors, so the
structural pass in ``soc_rewrite`` does not see them, and their sheet is fixed by
the model's *linear rows*, not by the box. Before #2387 every such instance went
to spatial branch and bound (sssd08-04persp: bound 142899.7 against 182022.57
after 120 s; it now certifies in about 1 s on the convex route).

Covered here:

1. the exact algebra: Lagrange's reduction is an identity, and the sheet test
   is the dual-cone condition (checked against sampling);
2. scope: a cone whose sheet only a linear row proves is rewritten; the same
   cone without that row, a two-sheeted feasible set and a cone that needs a
   non-applicable reduction are left alone;
3. the rewritten row implies the original everywhere, and agrees with it on
   sampled points that satisfy the linear rows;
4. the dual reduction (ndcc): its premises, and that the solve matches spatial
   B&B on the original model with the duals withheld;
5. constraint duals of a rewritten row satisfy the original row's KKT system.
"""

from __future__ import annotations

import os
from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import quadratic_cone as qc
from discopt._relax.objective_epigraph import WorkCounter
from discopt._relax.soc_rewrite import rewrite_squared_soc_rows

pounce = pytest.importorskip("pounce")


@pytest.fixture(autouse=True)
def _detector_on(monkeypatch):
    monkeypatch.delenv("DISCOPT_QUAD_CONE_DETECT", raising=False)


# --------------------------------------------------------------------------- #
# 1. Exact algebra.
# --------------------------------------------------------------------------- #


def _quad(Q, z):
    m = len(z)
    return sum(Q[i][j] * z[i] * z[j] for i in range(m) for j in range(m))


@pytest.mark.parametrize("seed", range(25))
def test_lagrange_reduction_is_an_identity(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(2, 6))
    A = rng.integers(-3, 4, size=(m, m)).astype(float)
    A[rng.random((m, m)) < 0.4] = 0.0
    if seed % 3 == 0:
        np.fill_diagonal(A, 0.0)  # forces the pair (zero-diagonal) step
    Q = [[Fraction(float(A[i, j] + A[j, i]) / 2) for j in range(m)] for i in range(m)]
    terms = qc.lagrange_reduce(Q)
    checked = 0
    for _ in range(6):
        z = [Fraction(int(v), 7) for v in rng.integers(-20, 21, size=m)]
        rhs = sum(d * sum(a * b for a, b in zip(ell, z, strict=True)) ** 2 for d, ell in terms)
        assert _quad(Q, z) == rhs  # exact
        checked += 1
    assert checked == 6
    # Sylvester: the signs of the d_k are the eigenvalue signs of Q.
    lam = np.linalg.eigvalsh(np.array([[float(v) for v in r] for r in Q]))
    assert sum(1 for d, _ in terms if d < 0) == int(np.sum(lam < -1e-9))
    assert sum(1 for d, _ in terms if d > 0) == int(np.sum(lam > 1e-9))


def test_sheet_sign_is_the_dual_cone_condition():
    # q = u1**2 + u2**2 - t**2 with u = z[0], z[1] and t = z[2].
    terms = [
        (Fraction(1), [Fraction(1), Fraction(0), Fraction(0)]),
        (Fraction(-1), [Fraction(0), Fraction(0), Fraction(1)]),
        (Fraction(1), [Fraction(0), Fraction(1), Fraction(0)]),
    ]
    F = Fraction
    assert qc.sheet_sign(terms, 1, [F(0), F(0), F(1)]) == 1
    assert qc.sheet_sign(terms, 1, [F(0), F(0), F(-2)]) == -1
    assert qc.sheet_sign(terms, 1, [F(1, 2), F(1, 2), F(1)]) == 1  # 1/4+1/4 < 1
    assert qc.sheet_sign(terms, 1, [F(1), F(0), F(1)]) == 0  # on the boundary
    assert qc.sheet_sign(terms, 1, [F(1), F(0), F(0)]) == 0
    # Sampled: w . z >= 0 on the cone forces t >= 0 whenever the test says +1.
    rng = np.random.default_rng(0)
    w = np.array([0.5, 0.5, 1.0])
    seen = 0
    for _ in range(2000):
        z = rng.normal(size=3)
        if z[0] ** 2 + z[1] ** 2 <= z[2] ** 2 and w @ z >= 0:
            assert z[2] >= 0
            seen += 1
    assert seen > 100


# --------------------------------------------------------------------------- #
# 2. Scope.
# --------------------------------------------------------------------------- #


def _cone(link: bool):
    """``x0**2 + x1**2 <= u v`` with ``u`` possibly negative on the box: only the
    linear row ``u >= v`` (with ``v >= 0``) proves ``u + v >= 0``."""
    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=-3, ub=3)
    u = m.continuous("u", lb=-1, ub=5)
    v = m.continuous("v", lb=0, ub=5)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= u * v, name="cone")
    if link:
        m.subject_to(u - v >= 0, name="link")
    m.minimize(u + v - x[0] - 2 * x[1])
    return m


def test_cone_proved_by_a_linear_row_is_rewritten():
    new, rows = rewrite_squared_soc_rows(_cone(True))
    assert [r.form for r in rows] == ["squared"]
    assert "sqrt" in str(new._constraints[0].body)


def test_same_cone_without_the_row_is_left_alone():
    # On the box alone u + v ranges over [-1, 10]: both sheets meet the box.
    m = _cone(False)
    new, rows = rewrite_squared_soc_rows(m)
    assert rows == [] and new is m


def test_two_sheeted_feasible_set_is_left_alone():
    m = dm.Model()
    x = m.continuous("x", lb=-1, ub=1)
    t = m.continuous("t", lb=-2, ub=2)
    m.subject_to(x**2 - t**2 <= 0)  # |x| <= |t|: both t >= |x| and t <= -|x|
    m.minimize(t)
    assert rewrite_squared_soc_rows(m)[1] == []


def test_flag_off_disables_the_generic_detector(monkeypatch):
    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "0")
    assert rewrite_squared_soc_rows(_cone(True))[1] == []


# --------------------------------------------------------------------------- #
# 3. Set relationship.
# --------------------------------------------------------------------------- #


def test_rewritten_row_implies_the_original_and_agrees_on_the_polyhedron():
    m = _cone(True)
    new, _ = rewrite_squared_soc_rows(m)
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    ev_old = cached_tape_evaluator(m)
    ev_new = cached_tape_evaluator(new)
    rng = np.random.default_rng(1)
    n_in_poly = 0
    for _ in range(4000):
        z = np.array(
            [rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-1, 5), rng.uniform(0, 5)]
        )
        g_old = float(np.asarray(ev_old.evaluate_constraints(z))[0])
        g_new = float(np.asarray(ev_new.evaluate_constraints(z))[0])
        if g_new <= -1e-9:
            assert g_old <= 1e-9  # the norm row implies the original everywhere
        if z[2] >= z[3]:  # the linear row holds
            n_in_poly += 1
            if g_old <= -1e-9:
                assert g_new <= 1e-9
    assert n_in_poly > 1000


# --------------------------------------------------------------------------- #
# 4. Dual reduction (ndcc).
# --------------------------------------------------------------------------- #


def _ndcc(F_ub: float = 10.0, F_in_obj: bool = False, extra_F_row: bool = False):
    """``ndcc``'s row ``s F - K s b + K F b <= 0`` (``K = 293``) with ``F >= f0 + f1``
    and the flows open only when ``b`` is (``f <= 5 b``).

    The sheet is ``0.5 s - 0.5 F + K b >= 0``. With ``F`` free up to 10 above its
    row the linear rows only give ``b >= 0.002`` (demand 0.01), too little; with
    ``F`` at its row, ``F <= 10 b`` proves it -- the reduction. With ``F_ub = 1``
    the box alone suffices and no reduction is used.
    """
    K = 293.0
    m = dm.Model()
    f = m.continuous("f", shape=(2,), lb=0, ub=5)
    F = m.continuous("F", lb=0, ub=F_ub)
    s = m.continuous("s", lb=0, ub=100)
    b = m.binary("b")
    m.subject_to(f[0] + f[1] >= 0.01, name="demand")
    m.subject_to(F >= f[0] + f[1], name="agg")
    m.subject_to(s * F - K * s * b + K * F * b <= 0, name="cone")
    m.subject_to(s >= 0.5, name="smin")
    m.subject_to(f[0] <= 5 * b, name="open0")
    m.subject_to(f[1] <= 5 * b, name="open1")
    if extra_F_row:
        m.subject_to(F <= 9, name="Fcap")
    obj = 3 * b + 0.1 * s + f[0] + 2 * f[1]
    m.minimize(obj + 0.01 * F if F_in_obj else obj)
    return m


def _reducible(m):
    w = WorkCounter(10**9)
    ls = qc.build_linear_system(m, w)
    return qc.find_reducible_rows(m, ls, w)


def test_reduction_premises():
    m = _ndcc()
    assert [m._constraints[ci].name for ci in _reducible(m)] == ["agg"]
    # F in the objective: lowering F changes the objective.
    assert _reducible(_ndcc(F_in_obj=True)) == {}
    # F in a second linear row: not a single down-lock.
    assert _reducible(_ndcc(extra_F_row=True)) == {}


def test_reduction_abstains_on_a_row_it_does_not_read():
    # #2387 review: lock counting reads plain ``Constraint`` rows only. ``F``'s
    # only other row here is an indicator row (``b => F <= 9``), which the count
    # cannot see, so a reduction based on it would be unsound: abstain.
    m = _ndcc()
    m.if_then(m._variables[-1], [m._variables[1] <= 9], name="Fcap_if")
    assert _reducible(m) == {}


def test_reduction_premise_monotone_only():
    # d(s F)/dF = s changes sign on the box: lowering F may violate s F <= 3.
    m = dm.Model()
    f = m.continuous("f", lb=0, ub=5)
    F = m.continuous("F", lb=0, ub=10)
    s = m.continuous("s", lb=-1, ub=4)
    m.subject_to(F >= f)
    m.subject_to(s * F <= 3)
    m.minimize(s + f)
    assert _reducible(m) == {}
    # The tight value must not fall below F's lower bound.
    m = _ndcc()
    m._variables[1].lb = np.asarray(0.5)  # F >= 0.5 while f0 + f1 may be 0.01
    assert _reducible(m) == {}


def test_reduction_is_used_only_when_the_sheet_needs_it():
    new, rows = rewrite_squared_soc_rows(_ndcc(F_ub=1.0))
    assert [r.form for r in rows] == ["squared"]
    assert next(c for c in new._constraints if c.name == "agg").sense == "<="
    new, rows = rewrite_squared_soc_rows(_ndcc())
    assert sorted(r.form for r in rows) == ["reduced", "squared"]
    assert next(c for c in new._constraints if c.name == "agg").sense == "=="
    # Without the reduction premises the cone is not rewritten at all.
    assert rewrite_squared_soc_rows(_ndcc(extra_F_row=True))[1] == []


def test_reduced_solve_matches_spatial_bb_and_withholds_duals(monkeypatch):
    on = _ndcc().solve(time_limit=60)
    assert on.status == "optimal"
    assert "spatial" not in (on.algorithm_route or "")
    assert on.constraint_duals is None  # the reduced row's multiplier is not the caller's
    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "0")
    off = _ndcc().solve(time_limit=60)
    assert off.status == "optimal"
    assert on.objective == pytest.approx(off.objective, rel=1e-6, abs=1e-6)


# --------------------------------------------------------------------------- #
# 5. Duals.
# --------------------------------------------------------------------------- #


def test_duals_satisfy_the_original_rows_kkt():
    r = _cone(True).solve()
    assert r.status == "optimal" and "convex" in (r.algorithm_route or "")
    x0, x1 = (float(v) for v in r.x["x"])
    u, v = float(r.x["u"]), float(r.x["v"])
    lg = float(r.constraint_duals["cone"])
    lh = float(r.constraint_duals["link"])
    grad_f = np.array([-1.0, -2.0, 1.0, 1.0])
    grad_g = np.array([2 * x0, 2 * x1, -v, -u])  # x0**2 + x1**2 - u v <= 0
    grad_h = np.array([0.0, 0.0, 1.0, -1.0])  # u - v >= 0
    res = grad_f + lg * grad_g - lh * grad_h
    assert lg > 0
    # x1 sits at its upper bound 3: that component carries the bound multiplier.
    assert x1 == pytest.approx(3.0, abs=1e-6) and res[1] < 0
    np.testing.assert_allclose(res[[0, 2, 3]], 0.0, atol=1e-6)


def test_flag_default_reads_on():
    assert os.environ.get("DISCOPT_QUAD_CONE_DETECT") is None
    assert qc.enabled()


def test_a_deep_row_in_a_small_model_does_not_exhaust_the_recursion_limit(monkeypatch):
    """#2387: the detector's ``distribute_products`` recurses once per level of the
    row; a left-deep 600-term sum in a 601-variable model stays under the model-size
    gate and raised ``RecursionError`` outside a solve (MINLPLib hadamard_6,
    autocorr_bern*, edgecross10-*). The pass now sizes its stack by the deepest body."""
    import sys

    from discopt._relax.soc_rewrite import rewrite_squared_soc_rows

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)  # the interpreter default (pytest raises it)
    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "1")
    m = dm.Model("deep")
    x = m.continuous("x", shape=(600,), lb=-1.0, ub=1.0)
    t = m.continuous("t", lb=0.0, ub=30.0)
    body = x[0] ** 2
    for i in range(1, 600):
        body = body + x[i] ** 2
    m.subject_to(body <= t)
    m.minimize(t)
    try:
        _, rows = rewrite_squared_soc_rows(m)  # must not raise
    finally:
        sys.setrecursionlimit(old)
    assert isinstance(rows, list)


def _hyperbola_model(nonconvex: bool):
    """``6.4 <= x y`` (batch_nc's row shape) -- a generic-detector cone -- in a model
    that is convex after the rewrite, or that keeps a nonconvex row elsewhere."""
    m = dm.Model("hyperbola")
    x = m.continuous("x", lb=0.1, ub=10.0)
    y = m.continuous("y", lb=0.1, ub=10.0)
    m.subject_to(6.4 - x * y <= 0.0)
    if nonconvex:
        w = m.continuous("w", lb=-2.0, ub=2.0)
        m.subject_to(w**2 >= 1.0)  # reverse-convex: the model stays nonconvex
        m.minimize(x + y + w)
    else:
        m.minimize(x + y)
    return m


def test_generic_rows_are_kept_only_when_the_model_becomes_convex(monkeypatch):
    """#2387 panel: the generic rewrite gained certificates only on models it made
    convex, and cost batch_nc its certificate in a model that stays nonconvex."""
    from discopt._relax.soc_rewrite import rewrite_squared_soc_rows

    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "1")
    convex = _hyperbola_model(nonconvex=False)
    new, rows = rewrite_squared_soc_rows(convex)
    assert len(rows) == 1 and rows[0].generic
    assert new is not convex
    nonconvex = _hyperbola_model(nonconvex=True)
    new, rows = rewrite_squared_soc_rows(nonconvex)
    assert rows == [] and new is nonconvex


def test_scan_stops_once_an_unproven_row_stays_unproven(monkeypatch):
    """Every unproven row being a cone *candidate* does not make the model convex:
    a candidate whose sheet has no proof stays nonconvex, so the remaining sheet
    LPs are wasted (nd_netgen-3000-1-1-b-b-ns_7: 1,665 of them, 71 s). The scan
    stops at the first such row, and the result equals the full scan's."""
    import discopt._relax.quadratic_cone as qc
    from discopt._relax.soc_rewrite import rewrite_squared_soc_rows

    monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "1")
    m = dm.Model("cutoff")
    x = m.continuous("x", lb=-1.0, ub=10.0)  # spans both sheets: no proof
    y = m.continuous("y", lb=-1.0, ub=10.0)
    m.subject_to(6.4 - x * y <= 0.0)
    for k in range(4):  # provable cones after it
        a = m.continuous(f"a{k}", lb=0.1, ub=10.0)
        b = m.continuous(f"b{k}", lb=0.1, ub=10.0)
        m.subject_to(2.0 - a * b <= 0.0)
    m.minimize(x + y)
    calls = []
    real = qc.detect_quadratic_cone

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(qc, "detect_quadratic_cone", counted)
    new, rows = rewrite_squared_soc_rows(m)
    assert rows == [] and new is m
    assert len(calls) == 1


def test_certificate_adopts_the_functional_float_duals_prove():
    """HiGHS's warm duals came out 0.4999999999999999 where 1/2 was meant; recomputed
    exactly, the residual on an unbounded column made the proof fail and -- through
    the scan cutoff -- cost ndcc12persp all 92 rows. ``adopt`` proves the functional
    the multipliers do combine to, and returns it for the sheet re-check."""
    import math
    from fractions import Fraction

    import scipy.sparse as sp

    # z0 + z1 >= 1 as -z0 - z1 <= -1, both columns free below: w = (1, 1) has bound 1.
    ls = qc.LinearSystem(
        n=2,
        A_ub=sp.csr_matrix(np.array([[-1.0, -1.0]])),
        b_ub=np.array([-1.0]),
        ub_rows=[0],
        A_eq=sp.csr_matrix((0, 2)),
        b_eq=np.zeros(0),
        eq_rows=[],
        lo=np.array([-math.inf, -math.inf]),
        hi=np.array([math.inf, math.inf]),
    )
    target = [Fraction(1), Fraction(1)]
    exact = qc.exact_certificate(ls, (0, 1), target, np.array([1.0]), np.zeros(0), False)
    assert exact is not None and exact.bound == 1 and exact.w == target
    y = np.array([np.nextafter(1.0, 0.0)])  # one ulp short
    assert qc.exact_certificate(ls, (0, 1), target, y, np.zeros(0), False) is None
    cert = qc.exact_certificate(ls, (0, 1), target, y, np.zeros(0), False, adopt=True)
    assert cert is not None and cert.bound == Fraction(float(y[0]))
    assert cert.w == [Fraction(float(y[0]))] * 2 != target


@pytest.mark.parametrize("highs", [True, False])
def test_highs_and_linprog_routes_find_the_same_rows(monkeypatch, highs):
    """The sheet LP runs on a cached HiGHS object when ``highspy`` imports, else
    through ``scipy.optimize.linprog``; both must reach the same rows."""
    import discopt._optional_highs as oh

    if highs:
        pytest.importorskip("highspy")
    monkeypatch.setattr(oh, "highs_available", lambda: highs)
    calls = []
    real = qc._highs_row_duals

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(qc, "_highs_row_duals", counted)
    _, rows = rewrite_squared_soc_rows(_ndcc())
    assert sorted(r.form for r in rows) == ["reduced", "squared"]
    _, rows = rewrite_squared_soc_rows(_ndcc(F_ub=1.0))
    assert [r.form for r in rows] == ["squared"]
    assert (len(calls) > 0) == highs  # the route under test is the one that ran


# --- routing: who receives the rewritten rows ------------------------------


def _hyperbolic():
    """``x * y >= 1`` on a positive box: a rotated cone the generic detector
    proves convex, and also a posynomial row of a geometric program."""
    m = dm.Model("hyp")
    x = m.continuous("x", lb=0.1, ub=10.0)
    y = m.continuous("y", lb=0.1, ub=10.0)
    m.subject_to(x * y >= 1.0)
    m.minimize(x + y)
    return m


def _count_pregate(monkeypatch):
    import discopt._relax.soc_rewrite as sr

    seen = []  # the models the pre-gate was asked about
    real = sr._generic_can_make_model_convex
    monkeypatch.setattr(
        sr, "_generic_can_make_model_convex", lambda m, *a, **k: seen.append(m) or real(m, *a, **k)
    )
    return seen


def _saw(seen, model):
    # A route may run a nested solve on a model it built (the GP route's log-space
    # program); only the caller's own model is in question here.
    return any(m is model for m in seen)


def test_an_explicit_written_form_engine_gets_the_rows_as_written(monkeypatch):
    """``solver="gp"`` reads the posynomial rows as written. Before the gate the
    generic detector rewrote ``x * y >= 1`` to norm form first and the GP route
    refused the model ("not a geometric program")."""
    seen = _count_pregate(monkeypatch)
    m = _hyperbolic()
    r = m.solve(solver="gp", time_limit=20.0)
    assert r.status == "optimal" and r.objective == pytest.approx(2.0, abs=1e-5)
    assert not _saw(seen, m)  # the detector was never consulted on it


@pytest.mark.usefixtures("other_routes")
def test_the_auto_gp_fast_path_keeps_its_model(monkeypatch):
    seen = _count_pregate(monkeypatch)
    m = _hyperbolic()
    r = m.solve(time_limit=20.0)
    assert r.status == "optimal" and r.objective == pytest.approx(2.0, abs=1e-5)
    assert not _saw(seen, m)
    assert "gp" in (r.algorithm_route or "").lower()


@pytest.mark.usefixtures("other_routes")
def test_skip_convex_check_keeps_the_generic_detector_off(monkeypatch):
    """The detector is a convexity proof; ``skip_convex_check=True`` asks for none."""
    m = dm.Model("hyp_mi")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    b = m.binary("b")
    m.subject_to(x * y >= 1.0)
    m.subject_to(x + y <= 4.0 + b)
    m.minimize(x + y + 2.0 * b)
    seen = _count_pregate(monkeypatch)
    m.solve(time_limit=20.0, skip_convex_check=True)
    assert not _saw(seen, m)
    # The probe fires on the default solve of the same model (it is no GP: b).
    m.solve(time_limit=20.0)
    assert _saw(seen, m), "the pre-gate never ran on the default solve"


def test_the_convex_auto_route_leaves_a_native_gdp_method_to_its_engine():
    """``gdp_method="loa"`` names the native LOA engine, which the MIP-NLP family
    refuses outright. The #1059 auto-route used to take every convexity-certified
    model anyway, so the call raised a "conflicts with solver='mip-nlp'" error the
    caller never created. It fails on ``main`` for a model convex as written; the
    cone detector widened it to every model with a hyperbolic row."""
    m = dm.Model("loa_convex")
    y = m.binary("y")
    z = m.integer("z", lb=0, ub=3)
    m.subject_to(z**2 + y <= 5)
    m.minimize(-y - z)
    r = m.solve(time_limit=30, gdp_method="loa")
    assert r.status == "optimal" and r.objective == pytest.approx(-3.0, abs=1e-6)
