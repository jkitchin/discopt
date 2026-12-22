"""#2788: no proof cut, reduction or bound may be tightened by its own rounding.

The issue's row has 200 terms of 1e8 that cancel to about 3, and a 0.03 coefficient on a
binary. An outer-approximation tangent of it (``a.p - g(p)``), a propagated activity, a
c-MIR or GMI right-hand side and the MILP presolve's running row side each lost ~1e-5 to
rounding, which is enough to force ``z = 0``: the solve certified 1 where the maximum is 2.

Validity is checked in exact rational arithmetic at the issue's witness, and every test
counts its checks (CLAUDE.md §6).
"""

from __future__ import annotations

from fractions import Fraction as F

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt._relax.tangent_rounding import tangent_rhs, tangent_slack
from discopt._tape_nlp_evaluator import make_evaluator

N = 301
Z, W = 299, 300


def _model(minimize=False, vector=False, nonlinear=True):
    m = Model()
    x = m.continuous("x", shape=(100,), lb=10000, ub=11250)
    t = m.continuous("t", shape=(99,), lb=1, ub=2)
    y = m.continuous("y", shape=(100,), lb=-10000, ub=-8750)
    z = m.binary("z")
    w = m.continuous("w", lb=-2, ub=1)
    row = 10000 * dm.sum(x) + 0.03 * dm.sum(t) + 10000 * dm.sum(y) + 0.03 * z
    m.subject_to(row <= 3.00001)
    if vector:  # one affine constraint spanning several evaluator rows
        m.subject_to(10000 * x + 10000 * y + 0.03 * z <= 0.03001)
    if nonlinear:
        m.subject_to(w**2 <= 2)
    if minimize:
        m.minimize(-(z + w))
    else:
        m.maximize(z + w)
    return m


def _witness():
    p = np.concatenate([np.full(100, 1e4), np.ones(99), np.full(100, -1e4), [1.0, 1.0]])
    assert p.shape == (N,)
    return p


def _excess(a, rhs, p) -> F:
    """Exact ``a.p - rhs``: positive means the row ``a.x <= rhs`` cuts ``p`` off."""
    lhs = sum((F(float(c)) * F(float(v)) for c, v in zip(a, p, strict=True) if c), F(0))
    return lhs - F(float(rhs))


def _box(ev):
    lb, ub = (np.array(b, dtype=float) for b in ev.variable_bounds)
    return lb, ub


def _anchors(lb, ub, k):
    rng = np.random.default_rng(2788)
    return [lb, ub, 0.5 * (lb + ub), *(rng.uniform(lb, ub) for _ in range(k))]


@pytest.mark.parametrize("vector", [False, True])
def test_affine_reductions_stay_exact_rows_in_the_master(vector):
    from discopt.solvers.oa import _decompose_model, _row_nonzeros

    m = _model(vector=vector)
    dec = _decompose_model(m)
    p, checks = _witness(), 0
    for row, rhs, sense in zip(
        dec.linear_A_rows, dec.linear_b_rows, dec.linear_senses, strict=True
    ):
        cols, vals, _n = _row_nonzeros(row)
        a = np.zeros(N)
        a[cols] = vals
        assert sense == "<="
        assert _excess(a, rhs, p) <= 0
        checks += 1
    assert checks == (101 if vector else 1)


def test_tangents_of_a_cancelling_row_admit_the_witness():
    """The tangent generator itself, on rows it is not allowed to treat as linear."""
    from discopt._relax.cutting_planes import generate_oa_cuts_from_evaluator_report

    m = Model()
    x = m.continuous("x", shape=(100,), lb=10000, ub=11250)
    y = m.continuous("y", shape=(100,), lb=-10000, ub=-8750)
    z = m.binary("z")
    m.subject_to(10000 * dm.sum(x) + 10000 * dm.sum(y) + 0.03 * z**2 <= 0.03001)
    m.minimize(-z)
    ev = make_evaluator(m)
    lb, ub = _box(ev)
    p = np.concatenate([np.full(100, 1e4), np.full(100, -1e4), [1.0]])
    checks = 0
    for anchor in _anchors(lb, ub, 40):
        report = generate_oa_cuts_from_evaluator_report(
            ev, anchor, constraint_senses=["<="], convex_mask=[True]
        )
        for cut in report.cuts:
            for a, rhs in cut.le_rows():
                assert _excess(a, rhs, p) <= 0
                checks += 1
    assert checks >= 20, checks


def test_an_equality_cut_carries_its_rounding_on_both_sides():
    from discopt._relax.cutting_planes import generate_oa_cut

    grad = np.array([1e4, -1e4, 0.03])
    p = np.array([11250.0, 11249.7, 0.3])
    cut = generate_oa_cut(grad, float(grad @ p) - 1.0, p, sense="==", slack=1e-6)
    (a_up, r_up), (a_lo, r_lo) = cut.le_rows()
    assert np.array_equal(a_up, -a_lo)
    assert 2e-6 <= r_up + r_lo <= 3e-6  # both slacks, plus the side's own rounding


@pytest.mark.parametrize(
    "engine", ["rust", pytest.param("highs", marks=pytest.mark.requires_highs)]
)
def test_every_root_cut_and_published_bound_admits_the_witness(monkeypatch, engine):
    import discopt._relax.cmir_cuts as cmir
    import discopt._relax.cover_cuts as cover
    import discopt.solvers._root_cuts as rc

    monkeypatch.setenv("DISCOPT_NLPBB_ROOT_CUTS_ENGINE", engine)
    m = _model()
    ev = make_evaluator(m)
    lb, ub = _box(ev)
    is_int = np.zeros(N, bool)
    is_int[Z] = True
    p, checks = _witness(), 0

    root = rc._RootLP(m, ev, lb, ub, is_int, is_int, True)
    for a, rhs in zip(root.A_le, root.b_le, strict=True):
        assert _excess(a, rhs, p) <= 0
        checks += 1
    assert np.all(root.lb_sep <= p) and np.all(p <= root.ub_sep)

    # The separators, handed every fractional value of ``z`` the LP could stop at.
    for zv in (0.05, 0.3334, 0.5, 0.9, 0.998):
        x = p.copy()
        x[Z] = zv
        for a, rhs in cmir.separate_cmir(
            root.A_le, root.b_le, x, root.lb_sep, root.ub_sep, is_int, duals=np.ones(1)
        ):
            assert _excess(a, rhs, p) <= 0
        for cols, rhs in cover.separate_cover_cuts(
            root.A_le, root.b_le, x, is_int, lb=root.lb_sep, ub=root.ub_sep
        ):
            assert sum(p[j] for j in cols) <= rhs
        checks += 1

    real = rc.separate_gmi

    def spy(*args, **kwargs):
        nonlocal checks
        cuts = real(*args, **kwargs)
        for a, rhs in cuts:
            assert _excess(a, rhs, p) <= 0
        checks += 1
        return cuts

    monkeypatch.setattr(rc, "separate_gmi", spy)
    res = rc.generate_root_cuts(m, ev, lb, ub, is_int, is_int)
    for a, rhs in res.cuts:
        assert _excess(a, rhs, p) <= 0
        checks += 1
    assert res.lp_bound is None or res.lp_bound >= 2.0
    assert checks >= 6, checks


def test_the_published_root_bound_is_a_dual_value_not_the_lp_vertex():
    """A primal vertex 0.1 short of the LP optimum must not become the bound."""
    import discopt.solvers._root_cuts as rc

    m = Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=4)
    k = m.integer("k", lb=0, ub=5)
    m.subject_to(x[0] + x[1] + k <= 6.5)
    m.maximize(x[0] + 2 * x[1] + k + 7)
    ev = make_evaluator(m)
    lb, ub = _box(ev)
    is_int = np.array([False, False, True])
    root = rc._RootLP(m, ev, lb, ub, is_int, np.zeros(3, bool), True)
    obj, _x, _d, _h = rc._solve_lp(root, [], [])
    assert obj == pytest.approx(17.5)
    root.last_obj += 0.1  # what an inaccurate vertex would have reported
    bound = rc._safe_lp_bound(root, [], [])
    assert bound is not None and 17.5 <= bound <= 17.5 + 1e-6


@pytest.mark.parametrize("minimize", [False, True])
@pytest.mark.parametrize("route", ["default", "nlp-bb"])
@pytest.mark.parametrize("gaps", [{}, {"gap_tolerance": 1e-4, "abs_gap_tolerance": 1e-6}])
def test_the_solve_recovers_the_optimum_with_no_bound_past_it(monkeypatch, minimize, route, gaps):
    if route == "nlp-bb":
        monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = _model(minimize).solve(threads=1, time_limit=10, **gaps)
    sign = -1.0 if minimize else 1.0
    assert sign * r.objective == pytest.approx(2.0, abs=1e-5)
    if r.bound is not None and r.bound_valid:
        assert sign * r.bound >= 2.0 - 1e-6


@pytest.mark.parametrize(
    "kw",
    [
        {"solver": "mip-nlp", "mip_nlp_method": "oa"},
        {"solver": "mip-nlp", "mip_nlp_method": "ecp"},
        {"solver": "mip-nlp", "mip_nlp_method": "lp_nlp_bb"},
        {"milp_backend": "native"},
    ],
    ids=lambda kw: kw.get("mip_nlp_method", "native-milp"),
)
def test_no_route_certifies_past_the_optimum(kw):
    """The explicit OA methods certified 1 through the MILP presolve, and so did a plain
    MILP on the native engine."""
    r = _model(nonlinear="milp_backend" not in kw).solve(time_limit=6, **kw)
    assert r.bound is None or r.bound >= 2.0 - 1e-6
    assert not (r.gap_certified and r.objective < 2.0 - 1e-4)


def test_an_affine_sum_objective_is_read_exactly():
    from discopt._relax.tangent_rounding import exact_affine_objective

    m = Model()
    x = m.continuous("x", shape=(50,), lb=1e4, ub=11250)
    y = m.continuous("y", shape=(50,), lb=-11250, ub=-1e4)
    m.minimize(10000 * dm.sum(x) + 10000 * dm.sum(y) + 0.25)
    ev = make_evaluator(m)
    got = exact_affine_objective(ev, m._objective.expression)
    assert got is not None
    c, c0 = got
    assert np.array_equal(c, np.full(100, 1e4)) and c0 == 0.25


def test_the_running_error_bound_covers_the_measured_error():
    """The cheap per-node bound against the error of value and slopes at 60 digits."""
    from decimal import Decimal as D
    from decimal import localcontext

    from discopt._relax.tangent_rounding import _RunningError

    m = Model()
    x = m.continuous("x", shape=(3,), lb=0.1, ub=2e4)
    body = 1e4 * x[0] - 1e4 * x[1] + dm.exp(1e-3 * x[2]) - dm.log(x[0]) + x[1] ** 2 / x[2]
    m.subject_to(body <= 0)
    m.minimize(x[0])
    ev = make_evaluator(m)
    run = _RunningError.compile(m._constraints[0].body, m)
    assert run is not None
    dist = np.array([2e4, 3e3, 50.0])
    rng = np.random.default_rng(1)
    measured = 0
    for _ in range(200):
        p = rng.uniform(0.1, 2e4, 3)
        val = float(ev.evaluate_constraints(p)[0])
        grad = np.asarray(ev.evaluate_jacobian(p))[0]
        with localcontext() as ctx:
            ctx.prec = 60
            a, b, c = (D(float(v)) for v in p)
            k, ex = D(1e-3), (D(1e-3) * c).exp()
            true = 10000 * a - 10000 * b + ex - a.ln() + b * b / c
            slopes = [10000 - 1 / a, -10000 + 2 * b / c, k * ex - b * b / (c * c)]
            err = abs(D(val) - true) + sum(
                abs(D(float(g)) - s) * D(float(d))
                for g, s, d in zip(grad, slopes, dist, strict=True)
            )
        bound = run.bound(p, dist)
        assert bound is not None and err <= D(bound)
        measured += err > 0
    assert measured >= 150, measured
    # Outside the region the first-order analysis describes there is no claim.
    assert run.bound(np.array([0.0, 1.0, 1.0]), dist) is None


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
def test_an_exact_tangent_at_an_integer_point_is_not_relaxed(sense):
    """``st_test1`` (optimum 0): HiGHS's row tolerance spends the whole absolute gap, so
    any slack on a tangent that did not round left the OA route uncertified."""
    m = Model()
    x = m.integer("x", shape=(2,), lb=-3, ub=3)
    body = 50 * x[0] * x[0] - 47.5 * x[0] + (x[1] - 2) ** 2 / 4
    getattr(m, sense)(body)
    ev = make_evaluator(m)
    for p in ([0.0, 0.0], [1.0, -3.0], [-2.0, 3.0]):
        p = np.array(p)
        f, g = float(ev.evaluate_objective(p)), np.asarray(ev.evaluate_gradient(p))
        assert tangent_slack(ev, None, p, f, g) == 0.0
        assert tangent_rhs(g, f, p)[1] == 0.0


def test_a_rounded_tangent_at_an_integer_point_is_charged_its_true_error():
    m = Model()
    x = m.integer("x", shape=(3,), lb=0, ub=9)
    m.minimize(0.1 * x[0] * x[0] + 0.7 * x[1] ** 3 - 1e8 * x[2] / 3)
    ev = make_evaluator(m)
    p, far = np.array([7.0, 3.0, 7.0]), np.array([7.0, 6.0, 7.0])  # longest box distances
    f, g = float(ev.evaluate_objective(p)), np.asarray(ev.evaluate_gradient(p))
    a, b, c = F(0.1), F(0.7), F(1e8)
    true_f = a * 49 + b * 27 - c * 7 / 3
    true_g = (2 * a * 7, 3 * b * 9, -c / 3)
    err = abs(true_f - F(f)) + sum(abs(t - F(float(v))) * int(d) for t, v, d in zip(true_g, g, far))
    slack = tangent_slack(ev, None, p, f, g)
    assert err > 0
    assert err <= F(slack) <= err * F(1.0 + 1e-12)
    rhs, rhs_err = tangent_rhs(g, f, p)
    dot = sum(F(float(v)) * int(q) for v, q in zip(g, p)) - F(f)
    assert abs(dot - F(rhs)) <= F(rhs_err)
