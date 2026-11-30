"""``discopt.optimize`` (scipy-style ``linprog``/``milp``/``qp``/``minimize``) and
``discopt.np`` (numpy that can build expressions).

The array functions are checked against scipy itself where scipy is exact (LP, MILP:
objective, point, slacks and LP marginals), and against enumeration or a closed form
where it is not (nonconvex QP, MINLP). Every argument form scipy accepts for bounds,
constraints and integrality is exercised, and every refusal is checked to be loud.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
import warnings

import numpy
import pytest
import scipy.optimize as so
import scipy.sparse as sp
from discopt import np as dnp
from discopt.modeling.core import Expression
from discopt.optimize import (
    OptimizeResult,
    QuadraticConstraint,
    TracingError,
    linprog,
    milp,
    minimize,
    qp,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _random_lp(seed: int):
    rng = numpy.random.default_rng(seed)
    n, m = 6, 4
    A = rng.normal(size=(m, n))
    x_feas = rng.uniform(0, 1, n)
    b = A @ x_feas + 0.5
    Ae = rng.normal(size=(2, n))
    be = Ae @ x_feas
    c = rng.normal(size=n)
    return c, A, b, Ae, be


# ─────────────────────────────── linprog ──────────────────────────────


@pytest.mark.smoke
@pytest.mark.parametrize("seed", range(4))
def test_linprog_matches_scipy_with_marginals(seed):
    c, A, b, Ae, be = _random_lp(seed)
    kw = dict(A_ub=A, b_ub=b, A_eq=Ae, b_eq=be, bounds=(0, 3))
    r = linprog(c, **kw)
    s = so.linprog(c, **kw)
    assert isinstance(r, OptimizeResult) and isinstance(r, so.OptimizeResult)
    assert r.success and r.status == 0 and r.gap_certified
    assert r.fun == pytest.approx(s.fun, abs=1e-7)
    numpy.testing.assert_allclose(r.x, s.x, atol=1e-6)
    numpy.testing.assert_allclose(r.slack, s.slack, atol=1e-6)
    numpy.testing.assert_allclose(r.con, s.con, atol=1e-6)
    # scipy's sign convention: marginal = d fun / d b.
    numpy.testing.assert_allclose(r.ineqlin.marginals, s.ineqlin.marginals, atol=1e-7)
    numpy.testing.assert_allclose(r.eqlin.marginals, s.eqlin.marginals, atol=1e-7)


@pytest.mark.smoke
def test_linprog_scipy_docstring_example():
    c = [-1, 4]
    A = [[-3, 1], [1, 2]]
    b = [6, 4]
    bounds = [(None, None), (-3, None)]
    r = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    assert r.fun == pytest.approx(-22.0)
    numpy.testing.assert_allclose(r.x, [10.0, -3.0], atol=1e-8)
    numpy.testing.assert_allclose(r.ineqlin.marginals, [0.0, -1.0], atol=1e-8)


@pytest.mark.smoke
def test_linprog_default_bounds_are_nonnegative():
    r = linprog([1.0, 1.0])
    assert r.fun == pytest.approx(0.0)
    assert (r.x >= -1e-9).all()


@pytest.mark.parametrize(
    "bounds",
    [
        (1, 3),
        [(1, 3), (1, 3)],
        numpy.array([[1, 3], [1, 3]]),
        so.Bounds([1, 1], [3, 3]),
        so.Bounds(1, 3),
    ],
)
@pytest.mark.smoke
def test_linprog_bound_forms(bounds):
    r = linprog([1.0, -1.0], bounds=bounds)
    assert r.fun == pytest.approx(-2.0)
    numpy.testing.assert_allclose(r.x, [1.0, 3.0], atol=1e-8)


@pytest.mark.smoke
def test_linprog_sparse_and_integrality_matches_scipy_milp():
    rng = numpy.random.default_rng(7)
    n, m = 8, 5
    A = rng.integers(-3, 6, size=(m, n)).astype(float)
    b = rng.uniform(5, 15, m)
    c = -rng.uniform(1, 5, n)
    integ = numpy.array([1, 0, 1, 1, 0, 1, 0, 1])
    s = so.milp(
        c,
        integrality=integ,
        bounds=so.Bounds(0, 4),
        constraints=so.LinearConstraint(A, -numpy.inf, b),
    )
    r = linprog(c, A_ub=sp.csr_matrix(A), b_ub=b, bounds=(0, 4), integrality=integ)
    assert r.status == 0 and r.fun == pytest.approx(s.fun, abs=1e-6)
    xi = r.x[integ == 1]
    numpy.testing.assert_allclose(xi, numpy.round(xi), atol=1e-6)
    assert (A @ r.x <= b + 1e-6).all()
    assert r.mip_node_count >= 0 and r.mip_dual_bound is not None


@pytest.mark.smoke
def test_linprog_infeasible_and_unbounded_codes():
    r = linprog([1, 1], A_ub=[[1, 1]], b_ub=[-1])
    assert (r.status, r.success, r.discopt_status) == (2, False, "infeasible")
    r = linprog([-1, 0])
    assert (r.status, r.success, r.discopt_status) == (3, False, "unbounded")


@pytest.mark.smoke
def test_linprog_refusals_are_loud():
    with pytest.raises(ValueError, match="legacy methods"):
        linprog([1.0], method="simplex")
    with pytest.raises(ValueError, match="option 'autoscale' is not supported"):
        linprog([1.0], options={"autoscale": True})
    with pytest.raises(NotImplementedError, match="callback"):
        linprog([1.0], callback=lambda r: None)
    with pytest.raises(NotImplementedError, match="semi-continuous"):
        linprog([1.0], integrality=[2])
    with pytest.raises(ValueError, match="together"):
        linprog([1.0], A_ub=[[1.0]])
    with pytest.raises(ValueError, match="columns"):
        linprog([1.0, 2.0], A_ub=[[1.0]], b_ub=[1.0])
    with pytest.raises(ValueError, match="NaN"):
        linprog([1.0], bounds=[(numpy.nan, 1.0)])


@pytest.mark.smoke
def test_linprog_options_reach_solve(capsys):
    import discopt.optimize as opt

    assert opt._options(
        {"time_limit": 30, "mip_rel_gap": 1e-6, "node_limit": 5, "presolve": True},
        opt._SOLVE_OPTIONS,
        "t",
    ) == {"time_limit": 30, "gap_tolerance": 1e-6, "max_nodes": 5}
    with pytest.raises(ValueError, match="presolve=False"):
        linprog([1.0], options={"presolve": False})
    # disp prints the log; it must not route to Model.solve(stream=True), which raises
    lp = dict(A_ub=[[-1.0, -1.0]], b_ub=[-1.0])
    linprog([1.0, 1.0], **lp)  # any first-call banner is printed here
    capsys.readouterr()
    linprog([1.0, 1.0], **lp, options={"disp": False})
    quiet = capsys.readouterr().out
    r = linprog([1.0, 1.0], **lp, options={"disp": True})
    loud = capsys.readouterr().out
    assert r.success and r.fun == pytest.approx(1.0)
    assert quiet == "" and loud.strip(), (quiet, loud)


# ─────────────────────────────── milp ─────────────────────────────────


@pytest.mark.smoke
def test_milp_scipy_docstring_example():
    c = -numpy.array([0, 1])
    A = numpy.array([[-1, 1], [3, 2], [2, 3]])
    b_u = numpy.array([1, 12, 12])
    b_l = numpy.full_like(b_u, -numpy.inf, dtype=float)
    cons = so.LinearConstraint(A, b_l, b_u)
    r = milp(c=c, constraints=cons, integrality=numpy.ones_like(c))
    s = so.milp(c=c, constraints=cons, integrality=numpy.ones_like(c))
    assert r.success and r.fun == pytest.approx(s.fun)
    assert r.fun == pytest.approx(-2.0)
    assert r.mip_gap == pytest.approx(0.0, abs=1e-4)


@pytest.mark.smoke
def test_milp_constraint_forms_agree():
    A1, A2 = numpy.array([[1.0, 2.0, 1.0]]), numpy.array([[3.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
    c = -numpy.array([3.0, 2.0, 4.0])
    forms = [
        [so.LinearConstraint(A1, -numpy.inf, 6), so.LinearConstraint(A2, 0, [9, 7])],
        [(A1, -numpy.inf, 6), (A2, 0, [9, 7])],
        [so.LinearConstraint(A1, -numpy.inf, 6), (sp.csr_matrix(A2), 0, [9, 7])],
    ]
    funs = [milp(c, integrality=[1, 0, 1], bounds=(0, 5), constraints=f).fun for f in forms]
    ref = so.milp(c, integrality=[1, 0, 1], bounds=so.Bounds(0, 5), constraints=forms[0]).fun
    assert funs == pytest.approx([ref] * 3, abs=1e-6)
    # a single (A, lb, ub) tuple, and an (l, u) bounds pair of arrays
    r = milp(
        c,
        integrality=1,
        bounds=(numpy.zeros(3), numpy.full(3, 5.0)),
        constraints=(A1, -numpy.inf, 6),
    )
    s = so.milp(c, integrality=1, bounds=so.Bounds(0, 5), constraints=(A1, -numpy.inf, 6))
    assert r.fun == pytest.approx(s.fun)


@pytest.mark.smoke
def test_milp_default_bounds_nonnegative_and_ranged_rows():
    # max x0 + x1 s.t. 1 <= x0 - x1 <= 1, x0 + x1 <= 5, integer  -> (3, 2)
    r = milp(
        -numpy.ones(2), integrality=1, constraints=[([[1, -1]], 1, 1), ([[1, 1]], -numpy.inf, 5)]
    )
    assert r.fun == pytest.approx(-5.0)
    numpy.testing.assert_allclose(r.x, [3.0, 2.0], atol=1e-6)


# ─────────────────────────────── qp ───────────────────────────────────


@pytest.mark.smoke
def test_qp_nonconvex_box_is_global():
    # min -||x||^2 on [-1, 2]^3: the far corner (2, 2, 2), -12. A local solver from
    # the centre would stop at a saddle; scipy has no global QP.
    r = qp(-2 * numpy.eye(3), bounds=[(-1, 2)] * 3)
    assert r.status == 0 and r.gap_certified
    assert r.fun == pytest.approx(-12.0, abs=1e-5)
    numpy.testing.assert_allclose(r.x, [2.0, 2.0, 2.0], atol=1e-4)


@pytest.mark.smoke
def test_miqp_matches_enumeration():
    P = numpy.array([[4.0, 1.0, 0.0], [1.0, 2.0, -1.0], [0.0, -1.0, 3.0]])
    q = numpy.array([-7.0, -3.0, 1.0])
    r = qp(P, q, bounds=[(-3, 3)] * 3, integrality=[1, 1, 1])
    best = min(
        0.5 * numpy.array(z) @ P @ numpy.array(z) + q @ numpy.array(z)
        for z in itertools.product(range(-3, 4), repeat=3)
    )
    assert r.fun == pytest.approx(best, abs=1e-6)


@pytest.mark.smoke
def test_qcqp_cross_term_closed_form():
    # min x0 + x1 s.t. x0^2 + x0 x1 + x1^2 <= 1  ->  -2/sqrt(3)
    P = numpy.array([[2.0, 1.0], [1.0, 2.0]])
    r = qp(numpy.zeros((2, 2)), [1, 1], constraints=[QuadraticConstraint(P, ub=1)], bounds=(-5, 5))
    assert r.status == 0 and r.gap_certified
    assert r.fun == pytest.approx(-2 / numpy.sqrt(3), abs=1e-6)


@pytest.mark.smoke
def test_qp_mixed_integrality_and_linear_rows():
    # one integer and one continuous column, a quadratic objective: the traced
    # vector + builder objective path.
    r = qp(
        numpy.diag([2.0, 2.0]),
        [-3.0, -5.2],
        A_ub=[[1, 1]],
        b_ub=[4],
        bounds=[(0, 5)] * 2,
        integrality=[1, 0],
    )
    # f = x0^2 - 3 x0 + x1^2 - 5.2 x1, x0 integer, x0 + x1 <= 4:
    # f(1, 2.6) = 1 - 3 + 6.76 - 13.52 = -8.76; f(2, 2) = 4 - 6 + 4 - 10.4 = -8.4.
    assert r.fun == pytest.approx(-8.76, abs=1e-6)
    numpy.testing.assert_allclose(r.x, [1.0, 2.6], atol=1e-5)


# ─────────────────────────────── minimize ─────────────────────────────


def _rastrigin(x):
    return dnp.sum(x**2 - 10 * dnp.cos(2 * dnp.pi * x)) + 10 * len(x)


@pytest.mark.smoke
def test_minimize_global_where_scipy_is_local():
    x0 = [2.2, -1.7]
    bnds = [(-5.12, 5.12)] * 2
    r = minimize(_rastrigin, x0=x0, bounds=bnds)
    s = so.minimize(_rastrigin, x0=x0, bounds=bnds)  # same function, plain arrays
    assert r.status == 0 and r.gap_certified
    assert r.fun == pytest.approx(0.0, abs=1e-6)
    assert s.fun > 1.0  # scipy's local search stops in a basin


@pytest.mark.smoke
def test_minimize_scipy_rosen_unchanged():
    r = minimize(so.rosen, x0=[0.5, 0.5], bounds=[(-2, 2)] * 2)
    assert r.status == 0 and r.fun == pytest.approx(0.0, abs=1e-6)
    numpy.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-3)


@pytest.mark.smoke
def test_minimize_minlp_all_constraint_kinds():
    def obj(x, a):
        return (x[0] - a) ** 2 + dnp.exp(0.5 * x[1]) - x[2] * x[1]

    cons = [
        {"type": "ineq", "fun": lambda x: 4 - x[0] - x[1] - x[2]},
        so.NonlinearConstraint(lambda x: x[0] * x[1], -numpy.inf, 2.0),
        so.LinearConstraint([[1, -1, 0]], -1, 1),
    ]
    r = minimize(
        obj, x0=[1, 1, 1], args=(2.6,), bounds=[(0, 4)] * 3, constraints=cons, integrality=[1, 1, 0]
    )
    assert r.status == 0 and r.gap_certified
    x = r.x
    assert x[0] == pytest.approx(round(x[0]), abs=1e-6) and x[1] == pytest.approx(
        round(x[1]), abs=1e-6
    )
    assert 4 - x.sum() >= -1e-6 and x[0] * x[1] <= 2 + 1e-6 and abs(x[0] - x[1]) <= 1 + 1e-6
    # enumeration over the integers; the continuous x2 is linear in the objective
    # with coefficient -x1 <= 0, so it sits at its largest feasible value.
    best = numpy.inf
    for i, j in itertools.product(range(5), repeat=2):
        if i * j > 2 or abs(i - j) > 1:
            continue
        x2 = min(4.0, 4.0 - i - j)
        if x2 < 0:
            continue
        best = min(best, (i - 2.6) ** 2 + numpy.exp(0.5 * j) - x2 * j)
    assert r.fun == pytest.approx(best, abs=1e-5)
    assert r.mip_node_count >= 0


@pytest.mark.smoke
def test_minimize_vector_equality_and_size_from_n():
    r = minimize(
        lambda x: x @ x,
        x0=numpy.ones(3),
        constraints={"type": "eq", "fun": lambda x: numpy.array([[1, 1, 1]]) @ x - 3},
    )
    assert r.fun == pytest.approx(3.0, abs=1e-6)
    r = minimize(lambda x: x[0] ** 2 + x[1], n=2, bounds=[(-1, 1), (0, 3)], integrality=1)
    assert r.fun == pytest.approx(0.0) and r.status == 0


@pytest.mark.smoke
def test_minimize_local_method_is_uncertified():
    r = minimize(_rastrigin, x0=[2.2, -1.7], bounds=[(-5.12, 5.12)] * 2, method="SLSQP")
    assert r.discopt_status == "local_optimal" and r.success and not r.gap_certified
    with pytest.raises(ValueError, match="integer"):
        minimize(_rastrigin, x0=[0.0], method="SLSQP", integrality=[1], bounds=[(-1, 1)])


@pytest.mark.smoke
def test_minimize_tracing_errors_name_the_fix():
    with pytest.raises(TracingError, match="import discopt.np as np"):
        minimize(lambda x: numpy.exp(x[0]) + x[1] ** 2, x0=[1.0, 1.0], bounds=[(-1, 2)] * 2)
    with pytest.raises(TracingError, match="value"):
        minimize(lambda x: x[0] if x[0] > 0 else -x[0], x0=[1.0], bounds=[(-1, 2)])
    with pytest.raises(TracingError, match="value"):
        minimize(lambda x: float(x[0]), x0=[1.0], bounds=[(-1, 2)])
    assert issubclass(TracingError, TypeError)


@pytest.mark.smoke
def test_minimize_refusals_are_loud():
    f = lambda x: x @ x  # noqa: E731
    with pytest.raises(NotImplementedError, match="tol"):
        minimize(f, x0=[1.0], tol=1e-8)
    with pytest.raises(NotImplementedError, match="callback"):
        minimize(f, x0=[1.0], callback=print)
    with pytest.raises(ValueError, match="number of variables"):
        minimize(f)
    with pytest.raises(ValueError, match="unknown method"):
        minimize(f, x0=[1.0], method="annealing")
    with pytest.raises(ValueError, match="unknown keys"):
        minimize(f, x0=[1.0], constraints={"type": "ineq", "fun": f, "kind": 1})


@pytest.mark.smoke
def test_minimize_blackbox_needs_derivatives_and_is_uncertified():
    fb = lambda x: float(numpy.sum((x - 1.5) ** 2))  # noqa: E731
    with pytest.raises(ValueError, match="gradient"):
        minimize(fb, x0=[0.0, 0.0], bounds=[(-3, 3)] * 2, blackbox=True)
    r = minimize(
        fb,
        x0=[0.0, 0.0],
        jac=lambda x: 2 * (x - 1.5),
        hess=lambda x: 2 * numpy.eye(len(x)),
        bounds=[(-3, 3)] * 2,
        blackbox=True,
    )
    numpy.testing.assert_allclose(r.x, [1.5, 1.5], atol=1e-5)
    assert not r.gap_certified and r.discopt_status != "optimal"


@pytest.mark.smoke
def test_minimize_x0_is_opt_in_warm_start():
    r = minimize(lambda x: (x[0] - 1) ** 2, x0=[3.0], bounds=[(-2, 4)], use_x0=True)
    assert r.fun == pytest.approx(0.0, abs=1e-8)
    with pytest.raises(ValueError, match="disagrees"):
        minimize(lambda x: x[0] ** 2, x0=[1.0, 2.0, 3.0], n=2)


# ─────────────────────────────── discopt.np ───────────────────────────


@pytest.mark.unit
def test_np_dispatch_numbers_and_expressions():
    import discopt.modeling as dm

    v = numpy.array([0.3, -1.2, 2.0])
    for name in ("exp", "sin", "arctan", "tanh", "abs", "square", "expm1", "sqrt"):
        arg = numpy.abs(v) if name == "sqrt" else v
        numpy.testing.assert_allclose(getattr(dnp, name)(arg), getattr(numpy, name)(arg))
    assert dnp.sum(v) == pytest.approx(v.sum())
    assert dnp.linalg.norm(v) == pytest.approx(numpy.linalg.norm(v))
    assert dnp.pi == numpy.pi and dnp.zeros is numpy.zeros

    m = dm.Model()
    x = m.continuous("x", 3, lb=-2, ub=2)
    for expr in (
        dnp.exp(x),
        dnp.sum(dnp.sin(x)),
        dnp.linalg.norm(x - 1.0),
        dnp.max(x),
        dnp.hypot(x[0], 2.0),
        dnp.mean(x**2),
    ):
        assert isinstance(expr, Expression)
    # an object array of scalar expressions is handled elementwise
    obj = numpy.array([x[0], x[1]], dtype=object)
    assert dnp.exp(obj).shape == (2,)
    assert isinstance(dnp.linalg.norm(obj), Expression)
    with pytest.raises(NotImplementedError, match="axis"):
        dnp.max(x, axis=0)


@pytest.mark.smoke
def test_np_function_gives_same_value_both_ways():
    def f(x):
        # (``dnp.max`` is left to the dispatch test: a ``maximum`` objective solves
        # in ~30 s even at n = 2, measured 2026-11-29.)
        return dnp.sum(dnp.exp(0.2 * x) - x) + dnp.linalg.norm(x - 1.0)

    r = minimize(f, n=3, bounds=[(-2, 2)] * 3)
    assert r.status == 0
    assert f(r.x) == pytest.approx(r.fun, abs=1e-6)


# ─────────────────────────────── packaging ────────────────────────────


@pytest.mark.unit
def test_top_level_names_are_lazy():
    code = (
        "import sys, discopt\n"
        "assert 'discopt.optimize' not in sys.modules\n"
        "assert discopt.linprog is discopt.optimize.linprog\n"
        "assert discopt.minimize is discopt.optimize.minimize\n"
        "assert discopt.np.exp is not None\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("ok")


def test_no_warnings_escape_on_a_plain_lp():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        linprog([1.0, 2.0], A_ub=[[-1.0, -1.0]], b_ub=[-1.0])


@pytest.mark.smoke
def test_minimize_blackbox_constraint_uses_its_jac():
    # min (x0-2)^2 + (x1-2)^2 s.t. 1 - x0^2 - x1^2 >= 0  ->  (1/sqrt2, 1/sqrt2)
    con = {
        "type": "ineq",
        "fun": lambda x: numpy.array([1.0 - x[0] ** 2 - x[1] ** 2]),
        "jac": lambda x: numpy.array([[-2.0 * x[0], -2.0 * x[1]]]),
        "hess": lambda x: numpy.array([-2.0 * numpy.eye(2)]),
    }
    r = minimize(
        lambda x: float((x[0] - 2) ** 2 + (x[1] - 2) ** 2),
        x0=[0.1, 0.1],
        jac=lambda x: numpy.array([2 * (x[0] - 2), 2 * (x[1] - 2)]),
        hess=lambda x: 2 * numpy.eye(2),
        bounds=[(-2, 2)] * 2,
        constraints=con,
        blackbox=True,
    )
    numpy.testing.assert_allclose(r.x, [2**-0.5, 2**-0.5], atol=1e-4)
    assert not r.gap_certified
    # scipy's NonlinearConstraint form, with its Lagrangian hess(x, v)
    nlc = so.NonlinearConstraint(
        lambda x: numpy.array([1.0 - x[0] ** 2 - x[1] ** 2]),
        0,
        numpy.inf,
        jac=lambda x: numpy.array([[-2.0 * x[0], -2.0 * x[1]]]),
        hess=lambda x, v: -2.0 * v[0] * numpy.eye(2),
    )
    r2 = minimize(
        lambda x: float((x[0] - 2) ** 2 + (x[1] - 2) ** 2),
        x0=[0.1, 0.1],
        jac=lambda x: numpy.array([2 * (x[0] - 2), 2 * (x[1] - 2)]),
        hess=lambda x: 2 * numpy.eye(2),
        bounds=[(-2, 2)] * 2,
        constraints=nlc,
        blackbox=True,
    )
    numpy.testing.assert_allclose(r2.x, r.x, atol=1e-5)
    with pytest.raises(ValueError, match="second derivatives"):
        minimize(
            lambda x: float(x[0] ** 2),
            x0=[0.1],
            jac=lambda x: 2 * x,
            bounds=[(-1, 1)],
            blackbox=True,
        )
    with pytest.raises(ValueError, match="analytic jac"):
        minimize(
            lambda x: float(x[0]),
            x0=[0.1],
            jac=lambda x: numpy.ones(1),
            constraints=so.NonlinearConstraint(lambda x: x[0], 0, 1),
            blackbox=True,
        )


# ─────────────────────────────── review fixes (PR 2392) ───────────────


@pytest.mark.unit
def test_np_norm_of_matrix_is_frobenius_like_numpy():
    import discopt.modeling as dm

    m = dm.Model()
    X = m.continuous("X", (2, 2), lb=-5, ub=5)
    expr = dnp.linalg.norm(X)
    assert "norm2" not in repr(expr)  # not the spectral-norm atom
    m.subject_to(X == numpy.array([[1.0, 2.0], [3.0, 4.0]]))
    m.minimize(expr)
    r = m.solve()
    frob = numpy.linalg.norm(numpy.array([[1.0, 2.0], [3.0, 4.0]]))
    assert r.objective == pytest.approx(frob, abs=1e-6)  # 5.4772, spectral is 5.4650
    with pytest.raises(NotImplementedError, match="Frobenius"):
        dnp.linalg.norm(X, 1)


@pytest.mark.smoke
def test_np_norm_of_matrix_ord2_is_spectral_like_numpy():
    import discopt.modeling as dm

    A = numpy.array([[1.0, 2.0], [3.0, 4.0]])
    m = dm.Model()
    X = m.continuous("X", (2, 2), lb=-5, ub=5)
    m.subject_to(X == A)
    m.minimize(dnp.linalg.norm(X, 2))
    r = m.solve()
    assert r.objective == pytest.approx(numpy.linalg.norm(A, 2), abs=1e-6)  # 5.4650


@pytest.mark.smoke
def test_local_method_starts_from_x0_like_scipy():
    def f(v):
        return (v[0] ** 2 - 1) ** 2 + 0.1 * v[0]

    r = minimize(f, x0=[0.9], bounds=[(-2, 2)], method="SLSQP")
    s = so.minimize(f, x0=[0.9], bounds=[(-2, 2)], method="SLSQP")
    assert s.x[0] > 0  # scipy stays in the basin it starts in
    # the stationary point of that basin: the root of f' = 4v^3 - 4v + 0.1 near 1
    # (scipy's SLSQP stops ~2e-4 short of it at its default tolerance)
    v_star = max(r_.real for r_ in numpy.roots([4.0, 0.0, -4.0, 0.1]) if abs(r_.imag) < 1e-12)
    assert r.x[0] == pytest.approx(v_star, abs=1e-6)
    assert s.x[0] == pytest.approx(v_star, abs=1e-3)
    assert r.discopt_status == "local_optimal" and not r.gap_certified


@pytest.mark.smoke
def test_local_method_refuses_tree_options_and_maps_maxiter():
    f = lambda v: (v[0] ** 2 - 1) ** 2 + 0.1 * v[0]  # noqa: E731
    for opt in ({"node_limit": 5}, {"mip_rel_gap": 1e-6}):
        with pytest.raises(ValueError, match="not supported"):
            minimize(f, x0=[0.9], bounds=[(-2, 2)], method="SLSQP", options=opt)
    runs = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # nothing may be silently ignored
        for cap in (1, 3, None):
            opts = {} if cap is None else {"maxiter": cap}
            runs[cap] = minimize(f, x0=[0.9], bounds=[(-2, 2)], method="SLSQP", options=opts)
    # the cap reaches the solver: capped runs stop on a limit, at different points,
    # and the uncapped run converges
    assert runs[1].discopt_status == runs[3].discopt_status == "local_limit"
    assert runs[None].discopt_status == "local_optimal"
    assert abs(runs[1].x[0] - runs[3].x[0]) > 1e-4
    # the POUNCE NLP arm records no iteration count: nit is None, not a fake 0
    assert all(r.nit is None for r in runs.values())


@pytest.mark.smoke
def test_qp_single_constraint_tuple_is_unwrapped():
    A = numpy.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 2.0]])
    r = qp(numpy.eye(2), [-4.0, -4.0], constraints=(A, -numpy.inf, [2.0, 1.0, 3.0]))
    s = qp(numpy.eye(2), [-4.0, -4.0], constraints=[so.LinearConstraint(A, -numpy.inf, [2, 1, 3])])
    assert r.fun == pytest.approx(s.fun, abs=1e-7)
    assert (A @ r.x <= [2 + 1e-7, 1 + 1e-7, 3 + 1e-7]).all()


@pytest.mark.smoke
@pytest.mark.parametrize("bounds", [[(0, 5)], numpy.array([0.0, 5.0]), [[0, 5]]])
def test_linprog_broadcasts_a_single_pair_like_scipy(bounds):
    r = linprog([1.0, -1.0, 1.0], bounds=bounds)
    s = so.linprog([1.0, -1.0, 1.0], bounds=bounds)
    assert r.fun == pytest.approx(s.fun) == pytest.approx(-5.0)


@pytest.mark.smoke
def test_math_module_call_gets_a_tracing_hint():
    import math

    with pytest.raises(TracingError, match="math"):
        minimize(lambda x: math.exp(x[0]), x0=[0.0], bounds=[(-1, 1)])
