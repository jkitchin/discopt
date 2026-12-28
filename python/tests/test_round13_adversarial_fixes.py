"""Defects found by adversarial testing of the whole package, one section per layer."""

from __future__ import annotations

import dataclasses
import itertools
import json

import discopt.modeling as dm
import discopt.np as dnp
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import heuristics, result_io
from discopt._point_eval import evaluate_at
from discopt._relax.problem_classifier import (
    _extract_linear_coefficients,
    _extract_quadratic_coefficients,
    _NotLinearError,
)
from discopt.callbacks import CutResult, cut_result_to_dense
from discopt.decomposition import solve_benders, solve_gbd, solve_lagrangian
from discopt.export.nl import _NLWriter, _rust_nl_text, nl_column_order
from discopt.modeling.core import Constant, SolveResult
from discopt.modeling.gams_parser import parse_gams
from discopt.ro import EllipsoidalUncertaintySet, RobustCounterpart
from discopt.serialize import SerializationError


# ---------------------------------------------------------------- .nl export
@pytest.mark.parametrize("kinds", list(itertools.product("cbi", repeat=3)))
def test_the_two_nl_writers_order_nonlinear_binaries_and_integers_alike(kinds):
    m = dm.Model("order")
    make = {
        "c": lambda n: m.continuous(n, lb=-1, ub=2),
        "b": m.binary,
        "i": lambda n: m.integer(n, lb=-3, ub=4),
    }
    x = [make[k](f"x{j}") for j, k in enumerate(kinds)]
    free = m.integer("free", lb=0, ub=3)
    flag = m.binary("flag")
    m.minimize(x[0] * x[1] * x[2] + free + flag)
    m.subject_to(x[1] * x[2] + free - flag <= 3)
    m.subject_to(x[0] * x[1] >= -5)
    text = _rust_nl_text(m)
    assert text is not None and text == _NLWriter(m).write()
    assert sorted(nl_column_order(m).tolist()) == list(range(5))


# ------------------------------------------------------- robust optimisation
def _ellipsoid(Sigma, k=2):
    m = dm.Model("set")
    return EllipsoidalUncertaintySet(m.parameter("p", np.ones(k)), rho=1.0, Sigma=Sigma)


def test_a_singular_covariance_has_no_risk_in_its_null_space():
    rng = np.random.default_rng(0)
    for _ in range(200):
        k = int(rng.integers(2, 9))
        V = rng.integers(-4, 5, (k, int(rng.integers(1, k)))).astype(float)
        safe = np.linalg.svd(V.T)[2][-1]  # V' safe = 0, so safe' Sigma safe = 0
        L = _ellipsoid(V @ V.T, k).Sigma_sqrt
        assert np.allclose(L @ L.T, V @ V.T, atol=1e-12 * max(1.0, np.abs(V @ V.T).max()))
        assert np.linalg.norm(L.T @ safe) < 1e-10


def test_a_robust_row_that_is_tight_without_risk_keeps_its_only_points():
    m = dm.Model("tight")
    x = m.integer("x", shape=(2,), lb=[-2, -3], ub=[-1, 0])
    p = m.parameter("p", np.array([-1.0, -1.0]))
    m.maximize(-3 * x[0] - 3 * x[1])
    m.subject_to(p[0] * x[0] + p[1] * x[1] >= 4)
    # Its risk at (-2, -2) is 0. It was computed as 4e-8, which left no point.

    unc = EllipsoidalUncertaintySet(p, rho=1.0, Sigma=[[2.0, -2.0], [-2.0, 2.0]])
    RobustCounterpart(m, unc).formulate()
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(12.0)
    assert np.allclose(r.x["x"], [-2, -2])


@pytest.mark.parametrize(
    "Sigma, why",
    [
        ([[1.0, 0.9], [0.0, 1.0]], "symmetric"),
        ([[1.0, 2.0], [2.0, 1.0]], "semi-definite"),
        ([[-1.0, 0.0], [0.0, 1.0]], "semi-definite"),
        ([[0.0, 1.0], [1.0, 1.0]], "symmetric|semi-definite"),
        ([[1.0, np.nan], [np.nan, 1.0]], "finite"),
    ],
)
def test_a_matrix_that_is_no_covariance_is_refused(Sigma, why):
    with pytest.raises(ValueError, match=why):
        _ellipsoid(Sigma)


# ---------------------------------------------------------------------- MILP
@pytest.mark.parametrize(
    "a, rhs, feasible",
    [
        ((1, -3, 4), -3.1, False),
        ((4, -6, 8), 5, False),
        ((4, -6, 8), 6, True),
        ((0.5, 0.75, 1.25), 0.125, False),
    ],
)
def test_a_row_no_integers_can_meet_needs_no_search(a, rhs, feasible):
    m = dm.Model("gcd")
    x = [m.integer(f"x{j}", lb=-1000, ub=1000) for j in range(3)]
    m.subject_to(sum(c * v for c, v in zip(a, x)) == rhs)
    m.minimize(0 * x[0])
    r = m.solve(time_limit=20)
    assert r.status == ("optimal" if feasible else "infeasible")
    if not feasible:
        assert r.node_count == 0


# ----------------------------------------------------------------------- IIS
@pytest.mark.parametrize("objective", [lambda x: x * x, lambda x: dm.exp(x)])
def test_an_iis_does_not_depend_on_the_objective(objective):
    m = dm.Model("iis")
    x = m.integer("x", lb=0, ub=5)
    y = m.continuous("y", lb=0, ub=5)
    m.subject_to(x + y >= 8)
    m.subject_to(x - y >= 3)
    m.subject_to(x <= 4)
    m.minimize(objective(x))
    with_, without = (m.compute_iis(include_integrality=i) for i in (True, False))
    assert [str(c) for c in with_.constraints] == [str(c) for c in without.constraints]
    assert len(with_.constraints) == 2


# ----------------------------------------------------------- rows with arrays
def _lattice_max(c, feasible, box):
    points = np.array(list(itertools.product(*(range(lo, hi + 1) for lo, hi in box))), float)
    return max(p @ c for p in points if feasible(p[:-1], p[-1]))


TWO = np.array([1.0, 2.0])
ROWS = {
    "exp(x)[0] <= 3": lambda f, x, y: f.exp(x)[0] <= 3,
    "abs(x)[1] <= -1": lambda f, x, y: f.abs(x)[1] <= -1,
    "(x + y)[0] <= 3": lambda f, x, y: (x + y)[0] <= 3,
    "(x * y)[0] <= 3": lambda f, x, y: (x * y)[0] <= 3,
    "(2 * x + 1)[0] <= 3": lambda f, x, y: (2 * x + 1)[0] <= 3,
    "max(x, TWO)[0] - y <= 0": lambda f, x, y: f.maximum(x, TWO)[0] - y <= 0,
    "sum(exp(x)) <= 9": lambda f, x, y: f.sum(f.exp(x)) <= 9,
    "TWO @ x**2 + y <= 9": lambda f, x, y: TWO @ x**2 + y <= 9,
    "x**TWO <= 1": lambda f, x, y: x**TWO <= 1,
    "prod(x) <= 2": lambda f, x, y: f.prod(x) <= 2,
}


@pytest.mark.parametrize("method", ["big-m", "hull"])
@pytest.mark.parametrize("name", ROWS)
def test_an_index_or_a_vector_inside_a_disjunct_is_lowered_exactly(name, method):
    row = ROWS[name]
    m = dm.Model("disjunct")
    x, y = m.integer("x", shape=(2,), lb=0, ub=3), m.integer("y", lb=0, ub=3)
    m.either_or([[row(dm, x, y)], [x[1] >= 2, y <= 1]])
    m.maximize(x[0] + y)
    res = m.solve(gdp_method=method, time_limit=30)
    best = _lattice_max(
        np.array([1.0, 0.0, 1.0]),
        lambda x, y: np.all(row(np, x, y)) or (x[1] >= 2 and y <= 1),
        [(0, 3)] * 3,
    )
    assert (res.status, res.objective) == ("optimal", pytest.approx(best))


def test_if_else_takes_sums_products_norms_and_array_powers():
    values = [
        lambda f, x: f.sum(x),
        lambda f, x: TWO @ f.exp(x),
        lambda f, x: x @ x,
        lambda f, x: np.linalg.norm(x) if f is np else f.norm(x),
        lambda f, x: f.prod(x),
        lambda f, x: (x**TWO)[1],
    ]
    for value in values:
        m = dm.Model("value")
        x, y = m.integer("x", shape=(2,), lb=0, ub=3), m.integer("y", lb=0, ub=2)
        m.maximize(m.if_else(y >= 1.5, value(dm, x), 0.5) - 1.5 * x[0] - 2 * x[1] - y / 4)
        res = m.solve(time_limit=30)
        best = max(
            (value(np, np.array(p[:2], float)) if p[2] == 2 else 0.5)
            - (1.5 * p[0] + 2 * p[1] + p[2] / 4)
            for p in itertools.product(range(4), range(4), range(3))
        )
        assert (res.status, res.objective) == ("optimal", pytest.approx(best, abs=1e-5))


def test_a_big_m_covers_every_exponent_of_an_array():
    m = dm.Model("powers")
    x, y = m.integer("x", shape=(2,), lb=0, ub=3), m.integer("y", lb=0, ub=3)
    m.either_or([[x ** np.array([1.0, 3.0]) <= 1], [y <= 2]])
    m.maximize(x[0] + 2 * x[1] + y)
    assert m.solve(gdp_method="big-m", time_limit=30).objective == pytest.approx(11.0)


@pytest.mark.parametrize(
    "row",
    [
        lambda f, x, y: f.exp(0.3 * x * y) <= 37,
        lambda f, x, y: f.sqrt(x * y + 1) * x <= 9,
        lambda f, x, y: (x * y) ** 0.5 * x <= 9,
        lambda f, x, y: f.sin(x * y) ** 2 <= 0.99,
        lambda f, x, y: x / (1 + y * x) <= 0.4,
    ],
)
def test_a_vector_row_is_lifted_entry_by_entry(row, monkeypatch):
    """One scalar column stood for ``x * y`` with a vector ``x``, so its entries had to agree."""
    monkeypatch.setenv("DISCOPT_SPATIAL_CRATE", "0")
    m = dm.Model("vector")
    x, y = m.integer("x", shape=(2,), lb=0, ub=4), m.integer("y", lb=0, ub=3)
    m.subject_to(row(dm, x, y))
    m.subject_to(x >= 1)
    m.maximize(2 * x[0] - x[1] + 3 * y)
    best = _lattice_max(
        np.array([2.0, -1.0, 3.0]),
        lambda x, y: np.all(row(np, x, y)),
        [(1, 4), (1, 4), (0, 3)],
    )
    res = m.solve(time_limit=30)
    assert (res.status, res.objective) == ("optimal", pytest.approx(best))


# ------------------------------------------------- functions of constants only
T = np.array([0.3, 1.2, 2.0])


@pytest.mark.parametrize(
    "value",
    [
        lambda f, p: f.cos(T)[1],
        lambda f, p: f.exp(p),
        lambda f, p: f.sum(2.0**T),
        lambda f, p: f.maximum(p, 0.5),
        lambda f, p: f.exp(p) * p + 1,
    ],
)
def test_a_function_of_constants_is_a_number(value, monkeypatch):
    """Such a coefficient made a linear row nonlinear and a convex one unproven."""
    for crate in ("1", "0"):
        monkeypatch.setenv("DISCOPT_LINEAR_CRATE", crate)
        for kind in ("linear", "integer", "convex"):
            m = dm.Model("coefficient")
            x = m.continuous("x", shape=(3,), lb=0, ub=5)
            if kind == "integer":
                x = m.integer("k", shape=(3,), lb=0, ub=5)
            p = m.parameter("p", 0.7)
            c = float(value(np, 0.7))
            assert c > 0
            m.subject_to(value(dm, p) * dm.sum(x) >= c * 2.5)
            m.minimize(dm.sum(value(dm, p) * dm.exp(x)) if kind == "convex" else dm.sum(x))
            res = m.solve(time_limit=30)
            want = {"linear": 2.5, "integer": 3.0, "convex": 3 * c * np.exp(2.5 / 3)}[kind]
            assert (res.status, res.objective) == ("optimal", pytest.approx(want, rel=1e-5))
            assert "spatial" not in res.algorithm_route, (kind, res.algorithm_route)


def test_a_constant_that_is_not_finite_is_no_coefficient():
    m = dm.Model("nan")
    x = m.continuous("x", lb=-5, ub=5)
    p = m.parameter("p", -1.0)
    m.subject_to(dm.log(p) + x >= 1)
    m.minimize(x)
    assert m.solve(time_limit=5).objective is None


@pytest.mark.parametrize("solver", ["default", "ipopt", "amp"])
def test_an_array_of_exponents_solves(solver):
    if solver == "ipopt":
        pytest.importorskip("cyipopt")
    kw = {"ipopt": {"nlp_solver": "ipopt"}, "amp": {"solver": "amp"}}.get(solver, {})
    powers = np.array([2.0, 0.7, 3.0])
    for row, best in (
        (lambda x: dm.exp(x) + 2.0**powers <= 20, np.log(20 - 2.0**powers)),
        (lambda x: x**powers <= 3, 3 ** (1 / powers)),
    ):
        m = dm.Model("exponents")
        x = m.continuous("x", shape=(3,), lb=0.1, ub=5)
        m.subject_to(row(x))
        m.maximize(dm.sum(x) + dm.sum(Constant(powers) ** 2))
        res = m.solve(time_limit=20, **kw)
        assert res.objective == pytest.approx(best.sum() + (powers**2).sum(), rel=1e-4)


def test_arrays_of_reductions_and_reductions_of_products():
    square = np.array([[1.0, 2.0], [-1.0, 1.0]])
    values = [
        lambda f, x: np.max(square @ x),
        lambda f, x: np.min(square @ x) + np.mean(square @ x),
        lambda f, x: f.stack([f.sum(x), x @ x])[1] - f.concatenate([square @ x, x])[0],
        lambda f, x: (
            (np.linalg.norm if f is np else f.norm)(x[0:1])
            + (abs(x[1] - 1.0) if f is np else f.norm(x[1] - 1.0))
        ),
    ]
    for value in values:
        m = dm.Model("value")
        x = m.integer("x", shape=(2,), lb=-1, ub=2)
        m.maximize(value(dm, x))
        res = m.solve(time_limit=30)
        best = max(value(np, np.array(p, float)) for p in itertools.product(range(-1, 3), repeat=2))
        assert (res.status, res.objective) == ("optimal", pytest.approx(best, abs=1e-5))


def test_a_matrix_norm_of_expressions_is_the_matrix_norm():
    X = dm.Model("norm").continuous("X", shape=(2, 2), lb=-9, ub=9)
    entries = dnp.array([[X[0, 0], X[0, 1]], [X[1, 0], X[1, 1]]])
    for order in (1, 2, np.inf):
        with pytest.raises(NotImplementedError):
            dnp.linalg.norm(entries, order)


# ---------------------------------- a row of a matrix is not one of its entries
MATRIX_ROWS = {
    "M[1] >= 1": lambda x, M, u: M[1] >= 1,
    "M[0] * M[1] >= 1": lambda x, M, u: M[0] * M[1] >= 1,
    "exp(M[1]) >= 2": lambda x, M, u: dm.exp(M[1]) >= 2,
    "x[-1] >= 1": lambda x, M, u: x[-1] >= 1,
    "M[1, -1] >= 1": lambda x, M, u: M[1, -1] >= 1,
    "u[0] * x[1] >= 1": lambda x, M, u: u[0] * x[1] >= 1,
}


def _matrix_model():
    m = dm.Model("matrix")
    x = m.integer("x", shape=(2,), lb=-1, ub=2)
    M = m.binary("M", shape=(2, 2))
    u = m.integer("u", shape=(1,), lb=0, ub=2)
    m.minimize(dm.sum(x) + 1.5 * dm.sum(M) + 3 * u[0])
    return m, x, M, u


@pytest.mark.parametrize("name", MATRIX_ROWS)
def test_a_written_matrix_row_is_the_whole_row(name, tmp_path):
    m, *leaves = _matrix_model()
    m.subject_to(MATRIX_ROWS[name](*leaves))
    want = m.solve(time_limit=30).objective
    m.to_gams(tmp_path / "m.gms")
    # The writer behind ``block_structure_file=``, and where the Rust writer declines.
    (tmp_path / "m.nl").write_text(_NLWriter(m).write())
    for back in (dm.from_gams(tmp_path / "m.gms"), dm.from_nl(tmp_path / "m.nl")):
        assert back.solve(time_limit=30).objective == pytest.approx(want)


@pytest.mark.parametrize("fast", [True, False])
def test_a_rule_that_returns_a_matrix_row_constrains_the_whole_row(fast):
    m, _, M, _ = _matrix_model()
    m.constraint(m.set("I", [0, 1]), lambda i: M[i] >= 1, fast=fast)
    res = m.solve(time_limit=30)
    assert (res.status, res.objective) == ("optimal", pytest.approx(4 * 1.5 - 2))


def test_a_cut_term_names_one_element():
    m, x, M, _ = _matrix_model()
    cut = CutResult(terms=[(M[1, 0], 1.0), (x[-1], 2.0)], sense="<=", rhs=1.0)
    assert np.flatnonzero(cut_result_to_dense(cut, m)[0]).tolist() == [1, 4]
    with pytest.raises(ValueError, match="single scalar element"):
        cut_result_to_dense(CutResult(terms=[(M[1], 1.0)], sense="<=", rhs=1.0), m)


@pytest.mark.parametrize("order", [1, 2, 1.5, np.inf])
def test_a_saved_model_with_a_norm_loads(order):
    m = dm.Model("norm")
    x = m.continuous("x", shape=(3,), lb=0.0, ub=0.5)
    m.minimize(dm.norm(x - 1.0, order))
    back = dm.loads(dm.dumps(m))._objective.expression
    assert repr(back) == repr(m._objective.expression)
    with pytest.raises(SerializationError, match="normfro"):
        dm.loads(dm.dumps(m).replace(m._objective.expression.func_name, "normfro"))


@pytest.mark.parametrize("suffix", ["nl", "lp", "mps", "gms"])
def test_a_model_is_read_from_a_path_object(suffix, tmp_path):
    m = dm.Model("path")
    x = m.integer("x", lb=0, ub=3)
    m.minimize(-x)
    m.subject_to(2 * x <= 5)
    path = tmp_path / f"m.{suffix}"
    names = {"gms": "gams"}.get(suffix, suffix)
    getattr(m, f"to_{names}")(path)
    assert getattr(dm, f"from_{names}")(path).solve(time_limit=30).objective == pytest.approx(-2)


# ----------------------------------------------- broadcasting inside a sum
BROADCAST = {
    "sum(x + 1)": lambda x, X, y: dm.sum(x + 1),
    "sum(1 - x)": lambda x, X, y: dm.sum(1 - x),
    "sum(x + y)": lambda x, X, y: dm.sum(x + y),
    "sum(X + x)": lambda x, X, y: dm.sum(X + x),
    "sum((X - x[1]) / 2)": lambda x, X, y: dm.sum((X - x[1]) / 2),
    "sum(x[0] * y + X)": lambda x, X, y: dm.sum(x[0] * y + X),
    "sum(X + y ** 2)": lambda x, X, y: dm.sum(X + y**2),
    "sum(sum(X, axis=0) + X)": lambda x, X, y: dm.sum(dm.sum(X, axis=0) + X),
    "sum([x, X])": lambda x, X, y: dm.sum(dm.sum([x, X])),
    "sum([y, 1, X])": lambda x, X, y: dm.sum(dm.sum([y, 1.0, X])),
    "sum(C @ x + X)": lambda x, X, y: dm.sum(np.array([1.0, 2.0]) @ x + X),
}


def _broadcast_model():
    m = dm.Model("broadcast")
    x = m.integer("x", shape=(2,), lb=-1, ub=2)
    X = m.integer("X", shape=(2, 2), lb=-1, ub=1)
    y = m.integer("y", lb=0, ub=2)
    return m, x, X, y


@pytest.mark.parametrize("name", BROADCAST)
def test_the_coefficients_of_a_sum_count_a_broadcast_term_each_time(name):
    m, *leaves = _broadcast_model()
    expr = BROADCAST[name](*leaves)
    Q, c, const = _extract_quadratic_coefficients(expr, m, 7)
    linear = None
    try:
        linear = _extract_linear_coefficients(expr, m, 7)
    except _NotLinearError:
        assert np.any(Q)
    for z in np.random.default_rng(0).uniform(-1, 2, (5, 7)):
        want = pytest.approx(float(evaluate_at(expr, m, z)))
        assert z @ Q @ z / 2 + c @ z + const == want
        if linear is not None:
            assert linear[0] @ z + linear[1] == want


ARRAY_SUMS = {
    "sum(sum([x, X])) >= 3": lambda x, X, y: dm.sum(dm.sum([x, X])) >= 3,
    "sum([x, y]) <= 1": lambda x, X, y: dm.sum([x, y]) <= 1,
    "sum([x * y, -x]) ** 2 <= 1": lambda x, X, y: dm.sum([x * y, -x]) ** 2 <= 1,
    "sum([X @ x, x]) >= 1": lambda x, X, y: dm.sum([X @ x, x]) >= 1,
    "max(sum([x, y]), 1) <= 2": lambda x, X, y: dm.maximum(dm.sum([x, y]), 1) <= 2,
}


@pytest.mark.parametrize("name", ARRAY_SUMS)
@pytest.mark.parametrize("method", [None, "big-m", "hull"])
def test_a_sum_of_arrays_in_a_row_and_in_a_disjunct(name, method):
    points = np.array(
        list(itertools.product(range(-1, 3), range(-1, 3), *[range(-1, 2)] * 4, range(3)))
    )
    x, X, y = points[:, :2], points[:, 2:6].reshape(-1, 2, 2), points[:, 6:]
    entry = x[:, None, :] + X
    holds = {
        "sum(sum([x, X])) >= 3": entry.sum((1, 2)) >= 3,
        "sum([x, y]) <= 1": (x + y <= 1).all(1),
        "sum([x * y, -x]) ** 2 <= 1": ((x * y - x) ** 2 <= 1).all(1),
        "sum([X @ x, x]) >= 1": (np.einsum("nij,nj->ni", X, x) + x >= 1).all(1),
        "max(sum([x, y]), 1) <= 2": (np.maximum(x + y, 1) <= 2).all(1),
    }[name]
    cost = np.array([1, 2, 1, 1.5, 1, 1, -1])
    m, x, X, y = _broadcast_model()
    row = ARRAY_SUMS[name](x, X, y)
    m.minimize(x[0] + 2 * x[1] + dm.sum(cost[2:6].reshape(2, 2) * X) - y)
    if method is None:
        m.subject_to(row)
        res = m.solve(time_limit=30)
    else:
        m.either_or([[row], [row]])
        res = m.solve(time_limit=30, gdp_method=method)
    assert res.status == "optimal"
    assert res.objective == pytest.approx((points[holds] @ cost).min())


# ------------------------------------------------------------ index arrays
INDEX_ARRAYS = [
    np.s_[[0, 2]],
    np.s_[[-1, 0, 0]],
    np.s_[np.array([True, False, True])],
    np.s_[range(2)],
    np.s_[[2, 0], :],
    np.s_[:, [1]],
    np.s_[[0, 2], [1, 0]],
    np.s_[np.array([[0, 1], [2, 2]]), 1],
    np.s_[None, [1, 2], ..., 0],
]


@pytest.mark.parametrize("index", INDEX_ARRAYS, ids=str)
def test_an_index_array_reaches_the_rust_model(index):
    value = np.arange(6.0).reshape(3, 2)
    m = dm.Model("gather")
    x = m.continuous("x", shape=(3, 2), lb=-9, ub=9)
    m.minimize(dm.sum(x))
    m.subject_to((2 * x)[index] - x[index] - value[index] <= 0)
    text = _rust_nl_text(m)
    assert text is not None and text == _NLWriter(m).write()


@pytest.mark.requires_rust_solver
def test_the_rust_solver_takes_an_index_array():
    m = dm.Model("gather")
    x = m.integer("x", shape=(3,), lb=0, ub=[1, 2, 3])
    m.subject_to(x[[2, 0]] ** 2 <= 4)
    m.maximize(dm.sum(x[[0, 2]]) + 0.5 * x[1])
    res = m.solve(time_limit=30, solver="rust")
    assert (res.status, res.objective) == ("optimal", pytest.approx(4.0))


@pytest.mark.parametrize(
    "index",
    [
        np.s_[[0, 5], 0],
        np.s_[np.array([0, -4])],
        np.s_[:, [2]],
        np.s_[:, 2],
        np.s_[3, :],
        np.s_[np.array([True, False])],
        np.s_[0, 0, 0],
        np.s_[[0.0, 1.0]],
        "a",
    ],
    ids=str,
)
@pytest.mark.parametrize("base", ["variable", "parameter", "expression"])
def test_an_index_numpy_refuses_is_refused(index, base):
    m = dm.Model("index")
    x = m.continuous("x", shape=(3, 2), lb=0, ub=1)
    array = {"variable": x, "parameter": m.parameter("p", np.ones((3, 2))), "expression": 2 * x}
    with pytest.raises(IndexError):
        np.ones((3, 2))[index]
    with pytest.raises(IndexError):
        array[base][index]


@pytest.mark.parametrize("shape", [(2, 2), (2, 3, 2)])
def test_gams_bounds_of_a_variable_with_two_axes_of_one_length(shape, tmp_path):
    m = dm.Model("square")
    x = m.integer("x", shape=shape, lb=-2, ub=3)
    m.minimize(dm.sum(x))
    m.to_gams(tmp_path / "m.gms")
    back = dm.from_gams(tmp_path / "m.gms")._variables[0]
    assert (back.lb == x.lb).all() and (back.ub == x.ub).all()


# ------------------------------------------------------------ saved results
def test_a_saved_result_carries_every_field():
    kept = set(result_io._RESULT_KEYS) | result_io.NOT_CARRIED
    public = {f.name for f in dataclasses.fields(SolveResult) if not f.name.startswith("_")}
    assert public <= kept

    m = dm.Model("stopped")
    u = m.continuous("u", shape=(2,), lb=-5, ub=5)
    m.subject_to(dm.sum(u**2) == 1)
    m.subject_to(dm.sin(u[0]) == 3 * u[1])
    m.minimize(u[0])
    res = m.solve(solver="pounce", pounce_options={"max_iter": 1})
    assert res.x is None and res.last_iterate is not None
    res.root_bound, res.solver_stats = -2.5, {"n": 3, "t": 0.5, "name": "inf"}
    res.incumbent_verification_failed = True
    document = json.dumps(result_io.serialize_result(res), allow_nan=False)
    back = result_io.deserialize_result(json.loads(document))
    assert back.last_iterate["u"].tolist() == res.last_iterate["u"].tolist()
    for name in public - result_io.NOT_CARRIED - {"last_iterate"}:
        assert repr(getattr(back, name)) == repr(getattr(res, name)), name


# ----------------------------------------------------------- decomposition
def _two_blocks():
    m = dm.Model("blocks")
    x = m.integer("x", lb=0, ub=3)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to([2 * x <= 5, 3 * y <= 7], name="own")
    m.subject_to(x + y <= 3, name="link")
    m.maximize(2 * x + y)
    return m, x, y


@pytest.mark.parametrize("solve", [solve_benders, solve_gbd, solve_lagrangian])
def test_a_decomposition_refuses_an_option_it_does_not_have(solve):
    m, *_ = _two_blocks()
    with pytest.raises(TypeError, match="time_limt"):
        solve(m, time_limt=5)


def test_a_row_mark_that_marks_nothing_is_refused():
    m, x, _ = _two_blocks()
    for wrong in (m._constraints[:2], x, 3, None):
        with pytest.raises(TypeError, match="one Constraint"):
            m.mark_coupling(wrong)
        with pytest.raises(TypeError, match="one Constraint"):
            m.set_constraint_block(wrong, 0)
    m.mark_coupling("own")  # the rows are own_0 and own_1
    with pytest.raises(ValueError, match="no row named 'own'"):
        solve_lagrangian(m)


@pytest.mark.parametrize("mark", ["first_stage", "second_stage"])
def test_a_stage_of_an_unknown_variable_is_refused(mark):
    m, *_ = _two_blocks()
    getattr(m, mark)("z")
    with pytest.raises(ValueError, match="does not have: 'z'"):
        solve_benders(m)


# ------------------------------------------------------------------- files
def test_the_rhs_of_a_second_free_row_is_not_an_objective_constant(tmp_path):
    (tmp_path / "m.mps").write_text(
        "NAME t\nROWS\n N obj\n N free\n L c\nCOLUMNS\n x obj -1 c 1\n x free 5\n"
        "RHS\n r c 4 free 3\nENDATA\n"
    )
    res = dm.from_mps(tmp_path / "m.mps").solve()
    assert (res.status, res.objective) == ("optimal", pytest.approx(-4.0))


# ------------------------------------------------------------- abs, max, min
_KINK_A = np.array([[1.0, -0.5, 0.7], [0.3, 0.9, -1.2], [-0.8, 0.2, 0.4]])


def _kinks(x):
    """Convex functions of three variables with their kinks, by name."""
    a, b, c = (_KINK_A @ x)[0], (_KINK_A @ x)[1], (_KINK_A @ x)[2]
    return {
        "lasso": lambda f: 3 * f.sum(f.abs(x)),
        "of an array": lambda f: f.sum(f.abs(_KINK_A @ x - 0.4)),
        "in exp": lambda f: f.exp(f.abs(a) / 4),
        "squared": lambda f: f.abs(a) ** 2 + f.abs(b),
        "max of kinks": lambda f: f.maximum(f.abs(x[0]), f.maximum(b, f.abs(c - 0.3))),
        "max of a square": lambda f: f.maximum(b**2, a),
        "minus min": lambda f: -f.minimum(a - b**2, c),
    }


class _Numpy:
    sum, abs, exp, maximum, minimum = np.sum, np.abs, np.exp, np.maximum, np.minimum


# What the default path lost (2026-12-27): with no integer column, a sum of ``|.|`` over an
# array ends ``feasible`` on rust-convex (lasso: objective 1.46, bound -9.58; of an array:
# 1.10, bound -5.90), where main's removed Python convex-NLP route certified both. A lost
# certificate, not a wrong value. The other kinked forms certify (three on rust-spatial).
_KINK_LOST = pytest.mark.xfail(
    strict=True, reason="the crate does not certify a sum of |.| over an array"
)


def _kink_params():
    for name in sorted(_kinks(np.zeros(3))):
        for integers in (0, 1, 3):
            for sense in ("min", "max"):
                lost = integers == 0 and name in ("lasso", "of an array")
                yield pytest.param(name, integers, sense, marks=[_KINK_LOST] if lost else [])


@pytest.mark.parametrize("name,integers,sense", list(_kink_params()))
def test_a_convex_model_with_kinks_is_solved_as_a_convex_one(name, integers, sense):
    # Each ended in a spatial search after local solves that ran to 3,000 iterations.
    m = dm.Model("kinks")
    parts = []
    if integers:
        parts.append(m.integer("i", shape=(integers,), lb=-3, ub=3))
    if integers < 3:
        parts.append(m.continuous("c", shape=(3 - integers,), lb=-3, ub=3))
    E = np.eye(3)
    x = sum(E[:, k : k + p.size] @ p for k, p in zip([0, integers], parts))
    square = lambda x, f: f.sum((_KINK_A @ x - np.array([0.4, -0.7, 0.9])) ** 2)  # noqa: E731
    goal = square(x, dm) + _kinks(x)[name](dm)
    (m.minimize if sense == "min" else m.maximize)(goal if sense == "min" else -goal)
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert r.algorithm_route.startswith(("rust-convex", "rust-spatial"))

    def value(p):
        return square(p, np) + _kinks(p)[name](_Numpy)

    at = np.concatenate([np.ravel(r.x[p.name]) for p in parts])
    own = r.objective if sense == "min" else -r.objective
    assert value(at) == pytest.approx(own, abs=1e-6)
    # No point near it or anywhere on a grid is better.
    grid = np.linspace(-3, 3, 7)
    rng = np.random.default_rng(0)
    near = at + rng.normal(size=(200, 3)) * 0.05 * (np.arange(3) >= integers)
    for p in itertools.chain(itertools.product(grid, repeat=3), np.clip(near, -3, 3)):
        assert value(np.array(p)) >= own - 1e-4 * max(1.0, abs(own))


@pytest.mark.parametrize(
    "n_integer",
    [
        pytest.param(
            0,
            marks=pytest.mark.xfail(
                strict=True, reason="lost certificate: rust-convex ends feasible on 3|x|"
            ),
        ),
        1,
    ],
)
def test_the_multipliers_at_a_kink_are_those_of_a_solution(n_integer):
    m = dm.Model("priced")
    x, y = m.continuous("x", lb=-3, ub=3), m.continuous("y", lb=-3, ub=3)
    z = m.integer("z", shape=(n_integer,), lb=-3, ub=3) if n_integer else np.zeros(1)
    m.minimize(3 * dm.abs(x) + (y - 2) ** 2 + dm.sum((z - 1.0) ** 2))
    m.subject_to(y - x <= 1, name="row")
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and abs(r.x["x"]) < 1e-6
    # x = 0 and y = 1, where the objective falls by 2 per unit of the side.
    assert float(r.constraint_duals["row"]) == pytest.approx(2.0, abs=1e-4)
    assert set(r.constraint_duals) == {"row"}
    assert set(r.bound_duals_lower) <= {"x", "y", "z"}


def test_the_epigraph_form_is_of_the_same_function():
    from discopt._relax.nonsmooth_lift import complete_lifted_point, lift_nonsmooth_atoms
    from discopt.solver import _model_contains_nonsmooth_node

    m = dm.Model("lift")
    x = m.continuous("x", shape=(3,), lb=-3, ub=3)
    y = _KINK_A @ x - 0.4
    lifts = {
        "norm 1": dm.norm(y, 1),
        "norm inf": dm.norm(y, np.inf),
        "exp": dm.exp(dm.maximum(y[0], dm.abs(y[1]))),
        "sqrt": dm.sqrt(dm.abs(y[0])),
        "odd power": (dm.abs(y[0]) - 1) ** 3,
        "power": dm.sum(dm.abs(y) ** 1.5),
        "abs of abs": dm.abs(dm.abs(y[0]) + 1),
    }
    stays = {
        "log": dm.log(dm.maximum(y[0], y[1])),  # has no value where the maximum is below 0
        "square": (dm.abs(y[0]) - 1) ** 2,
        "minus": -dm.abs(y[0]),
        "sin": dm.sin(dm.abs(y[0])),
        "norm inf": -dm.norm(y, np.inf),
        "norm 1": -dm.norm(y, 1),
    }
    rng = np.random.default_rng(0)
    for name, goal in lifts.items():
        m.minimize(goal)
        lifted = lift_nonsmooth_atoms(m)
        assert not _model_contains_nonsmooth_node(lifted), name
        for p in rng.uniform(-3, 3, (20, 3)):
            q = complete_lifted_point(lifted, p)
            got = evaluate_at(lifted._objective.expression, lifted, q)
            assert got == pytest.approx(evaluate_at(goal, m, p), abs=1e-12), name
            for c in lifted._constraints:
                assert np.all(evaluate_at(c.body, lifted, q) <= 1e-12), name
    for name, goal in stays.items():
        m.minimize(goal)
        assert lift_nonsmooth_atoms(m) is m, name


@pytest.mark.requires_rust_solver
@pytest.mark.parametrize("form", ["rows", "matrix", "bulk"])
def test_the_local_solve_of_the_crate_takes_every_form_of_a_row(form):
    # Its answer was thrown away for a row ``A @ x`` and for ``add_linear_constraints``.
    m = dm.Model("rows")
    x = m.continuous("x", shape=(2,), lb=-5, ub=5)
    m.minimize(dm.sum((x - 2) ** 2))
    A, b = np.array([[1.0, 1.0], [1.0, -1.0]]), np.array([1.0, 1.0])
    if form == "rows":
        m.subject_to([A[0] @ x <= 1, A[1] @ x <= 1], name="cap")
    elif form == "matrix":
        m.subject_to(A @ x <= b, name="cap")
    else:
        m.add_linear_constraints(sp.csr_matrix(A), x, "<=", b, name="cap")
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and r.objective == pytest.approx(4.5, abs=1e-6)
    assert r.solver_stats["rust/class"] == "continuous"
    duals = r.constraint_duals
    both = duals["cap"] if form != "rows" else [duals["cap_0"], duals["cap_1"]]
    assert np.allclose(both, [3.0, 0.0], atol=1e-4)


def test_a_long_sum_with_kinks_is_solved():
    # Written with ``+`` it nests a level for each term, past Python's recursion limit.
    m = dm.Model("long")
    x = m.continuous("x", shape=(1200,), lb=-3, ub=3)
    goal = 0
    for i in range(1200):
        goal = goal + dm.abs(x[i]) + (x[i] - 1) ** 2
    m.minimize(goal)
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and r.algorithm_route.startswith("rust-convex")
    assert r.objective == pytest.approx(900.0, abs=1e-4)  # 3/4 for each, at 1/2


def test_the_epigraph_form_can_be_switched_off(monkeypatch):
    m = dm.Model("off")
    x = m.continuous("x", lb=-3, ub=3)
    m.minimize((x - 0.3) ** 2 + dm.abs(x))
    on = m.solve(time_limit=60)
    monkeypatch.setenv("DISCOPT_KINK_EPIGRAPH", "0")
    # The route is under test. To the end it takes 11 s: the next test has a value from it.
    off = m.solve(time_limit=1)
    assert on.objective == pytest.approx(0.09, abs=1e-6)
    assert off.bound is None or off.bound <= 0.09 + 1e-6


def test_the_columns_of_the_crate_can_be_switched_off(monkeypatch):
    """``max(x**2, exp(-x))`` is convex with a column, and is not seen to be without."""
    m = dm.Model("off")
    x = m.continuous("x", lb=-1, ub=2)
    m.minimize(dm.maximum(x**2, dm.exp(-x)))
    on = m.solve(time_limit=60, solver="rust")
    monkeypatch.setenv("DISCOPT_KINK_EPIGRAPH", "0")
    off = m.solve(time_limit=60, solver="rust")
    assert on.algorithm_route.endswith("convex") and not off.algorithm_route.endswith("convex")
    assert on.status == off.status == "optimal"
    at = 0.7034674224983917  # x**2 == exp(-x)
    assert on.objective == pytest.approx(at**2, abs=1e-6)
    assert off.objective == pytest.approx(at**2, abs=1e-4)


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
@pytest.mark.parametrize("bound", [0.0, None])
def test_a_term_lifted_the_wrong_way_is_no_certificate(sense, bound):
    """``t`` below ``|x|`` gives the lifted model a better objective than the declared one."""
    from discopt.modeling.core import SolveResult
    from discopt.solvers.mip_nlp import _unlift_result

    sign = 1 if sense == "minimize" else -1
    source, lifted = dm.Model("source"), dm.Model("lifted")
    getattr(source, sense)(sign * dm.abs(source.continuous("x", lb=-3, ub=3)))
    lifted.continuous("x", lb=-3, ub=3)
    t = lifted.continuous("t", lb=0, ub=3)
    getattr(lifted, sense)(sign * t)

    def unlifted(x, t, gap=1e-4):
        found = SolveResult(status="optimal", objective=sign * t, bound=bound, gap_certified=True)
        found.x = {"x": np.array(x), "t": np.array(t)}
        return _unlift_result(found, source, lifted, gap_tolerance=gap)

    with pytest.warns(RuntimeWarning, match="not certified"):
        r = unlifted(1.0, 0.0)
    assert (r.status, r.gap_certified, r.objective) == ("feasible", False, sign * 1.0)
    assert r.bound == bound  # it holds all the same
    for good in (unlifted(0.0, 0.0), unlifted(1e-9, 0.0)):
        assert good.status == "optimal" and good.gap_certified == (bound is not None)


def test_bulk_rows_have_multipliers_beside_an_integer():
    m = dm.Model("bulk")
    x = m.continuous("x", shape=(2,), lb=0, ub=5)
    z = m.integer("z", lb=0, ub=5)
    m.minimize(dm.sum(dm.exp(x)) + (z - 1.2) ** 2)
    m.add_linear_constraints(np.array([[1.0, 1.0]]), x, ">=", np.array([2.0]), name="need")
    m.subject_to(x[0] - x[1] <= 3)  # beside a row of the other kind
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    # e^x per unit of the side at x = (1, 1).
    assert abs(r.constraint_duals["need"][0]) == pytest.approx(np.e, abs=1e-3)


SUMS_BY_ELEMENT = {
    "rows": (lambda m, x, X: [dm.sum([x, X]) >= [5, 7]], lambda x, X: x * x + dm.sum(X**2), 26),
    "one side": (lambda m, x, X: [dm.sum([x, X]) >= 5], lambda x, X: x * x + dm.sum(X**2), 17),
    "square": (lambda m, x, X: [x + X[0] >= 2], lambda x, X: dm.sum(dm.sum([x, X]) ** 2), 8),
    "index": (
        lambda m, x, X: [x + X[0] >= 2],
        lambda x, X: dm.sum(lambda i: X * (i + 1) + x, over=range(2))[1],
        6,
    ),
}


@pytest.mark.parametrize("solver", [None, "rust"])
@pytest.mark.parametrize("name", SUMS_BY_ELEMENT)
def test_a_sum_of_arrays_reaches_the_solver_element_by_element(name, solver):
    """The sum node of the crate is one number, and ``dm.sum([x, X])`` has the shape of ``X``."""
    rows, goal, value = SUMS_BY_ELEMENT[name]
    m = dm.Model("sums")
    x, X = m.continuous("x", lb=0, ub=4), m.continuous("X", shape=(2,), lb=[1, 2], ub=4)
    m.subject_to(rows(m, x, X))
    m.minimize(goal(x, X))
    r = m.solve(time_limit=60, **({"solver": solver} if solver else {}))
    assert r.status == "optimal" and r.objective == pytest.approx(value, abs=1e-5)


# ------------------------------------------------ arrays made with dm.stack
@pytest.mark.parametrize("shape", [(3,), (2, 3)])
def test_the_functions_take_what_stack_returns(shape):
    m = dm.Model("stacked")
    v = [m.continuous(n, lb=0.1, ub=0.95) for n in "abc"]
    m.minimize(v[0])
    p = np.array([0.3, 0.7, 0.9])
    one, own = dm.stack(v), p
    if len(shape) == 2:
        one, own = dm.stack([one, one / 2]), np.stack([p, p / 2])
    norm = {"ord": 2} if len(shape) == 2 else {}
    cases = [
        *((getattr(dm, n), getattr(np, n)) for n in ("exp", "log", "sqrt", "sin", "tanh", "abs")),
        (dm.asin, np.arcsin),
        (dm.sum, np.sum),
        (lambda a: dm.sum(a, axis=0), lambda a: np.sum(a, axis=0)),
        (dm.prod, np.prod),
        (dm.norm, lambda a: np.linalg.norm(a, **norm)),
        (lambda a: dm.norm(a, 1), lambda a: np.linalg.norm(a, 1)),
        (lambda a: dm.maximum(a, 0.5, 1 - a), lambda a: np.maximum(np.maximum(a, 0.5), 1 - a)),
        (lambda a: dm.minimum(v[0], a), lambda a: np.minimum(p[0], a)),
        (lambda a: dm.atan2(a, v[1]), lambda a: np.arctan2(a, p[1])),
    ]
    for build, wanted in cases:
        got = build(one)
        if isinstance(got, np.ndarray):
            values = np.array([evaluate_at(e, m, p) for e in got.flat], float).reshape(got.shape)
        else:
            values = np.asarray(evaluate_at(got, m, p))
        assert values.shape == np.shape(wanted(own))
        assert np.allclose(values, wanted(own), rtol=1e-12)


# ------------------------------------------------------------------- SymPy
@pytest.mark.parametrize(
    "inside",
    [dm.sigmoid, dm.softplus, dm.log1p, dm.expm1, dm.xlogx, dm.log2, dm.log10],
    ids=lambda f: f.__name__,
)
def test_sympy_knows_that_the_added_functions_are_real(inside):
    pytest.importorskip("sympy")
    from discopt.symbolic import from_sympy, to_sympy

    m = dm.Model("sympy")
    x = m.continuous("x", lb=0.5, ub=2)
    m.minimize(x)
    # SymPy made exp(re(f(x))) of the first and could not simplify the second.
    f = inside(dm.exp(x))
    for expr in (dm.abs(dm.exp(f)), dm.sqrt(f**2)):
        back = from_sympy(*to_sympy(expr))
        for t in (0.6, 1.7):
            assert evaluate_at(back, m, [t]) == pytest.approx(evaluate_at(expr, m, [t]), rel=1e-12)


# ------------------------------------------ the rows of add_linear_constraints
@pytest.mark.requires_jax
def test_sensitivities_count_the_rows_of_add_linear_constraints():
    # The JAX evaluator told the solver that these rows are constant.
    from discopt._relax.differentiable import differentiable_solve, differentiable_solve_l3

    m = dm.Model("bulk")
    x = m.continuous("x", shape=(2,), lb=-5, ub=5)
    p = m.parameter("p", 1.5)
    m.minimize(dm.sum(x**2) + p * x[0])
    m.subject_to(x[0] - x[1] <= p)
    m.add_linear_constraints(np.array([[1.0, 1.0], [1.0, 0.0]]), x, ">=", np.array([1.0, -4.0]))
    # On the first row: x = (1/2 - p/4, 1/2 + p/4), with value 1/2 + p/2 - p**2/8.
    for solve in (dm.Model.solve, differentiable_solve, differentiable_solve_l3):
        r = solve(m)
        assert r.objective == pytest.approx(0.5 + 0.75 - 1.5**2 / 8, abs=1e-6)
        assert float(np.asarray(r.gradient(p))) == pytest.approx(0.5 - 1.5 / 4, abs=1e-5)


@pytest.mark.parametrize("solver", ["amp", "sgo"])
def test_a_named_solver_reads_the_rows_of_add_linear_constraints(solver):
    m = dm.Model("bulk")
    if solver == "amp":
        x = m.integer("x", shape=(3,), lb=-3, ub=3)
        m.minimize(np.array([2.0, -3.0, 1.0]) @ x)
        A, side, best = np.array([[1.0, -2.0, 1.0], [2.0, 1.0, 3.0]]), np.array([-5.0, 1.0]), -10.0
    else:
        x = m.integer("x", shape=(2,), lb=1, ub=9)
        m.minimize(1 / (x[0] * x[1]) - 0.01 * x[0])
        A, side, best = np.array([[1.0, 2.0]]), np.array([8.0]), 0.085
    m.add_linear_constraints(A, x, ">=" if solver == "amp" else "<=", side)
    r = m.solve(solver=solver, time_limit=30)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(best, abs=1e-4)


def test_infeasibility_is_proved_from_the_rows_of_add_linear_constraints():
    m = dm.Model("bulk")
    x = m.continuous("x", shape=(3,), lb=-5, ub=5)
    m.minimize(dm.sum(x**2))
    m.add_linear_constraints(np.array([[0.9, 0.4, 0.0]]), x, ">=", np.array([50.0]))
    # The search of this solver proves nothing: it used up its iterations.
    assert m.solve(solver="direct", time_limit=30).status == "infeasible"


def test_the_linear_rounding_heuristic_reads_the_rows_of_add_linear_constraints():
    m = dm.Model("bulk")
    x = m.binary("x", shape=(6,))
    m.minimize(dm.sum(x**2) - x[0])
    m.add_linear_constraints(np.ones((1, 6)), x, "==", np.array([3.0]))
    assert heuristics.linear_rounding(m, time_limit=30).status == "found"


@pytest.mark.parametrize(
    "text, value", [("2**3**2", 64), ("2**2**2**2", 256), ("-2**2**3", -64), ("2**(3**2)", 512)]
)
def test_gams_reads_powers_from_left_to_right(text, value):
    m = parse_gams(
        f"Variables z, x; x.lo=0; x.up=1; Equations o; o.. z =e= x + {text};"
        " Model m /all/; Solve m using lp minimizing z;"
    )
    assert m.solve().objective == pytest.approx(value)


# ------------------------------------------------- differential equations
def _decay(method, nfe=60):
    """x' = -x + sin t, x(0) = 1, with z = 2 x and a constant input, discretized and solved."""
    from discopt.dae import ContinuousSet, DAEBuilder, FDBuilder

    m = dm.Model("decay")
    if method in ("radau", "legendre"):
        b = DAEBuilder(m, ContinuousSet("t", bounds=(0, 1), nfe=4, ncp=3, scheme=method))
    else:
        b = FDBuilder(m, ContinuousSet("t", bounds=(0, 1), nfe=nfe), method=method)
    b.add_state("x", bounds=(-5, 5), initial=1.0)
    b.add_second_order_state("y", bounds=(-9, 9), initial=0.0, initial_velocity=0.0)
    b.add_algebraic("z", bounds=(-9, 9))
    b.add_control("u", bounds=(0.25, 0.25))
    b.set_ode(lambda t, s, a, c: {"x": -s["x"] + np.sin(t)})
    b.set_second_order_ode(lambda t, pos, vel, a, c: {"y": pos["x"]})
    b.set_algebraic(lambda t, s, a, c: {"z": a["z"] - 2 * s["x"]})
    b.discretize()
    return m, b


def _decayed(t):
    return 1.5 * np.exp(-t) + (np.sin(t) - np.cos(t)) / 2


@pytest.mark.parametrize("method", ["radau", "legendre", "backward", "forward", "central"])
def test_every_variable_of_a_differential_equation_can_be_read(method):
    # numpy functions of the time, an acceleration that depends on a first-order state,
    # and the values of an algebraic variable or a control were refused.
    m, b = _decay(method)
    m.minimize(0.0 * m._variables[0][(0,) * len(m._variables[0].shape)])
    r = m.solve(time_limit=60)
    assert r.x is not None
    slack = 1e-4 if method in ("radau", "legendre") else 0.03
    t, x = b.extract_solution(r, "x")
    assert np.allclose(x, _decayed(t), atol=slack)
    t, y = b.extract_solution(r, "y")
    # y'' = x with y(0) = y'(0) = 0.
    assert np.allclose(
        y, 1.5 * (np.exp(-t) - 1 + t) + (np.cos(t) - 1 - np.sin(t) + t) / 2, atol=slack
    )
    t, z = b.extract_solution(r, "z")
    assert t.shape == z.shape and np.allclose(z, 2 * _decayed(t), atol=2 * slack)
    t, u = b.extract_solution(r, "u")
    assert t.shape == u.shape == (b._cs.nfe,) and np.allclose(u, 0.25) and t[0] == 0

    # The same values in an expression: the squares are zero where they are met.
    at = np.array([0.13, 0.4, 0.97])
    flat = np.concatenate([np.ravel(r.value(v)) for v in m._variables])
    for name, values, atol in (("z", 2 * _decayed(at), 3 * slack), ("u", np.full(3, 0.25), 1e-9)):
        fit = b.least_squares(name, at, values)
        assert evaluate_at(fit, m, flat) <= 3 * atol**2 + 1e-12
        if hasattr(b, "evaluate_state"):
            assert np.allclose(b.evaluate_state(r, name, at), values, atol=atol)
            near = b.least_squares(name, b._node_times(name)[:, 0], np.zeros(4), interpolate=False)
            assert evaluate_at(near, m, flat) > 0.2


# ----------------------------------------------------------------- printing
def test_the_latex_of_an_expression_can_be_read():
    from discopt.modeling.latex import expr_to_latex

    m = dm.Model("latex")
    x, y = m.continuous("x", shape=(3,)), m.continuous("y", lb=0, ub=1)
    M = m.continuous("M", shape=(2, 4))
    texts = {
        (y**2) ** 3: r"(y^{2})^{3}",  # y^{2}^{3} is an error in LaTeX
        2.5e7**y: r"(2.5 \times 10^{7})^{y}",
        1e7**y: r"(10^{7})^{y}",
        (dm.sin(y) ** 2) ** y: r"(\sin^{2}(y))^{y}",
        x[-1]: "x_{2}",  # no element is called x_{-1}
        M[0, -1]: "M_{0,3}",
        M[..., -1]: r"M_{\ldots,3}",
        M[-1]: "M_{1}",
        x[np.array([0, -1])]: r"x_{\{0,2\}}",
        dm.sum([M[1, j - 4] ** 2 for j in range(4)]): r"\sum_{i=0}^{3} M_{1,i}^{2}",
    }
    for expr, text in texts.items():
        assert expr_to_latex(expr) == text


# ----------------------------------------------------------- the rest of iteration 10
@pytest.mark.requires_rust_solver
@pytest.mark.parametrize("kind", ["linear", "quadratic"])
def test_a_bulk_objective_on_a_scalar_variable_reaches_the_rust_solver(kind):
    # The cost vector of a scalar variable was an index of arity 1 into a rank-0 block.
    m = dm.Model("scalar")
    x = m.continuous("x", lb=-5, ub=5)
    if kind == "linear":
        m.add_linear_objective(np.array([1.0]), x)
        best = -5.0
    else:
        m.add_quadratic_objective(sp.csr_matrix([[2.0]]), np.array([-1.0]), x)
        best = -0.25
    r = m.solve(solver="rust", time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(best, abs=1e-6)


_T = np.array([0.25, 0.5, 1.0, 2.0])


def _fit(trajectory, states=(("x", {"bounds": (-9, 9)}),), rhs=None):
    from discopt.dae.fit import fit_trajectories

    m = dm.Model("fit")
    k = m.continuous("k", lb=0.1, ub=5)
    return m, fit_trajectories(
        m,
        trajectories=[trajectory],
        states=states,
        rhs=rhs or (lambda t, s, a, c: {"x": -k * s["x"]}),
        t_span=(0, 2),
        nfe=3,
        ncp=2,
    )


@pytest.mark.parametrize("interpolate", [True, False])
def test_weights_of_one_change_no_fit(interpolate):
    # Weights per observation interpolated whatever ``interpolate`` asked for.
    from discopt.dae.fit import Trajectory

    values = []
    for weights in (None, {"x": 1.0}, {"x": np.ones(4)}):
        m, fit = _fit(Trajectory(_T, {"x": np.exp(-_T)}, {"x": 1.0}, weights))
        point = np.random.default_rng(0).normal(size=sum(v.size for v in m._variables))
        values.append(float(evaluate_at(fit.least_squares(interpolate=interpolate), m, point)))
    assert np.allclose(values, values[0], rtol=1e-12)


@pytest.mark.parametrize("field", ["initial", "weights", "y_data"])
def test_a_misspelt_state_of_a_trajectory_is_refused(field):
    # The fit went on with a free initial condition, or with a weight of 1.
    from discopt.dae.fit import Trajectory

    given = {"y_data": {"x": np.exp(-_T)}, "initial": {"x": 1.0}, "weights": {"x": 2.0}}
    given[field] = {"X": given[field]["x"]}
    with pytest.raises(ValueError, match=rf"{field} names \['X'\]"):
        _fit(Trajectory(_T, **given))


def test_the_start_of_a_fit_takes_vector_states_and_unsorted_times():
    from discopt.dae.fit import Trajectory

    y = np.exp(-_T)
    _, fit = _fit(
        Trajectory(_T[::-1], {"x": y[::-1]}, {"x": 1.0, "v": np.array([1.0, 2.0])}),
        states=(("x", {"bounds": (-9, 9)}), ("v", {"n_components": 2, "bounds": (-9, 9)})),
        rhs=lambda t, s, a, c: {"x": -s["x"], "v": [-s["v"][0], -s["v"][1]]},
    )
    start = fit.warm_start()
    x, v = (start[fit.builders[0].get_state(name)] for name in ("x", "v"))
    assert np.allclose(v, [1.0, 2.0]) and v.shape == fit.builders[0].get_state("v").shape
    times = fit.builders[0]._element_points()
    assert np.allclose(x, np.interp(times, [0.0, *_T], [1.0, *y]))


def test_an_implicit_block_gets_every_entry_of_a_matrix_product():
    # ``A @ x`` has no ``.shape`` and passed for one number, so the row held for every
    # entry of it, and the solve certified a point of that smaller set.
    m = dm.Model("implicit")
    x = m.continuous("x", shape=(2,), lb=1, ub=2)
    v = dm.implicit_full_space(
        m, lambda u, v: [v[0] - 2 * u[0]], [np.eye(2) @ x], 1, bounds=(-9, 9)
    )
    m.minimize(v[0] - 3 * x[1])
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(-4.0, abs=1e-5)


_FIXED_QPLIB = """FIX
LIL
minimize
2
1
0.0
2
1 1.0
2 -1.0
0.0
2
1 1 1.0
1 2 1.0
1.79769313486232E+308
0.0
0
10.0
0
1.0
0
1.0
1
2 5.0
0.0
0
0.0
0
0.0
0
0
0
"""


def test_a_fixed_integer_of_a_qplib_file_stays_fixed(tmp_path):
    # An integer with both bounds at 1 counts as binary, and was built as a free one.
    from discopt.interfaces.qplib import from_qplib

    path = tmp_path / "fixed.qplib"
    path.write_text(_FIXED_QPLIB)
    r = from_qplib(str(path)).solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(-4.0, abs=1e-6)
