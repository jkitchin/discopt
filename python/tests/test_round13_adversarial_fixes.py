"""Defects found by adversarial testing of the whole package, one section per layer."""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import discopt.np as dnp
import numpy as np
import pytest
from discopt.callbacks import CutResult, cut_result_to_dense
from discopt.export.nl import _NLWriter, _rust_nl_text, nl_column_order
from discopt.modeling.core import Constant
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
        lambda f, x: (np.linalg.norm if f is np else f.norm)(x[0:1])
        + (abs(x[1] - 1.0) if f is np else f.norm(x[1] - 1.0)),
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
