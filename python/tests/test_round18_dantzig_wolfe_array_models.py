"""Adversarial round 18: Dantzig-Wolfe refused models written with arrays.

``read_rows`` had two readers. One does not know ``c @ x``; the other reads whole rows and
the whole objective only, and not a ``@`` over a one-element array. So ``c @ y`` next to a
nonlinear objective term, ``dm.sum(x) - x <= 3`` and ``[2.0] @ w`` were called nonlinear.
Pricing then refused every array operation in a nonlinear row or term, ``dm.sum(x**2)``
included, and its advice to write that term elementwise did not help.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.decomposition.dantzig_wolfe.problem import objective_pairs, read_rows, scalar_form
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.smoke

C = np.array([1.0, 2.5])


def _model(cost=None, row=None):
    m = dm.Model()
    ys = [m.integer(f"y{i}", shape=(2,), lb=0, ub=6) for i in range(3)]
    for y in ys:
        m.subject_to(2 * y[0] + 3 * y[1] <= 11)
        if row is not None:
            m.subject_to(row(y))
    m.subject_to(sum(y[0] + 2 * y[1] for y in ys) <= 9, name="link")
    m.mark_coupling("link")
    m.maximize(sum(C @ y if cost is None else C @ y - cost(y) for y in ys))
    return m


def _agrees(build):
    ref = build().solve(time_limit=30)
    m = build()
    res = m.solve(decomposition="dantzig_wolfe", time_limit=30)
    assert ref.status == res.status == "optimal"
    assert res.gap_certified and "branch-price-and-cut" in res.algorithm_route
    assert res.objective == pytest.approx(ref.objective, abs=1e-5, rel=2e-4)
    x = np.concatenate([np.ravel(res.x[v.name]) for v in m._variables])
    assert verify_point(m, x).ok


@pytest.mark.parametrize(
    "cost",
    [
        lambda y: 0.1 * (y[0] ** 2 + y[1] ** 2),
        lambda y: 0.1 * dm.sum(y**2),
        lambda y: 0.1 * (y @ y),
        lambda y: 0.1 * dm.norm(y),
        lambda y: 0.1 * dm.exp(0.2 * y)[1],
        lambda y: 0.1 * dm.prod(y + 1),
    ],
    ids=["elementwise", "sum", "matmul", "norm", "index", "prod"],
)
def test_nonlinear_cost_next_to_an_array_linear_one(cost):
    _agrees(lambda: _model(cost=cost))


@pytest.mark.parametrize(
    "row",
    [
        lambda y: dm.sum(y * y) <= 8,
        lambda y: y @ y <= 8,
        lambda y: dm.norm(y) <= 2.5,
        lambda y: dm.sum(dm.exp(0.3 * y)) <= 4,
        lambda y: y.max() + dm.sum(y**2) <= 9,
    ],
    ids=["sum", "matmul", "norm", "exp", "max"],
)
def test_nonlinear_array_row_in_a_block(row):
    _agrees(lambda: _model(row=row))


def _array_rows(n=3):
    m = dm.Model()
    x = m.integer("X", shape=(n, 2), lb=0, ub=4)
    for i in range(n):
        m.subject_to(np.array([[1.0, 3.0], [2.0, 1.0]]) @ x[i] <= np.array([7.0, 6.0]))
        m.subject_to(np.array([1.0, 1.0]) @ x[i] >= 1)
    m.subject_to(sum(np.array([1.0, 2.0]) @ x[i] for i in range(n)) <= 8, name="link")
    m.mark_coupling("link")
    m.maximize(sum(C @ x[i] for i in range(n)) + 1.5)
    return m


def test_a_linear_model_with_array_rows_reads_as_linear():
    m = _array_rows()
    rows = read_rows(m)
    assert rows.linear and len(rows.rows) == 3 * 3 + 1
    assert not rows.minimize and np.array_equal(rows.c, -np.tile(C, 3)) and rows.c0 == -1.5
    x = np.random.default_rng(0).uniform(0, 4, size=6)
    grid = x.reshape(3, 2)
    link = rows.rows[-1]
    assert link.vals @ x[link.cols] - link.rhs == pytest.approx(grid.sum() + grid[:, 1].sum() - 8)
    _agrees(_array_rows)


def _linear_spelling(kind):
    m = dm.Model()
    xs = [m.integer(f"x{i}", shape=(2,), lb=0, ub=4) for i in range(3)]
    w = m.integer("w", shape=(1,), lb=0, ub=3)
    for x in xs:
        m.subject_to(dm.sum(x) * 3 - x <= 11 if kind == "sum_in_array_row" else 3 * x[0] <= 11)
    link = sum(x[0] + 2 * x[1] for x in xs)
    one = np.array([2.0])
    m.subject_to(link + one @ w <= 9 if kind == "one_element_row" else link <= 9, name="link")
    m.mark_coupling("link")
    cost = sum(C @ x for x in xs)
    m.maximize(cost + one @ w if kind == "one_element_objective" else cost + w[0])
    return m


@pytest.mark.parametrize("kind", ["sum_in_array_row", "one_element_row", "one_element_objective"])
def test_linear_spellings_read_as_linear(kind):
    assert read_rows(_linear_spelling(kind)).linear
    _agrees(lambda: _linear_spelling(kind))


def test_one_sum_over_all_blocks_links_none_of_them():
    def build():
        m = _array_rows()
        x = m._variables[0]
        m.maximize(C @ x[0] + C @ x[1] + C @ x[2] - 0.2 * dm.sum(x**2))
        return m

    rows = read_rows(build())
    assert len(rows.nl_terms) == 6 and all(cols.size == 1 for _, _, cols in rows.nl_terms)
    assert len(objective_pairs(rows.model)[1]) == 12
    _agrees(build)


def test_what_has_no_scalar_form_is_declined():
    m = dm.Model()
    x = m.continuous("x", shape=(2, 2), lb=0, ub=1)
    assert scalar_form(dm.norm(x, 2)) is None  # the largest singular value
    assert scalar_form(dm.norm(x[0], np.inf)) is None
    assert scalar_form(2 * x) is None  # an array, not one number
    plain = x[0, 0] ** 2 + 1
    assert scalar_form(plain) is plain
