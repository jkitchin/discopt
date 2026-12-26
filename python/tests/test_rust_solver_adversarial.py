"""Models on which the Rust crate (#2610) gave a wrong certificate, panicked or raised.

Each was found by comparing ``solver="rust"`` and the default route with an enumeration
of tiny models, or by calling them with options at the edge of their range.
"""

from __future__ import annotations

import itertools
import math

import discopt.modeling as dm
import numpy as np
import pytest

rust_solver = pytest.mark.requires_rust_solver
both_routes = pytest.mark.parametrize("solver", ["rust", None], ids=["rust", "default"])


def _certified(result, value):
    assert result.status == "optimal" and result.gap_certified, result
    assert result.objective == pytest.approx(value, abs=1e-6)
    assert result.bound <= value + 1e-6


# --- an integer bound a hair inside an integer ---------------------------------------


@rust_solver
@both_routes
def test_a_propagated_integer_bound_cuts_off_no_point(solver):
    # ``cos(x) <= 0.518782`` tightens x <= 7 to 5.99999906. The c-MIR rounding took that
    # for an integer, so its cuts removed x = 5 and -0.0133 was certified.
    m = dm.Model("trig")
    x = m.integer("x", lb=5, ub=7)
    y = m.integer("y", lb=0, ub=4)
    z = m.integer("z", lb=10, ub=12)
    m.subject_to(dm.cos(x) <= 0.518782)
    m.minimize(dm.cos(z * (y - x)))
    best = min(
        math.cos(c * (b - a))
        for a, b, c in itertools.product(range(5, 8), range(5), range(10, 13))
        if math.cos(a) <= 0.518782
    )
    _certified(m.solve(solver=solver, time_limit=60), best)


@rust_solver
@both_routes
@pytest.mark.parametrize(
    "ubs,rows,quad,lin",
    [
        (
            (3, 3),
            [((0.1111112, 0.3333334), 1.0), ((1.0, -1.0), 1.5)],
            {(0, 0): -1.0, (1, 1): 1.0},
            (0.0, 2.5),
        ),
        (
            (8, 3, 5),
            [
                ((0.3333334, 0.0, 0.076924), 1.0),
                ((0.0, 0.3333334, 0.5), 1.0),
                ((-1.0, 1.0, 1.5), 1.5),
            ],
            {(0, 0): -0.5, (0, 1): 1.5, (0, 2): -1.0, (1, 1): 1.0, (1, 2): -0.5, (2, 2): 1.0},
            (-3.0, 2.5, 0.0),
        ),
    ],
)
def test_a_row_with_a_rounded_reciprocal_keeps_its_optimum(solver, ubs, rows, quad, lin):
    # ``0.1111112 x <= 1`` gives x <= 8.9999928, and ``0.3333334 y <= 1`` y <= 2.9999994.
    def value(p):
        return sum(c * p[i] * p[j] for (i, j), c in quad.items()) + sum(
            c * v for c, v in zip(lin, p, strict=True)
        )

    m = dm.Model("rows")
    v = [m.integer(f"x{j}", lb=0, ub=u) for j, u in enumerate(ubs)]
    for a, b in rows:
        m.subject_to(sum(c * w for c, w in zip(a, v, strict=True) if c) <= b)
    m.minimize(value(v))
    best = min(
        value(p)
        for p in itertools.product(*(range(u + 1) for u in ubs))
        if all(sum(c * w for c, w in zip(a, p, strict=True)) <= b for a, b in rows)
    )
    _certified(m.solve(solver=solver, time_limit=60), best)


# --- a box without a free variable ---------------------------------------------------


@rust_solver
@both_routes
def test_a_model_whose_only_variable_is_fixed(solver):
    m = dm.Model("fixed")
    x = m.continuous("x", lb=3.0, ub=3.0)
    m.minimize(x * x)
    _certified(m.solve(solver=solver), 9.0)


@rust_solver
@both_routes
def test_a_model_whose_every_variable_a_row_fixes(solver):
    m = dm.Model("row_fixed")
    a = m.integer("a", lb=0, ub=1)
    b = m.integer("b", lb=0, ub=3)
    c = m.binary("c")
    m.subject_to(0.9999999997671694 * a - b * c == -2.0)
    m.minimize(-0.5 * (b - (b - (-1.0))) + 0.0 * a)
    _certified(m.solve(solver=solver), 0.5)


# --- a product of scale zero ---------------------------------------------------------


@rust_solver
@both_routes
def test_a_row_whose_products_cancel(solver):
    # The scale of ``x2 * x0`` folds to zero: ZeroDivisionError in the bound tightening.
    m = dm.Model("cancel")
    x0 = m.integer("x0", lb=0, ub=7)
    x1 = m.binary("x1")
    x2 = m.integer("x2", lb=1000000, ub=1000005)
    x3 = m.integer("x3", lb=1000, ub=1002)
    m.subject_to(((x2 * x1) * (x1 - x1)) - ((x2 - x3) * (x0 - x0)) == 0)
    m.minimize(x2)
    _certified(m.solve(solver=solver), 1000000.0)


def test_a_zero_product_does_not_hide_the_other_product_of_its_row():
    from discopt._relax.nonlinear_bound_tightening import tighten_nonlinear_bounds

    m = dm.Model("zero_and_one")
    v = m.continuous("v", lb=-1e4, ub=1e4)
    f = m.continuous("f", lb=2.0, ub=4.0)
    m.subject_to(0.0 * (v * f) + v * f == 8.0)
    m.minimize(v)
    lb, ub = tighten_nonlinear_bounds(m, np.array([-1e4, 2.0]), np.array([1e4, 4.0]))[:2]
    assert 1.9 <= lb[0] <= 2.0 and 4.0 <= ub[0] <= 4.1


# --- options at the edge of their range ----------------------------------------------


def _linear():
    m = dm.Model("linear")
    x = m.integer("x", lb=0, ub=9)
    y = m.integer("y", lb=0, ub=9)
    m.subject_to(3 * x + 5 * y <= 22.5)
    m.minimize(-4 * x - 7 * y)
    return m, -30.0


def _nonconvex():
    m = dm.Model("nonconvex")
    x = m.integer("x", lb=0, ub=9)
    y = m.continuous("y", lb=0, ub=9)
    m.subject_to(x * y <= 7)
    m.minimize(x * y - 2 * x - y * y)
    return m, -81.0


models = pytest.mark.parametrize("build", [_linear, _nonconvex], ids=["linear", "nonconvex"])


@rust_solver
@both_routes
@models
@pytest.mark.parametrize("limit", [math.inf, 1e30, 1e20, 1e18, 10**10])
def test_no_time_limit(solver, build, limit):
    m, best = build()
    # 1e20 seconds, which no clock holds, ended in a panic of one engine or another.
    _certified(m.solve(solver=solver, time_limit=limit), best)


@rust_solver
def test_no_time_limit_stays_on_the_crate(monkeypatch):
    monkeypatch.setenv("DISCOPT_SPATIAL_CRATE", "1")
    m, best = _nonconvex()
    result = m.solve(time_limit=math.inf)
    _certified(result, best)
    assert "rust-spatial" in result.algorithm_route


@rust_solver
@both_routes
@models
def test_a_whole_float_is_a_node_limit(solver, build):
    m, best = build()
    _certified(m.solve(solver=solver, max_nodes=1e5), best)


@both_routes
@models
@pytest.mark.parametrize("value", [-1, 2.5, math.inf, math.nan, "many"])
def test_a_node_limit_out_of_range_is_named(solver, build, value):
    m, _ = build()
    with pytest.raises(ValueError, match="max_nodes must be a whole number"):
        m.solve(solver=solver, max_nodes=value)


@rust_solver
@pytest.mark.parametrize("value", [-1, 1.5, None])
def test_a_thread_count_out_of_range_is_named(value):
    m, _ = _linear()
    with pytest.raises(ValueError, match="threads must be a whole number"):
        m.solve(solver="rust", threads=value)


@both_routes
@models
@pytest.mark.parametrize("name", ["initial_point", "incumbent_time_extension"])
def test_a_keyword_solve_fills_itself_is_refused(solver, build, name):
    # Ignored without a word on the crate's route, "multiple values" on the others.
    m, _ = build()
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        m.solve(solver=solver, **{name: [1.0, 1.0]})
