"""Models on which the Rust crate (#2610) gave a wrong certificate, panicked or raised.

Each was found by comparing ``solver="rust"`` and the default route with an enumeration
of tiny models, or by calling them with options at the edge of their range.
"""

from __future__ import annotations

import itertools
import math
import warnings
from fractions import Fraction
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from _invariance import rescale_rows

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
@pytest.mark.parametrize("value", [-1, 1.5, "2"])
def test_a_thread_count_out_of_range_is_named(value):
    m, _ = _linear()
    with pytest.raises(ValueError, match="threads must be a whole number"):
        m.solve(solver="rust", threads=value)


@rust_solver
def test_no_thread_count_is_the_default():
    """``None`` was refused until it became the default (#3029)."""
    m, optimum = _linear()
    r = m.solve(solver="rust", threads=None)
    assert r.status == "optimal" and r.objective == pytest.approx(optimum)


@both_routes
@models
@pytest.mark.parametrize("name", ["initial_point", "incumbent_time_extension"])
def test_a_keyword_solve_fills_itself_is_refused(solver, build, name):
    # Ignored without a word on the crate's route, "multiple values" on the others.
    m, _ = build()
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        m.solve(solver=solver, **{name: [1.0, 1.0]})


# --- bounds from whole rows: a feasible model was "infeasible" ------------------------


def _tightened(m):
    """The box of the rules of ``nonlinear_bound_tightening``, and whether it is empty."""
    from discopt._relax.nonlinear_bound_tightening import tighten_nonlinear_bounds

    lb = np.concatenate([np.ravel(v.lb) for v in m._variables]).astype(float)
    ub = np.concatenate([np.ravel(v.ub) for v in m._variables]).astype(float)
    lo, hi, stats = tighten_nonlinear_bounds(m, lb, ub)
    return lo, hi, stats.infeasible


def _tiny_factor(m):
    v, g, w = (
        m.continuous("v", lb=1, ub=2),
        m.continuous("g", lb=1, ub=2),
        m.continuous("w", lb=0, ub=1e14),
    )
    m.subject_to(v * (g + 1e-13 * w) == 8)
    return [1.0, 1.0, 7e13]


def _tiny_rest(m):
    v, g, w = (
        m.continuous("v", lb=1, ub=2),
        m.continuous("g", lb=1, ub=2),
        m.continuous("w", lb=0, ub=1e14),
    )
    m.subject_to(v * g + 1e-13 * w == 8)
    return [1.0, 1.0, 7e13]


def _tiny_square(m):
    v, g, w = (
        m.continuous("v", lb=-4, ub=4),
        m.continuous("g", lb=1, ub=2),
        m.continuous("w", lb=0, ub=1e7),
    )
    m.subject_to(v**2 - g**2 - 1e-13 * w**2 == 1)
    return [math.sqrt(12.0), 1.0, 1e7]


def _pole_inside(m):
    x = m.continuous("x", lb=-1e-13, ub=1)
    m.subject_to(x**-1 <= 5)
    return [0.5]


def _corner_of_a_power(m):
    x = m.continuous("x", lb=1, ub=49)
    m.subject_to(x**-1 <= 1 / 49)
    return [49.0]


def _corner_of_a_root(m):
    x = m.continuous("x", lb=1, ub=49)
    m.subject_to(x**-0.5 <= 1 / 7)
    return [49.0]


def _corner_near_a_pole(m):
    # The denominator is 1e-6 + 5e-17, of which rounding keeps one part in 1e10.
    x = m.continuous("x", lb=1e16, ub=1e16 + 2)
    m.subject_to(7 / (-1e-16 * x + 1.000001) <= 7000000.000429551)
    return [1e16]


ROWS = [
    _tiny_factor,
    _tiny_rest,
    _tiny_square,
    _pole_inside,
    _corner_of_a_power,
    _corner_of_a_root,
    _corner_near_a_pole,
]


@pytest.mark.parametrize("row", ROWS, ids=lambda f: f.__name__)
def test_the_rules_for_whole_rows_keep_a_feasible_point(row):
    m = dm.Model("row")
    point = np.array(row(m))
    m.minimize(m._variables[0])
    lo, hi, infeasible = _tightened(m)
    assert not infeasible
    slack = 1e-9 * np.maximum(1.0, np.abs(point))
    assert np.all(lo <= point + slack) and np.all(point <= hi + slack), (lo, point, hi)


@rust_solver
@both_routes
@pytest.mark.parametrize("row", ROWS, ids=lambda f: f.__name__)
def test_a_feasible_row_is_not_certified_infeasible(solver, row):
    m = dm.Model("row")
    point = row(m)
    m.minimize(m._variables[0])
    r = m.solve(solver=solver, time_limit=10)
    assert r.status != "infeasible"
    assert r.bound is None or r.bound <= point[0] + 1e-6


# --- numbers that cancel in a sum -----------------------------------------------------

M = 2.0**53


def _fixed(m, value):
    return m.continuous("z", lb=value, ub=value)


CANCEL = {
    # 2^53 + 1 is no floating-point number: the 1 was lost, and -0.1629 certified.
    "literal": (lambda m, x: x**3 + M + 1.0 - M, 1.0),
    "column": (lambda m, x: x**3 + _fixed(m, M) + 1.0 - M, 1.0),
    # 3 * (M / 3) is M - 1/2.
    "product": (lambda m, x: x**3 + _fixed(m, 3.0) * (M / 3) + 1.0 - M, 0.5),
    # The number nearest to 0.1 is 5.55e-18 above it.
    "decimal": (lambda m, x: x**3 + 1e15 * _fixed(m, 0.1) + 0.5 - 1e14, 0.5055511151231258),
    "coefficient": (lambda m, x: M * x**3 + x**3 - M * x**3 + 1.0, 1.0),
}


@rust_solver
@both_routes
@pytest.mark.parametrize("name", CANCEL)
def test_a_sum_that_cancels_is_not_rounded(solver, name):
    body, number = CANCEL[name]
    m = dm.Model("sum")
    x = m.continuous("x", lb=-5, ub=5)
    m.subject_to(body(m, x) >= 0)
    m.minimize(x)
    _certified(m.solve(solver=solver, time_limit=60), -(number ** (1 / 3)))


@rust_solver
@both_routes
@pytest.mark.parametrize("power", [1, 3], ids=["linear", "cubic"])
def test_a_fixed_variable_counts_as_a_number(solver, power):
    # With z = 4 the rows are x**power <= 1 and 0 == 0. 2^60 + 1 and 2^58 - 3/4 are no
    # floating-point numbers: without the 1 the best x was 0, without the 3/4 there was
    # no point at all.
    m = dm.Model("fixed")
    x = m.integer("x", lb=-3, ub=2)
    z = _fixed(m, 4.0)
    huge = 1e15 * x**power - 1e15 * x**power
    m.subject_to(huge + x**power - 2.0**60 + 2.0**58 * z <= 1)
    m.subject_to(0.75 * z - 2.0**58 * z + 2.0**60 == 3)
    m.maximize(3 * x)
    _certified(m.solve(solver=solver, time_limit=60), 3.0)


@rust_solver
@both_routes
def test_a_function_of_a_fixed_variable_is_not_a_number(solver):
    # e^39.65625 is 15.97 above its floating-point value. With that one the least x would
    # be -0.2534, which the default route certified; -2.38 is a point.
    m = dm.Model("exp")
    x = m.continuous("x", lb=-50, ub=50)
    z = _fixed(m, 39.65625)
    m.subject_to(x + x**3 + dm.exp(z) - 166913147968807584.0 >= 0)
    m.minimize(x)
    r = m.solve(solver=solver, time_limit=5, max_nodes=200)
    assert r.status != "infeasible"
    assert r.bound is None or r.bound <= -2.38


@rust_solver
@both_routes
def test_no_certificate_for_an_objective_floats_cannot_evaluate(solver):
    # 3*x**3 is 24 at the one point there is, and 32 next to 1e17. The default route
    # certified the 32; with solver="rust" some of these raised "please file an issue".
    m = dm.Model("rounded")
    x = m.integer("x", lb=0, ub=3)
    m.subject_to(x == 2)
    m.minimize(3 * x**3 - 1e17 + 1e17)
    r = m.solve(solver=solver, time_limit=60)
    assert int(round(float(r.x["x"]))) == 2
    assert not r.gap_certified
    assert r.bound is None or r.bound <= 24.0


@rust_solver
def test_a_bound_past_a_rounded_objective_is_no_error():
    # The sum is 2 at x = 1 and reads 0 in floating point, below the right bound of 2.
    m = dm.Model("past")
    x = m.integer("x", lb=1, ub=3)
    m.minimize(2 * x**3 - 1e17 + 1e17)
    r = m.solve(solver="rust", time_limit=60)
    assert r.status in ("optimal", "feasible")
    assert r.bound is None or r.bound <= 2.0
    if r.gap_certified:
        assert r.objective == pytest.approx(2.0)


# `.nl` files: what is not read makes another model.

_NL = """g3 1 1 0
 1 1 1 0 0
 0 0
 0 0
 0 0 0
 0 0 0 1
 0 0 0 0 0
 1 1
 0 0
 0 0 0 0 0
C0
n0
O0 0
n0
r
2 3
b
0 1 10
G0 1
0 1
J0 1
0 1
"""  # min x, x >= 3, x in [1, 10]


def _nl_file(tmp_path, *changes):
    text = _NL
    for old, new in changes:
        assert text.count(old) == 1
        text = text.replace(old, new)
    path = tmp_path / "model.nl"
    path.write_text(text)
    return str(path)


@rust_solver
@both_routes
def test_nl_reads_comments_and_the_first_objective(tmp_path, solver):
    # Both kinds of file are valid. The comments were an error; the second objective, a
    # maximum, turned the first one round, and 10 was certified.
    two = [("1 1 1 0 0", "1 1 2 0 0"), ("O0 0\nn0\n", "O0 0\nn0\nO1 1\nv0\n")]
    comments = [("C0\n", "C0\t#row\n"), ("J0 1\n", "J0 1\t#row\n")]
    for changes in ([], comments, two):
        r = dm.from_nl(_nl_file(tmp_path, *changes)).solve(solver=solver, time_limit=30)
        assert r.status == "optimal"
        assert r.objective == pytest.approx(3.0)


_LOGICAL = ("J0 1\n0 1\n", "J0 1\n0 1\nL0\no20\no28\nv0\nn5\no23\nv0\nn2\n")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # x >= 5 or x <= 2: read past, and 3 was certified for a truth of 5.
        ([_LOGICAL, ("1 1 1 0 0\n", "1 1 1 0 0 1\n")], "logical"),
        # The same without a count of logical constraints in the header.
        ([_LOGICAL], "`L` segment: index 0 out of range"),
        ([("1 1 1 0 0\n", "1 1 1 0 0 1\n")], "logical"),
        ([("J0 1\n0 1\n", "")], "cut short"),
        ([("2 3\n", "2\n")], "malformed"),
        ([("J0 1\n0 1\n", "J0 1\n0 1\n0 4\n")], "unknown segment"),
        ([("J0 1\n0 1\n", "J0 1\n7 1\n")], "out of range"),
        ([("C0\n", "C4\n")], "out of range"),
        ([("J0 1\n", "J0 77777777777777\n")], "cut short"),
        ([("1 1 1 0 0\n", "99999999999999 1 1 0 0\n")], "variables"),
        ([("0 0 0 0 0\n 1 1\n", "0 5 0 0 0\n 1 1\n")], "integer variables"),
        ([("J0 1\n0 1\n", "J0 1\n0 nan\n")], "f64"),
    ],
)
def test_nl_file_that_is_not_understood_is_an_error(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        dm.from_nl(_nl_file(tmp_path, *changes))


def test_nl_deep_expression_does_not_end_the_process(tmp_path):
    # The reader called itself for each operator: 400000 of them overflowed the stack.
    deep = "O0 0\n" + "o16\n" * 400_000 + "v0\n"
    dm.from_nl(_nl_file(tmp_path, ("O0 0\nn0\n", deep)))


# ----------------------------------------------------------------------------------
# The MPS and LP readers.
# ----------------------------------------------------------------------------------

_MPS = """NAME t
ROWS
 N  OBJ
 L  R
COLUMNS
    x  OBJ  {cost}  R  1
RHS
    RHS  R  4
BOUNDS
 UP BND  x  {bound}
ENDATA
"""


@pytest.mark.parametrize("word", ["-2,5", "x0", "-1.0<", "1e", "--3", "0x"])
def test_mps_word_that_is_no_number_is_an_error(tmp_path, word):
    # Read as its longest numeric prefix: -2,5 was -2 and x0 was 0.
    for cost, bound in ((word, "3"), ("-1", word)):
        path = tmp_path / "t.mps"
        path.write_text(_MPS.format(cost=cost, bound=bound))
        with pytest.raises(ValueError, match="number"):
            dm.from_mps(str(path))


@pytest.mark.parametrize(("word", "value"), [("-2.5", -7.5), ("-25e-1", -7.5), ("-3.", -9.0)])
def test_mps_number(tmp_path, word, value):
    path = tmp_path / "t.mps"
    path.write_text(_MPS.format(cost=word, bound="+3E0"))
    assert dm.from_mps(str(path)).solve().objective == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize(("row", "side", "feasible"), [("L", 4, True), ("G", 4, False)])
def test_mps_file_without_columns(tmp_path, row, side, feasible):
    path = tmp_path / "t.mps"
    path.write_text(f"NAME t\nROWS\n N  OBJ\n {row}  R\nCOLUMNS\nRHS\n    RHS  R  {side}\nENDATA\n")
    if not feasible:
        with pytest.raises(ValueError, match="no columns, and 1 row"):
            dm.from_mps(str(path))
        return
    model = dm.from_mps(str(path))
    assert model.file_columns.names == ()
    result = model.solve()
    assert (result.status, result.objective) == ("optimal", 0.0)


def test_nl_integer_constants(tmp_path):
    # ASL writes a constant that is a small whole number as s<k> or l<k>.
    for word in ("s-3", "l-3"):
        model = dm.from_nl(_nl_file(tmp_path, ("O0 0\nn0\n", f"O0 0\n{word}\n")))
        assert model.solve().objective == pytest.approx(3.0 - 3.0, abs=1e-6)


# ----------------------------------------------------------------------------------
# Functions that have no value at some points of the box.
# ----------------------------------------------------------------------------------

_PARTIAL = {
    "log": (dm.log, 1),
    "log1p": (lambda x: dm.log1p(x + 1), -1),
    "atanh": (lambda x: dm.atanh(x / 4), -3),
    "root of a cube": (lambda x: dm.sqrt(x * x * x), 0),
    "log of a cube": (lambda x: dm.log(x * x * x), 1),
    "acosh": (lambda x: dm.acosh(x**3), 1),
    "power": (lambda x: x**-0.5, 1),
}


@rust_solver
@both_routes
@pytest.mark.parametrize("name", _PARTIAL)
def test_a_box_outside_a_domain_is_left_at_once(solver, name):
    # The tree split such boxes until its limits: 284498 nodes for sqrt(x*x*x).
    f, least = _PARTIAL[name]
    m = dm.Model("domain")
    x = m.integer("x", lb=-3, ub=3)
    y = m.integer("y", lb=0, ub=2)
    m.subject_to(f(x) + y <= 60)
    m.minimize(x + y)
    r = m.solve(solver=solver, time_limit=30)
    assert (r.status, r.objective) == ("optimal", pytest.approx(least, abs=1e-6))
    assert r.node_count < 100


@rust_solver
@both_routes
@pytest.mark.parametrize("name", ["quotient", "power", "log"])
def test_no_point_at_a_pole(solver, name):
    # Floating point goes on from 1/0 to a finite value: max(1/x, -5) was 5 below 0 at -0.0.
    f = {"quotient": lambda x: 1 / x, "power": lambda x: x**-1, "log": lambda x: dm.log(x * x)}
    m = dm.Model("pole")
    x = m.integer("x", lb=0, ub=3)
    m.subject_to(dm.maximum(-f[name](x), -5) <= 1)
    m.minimize(x)
    r = m.solve(solver=solver, time_limit=30, initial_solution={x: 0})
    assert (r.status, r.objective) == ("optimal", pytest.approx(1.0, abs=1e-6))


@rust_solver
@both_routes
def test_a_function_without_any_value_leaves_no_point(solver):
    # The table of its values had none, and the search refused the quotient.
    m = dm.Model("nowhere")
    x = m.integer("x", lb=1, ub=3)
    m.subject_to(dm.atan(dm.log(x - 4)) >= -1)
    m.minimize(x * x)
    r = m.solve(solver=solver, time_limit=30)
    assert (r.status, r.objective) == ("infeasible", None)


ONE_BY_ONE = np.array([[1.0]])


@rust_solver
@both_routes
@pytest.mark.parametrize(
    "row, best",
    [
        # Each is one row per element of y, so y = (1, 1, 1).
        (lambda y: dm.sum(ONE_BY_ONE * y, axis=0) <= 1, 3),
        (lambda y: dm.sum(ONE_BY_ONE + y, axis=0) <= 2, 3),
        (lambda y: dm.sum((ONE_BY_ONE * y) ** 2, axis=0) <= 1, 3),
        (lambda y: (ONE_BY_ONE + y)[0] <= 2, 3),
        # A product of a one-element vector: 2 * y[0] <= 2.
        (lambda y: np.array([2.0]) @ y[:1] <= 2, 7),
    ],
    ids=["product", "sum", "square", "index", "matmul"],
)
def test_a_constant_of_one_element_keeps_its_axes(solver, row, best):
    # It became a scalar, and the sum over axis 0 one over all of y: certified at 1,
    # or infeasible.
    m = dm.Model("axes")
    y = m.integer("y", shape=(3,), lb=0, ub=3)
    m.subject_to(row(y))
    m.maximize(dm.sum(y))
    r = m.solve(solver=solver, time_limit=30)
    assert (r.status, r.objective) == ("optimal", pytest.approx(best, abs=1e-6))


@rust_solver
@both_routes
@pytest.mark.parametrize("axis", [-1, -2, (0, -1), ()], ids=str)
def test_a_sum_over_axes_counted_from_the_back(solver, axis):
    m = dm.Model("back")
    x = m.integer("x", shape=(2, 2), lb=-1, ub=2)
    c = np.array([[1.0, 2.0], [3.0, 4.0]])
    m.subject_to(x.sum(axis=axis) >= 2)
    m.minimize(dm.sum(c * x))
    # Over the rows, the columns, everything and nothing.
    points = np.array(np.meshgrid(*[range(-1, 3)] * 4)).reshape(4, -1).T.reshape(-1, 2, 2)
    best = min((c * p).sum() for p in points if np.all(p.sum(axis=axis) >= 2))
    r = m.solve(solver=solver, time_limit=30)
    assert (r.status, r.objective) == ("optimal", pytest.approx(best, abs=1e-6))


def test_a_sum_over_an_axis_that_is_not_there_is_refused():
    m = dm.Model("axis")
    x = m.integer("x", shape=(2, 2), lb=-1, ub=2)
    for axis in (2, -3, (0, 5)):
        with pytest.raises(np.exceptions.AxisError):
            dm.sum(x, axis=axis)
    with pytest.raises(ValueError, match="duplicate"):
        x.sum(axis=(0, -2))
    with pytest.raises(TypeError):
        x.sum(axis=1.0)
    # Separate terms are added up, as over axis 0. Another axis was passed over.
    with pytest.raises(ValueError, match="separate terms"):
        dm.sum([x[0], x[1]], axis=1)


@rust_solver
@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize(
    "of, value",
    [
        (lambda x: x.max() - x.min(), np.ptp),
        (lambda x: dm.norm(x - 1, 1), lambda x: np.abs(x - 1).sum()),
        (lambda x: dm.norm(x - 1, np.inf), lambda x: np.abs(x - 1).max()),
        (lambda x: dm.norm(x - 1, 3), lambda x: np.linalg.norm(x - 1, 3)),
        (lambda x: dm.prod(x), np.prod),
        (lambda x: dm.sum(dm.maximum(x, x**2 - 1)), lambda x: np.maximum(x, x**2 - 1).sum()),
        (
            lambda x: x[::-1] @ np.arange(1.0, len(x) + 1),
            lambda x: x[::-1] @ np.arange(1, len(x) + 1),
        ),
    ],
    ids=["extremes", "norm1", "norminf", "norm3", "prod", "maximum", "reversed"],
)
def test_the_rust_solver_takes_functions_of_an_array(of, value, n):
    # Refused, or for one element "unknown".
    for sign in (1, -1):
        m = dm.Model("array")
        x = m.integer("x", shape=(n,), lb=-1, ub=2)
        m.subject_to(dm.sum(x) >= 1)
        (m.minimize if sign > 0 else m.maximize)(of(x))
        points = [np.array(p) for p in itertools.product(range(-1, 3), repeat=n) if sum(p) >= 1]
        best = sign * min(sign * value(p) for p in points)
        r = m.solve(solver="rust", time_limit=30)
        assert (r.status, r.objective) == ("optimal", pytest.approx(best, abs=1e-5))


@pytest.mark.parametrize("shape", [(1, 1), (1,)])
def test_the_presolve_replaces_a_variable_of_one_element(shape, monkeypatch):
    # The substitution left an index into a number, and the solve ended in an IndexError.
    m = dm.Model("fixed")
    x = m.integer("x", shape=(2,), lb=-1, ub=2)
    y = m.integer("y", shape=shape, lb=-1, ub=2)
    m.subject_to(dm.atan(y[(-1,) * len(shape)]) == dm.atan(2))
    m.minimize(x[-1])
    r = m.solve(time_limit=30)
    assert (r.status, r.objective) == ("optimal", pytest.approx(-1.0, abs=1e-6))
    assert np.asarray(r.value(y)).item() == pytest.approx(2.0, abs=1e-6)


# --- a value on the edge of a function's domain --------------------------------------


@rust_solver
@both_routes
@pytest.mark.parametrize(
    "of, lb, best",
    [
        (lambda x: dm.sqrt((x - 1) + 2), -1, 0.0),
        (lambda x: dm.sqrt((x**2 - x) * 3) + x, 1, 1.0),
        (lambda x: dm.sqrt(dm.stack([x, 2 * x]).sum() + 3) + x, -1, -1.0),
        (lambda x: ((x - 1) + 2) ** 1.5, -1, 0.0),
        (lambda x: dm.acos((x + 1) / 3 + (x + 1) / 6), 0, 0.0),
        (lambda x: dm.xlogx((x - 1) + 2) + x, -1, -1.0),
    ],
    ids=["shift", "square", "sum", "power", "acos", "xlogx"],
)
def test_an_argument_on_the_edge_of_its_domain_is_certified(solver, of, lb, best):
    # Rounded outward the argument reached past the edge. The error of the objective then
    # counted as unbounded, and the certificate was withdrawn.
    m = dm.Model("edge")
    x = m.integer("x", lb=lb, ub=lb + 1)
    m.minimize(of(x))
    _certified(m.solve(solver=solver, time_limit=30), best)


# --- a row whose disjunct is off -----------------------------------------------------


def _off_at_a_pole(case, m):
    """A model whose optimum has a disjunct off where its row has no value, and the optimum."""
    if case == "atan":
        x = m.integer("x", lb=-3, ub=3)
        m.either_or([[dm.atan(1 / x) >= 0.5], [x <= 0]])
        m.minimize(x**2)
        return 0.0
    if case == "array":
        x = m.integer("x", shape=(2,), lb=-3, ub=3)
        m.either_or([[dm.atan(1 / x) >= 0.5], [x <= 0]])
        m.minimize(dm.sum(x**2))
        return 0.0
    if case == "nested poles":
        x, y = (m.integer(n, lb=0, ub=3) for n in "xy")
        m.either_or(
            [[dm.tanh(dm.log(x) - dm.log(y)) >= 0.5, dm.atan(x / (y - 1)) >= 1], [x + y == 0]]
        )
        m.minimize(x**2 + y**2)
        return 0.0
    if case == "atanh":
        x = m.integer("x", lb=0, ub=1)
        m.either_or([[dm.sigmoid(dm.atanh(x)) <= 0.4], [x == 1]])
        m.maximize(x)
        return 1.0
    if case == "indicator":
        x, b = m.integer("x", lb=-3, ub=3), m.binary("b")
        m.if_then(b, [dm.sin(1 / x) >= 0.5])
        m.minimize(x**2 + b)
        return 0.0
    # The shape of ``if_else``: the condition holds for one element, the copy is of the block.
    x = m.integer("x", shape=(3,), lb=np.array([-2, -3, -3]), ub=np.array([-2, 0, -1]))
    m.subject_to(m.if_else(dm.atan2(x[0], x[0]) >= 1, dm.softplus(x[2]), x[1]) >= 0)
    m.minimize(x[1])
    return 0.0


@rust_solver
@both_routes
@pytest.mark.parametrize("method", ["big-m", "hull", "mbigm", "auto"])
@pytest.mark.parametrize("case", ["atan", "array", "nested poles", "atanh", "indicator", "if_else"])
def test_a_disjunct_that_is_off_asks_for_no_value(solver, method, case):
    # ``atan(1 / x)`` is bounded, so its row got a big-M, or a hull with the copy of x at 0.
    # Off, the row still had no value at x = 0: "infeasible" or 1 was certified for 0.
    m = dm.Model("off")
    best = _off_at_a_pole(case, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # hull: indicators go by big-M
        r = m.solve(solver=solver, gdp_method=method, time_limit=30)
    _certified(r, best)


@rust_solver
@both_routes
@pytest.mark.parametrize("method", ["big-m", "mbigm", "auto"])
def test_a_disjunct_whose_row_has_no_value_anywhere_is_never_on(solver, method):
    # log10(x) is -inf at the only x, and not the divisor that a stand-in x = 1 makes of it.
    m = dm.Model("never")
    x, y = m.integer("x", lb=0, ub=0), m.integer("y", lb=0, ub=3)
    m.either_or([[dm.cos(2 / dm.log10(x)) <= 0.8, y >= 2], [y <= 1]])
    m.minimize((y - 1) ** 2 + x)
    _certified(m.solve(solver=solver, gdp_method=method, time_limit=30), 0.0)
    m.minimize((y - 3) ** 2 + x)
    _certified(m.solve(solver=solver, gdp_method=method, time_limit=30), 4.0)


@pytest.mark.parametrize("method", ["big-m", "hull", "binary_multiplication"])
def test_a_lowered_row_has_a_value_where_its_disjunct_is_off(method):
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval_traced
    from discopt.transformations import get

    m = dm.Model("off")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    m.either_or([[dm.atan(y / x) >= 0.5, y <= 2], [x <= 0]])
    m.minimize(x)
    low = get("gdp").apply(m, method=method)
    on, off = (v for v in low._variables if v.name.startswith("_gdp_aux"))
    at = {v: Interval.point(np.zeros(v.shape)) for v in low._variables}
    at |= {y: Interval.point(1.0), on: Interval.point(0.0), off: Interval.point(1.0)}
    checked = 0
    for c in low._constraints:
        enc, _, undefined = evaluate_interval_traced(c.body, None, at)
        if "atan" in str(c.body) and "_t0_" not in str(c.body):
            assert not undefined and np.all(np.isfinite([enc.lo, enc.hi])), c
            checked += 1
    assert checked == (0 if method == "hull" else 1)


def test_a_row_without_a_pole_is_lowered_as_it_stands():
    from discopt._relax.gdp_reformulate import _held_while_off

    m = dm.Model("as_it_stands")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=1, ub=3)
    q = m.parameter("q", value=np.array([2.0, -1.0]))
    b = m.binary("b")
    for body in (x / y + dm.log(y), dm.atan(x / (1 + x * x)), y**-2 + x ** q[0], dm.atanh(x / 4)):
        assert _held_while_off(body, b, m) is None
    for body in (y / x, dm.log(x + 3), x ** q[1], dm.atanh(x / 3), dm.exp(dm.sum(1 / x))):
        assert _held_while_off(body, b, m) is not None


@rust_solver
@both_routes
def test_a_big_m_covers_the_row_that_stands_in_while_off(solver):
    # The user's M is right for the row itself. Off, the row has the value of another x.
    m = dm.Model("user_m")
    x, y = m.integer("x", lb=0, ub=3), m.integer("y", lb=0, ub=3)
    row = dm.atan(y / x) + 1.5 <= 0
    m.either_or([[row], [x <= 0]], big_m={row: 1.51})
    m.minimize((x - 1) ** 2 - y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # an M below the row's range is not certified
        r = m.solve(solver=solver, time_limit=30)
    assert r.objective == pytest.approx(-2.0, abs=1e-6), r


@rust_solver
def test_a_model_of_the_simplex_lowering_keeps_its_route():
    # ``lam * (1 / x) <= 0`` is a row that is off at lam = 0, at x = 0 too (#1182). The Rust
    # solver takes the model as undefined there: a default solve certified 1 for 0.
    from discopt.solver import _crate_class_of
    from discopt.transformations import get

    m = dm.Model("simplex")
    x = m.integer("x", lb=-3, ub=3)
    m.either_or([[1 / x >= 0.5], [x <= 0]])
    m.minimize(x**2)
    low = get("gdp").apply(m, method="simplex")
    assert low._simplex_lowerings
    assert _crate_class_of(low) == ()
    with pytest.raises(ValueError, match="simplex"):
        low.solve(solver="rust")


# --- Points that the rows keep but for rounding, with others far away (iteration 8) -----


def _near_and_far(name):
    """A model whose best point misses a row by one rounding, and its objective there.

    The rows have other points far away, so cutting the best one leaves no empty box.
    """
    m = dm.Model(name)
    if name == "two_branches":  # 0.125 and -2000.125
        x = m.continuous("x", ub=0.125)
        m.subject_to(0.001 * x * x + 2 * x == 0.250015625)
        m.maximize(x)
        return m, 0.125
    if name == "two_rows":  # (-2, 0.25) and (-8e-5, 6000)
        x, y = m.continuous("x", lb=-2, ub=2), m.continuous("y", lb=0.25)
        m.subject_to(100 * x * y == -50)
        m.subject_to(-3 * x + 0.001 * y == 6.00025)
        m.minimize(x)
        return m, -2.0
    # y = -0.5 and y = 2033
    x, y = m.integer("x", lb=2, ub=6), m.continuous("y", lb=-0.5)
    rest = 100 * x * x - x + 0.001 * x * x
    m.subject_to(rest + 0.001 * x * y - 2 * dm.atan(y) == 398.9302952180017)
    m.subject_to(0.25 * x * x - 0.25 * y + 0.001 * x * x * y * y + x * x * x >= 9.126)
    m.minimize(y)
    return m, -0.5


@rust_solver
@both_routes
@pytest.mark.parametrize("name", ["two_branches", "two_rows", "integer_and_atan"])
def test_a_point_a_rounding_off_the_rows_is_not_cut(name, solver):
    m, best = _near_and_far(name)
    r = m.solve(solver=solver, time_limit=30)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(best, abs=1e-5)
    assert r.bound == pytest.approx(best, abs=1e-3)


def _one_point(name):
    """A model whose one point misses a row by one rounding."""
    m = dm.Model(name)
    if name == "exp":
        x, at = m.continuous("x", ub=0.75), 0.75
        m.subject_to(x * x * x <= 0.421875)
        m.subject_to(0.001 * dm.exp(x) - x - 3 * x == -2.9978829999833874)
    elif name == "sqrt":
        x, at = m.continuous("x", lb=3.5), 3.5
        m.subject_to(0.1 * dm.atan(x) <= 0.12924966677897853)
        m.subject_to(-1.0 * x - 0.3 * x * x == -7.175)
        m.subject_to(0.5 * dm.sqrt(x) + 0.001 * x == 0.9389143466934853)
    else:
        x, at = m.continuous("x", ub=2.125), 2.125
        m.subject_to(-0.3 * x * x + 0.1 * x + 0.5 * x <= -0.07968749999999991)
        m.subject_to(-3 * dm.log(x) + 100 * x == 210.23868459287087)
        m.subject_to(2 * x * x - x + 2 * x + 2 * x == 15.40625)
    m.minimize(x)
    return m, at


@rust_solver
@both_routes
@pytest.mark.parametrize("name", ["exp", "sqrt", "log"])
def test_a_point_a_rounding_off_the_rows_is_no_proof_of_infeasibility(name, solver):
    m, at = _one_point(name)
    r = m.solve(solver=solver, time_limit=30)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(at, abs=1e-5)


@pytest.mark.parametrize("name", ["exp", "sqrt", "log"])
def test_rules_do_not_grow_a_rounding_into_a_cut(name):
    from discopt._relax.nonlinear_bound_tightening import tighten_nonlinear_bounds

    m, at = _one_point(name)
    (x,) = m._variables
    lb, ub = np.array([float(x.lb)]), np.array([float(x.ub)])
    for _ in range(4):
        lb, ub, stats = tighten_nonlinear_bounds(m, lb, ub, max_rounds=10)
        assert not stats.infeasible, stats.infeasibility_reason
        assert lb[0] - 1e-6 <= at <= ub[0] + 1e-6
    if name != "log":  # and they still tighten
        assert ub[0] - lb[0] < 1e-3


def test_a_variable_the_size_of_the_tolerance_is_still_cut():
    from discopt._relax.nonlinear_bound_tightening import tighten_nonlinear_bounds

    m = dm.Model("tiny")
    x, y = m.continuous("x", lb=0, ub=1e-7), m.continuous("y", lb=0, ub=1)
    m.subject_to(1e8 * x + y**2 == 0.5)
    m.minimize(x)
    lb, ub, stats = tighten_nonlinear_bounds(m, np.zeros(2), np.array([1e-7, 1.0]))
    assert not stats.infeasible
    assert ub[0] == pytest.approx(5e-9, rel=1e-6)


@pytest.mark.parametrize("off, empty", [(1e-9, False), (1e-3, True)])
@pytest.mark.parametrize(
    "row, y_lb",
    [
        (lambda x, y, off: x**2 - y == 8 + off, 1),
        (lambda x, y, off: 100 * x**2 - y == 899 + 100 * off, 1),
        (lambda x, y, off: y**2 - x**2 == -8 - off, 1),
        (lambda x, y, off: x**-2 - y <= -8 / 9 - off, 1),
        (lambda x, y, off: 1 / x <= 1 / 3 - off, 0),
        (lambda x, y, off: dm.exp(x) - y == math.exp(3) + off, 0),
    ],
)
def test_rules_prove_infeasibility_beyond_the_tolerance_only(row, y_lb, off, empty):
    # Each row holds at x = 3 but for ``off``, and x = 3 is an end of the interval.
    from discopt._relax.nonlinear_bound_tightening import tighten_nonlinear_bounds

    m = dm.Model("ends")
    x, y = m.continuous("x", lb=1, ub=3), m.continuous("y", lb=y_lb, ub=1)
    m.subject_to(row(x, y, off))
    m.minimize(x)
    stats = tighten_nonlinear_bounds(m, np.array([1.0, y_lb]), np.array([3.0, 1.0]))[2]
    assert stats.infeasible is empty, stats
    if empty:  # and else there may be no answer: x = 3 is within the tolerance, no more
        assert m.solve(time_limit=30).status == "infeasible"


@pytest.mark.parametrize("off, empty", [(1e-9, False), (1e-3, True)])
@pytest.mark.parametrize(
    "row",
    [
        lambda x, y, off: x**2 + y**2 <= 9 - off,
        lambda x, y, off: dm.sqrt(x**2 + y**2) <= 3 - off,
        lambda x, y, off: x**2 + 3 * x + y**2 <= 18 - off,
    ],
)
def test_sums_of_squares_prove_infeasibility_beyond_the_tolerance_only(row, off, empty):
    from discopt._relax.nonlinear_bound_tightening import tighten_nonlinear_bounds

    m = dm.Model("ends")
    x, y = m.continuous("x", lb=3, ub=5), m.continuous("y", lb=0, ub=1)
    m.subject_to(row(x, y, off))
    m.minimize(x)
    stats = tighten_nonlinear_bounds(m, np.array([3.0, 0.0]), np.array([5.0, 1.0]))[2]
    assert stats.infeasible is empty, stats
    if empty:  # and else there may be no answer: x = 3 is within the tolerance, no more
        assert m.solve(time_limit=30).status == "infeasible"


# --- decimal data ---------------------------------------------------------------------


@rust_solver
@both_routes
@pytest.mark.parametrize("scale", [1.0, 1e3, 1e5, 1e7])
def test_a_row_of_decimal_data_may_miss_by_its_rounding(solver, scale):
    # One rounding at 1e5 is 1.5e-11. Rows over integers were held to 1e-12, so the point
    # the engine had found was thrown away: "unknown", or the time limit.
    a, b, c = 0.1 * scale, 0.2 * scale, 0.3 * scale
    m = dm.Model("integers")
    x = m.integer("x", lb=0, ub=50, shape=(3,))
    m.subject_to(a * x[0] + b * x[1] == c * x[2] + (a * 7 + b * 11 - c * 3))
    m.minimize(x[0] + 2 * x[1] + x[2])
    _certified(m.solve(solver=solver, time_limit=30), 20.0)

    m = dm.Model("product")
    x = m.integer("x", lb=0, ub=2000, shape=(2,))
    m.subject_to(a * x[0] * x[1] == a * 1003 * 1009)
    m.minimize(x[0] + x[1])
    _certified(m.solve(solver=solver, time_limit=30), 2012.0)

    m = dm.Model("numbers")
    x, y = m.continuous("x", lb=a, ub=a), m.continuous("y", lb=b, ub=b)
    z = m.binary("z")
    m.subject_to(x + y == c)
    m.minimize(z)
    _certified(m.solve(solver=solver, time_limit=30), 0.0)


@rust_solver
@both_routes
def test_a_row_of_numbers_beyond_its_rounding_is_infeasible(solver):
    m = dm.Model("numbers")
    x = m.integer("x", lb=0, ub=3)
    m.subject_to(0 * x + 100000.1 + 200000.2 == 300000.3 + 1e-4)
    m.minimize(x)
    assert m.solve(solver=solver, time_limit=30).status == "infeasible"


# Over x, y, z in 0..2, with a point that only floating point takes for one: the 1 is less
# than what one rounding has at 2^53.
WHOLE = {
    "lost": lambda x, y, z: [M * x + z - M * y <= 0, x >= y, z >= 1, x >= 1],
    "short": lambda x, y, z: [M * x + z - M * y >= 1, x <= y, z <= 0],
    "one of two": lambda x, y, z: [M * x + z - M * y >= 2, x <= y, z <= 1, x >= 1],
    "square": lambda x, y, z: [M * x * x + z - M * y >= 1, x * x <= y, z <= 0],
    "product": lambda x, y, z: [M * x * z + z - M * y * z <= 0, x >= y, z >= 1, y >= 1],
}


@rust_solver
@both_routes
@pytest.mark.parametrize("name", WHOLE)
def test_whole_numbers_of_any_size_are_not_rounded(solver, name):
    # All were infeasible, and certified optimal on one route or the other.
    from discopt.validation.feasibility import verify_point

    m = dm.Model("whole")
    x, y, z = (m.integer(n, lb=0, ub=2) for n in "xyz")
    m.subject_to(WHOLE[name](x, y, z))
    m.minimize(z)
    result = m.solve(solver=solver, time_limit=10)
    assert result.objective is None and result.status in ("infeasible", "unknown"), result
    # In "lost" and "product" the row holds in floating point, by no more than rounding.
    point = [1.0, 1.0, 1.0] if name in ("lost", "product") else [1.0, 1.0, 0.0]
    assert not verify_point(m, np.array(point)).ok


@pytest.mark.parametrize("off, ok", [(0.0, True), (1.0, False), (0.375, False)])
def test_a_point_is_verified_on_whole_numbers_and_on_decimal_ones(off, ok):
    from discopt.validation.feasibility import verify_point

    # The decimal row misses by one rounding of 3e14, 0.0625, and is taken to hold.
    m = dm.Model("sizes")
    x, y = (m.integer(n, lb=0, ub=2) for n in "xy")
    m.subject_to(M * x + 1 - M * y <= 1 - off)
    m.subject_to(100000000000000.1 * x + 200000000000000.2 * y == 300000000000000.3)
    m.minimize(x)
    assert verify_point(m, np.array([1.0, 1.0])).ok is ok


@rust_solver
@both_routes
def test_a_whole_number_that_rounding_loses_counts(solver):
    m = dm.Model("whole")
    x, y, z = (m.integer(n, lb=0, ub=2) for n in "xyz")
    m.subject_to([M * x + z - M * y >= 1, x <= y, x >= 1])
    m.minimize(z)
    _certified(m.solve(solver=solver, time_limit=10), 1.0)


@rust_solver
@both_routes
@pytest.mark.parametrize("c", [0.04, 0.37, 1 / 3])
def test_a_model_of_decimal_data_is_unbounded(solver, c):
    m = dm.Model("ray")
    x = m.continuous("x", lb=0, ub=math.inf)
    z = m.integer("z", lb=0, ub=math.inf)
    m.subject_to(9 * z >= c * x)
    m.subject_to(9 * z <= c * x)
    m.maximize(x)
    assert m.solve(solver=solver, time_limit=30).status == "unbounded"


@rust_solver
@both_routes
@models
@pytest.mark.parametrize("limit", [-1, -1e9])
def test_a_negative_time_limit_is_spent(solver, build, limit):
    # 5 % of the limit is kept back for the last steps: of -1e9 s, that left 5e7 s.
    m, _ = build()
    result = m.solve(solver=solver, time_limit=limit)
    assert result.status == "time_limit" and not result.gap_certified, result


# Iteration 10: factors that no floating-point number holds.


@rust_solver
@both_routes
def test_a_factor_that_is_rounded_proves_nothing(solver):
    # 1e16 + 1 is rounded to 1e16, and the row held nowhere: certified infeasible.
    m = dm.Model("rounded")
    x, y = m.binary("x"), m.binary("y")
    m.subject_to(-1e16 * y + x * x - 2 * y + 1e16 * x * x == -1)
    m.minimize(-5 * y * y)
    result = m.solve(solver=solver, time_limit=10)
    if solver is None:  # an older route, whose proof is not for the row as given
        assert result.status in ("feasible", "optimal") and result.objective == pytest.approx(-5.0)
        assert result.bound is None or result.bound <= -5.0 + 1e-6
    else:
        _certified(result, -5.0)


@rust_solver
@both_routes
def test_a_linear_row_with_a_rounded_factor_is_not_infeasible(solver):
    # x = y = 1 is a point. The older MILP route answered infeasible.
    m = dm.Model("rounded")
    x, y = (m.integer(n, lb=1, ub=2) for n in "xy")
    z = m.integer("z", lb=-1, ub=3)
    m.subject_to(1.0 * x - 1e16 * y + 1e16 * x - 3.0 == -2.0)
    m.minimize(2.0 * z + 0.5 * x)
    result = m.solve(solver=solver, time_limit=10)
    assert result.status != "infeasible" and not (result.objective or 0.0) < -1.5 - 1e-6
    assert result.objective is None or result.objective == pytest.approx(-1.5)
    assert result.bound is None or result.bound <= -1.5 + 1e-6


@rust_solver
@both_routes
def test_a_row_moved_out_for_its_rounding_lets_no_point_in(solver):
    # The row is off by 1.002 at (2, 1), which was certified optimal.
    from discopt.validation.feasibility import verify_point

    m = dm.Model("moved")
    x, y = m.integer("x", lb=0, ub=2), m.integer("y", lb=-1, ub=1)
    m.subject_to(
        -1e16 * x + 0.5 * x * y + 1e16 * y + 0.001 * x * y - 5.0 * y * y + 1.0
        == -1.0000000000000004e16
    )
    m.minimize(-x)
    assert not verify_point(m, np.array([2.0, 1.0])).ok
    result = m.solve(solver=solver, time_limit=10)
    assert not result.gap_certified
    assert result.bound is None or result.bound <= 0.0


@rust_solver
@both_routes
@pytest.mark.parametrize("k", [1.0, 1e9, 1e12, M])
def test_a_cone_of_large_numbers_keeps_its_points(solver, k):
    # Written with a norm the row is lost in k^2: (0, 1) is a point, certified infeasible.
    m = dm.Model("cone")
    x, y = m.integer("x", lb=0, ub=3), m.integer("y", lb=1, ub=2)
    m.subject_to(2 * x * y + k * x - k * y * y >= -2 * k + min(8, k / 2))
    m.minimize(3 * y + 1.5 * x)
    result = m.solve(solver=solver, time_limit=10)
    if solver is None and k > 1e9:  # an older route, which has the point and no proof
        assert result.status in ("feasible", "optimal") and result.objective == pytest.approx(3.0)
    else:
        _certified(result, 3.0)


@rust_solver
@both_routes
def test_an_integer_at_its_value_has_no_room(solver):
    # At (2, 0, 0) the row is off by 1. Presolve fixed all columns there: certified optimal.
    from discopt.validation.feasibility import verify_point

    big = 2.0**60
    m = dm.Model("fixed")
    x, y = m.integer("x", lb=0, ub=3), m.integer("y", lb=0, ub=1)
    z = m.integer("z", lb=-1, ub=2)
    m.subject_to(3 * z + big * x * x + 0.5 * x - big * y == 4 * big)
    m.minimize(0.5 * x * y + big * y * z - big * z * z)
    assert not verify_point(m, np.array([2.0, 0.0, 0.0])).ok
    result = m.solve(solver=solver, time_limit=10)
    assert not result.gap_certified or result.status == "infeasible"


def test_an_lp_without_rows_is_scaled():
    from discopt._relax.milp_relaxation import equilibrate_relaxation_lp

    for shape in [(0, 2), (2, 0)]:
        b, bounds = np.zeros(shape[0]), [(0.0, 1.0)] * shape[1]
        c, a, rhs, box, scale = equilibrate_relaxation_lp(
            np.ones(shape[1]), np.zeros(shape), b, bounds, None
        )
        assert a.shape == shape and scale.tolist() == [1.0] * shape[1]
        assert c.tolist() == [1.0] * shape[1] and rhs is b and box is bounds


# Iteration 11: what the correction of iteration 10 left out.


def _no_false_proof(result, value):
    """``value`` is the minimum: it is found or not, and nothing past it is proven."""
    assert result.status not in ("infeasible", "unbounded"), result
    assert result.objective is None or result.objective >= value - 1e-6, result
    assert result.bound is None or result.bound <= value + 1e-6, result


@rust_solver
@both_routes
@pytest.mark.parametrize("p", [1, 2])
def test_a_column_with_little_room_does_not_make_up_for_a_factor(solver, p):
    # Only x = y = 1, z = 0 is a point. The room of z, a thousandth, was taken to meet the
    # unit lost in 1e16 + 1: certified infeasible for p = 1.
    m = dm.Model("room")
    x, y = m.binary("x"), m.binary("y")
    z = m.continuous("z", lb=0.0, ub=1e-3)
    m.subject_to(1e16 * x**p + x**p - 1e16 * y**p - 2.0 * y**p + z == -1.0)
    m.minimize(-y)
    result = m.solve(solver=solver, time_limit=10)
    _no_false_proof(result, -1.0)
    if p == 2:
        # The LP engine cannot decide the linear one, and says so.
        assert result.objective == pytest.approx(-1.0)
    if (solver, p) == ("rust", 2):
        _certified(result, -1.0)


def _cancels(x, y):
    """0.5 at (1, 1), with two factors that no floating-point number holds."""
    big = 2.0**53
    return 1e16 * x**2 + x**2 - 1e16 * y**2 - 2.0 * y**2 + big + 1.5 - big


@rust_solver
@both_routes
def test_a_factor_rounded_within_a_function_cuts_off_no_point(solver):
    # exp(0.5) >= 1.2 at the only point: certified infeasible.
    m = dm.Model("within")
    x, y = m.binary("x"), m.binary("y")
    m.subject_to(x + y == 2)
    m.subject_to(dm.exp(_cancels(x, y)) >= 1.2)
    m.minimize(-x)
    result = m.solve(solver=solver, time_limit=10)
    _no_false_proof(result, -1.0)
    if solver == "rust":
        _certified(result, -1.0)


@rust_solver
@both_routes
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_factor_rounded_within_an_objective_proves_no_bound(solver, sign):
    m = dm.Model("within")
    x, y = m.binary("x"), m.binary("y")
    m.subject_to(x + y == 2)
    m.minimize(sign * dm.exp(_cancels(x, y)))
    result = m.solve(solver=solver, time_limit=3)
    assert not result.gap_certified or result.objective == pytest.approx(sign * math.exp(0.5))
    assert result.bound is None or result.bound <= sign * math.exp(0.5) + 1e-6


@rust_solver
@both_routes
def test_the_square_of_a_sum_that_loses_a_unit(solver):
    # (2^53 x + 3) - 2^53 x is 3, and 4 in floating point. Corrected to first order its
    # square was 8, which passed for a point of the row and for the minimum.
    for row in (True, False):
        m = dm.Model("square")
        x = m.integer("x", lb=1, ub=1)
        z = m.integer("z", lb=0, ub=2)
        s = (M * x + 3.0) - M * x
        if row:
            m.subject_to(s * s <= 8.5 + z)
            m.minimize(z)
        else:
            m.minimize(s * s + z)
        value = 1.0 if row else 9.0
        result = m.solve(solver=solver, time_limit=10)
        assert not result.gap_certified or result.objective == pytest.approx(value), result
        assert result.bound is None or result.bound <= value + 1e-6


@pytest.mark.parametrize("off, ok", [(0.0, True), (0.01, False), (0.4, False)])
def test_a_number_that_cancels_explains_no_miss(off, ok):
    # C x - C y is 0 at x = y, whatever number C is short for.
    from discopt.validation.feasibility import verify_point

    c = 100000000000000.1
    m = dm.Model("cancels")
    x, y = (m.integer(n, lb=0, ub=2) for n in "xy")
    m.subject_to(c * x - c * y >= off)
    m.minimize(x)
    assert verify_point(m, np.array([1.0, 1.0])).ok is ok
    # Two numbers are each off by their own rounding.
    m = dm.Model("two")
    x, y = (m.integer(n, lb=0, ub=2) for n in "xy")
    m.subject_to(c * x - (c + 0.03125) * y >= 0.0)
    m.minimize(x)
    assert verify_point(m, np.array([1.0, 1.0])).ok


@rust_solver
def test_a_linear_model_is_solved_as_one_where_a_bound_misses_a_row_by_a_rounding(monkeypatch):
    # 0.4 * 600000 is 240000.00000000003. The point was refused, so the linear method had
    # none and the model went to the spatial search. Recentred, the row is another one.
    monkeypatch.setenv("DISCOPT_RECENTRE", "0")
    m = dm.Model("rounding")
    x = m.integer("x", lb=0, ub=3)
    y = m.continuous("y", lb=600000.0, ub=600600.0)
    m.subject_to(0.4 * y <= 240000.0)
    m.minimize(x - y)
    result = m.solve(solver="rust", time_limit=10)
    _certified(result, -600000.0)
    assert result.solver_stats["rust/method"] != "spatial", result.solver_stats


@rust_solver
@pytest.mark.parametrize("recentre", ["0", "1"])
@pytest.mark.parametrize("kind", ["linear", "nonlinear", "integer"])
def test_a_bound_that_was_computed_may_not_miss_a_row(monkeypatch, kind, recentre):
    # 3 * fl(1e6 / 3) is 5.8e-11 short of 1e6, so no point of the box is feasible. The value
    # of x counted as a decimal someone wrote, and its rounding made up for the miss.
    monkeypatch.setenv("DISCOPT_RECENTRE", recentre)
    third = 1e6 / 3
    assert 3 * Fraction(third) < 10**6
    m = dm.Model("computed")
    x = m.continuous("x", lb=0, ub=third)
    if kind == "linear":
        m.subject_to(3 * x >= 1e6)
        m.minimize(x)
    elif kind == "nonlinear":
        y = m.continuous("y", lb=0, ub=0.0)
        m.subject_to(3 * x + y**2 >= 1e6)
        m.minimize(x + dm.exp(y**2))
    else:
        z = m.integer("z", lb=0, ub=3)
        m.subject_to(3 * x - z**2 >= 1e6)
        m.minimize(x + dm.exp(z))
    result = m.solve(solver="rust", time_limit=10)
    assert result.status in ("unknown", "infeasible"), result.status
    assert result.objective is None


@rust_solver
@both_routes
@pytest.mark.parametrize("axis", [(0, 1), (0, 2), (-1, 1), (2, 0, 1), 1], ids=str)
def test_a_sum_over_several_axes_is_that_of_numpy(solver, axis):
    rng = np.random.default_rng(3)
    w = rng.integers(-3, 4, (2, 1, 2)).astype(float)
    m = dm.Model("axes")
    x = m.integer("x", shape=w.shape, lb=0, ub=2)
    total = dm.sum(w * x**2, axis=axis)
    points = np.array(list(itertools.product(range(3), repeat=w.size))).reshape(-1, *w.shape)
    by_hand = np.array([np.sum(w * p**2, axis=axis) for p in points])
    m.subject_to(total <= 4.5)
    m.maximize(dm.sum(total) + 0.25 * x[0, 0, 0])
    holds = np.all(by_hand.reshape(len(points), -1) <= 4.5, axis=1)
    values = by_hand.reshape(len(points), -1).sum(axis=1) + 0.25 * points[:, 0, 0, 0]
    result = m.solve(solver=solver, time_limit=30)
    assert result.status == "optimal" and result.gap_certified
    assert result.objective == pytest.approx(values[holds].max(), abs=1e-4)


def test_an_axis_named_twice_is_refused_by_the_extension():
    from discopt._rust import model_to_repr
    from discopt.modeling.core import SumExpression

    m = dm.Model("twice")
    x = m.integer("x", shape=(2, 2), lb=0, ub=1)
    m.minimize(dm.sum(x))
    m._objective.expression = SumExpression(x, axis=(0, 0))
    with pytest.raises(ValueError, match="twice|axis"):
        model_to_repr(m, getattr(m, "_builder", None))


def test_an_extension_that_cannot_look_for_rounded_factors_says_so(monkeypatch):
    from discopt import _repr_cache, _rust

    m = dm.Model("old")
    x = m.integer("x", lb=0, ub=1)
    m.minimize(x)
    monkeypatch.delattr(_rust, "is_rounded_py", raising=False)
    with pytest.warns(RuntimeWarning, match="Rebuild"):
        assert not _repr_cache.rounds_a_factor(m, None)


def test_a_jacobian_that_fails_is_reported(caplog, monkeypatch):
    from discopt._relax._fallback import FALLBACK_WARNINGS
    from discopt.validation import feasibility

    def broken(*_):
        raise ZeroDivisionError("no slope")

    m = dm.Model("broken")
    x = m.integer("x", lb=0, ub=3)
    m.subject_to(2 * x <= 4)
    m.minimize(x)
    monkeypatch.setattr(feasibility, "screen_jacobian", broken)
    FALLBACK_WARNINGS.seen.clear()
    with caplog.at_level("WARNING"):
        assert feasibility.check_constraints(m, np.array([2.0])).ok
    assert "ZeroDivisionError" in caplog.text


def test_a_home_is_not_a_pole_where_an_atom_has_no_rule():
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval_traced
    from discopt._relax.gdp_reformulate import _defined_home

    m = dm.Model("home")
    t, p = m.continuous("t", lb=0, ub=2), m.continuous("p", lb=1, ub=2)
    row = (t - 1.0) ** p + 1.0 / t
    at_0 = {t: Interval.point(np.array(0.0)), p: Interval.point(np.array(1.0))}
    _, no_rule, undefined = evaluate_interval_traced(row, None, at_0)
    assert no_rule and undefined  # both, and the point nearest 0 was taken
    home = _defined_home(row, {"t": t, "p": p}, {})
    assert home is not None and home["t"] != 0.0


@rust_solver
@both_routes
@pytest.mark.parametrize("scale", [1e6, 1e7])
def test_the_unit_of_a_row_does_not_change_the_optimum(solver, scale):
    # The rows times 1e6 are the same model. Propagation in the MILP engine moved a bound that
    # came within 1e-9 of the opposite one on to it, `t >= -1.4e-11` to 4e-12, and called the
    # branch with the optimum empty by `1e6 t <= 0`: 698.777 (rust) and 837.445 were certified.
    path = Path(__file__).parent / "data" / "minlplib_nl" / "syn05hfsg.nl"
    m = rescale_rows(dm.from_nl(str(path)), scale)
    r = m.solve(solver=solver, time_limit=60)
    assert r.status == "optimal" and r.gap_certified, r
    assert r.objective == pytest.approx(837.7324009, rel=1e-4)
    assert r.bound >= 837.7324009 * (1 - 1e-9)
