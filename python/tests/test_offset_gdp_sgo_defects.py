"""Five defects found by random small models checked against enumeration.

* A certified optimum was withheld when an integer variable sits far from zero: the
  recentred twin judged a row's rounding at the size of the shifted variable.
* ``gdp_method="hull"`` raised ``TypeError`` on a fractional power whose base is
  negative at the origin.
* The logic-based GDP methods crashed when an indicator is an element of an array.
* Disjunctions refused bounded functions with "its interval enclosure is unbounded".
* ``solver="sgo"`` returned scalars with shape ``(1,)`` and accepted incumbents the
  model's own feasibility check then refused.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt._relax.gdp_reformulate import _bound_expression, _BoundMemo, _gdp_body_bounds
from discopt.modeling._recentre import recentre
from discopt.modeling.core import Constraint
from discopt.validation.exact import _resolve
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.smoke

# --- integers far from zero -------------------------------------------------

ROWS = ("expression", "block", "array", "nonlinear")


def _offset_model(how, rhs=49999.9999):
    """min y0 + y1 with ``y1 - 0.0001 y0 == rhs``: only (1, 50000) is feasible."""
    m = Model()
    y = m.integer("y", shape=(2,), lb=[1, 50000], ub=[2, 50001])
    a = np.array([[-0.0001, 1.0]])
    if how == "block":
        m.add_linear_constraints(a, y, "==", np.array([rhs]))
    elif how == "array":
        m.subject_to(a @ y == np.array([rhs]))
    elif how == "expression":
        m.subject_to(y[1] - 0.0001 * y[0] == rhs)
    else:
        m.subject_to(y[1] - 0.0001 * y[0] * y[0] == rhs)
    m.minimize(y[0] + y[1])
    return m


@pytest.mark.parametrize("how", ROWS)
@pytest.mark.xfail(
    strict=True,
    reason="regression of the route removal: the Rust solver has no recentring "
    "(discopt.modeling._recentre) and finds no point ('unknown', bound 50001, the optimum); "
    "main certified these on routes that solve the recentred model",
)
def test_optimum_far_from_zero_is_certified(how):
    r = _offset_model(how).solve(time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(50001.0, abs=1e-6)
    assert np.allclose(r.x["y"], [1, 50000])


@pytest.mark.parametrize("how", ROWS)
@pytest.mark.parametrize("miss", [0.0, 1e-10, 1e-9, 1e-8, 1e-6])
def test_recentred_verdict_is_the_declared_verdict(how, miss):
    """Rounding at the size of the shift is forgiven (``4 n u * 5e4`` is about 2e-10);
    a miss above it is not."""
    m = _offset_model(how, 49999.9999 + miss)
    rc = recentre(m)
    declared = verify_point(m, np.array([1.0, 50000.0])).ok
    assert declared == (miss < 1e-9)
    shift = np.concatenate([np.ravel(c) for c in rc.shifts.values()]) if rc.shifts else None
    assert shift is not None and np.any(shift != 0.0)
    z = np.array([1.0, 50000.0]) - shift
    for twin in (rc.model, rc.model.clone()):
        if how in ("block", "array") and twin is not rc.model:
            continue  # a copied block carries no record of its declared rows
        assert verify_point(twin, z).ok == declared


@pytest.mark.parametrize("lazy", [False, True])
def test_builder_rows_of_a_twin_know_their_declared_row(lazy):
    m = Model()
    y = m.integer("y", shape=(2,), lb=[50000, 1], ub=[50003, 4])
    m.add_linear_constraints(np.array([[1.0, 0.5], [0.0, 1.0]]), y, "<=", np.array([50002.0, 3.0]))
    m.add_linear_constraints(np.array([[1.0, -1.0]]), y, ">=", np.array([49998.0]))
    m.minimize(y[0])
    twin = recentre(m).model
    rows = twin._builder_linear_constraints(lazy=lazy)
    declared = m._builder_linear_constraints(lazy=False)
    assert len(rows) == len(declared) == 3
    for row, origin in zip(rows, declared, strict=True):
        assert isinstance(row, Constraint) and row.body is not None
        model, body, shift = _resolve(twin, row)
        assert model is m and str(body) == str(origin.body)
        assert np.any(shift == 50000.0) or np.max(np.abs(shift)) > 1000
    # A row declared after the twin was built is not one the record describes.
    m.add_linear_constraints(np.array([[1.0, 0.0]]), y, "<=", np.array([50003.0]))
    late = twin._builder_linear_constraints(lazy=lazy)
    assert len(late) == 3 and all(_resolve(twin, row)[2] is None for row in late)


# --- GDP lowerings ----------------------------------------------------------

METHODS = ("big-m", "mbigm", "hull", "auto")


@pytest.mark.parametrize("method", METHODS)
def test_fractional_power_that_is_not_real_at_the_origin(method):
    """``(3x - 1.7)**0.5`` is defined on the whole box and complex at ``x = 0``."""
    m = Model()
    x = m.continuous("x", lb=1, ub=3)
    m.either_or([[(3 * x - 1.7) ** 0.5 <= 1.5], [x >= 2]])
    m.maximize(-((x - 1.6) ** 2))
    r = m.solve(time_limit=60, gdp_method=method)
    # First disjunct: x <= 3.95/3; second: x >= 2.
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-((3.95 / 3 - 1.6) ** 2), abs=1e-4)


@pytest.mark.parametrize("method", ["loa", "gloa", "ric"])
@pytest.mark.parametrize("block", [False, True])
def test_indicator_that_is_an_array_element(method, block):
    m = Model()
    x = m.continuous("x", lb=0, ub=4)
    b = m.binary("b", shape=(2,))
    if block:
        m.either_or([[dm.exp(x) <= 3], [x >= 3]], name="d")
    m.if_then(b[1], [x <= 1])
    m.subject_to(b[0] + b[1] == 1)
    m.minimize(-x - 5 * b[1])
    r = m.solve(time_limit=60, gdp_method=method)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-6.0, abs=1e-4)


def test_repr_of_an_array_element_indicator():
    from discopt.gdp import gdp_tree

    m = Model()
    x = m.continuous("x", lb=0, ub=4)
    y = m.boolean("Y", shape=(2,))
    assert repr(y[1]) == f"BooleanVar({y[1].variable!r})"
    assert repr(m.boolean("Z")) == "BooleanVar(Z)"
    b = m.binary("b", shape=(2,))
    m.if_then(b[1], [x <= 1])
    m.minimize(x)
    assert f"BooleanVar({b[1]!r})" in repr(gdp_tree(m))


# name: (expression, numpy value, box)
FUNCTIONS = {
    "log2": (dm.log2, np.log2, (0.5, 9)),
    "log10": (dm.log10, np.log10, (0.5, 9)),
    "log1p": (dm.log1p, np.log1p, (-0.5, 4)),
    "tan": (dm.tan, np.tan, (-1, 1.2)),
    "atan": (dm.atan, np.arctan, (-3, 5)),
    "asin": (dm.asin, np.arcsin, (-0.5, 0.9)),
    "acos": (dm.acos, np.arccos, (-0.5, 0.9)),
    "sinh": (dm.sinh, np.sinh, (-2, 1)),
    "cosh": (dm.cosh, np.cosh, (-2, 1)),
    "tanh": (dm.tanh, np.tanh, (-2, 1)),
    "asinh": (dm.asinh, np.arcsinh, (-2, 1)),
    "acosh": (dm.acosh, np.arccosh, (1, 4)),
    "atanh": (dm.atanh, np.arctanh, (-0.5, 0.9)),
    "erf": (dm.erf, np.vectorize(__import__("math").erf), (-2, 1)),
    "sigmoid": (dm.sigmoid, lambda t: 1 / (1 + np.exp(-t)), (-3, 5)),
    "softplus": (dm.softplus, lambda t: np.log1p(np.exp(t)), (-3, 5)),
    "x**-2": (lambda e: e**-2, lambda t: t**-2.0, (0.5, 3)),
    "x**-3": (lambda e: e**-3, lambda t: t**-3.0, (-3, -0.5)),
    "x**-0.5": (lambda e: e**-0.5, lambda t: t**-0.5, (0.5, 3)),
    "2**x": (lambda e: 2.0**e, lambda t: 2.0**t, (-3, 2)),
    "0.5**x": (lambda e: 0.5**e, lambda t: 0.5**t, (-3, 2)),
    "max": (lambda e: dm.maximum(e, 1 - e), lambda t: np.maximum(t, 1 - t), (-1, 3)),
    "min": (lambda e: dm.minimum(e, 1 - e), lambda t: np.minimum(t, 1 - t), (-1, 3)),
}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_bounded_function_has_a_sound_finite_enclosure(name):
    f, g, (lo, hi) = FUNCTIONS[name]
    m = Model()
    x = m.continuous("x", lb=lo, ub=hi)
    body = f(x)
    low, high = _gdp_body_bounds(body, m)
    values = g(np.linspace(lo, hi, 4001))
    span = float(np.ptp(values))
    assert np.isfinite(low) and np.isfinite(high)
    assert low <= values.min() and values.max() <= high
    # An endpoint evaluation, not a loose bound (max/min treat their arguments apart).
    slack = 1.0 if name in ("max", "min") else 1e-6
    assert high - low <= span * (1 + slack)


def test_the_new_rules_are_for_the_gdp_lowerings_only():
    """OBBT and the factorable reformulation share the function and must not move."""
    m = Model()
    x = m.continuous("x", lb=0.5, ub=2)
    checked = 0
    for body in (dm.tanh(x), x**-2, 2.0**x, dm.maximum(x, 1 - x)):
        assert _bound_expression(body, m) == (-np.inf, np.inf)
        assert np.all(np.isfinite(_bound_expression(body, m, _BoundMemo(array_reductions=True))))
        checked += 1
    assert checked == 4


def test_power_with_a_pole_in_the_box_stays_unbounded():
    m = Model()
    x = m.continuous("x", lb=-1, ub=2)
    for body in (x**-2, x**-1, x**-0.5):
        low, high = _gdp_body_bounds(body, m)
        assert low == -np.inf or high == np.inf


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", ["tanh", "log10", "x**-2", "2**x", "max"])
def test_disjunction_over_a_bounded_function(name, method):
    """Each disjunct caps the function at its value at one point: max x is that point."""
    f, g, (lo, hi) = FUNCTIONS[name]
    m = Model()
    x = m.continuous("x", lb=lo, ub=hi)
    cap = lo + 0.75 * (hi - lo)
    row = f(x) >= float(g(cap)) if name == "x**-2" else f(x) <= float(g(cap))
    m.either_or([[row], [x <= lo + 0.1]])
    m.maximize(x)
    r = m.solve(time_limit=60, gdp_method=method)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(cap, abs=1e-3)


# --- solver="sgo" -----------------------------------------------------------


def test_sgo_returns_the_declared_shapes():
    m = Model()
    x = m.continuous("x", lb=1, ub=5)
    y = m.continuous("y", shape=(2,), lb=1, ub=5)
    m.minimize(x * y[0] - 0.5 * x**0.5 * y[1] ** 0.5)
    r = m.solve(solver="sgo", time_limit=30)
    assert np.shape(r.x["x"]) == () and np.shape(r.x["y"]) == (2,)
    assert float(r.x["x"]) == pytest.approx(float(r.value(x)))


def test_sgo_incumbent_holds_on_a_row_with_small_terms():
    """At the optimum both sides of the row are 1.2e-4, so an absolute 1e-6 test lets
    ``x`` stop short of feasible. The engine ended in ``error`` with no point."""
    rhs = 0.00012333794494959167
    p = 1.3719470136498204
    m = Model()
    x = m.continuous("x", lb=0.5, ub=5000)
    y = m.continuous("y", lb=0.5, ub=2.5)
    m.minimize(2 * x**2 * y**-0.5 + x * y - x**0.5 * y**0.5)
    m.subject_to(x**-1 * y**-p <= rhs)
    r = m.solve(solver="sgo", time_limit=60)
    x_star = 2.5**-p / rhs
    best = 2 * x_star**2 * 2.5**-0.5 + 2.5 * x_star - (2.5 * x_star) ** 0.5
    assert r.status == "optimal" and r.gap_certified
    assert r.bound <= best * (1 + 1e-9) and r.objective == pytest.approx(best, rel=2e-4)
