"""Infinities hidden at a pole, bulk rows dropped by a rewrite, and an integer ``if_else``."""

from __future__ import annotations

import itertools
from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt import transformations as T
from discopt.bilevel import BilevelProblem
from discopt.gp import classify_gp, classify_gp_minlp
from discopt.modeling.core import Constant, Constraint
from discopt.stochastic import CVaR, MeanCVaR, ScenarioSet, build_extensive_form
from discopt.validation.domains import _lattice, domain_guards
from discopt.validation.feasibility import verify_point


def _solve(m):
    return m.solve(time_limit=30)


# --- an infinity that the enclosing function makes finite -------------------------------

ABSORBED = {
    "exp(log)": (lambda x: dm.exp(dm.log(x)), 1.0),
    "exp(-1/x)": (lambda x: dm.exp(-1 / x), np.exp(-1.0)),
    "tanh(log)": (lambda x: dm.tanh(dm.log(x)), 0.0),
    "x/(1/x)": (lambda x: x / (1 / x), 1.0),
    "x/x**-0.5": (lambda x: x / x**-0.5, 1.0),
    "(x**-1)**-1": (lambda x: (x**-1) ** -1, 1.0),
}


@pytest.mark.parametrize("name", ABSORBED)
def test_a_pole_under_an_absorbing_function_is_not_a_point(name):
    f, best = ABSORBED[name]
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.minimize(f(x))
    assert not verify_point(m, np.array([0.0]), with_objective=True).ok
    assert verify_point(m, np.array([1.0]), with_objective=True).ok
    r = _solve(m)
    assert r.objective == pytest.approx(best, abs=1e-6)
    assert float(r.value(x)) == pytest.approx(1.0)


def test_a_row_does_not_hold_at_an_absorbed_pole():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.subject_to(5 / dm.log(x) >= -1)
    m.minimize(x)
    assert _solve(m).objective == pytest.approx(2.0)


def test_a_continuous_pole_keeps_its_limit_only_where_it_has_one():
    m = Model()
    x = m.continuous("x", lb=0, ub=3)
    y = m.continuous("y", lb=-1, ub=1)
    assert domain_guards([dm.exp(-1 / (8.3 * x))]) == []  # tends to 0 at x = 0
    assert domain_guards([dm.exp(-(y**-2))]) == []  # from both sides
    assert domain_guards([dm.exp(dm.log(x))]) == []
    assert len(domain_guards([dm.atan(1 / y)])) == 1  # -pi/2 and pi/2 at y = 0
    assert domain_guards([1 / x + dm.log(x) - 3 / (x + 1)]) == []  # nothing absorbs


def test_no_certificate_for_atan_across_its_pole():
    m = Model()
    x = m.continuous("x", lb=-1, ub=0)
    m.subject_to(dm.atan(1 / x) >= 1)  # 1 / x < 0 on the whole box
    m.minimize(x)
    r = _solve(m)
    assert r.x is None
    assert r.status != "optimal"


@pytest.mark.parametrize("bad", ["literal", "parameter"])
def test_an_undefined_constant_under_max_leaves_no_point(bad):
    m = Model()
    x = m.integer("x", lb=1, ub=3)
    c = Constant(-1.0) if bad == "literal" else m.parameter("p", -1.0)
    m.minimize(dm.maximum(dm.sqrt(c), x))
    assert not verify_point(m, np.array([1.0]), with_objective=True).ok
    assert _solve(m).objective is None
    if bad == "parameter":
        c.value = 4.0
        assert _solve(m).objective == pytest.approx(2.0)


def test_a_division_by_a_cancelled_denominator_does_not_crash():
    m = Model()
    x, y = m.continuous("x", lb=0, ub=3), m.continuous("y", lb=0, ub=3)
    m.minimize(x / (y - y))
    r = _solve(m)
    assert r.objective is None


# --- if_else ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cond, holds",
    [
        (lambda x: x >= 3, lambda v: v >= 3),
        (lambda x: x <= 3, lambda v: v <= 3),
        (lambda x: 0.5 * x >= 1.25, lambda v: v >= 2.5),
        (lambda x: x**2 >= 9, lambda v: v * v >= 9),
        (lambda x: x * (x - 1) <= 6, lambda v: v * (v - 1) <= 6),
        (lambda x: Constraint(x - 3, ">=", 0.0), lambda v: v >= 3),
        (lambda x: x >= 0, lambda v: True),
        (lambda x: x >= 9, lambda v: False),
    ],
)
@pytest.mark.parametrize("sign", [1, -1])
def test_if_else_on_an_integer_condition_has_no_shared_point(cond, holds, sign):
    m = Model()
    x = m.integer("x", lb=0, ub=5)
    w = m.if_else(cond(x), 10.0, x * 1.0)
    m.minimize(sign * w - 2 * x)
    best = min(sign * (10.0 if holds(v) else v) - 2 * v for v in range(6))
    assert _solve(m).objective == pytest.approx(best, abs=1e-5)


def test_if_else_follows_a_parameter_threshold():
    m = Model()
    x = m.integer("x", lb=0, ub=5)
    p = m.parameter("p", 3.0)
    w = m.if_else(x >= p, 10.0, x * 1.0)
    m.minimize(w - 2 * x)
    for value in (3.0, 5.0, 1.5, 3.0):
        p.value = value
        best = min((10.0 if v >= value else v) - 2 * v for v in range(6))
        assert _solve(m).objective == pytest.approx(best, abs=1e-5)


def test_if_else_on_a_continuous_condition_keeps_the_closed_complement():
    m = Model()
    x = m.continuous("x", lb=0, ub=5)
    m.minimize(m.if_else(x >= 3, 10.0, x) - 2 * x)
    assert _solve(m).objective == pytest.approx(-3.0, abs=1e-5)


def test_the_lattice_of_a_polynomial_holds_its_values():
    m = Model()
    x, y = m.integer("x", lb=-3, ub=3), m.integer("y", lb=-3, ub=3)
    cases = [
        (2 * x * (y + 0.5) - 1, lambda a, b: 2 * a * (b + 0.5) - 1),
        ((2 * x + 1) ** 3 / 2 + y, lambda a, b: (2 * a + 1) ** 3 / 2 + b),
        ((3 * x + 1) * (3 * y + 2), lambda a, b: (3 * a + 1) * (3 * b + 2)),
    ]
    for expr, f in cases:
        offset, step = _lattice(expr)
        for a, b in itertools.product(range(-3, 4), repeat=2):
            assert ((Fraction(f(a, b)) - offset) / step).denominator == 1


# --- bulk rows --------------------------------------------------------------------------

BODIES = {
    "integer.bilinear": lambda x: x[0] * x[1] - 3 * x[0] - 3 * x[1] - x[2],
    "integer.multilinear": lambda x: x[0] * x[1] * x[2] - 3 * x[0] - 3 * x[1] - x[2],
    "nonsmooth.epigraph": lambda x: dm.abs(x[0] - 1) - 3 * x[1] - x[2],
}


@pytest.mark.parametrize("name", BODIES)
def test_a_transformation_keeps_bulk_rows(name):
    m = Model()
    x = m.integer("x", shape=3, lb=0, ub=4)
    m.add_linear_constraints(np.ones((1, 3)), x, "<=", 2.0)
    m.minimize(BODIES[name](x))
    out = T.create_using(name, m)
    assert len(out._variables) > 1  # it did rewrite
    best = min(_value(name, p) for p in itertools.product(range(5), repeat=3) if sum(p) <= 2)
    r = _solve(out)
    assert r.objective == pytest.approx(best, abs=1e-5)


def _value(name, p):
    a, b, c = p
    first = {"integer.bilinear": a * b, "integer.multilinear": a * b * c}
    if name in first:
        return first[name] - 3 * a - 3 * b - c
    return abs(a - 1) - 3 * b - c


def _gp(integer=False):
    m = Model()
    x = (m.integer if integer else m.continuous)("x", shape=2, lb=1, ub=10)
    m.add_linear_constraints(np.ones((1, 2)), x, "<=", 6.0)
    m.minimize(1 / (x[0] * x[1]))
    return m


def test_a_geometric_program_may_state_rows_in_bulk():
    m = _gp()
    structure = classify_gp(m)
    assert structure is not None and len(structure.constraints) == 1
    r = _solve(m)
    assert r.objective == pytest.approx(1 / 9, abs=1e-6)
    assert r.gap_certified
    assert len(classify_gp_minlp(_gp(integer=True)).structure.constraints) == 1


def test_a_bulk_objective_is_still_not_a_geometric_program():
    m = Model()
    x = m.continuous("x", shape=2, lb=1, ub=10)
    m.add_linear_objective(np.ones(2), x)
    assert classify_gp(m) is None


def test_sensitivity_and_argmin_kkt_read_bulk_rows():
    def inner():
        m = Model()
        p = m.parameter("p", 1.0)
        x = m.continuous("x", shape=2, lb=0, ub=10)
        m.add_linear_constraints(np.ones((1, 2)), x, ">=", 6.0)
        m.minimize((x[0] - p) ** 2 + (x[1] - p) ** 2)
        return m, p

    outer = Model()
    q = outer.continuous("q", lb=1, ub=1)
    m, p = inner()
    v = dm.argmin_kkt(outer, m, bind={p: q}, method="strong_duality")
    outer.minimize(v[0] + v[1])
    assert _solve(outer).objective == pytest.approx(6.0, abs=1e-4)

    pytest.importorskip("jax")
    m, p = inner()
    assert _solve(m).objective == pytest.approx(8.0, abs=1e-5)
    # f* = 2 (3 - p)^2, so df*/dp = -4 (3 - p).
    s = m.sensitivity(p)
    assert float(np.ravel(s.dobj_dp)[0]) == pytest.approx(-8.0, abs=1e-3)


# --- the rest ---------------------------------------------------------------------------


def test_a_square_in_a_capacity_shaped_row_does_not_crash():
    m = Model()
    y = m.binary("y", shape=2)
    x, z = m.continuous("x", lb=0, ub=2), m.continuous("z", lb=0, ub=2)
    m.subject_to(y[0] + y[1] == 1)
    m.subject_to(x <= 2 * y[0])
    m.subject_to(x * x + x * z - x * y[0] <= 0)
    m.maximize(x + z)
    assert _solve(m).objective == pytest.approx(2.0, abs=1e-5)


@pytest.mark.parametrize("risk, best", [(CVaR(0.5), 4.0), (MeanCVaR(0.2, 0.5), 5.2)])
def test_a_risk_measure_of_profit_is_the_worst_tail(risk, best):
    """Sell min(d, x) at 3 with x bought at 1, demand 2 or 8 with equal odds."""
    m = Model()
    x = m.continuous("x", lb=0, ub=10)

    def recourse(m, data, s):
        u = m.continuous(f"u{s}", lb=0, ub=20)
        m.subject_to(u <= data["d"])
        m.subject_to(u <= x)
        return 3 * u

    build_extensive_form(
        m,
        scenarios=ScenarioSet.from_list([(0.5, {"d": 2}), (0.5, {"d": 8})]),
        recourse_builder=recourse,
        first_stage_cost=-1 * x,
        risk=risk,
        minimize=False,
    )

    def value(v):
        q = sorted(3 * min(d, v) for d in (2, 8))
        lam = getattr(risk, "lam", 1.0)
        return -v + (1 - lam) * np.mean(q) + lam * q[0]

    assert max(value(v) for v in np.linspace(0, 10, 101)) == pytest.approx(best)
    assert _solve(m).objective == pytest.approx(best, abs=1e-5)


def test_to_sympy_keeps_an_element_apart_from_its_namesake():
    pytest.importorskip("sympy")
    from discopt.symbolic import from_sympy, to_sympy

    m = Model()
    x = m.continuous("x", shape=2)
    x_1 = m.continuous("x_1")
    e, symbols = to_sympy(x[1] - x_1)
    assert e != 0 and len(symbols) == 2
    e2, symbols = to_sympy(x_1 + x[1] + x[1], symbols)
    assert len(symbols) == 2 and len(e2.free_symbols) == 2
    assert to_sympy(from_sympy(e, symbols), symbols)[0] == e


def _follower(row, ub=1.0, lb=0.0, **kw):
    m = Model()
    x = m.continuous("x", lb=lb, ub=ub)
    y = m.continuous("y", lb=-1, ub=1)
    m.minimize(x + y)
    return m, BilevelProblem(
        m, upper_vars=[x], lower_vars=[y], lower_objective=y, lower_constraints=[row(x, y)], **kw
    )


@pytest.mark.parametrize("method", ["kkt", "strong_duality"])
def test_a_follower_without_slack_is_refused(method):
    for row in (lambda x, y: y**2 <= 0, lambda x, y: y**2 <= x):
        m, b = _follower(row, multiplier_ub=10.0)
        n = len(m._constraints)
        with pytest.raises(NotImplementedError, match="strictly feasible"):
            b.formulate(method=method)
        assert len(m._constraints) == n


def test_a_follower_with_slack_or_a_descent_direction_is_accepted():
    m, b = _follower(lambda x, y: y**2 <= x, lb=0.25, multiplier_ub=10.0)
    assert b.solve(time_limit=30).objective == pytest.approx(0.25 - 0.5, abs=1e-4)
    _, b = _follower(lambda x, y: dm.exp(y) <= x, include_follower_bounds=False)
    b.formulate(method="strong_duality")  # d/dy exp(y) > 0: decrease y
    _, b = _follower(lambda x, y: y**2 <= x, assume_constraint_qualification=True)
    b.formulate(method="strong_duality")
