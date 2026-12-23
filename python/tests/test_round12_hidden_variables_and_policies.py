"""Regression tests for a round of randomized testing.

* An element picked out of a composite array (``(2 * a)[1]``) was invisible to the
  convex lift, whose tangents then held ``a`` at the anchor point: the relaxation cut
  off feasible points and the spatial tree certified a wrong optimum.
* ``AffineDecisionRule`` bounded its own coefficients, made an integer recourse
  variable fractional, and failed on matrix parameters and bulk rows.
* ``ml.trainable.train`` ignored integrality and logic and negated a maximum.
* ``examine`` failed correct solutions whose multipliers are not unique, or whose
  solver left out a duplicated row.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.canonical_expr import CNode
from discopt._relax.mccormick_lp import MccormickLPRelaxer
from discopt.ml.trainable import train
from discopt.ro import (
    AffineDecisionRule,
    BoxUncertaintySet,
    EllipsoidalUncertaintySet,
    PolyhedralUncertaintySet,
    RobustCounterpart,
)
from discopt.solvers import SolveStatus
from discopt.validation.examiner import examine

_CONSISTENCY = "dual_consistency (solver vs recovered)"


# -- the relaxation ------------------------------------------------------------ #

_ELEMENTS = {
    "scaled": lambda a: (2 * a)[1] / 2,
    "shifted": lambda a: (a + 1)[1] - 1,
    "summed": lambda a: (a + a)[1] / 2,
    "matmul": lambda a: (np.eye(2) @ a)[1],
    "negated": lambda a: -((-a)[1]),
    "sliced twice": lambda a: (2 * a)[1:][0] / 2,
}


def _indexed_model(element, curve):
    m = dm.Model()
    a = m.continuous("a", shape=2, lb=0, ub=1)
    y = m.continuous("y", lb=-3, ub=3)
    x = m.continuous("x", lb=0, ub=10)
    m.minimize(x)
    m.subject_to(0.5 - element(a) - x + 0.01 * curve(y) <= 0)
    return m


def _root_bound(m):
    lb = np.concatenate([np.ravel(v.lb) for v in m._variables])
    ub = np.concatenate([np.ravel(v.ub) for v in m._variables])
    return MccormickLPRelaxer(m).solve_at_node(lb, ub).lower_bound


@pytest.mark.parametrize("curve", [lambda y: y**2, dm.exp], ids=["square", "exp"])
@pytest.mark.parametrize("name", list(_ELEMENTS))
def test_element_of_a_composite_array_is_not_held_fixed(name, curve):
    # x = 0 is feasible with a = (1, 1): any bound above 0 cuts it off.
    assert _root_bound(_indexed_model(_ELEMENTS[name], curve)) <= 1e-7


def test_element_of_a_parameter_follows_its_value():
    m = dm.Model()
    y = m.continuous("y", shape=2, lb=0.5, ub=3)
    x = m.continuous("x", lb=0, ub=10)
    p = m.parameter("p", value=np.array([2.0, 1.0]))
    m.minimize(x + y[0])
    m.subject_to((p * y)[1] + p[0] * dm.exp(-y[0]) - x <= 0)
    for value in ([2.0, 1.0], [0.0, 3.0]):
        p.value = np.array(value)
        # x = 0.5 p1 + p0 exp(-y0), and y0 = log(p0) once that is above 0.5.
        y0 = max(0.5, np.log(value[0])) if value[0] else 0.5
        r = m.solve()
        assert r.status == "optimal"
        want = 0.5 * value[1] + value[0] * np.exp(-y0) + y0
        assert r.objective == pytest.approx(want, abs=1e-5)


def test_convex_lift_counts_the_variables_of_an_opaque_node():
    from discopt._relax.uniform_relax import _reachable_columns

    m = dm.Model()
    a = m.continuous("a", shape=2, lb=0, ub=1)
    y = m.continuous("y", lb=-3, ub=3)
    hidden = CNode(kind="opaque", key=("opaque", 0), children=(), payload=(2 * a)[1:] + y)
    assert _reachable_columns(hidden, m) == {0, 1, 2}
    one = CNode(kind="opaque", key=("opaque", 1), children=(), payload=dm.exp(a[1]))
    assert _reachable_columns(one, m) == {1}


# -- affine decision rules ----------------------------------------------------- #


def _cover(delta, *, ub=1.0, var="continuous"):
    """min x  s.t.  x + y >= 0.5 + (p - p0) / delta * 0.5,  0 <= y <= ub."""
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = getattr(m, var)("y", lb=0, ub=ub) if var != "binary" else m.binary("y")
    p = m.parameter("p", value=3.0)
    m.minimize(x)
    m.subject_to(x + y >= 0.5 + (p - 3.0) * (0.5 / delta))
    return m, y, p


@pytest.mark.parametrize("delta", [0.01, 1.0])
def test_policy_slope_is_not_limited_by_the_range_of_the_variable(delta):
    # Only y = 0.5 + 0.5 (p - 3) / delta gives x = 0; its slope is 50 at delta = 0.01.
    m, y, p = _cover(delta)
    x = next(v for v in m._variables if v.name == "x")
    m.subject_to(y - x <= 0.5 + (p - 3.0) * (0.5 / delta))
    AffineDecisionRule(y, p).apply()
    RobustCounterpart(m, BoxUncertaintySet(p, delta=delta)).formulate()
    r = m.solve()
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.0, abs=1e-6)


def test_policy_intercept_is_free_when_the_set_excludes_the_nominal_point():
    # p - 3 in [2, 4], y in [0, 1]: y = (p - 3 - 2) / 2 has intercept -1.
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=1)
    p = m.parameter("p", value=3.0)
    m.minimize(x)
    m.subject_to(x + y >= 0.5 * (p - 3.0) - 1.0)
    m.subject_to(y - x <= 0.5 * (p - 3.0) - 1.0)
    AffineDecisionRule(y, p).apply()
    shifted = PolyhedralUncertaintySet(p, A=np.array([[1.0], [-1.0]]), b=np.array([4.0, -2.0]))
    RobustCounterpart(m, shifted).formulate()
    r = m.solve()
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("var", ["integer", "binary"])
def test_integer_recourse_is_refused(var):
    _, y, p = _cover(1.0, var=var)
    with pytest.raises(ValueError, match=var):
        AffineDecisionRule(y, p)


def test_matrix_parameter():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    p = m.parameter("p", value=np.array([[1.0, 2.0], [3.0, 4.0]]))
    m.minimize(x)
    m.subject_to(x + y >= p[0, 1] + p[1, 0])
    m.subject_to(y <= p[0, 1] + p[1, 0] - 0.25)
    AffineDecisionRule(y, p).apply()
    RobustCounterpart(m, BoxUncertaintySet(p, delta=0.1)).formulate()
    assert m.solve().objective == pytest.approx(0.25, abs=1e-6)


def test_bulk_rows_and_objective_follow_the_rule():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", shape=(2,), lb=0, ub=5)
    p = m.parameter("p", value=1.0)
    m.minimize(x)
    m.subject_to(x + y[0] >= p)
    m.add_linear_constraints(np.array([[1.0, 1.0]]), y, "<=", [0.5], name="bulk")
    AffineDecisionRule(y, p).apply()
    RobustCounterpart(m, BoxUncertaintySet(p, delta=0.1)).formulate()
    # The worst case is p = 1.1 with y[0] at its cap of 0.5.
    assert m.solve().objective == pytest.approx(0.6, abs=1e-6)


def test_recourse_inside_a_user_function_is_refused():
    m, y, p = _cover(1.0)
    m.subject_to(dm.custom(lambda v: v**2)(y) <= 4)
    with pytest.raises(NotImplementedError, match="user function"):
        AffineDecisionRule(y, p).apply()


def test_ellipsoidal_rule_gets_valid_bounds():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=1)
    p = m.parameter("p", value=np.array([0.5, 0.5]))
    m.minimize(x)
    m.subject_to(x + y >= p[0])
    AffineDecisionRule(y, p).apply()
    sigma = np.array([[1.0, 0.6], [0.6, 1.0]])
    RobustCounterpart(m, EllipsoidalUncertaintySet(p, 0.1, sigma)).formulate()
    box = {v.name: (float(np.min(v.lb)), float(np.max(v.ub))) for v in m._variables}
    # Half-chord along an axis: 0.1 / sqrt((sigma^-1)_jj) = 0.1 * 0.8.
    assert box["adr_intercept"] == (0.0, 1.0)
    for name in ("adr_Y0", "adr_Y1"):
        assert box[name] == pytest.approx((-6.25, 6.25))


# -- train() ------------------------------------------------------------------- #


def _train_model(kind):
    m = dm.Model()
    x = m.continuous("x", shape=2, lb=-2, ub=2)
    m.minimize(dm.sum((x - 1) ** 2))
    if kind == "integer":
        z = m.integer("z", lb=0, ub=3)
        m.subject_to(x[0] <= z)
    elif kind == "Disjunctive":
        m.either_or([[x[0] <= 0], [x[1] <= -1]])
    elif kind == "SOS":
        m.sos1(x)
    return m


@pytest.mark.parametrize("kind", ["integer", "Disjunctive", "SOS"])
def test_train_refuses_what_one_nlp_would_ignore(kind):
    with pytest.raises(NotImplementedError, match=kind):
        train(_train_model(kind))


def test_train_accepts_a_fixed_integer():
    m = _train_model("integer")
    next(v for v in m._variables if v.name == "z").fix(0)
    r = train(m)
    assert r.status == SolveStatus.OPTIMAL
    assert r.objective == pytest.approx(1.0, abs=1e-5)


def test_train_reports_a_maximum_in_the_models_sense():
    m = dm.Model()
    x = m.continuous("x", lb=-2, ub=2)
    m.maximize(3 - (x - 1) ** 2)
    assert train(m).objective == pytest.approx(3.0, abs=1e-6)


# -- examine() ----------------------------------------------------------------- #


def _duplicate_row_model(bulk):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.minimize(-x - 2 * y)
    m.subject_to(x + y <= 5, name="a")
    if bulk:
        m.add_linear_constraints(np.array([[1.0, 1.0]]), [x, y], "<=", [5.0], name="dup")
    else:
        m.subject_to(x + y <= 5, name="dup")
    return m


@pytest.mark.parametrize("bulk", [False, True])
def test_examiner_accepts_duplicate_rows(bulk):
    m = _duplicate_row_model(bulk)
    report = examine(m.solve(), m)
    assert report.passed, report.summary()


def test_examiner_accepts_either_split_of_a_dependent_multiplier():
    m = _duplicate_row_model(False)
    r = m.solve()
    r.constraint_duals = {"a": np.array(0.25), "dup": np.array(0.75)}
    report = examine(r, m)
    assert report.passed, report.summary()
    r.constraint_duals = {"a": np.array(1.0), "dup": np.array(0.0)}
    assert examine(r, m).passed
    # A total that is wrong is still caught.
    r.constraint_duals = {"a": np.array(1.0), "dup": np.array(0.5)}
    check = next(c for c in examine(r, m).checks if c.name == _CONSISTENCY)
    assert not check.passed
