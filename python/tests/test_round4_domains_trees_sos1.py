"""Points outside a function's domain, unreachable tree leaves, and negative SOS1 operands."""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt._relax.function_domains import CLOSED_DOMAINS, affine_domain_rows
from discopt.ml.predictor import add_predictor
from discopt.ml.tree import DecisionTree, TreeEnsembleDefinition
from discopt.modeling.core import FunctionCall
from discopt.validation.domains import domain_guards, hidden_domain_rows
from discopt.validation.feasibility import verify_point

#: name -> (function of x, a point outside its domain, a point on or inside its edge)
INNER = {
    "log": (dm.log, -1.0, 1.0),
    "log2": (dm.log2, -1.0, 1.0),
    "log10": (dm.log10, -1.0, 1.0),
    "log1p": (dm.log1p, -2.0, 0.0),
    "sqrt": (dm.sqrt, -1.0, 0.0),
    "power": (lambda x: x**1.5, -1.0, 0.0),
    "asin": (dm.asin, 2.0, 1.0),
    "acos": (dm.acos, 2.0, 1.0),
    "acosh": (dm.acosh, 0.0, 1.0),
    "atanh": (dm.atanh, 2.0, 0.5),
    "xlogx": (dm.xlogx, -1.0, 0.0),
    "centropy": (lambda x: FunctionCall("centropy", x, x + 5.0), -1.0, 0.0),
}
OUTER = {
    "max": lambda e: dm.maximum(e, 0.3),
    "min": lambda e: dm.minimum(e, 0.3),
    "sign": dm.sign,
    "pow0": lambda e: e**0,
}


def _x(lb=-3.0, ub=3.0):
    m = Model()
    return m, m.continuous("x", lb=lb, ub=ub)


@pytest.mark.parametrize("inner", INNER)
@pytest.mark.parametrize("outer", OUTER)
@pytest.mark.parametrize("where", ["row", "objective"])
def test_verify_point_rejects_a_hidden_domain_violation(inner, outer, where):
    f, outside, inside = INNER[inner]
    m, x = _x()
    e = OUTER[outer](f(x))
    if where == "row":
        m.subject_to(e <= 100)
        m.minimize(x)
    else:
        m.minimize(e + x)
    assert not verify_point(m, np.array([outside]), with_objective=True).ok
    assert verify_point(m, np.array([inside]), with_objective=True).ok


def test_only_hidden_domains_are_guarded():
    m, x = _x()
    assert domain_guards([dm.log(x) + dm.sqrt(x) * 2 - dm.exp(dm.acos(x)) / 3]) == []
    assert len(domain_guards([dm.maximum(dm.log(x), 0)])) == 1


def test_only_the_selected_element_is_guarded():
    m = Model()
    v = m.continuous("v", shape=(2,), lb=-1, ub=1)
    m.subject_to(dm.maximum(dm.log(v), 0)[0] <= 5)
    m.minimize(v[1])
    assert verify_point(m, np.array([0.5, -0.5])).ok
    assert not verify_point(m, np.array([-0.5, 0.5])).ok


def test_an_undefined_row_fails_only_its_own_disjunct():
    m, x = _x()
    shared = dm.maximum(dm.log(x), 0)
    m.either_or([[shared <= 5, x <= 1], [x <= -2]])
    m.minimize(x)
    assert verify_point(m, np.array([-2.5])).ok
    assert not verify_point(m, np.array([-1.0])).ok
    assert verify_point(m, np.array([0.5])).ok


def test_a_shared_undefined_term_fails_every_disjunct_holding_it():
    m, x = _x()
    shared = dm.maximum(dm.log(x), 0) + x
    m.either_or([[shared <= -10], [shared <= 5]])
    m.minimize(x)
    assert not verify_point(m, np.array([-1.0])).ok


@pytest.mark.parametrize(
    "build, truth",
    [
        (lambda m, x: m.subject_to(dm.xlogx(x) >= 0), 0.0),
        (lambda m, x: m.subject_to(dm.maximum(dm.acos(x), 0.3) <= 100), -1.0),
        (lambda m, x: m.subject_to(dm.sign(dm.acosh(x)) <= 5), 1.0),
        (lambda m, x: m.subject_to(dm.minimum(dm.atanh(x), 0.3) <= 5), -1.0),
    ],
)
def test_solve_stays_inside_the_domain(build, truth):
    m, x = _x()
    build(m, x)
    m.minimize(x)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(truth, abs=1e-5)


def test_solve_two_variable_argument():
    m = Model()
    x, y = m.continuous("x", lb=0, ub=2), m.continuous("y", lb=0, ub=2)
    m.subject_to(dm.maximum(0, dm.log(x - y)) <= 0.5)
    m.minimize(x - y)
    r = m.solve(time_limit=30)
    assert r.objective is not None and r.objective >= -1e-6


def test_solve_function_hidden_by_a_zero_power():
    m, x = _x()
    m.minimize(x + dm.log(x) ** 0)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    "outer, inner, lo, hi",
    [
        (lambda e: dm.maximum(e, 0.3), dm.acos, -1.0, 1.0),
        (lambda e: dm.minimum(e, 0.3), dm.atanh, -1.0, 1.0),
        (lambda e: dm.minimum(e, 0.3), dm.sqrt, 0.0, None),
        (lambda e: dm.maximum(-e, 0.3), dm.acosh, 1.0, None),
        (lambda e: dm.minimum(e, 0.3), dm.xlogx, 0.0, None),
    ],
)
def test_solve_reaches_the_edge_of_a_two_variable_domain(outer, inner, lo, hi):
    """The argument is no single variable's bound, so the solve needs it as a row."""
    m = Model()
    x, y = m.continuous("x", lb=-3, ub=3), m.continuous("y", lb=-3, ub=3)
    t = 2 * x + y
    m.subject_to(outer(inner(t)) <= 100)
    n_rows = len(m._constraints)
    m.minimize(t)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(lo, abs=1e-5)
    if hi is not None:
        m.maximize(t)
        r = m.solve(time_limit=30)
        assert r.status == "optimal" and r.objective == pytest.approx(hi, abs=1e-5)
    assert len(m._constraints) == n_rows


def test_no_row_where_the_box_already_implies_the_domain():
    m = Model()
    n = m.continuous("n", shape=(3,), lb=0, ub=1)
    m.minimize(dm.sum(dm.xlogx(n)) + FunctionCall("centropy", n[0], n[0] + n[1] + n[2]))
    assert hidden_domain_rows(m) == []
    x = m.continuous("x", lb=-1, ub=0.5)
    m.subject_to(dm.maximum(dm.acos(x), 0) + dm.xlogx(x) <= 5)
    assert len(hidden_domain_rows(m)) == 1  # x >= 0; the box implies -1 <= x <= 1


def test_undefined_point_in_a_result_is_withheld(monkeypatch):
    """The backstop, with the domain rows removed so that a route returns such a point."""
    monkeypatch.setattr("discopt.validation.domains.hidden_domain_rows", lambda model: [])
    m, x = _x()
    m.minimize(x + dm.log(x) ** 0)
    r = m.solve(time_limit=30)
    assert r.status == "error" and r.x is None and not r.gap_certified
    assert "domain of log" in r.error


def test_two_sided_domain_rows():
    m = Model()
    x, y = m.continuous("x", lb=-3, ub=3), m.continuous("y", lb=-3, ub=3)
    m.minimize(dm.acos(x + y))
    rows = {(tuple(sorted(t.items())), c, lo) for t, c, lo in affine_domain_rows(m)}
    assert rows == {(((0, 1.0), (1, 1.0)), 0.0, -1.0), (((0, -1.0), (1, -1.0)), 0.0, -1.0)}


@pytest.mark.parametrize("name", sorted(CLOSED_DOMAINS))
def test_presolve_reads_every_domain(name):
    """The Rust table agrees with ``CLOSED_DOMAINS``."""
    from discopt._rust import model_to_repr

    m, x = _x()
    m.continuous("y", lb=1, ub=2)
    args = (x, m._variables[1])[: len(CLOSED_DOMAINS[name])]
    m.minimize(x)
    m.subject_to(FunctionCall("sign", FunctionCall(name, *args)) <= 5)
    lb, ub = model_to_repr(m, m._builder).fbbt(20, 1e-9)[:2]
    lo, hi = CLOSED_DOMAINS[name][0]
    assert np.ravel(lb)[0] == pytest.approx(max(lo, -3.0), abs=1e-6)
    assert np.ravel(ub)[0] == pytest.approx(min(hi, 3.0), abs=1e-6)


def _stump(thr):
    tree = DecisionTree(
        1,
        np.array([0, -1, -1]),
        np.array([thr, 0.0, 0.0]),
        np.array([1, -1, -1]),
        np.array([2, -1, -1]),
        np.array([0.0, 1.0, 1000.0]),
    )
    return TreeEnsembleDefinition(trees=[tree], n_features=1, base_score=0.0)


@pytest.mark.parametrize("engine", ["rust", "auto"])
@pytest.mark.parametrize("edge", [1e2, 1e4, 1e5])
def test_leaf_past_the_box_edge_is_never_claimed(monkeypatch, engine, edge):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    m = Model()
    x = m.continuous("x", shape=(1,), lb=0, ub=edge)
    y, _ = add_predictor(m, x, _stump(edge))
    m.maximize(y[0] - 1e-3 * x[0])
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("engine", ["rust", "auto"])
@pytest.mark.parametrize("thr", [0.5, 1e3, 1e5])
def test_interior_threshold_matches_predict(monkeypatch, engine, thr):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    ens = _stump(thr)
    m = Model()
    x = m.continuous("x", shape=(1,), lb=0, ub=2 * thr)
    y, _ = add_predictor(m, x, ens)
    m.maximize(y[0] - x[0] / thr)
    r = m.solve(time_limit=30)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(999.0, abs=1e-3)
    assert float(np.ravel(ens.predict(np.asarray(r.x["x"]).reshape(1, -1)))[0]) == 1000.0


def _leaf_rows_off(m):
    return [c.name for c in m._constraints if "_off_" in (c.name or "")]


@pytest.mark.parametrize("thr,n_off", [(4.0, 1), (4.5, 1), (3.0, 0), (3.5, 0), (-1.0, 1), (0.0, 0)])
def test_integer_split_reachability_uses_the_exact_sides(thr, n_off):
    """Over integers 0..4 the sides are floor(thr) and floor(thr) + 1, not a band."""
    ens = _stump(thr)
    m = Model()
    x = m.integer("x", shape=(1,), lb=0, ub=4)
    y, _ = add_predictor(m, x, ens)
    assert len(_leaf_rows_off(m)) == n_off
    m.maximize(y[0])
    r = m.solve(time_limit=30)
    best = max(float(np.ravel(ens.predict(np.array([[float(k)]])))[0]) for k in range(5))
    assert r.status == "optimal" and r.objective == pytest.approx(best)


@pytest.mark.parametrize("method", ["sos1", "gdp"])
def test_negative_complementarity_operand_is_infeasible(method):
    m = Model()
    x, y = m.continuous("x", lb=0, ub=2), m.continuous("y", lb=0, ub=2)
    m.minimize(x + y)
    m.complementarity(x - 5, y, method=method)
    assert m.solve(time_limit=30).status == "infeasible"
