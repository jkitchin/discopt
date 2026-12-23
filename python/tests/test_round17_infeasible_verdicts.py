"""Adversarial round 17: infeasible convex models reported ``unknown``, and a GAMS form.

* A linear row over one free integer column can empty that column's box when the convex
  route decomposes the model. The master reads that as a proof of infeasibility, but the
  cut probes before it assume ``lb <= ub``; SciPy raised, the route fell back, and the
  model ended ``unknown``.
* NLP-BB counted the NLP failure on a node as a stall even when in-tree presolve had
  already proved the node's box empty, or when the node was only refused by the row check
  and then branched into children that were all proved empty. Either one alone ended an
  infeasible model ``unknown``: 130 of 242 random ones, by enumeration.
* ``Parameter c(i) / i1 = 2 /`` is GAMS; the reader refused the ``=``.
"""

import discopt.modeling as dm
import discopt.solver as solver_mod
import numpy as np
import pytest
from discopt.modeling.gams_parser import GamsParseError, parse_gams
from discopt.solvers import oa
from discopt.solvers.convex_node_bound import convex_node_proved_empty

pytestmark = pytest.mark.smoke


def _emptied_box_model():
    """``b = 1`` leaves ``x0 = 1`` and then ``x1 <= -4`` against ``x1 >= -3``."""
    m = dm.Model()
    x = m.integer("x", shape=(2,), lb=-3, ub=3)
    b = m.binary("b", shape=(1,))
    m.subject_to(dm.sum(b) == 1)
    m.subject_to(x[0] - 1 <= 6 * (1 - b[0]))
    m.subject_to(1 - x[0] <= 6 * (1 - b[0]))
    m.subject_to(dm.sum(x * x) - 5.55 <= 60 * (1 - b[0]))
    m.subject_to(np.array([0.5, 2.0]) @ x + 7.15 <= 60 * (1 - b[0]))
    m.minimize(np.array([0.3, -0.7]) @ x)
    return m


def _empty_only_in_the_branches():
    """Each mode wants ``x0 = -2`` or ``x0 = 2`` inside a disc of radius under 1.8. The
    relaxation mixes the two modes and is feasible, so the root node must be branched."""
    m = dm.Model()
    x = m.integer("x", shape=(2,), lb=-3, ub=3)
    b = m.binary("b", shape=(2,))
    m.subject_to(dm.sum(b) == 1)
    for k, (side, radius2, rhs) in enumerate([(-2.0, 3.05, 1.05), (2.0, 3.15, -1.15)]):
        off = 1 - b[k]
        m.subject_to(dm.sum(x * x) - radius2 <= 60 * off)
        m.subject_to(x[0] - side <= 6 * off)
        m.subject_to(side - x[0] <= 6 * off)
        m.subject_to(dm.exp(0.5 * x[0]) + x[1] - rhs <= 60 * off)
    m.minimize(1.396 * x[0] + 1.104 * x[1])
    return m


def _presolve_empty():
    m = dm.Model()
    x = m.integer("x", shape=(2,), lb=-3, ub=3)
    y = m.continuous("y", lb=0, ub=1)
    m.subject_to(dm.exp(0.5 * x[0]) + y <= 0.6)
    m.subject_to(x[0] >= 0.2)
    m.subject_to(dm.sum(x * x) <= 7)
    m.minimize(x[0] + x[1] + y)
    return m


# -- the emptied box ---------------------------------------------------------------------


def test_the_decomposition_empties_the_box():
    decomp = oa._decompose_model(_emptied_box_model())
    assert np.any(decomp.lb > decomp.ub)


@pytest.mark.parametrize("route", ["lp_nlp_bb", "oa", "fp"])
def test_an_emptied_box_is_infeasible_on_every_oa_route(route):
    solve = {
        "lp_nlp_bb": oa.solve_lp_nlp_bb,
        "oa": oa.solve_oa,
        "fp": oa.solve_feasibility_pump,
    }[route]
    r = solve(_emptied_box_model(), time_limit=20)
    assert r.status == "infeasible" and r.gap_certified and r.x is None


def test_an_emptied_box_does_not_send_the_route_to_its_fallback():
    r = _emptied_box_model().solve(time_limit=20)
    assert r.status == "infeasible", (r.status, r.algorithm_route)
    assert "fell back" not in (r.algorithm_route or "")


# -- NLP-BB ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "build", [_emptied_box_model, _empty_only_in_the_branches, _presolve_empty]
)
def test_nlp_bb_proves_a_small_convex_model_infeasible(build):
    r = build().solve(time_limit=20, nlp_bb=True, presolve=False)
    assert r.status == "infeasible", (r.status, r.node_count, r.algorithm_route)


def test_nlp_bb_agrees_with_enumeration():
    rng = np.random.default_rng(17)
    pts = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], dtype=float)
    n_infeasible = n_feasible = 0
    for _ in range(24):
        a = np.round(rng.normal(size=2) * 2, 1)
        c = np.round(rng.normal(size=2) * 1.5, 1) + 0.05
        r1, r2 = float(np.round(rng.uniform(0.1, 1.2), 2)), float(np.round(rng.normal(), 1))
        ok = (((pts - c) ** 2).sum(1) <= r1) & (pts @ a <= r2)
        m = dm.Model()
        x = m.integer("x", shape=(2,), lb=-2, ub=2)
        m.subject_to(dm.sum((x - c) ** 2) <= r1)
        m.subject_to(a @ x <= r2)
        m.minimize(x[0] - 0.4 * x[1])
        r = m.solve(time_limit=20, nlp_bb=True, presolve=False)
        if ok.any():
            n_feasible += 1
            best = float((pts[ok] @ np.array([1.0, -0.4])).min())
            assert r.status == "optimal" and r.objective == pytest.approx(best, abs=1e-5)
        else:
            n_infeasible += 1
            assert r.status == "infeasible", (r.status, a, c, r1, r2)
    assert n_infeasible >= 8 and n_feasible >= 3


@pytest.mark.parametrize("abstain", ["1", "0"])
def test_a_refused_leaf_of_a_feasible_model_is_never_infeasible(monkeypatch, abstain):
    """Every node point refused: the leaves close unproved, so nothing is proved."""
    monkeypatch.setenv("DISCOPT_CONVEX_STALL_ABSTAIN", abstain)
    calls = {"n": 0}

    def refuse(*_a, **_k):
        calls["n"] += 1
        return False

    monkeypatch.setattr(solver_mod, "_check_constraint_feasibility", refuse)
    m = dm.Model()
    x = m.integer("x", shape=(2,), lb=0, ub=2)
    m.subject_to(dm.sum((x - 1.2) ** 2) <= 0.5)
    m.minimize(x[0] + x[1])
    r = m.solve(time_limit=20, nlp_bb=True, presolve=False)
    assert calls["n"] > 0
    assert r.status != "infeasible", (r.status, r.node_count)


def test_a_refused_node_whose_children_are_all_empty_is_still_a_proof(monkeypatch):
    """The refused root is branched, not closed, so it takes nothing from the proof."""
    real = solver_mod._check_constraint_feasibility
    calls = []

    def refuse_first(*a, **k):
        calls.append(1)
        return False if len(calls) == 1 else real(*a, **k)

    monkeypatch.setattr(solver_mod, "_check_constraint_feasibility", refuse_first)
    r = _empty_only_in_the_branches().solve(time_limit=20, nlp_bb=True, presolve=False)
    assert calls and r.node_count > 1
    assert r.status == "infeasible", (r.status, r.node_count)


# -- the node proof ----------------------------------------------------------------------


def _disc_and_halfplane(offset):
    """``x^2 + y^2 <= 1`` and ``x + y >= offset``; they meet iff ``offset <= sqrt(2)``."""
    from discopt._tape_nlp_evaluator import make_evaluator

    m = dm.Model()
    x = m.continuous("x", lb=-5, ub=5)
    y = m.continuous("y", lb=-5, ub=5)
    m.subject_to(x**2 + y**2 <= 1)
    m.subject_to(offset - x - y <= 0)
    m.minimize(x)
    ev = make_evaluator(m)
    lb, ub = ev.variable_bounds
    return ev, lb, ub, np.full(2, -1e20), np.zeros(2)


def test_the_node_proof_accepts_an_empty_node():
    ev, lb, ub, cl, cu = _disc_and_halfplane(1.6)
    assert convex_node_proved_empty(ev, np.array([0.75, 0.75]), lb, ub, cl, cu)[0]


@pytest.mark.parametrize("offset", [1.0, np.sqrt(2.0), np.sqrt(2.0) + 5e-7])
def test_the_node_proof_never_refutes_a_point_the_row_check_accepts(offset):
    ev, lb, ub, cl, cu = _disc_and_halfplane(offset)
    rng = np.random.default_rng(0)
    points = [np.array([np.sqrt(0.5)] * 2), *rng.uniform(-5, 5, size=(40, 2))]
    verdicts = [convex_node_proved_empty(ev, p, lb, ub, cl, cu)[0] for p in points]
    assert len(verdicts) == 41 and not any(verdicts)


# -- GAMS --------------------------------------------------------------------------------


def _gams(data):
    return parse_gams(
        f"Set i /i1,i2/; Parameter c(i) / {data} /; Variable z, x(i); Equation e;"
        " e.. z =e= sum(i, c(i)*x(i)); x.fx('i1')=1; x.fx('i2')=10;"
        " Model m /all/; Solve m using lp minimizing z;"
    )


@pytest.mark.parametrize(
    "data, value", [("i1 = 2, i2=-3.5", -33.0), ("i1 2\n i2 = 1e1", 102.0), ("(i1,i2) = 4", 44.0)]
)
def test_gams_parameter_data_with_an_equals_sign(data, value):
    assert _gams(data).solve().objective == pytest.approx(value)


@pytest.mark.parametrize("data", ["i1 = , i2 = 3", "i1 = i2 = 3", "i1 = 2 3"])
def test_gams_equals_sign_without_its_value_is_refused(data):
    with pytest.raises(GamsParseError):
        _gams(data)
