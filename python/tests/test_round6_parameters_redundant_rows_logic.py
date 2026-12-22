"""Valid models that failed to solve, and lowered models that certified wrong answers.

* A ``Parameter`` in a disjunct or indicator row had no big-M (its enclosure read as
  unbounded). A model lowered *once* kept numbers computed from the old value and,
  after ``p.value = ...``, certified a wrong optimum or ``infeasible``.
* A convex QP with more equality rows than free variables returned ``error``.
* ``atleast`` / ``atmost`` / ``exactly`` raised ``TypeError`` on compound operands.
* ``from_sympy`` refused the ``Max`` / ``Min`` that ``to_sympy`` writes.
"""

from __future__ import annotations

import copy
import itertools
import pickle

import discopt.modeling as dm
import discopt.transformations as T
import numpy as np
import pytest


def _xy(value=1.0):
    m = dm.Model()
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    return m, x, y, m.parameter("p", value=value)


# ── Parameters in disjunct and indicator rows ─────────────────────────────


@pytest.mark.parametrize(
    "row",
    [
        lambda x, y, p, q: x + y <= p,
        lambda x, y, p, q: p * x + y <= 1,
        lambda x, y, p, q: x + y <= q[1],
        lambda x, y, p, q: x + y <= dm.exp(p) - np.e + 1,
        lambda x, y, p, q: (x + y) ** q[0] <= 1,
        lambda x, y, p, q: dm.sqrt(x + y + 6 * p) <= np.sqrt(7),
    ],
)
@pytest.mark.parametrize("where", ["if_then", "either_or"])
def test_parameter_in_gated_row_solves(row, where):
    m, x, y, p = _xy()
    q = m.parameter("q", value=np.array([2.0, 1.0]))
    con = row(x, y, p, q)
    if where == "if_then":
        b = m.binary("b")
        m.if_then(b, [con])
        m.subject_to(b == 1)
    else:
        m.either_or([[con], [x <= -3, y <= -3]])
    m.maximize(x + y)
    r = m.solve(time_limit=10)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(1.0, abs=1e-4)


def test_solve_reads_the_new_value_every_time():
    m, x, y, p = _xy()
    m.either_or([[x + y <= p], [x <= -3, y <= -3]])
    m.maximize(x + y)
    for value in (1.0, -4.0, 5.0):
        p.value = value
        assert m.solve(time_limit=10).objective == pytest.approx(value, abs=1e-5)


def _univariate():
    m, x, _y, p = _xy()
    m.either_or([[x <= p], [x >= 2, x <= 2.2]])
    m.maximize(-((x - 1.9) ** 2))
    return m, 5.0, 0.0


def _tightened_by_another_row():
    m, x, y, p = _xy()
    m.subject_to(x + y <= p)
    m.either_or([[x + y <= 0.5], [x - y >= 1]])
    m.maximize(2 * x + y)
    return m, 5.0, 8.0


def _in_the_row():
    m, x, y, p = _xy()
    m.either_or([[x + y <= p], [x >= 2, y <= -2.5 + 0 * x]])
    m.maximize(x + y)
    return m, -8.0, 0.5


def _in_a_domain():
    m = dm.Model()
    x = m.continuous("x", lb=0.0, ub=3)
    p = m.parameter("p", value=1.0)
    m.either_or([[dm.sqrt(x - 1 + p) >= 1.2], [x <= 0.5]])
    m.minimize(x)
    return m, 0.25, 0.0


@pytest.mark.parametrize(
    "build, name, options",
    [
        (_univariate, "gdp", {"method": "big-m"}),
        (_univariate, "gdp.bound_pretransformation", {}),
        (_in_the_row, "gdp", {"method": "big-m"}),
        (_in_the_row, "gdp", {"method": "mbigm"}),
        (_tightened_by_another_row, "gdp", {"method": "mbigm"}),
        (_in_a_domain, "gdp", {"method": "binary_multiplication"}),
        (_in_a_domain, "gdp", {"method": "simplex"}),
    ],
)
def test_model_lowered_once_refuses_a_changed_value(build, name, options):
    m, value, optimum = build()
    lowered = T.create_using(name, m, **options)
    before = m.solve(time_limit=10).objective
    assert lowered.solve(time_limit=10).objective == pytest.approx(before, abs=1e-4)
    for held in (lowered, copy.deepcopy(lowered), pickle.loads(pickle.dumps(lowered))):
        (p,) = held._parameters
        old = p.value
        p.value = value
        with pytest.raises(ValueError, match="'p' has changed since"):
            held.solve(time_limit=10)
        p.value = old
        held.validate()
    # The original model is lowered on every solve, so it takes the new value.
    m._parameters[0].value = value
    if build is not _in_a_domain:
        assert m.solve(time_limit=10).objective == pytest.approx(optimum, abs=1e-4)


def test_recorded_value_survives_serialization():
    from discopt.serialize import dumps, loads

    m, value, _ = _in_the_row()
    lowered = loads(dumps(T.create_using("gdp", m, method="mbigm")))
    lowered.validate()
    lowered._parameters[0].value = value
    with pytest.raises(ValueError, match="'p' has changed since"):
        lowered.validate()


def test_hull_keeps_a_live_parameter():
    m, value, optimum = _in_the_row()
    lowered = T.create_using("gdp", m, method="hull")
    lowered._parameters[0].value = value
    assert lowered.solve(time_limit=10).objective == pytest.approx(optimum, abs=1e-4)


# ── More equality rows than variables ─────────────────────────────────────

_A = np.array([[1.0, 2.0], [3.0, -1.0], [2.0, 5.0], [1.13, 1.3]])
_X0 = np.array([0.5, -0.25])


def _qp(rows, rhs):
    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=-1.5, ub=1.5)
    for i in range(rows):
        m.subject_to(_A[i] @ x == float(rhs[i]))
    m.minimize(x[0] ** 2 + x[1] ** 2 + x[0] * x[1] + x[0])
    return m


@pytest.mark.parametrize("rows", [2, 3, 4])
def test_redundant_equality_rows_in_a_convex_qp(rows):
    r = _qp(rows, _A @ _X0).solve(time_limit=10)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.6875, abs=1e-6)
    np.testing.assert_allclose(r.x["x"], _X0, atol=1e-6)


def test_inconsistent_equality_rows_stay_infeasible():
    assert _qp(3, _A @ _X0 + np.array([0, 0, 0.1, 0])).solve(time_limit=10).status == "infeasible"


def test_redundant_rows_multipliers_are_stationary():
    from discopt.solvers import SolveStatus
    from discopt.solvers.qp_pounce import solve_qp

    Q, c = np.array([[2.0, 1.0], [1.0, 2.0]]), np.array([1.0, 0.0])
    r = solve_qp(Q, c, A_eq=_A, b_eq=_A @ _X0, bounds=[(-1.5, 1.5)] * 2)
    assert r.status == SolveStatus.OPTIMAL
    assert r.dual_values.shape == (4,)
    np.testing.assert_allclose(Q @ r.x + c - _A.T @ r.dual_values, 0.0, atol=1e-6)


# ── Compound operands of atleast / atmost / exactly ───────────────────────

_OPERANDS = [
    (lambda a, b, c, d: [a & b, c, ~d], lambda a, b, c, d: [a and b, c, not d]),
    (lambda a, b, c, d: [a | b, c.implies(d)], lambda a, b, c, d: [a or b, (not c) or d]),
    (
        lambda a, b, c, d: [dm.exactly(1, a, b, c), ~(b & d), a],
        lambda a, b, c, d: [a + b + c == 1, not (b and d), a],
    ),
    (
        lambda a, b, c, d: [~dm.atleast(2, a | b, c, d), b],
        lambda a, b, c, d: [(a or b) + c + d < 2, b],
    ),
]


@pytest.mark.parametrize("make, truth", _OPERANDS)
@pytest.mark.parametrize("card", ["atleast", "atmost", "exactly"])
@pytest.mark.parametrize("nested", [False, True])
def test_cardinality_over_compound_operands(make, truth, card, nested):
    holds = {"atleast": int.__ge__, "atmost": int.__le__, "exactly": int.__eq__}[card]
    m = dm.Model()
    bs = [m.boolean(n) for n in "abcd"]
    atom = getattr(dm, card)(1, *make(*bs))
    m.logical((atom | ~bs[0]) if nested else atom)
    m.minimize(sum(b.variable for b in bs))
    lowered = T.create_using("gdp", m)
    checked = 0
    for point in itertools.product((False, True), repeat=4):
        expected = holds(sum(map(bool, truth(*point))), 1) or (nested and not point[0])
        probe = copy.deepcopy(lowered)
        for v, value in zip(probe._variables, point):
            v.lb = v.ub = np.asarray(float(value))
        assert (probe.solve(time_limit=10).status == "optimal") == expected, point
        checked += 1
    assert checked == 16


# ── SymPy Max / Min ───────────────────────────────────────────────────────


def test_max_and_min_round_trip_through_sympy():
    pytest.importorskip("sympy")
    from discopt.symbolic import from_sympy, to_sympy

    m = dm.Model()
    x, y = m.continuous("x", lb=-3, ub=3), m.continuous("y", lb=-3, ub=3)
    expr = dm.maximum(x, y, 2.0) - 3 * dm.minimum(x * y, y)
    s, symbols = to_sympy(expr)
    back = from_sympy(s, symbols)
    assert to_sympy(back)[0] == s
    m.subject_to(x == -1.5)
    m.subject_to(y == 2.5)
    m.minimize(back)
    assert m.solve(time_limit=10).objective == pytest.approx(2.5 + 3 * 3.75, abs=1e-5)
