"""Defects found by comparing discopt's answers with independent evaluations.

* ``discopt.np``: ``vdot`` / ``inner`` were ``a @ b``, and ``mean`` / ``max`` / ``min`` /
  ``dot`` / ``linalg.norm`` read an expression built over ``A @ x`` as a scalar. Each
  changed the model silently, and the solve certified the wrong one.
* Tree embeddings gave up the split threshold itself, a real value of an integer input.
* ``solve_benders`` / ``solve_lagrangian`` dropped ``add_linear_constraints`` rows and
  certified the relaxation; an array-valued row was refused as nonlinear.
* ``if_else`` with the logic-based GDP methods, ``method="sos1"`` on an infeasible
  complementarity, and Pyomo's ``load_solutions=False`` raised.
* A MILP tree that drained without a proof said ``time_limit``; a convex QP whose rows
  pin the point onto a bound was not certified.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.np as dnp
import numpy as np
import pytest
from discopt import Model
from discopt._point_eval import evaluate_at
from discopt.decomposition import solve_benders, solve_lagrangian
from discopt.modeling.core import Expression

# ─────────────────────────────── discopt.np ───────────────────────────

_C = np.array([[1.0, -2.0], [0.5, 4.0]])
_V = np.array([[1.0, 2.0], [3.0, 5.0]])


def _value(e, m, v):
    if isinstance(e, np.ndarray):
        out = [np.asarray(evaluate_at(q, m, v.ravel())).item() for q in e.ravel()]
        return np.array(out).reshape(e.shape)
    assert isinstance(e, Expression)
    return np.asarray(evaluate_at(e, m, v.ravel()))


_OPERANDS = {
    "variable": lambda q, a: a,
    "scaled": lambda q, a: 2.0 * a - 1.0,
    "matmul": lambda q, a: _C @ a,
    "matmul_residual": lambda q, a: (_C @ a - 1.0) ** 2,
    "row_of_matmul": lambda q, a: (_C @ a)[1],
    "matvec": lambda q, a: _C @ a[0],
}
_FUNCTIONS = {
    "sum": lambda q, a: q.sum(a),
    "prod": lambda q, a: q.prod(a),
    "mean": lambda q, a: q.mean(a),
    "max": lambda q, a: q.max(a),
    "min": lambda q, a: q.min(a),
    "norm": lambda q, a: q.linalg.norm(a),
    "dot": lambda q, a: q.dot(a, _C),
    "rdot": lambda q, a: q.dot(_C, a),
    "matmul": lambda q, a: q.matmul(a, _C),
    "inner": lambda q, a: q.inner(a, _C),
    "rinner": lambda q, a: q.inner(_C, a),
    "vdot_self": lambda q, a: q.vdot(a, a),
}


@pytest.mark.parametrize("fn", _FUNCTIONS)
@pytest.mark.parametrize("operand", _OPERANDS)
def test_np_function_equals_numpy(operand, fn):
    m = Model()
    x = m.continuous("x", shape=(2, 2), lb=0, ub=9)
    want = np.asarray(_FUNCTIONS[fn](np, _OPERANDS[operand](np, _V)))
    got = _value(_FUNCTIONS[fn](dnp, _OPERANDS[operand](dnp, x)), m, _V)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("fn", ["dot", "inner"])
@pytest.mark.parametrize("sa,sb", [((2, 2, 2), (2, 2, 2)), ((2,), (2, 2, 2)), ((3, 2), (2, 2, 2))])
def test_np_products_of_higher_rank(fn, sa, sb):
    v = np.arange(1.0, 1 + np.prod(sa)).reshape(sa)
    b = np.arange(1.0, 1 + np.prod(sb))[::-1].reshape(sb)
    m = Model()
    x = m.continuous("x", shape=sa, lb=0, ub=99)
    want = getattr(np, fn)(v, b)
    got = _value(getattr(dnp, fn)(x, b), m, v)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want)


def test_np_products_refuse_what_numpy_refuses():
    m = Model()
    x = m.continuous("x", shape=(2, 3), lb=0, ub=1)
    with pytest.raises(ValueError, match="not aligned"):
        dnp.inner(x, np.ones((3, 2)))
    with pytest.raises(ValueError, match="sizes differ"):
        dnp.vdot(x, np.ones(5))


def test_np_vdot_row_certifies_the_true_optimum():
    c = np.array([[1.0, 2.0], [3.0, 4.0]])
    m = Model()
    x = m.continuous("x", shape=(2, 2), lb=0, ub=1)
    m.subject_to(dnp.vdot(c, x) <= 1)
    m.maximize(dm.sum(x))
    r = m.solve()
    assert r.gap_certified and r.objective == pytest.approx(1.0)  # was 0.6667


def test_np_min_of_a_matvec_is_not_every_entry():
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=3)
    m.subject_to(dnp.min(a @ x) <= 1)
    m.maximize(dm.sum(x))
    r = m.solve()
    assert r.gap_certified and r.objective == pytest.approx(4.0)  # was 2: all entries <= 1


# ──────────────────────────── tree embeddings ─────────────────────────


def _stump_ensemble(threshold):
    from discopt.ml.tree import DecisionTree, TreeEnsembleDefinition

    tree = DecisionTree(
        1,
        np.array([0, -1, -1]),
        np.array([threshold, 0.0, 0.0]),
        np.array([1, -1, -1]),
        np.array([2, -1, -1]),
        np.array([0.0, 5.0, 1.0]),
    )
    return TreeEnsembleDefinition([tree], 1)


def _spec(coef, threshold):
    """``coef . x <= threshold`` ? 5 : 1."""
    n = len(coef)
    leaf = np.zeros((3, 2, 1))
    leaf[1, 0, 0], leaf[2, 0, 0] = 5.0, 1.0
    return {
        "version": 1,
        "kind": "hyperplane_tree",
        "n_features_in": n,
        "n_targets": 1,
        "transform_matrix": np.asarray(coef, float).reshape(n, 1).tolist(),
        "tree": {
            "is_leaf": [False, True, True],
            "feature": [0, -1, -1],
            "threshold": [threshold, 0.0, 0.0],
            "left": [1, -1, -1],
            "right": [2, -1, -1],
            "leaf_params": leaf.tolist(),
        },
    }


@pytest.mark.parametrize("threshold", [2.0, 2.5, 0.0, 4.0, -1.0, 7.0])
def test_tree_with_integer_input_keeps_every_integer(threshold):
    from discopt.ml.predictor import add_predictor

    ens = _stump_ensemble(threshold)
    for value in range(5):
        m = Model()
        x = m.integer("x", shape=(1,), lb=0, ub=4)
        y, _ = add_predictor(m, x, ens)
        m.subject_to(x[0] == value)
        m.minimize(y[0])
        r = m.solve()
        assert r.status == "optimal", (threshold, value, r.status)
        assert r.objective == pytest.approx(ens.predict(np.array([float(value)])))


@pytest.mark.parametrize("method", ["hull", "bigm"])
@pytest.mark.parametrize(
    "coef,threshold", [([1.0], 2.0), ([-2.0], -4.0), ([2.0, 3.0], 6.0), ([0.5, -1.5], -1.0)]
)
def test_linear_tree_with_integer_inputs_keeps_every_integer(method, coef, threshold):
    from discopt.ml.linear_tree import LinearTreeDefinition
    from discopt.ml.predictor import add_predictor

    n = len(coef)
    box = (np.zeros(n), np.full(n, 3.0))
    tree = LinearTreeDefinition.from_spec(_spec(coef, threshold), input_bounds=box)
    points = [np.array(p, float) for p in np.ndindex(*(4,) * n)]
    assert any(np.dot(coef, p) == threshold for p in points)  # the split is hit exactly
    for p in points:
        m = Model()
        x = m.integer("x", shape=(n,), lb=0, ub=3)
        y, _ = add_predictor(m, x, tree, method=method)
        m.subject_to(x == p)
        m.minimize(y[0])
        r = m.solve()
        assert r.status == "optimal", (p, r.status)
        assert r.objective == pytest.approx(tree.predict(p)[0])


def test_continuous_tree_input_keeps_the_band():
    from discopt.ml.formulations._splits import integer_split
    from discopt.ml.predictor import add_predictor

    m = Model()
    x = m.continuous("x", shape=(1,), lb=0, ub=4)
    add_predictor(m, x, _stump_ensemble(2.0))
    m.subject_to(x[0] == 2.0)
    m.minimize(x[0])
    assert m.solve().status == "infeasible"  # #1447's stated trade, unchanged

    lb, ub = np.zeros(2), np.full(2, 9.0)
    both, one = np.array([True, True]), np.array([True, False])
    assert integer_split(np.array([2.0, 4.0]), 5.0, both, lb, ub, 1e-5) == (4.0, 6.0)
    assert integer_split(np.array([2.0, 4.0]), 5.0, one, lb, ub, 1e-5) is None
    # 0.1 * 3 rounds across 0.3, and 0.1 and 0.3 share no usable lattice step.
    assert integer_split(np.array([0.1, 0.0]), 0.3, both, lb, ub, 1e-5) is None
    assert integer_split(np.array([0.1, 0.3]), 0.5, both, lb, ub, 1e-5) is None


# ───────────────────────────── decomposition ──────────────────────────


def _two_stage(fast_rows: bool, spelled: str = "matrix"):
    m = Model()
    x = m.integer("x", shape=(2,), lb=0, ub=5)
    y = m.continuous("y", shape=(2,), lb=0, ub=5)
    a, b = np.array([[1.0, 2.0], [3.0, 1.0]]), np.array([4.5, 3.0])
    if spelled == "matrix":
        m.subject_to(a @ x + y >= b)
    else:
        for i in range(2):
            m.subject_to(a[i, 0] * x[0] + a[i, 1] * x[1] + y[i] >= b[i])
    if fast_rows:
        m.add_linear_constraints(np.eye(2), x, ">=", np.array([2.0, 2.0]))
    m.minimize(x[0] + 3 * x[1] + 2 * dm.sum(y))
    m.first_stage(x)
    m.mark_coupling(m._constraints[0])
    return m


@pytest.mark.parametrize("fast_rows,optimum", [(False, 5.0), (True, 8.0)])
def test_benders_sees_every_row(fast_rows, optimum):
    r = solve_benders(_two_stage(fast_rows), time_limit=30)
    assert r.gap_certified and r.objective == pytest.approx(optimum)  # was 5.0 for both


def test_lagrangian_sees_every_row():
    r = solve_lagrangian(_two_stage(True), time_limit=30)
    assert r.objective is None or r.objective >= 8.0 - 1e-6
    assert r.bound <= 8.0 + 1e-6


def test_matrix_rows_extract_as_their_elements():
    from discopt.decomposition._linear import extract_linear

    mat, rows = (extract_linear(_two_stage(True, s)) for s in ("matrix", "scalar"))
    np.testing.assert_array_equal(mat.dense(), rows.dense())
    np.testing.assert_array_equal(mat.b, rows.b)
    np.testing.assert_array_equal(mat.c, rows.c)
    assert mat.sense == rows.sense and mat.row_source == [0, 0, -1, -1]


def test_a_nonlinear_matrix_row_is_still_refused():
    from discopt.decomposition._linear import extract_linear

    m = Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=1)
    m.subject_to(np.eye(2) @ (x * x) <= np.ones(2))
    m.minimize(dm.sum(x))
    with pytest.raises(NotImplementedError, match="requires a linear constraint"):
        extract_linear(m)


# ──────────────────────── GDP, MPEC, Pyomo, status ────────────────────


@pytest.mark.parametrize("method", ["big-m", "hull", "loa", "gloa", "ric"])
def test_if_else_under_every_gdp_method(method):
    m = Model()
    x = m.integer("x", lb=0, ub=4)
    y = m.if_else(x <= 1.5, 2 * x, 3 - x)
    m.maximize(y + 0.1 * x)
    r = m.solve(gdp_method=method)
    assert r.status == "optimal" and r.objective == pytest.approx(2.1)


@pytest.mark.parametrize("method", ["sos1", "gdp"])
def test_impossible_complementarity_is_infeasible(method):
    m = Model()
    x = m.continuous("x", lb=0, ub=4)
    m.complementarity(x + 0, x - 9, method=method)
    m.minimize(x)
    r = m.solve()
    assert r.status == "infeasible" and r.gap_certified


@pytest.mark.parametrize("quadratic", [False, True])
def test_pyomo_deferred_load_equals_direct_load(quadratic):
    pe = pytest.importorskip("pyomo.environ")
    import discopt.pyomo  # noqa: F401

    def build():
        m = pe.ConcreteModel()
        m.x = pe.Var(range(2), bounds=(0, 4), domain=pe.Reals if quadratic else pe.Integers)
        m.b = pe.Block()
        m.b.y = pe.Var(bounds=(0, 4))
        m.unused = pe.Var(bounds=(0, 1))
        m.c = pe.Constraint(expr=m.x[0] + m.x[1] + m.b.y >= 5)
        m.dual = pe.Suffix(direction=pe.Suffix.IMPORT)
        m.rc = pe.Suffix(direction=pe.Suffix.IMPORT)
        first = m.x[0] ** 2 if quadratic else m.x[0]
        m.obj = pe.Objective(expr=first + 3 * m.x[1] + 2 * m.b.y)
        return m

    def state(m):
        return (
            {v.name: v.value for v in m.component_data_objects(pe.Var)},
            {c.name: v for c, v in m.dual.items()},
            {v.name: r for v, r in m.rc.items()},
        )

    direct, deferred = build(), build()
    pe.SolverFactory("discopt").solve(direct)
    results = pe.SolverFactory("discopt").solve(deferred, load_solutions=False)
    assert all(v.value is None for v in deferred.component_data_objects(pe.Var))
    deferred.solutions.load_from(results)
    assert state(deferred) == state(direct)
    assert not quadratic or state(direct)[1]  # the QP arm does carry a dual


def test_drained_milp_tree_does_not_claim_a_time_limit():
    from discopt.optimize import linprog

    r = linprog(
        np.array([0, 0.5, 0, 0.5, -3]),
        np.array([[0, 2, 0, -1, -1.67137062]]),
        [-3.0],
        np.array([[2.0, -3, -1, 2, 2]]),
        [9.0],
        [(-1, 1), (2, 2), (2, 2), (None, None), (None, None)],
        integrality=[1, 0, 0, 1, 1],
    )
    # Infeasible by parity over unbounded integers; the engines may or may not prove it.
    assert r.x is None and r.discopt_status in ("unknown", "infeasible")
    assert "limit" not in r.message.lower()


@pytest.mark.parametrize("scale", [1.0, 7.0])
def test_qp_pinned_onto_a_bound_is_certified(scale):
    m = Model()
    x = m.continuous("x", shape=(2,), lb=[-3, -1], ub=[4, 1])
    m.subject_to(scale * x[0] + scale * x[1] == -scale)
    m.subject_to(-0.54852061 * x[0] + x[1] == -1)
    m.subject_to(0.5 * x[0] + 0.08665841 * x[1] <= 0.91334159)
    m.minimize(2.5 * x[0] ** 2 + 3 * x[0] * x[1] + 4.5 * x[1] ** 2 + 2 * x[0] + 2 * x[1])
    r = m.solve()
    assert r.gap_certified and r.objective == pytest.approx(2.5)
    assert r.bound <= 2.5 + 1e-9
