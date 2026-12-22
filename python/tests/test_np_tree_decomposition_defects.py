"""Defects found by comparing discopt's answers with independent evaluations.

* ``discopt.np``: ``vdot`` / ``inner`` were ``a @ b``, and ``mean`` / ``max`` / ``min`` /
  ``dot`` / ``linalg.norm`` read an expression built over ``A @ x`` as a scalar. Each
  changed the model silently, and the solve certified the wrong one.
* Tree embeddings gave up the split threshold itself, a real value of an integer input.
* ``solve_benders`` / ``solve_lagrangian`` refused an array-valued linear row as nonlinear.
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


_NUMPY_FUNCTIONS = {
    "cumsum": lambda q, a: q.cumsum(a),
    "cumsum_axis": lambda q, a: q.cumsum(a, axis=0),
    "cumprod": lambda q, a: q.cumprod(a),
    "ravel": lambda q, a: q.ravel(a),
    "transpose": lambda q, a: q.transpose(a),
    "flip": lambda q, a: q.flip(a),
    "roll": lambda q, a: q.roll(a, 1),
    "tile": lambda q, a: q.tile(a, 2),
    "repeat": lambda q, a: q.repeat(a, 2),
    "outer": lambda q, a: q.outer(a, _C),
    "kron": lambda q, a: q.kron(a, _C),
    "convolve": lambda q, a: q.convolve(q.ravel(a), [1.0, 2.0]),
    "atleast_2d": lambda q, a: q.atleast_2d(a),
    "array": lambda q, a: q.array(a),
    "array_of_list": lambda q, a: q.array([a, 2.0 * a]),
    "sum_of_list": lambda q, a: q.sum([a, 2.0 * a]),
    "mean_of_list": lambda q, a: q.mean([a, 2.0 * a]),
    "exp_of_list": lambda q, a: q.exp([0.1 * a, 0.2 * a]),
    "concatenate": lambda q, a: q.concatenate([q.ravel(a), q.ravel(a)]),
    "stack": lambda q, a: q.stack([a, a]),
    "linalg_outer": lambda q, a: q.linalg.outer(q.ravel(a), [1.0, 2.0]),
}


@pytest.mark.parametrize("fn", _NUMPY_FUNCTIONS)
@pytest.mark.parametrize("operand", _OPERANDS)
def test_numpy_own_functions_see_the_entries(operand, fn):
    """numpy read ``A @ x`` as one scalar: ``cumsum(A @ x)`` had shape ``(1,)``."""
    m = Model()
    x = m.continuous("x", shape=(2, 2), lb=0, ub=9)
    want = np.asarray(_NUMPY_FUNCTIONS[fn](np, _OPERANDS[operand](np, _V)))
    got = _value(_NUMPY_FUNCTIONS[fn](dnp, _OPERANDS[operand](dnp, x)), m, _V)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_numpy_shape_queries_on_a_matvec():
    m = Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=9)
    e = np.ones((3, 2)) @ x
    assert dnp.size(e) == 3 and dnp.shape(e) == (3,) and dnp.ndim(e) == 1
    for like in (dnp.zeros_like(e), dnp.ones_like(e), dnp.full_like(e, 2.0)):
        assert like.shape == (3,)
    for undecidable in (dnp.argmax, dnp.argmin, dnp.argsort, dnp.median, dnp.unique):
        with pytest.raises(TypeError):
            undecidable(e)  # used to answer for "the" entry
    # Plain data, classes, constants and ufuncs are numpy's own.
    assert dnp.cumsum([1, 2]).tolist() == [1, 3]
    assert dnp.ndarray is np.ndarray and dnp.pi == np.pi and dnp.cbrt is np.cbrt
    assert dnp.cumsum is dnp.cumsum


# ─────────────────────────── Dantzig-Wolfe ───────────────────────────


@pytest.mark.parametrize("setup_weight", [9.0, 0.0, -4.0])
def test_dw_knapsack_pricing_counts_the_capacity_of_the_setup(setup_weight):
    """Two bins, items 6/7/8, capacity 16 of which opening the bin takes
    ``setup_weight``. The setup is named only by the rows ``x <= y``."""
    from itertools import product

    from discopt.decomposition.dantzig_wolfe import solve_dantzig_wolfe

    w, profit = np.array([6.0, 7.0, 8.0]), np.array([3.0, 3.5, 4.5])
    m = Model()
    x = [[m.binary(f"x{k}{j}") for j in range(3)] for k in range(2)]
    y = [m.binary(f"y{k}") for k in range(2)]
    for k in range(2):
        m.subject_to(sum(w[j] * x[k][j] for j in range(3)) + setup_weight * y[k] <= 16)
        for j in range(3):
            m.subject_to(x[k][j] <= y[k])
    for j in range(3):
        m.subject_to(x[0][j] + x[1][j] <= 1, name=f"once{j}")
        m.mark_coupling(f"once{j}")
    m.maximize(sum(profit[j] * x[k][j] for k in range(2) for j in range(3)) - y[0] - y[1])

    def bin_value(items):
        items = np.array(items, dtype=float)
        if not items.any():
            return 0.0
        return profit @ items - 1 if w @ items + setup_weight <= 16 else -np.inf

    want = max(
        bin_value([a == 1 for a in at]) + bin_value([a == 2 for a in at])
        for at in product(range(3), repeat=3)
    )
    r = solve_dantzig_wolfe(m)
    assert r.gap_certified and r.objective == pytest.approx(want)


@pytest.mark.parametrize("lb,ub,cost", [(-1.0, None, 3.0), (None, 1.0, -3.0), (0.0, None, 3.0)])
def test_dw_bounds_a_static_column_with_one_infinite_side(lb, ub, cost):
    """The bound was ``None`` for a column in no block with ``lb < 0`` and no upper bound."""
    from discopt.decomposition.dantzig_wolfe import solve_dantzig_wolfe

    m = Model()
    a = m.integer("a", lb=0, ub=2)
    kw = {k: v for k, v in (("lb", lb), ("ub", ub)) if v is not None}
    v = m.continuous("v", **kw)
    m.subject_to(2.5 * a <= 6)
    m.subject_to(a + np.sign(cost) * v >= -3, name="link")
    m.mark_coupling("link")
    m.minimize(a / 3 + cost * v)
    r = solve_dantzig_wolfe(m)
    ref = m.solve()
    assert r.gap_certified and r.objective == pytest.approx(ref.objective, abs=1e-7)


@pytest.mark.parametrize("stabilization", ["wentges", "in_out", "box_step", "bundle", "none"])
@pytest.mark.parametrize("cost,rhs", [(-5.0, 5.0), (-1.0, 7.0), (-0.1, 1.0)])
def test_dw_bounds_blocks_with_unbounded_columns(cost, rhs, stabilization):
    """The dual ``cost / 3`` leaves a reduced cost of ``-1e-16`` along the ray ``x``, and
    pricing then had no bound at all."""
    m = Model()
    x = [m.continuous(f"x{k}", lb=-2) for k in range(3)]
    y = [m.continuous(f"y{k}", lb=0) for k in range(3)]
    for k in range(3):
        m.subject_to(4 * x[k] + 4 * y[k] >= 1)
        m.subject_to(x[k] - y[k] >= -1)
    m.subject_to(sum(3 * x[k] + 2 * y[k] for k in range(3)) <= rhs, name="link")
    m.mark_coupling("link")
    m.minimize(sum(cost * x[k] + y[k] / 3 for k in range(3)))
    ref = m.solve()
    r = m.solve(
        decomposition="dantzig_wolfe", dantzig_wolfe_options={"stabilization": stabilization}
    )
    assert r.gap_certified and r.objective == pytest.approx(ref.objective, rel=1e-6)


def test_dw_reduced_cost_loss_covers_the_exact_minimum():
    """Exact arithmetic over random one-sided boxes: ``d' x - loss <= d x`` everywhere."""
    from fractions import Fraction as F

    import scipy.sparse as sp
    from discopt.decomposition.dantzig_wolfe import bounds as bd

    rng = np.random.default_rng(0)
    checks = 0
    for _ in range(300):
        A = rng.choice([0.0, 0.1, -1 / 3, 7.7, 1e5], size=(4, 1))
        c, pi = np.array([rng.normal()]), rng.normal(size=4) * 10.0 ** rng.integers(-3, 4)
        side = float(rng.choice([-1e6, -2.0, 0.0, 3.0]))
        lb, ub = [(side, 1e20), (-1e20, side)][rng.integers(2)]
        cost = bd.reduced_cost(c, sp.csr_matrix(A), pi, np.array([lb]), np.array([ub]))
        assert np.isfinite(cost.loss)
        exact = F(c[0]) - sum(F(a) * F(p) for a, p in zip(A[:, 0], pi))
        step = 1 if lb == side else -1
        for x in (F(side), F(0), F(side) + step, F(side) + step * F(10**9)):
            if F(lb) <= x <= F(ub):
                assert F(cost.d[0]) * x - F(cost.loss) <= exact * x
                checks += 1
    assert checks > 800


def test_dw_free_column_needs_an_exact_cost():
    import scipy.sparse as sp
    from discopt.decomposition.dantzig_wolfe import bounds as bd

    free = np.array([-1e20]), np.array([1e20])
    A = sp.csr_matrix([[2.0], [1.0]])
    zero = bd.reduced_cost(np.array([5.0]), A, np.array([2.0, 1.0]), *free)
    assert zero.d[0] == 0.0 and zero.loss == 0.0
    exact = bd.reduced_cost(np.array([-1.0]), A, np.array([0.0, 0.5]), *free)
    assert exact.d[0] == -1.5 and exact.loss == 0.0  # a block row may bound the column
    # Rounds to 0 but is not: no minimum, and no bound claimed.
    off = bd.reduced_cost(np.array([0.3]), sp.csr_matrix([[3.0]]), np.array([0.1]), *free)
    assert off.d[0] != 0.0 and bd.static_minimum(off, *free)[0] == -np.inf
    # Not a float at all: nothing to charge the rounding to.
    off = bd.reduced_cost(np.array([0.3]), sp.csr_matrix([[1 / 3]]), np.array([0.7]), *free)
    assert off.loss == np.inf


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


def _two_stage(spelled: str = "matrix"):
    m = Model()
    x = m.integer("x", shape=(2,), lb=0, ub=5)
    y = m.continuous("y", shape=(2,), lb=0, ub=5)
    a, b = np.array([[1.0, 2.0], [3.0, 1.0]]), np.array([4.5, 3.0])
    if spelled == "matrix":
        m.subject_to(a @ x + y >= b)
    else:
        for i in range(2):
            m.subject_to(a[i, 0] * x[0] + a[i, 1] * x[1] + y[i] >= b[i])
    m.minimize(x[0] + 3 * x[1] + 2 * dm.sum(y))
    m.first_stage(x)
    m.mark_coupling(m._constraints[0])
    return m


def test_benders_reads_a_matrix_row():
    r = solve_benders(_two_stage(), time_limit=30)
    assert r.gap_certified and r.objective == pytest.approx(5.0)


def test_lagrangian_reads_a_matrix_row():
    r = solve_lagrangian(_two_stage(), time_limit=30)
    assert r.objective is None or r.objective >= 5.0 - 1e-6
    assert r.bound <= 5.0 + 1e-6


def test_matrix_rows_extract_as_their_elements():
    from discopt.decomposition._linear import extract_linear

    mat, rows = (extract_linear(_two_stage(s)) for s in ("matrix", "scalar"))
    np.testing.assert_array_equal(mat.dense(), rows.dense())
    np.testing.assert_array_equal(mat.b, rows.b)
    np.testing.assert_array_equal(mat.c, rows.c)
    assert mat.sense == rows.sense and mat.row_source == [0, 0]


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
