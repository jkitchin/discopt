"""``argmin_kkt`` and the symbolic differentiator on array expressions.

The lowering put an array of follower variables inside an expression node, and the
differentiator read it as data: ``dm.sum(q*y*y)`` had a zero gradient, and the wrong
follower was certified. Separately, the derivative of a broadcast operand kept its
own (smaller) shape under a sum, an index or a matrix product.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.bilevel import diff

DATA = np.array([1.0, 2.0, 4.0])
MATRIX = np.arange(6.0).reshape(2, 3)

BROADCAST = {
    "sum": (lambda y: dm.sum(y * y - DATA), 9.0),
    "sum_function": (lambda y: dm.sum(dm.exp(y) + DATA), 3 * np.exp(1.5)),
    "index": (lambda y: (y * y + DATA)[1], 3.0),
    "matmul": (lambda y: dm.sum(MATRIX @ (y * y + DATA)), 45.0),
    "vecmat": (lambda y: DATA @ (y + DATA), 7.0),
    "axis_sum": (lambda y: dm.sum(dm.sum(MATRIX + y, axis=0) * DATA), 14.0),
    # Control: this shape was right before.
    "least_squares": (lambda y: dm.sum((y - DATA) ** 2), -5.0),
}


@pytest.mark.parametrize("name", list(BROADCAST))
def test_derivative_of_a_broadcast_operand(name):
    build, expected = BROADCAST[name]
    m = dm.Model()
    y = m.continuous("y", lb=-3, ub=3)
    m.minimize(diff(build(y), y) + 0 * y)
    assert make_evaluator(m).evaluate_objective(np.array([1.5])) == pytest.approx(expected)


def test_an_array_of_expressions_is_not_read_as_a_constant():
    from discopt.modeling.core import BinaryOp, Constant

    m = dm.Model()
    y = m.continuous("y", lb=-3, ub=3)
    node = BinaryOp("*", Constant(DATA), np.array([y, y, y], dtype=object))
    with pytest.raises(TypeError, match="array of expressions"):
        diff(node, y)


Q = np.array([0.7, 1.4])
FOLLOWERS = {
    "sum_of_product": lambda y: dm.sum(Q * y * y),
    "sum_of_square": lambda y: dm.sum(Q * y**2),
    "matmul": lambda y: Q @ (y * y),
    "function": lambda y: dm.sum((np.sqrt(Q) * y) ** 2 + 1.0),
}


@pytest.mark.parametrize("method", ["kkt", "strong_duality"])
@pytest.mark.parametrize("name", list(FOLLOWERS))
def test_vector_follower_objective(name, method):
    """min sum(Q y^2) + p (y0 - y1): y* = p * (-1/(2 Q0), 1/(2 Q1)) inside the box."""
    inner = dm.Model()
    y = inner.continuous("y", shape=(2,), lb=-1, ub=2)
    p = inner.parameter("p", value=0.0)
    inner.minimize(FOLLOWERS[name](y) + p * (y[0] - y[1]))
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=1.2)
    v = dm.argmin_kkt(m, inner, {p: 1.0 * x}, method=method, multiplier_ub=100.0)
    m.minimize(x)
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    got = [float(np.ravel(r.value(vk))[0]) for vk in v]
    np.testing.assert_allclose(got, [-1 / 1.4, 1 / 2.8], atol=1e-4)


def test_vector_follower_constraint():
    """Each entry of ``y + a*p <= b`` is a row: y* = min(1, b - a*p)."""
    inner = dm.Model()
    y = inner.continuous("y", shape=(2,), lb=-1, ub=2)
    p = inner.parameter("p", value=0.0)
    inner.minimize(dm.sum((y - 1.0) ** 2))
    inner.subject_to(y + np.array([0.5, 0.1]) * p <= np.array([1.0, 1.5]))
    m = dm.Model()
    x = m.continuous("x", lb=1, ub=1.2)
    v = dm.argmin_kkt(m, inner, {p: 1.0 * x}, multiplier_ub=100.0)
    m.minimize(x)
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    got = [float(np.ravel(r.value(vk))[0]) for vk in v]
    np.testing.assert_allclose(got, [0.5, 1.0], atol=1e-3)
