"""The JAX ``NLPEvaluator`` memoizes the objective and gradient on a model with no
constraints.

A constrained model already shares one fused objective+constraints evaluation per
point (G1). An unconstrained model had no memo at all, and the IPM asks for the
objective and gradient again at points it has already evaluated: on the #2603 ODE
fit (a ``dm.custom`` RK4 body, the reason this path runs) 3 of 14 objective and 4
of 13 gradient calls repeated a point, each a full simulation. These tests count
calls into the compiled functions, so they fail on an evaluator without the memo.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

import discopt.modeling as dm  # noqa: E402
import numpy as np  # noqa: E402
from discopt._relax.nlp_evaluator import NLPEvaluator  # noqa: E402

T = np.linspace(0.0, 2.0, 6)
Y = 3.0 * np.exp(-0.7 * T)


def _model(with_param=False):
    m = dm.Model("memo")
    a = m.continuous("a", lb=0.1, ub=10.0)
    k = m.continuous("k", lb=0.01, ub=5.0)
    ys = dm.custom(lambda a, k: a * jnp.exp(-k * jnp.asarray(T)), name="decay")(a, k)
    if with_param:
        w = m.parameter("w", value=1.0)
        m.minimize(w * dm.sum([(ys[i] - float(Y[i])) ** 2 for i in range(T.size)]))
    else:
        m.minimize(dm.sum([(ys[i] - float(Y[i])) ** 2 for i in range(T.size)]))
    return m


class _Counting:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, *args):
        self.calls += 1
        return self.fn(*args)


def _counted(ev):
    assert ev.n_constraints == 0 and ev._fused_fc_jit is None, "not the unfused path"
    ev._obj_fn_jit = _Counting(ev._obj_fn_jit)
    ev._grad_fn_jit = _Counting(ev._grad_fn_jit)
    return ev._obj_fn_jit, ev._grad_fn_jit


def test_repeated_point_is_evaluated_once():
    ev = NLPEvaluator(_model())
    obj, grad = _counted(ev)
    x = np.array([2.0, 0.5])
    f1, g1 = ev.evaluate_objective(x), ev.evaluate_gradient(x)
    f2, g2 = ev.evaluate_objective(x.copy()), ev.evaluate_gradient(x.copy())
    assert (obj.calls, grad.calls) == (1, 1)
    assert f1 == f2 and np.array_equal(g1, g2)
    # A new point is a miss, and the old point is still held.
    ev.evaluate_objective(np.array([2.0, 0.6]))
    ev.evaluate_objective(x)
    assert obj.calls == 2


def test_memo_returns_exactly_what_a_recompute_returns():
    ev = NLPEvaluator(_model())
    _counted(ev)
    fresh = NLPEvaluator(_model())
    n = 0
    for x in ([2.0, 0.5], [1.0, 1.5], [2.0, 0.5], [9.0, 0.02]):
        x = np.asarray(x)
        assert ev.evaluate_objective(x) == fresh.evaluate_objective(x)
        assert np.array_equal(ev.evaluate_gradient(x), fresh.evaluate_gradient(x))
        n += 1
    assert n == 4


def test_caller_cannot_corrupt_the_memoized_gradient():
    ev = NLPEvaluator(_model())
    x = np.array([2.0, 0.5])
    g = ev.evaluate_gradient(x)
    want = g.copy()
    g[:] = 0.0
    assert np.array_equal(ev.evaluate_gradient(x), want)


def test_a_parameter_change_is_a_miss():
    m = _model(with_param=True)
    ev = NLPEvaluator(m)
    obj, grad = _counted(ev)
    x = np.array([2.0, 0.5])
    f1, g1 = ev.evaluate_objective(x), ev.evaluate_gradient(x)
    m._parameters[0].value = 3.0
    f2, g2 = ev.evaluate_objective(x), ev.evaluate_gradient(x)
    assert (obj.calls, grad.calls) == (2, 2)
    assert f2 == pytest.approx(3.0 * f1) and np.allclose(g2, 3.0 * g1)
