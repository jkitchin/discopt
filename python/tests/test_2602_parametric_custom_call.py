"""#2602: the parametric compiler must lower every node the NLP compiler lowers.

``estimate_parameters`` solved a model whose response used ``dm.custom`` and then
failed in the post-solve response Jacobian with ``TypeError: Unhandled expression
type: CustomCall``. The parametric compiler (``_compile_parametric_node``) was a
hand-maintained copy of the NLP DAG compiler that had drifted: no ``CustomCall``
branch, and ``atan``, ``tanh``, ``atan2``, ``signpower``, ``norm1``/``norminf``
and others missing. It now lowers through the NLP compiler's tape, so the two
cannot drift again; the parity test below pins that for every intrinsic.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import pytest

pytest.importorskip("jax", reason="JAX is the optional discopt[jax] extra (#1873)")

import discopt.modeling as dm
import jax
import jax.numpy as jnp
import numpy as np
from discopt._relax.dag_compiler import compile_expression as nlp_compile
from discopt.estimate import Experiment, ExperimentModel, estimate_parameters
from discopt.modeling.core import FunctionCall
from discopt.parametric import compile_expression, flatten_params


class _SinExp(Experiment):
    """The issue's reproducer: y = sin(k) through an opaque ``dm.custom`` node."""

    def create_model(self, **kwargs):
        m = dm.Model("sin")
        k = m.continuous("k", lb=0.0, ub=3.0)
        y = dm.custom(jnp.sin, name="sin")(k)
        return ExperimentModel(
            model=m,
            unknown_parameters={"k": k},
            design_inputs={},
            responses={"y": y},
            measurement_error={"y": 0.1},
        )


def test_estimate_parameters_with_custom_call_response():
    """Issue repro: the fit and its covariance come back, and match the analytic ones."""
    res = estimate_parameters(_SinExp(), {"y": 0.5}, initial_guess={"k": 0.5})
    k_hat = float(res.parameters["k"])
    np.testing.assert_allclose(k_hat, np.arcsin(0.5), atol=1e-6)
    # One observation, one parameter: var(k) = (sigma / (dy/dk))^2 = (0.1 / cos k)^2.
    np.testing.assert_allclose(float(res.covariance[0, 0]), (0.1 / np.cos(k_hat)) ** 2, rtol=1e-6)


def test_estimate_parameters_with_external_response():
    """``dm.external`` is a ``CustomCall`` too; its caller-supplied Jacobian is used."""
    calls = {"jac": 0}

    def f(x):
        return np.asarray(np.sin(float(np.asarray(x)[0])))

    def jac(x):
        calls["jac"] += 1
        return np.asarray([np.cos(float(np.asarray(x)[0]))])

    def hess(x):
        return np.asarray([[-np.sin(float(np.asarray(x)[0]))]])

    block = dm.external(f, jac=jac, hess=hess, shape=(), name="ext_sin")

    class ExtExp(Experiment):
        def create_model(self, **kwargs):
            m = dm.Model("ext")
            k = m.continuous("k", shape=(1,), lb=0.0, ub=3.0)
            return ExperimentModel(
                model=m,
                unknown_parameters={"k": k},
                design_inputs={},
                responses={"y": block(k)},
                measurement_error={"y": 0.1},
            )

    res = estimate_parameters(ExtExp(), {"y": 0.5}, initial_guess={"k": np.array([0.5])})
    k_hat = float(np.ravel(res.parameters["k"])[0])
    np.testing.assert_allclose(k_hat, np.arcsin(0.5), atol=1e-6)
    np.testing.assert_allclose(float(res.covariance[0, 0]), (0.1 / np.cos(k_hat)) ** 2, rtol=1e-6)
    assert calls["jac"] > 0, "the caller-supplied Jacobian was never consulted"


def test_custom_call_parameter_derivative():
    """``d/dp`` flows through a ``CustomCall`` whose argument contains a Parameter."""
    m = dm.Model("p")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    p = m.parameter("p", value=0.3)
    expr = dm.custom(lambda u: jnp.exp(u) * u, name="uexpu")(x * p)
    fn = compile_expression(expr, m)
    xv, pv = jnp.array([1.2]), flatten_params(m)
    u = 1.2 * 0.3
    np.testing.assert_allclose(float(fn(xv, pv)), np.exp(u) * u, rtol=1e-12)
    dfdp = jax.grad(lambda pp: fn(xv, pp))(pv)
    np.testing.assert_allclose(float(dfdp[0]), 1.2 * np.exp(u) * (1.0 + u), rtol=1e-12)


# Every FunctionCall name the NLP compiler lowers, with a point inside its domain.
_UNARY = [
    "exp", "log", "log2", "log10", "sqrt", "sin", "cos", "tan", "atan", "sinh",
    "cosh", "asin", "acos", "tanh", "asinh", "acosh", "atanh", "erf", "log1p",
    "sigmoid", "softplus", "abs", "sign", "entropy",
]  # fmt: skip
_BINARY = ["min", "max", "atan2", "signpower", "centropy"]
_ARRAY = ["prod", "norm1", "norm2", "norminf"]


def _arg_value(name):
    if name == "acosh":
        return 1.7
    if name in ("asin", "acos", "atanh"):
        return 0.4
    return 0.7


@pytest.mark.parametrize("name", _UNARY + _BINARY + _ARRAY)
def test_parametric_matches_nlp_compiler(name):
    """Value and parameter-gradient agree with the NLP compiler for every intrinsic."""
    m = dm.Model(name)
    p = m.parameter("p", value=1.1)
    if name in _ARRAY:
        x = m.continuous("x", shape=(3,), lb=-5.0, ub=5.0)
        expr = FunctionCall(name, x * p)
        xv = jnp.array([0.4, -0.9, 0.6])
    else:
        x = m.continuous("x", shape=(2,), lb=-5.0, ub=5.0)
        a = x[0] * p
        expr = FunctionCall(name, a, x[1]) if name in _BINARY else FunctionCall(name, a)
        xv = jnp.array([_arg_value(name) / 1.1, 0.8])

    par = compile_expression(expr, m)
    pv = flatten_params(m)
    want = float(nlp_compile(expr, m)(xv))
    executed = 0
    np.testing.assert_allclose(float(par(xv, pv)), want, rtol=1e-12, atol=1e-14)
    executed += 1

    # Parameter-gradient parity against the NLP compiler with p rebound per call.
    def nlp_of_p(pp):
        p.value = pp
        return float(nlp_compile(expr, m)(xv))

    g = float(jax.grad(lambda pp: par(xv, pp))(pv)[0])
    h = 1e-6
    fd = (nlp_of_p(1.1 + h) - nlp_of_p(1.1 - h)) / (2 * h)
    p.value = 1.1
    if name != "sign":  # piecewise constant: d/dp is 0 analytically, FD agrees
        np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-7)
        executed += 1
    assert executed >= 1


def test_deep_chain_does_not_recurse():
    """Inherits the NLP tape's iterative lowering (#925): a 5000-term chain compiles."""
    m = dm.Model("deep")
    x = m.continuous("x", lb=0.0, ub=1.0)
    p = m.parameter("p", value=2.0)
    expr = x * p
    for _ in range(5000):
        expr = expr + x * p
    fn = compile_expression(expr, m)
    np.testing.assert_allclose(float(fn(jnp.array([0.5]), flatten_params(m))), 5001.0)


@pytest.mark.parametrize(
    "value,index",
    [(2.5, None), ([2.5], 0), ([2.5], None), ([2.5, -1.0], 1), ([[2.5, 0.0], [1.0, 3.0]], (1, 1))],
    ids=["scalar", "shape1-indexed", "shape1-whole", "vector-indexed", "matrix-indexed"],
)
def test_parameter_shape_matches_nlp_compiler(value, index):
    """A parameter keeps the shape the NLP compiler gives it (review of #2607).

    A size-1 parameter of shape ``(1,)`` used to collapse to a scalar here, so
    ``p[0]`` worked on the NLP path and raised ``IndexError`` on this one.
    """
    m = dm.Model("pshape")
    x = m.continuous("x", lb=0.0, ub=4.0)
    p = m.parameter("p", value=value)
    expr = x * (p if index is None else p[index])
    xv = jnp.array([2.0])
    got = compile_expression(expr, m)(xv, flatten_params(m))
    want = nlp_compile(expr, m)(xv)
    assert jnp.shape(got) == jnp.shape(want)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=0, atol=0)
