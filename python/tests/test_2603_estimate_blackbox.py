"""#2603: ``estimate_parameters`` on a black-box (``dm.custom``) least-squares model.

The issue measured a 2-parameter ``dm.custom`` ODE fit at 469 s on the default
exact Hessian. What this file pins:

- ``fisher`` (run by every ``estimate_parameters``) differentiates a
  ``dm.custom`` response instead of raising ``TypeError: Unhandled expression
  type: CustomCall``, and agrees with the same model written in ``dm``
  primitives.
- Responses that index one shared ``dm.custom`` node evaluate it once per call,
  both in ``fisher``'s Jacobian and in the JAX Gauss-Newton residual vector.
  Measured on a 30-response RK4 reproducer: ``fisher`` went from 180 s to ~2 s,
  and the GN solve from 30.9 s (3x *slower* than exact) to 6.7 s (exact: 11.1 s).
- ``estimate_parameters`` defaults to ``gauss_newton="auto"``, whose decline is
  logged at INFO rather than WARNING.
- ``parameter_scale`` reaches POUNCE's user scaling and leaves the answer alone.
- The "Rust model repr unavailable" message is INFO, not WARNING, when a
  ``dm.custom`` node is the cause.
"""

import logging
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

import discopt.estimate as est  # noqa: E402
import discopt.modeling as dm  # noqa: E402
import numpy as np  # noqa: E402
from discopt.estimate import Experiment, ExperimentModel, estimate_parameters  # noqa: E402

T = np.linspace(0.0, 3.0, 10)
SIGMA = 0.05
TRUE_A, TRUE_K = 4.0, 1.2
Y = TRUE_A * np.exp(-TRUE_K * T) + np.random.default_rng(2603).normal(0.0, SIGMA, T.size)
DATA = {f"y_{i}": float(v) for i, v in enumerate(Y)}


class _Counter:
    def __init__(self):
        self.calls = 0

    def body(self, a, k):
        # A Python call counter: each eager evaluation or JAX trace of the
        # opaque body runs this line once.
        self.calls += 1
        return a * jnp.exp(-k * jnp.asarray(T))


class BlackBoxDecay(Experiment):
    """y_i = A exp(-k t_i), every response indexing one shared ``dm.custom`` node."""

    def __init__(self, counter=None):
        self.counter = counter or _Counter()

    def create_model(self, **kwargs):
        m = dm.Model("blackbox_decay")
        a = m.continuous("A", lb=0.5, ub=10.0)
        k = m.continuous("k", lb=0.05, ub=5.0)
        ys = dm.custom(self.counter.body, name="decay")(a, k)
        responses = {f"y_{i}": ys[i] for i in range(T.size)}
        return ExperimentModel(m, {"A": a, "k": k}, {}, responses, {n: SIGMA for n in responses})


class SymbolicDecay(Experiment):
    """The same model in ``dm`` primitives (POUNCE tape, no JAX)."""

    def create_model(self, **kwargs):
        m = dm.Model("symbolic_decay")
        a = m.continuous("A", lb=0.5, ub=10.0)
        k = m.continuous("k", lb=0.05, ub=5.0)
        responses = {f"y_{i}": a * dm.exp(-k * float(t)) for i, t in enumerate(T)}
        return ExperimentModel(m, {"A": a, "k": k}, {}, responses, {n: SIGMA for n in responses})


def test_blackbox_estimate_matches_symbolic_model():
    """Fails before #2603 with ``TypeError: Unhandled expression type: CustomCall``."""
    bb = estimate_parameters(BlackBoxDecay(), DATA)
    sym = estimate_parameters(SymbolicDecay(), DATA)
    for name in ("A", "k"):
        assert bb.parameters[name] == pytest.approx(sym.parameters[name], rel=1e-5)
    assert bb.objective == pytest.approx(sym.objective, rel=1e-6)
    np.testing.assert_allclose(bb.fim, sym.fim, rtol=1e-5)
    np.testing.assert_allclose(bb.covariance, sym.covariance, rtol=1e-5)


def test_fisher_evaluates_shared_custom_node_once_per_call():
    """Fails before #2603: one eager value + one ``jax.jacobian`` per response.

    That is 2 evaluations of the body per response (20 here); the shared tape
    under ``jax.jit`` traces it a fixed number of times whatever the count.
    """
    counter = _Counter()
    em = BlackBoxDecay(counter).create_model()
    x = np.array([TRUE_A, TRUE_K])
    exprs = [em.responses[n] for n in em.response_names]
    counter.calls = 0
    values, jac, sizes = est._response_jacobian(em.model, exprs, x, [0.5, 0.05], [10.0, 5.0])
    assert sizes == [1] * T.size
    np.testing.assert_allclose(values, TRUE_A * np.exp(-TRUE_K * T), rtol=1e-12)
    expected = np.column_stack([np.exp(-TRUE_K * T), -TRUE_A * T * np.exp(-TRUE_K * T)])
    np.testing.assert_allclose(jac.toarray(), expected, rtol=1e-10, atol=1e-14)
    assert counter.calls <= 3, counter.calls


def test_gauss_newton_residuals_share_the_custom_node():
    """Fails before #2603: the JAX GN builder compiled each residual separately,
    so building and evaluating its Hessian traced the body once per residual."""
    from discopt._relax.nlp_evaluator import NLPEvaluator

    counter = _Counter()
    em = BlackBoxDecay(counter).create_model()
    terms = [((DATA[n] - em.responses[n]) / SIGMA) ** 2 for n in em.response_names]
    em.model.minimize(dm.sum(terms))
    ev = NLPEvaluator(em.model, gauss_newton=True)
    assert ev.is_gauss_newton
    x = np.array([TRUE_A, TRUE_K])
    counter.calls = 0
    h = np.asarray(ev.evaluate_lagrangian_hessian(x, 1.0, np.zeros(0)))
    assert counter.calls < T.size, counter.calls
    r_jac = np.column_stack([np.exp(-TRUE_K * T), -TRUE_A * T * np.exp(-TRUE_K * T)]) / SIGMA
    gn = 2.0 * r_jac.T @ r_jac
    h_full = h if h.shape == (2, 2) else np.tril(h) + np.tril(h, -1).T
    np.testing.assert_allclose(np.tril(h_full), np.tril(gn), rtol=1e-8)


def test_parametric_compile_expression_handles_custom_call():
    from discopt.parametric import compile_expression, flatten_params

    m = dm.Model("p")
    x = m.continuous("x", shape=(2,), lb=-3, ub=3)

    def raw(v):
        return jnp.sum(jnp.sin(v) ** 2) + v[0] * v[1]

    fn = compile_expression(dm.custom(raw)(x) + 2.0 * x[0], m)
    p = flatten_params(m)
    xv = jnp.array([0.4, -1.1])
    assert float(fn(xv, p)) == pytest.approx(float(raw(xv) + 2.0 * xv[0]))
    g = jax.grad(lambda v: fn(v, p))(xv)
    np.testing.assert_allclose(np.asarray(g), np.asarray(jax.grad(raw)(xv)) + [2.0, 0.0])


def test_estimate_defaults_to_auto_gauss_newton(monkeypatch):
    seen = []
    real_solve = dm.Model.solve

    def spy(self, *args, **kwargs):
        seen.append(dict(kwargs))
        return real_solve(self, *args, **kwargs)

    monkeypatch.setattr(dm.Model, "solve", spy)
    estimate_parameters(SymbolicDecay(), DATA)
    estimate_parameters(SymbolicDecay(), DATA, solver_options={"gauss_newton": False})
    assert seen[0]["gauss_newton"] == "auto"
    assert seen[1]["gauss_newton"] is False


def _maximized_least_squares():
    m = dm.Model("max_ls")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    m.maximize(-((x - 1.0) ** 2))
    return m


@pytest.mark.parametrize(("flag", "level"), [(True, logging.WARNING), ("auto", logging.INFO)])
def test_auto_gauss_newton_declines_at_info(caplog, flag, level):
    """GN declines on a maximized objective; only an explicit request warns."""
    with caplog.at_level(logging.DEBUG):
        r = _maximized_least_squares().solve(gauss_newton=flag, skip_convex_check=True)
    assert r.objective == pytest.approx(0.0, abs=1e-7)
    declines = [rec for rec in caplog.records if "gauss_newton ignored" in rec.getMessage()]
    assert declines, "the probe did not exercise the GN decline"
    assert {rec.levelno for rec in declines} == {level}


def test_gauss_newton_rejects_unknown_string():
    with pytest.raises(ValueError, match="gauss_newton"):
        _maximized_least_squares().solve(gauss_newton="yes")


def test_parameter_scale_reaches_pounce_and_keeps_the_answer(monkeypatch):
    seen = []
    real_solve = dm.Model.solve

    def spy(self, *args, **kwargs):
        seen.append(dict(kwargs))
        return real_solve(self, *args, **kwargs)

    monkeypatch.setattr(dm.Model, "solve", spy)
    base = estimate_parameters(SymbolicDecay(), DATA)
    scaled = estimate_parameters(SymbolicDecay(), DATA, parameter_scale={"A": 4.0, "k": 0.5})
    opts = seen[1]
    assert opts["solver"] == "pounce" and "skip_convex_check" not in opts
    factors = sorted(float(f) for f in opts["pounce_scaling"]["variables"].values())
    assert factors == pytest.approx([0.25, 2.0])
    for name in ("A", "k"):
        assert scaled.parameters[name] == pytest.approx(base.parameters[name], rel=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        (dict(parameter_scale={"nope": 1.0}), KeyError),
        (dict(parameter_scale={"A": 0.0}), ValueError),
        (dict(parameter_scale={"A": 2.0}, solver_options={"solver": "ipopt"}), ValueError),
        (
            dict(parameter_scale={"A": 2.0}, solver_options={"pounce_scaling": {"objective": 2}}),
            ValueError,
        ),
    ],
)
def test_parameter_scale_refusals(kwargs, exc):
    with pytest.raises(exc):
        estimate_parameters(SymbolicDecay(), DATA, **kwargs)


def test_custom_model_repr_message_is_info(caplog):
    with caplog.at_level(logging.DEBUG, logger="discopt.solver"):
        estimate_parameters(BlackBoxDecay(), DATA)
    recs = [r for r in caplog.records if "Rust model repr unavailable" in r.getMessage()]
    assert recs, "the probe did not reach the Rust repr build"
    assert all(r.levelno == logging.INFO for r in recs)
