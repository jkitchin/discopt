"""#2618: ``estimate_parameters(method="trf")``, a trust-region least-squares route.

The issue: residuals from an adaptive-step ODE solve inside ``dm.custom`` carry
solver noise in their gradient, so the interior-point KKT test never passes and
``estimate_parameters`` times out or raises. ``scipy.optimize.least_squares``
(``method="trf"``) stops on the step and ``χ²`` change and finishes the fit.

What this file pins:

- ``method="trf"`` reaches the same estimate, objective and covariance as the
  default NLP route on a smooth model (tape path, no JAX).
- On a ``dm.custom`` residual whose Jacobian carries tolerance-scale noise it
  converges to the noise-free optimum. Measured on this fixture: the default NLP
  route stops at ``iteration_limit`` and raises (10.5 s), TRF converges in 0.6 s
  to within 1e-6 relative of the clean fit.
- Fixed parameters leave the vector, bounds are honoured, ``parameter_scale``
  becomes ``x_scale``, the initial guess is the start, array parameters work.
- Models the route cannot represent (constraints, free non-parameter variables,
  integer parameters, array responses) and unknown options are refused loudly.
"""

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.optimize
from discopt.estimate import Experiment, ExperimentModel, estimate_parameters

T = np.linspace(0.0, 3.0, 10)
SIGMA = 0.05
Y = 4.0 * np.exp(-1.2 * T) + np.random.default_rng(2618).normal(0.0, SIGMA, T.size)
DATA = {f"y_{i}": float(v) for i, v in enumerate(Y)}


class Decay(Experiment):
    """y_i = A exp(-k t_i) in ``dm`` primitives (POUNCE tape, no JAX)."""

    def __init__(self, a_bounds=(0.5, 10.0), k_bounds=(0.05, 5.0)):
        self.a_bounds = a_bounds
        self.k_bounds = k_bounds

    def create_model(self, **kwargs):
        m = dm.Model("decay")
        a = m.continuous("A", lb=self.a_bounds[0], ub=self.a_bounds[1])
        k = m.continuous("k", lb=self.k_bounds[0], ub=self.k_bounds[1])
        responses = {f"y_{i}": a * dm.exp(-k * float(t)) for i, t in enumerate(T)}
        return ExperimentModel(m, {"A": a, "k": k}, {}, responses, {n: SIGMA for n in responses})


def _spy_least_squares(monkeypatch):
    calls = []
    real = scipy.optimize.least_squares

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "least_squares", spy)
    return calls


def test_trf_matches_the_nlp_route(monkeypatch):
    calls = _spy_least_squares(monkeypatch)
    nlp = estimate_parameters(Decay(), DATA)
    trf = estimate_parameters(Decay(), DATA, method="trf")
    assert len(calls) == 1, "the TRF route did not call least_squares"
    assert calls[0][1]["method"] == "trf"
    for name in ("A", "k"):
        assert trf.parameters[name] == pytest.approx(nlp.parameters[name], rel=1e-6)
    assert trf.objective == pytest.approx(nlp.objective, rel=1e-9)
    np.testing.assert_allclose(trf.covariance, nlp.covariance, rtol=1e-6)
    np.testing.assert_allclose(trf.fim, nlp.fim, rtol=1e-6)
    sr = trf.solve_result
    assert sr.status == "local_optimal" and not sr.gap_certified
    assert sr.algorithm_route == "least_squares_trf"
    assert sr.solver_stats["least_squares/nfev"] >= 1
    # The objective is χ² = Σ ((y_obs - y)/σ)², as on the NLP route.
    a, k = trf.parameters["A"], trf.parameters["k"]
    chi2 = float(np.sum(((Y - a * np.exp(-k * T)) / SIGMA) ** 2))
    assert trf.objective == pytest.approx(chi2, rel=1e-12)


def test_trf_converges_through_a_noisy_jacobian():
    """The issue's class: a ``dm.custom`` residual with solver noise in dy/dθ."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    @jax.custom_jvp
    def decay(a, k):
        return a * jnp.exp(-k * jnp.asarray(T))

    @decay.defjvp
    def _decay_jvp(primals, tangents):
        a, k = primals
        da, dk = tangents
        e = jnp.exp(-k * jnp.asarray(T))
        # Tolerance-scale noise, nonsmooth in θ, as from an adaptive ODE solve.
        noise = 1e-3 * jnp.sin(1e7 * a + 3e7 * k + jnp.arange(T.size))
        return decay(a, k), e * da - a * jnp.asarray(T) * e * dk + noise * (da + dk)

    class Noisy(Experiment):
        def create_model(self, **kwargs):
            m = dm.Model("noisy_decay")
            a = m.continuous("A", lb=0.5, ub=10.0)
            k = m.continuous("k", lb=0.05, ub=5.0)
            ys = dm.custom(decay, name="decay")(a, k)
            r = {f"y_{i}": ys[i] for i in range(T.size)}
            return ExperimentModel(m, {"A": a, "k": k}, {}, r, {n: SIGMA for n in r})

    clean = estimate_parameters(Decay(), DATA)
    noisy = estimate_parameters(Noisy(), DATA, initial_guess={"A": 2.0, "k": 0.5}, method="trf")
    for name in ("A", "k"):
        assert noisy.parameters[name] == pytest.approx(clean.parameters[name], rel=1e-5)
    assert noisy.objective == pytest.approx(clean.objective, rel=1e-8)


def test_fixed_parameter_leaves_the_vector(monkeypatch):
    calls = _spy_least_squares(monkeypatch)
    nlp = estimate_parameters(Decay(), DATA, fixed_parameters={"k": 1.0})
    trf = estimate_parameters(Decay(), DATA, fixed_parameters={"k": 1.0}, method="trf")
    x0 = np.asarray(calls[0][0][1])
    assert x0.shape == (1,), x0
    assert trf.parameters["k"] == 1.0
    assert trf.parameters["A"] == pytest.approx(nlp.parameters["A"], rel=1e-6)
    assert trf.active_bounds == {"k": "fixed"}
    assert np.isnan(trf.covariance[1, 1])
    assert trf.covariance[0, 0] == pytest.approx(nlp.covariance[0, 0], rel=1e-6)


def test_every_parameter_fixed_evaluates_the_point(monkeypatch):
    calls = _spy_least_squares(monkeypatch)
    trf = estimate_parameters(Decay(), DATA, fixed_parameters={"A": 4.0, "k": 1.2}, method="trf")
    assert not calls
    chi2 = float(np.sum(((Y - 4.0 * np.exp(-1.2 * T)) / SIGMA) ** 2))
    assert trf.objective == pytest.approx(chi2, rel=1e-12)
    assert trf.active_bounds == {"A": "fixed", "k": "fixed"}


def test_bounds_are_the_box():
    """The unconstrained k* ≈ 1.2 is above ub = 1.0: TRF stops on the bound."""
    nlp = estimate_parameters(Decay(k_bounds=(0.05, 1.0)), DATA)
    trf = estimate_parameters(Decay(k_bounds=(0.05, 1.0)), DATA, method="trf")
    assert trf.parameters["k"] == pytest.approx(1.0, abs=1e-8)
    assert trf.parameters["A"] == pytest.approx(nlp.parameters["A"], rel=1e-6)
    assert trf.active_bounds == {"k": "upper"}
    assert trf.objective == pytest.approx(nlp.objective, rel=1e-8)


def test_parameter_scale_is_x_scale(monkeypatch):
    calls = _spy_least_squares(monkeypatch)
    base = estimate_parameters(Decay(), DATA, method="trf")
    scaled = estimate_parameters(Decay(), DATA, method="trf", parameter_scale={"A": 4.0, "k": 0.5})
    np.testing.assert_array_equal(calls[0][1]["x_scale"], [1.0, 1.0])
    np.testing.assert_array_equal(calls[1][1]["x_scale"], [4.0, 0.5])
    for name in ("A", "k"):
        assert scaled.parameters[name] == pytest.approx(base.parameters[name], rel=1e-6)
    with pytest.raises(KeyError, match="not an unknown parameter"):
        estimate_parameters(Decay(), DATA, method="trf", parameter_scale={"q": 1.0})


def test_initial_guess_is_the_start(monkeypatch):
    calls = _spy_least_squares(monkeypatch)
    estimate_parameters(Decay(), DATA, method="trf", initial_guess={"A": 2.0, "k": 0.7})
    estimate_parameters(Decay(), DATA, method="trf")
    np.testing.assert_array_equal(calls[0][0][1], [2.0, 0.7])
    # No guess: the bounds' midpoint, as the default NLP route starts.
    np.testing.assert_allclose(calls[1][0][1], [5.25, 2.525])
    with pytest.warns(UserWarning, match="outside their bounds"):
        estimate_parameters(Decay(), DATA, method="trf", initial_guess={"A": 50.0})


def test_solver_options_reach_least_squares(monkeypatch):
    calls = _spy_least_squares(monkeypatch)
    estimate_parameters(Decay(), DATA, method="trf", solver_options={"xtol": 1e-12, "ftol": 1e-12})
    assert calls[0][1]["xtol"] == 1e-12 and calls[0][1]["ftol"] == 1e-12


def test_nfev_limit_is_a_failed_solve():
    with pytest.raises(ValueError, match="local_limit"):
        estimate_parameters(
            Decay(),
            DATA,
            method="trf",
            initial_guess={"A": 1.0, "k": 3.0},
            solver_options={"max_nfev": 1},
        )


def test_array_parameter():
    class ArrayDecay(Experiment):
        def create_model(self, **kwargs):
            m = dm.Model("array_decay")
            th = m.continuous("theta", shape=(2,), lb=[0.5, 0.05], ub=[10.0, 5.0])
            r = {f"y_{i}": th[0] * dm.exp(-th[1] * float(t)) for i, t in enumerate(T)}
            return ExperimentModel(m, {"theta": th}, {}, r, {n: SIGMA for n in r})

    ref = estimate_parameters(Decay(), DATA, method="trf")
    arr = estimate_parameters(ArrayDecay(), DATA, method="trf", initial_guess={"theta": [3.0, 1.0]})
    theta = np.asarray(arr.solve_result.x["theta"])
    assert theta.shape == (2,)
    np.testing.assert_allclose(theta, [ref.parameters["A"], ref.parameters["k"]], rtol=1e-6)
    np.testing.assert_allclose(arr.fim, ref.fim, rtol=1e-6)


def test_repeated_observations_are_rows():
    """An array of observations of one response contributes one row each."""
    one = estimate_parameters(Decay(), DATA, method="trf")
    twice = {k: np.array([v, v]) for k, v in DATA.items()}
    two = estimate_parameters(Decay(), twice, method="trf")
    assert two.n_observations == 2 * one.n_observations
    assert two.objective == pytest.approx(2.0 * one.objective, rel=1e-9)
    for name in ("A", "k"):
        assert two.parameters[name] == pytest.approx(one.parameters[name], rel=1e-6)


class _Constrained(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("constrained")
        a = m.continuous("A", lb=0.5, ub=10.0)
        k = m.continuous("k", lb=0.05, ub=5.0)
        m.subject_to(a + k <= 20.0)
        r = {f"y_{i}": a * dm.exp(-k * float(t)) for i, t in enumerate(T)}
        return ExperimentModel(m, {"A": a, "k": k}, {}, r, {n: SIGMA for n in r})


class _LooseState(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("loose")
        a = m.continuous("A", lb=0.5, ub=10.0)
        k = m.continuous("k", lb=0.05, ub=5.0)
        s = m.continuous("s", lb=0.0, ub=1.0)
        r = {f"y_{i}": a * dm.exp(-k * float(t)) + s for i, t in enumerate(T)}
        return ExperimentModel(m, {"A": a, "k": k}, {}, r, {n: SIGMA for n in r})


class _IntegerParameter(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("integer")
        a = m.integer("A", lb=0, ub=10)
        k = m.continuous("k", lb=0.05, ub=5.0)
        r = {f"y_{i}": a * dm.exp(-k * float(t)) for i, t in enumerate(T)}
        return ExperimentModel(m, {"A": a, "k": k}, {}, r, {n: SIGMA for n in r})


class _ArrayResponse(Experiment):
    def create_model(self, **kwargs):
        m = dm.Model("array_response")
        a = m.continuous("A", lb=0.5, ub=10.0)
        k = m.continuous("k", lb=0.05, ub=5.0)
        r = {"y": a * dm.exp(-k * T)}
        return ExperimentModel(m, {"A": a, "k": k}, {}, r, {"y": SIGMA})


@pytest.mark.parametrize(
    ("experiment", "data", "match"),
    [
        (_Constrained(), DATA, "constraint"),
        (_LooseState(), DATA, r"\['s'\]"),
        (_IntegerParameter(), DATA, "continuous parameters"),
        (_ArrayResponse(), {"y": 1.0}, "scalar responses"),
    ],
)
def test_trf_refuses_what_it_cannot_represent(experiment, data, match):
    with pytest.raises(ValueError, match=match):
        estimate_parameters(experiment, data, method="trf")


def test_trf_refuses_model_solve_options():
    with pytest.raises(ValueError, match="least_squares options"):
        estimate_parameters(Decay(), DATA, method="trf", solver_options={"solver": "pounce"})
    with pytest.raises(ValueError, match="least_squares options"):
        estimate_parameters(Decay(), DATA, method="trf", solver_options={"loss": "soft_l1"})


def test_unknown_method_is_refused():
    with pytest.raises(ValueError, match="method must be one of"):
        estimate_parameters(Decay(), DATA, method="lm")


@pytest.mark.parametrize("method", ["nlp", "trf"])
def test_array_valued_response_is_refused_before_the_solve(method):
    """``method="nlp"`` built an array objective and died in the solver with a ``TypeError``."""

    class ArrayResponse(Experiment):
        def create_model(self, **kwargs):
            m = dm.Model()
            k = m.continuous("k", lb=0.0, ub=5.0)
            t = np.array([1.0, 2.0, 3.0])
            return ExperimentModel(m, {"k": k}, {}, {"y": k * t}, {"y": 0.1})

    with pytest.raises(ValueError, match=r"needs scalar responses; 'y' has shape \(3,\)"):
        estimate_parameters(ArrayResponse(), {"y": np.array([1.0, 2.0, 3.0])}, method=method)
