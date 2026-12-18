"""#2625: the fixed per-call overhead of ``estimate_parameters``.

Measured on the issue's 4-parameter, 40-response ``dm.custom`` decay, warm
calls, mean of 5 after one warm-up, ``import jax`` before ``import discopt``:
``method="trf"`` 0.73-0.77 s -> 0.06-0.14 s, the default NLP route 0.93-0.98 s
-> 0.30-0.37 s, with standard errors bit-identical. Three causes:

- ``import jax`` before ``import discopt`` left jax's persistent compilation
  cache off, so every XLA compile was paid in full on every call.
- The Fisher step built the response evaluator (a JAX trace and compile for a
  ``dm.custom`` response) a second time, after the TRF solve had built it.
- The Fisher step built a JAX evaluator of the objective only for its gradient,
  which is ``J_yᵀ c`` in closed form for the least-squares objective.

``compute_covariance=False`` skips the Fisher step for callers that only need
the optimum (profile likelihood refits, multistart, bootstrap).

What this file pins: each of those, and that the shortcut gives the same FIM,
covariance and reduced gradient as the general :func:`fisher` path.
"""

import os
import subprocess
import sys
import textwrap

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import discopt.estimate as est
import discopt.modeling as dm
import numpy as np
import pytest
from discopt.estimate import Experiment, ExperimentModel, estimate_parameters, fisher

T = np.linspace(0.0, 3.0, 10)
SIGMA = 0.05
Y = 4.0 * np.exp(-1.2 * T) + np.random.default_rng(2625).normal(0.0, SIGMA, T.size)
DATA = {f"y_{i}": float(v) for i, v in enumerate(Y)}


class Decay(Experiment):
    """y_i = A exp(-k t_i) in ``dm`` primitives (POUNCE tape, no JAX)."""

    def __init__(self, extra_array_response=False, k_ub=5.0):
        self.extra_array_response = extra_array_response
        self.k_ub = k_ub

    def create_model(self, **kwargs):
        m = dm.Model("decay")
        a = m.continuous("A", lb=0.5, ub=10.0)
        k = m.continuous("k", lb=0.05, ub=self.k_ub)
        responses = {}
        if self.extra_array_response:
            # An array-valued response with no data, ahead of the scalar ones:
            # the scalar responses' rows are then offset in the evaluator.
            responses["z"] = a * dm.exp(-k * np.array([0.5, 1.5, 2.5]))
        responses.update({f"y_{i}": a * dm.exp(-k * float(t)) for i, t in enumerate(T)})
        return ExperimentModel(m, {"A": a, "k": k}, {}, responses, {n: SIGMA for n in responses})


def _counting(monkeypatch, name):
    calls = []
    real = getattr(est, name)

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(est, name, spy)
    return calls


@pytest.mark.parametrize("method", ["trf", "nlp"])
def test_shortcut_matches_the_general_fisher(method):
    """FIM, covariance and reduced gradient equal the model-evaluator path."""
    res = estimate_parameters(Decay(), DATA, method=method)
    em = Decay().create_model()
    # The fitted point, the same objective, and fisher without the private hooks.
    em.model.minimize(dm.sum([((DATA[n] - em.responses[n]) / SIGMA) ** 2 for n in DATA]))
    point = {"A": res.parameters["A"], "k": res.parameters["k"]}
    ref = fisher(
        point,
        em.unknown_parameters,
        em.responses,
        sigma=SIGMA,
        model=em.model,
    )
    np.testing.assert_allclose(res.fim, ref.fim, rtol=1e-10)
    np.testing.assert_allclose(res.covariance, ref.covariance, rtol=1e-10)
    assert ref.reduced_gradient is not None
    np.testing.assert_allclose(
        res.information.reduced_gradient, ref.reduced_gradient, rtol=1e-8, atol=1e-8
    )


def test_unconstrained_gauss_newton_builds_no_model_evaluator(monkeypatch):
    import discopt.solver as solver

    calls = []
    real = solver._make_evaluator

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(solver, "_make_evaluator", spy)
    res = estimate_parameters(Decay(), DATA, method="trf")
    assert calls == [], "fisher built an evaluator of the objective it can do without"
    assert res.information is not None and res.information.reduced_gradient is not None


def test_observed_hessian_still_uses_the_model_evaluator(monkeypatch):
    import discopt.solver as solver

    calls = []
    real = solver._make_evaluator

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(solver, "_make_evaluator", spy)
    gn = estimate_parameters(Decay(), DATA, method="trf")
    obs = estimate_parameters(Decay(), DATA, method="trf", hessian="observed")
    assert len(calls) >= 1
    np.testing.assert_allclose(
        obs.information.reduced_gradient, gn.information.reduced_gradient, rtol=1e-8, atol=1e-8
    )


def test_trf_builds_the_response_evaluator_once(monkeypatch):
    calls = _counting(monkeypatch, "_response_evaluator")
    estimate_parameters(Decay(), DATA, method="trf")
    assert len(calls) == 1, f"built {len(calls)} response evaluators in one call"


def test_array_response_without_data_offsets_the_rows():
    """A no-data array response ahead of the data shifts the residual rows (trf and gradient)."""
    plain = estimate_parameters(Decay(), DATA, method="trf")
    shifted = estimate_parameters(Decay(extra_array_response=True), DATA, method="trf")
    assert shifted.objective == pytest.approx(plain.objective, rel=1e-12)
    for name in ("A", "k"):
        assert shifted.parameters[name] == pytest.approx(plain.parameters[name], rel=1e-10)
    np.testing.assert_allclose(shifted.fim, plain.fim, rtol=1e-10)
    np.testing.assert_allclose(
        shifted.information.reduced_gradient,
        plain.information.reduced_gradient,
        rtol=1e-8,
        atol=1e-8,
    )


@pytest.mark.parametrize("method", ["trf", "nlp"])
def test_compute_covariance_false_skips_fisher(monkeypatch, method):
    full = estimate_parameters(Decay(), DATA, method=method)

    def refuse(*args, **kwargs):
        raise AssertionError("fisher ran under compute_covariance=False")

    monkeypatch.setattr(est, "fisher", refuse)
    fast = estimate_parameters(Decay(), DATA, method=method, compute_covariance=False)
    assert fast.parameters == full.parameters
    assert fast.objective == full.objective
    assert fast.information is None
    assert fast.covariance.shape == fast.fim.shape == (2, 2)
    assert np.all(np.isnan(fast.covariance)) and np.all(np.isnan(fast.fim))
    assert all(np.isnan(v) for v in fast.standard_errors.values())
    assert "not computed" in fast.summary()


def test_compute_covariance_false_reports_active_bounds():
    """A fit pressed against a bound still says so without the Fisher step."""
    full = estimate_parameters(Decay(k_ub=0.8), DATA, method="trf")
    fast = estimate_parameters(Decay(k_ub=0.8), DATA, method="trf", compute_covariance=False)
    assert full.active_bounds == {"k": "upper"}
    assert fast.active_bounds == full.active_bounds
    fixed = estimate_parameters(
        Decay(), DATA, method="trf", fixed_parameters={"A": 4.0}, compute_covariance=False
    )
    assert fixed.active_bounds == {"A": "fixed"}


def test_custom_response_reuses_one_compiled_evaluator(monkeypatch):
    """A ``dm.custom`` response: one JAX evaluator per call, and the same answer."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    t = jnp.asarray(T)

    class CustomDecay(Experiment):
        def create_model(self, **kwargs):
            m = dm.Model("custom_decay")
            a = m.continuous("A", lb=0.5, ub=10.0)
            k = m.continuous("k", lb=0.05, ub=5.0)
            node = dm.custom(lambda a_, k_: a_ * jnp.exp(-k_ * t), name="decay")(a, k)
            responses = {f"y_{i}": node[i] for i in range(T.size)}
            return ExperimentModel(
                m, {"A": a, "k": k}, {}, responses, {n: SIGMA for n in responses}
            )

    ref = estimate_parameters(Decay(), DATA, method="trf")
    calls = _counting(monkeypatch, "_response_evaluator")
    res = estimate_parameters(CustomDecay(), DATA, method="trf")
    assert len(calls) == 1
    for name in ("A", "k"):
        assert res.parameters[name] == pytest.approx(ref.parameters[name], rel=1e-8)
    np.testing.assert_allclose(res.covariance, ref.covariance, rtol=1e-8)


def _run(code, env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_")}
    env.pop("DISCOPT_DISABLE_JAX_CACHE", None)
    env.update({"JAX_PLATFORMS": "cpu", **env_extra})
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def test_cache_enabled_when_jax_is_imported_first(tmp_path):
    pytest.importorskip("jax")
    line = _run(
        """
        import jax
        assert jax.config.jax_compilation_cache_dir is None
        import discopt
        print(jax.config.jax_compilation_cache_dir,
              jax.config.jax_persistent_cache_min_compile_time_secs,
              jax.config.jax_persistent_cache_min_entry_size_bytes)
        """,
        {"XDG_CACHE_HOME": str(tmp_path)},
    )
    assert line.split() == [str(tmp_path / "discopt" / "jax-cache"), "0.0", "0"]


def test_cache_respects_the_callers_choices(tmp_path):
    pytest.importorskip("jax")
    mine = str(tmp_path / "mine")
    line = _run(
        f"""
        import jax
        jax.config.update("jax_compilation_cache_dir", {mine!r})
        import discopt
        print(jax.config.jax_compilation_cache_dir)
        """,
        {"XDG_CACHE_HOME": str(tmp_path)},
    )
    assert line == mine
    line = _run(
        """
        import jax
        import discopt
        print(jax.config.jax_compilation_cache_dir,
              jax.config.jax_persistent_cache_min_compile_time_secs)
        """,
        {"XDG_CACHE_HOME": str(tmp_path), "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "2.5"},
    )
    assert line.split() == [str(tmp_path / "discopt" / "jax-cache"), "2.5"]
    line = _run(
        """
        import jax
        import discopt
        print(jax.config.jax_compilation_cache_dir)
        """,
        {"XDG_CACHE_HOME": str(tmp_path), "DISCOPT_DISABLE_JAX_CACHE": "1"},
    )
    assert line == "None"
