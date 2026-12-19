"""#2663: ``gauss_newton="auto"`` falls back to the exact Hessian when Gauss-Newton stalls.

The issue's fit: the Langmuir-Hinshelwood rate law fitted to data from another
mechanism, so the residuals stay large at the optimum (deviance 10.68 on 12 points)
and ``k`` sits on its upper bound. Gauss-Newton drops ``Σ rᵢ ∇²rᵢ``; here
``ρ(H_GN⁻¹ S) = 14.9`` on the free parameters, so its full step overshoots and
POUNCE crawled at ``α = 1/8`` to the 3000-iteration limit, and
``estimate_parameters`` raised. The exact Hessian converges in a fraction of a
second.

The tests cap POUNCE at 200 iterations (``pounce_options``), which on this fit
deterministically leaves the Gauss-Newton solve at ``iteration_limit`` and keeps
the file fast; the exact-Hessian retry needs far fewer.
"""

import logging

import discopt.modeling as dm
import pytest
from discopt.estimate import Experiment, ExperimentModel, estimate_parameters

SIGMA = 0.02
PTS = [(a, b) for a in (0.1, 0.3, 0.5) for b in (0.1, 0.3, 0.5)] + [(0.6921772649852012, 5.0)] * 3
DATA = dict(
    zip(
        [f"r{i}" for i in range(12)],
        [
            0.001263,
            0.012313,
            0.005464,
            0.00376,
            0.019919,
            0.054911,
            0.061459,
            0.03016,
            0.082949,
            1.049633,
            1.021216,
            1.005228,
        ],
    )
)
#: The exact-Hessian optimum (``gauss_newton=False``, default options).
OPT_OBJECTIVE = 10.6758713
CAP = {"pounce_options": {"max_iter": 200}}
RETRY_LOG = "re-solving with the exact Hessian"


class LH(Experiment):
    """Langmuir-Hinshelwood rate law r = k KA KB a b / (1 + KA a + KB b)^2."""

    def create_model(self, **kw):
        m = dm.Model("LH")
        P = {n: m.continuous(n, lb=1e-3, ub=100.0) for n in ("k", "KA", "KB")}
        resp = {
            f"r{i}": P["k"] * P["KA"] * P["KB"] * a * b / (1 + P["KA"] * a + P["KB"] * b) ** 2
            for i, (a, b) in enumerate(PTS)
        }
        return ExperimentModel(m, P, {}, resp, {n: SIGMA for n in resp})


def test_explicit_gauss_newton_stalls_on_this_fit_and_says_what_to_change():
    """The premise: Gauss-Newton alone does not converge here, and is not retried."""
    with pytest.raises(ValueError, match="iteration_limit.*gauss_newton='auto' or False"):
        estimate_parameters(LH(), DATA, solver_options={**CAP, "gauss_newton": True})


def test_auto_default_retries_with_exact_hessian(caplog):
    with caplog.at_level(logging.INFO, logger="discopt.solver"):
        r = estimate_parameters(LH(), DATA, solver_options=CAP)
    assert sum(RETRY_LOG in rec.getMessage() for rec in caplog.records) == 1
    assert r.objective == pytest.approx(OPT_OBJECTIVE, rel=1e-6)
    assert r.parameters["k"] == pytest.approx(100.0, rel=1e-6)
    assert r.active_bounds == {"k": "upper"}


def test_model_solve_auto_retries_and_restores_the_flag():
    """The fallback lives in ``Model.solve``'s continuous NLP, not in estimation."""
    em = LH().create_model()
    em.model.minimize(
        dm.sum([((DATA[n] - em.responses[n]) / SIGMA) ** 2 for n in em.response_names])
    )
    auto = em.model.solve(skip_convex_check=True, gauss_newton="auto", **CAP)
    assert auto.status == "feasible"  # local solve, converged; no dual bound by design
    assert auto.objective == pytest.approx(OPT_OBJECTIVE, rel=1e-6)
    # The retry clears the Gauss-Newton flag for its own solve only.
    assert em.model._gauss_newton_hessian is True
    assert em.model._gauss_newton_auto is True
    explicit = em.model.solve(skip_convex_check=True, gauss_newton=True, **CAP)
    assert explicit.status == "iteration_limit"


def test_auto_retry_matches_exact_hessian_solve():
    auto = estimate_parameters(LH(), DATA, solver_options=CAP)
    exact = estimate_parameters(LH(), DATA, solver_options={**CAP, "gauss_newton": False})
    assert auto.objective == pytest.approx(exact.objective, rel=1e-7)
    for name in ("k", "KA", "KB"):
        assert auto.parameters[name] == pytest.approx(exact.parameters[name], rel=1e-4)


def test_auto_does_not_retry_a_converged_gauss_newton_solve(caplog):
    """A small-residual fit converges under Gauss-Newton: one solve, no retry."""

    class Small(Experiment):
        def create_model(self, **kw):
            m = dm.Model("decay")
            a = m.continuous("a", lb=0.1, ub=10.0)
            k = m.continuous("k", lb=0.01, ub=5.0)
            ts = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
            resp = {f"y{i}": a * dm.exp(-k * t) for i, t in enumerate(ts)}
            return ExperimentModel(m, {"a": a, "k": k}, {}, resp, {n: 0.05 for n in resp})

    import math

    ts = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    noise = [0.01, -0.02, 0.015, -0.005, 0.0, 0.01]
    data = {f"y{i}": 4.0 * math.exp(-1.2 * t) + e for i, (t, e) in enumerate(zip(ts, noise))}
    with caplog.at_level(logging.INFO, logger="discopt.solver"):
        r = estimate_parameters(Small(), data, solver_options=CAP)
    assert not any(RETRY_LOG in rec.getMessage() for rec in caplog.records)
    assert r.parameters["k"] == pytest.approx(1.2, rel=0.05)
