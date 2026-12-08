"""#2470: the elastic restoration NLP serves the sparse derivative protocol.

``_ElasticFeasibilityEvaluator`` built a dense ``(n+k)^2`` Hessian and a dense
``rows x (n+k)`` Jacobian on every call. On ``squfl030-100persp`` the restoration
NLP reached 9.5 GB and ran 287 s against a 30 s limit (its wall check is per
iteration; one iteration outlived the limit), where the problem's own NLPs run in
0.8 GB. When the wrapped evaluator has the sparse protocol the elastic one now
serves it too; the triplets must assemble to exactly the dense values.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.smoke


def _model(n: int = 3):
    import discopt.modeling as dm

    m = dm.Model("elastic_sparse")
    xs = [m.continuous(f"x{i}", lb=-2.0, ub=2.0) for i in range(n)]
    m.subject_to(sum(x * x for x in xs) <= 1.0)
    m.subject_to(xs[0] + 2 * xs[1] >= 0.5)
    m.subject_to(dm.exp(xs[0]) - xs[1] == 0.25)
    for i in range(n - 1):
        m.subject_to(xs[i] - xs[i + 1] <= 0.3)
    m.minimize(sum(xs))
    return m


def _elastic(norm: str, n: int = 3):
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solvers.oa import _ElasticFeasibilityEvaluator

    ev = make_evaluator(_model(n))
    assert ev.has_sparse_structure(), "the probe needs a sparse wrapped evaluator"
    return _ElasticFeasibilityEvaluator(ev, np.full(n, -2.0), np.full(n, 2.0), norm)


@pytest.mark.parametrize("norm", ["L1", "L2", "L_infinity"])
def test_sparse_triplets_match_the_dense_derivatives(norm):
    el = _elastic(norm)
    assert el.has_sparse_structure()
    rng = np.random.default_rng(2470)
    checks = 0
    for _ in range(3):
        z = el.start_point(rng.uniform(-1.5, 1.5, 3))
        rows, cols = el.jacobian_structure()
        jac = np.zeros((el.n_constraints, el.n_variables))
        np.add.at(jac, (rows, cols), el.evaluate_jacobian_values(z))
        np.testing.assert_allclose(jac, el.evaluate_jacobian(z), atol=1e-12)
        lam = rng.normal(size=el.n_constraints)
        sigma = float(rng.uniform(0.5, 2.0))
        hr, hc = el.hessian_structure()
        assert np.all(hr >= hc), "the Hessian structure must be the lower triangle"
        hess = np.zeros((el.n_variables, el.n_variables))
        np.add.at(hess, (hr, hc), el.evaluate_hessian_values(z, sigma, lam))
        dense = el.evaluate_lagrangian_hessian(z, sigma, lam)
        np.testing.assert_allclose(hess, np.tril(dense), atol=1e-12)
        checks += 2
    assert checks == 6


def test_sparse_structure_does_not_grow_with_the_square():
    el = _elastic("L1", n=200)
    n, m = el.n_variables, el.n_constraints
    assert len(el.jacobian_structure()[0]) < 0.05 * n * m
    assert len(el.hessian_structure()[0]) < 0.05 * n * n


def test_restoration_solves_through_the_sparse_path():
    from discopt.solvers.oa import (
        _RESTORATION_OUTCOMES,
        _constraint_violation_merit,
        _solve_elastic_restoration,
    )

    el = _elastic("L1")
    x0 = np.array([1.5, -1.5, 1.5])
    start = _constraint_violation_merit(el._eval, x0, "L1")
    assert start > 0.5, "the probe must start infeasible"
    before = sum(_RESTORATION_OUTCOMES.values())
    x = _solve_elastic_restoration(el._eval, np.full(3, -2.0), np.full(3, 2.0), x0, "L1", 10.0)
    assert sum(_RESTORATION_OUTCOMES.values()) == before + 1
    assert x is not None and x.shape == (3,)
    # The model is feasible (x = (0, 0.75, 0.45)), so restoration reaches it.
    assert _constraint_violation_merit(el._eval, x, "L1") < 1e-6
