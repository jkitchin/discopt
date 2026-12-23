"""Round 13 of randomized testing: the differentiable layers and ``probe_box``.

- ``make_nlp_layer``, ``_make_jax_differentiable_solve`` and the unified
  ``differentiable_solve`` returned ``-f*`` (and its gradient) for a maximize model.
- ``UnifiedDiffResult.gradient`` could never run.
- A solve with no optimum gave a zero gradient, not an error or NaN.
- ``probe_box(incumbent=f*)`` could lose the optimum to round-off.
"""

import discopt.modeling as dm
import numpy as np
import pytest

SENSES = ["minimize", "maximize"]


def _model(sense, kind="nlp"):
    """``f*(p)`` with a known derivative; ``p`` in both the objective and a row."""
    m = dm.Model(f"r13_{kind}_{sense}")
    x = m.continuous("x", lb=0.0, ub=5.0)
    y = (m.integer if kind in ("milp", "miqp") else m.continuous)("y", lb=0, ub=5)
    p = m.parameter("p", value=2.5)
    profit = {
        "lp": 3 * x + 2 * y + 4 * p + 1,  # x = p -> 7p + 1
        "milp": 3 * x + 4 * y + 1,  # y = 2, x = p - 2 -> 3p + 3
        "qp": 3 * p * x - x**2 - y**2,  # x = 1.5p, y = 0 -> 2.25 p^2
        "miqp": 3 * p * x - x**2 - (y - 0.4) ** 2,  # y = 0 -> 2.25 p^2 - 0.16
        "nlp": 2 * p * x - dm.exp(x) - y**2 - y,  # x = log 2p
    }[kind]
    m.subject_to(x + y <= (2 * p if kind in ("qp", "miqp", "nlp") else p))
    if sense == "maximize":
        m.maximize(profit)
    else:
        m.minimize(-profit)
    value, slope = {
        "lp": (18.5, 7.0),
        "milp": (10.5, 3.0),
        "qp": (2.25 * 6.25, 4.5 * 2.5),
        "miqp": (2.25 * 6.25 - 0.16, 4.5 * 2.5),
        "nlp": (5 * np.log(5.0) - 5.0, 2 * np.log(5.0)),
    }[kind]
    sign = 1.0 if sense == "maximize" else -1.0
    return m, p, sign * value, sign * slope


def _infeasible_milp():
    m = dm.Model("r13_infeasible")
    x = m.integer("x", lb=0, ub=3)
    p = m.parameter("p", value=5.0)
    m.minimize(p * x)
    m.subject_to(2 * x >= p + 3)
    return m, p


@pytest.mark.requires_jax
@pytest.mark.parametrize("sense", SENSES)
@pytest.mark.parametrize("kind", ["lp", "qp", "milp", "miqp", "nlp"])
def test_unified_result_objective_and_gradient(kind, sense):
    from discopt._relax.differentiable_solve import differentiable_solve

    m, p, value, slope = _model(sense, kind)
    r = differentiable_solve(m)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(value, abs=1e-4)
    assert r.gradient(p) == pytest.approx(slope, abs=1e-3)
    if kind in ("milp", "miqp"):
        # The relaxation is no worse than the integer optimum, in the model's sense.
        slack = r.relaxation_objective() - r.objective
        assert (slack if sense == "maximize" else -slack) >= -1e-6
        assert abs(slack) < 2.0


@pytest.mark.requires_jax
def test_unified_gradient_vector_parameter_and_refusals():
    from discopt._relax.differentiable_solve import differentiable_solve

    m = dm.Model("r13_vec")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=3.0)
    c = m.parameter("c", value=np.array([1.0, 2.0]))
    m.subject_to(dm.sum(x) <= 2)
    m.maximize(c @ x)
    np.testing.assert_allclose(differentiable_solve(m).gradient(c), [0.0, 2.0], atol=1e-4)

    m, p = _infeasible_milp()
    r = differentiable_solve(m)
    assert r.status == "infeasible"
    with pytest.raises(ValueError, match="needs an optimal solution"):
        r.gradient(p)


@pytest.mark.requires_jax
@pytest.mark.parametrize("sense", SENSES)
def test_jax_layers_report_the_models_sense(sense):
    import jax
    import jax.numpy as jnp
    from discopt._relax.differentiable import _make_jax_differentiable_solve
    from discopt._relax.pounce_layer import make_nlp_layer

    m, p, value, slope = _model(sense)
    at = jnp.array([2.5])
    layer = make_nlp_layer(m, [p])
    for fn in (lambda q: layer(q)[0], _make_jax_differentiable_solve(m)):
        obj, grad = jax.value_and_grad(fn)(at)
        assert float(obj) == pytest.approx(value, abs=1e-5)
        assert float(grad[0]) == pytest.approx(slope, abs=1e-4)
    # d2f*/dp2 = 2/p for f* = 2p log(2p) - 2p.
    curvature = float(jax.hessian(lambda q: layer(q)[0])(at)[0, 0])
    assert curvature == pytest.approx(np.sign(slope) * 2 / 2.5, abs=1e-3)


@pytest.mark.requires_jax
def test_infeasible_integer_model_has_no_gradient():
    import jax
    import jax.numpy as jnp
    from discopt._relax.differentiable import differentiable_solve
    from discopt._relax.pounce_layer import make_milp_objective_layer

    m, p = _infeasible_milp()
    r = differentiable_solve(m)
    assert r.status == "infeasible"
    with pytest.raises(ValueError, match="needs an optimal solution"):
        r.gradient(p)

    layer = make_milp_objective_layer(m, [p])
    obj, grad = jax.value_and_grad(layer)(jnp.array([5.0]))
    assert np.isnan(float(obj)) and np.isnan(float(grad[0]))
    # The same layer at a feasible parameter value: x = 2, f* = 2p.
    obj, grad = jax.value_and_grad(layer)(jnp.array([0.5]))
    assert float(obj) == pytest.approx(1.0, abs=1e-6)
    assert float(grad[0]) == pytest.approx(2.0, abs=1e-6)


@pytest.mark.requires_jax
def test_perturbation_gradient_is_nan_where_a_perturbed_solve_fails():
    from discopt._relax.differentiable import _flatten_params, _perturbation_gradient

    m = dm.Model("r13_edge")
    x = m.continuous("x", lb=0.0, ub=1.0)
    p = m.parameter("p", value=1.0)
    q = m.parameter("q", value=2.0)
    m.subject_to(x >= p)  # feasible only for p <= 1
    m.minimize(q * x**2)
    grad = _perturbation_gradient(m, _flatten_params(m), None, eps=1e-2)
    assert np.isnan(grad[0])
    assert grad[1] == pytest.approx(1.0, abs=1e-4)
    assert (float(p.value), float(q.value)) == (1.0, 2.0)


def _probe_min_a(x, y):
    return -0.3 * y * x - 1.9 / (y + 2.5)


def _probe_min_b(x, y):
    return -1.3 * x * y + 3.1 / (x + 2.5) * y


def _probe_max(x, y):
    return -1.6 / (x + 2.5) * x + 0.6 * y * y


@pytest.mark.parametrize(
    "sense, f, incumbent",
    [
        ("minimize", _probe_min_a, None),
        ("minimize", _probe_min_b, None),
        ("maximize", _probe_max, None),
        # Not the optimum: a cutoff well inside must still tighten nothing it keeps.
        ("minimize", _probe_min_a, -3.0),
    ],
)
def test_probe_box_keeps_points_as_good_as_the_incumbent(sense, f, incumbent):
    from discopt.tightening import probe_box

    m = dm.Model("r13_probe")
    x, y = (m.integer(n, lb=-2, ub=3) for n in "xy")
    (m.maximize if sense == "maximize" else m.minimize)(f(x, y))
    grid = [(a, b) for a in range(-2, 4) for b in range(-2, 4)]
    vals = np.array([f(float(a), float(b)) for a, b in grid])
    if incumbent is None:
        incumbent = float(vals.max() if sense == "maximize" else vals.min())
    good = vals >= incumbent if sense == "maximize" else vals <= incumbent
    kept = np.array(grid, dtype=float)[good]
    assert len(kept)
    box = probe_box(m, incumbent=incumbent)
    assert not box.infeasible
    assert np.all(box.lb <= kept) and np.all(kept <= box.ub)
