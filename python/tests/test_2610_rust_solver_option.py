"""``Model.solve(solver="rust")``: the whole model solved by crates/discopt-solver (#2610).

The extension holds that solver only when built with ``--features solver``; without it the
option must say so, and the other tests are skipped.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _rust

built = pytest.mark.skipif(
    not hasattr(_rust, "solve_model_py"), reason="built without --features solver"
)


def _nonconvex():
    m = dm.Model("nonconvex")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=4.0)
    n = m.integer("n", lb=0, ub=3)
    m.subject_to(x[0] * x[1] >= 2.0 + n)
    m.minimize(x[0] + 2.0 * x[1] - 0.5 * n)
    return m


@pytest.mark.skipif(hasattr(_rust, "solve_model_py"), reason="built with the solver")
def test_without_the_feature_the_option_says_how_to_get_it():
    with pytest.raises(ImportError, match="--features solver"):
        _nonconvex().solve(solver="rust")


@built
def test_agrees_with_the_default_solver():
    ours = _nonconvex().solve(solver="rust", time_limit=60)
    other = _nonconvex().solve(time_limit=60)
    assert ours.status == other.status == "optimal"
    assert ours.gap_certified
    assert ours.algorithm_route.startswith("rust:")
    assert ours.objective == pytest.approx(other.objective, rel=2e-4)
    assert ours.bound <= ours.objective
    assert np.shape(ours.x["x"]) == (2,)


@built
def test_a_linear_and_an_infeasible_model():
    m = dm.Model("knapsack")
    x = m.binary("x", shape=(4,))
    m.subject_to(3 * x[0] + 4 * x[1] + 5 * x[2] + 6 * x[3] <= 10)
    m.maximize(4 * x[0] + 5 * x[1] + 6 * x[2] + 8 * x[3])
    r = m.solve(solver="rust")
    assert (r.status, r.objective) == ("optimal", pytest.approx(13.0))

    m = dm.Model("empty")
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.subject_to(y * y >= 2.0)
    m.minimize(y)
    r = m.solve(solver="rust")
    assert r.status == "infeasible" and r.x is None


@built
def test_a_disjunction_is_lowered():
    m = dm.Model("either")
    x = m.continuous("x", lb=0.0, ub=10.0)
    m.either_or([[x <= 1.0], [x >= 6.0]])
    m.minimize((x - 4.5) ** 2)
    r = m.solve(solver="rust")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(2.25, abs=1e-3)


@built
def test_callbacks_are_refused():
    with pytest.raises(ValueError, match="solver='rust'"):
        _nonconvex().solve(solver="rust", node_callback=lambda *a: None)
