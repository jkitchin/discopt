"""The Rust convex route reports the optimum of its integers, not a point of the master.

The LP/NLP branch and bound of ``crates/discopt-core/src/bnb/convex_solve.rs`` accepts a
point of its MILP master as the incumbent when that point keeps every nonlinear term to
the check's tolerance, and the search could end with it: inside the gap, so the
certificate held, but standing where the tangents meet. The cell-18 model of
``docs/notebooks/tutorial_solver_pounce.ipynb`` reported ``optimal`` at 3.0000028 with
``x = (0, 1.9985, 2.9993)``; its optimum is exactly 3 at ``x = (0, 2, 3)``. On 30 random
models of the same class (separable convex quadratic, indicator links, a budget) 16
reported a value more than 1e-7 (relative) from the exact optimum, up to 4.2e-6.

The fix solves the NLP with the best point's integers fixed, once, before the answer,
when that choice of integers has had no NLP. These tests compare against optima computed
by enumeration, so they hold for whichever point the solver keeps, as long as it is the
optimum of its integers.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest

pytestmark = pytest.mark.requires_rust_solver


def _indicator_model(targets, costs, budget, upper=5.0):
    n = len(targets)
    m = dm.Model("indicator_quadratic")
    x = m.continuous("x", shape=(n,), lb=0, ub=upper)
    z = m.binary("z", shape=(n,))
    m.minimize(
        dm.sum(lambda i: (x[i] - float(targets[i])) ** 2, over=range(n))
        + dm.sum(lambda i: float(costs[i]) * z[i], over=range(n))
    )
    for i in range(n):
        m.subject_to(x[i] <= upper * z[i], name=f"link_{i}")
    m.subject_to(dm.sum(z) <= budget, name="budget")
    return m


def _exact(targets, costs, budget):
    """Enumerate the binaries; with ``z_i = 1`` the best ``x_i`` is its target."""
    n = len(targets)
    return min(
        sum(costs[i] if s[i] else targets[i] ** 2 for i in range(n))
        for s in itertools.product([0, 1], repeat=n)
        if sum(s) <= budget
    )


def _check(targets, costs, budget):
    r = _indicator_model(targets, costs, budget).solve(deterministic=True)
    assert r.status == "optimal"
    assert str(r.algorithm_route).startswith("rust-convex"), r.algorithm_route
    exact = _exact(targets, costs, budget)
    x, z = r.x["x"], r.x["z"]
    assert np.all(x <= 5.0 * z + 1e-7) and z.sum() <= budget + 1e-7
    assert r.bound <= r.objective + 1e-9
    # The gap is 1e-4; the point is the optimum of its integers, so it is far nearer.
    assert abs(r.objective - exact) <= 1e-8 * max(1.0, abs(exact)), (r.objective, exact, x)
    return r


def test_tutorial_cell_reports_the_exact_optimum():
    r = _check([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 2)
    np.testing.assert_allclose(r.x["x"], [0.0, 2.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(r.x["z"], [0.0, 1.0, 1.0], atol=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_random_indicator_models_report_the_exact_optimum(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 6))
    targets = rng.uniform(0.5, 4.5, n)
    costs = rng.uniform(0.1, 3.0, n)
    _check(targets, costs, int(rng.integers(1, n)))


@pytest.mark.parametrize("time_limit", [0.0, 1e-3, 1e-2, 5e-2])
def test_polish_keeps_to_a_nearly_spent_time_limit(time_limit):
    """The polish solves an NLP, so it runs on the time that is left, and why the search
    stopped is decided before it: a run that ran out of time says ``time_limit``, and only a
    closed gap says ``optimal``. Measured on the tutorial model: 0 and 1e-3 s end before any
    engine with ``time_limit``; 1e-2 s ends in the convex route with ``time_limit`` or, when
    the master's point closes the gap first, ``optimal`` without time to polish; 5e-2 s ends
    at 3 (load-dependent, so each case admits both)."""
    import time

    m = _indicator_model([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 2)
    began = time.perf_counter()
    r = m.solve(time_limit=time_limit, deterministic=True)
    wall = time.perf_counter() - began
    # The slack covers the model's set-up on a loaded machine, not the search.
    assert wall <= time_limit + 5.0, wall
    assert r.status in ("time_limit", "optimal"), (r.status, r.algorithm_route)
    if r.status == "optimal":
        # With no time left the polish is skipped: the point is the master's, inside the gap
        # (measured at 1e-2 s: 3.0000028), and still never below the optimum.
        assert r.bound is not None and r.bound <= r.objective + 1e-9
        assert r.objective - r.bound <= 1e-4 * max(1.0, abs(r.objective))
        assert 3.0 - 1e-9 <= r.objective <= 3.0 + 1e-4, r.objective
    if time_limit == 0.0:
        assert r.status == "time_limit"
