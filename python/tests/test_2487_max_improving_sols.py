"""#2487 -- HiGHS's ``mip_max_improving_sols`` on the in-house MILP driver.

``solve_milp(max_improving_sols=k)`` stops the HiGHS-design search once it holds ``k``
strictly improving solutions (the one it starts from included) and reports a budget
stop with the last of them. The LP/NLP-BB master-point phase (#2432) uses ``k = 1`` to
ask for the first integral point of a master instead of re-running the master under a
doubled node budget. ``0`` (the default) is no limit and must leave the solve exactly
as it was.
"""

import numpy as np
import pytest
from discopt.solvers import SolveStatus
from discopt.solvers.milp_simplex import solve_milp


def _knapsack(seed: int) -> dict:
    """A 5-row, 40-binary multi-knapsack whose search adopts several incumbents."""
    rng = np.random.default_rng(seed)
    n, m = 40, 5
    w = rng.integers(5, 40, (m, n)).astype(float)
    v = rng.integers(5, 60, n).astype(float)
    return dict(
        c=-v,
        A_ub=w,
        b_ub=w.sum(axis=1) * 0.35,
        bounds=[(0.0, 1.0)] * n,
        integrality=np.ones(n),
        time_limit=60.0,
    )


@pytest.mark.smoke
@pytest.mark.parametrize("seed", [3, 4])
def test_first_improving_solution_stops_the_search(seed):
    kw = _knapsack(seed)
    full = solve_milp(**kw)
    first = solve_milp(**kw, max_improving_sols=1)
    assert full.status == SolveStatus.OPTIMAL
    # A stop on the solution limit is a budget stop: a point, no certificate.
    assert first.status == SolveStatus.ITERATION_LIMIT
    assert first.x is not None and first.objective is not None
    x = np.asarray(first.x)
    assert np.all(np.abs(x - np.round(x)) <= 1e-6)
    assert np.all(kw["A_ub"] @ x <= kw["b_ub"] + 1e-6)
    assert first.objective >= full.objective - 1e-9
    assert first.node_count < full.node_count


@pytest.mark.smoke
def test_zero_is_no_limit_and_negative_is_refused():
    kw = _knapsack(4)
    default = solve_milp(**kw)
    explicit = solve_milp(**kw, max_improving_sols=0)
    assert default.status == explicit.status == SolveStatus.OPTIMAL
    assert default.node_count == explicit.node_count
    assert default.objective == explicit.objective
    with pytest.raises(ValueError, match="max_improving_sols"):
        solve_milp(**kw, max_improving_sols=-1)
