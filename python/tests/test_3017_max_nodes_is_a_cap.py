"""#3017: ``max_nodes`` holds for all searches of one solve together.

The Rust solver tries a nonconvex integer model as it is and as a MILP and goes on with the better
one. Each of the three searches had the whole of ``max_nodes``, so a solve took three times the
nodes it was allowed.
"""

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.requires_rust_solver


def _lattice(side: int = 3) -> dm.Model:
    """Which sites of a periodic lattice to occupy: no occupied site has two occupied neighbours,
    and the gain of a square of four sites is a bump in their number."""
    m = dm.Model("lattice")
    n = side * side
    x = m.binary("x", shape=(n,))

    def at(i, j):
        return x[(i % side) * side + j % side]

    sites = [(i, j) for i in range(side) for j in range(side)]
    for i, j in sites:
        near = at(i + 1, j) + at(i - 1, j) + at(i, j + 1) + at(i, j - 1)
        m.subject_to(at(i, j) * near <= 1)
    square = [at(i, j) + at(i, j + 1) + at(i + 1, j) + at(i + 1, j + 1) for i, j in sites]
    m.maximize(dm.sum([1 / dm.cosh(1.97 * s - 3.29) for s in square]))
    return m


@pytest.mark.parametrize("most", [1, 5, 10, 40])
def test_a_solve_takes_no_more_nodes_than_it_may(most):
    r = _lattice().solve(max_nodes=most, deterministic=True)
    assert r.algorithm_route.startswith("rust-spatial")
    assert 0 < r.node_count <= most
    assert r.status in ("node_limit", "optimal")
    if most <= 10:
        assert r.status == "node_limit"  # else the limit was not met and nothing is tested
        assert r.termination == "node_limit"
    assert r.bound is None or r.objective is None or r.bound >= r.objective - 1e-6
