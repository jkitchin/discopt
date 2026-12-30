"""Models of MINLPLib that 0.18.0 proved and the first builds of the Rust search did not.

Each has a node limit about twice what it takes, and no clock decides. Causes and panels:
``docs/dev/performance-plan.md`` section 300.
"""

from pathlib import Path

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.requires_rust_solver

DATA = Path(__file__).parent / "data" / "proofs_0180"


@pytest.mark.parametrize(
    ("name", "optimum", "nodes"),
    [
        # The sweeps of the root tightening ended after four, each better than the last.
        ("ex7_2_1", 1227.226075, 40),
        # The gap of a function of a sum was shared evenly, also with a column of no width.
        ("ex6_2_6", 0.0, 8000),
    ],
)
def test_a_proof_within_its_nodes(name, optimum, nodes):
    m = dm.from_nl(str(DATA / f"{name}.nl"))
    r = m.solve(max_nodes=nodes, deterministic=True, time_limit=120)
    assert (r.status, r.gap_certified) == ("optimal", True), (r.status, r.bound, r.node_count)
    assert r.objective == pytest.approx(optimum, rel=2e-4, abs=5e-6)
    assert r.bound <= optimum + 1e-6 * abs(optimum)


def test_a_row_that_no_integer_point_keeps():
    """``sum (100 x^2 - 98 x) - 4 (x0 x1 + x2 x3 + ..) <= -1``: each pair is -49 at (0.5, 0.5)
    and never negative on integers. The entry for convex models searched all corners."""
    m = dm.Model("ball")
    x = m.integer("x", shape=(30,), lb=-100, ub=100)
    squares = sum(100 * x[i] ** 2 - 98 * x[i] for i in range(30))
    m.subject_to(squares - sum(4 * x[i] * x[i + 1] for i in range(0, 30, 2)) <= -1)
    m.minimize(dm.sum(x))
    r = m.solve(max_nodes=50, deterministic=True, time_limit=60)
    assert (r.status, r.node_count) == ("infeasible", 0)


def test_a_polynomial_without_bounds():
    """``y <= z`` alone bounds ``y``, so the LP needs a row for ``z^3 - 4 z^2`` as a whole. With
    it the first LP proves the optimum, without it five nodes do."""
    m = dm.Model("poly3")
    z = m.continuous("z", lb=0)
    y = m.continuous("y", lb=0)
    m.subject_to(y <= z)
    m.minimize(z**3 - 4 * z**2 - y)
    r = m.solve(max_nodes=1, deterministic=True, time_limit=60)
    at = (4 + 19**0.5) / 3
    optimum = at**3 - 4 * at**2 - at
    assert (r.status, r.gap_certified) == ("optimal", True), (r.status, r.bound)
    assert r.objective == pytest.approx(optimum, rel=2e-4)
    assert r.bound <= optimum + 1e-6 * abs(optimum)
