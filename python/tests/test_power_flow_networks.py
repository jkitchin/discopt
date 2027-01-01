"""Power flow in polar coordinates and with switched lines, by semidefinite relaxations of the Rust
solver (performance-plan section 312)."""

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.requires_rust_solver

LINES = [(0, 1, 0.02, 0.1), (0, 2, 0.05, 0.2), (1, 2, 0.04, 0.15)]


def _network(switched: bool, demand: float) -> dm.Model:
    """Three nodes, a cheap generator at the first and a dear one at the second."""
    m = dm.Model("network")
    v = m.continuous("v", shape=(3,), lb=0.94, ub=1.06)
    t = m.continuous("t", shape=(3,), lb=-3.0, ub=3.0)
    p = m.continuous("p", shape=(2,), lb=0.0, ub=3.0)
    q = m.continuous("q", shape=(2,), lb=-1.5, ub=1.5)
    z = m.binary("z", shape=(3,)) if switched else None
    m.subject_to(t[0] == 0.0)
    real, other = [0.0] * 3, [0.0] * 3
    for k, (i, j, r, x) in enumerate(LINES):
        g, b = r / (r * r + x * x), -x / (r * r + x * x)
        m.subject_to(t[i] - t[j] <= 0.4)
        m.subject_to(t[i] - t[j] >= -0.4)
        for a, c in ((i, j), (j, i)):
            both = v[a] * v[c]
            cos, sin = both * dm.cos(t[a] - t[c]), both * dm.sin(t[a] - t[c])
            flow = m.continuous(f"p{a}{c}", lb=-1.0, ub=1.0)
            turn = m.continuous(f"q{a}{c}", lb=-1.0, ub=1.0)
            on = z[k] if switched else 1.0
            m.subject_to(flow == on * (g * v[a] ** 2 - g * cos - b * sin))
            m.subject_to(turn == on * (-b * v[a] ** 2 + b * cos - g * sin))
            real[a] = real[a] + flow
            other[a] = other[a] + turn
    for k in range(3):
        made = (p[k], q[k]) if k < 2 else (-demand, -0.3 * demand)
        m.subject_to(real[k] == made[0])
        m.subject_to(other[k] == made[1])
    m.minimize(10.0 * p[0] + 5.0 * p[0] ** 2 + 30.0 * p[1])
    return m


@pytest.mark.parametrize("switched", [False, True])
def test_a_network_is_proved_at_or_near_the_root(switched):
    result = _network(switched, 1.2).solve(time_limit=60)
    assert result.status == "optimal" and result.gap_certified
    assert result.bound <= result.objective + 1e-6
    # The search alone takes 1001 nodes for the first and 1657 for the second.
    assert result.node_count <= 40
    assert result.objective == pytest.approx(20.142574, rel=1e-4)  # as the search has it
    assert result.root_bound <= result.objective + 1e-6 and result.root_time >= 0.0


def test_a_load_beyond_the_lines_has_no_point():
    result = _network(True, 2.5).solve(time_limit=60)
    assert result.status == "infeasible"
