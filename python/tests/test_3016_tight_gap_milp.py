"""#3016: a MILP proved at a tight gap keeps its certificate when its point is moved onto its rows.

A binary that is ``1 - 1e-9`` in the engine's linear program counts as 1, and the continuous
variables stay where ``r <= 50 (1 - sig)`` left them: 5e-8 off the row, which passes the check
and earns 1.2e-5 of the objective here. ``Model.solve`` moves the point onto its rows, and at a
gap of 1e-9 the certificate was withdrawn. The crate now asks for the point with the binaries
at whole numbers.
"""

import discopt.modeling as dm
import numpy as np
import pytest

pytestmark = pytest.mark.requires_rust_solver

_ARCS = [(0, 1, 2), (1, 2, 2), (2, 3, 2), (4, 5, 5), (5, 6, 5), (6, 7, 5), (0, 4, 1)]
_ARCS += [(4, 0, 1), (1, 5, 1), (5, 1, 1), (2, 6, 1), (6, 2, 1), (3, 7, 1), (7, 3, 1)]
_TOLLED = [0, 1, 2]
_GROUPS = [(0, 3, 600.0), (4, 2, 400.0), (1, 7, 300.0)]


def _tolls(big_m: float = 50.0) -> dm.Model:
    """Tolls on three arcs for three groups of travellers, whose shortest paths are written by
    their optimality conditions. The best revenue is 9900."""
    m = dm.Model("tolls")
    toll = m.continuous("T", shape=(3,), lb=0, ub=20.0)
    n = len(_ARCS)
    revenue = 0
    for k, (start, end, demand) in enumerate(_GROUPS):
        x = m.continuous(f"x{k}", shape=(n,), lb=0, ub=demand)
        u = m.continuous(f"u{k}", shape=(8,), lb=0, ub=1000.0)
        used = m.binary(f"sig{k}", shape=(n,))
        m.subject_to(u[start] == 0)
        for v in range(8):
            out = dm.sum([x[a] for a in range(n) if _ARCS[a][0] == v])
            into = dm.sum([x[a] for a in range(n) if _ARCS[a][1] == v])
            m.subject_to(out - into == (demand if v == start else -demand if v == end else 0.0))
        for a, (i, j, cost) in enumerate(_ARCS):
            price = cost + toll[_TOLLED.index(a)] if a in _TOLLED else float(cost)
            slack = price - u[j] + u[i]
            m.subject_to(slack >= 0)
            m.subject_to(slack <= big_m * (1 - used[a]))
            m.subject_to(x[a] <= demand * used[a])
        revenue = revenue + demand * u[end] - dm.sum([c * x[a] for a, (*_, c) in enumerate(_ARCS)])
    m.maximize(revenue)
    return m


@pytest.mark.parametrize("gap", [1e-4, 1e-9, 1e-10])
def test_a_tight_gap_is_no_worse_than_the_default(gap):
    r = _tolls().solve(gap_tolerance=gap)
    assert r.algorithm_route.startswith("rust-linear")
    assert (r.solver_stats or {})["rust/status"] == "optimal"
    assert r.status == "optimal" and r.gap_certified
    assert r.bound >= 9900.0 - 1e-6
    assert abs(r.objective - 9900.0) <= max(1e-6, 1.001 * gap * 9900.0)
    assert abs(r.bound - r.objective) <= max(1e-6, gap * 9900.0)


def test_the_reported_point_keeps_its_rows():
    m = _tolls()
    r = m.solve(gap_tolerance=1e-9)
    assert r.objective == pytest.approx(9900.0, abs=1e-6)
    used = 0
    for k, (*_, demand) in enumerate(_GROUPS):
        x, sig = np.asarray(r.x[f"x{k}"]), np.asarray(r.x[f"sig{k}"])
        assert np.all(sig == np.round(sig))
        assert np.all(x <= demand * sig + 1e-9)
        used += int(np.count_nonzero(sig))
    assert used > 0
