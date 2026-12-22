"""A HiGHS "optimal" point holding NaN is an error, not a point.

HiGHS 1.16.1 answered kOptimal with ``x3 = NaN`` and a NaN objective on a nonconvex
pump projection. ``solve_milp_point`` passed it on, the pump fixed a binary at NaN,
and ``Model.solve`` raised ``ValueError: variable 'x3': lb: contains NaN``.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt import Model
from discopt.solvers import SolveStatus

pytestmark = pytest.mark.requires_highs

_MILP = dict(
    c=np.array([-1.0, -1.0]),
    A_ub=np.array([[2.0, 2.0]]),
    b_ub=np.array([3.0]),
    bounds=[(0.0, 1.0), (0.0, 1.0)],
    integrality=np.array([1, 1]),
)


@pytest.fixture
def nan_solutions(monkeypatch):
    """HiGHS reads back NaN for the first ``n`` solutions; returns the counters."""
    import highspy

    state = {"left": 0, "served": 0}
    real = highspy.Highs.getSolution

    class _Nan:
        def __init__(self, sol):
            self.col_value = [float("nan")] * len(sol.col_value)

    def fake(self):
        sol = real(self)
        if state["left"] <= 0:
            return sol
        state["left"] -= 1
        state["served"] += 1
        return _Nan(sol)

    monkeypatch.setattr(highspy.Highs, "getSolution", fake)
    return state


def test_point_entry_answers_error(nan_solutions):
    from discopt.solvers.milp_highs import solve_milp_point

    ok = solve_milp_point(**_MILP)
    assert ok.status == SolveStatus.OPTIMAL and ok.objective == pytest.approx(-1.0)
    nan_solutions["left"] = 1
    bad = solve_milp_point(**_MILP)
    assert nan_solutions["served"] == 1
    assert bad.status == SolveStatus.ERROR
    assert bad.x is None and bad.objective is None and bad.bound is None
    assert bad.callback_stats["highs_nonfinite_point"] == 2


def test_master_recovers_without_a_bound(nan_solutions):
    from discopt.solvers.milp_highs import solve_milp

    nan_solutions["left"] = 1
    r = solve_milp(**_MILP)
    assert nan_solutions["served"] == 1
    assert r.objective == pytest.approx(-1.0) and np.all(np.isfinite(r.x))
    assert r.bound is None and r.status != SolveStatus.OPTIMAL


def test_lazy_master_never_offers_a_nan_point(nan_solutions):
    from discopt.solvers.milp_highs import solve_milp_with_lazy_cuts

    offered = []

    def separate(x):
        offered.append(np.array(x))
        return []

    nan_solutions["left"] = 1
    r = solve_milp_with_lazy_cuts(**_MILP, lazy_callback=separate)
    assert nan_solutions["served"] == 1
    assert all(np.all(np.isfinite(x)) for x in offered)
    assert r.status == SolveStatus.ERROR and r.bound is None


@pytest.mark.requires_pounce
def test_model_with_nan_projection_solves():
    m = Model()
    x0, x2, x3 = m.binary("x0"), m.binary("x2"), m.binary("x3")
    x1 = m.integer("x1", lb=0, ub=8192)
    x4 = m.integer("x4", lb=0, ub=3)
    z = m.continuous("z", lb=0, ub=1)
    w = m.continuous("w", lb=0, ub=1)
    m.subject_to(2.0000000001164153 * x1 + 3 * x2 - 2 * x3 + 4 * x4 == 16388.000000953325)
    m.subject_to(
        393216.0 * x0 + 65536.0 * x1 + 393216.0000076294 * x2 - 65535.999992370605 * x4
        == 536870912.0000229
    )
    m.subject_to(z * w <= 0.25)
    m.minimize(-2 * x1 + z)
    r = m.solve(time_limit=60)
    assert r.objective == pytest.approx(-16378.0, abs=1e-6)
    assert r.bound <= -16378.0 + 1e-6
