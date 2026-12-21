"""A spent time budget given to a HiGHS entry point is a time limit, not an error.

CI on PR #2743 ("Python without JAX", 4stufen at ``time_limit=10``) raised
``RuntimeError: HiGHS rejected option time_limit=-0.000177...``: a caller's remainder
reached HiGHS a hair below zero, and HiGHS rejects a negative ``time_limit`` with
kError. Both HiGHS entry points now return a time-limit outcome for a non-positive
limit without building a HiGHS instance, so no solve starts after the deadline. The
negative cases fail on the old code.
"""

import numpy as np
import pytest

highspy = pytest.importorskip("highspy")

from discopt.solvers import SolveStatus  # noqa: E402
from discopt.solvers.lp_milp_highs import StdForm  # noqa: E402
from discopt.solvers.lp_std_engine import HighsEngine  # noqa: E402
from discopt.solvers.milp_highs import solve_milp  # noqa: E402


def _count_highs(monkeypatch):
    """Record every ``highspy.Highs()`` built; the instance itself still works."""
    built = []
    real = highspy.Highs

    def spy(*a, **k):
        built.append(1)
        return real(*a, **k)

    monkeypatch.setattr(highspy, "Highs", spy)
    return built


@pytest.fixture
def no_highs(monkeypatch):
    built = _count_highs(monkeypatch)
    yield
    assert built == [], "a HiGHS instance was built for a spent budget"


@pytest.mark.smoke
@pytest.mark.parametrize("tl", [-1.8e-4, -1.0, 0.0])
def test_milp_with_a_negative_limit_reports_time_limit(tl, no_highs):
    c = np.array([-1.0, -1.0])
    res = solve_milp(
        c,
        np.array([[1.0, 2.0]]),
        np.array([4.0]),
        None,
        None,
        [(0, 3), (0, 3)],
        np.array([1, 0]),
        time_limit=tl,
    )
    assert res.status == SolveStatus.TIME_LIMIT


@pytest.mark.smoke
@pytest.mark.parametrize("tl", [-1.8e-4, -1.0, 0.0])
def test_lp_engine_with_a_negative_limit_reports_time_limit(tl, monkeypatch):
    # min -x0 - x1  s.t.  x0 + 2 x1 + s = 4,  0 <= x <= 3, s >= 0
    sf = StdForm.from_arrays(
        [-1.0, -1.0, 0.0], [[1.0, 2.0, 1.0]], [4.0], [0.0, 0.0, 0.0], [3.0, 3.0, 1e20]
    )
    built = _count_highs(monkeypatch)
    raw = HighsEngine().solve(sf, time_limit=tl, presolve=None, tight_tolerances=True)
    assert raw.status == "time_limit"
    assert built == [], "a HiGHS instance was built for a spent budget"
    # With time left, the same LP solves: the clamp only touches a spent budget.
    ok = HighsEngine().solve(sf, time_limit=10.0, presolve=None, tight_tolerances=True)
    assert ok.status == "optimal"
