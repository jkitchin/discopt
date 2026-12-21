"""#2726: the convex kernel's dominated-column reduction must give an integer
column an integral cap.

``b <= 2*z`` with ``z`` integer in ``[0, inf)`` and a positive minimized cost on
``z`` gives the reduction ``U = max(b/2) = 0.5``. Capping ``z`` at 0.5 lets FBBT
floor it to 0, which forces ``b = 0`` and certified 4 for a maximum of 5.
"""

import pytest
from discopt import Model


def _model():
    m = Model()
    b = m.binary("b")
    z = m.integer("z", lb=0, ub=float("inf"))
    t = m.continuous("t", lb=1, ub=2)
    m.subject_to(b <= 2 * z)
    m.subject_to(t**2 <= 3)
    m.maximize(5 + 2 * b - z - t)
    return m


@pytest.mark.smoke
def test_convex_kernel_keeps_integer_value_needed_by_the_rows(monkeypatch):
    # Pin the convex kernel: with the #1059 route off it takes this model.
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = _model().solve(threads=1, time_limit=30, abs_gap_tolerance=1e-6)
    assert r.status == "optimal"
    assert "convex-kernel" in (r.algorithm_route or "")
    assert r.objective == pytest.approx(5.0, abs=1e-6)
    # A valid upper bound on a maximization is never below the true maximum.
    assert r.bound >= 5.0 - 1e-6
