"""#2726: a dominated-column reduction must give an integer column an integral cap.

Found in the Python convex kernel, which the Rust crate replaced; the model stays as a
regression probe for whichever route takes it on the default path.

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
@pytest.mark.parametrize("route", ["1", "0"])
def test_the_default_path_keeps_integer_value_needed_by_the_rows(route, monkeypatch):
    # With the #1059 route on and off: off was the convex kernel's case.
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", route)
    r = _model().solve(threads=1, time_limit=30, abs_gap_tolerance=1e-6)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(5.0, abs=1e-6)
    # A valid upper bound on a maximization is never below the true maximum.
    assert r.bound >= 5.0 - 1e-6
