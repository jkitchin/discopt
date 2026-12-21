"""#2774: the native MILP search must not close a node on a rounded incumbent that
costs more than the node's LP bound.

The LP vertex ``j = 1 - 2^-21`` is integral within ``INT_TOL``; rounding it uses
slack the vertex did not, and raised the objective from the LP bound -0.03125 to 0.
Closing the root on that incumbent certified 0 against a feasible -0.0156252.
The node is now handed back open with a branch hint on the rounded column.
"""

from __future__ import annotations

import pytest
from discopt import Model


def _model():
    m = Model()
    j = m.integer("j", lb=0, ub=2)
    b = m.binary("b")
    y = m.continuous("y", lb=0, ub=1)
    h, r = 2**-15, 2**-7
    m.subject_to(64 * j + 63 * b + y >= 64 - h)
    m.minimize(65536 * j + (64512 + r) * b + (1024 + r) * y - 65536)
    return m


@pytest.mark.parametrize("backend", ["native", None])
def test_rounded_incumbent_does_not_close_the_gap(backend):
    kw = {"milp_backend": backend} if backend else {}
    s = _model().solve(threads=1, time_limit=60, **kw)
    exact = -65537 / 4194304
    # Never a bound above the true minimum, whatever the route.
    assert s.bound <= exact + 1e-9
    if backend == "native":
        assert s.status == "optimal" and s.gap_certified
        assert s.objective == pytest.approx(exact, abs=1e-9)
        assert float(s.x["j"]) == pytest.approx(0.0)
        assert float(s.x["b"]) == pytest.approx(1.0)
