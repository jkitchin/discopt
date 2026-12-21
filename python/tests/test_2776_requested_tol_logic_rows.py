"""#2776: the requested ``constr_viol_tol`` check judges active indicator rows.

``_withhold_requested_feasibility_certificate`` (#2584) judged only the base rows,
so an incumbent whose active ``if_then`` row ``z <= 1`` is violated by 2.98e-8 was
certified against a requested 1e-9 with a measured excess of 0.0.
"""

from __future__ import annotations

import pytest
from discopt import Model

pytestmark = pytest.mark.requires_pounce


def test_active_indicator_row_held_to_requested_tolerance():
    m = Model()
    b = m.binary("b")
    z = m.continuous("z", lb=0, ub=2)
    t = m.continuous("t", lb=0, ub=1)
    m.subject_to(t**2 <= b)
    m.subject_to(2**25 * (1 - z) + b <= 0)
    m.if_then(b, [z <= 1])
    m.maximize(1 / 16 - b / 65536 + t)
    s = m.solve(
        threads=1,
        time_limit=30,
        gap_tolerance=1e-4,
        abs_gap_tolerance=1e-6,
        pounce_options={"constr_viol_tol": 1e-9},
    )
    excess = s.solver_stats.get("certificate/requested_feasibility_excess")
    assert excess is not None
    zb = float(s.x["z"])
    bb = float(s.x["b"])
    if bb > 0.5 and zb - 1.0 > 1e-9:
        # The point the issue reports: the active row is violated past the request.
        assert excess > 1e-9
        assert s.status != "optimal" and not s.gap_certified
    elif s.gap_certified:
        assert excess <= 1e-9
