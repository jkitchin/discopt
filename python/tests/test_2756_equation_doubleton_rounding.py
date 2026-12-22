"""#2756 with the second row an equation: doubleton rounding must not cut the optimum.

Eliminating ``s = (9 t - 3.5) / 11`` cancels ``t``'s coefficient in the second row to
``2**-16`` plus a rounding of ``2**-34``. Presolve kept the row an equation, which bounds
``t <= 0.9999962``, and the native engine certified 0. ``(s, t, z) = (0.5, 1, 0)`` is
exactly feasible with objective 1.
"""

from __future__ import annotations

import pytest
from discopt import Model
from discopt.validation.feasibility import verify_point

E = 2.0**-16


@pytest.mark.parametrize("sense", ["==", "<="])
def test_native_keeps_the_optimum(sense):
    m = Model("doubleton")
    s = m.continuous("s", lb=-1, ub=1)
    t = m.integer("t", lb=0, ub=2)
    z = m.continuous("z", lb=0, ub=1)
    m.subject_to(11 * s - 9 * t == -3.5)
    lhs = 583000 * s - (477000 - E) * t + z
    m.subject_to(lhs == -185500 + E if sense == "==" else lhs <= -185500 + E)
    m.maximize(t)
    assert verify_point(m, [0.5, 1.0, 0.0]).ok
    r = m.solve(threads=1, milp_backend="native", time_limit=20)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(1.0, abs=1e-6)
    assert r.bound >= 1.0 - 1e-6
