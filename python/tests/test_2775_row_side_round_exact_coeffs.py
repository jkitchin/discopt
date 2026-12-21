"""#2775: integral-row side rounding needs exactly integral coefficients.

``(1 + 2^-30) z + b <= (1 + 2^-30) 8192 + 0.5`` was treated as an integral row
(coefficient within HiGHS's 1e-9 of 1) and its upper side rounded to 8192, which
excluded the optimum ``z = 8192`` (activity ``8192 + 2^-17``). The lazy route then
certified 0.5 against the true minimum 0.
"""

from __future__ import annotations

import pytest
from discopt import Model


def test_near_integral_coefficient_keeps_the_optimum():
    n = 8192
    a = 1.0 + 2.0**-30
    m = Model()
    z = m.integer("z", lb=0, ub=n)
    b = m.binary("b")
    m.subject_to(a * z + b <= a * n + 0.5)
    m.minimize(n - z - 0.5 * b)
    r = m.solve(threads=1, time_limit=60, lazy_constraints=lambda *args: [])
    assert r.algorithm_route.startswith("native-milp-lazy"), r.algorithm_route
    assert r.bound <= 1e-9
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.0, abs=1e-9)
    assert float(r.x["z"]) == pytest.approx(8192.0)
    assert float(r.x["b"]) == pytest.approx(0.0)
