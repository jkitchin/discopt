"""#2753: an incumbent repair moved the objective past the bound and kept the certificate.

``max b/32 + 1024 t`` with the rows forcing ``b = 1, t = 0`` (exact optimum
``0.03125``). The second row's binary64 residual makes the repair raise ``t`` by
``5.96e-9``; the objective moves ``6.1e-6`` past the upper bound, inside the crossing
allowance (so the bound is not refuted), and the repair's recheck clamped the crossed
pair to gap 0 and kept ``optimal``. The published pair fails both the absolute
(``1e-6``) and relative (``1e-4``) tests, so the certificate must go; the bound, which
covers the optimum, stays valid.
"""

from __future__ import annotations

from discopt import Model
from discopt.solvers._gap import reported_gap


def _model():
    m = Model()
    b = m.binary("b")
    t = m.continuous("t", lb=0, ub=1)
    k = 2**25
    m.subject_to(2**22 * (1 - b) + t + t**2 <= 0)
    m.subject_to(2 * (k * b + 0.2 * b**2 - (k + 0.03125) * b) - t <= 0.3375)
    m.maximize(b / 32 + 1024 * t)
    return m


def test_certified_pair_closes_at_the_default_tolerances():
    r = _model().solve()
    assert r.objective is not None
    if r.gap_certified:
        assert r.status == "optimal"
        assert abs(r.objective - r.bound) <= 1e-6 or reported_gap(r.objective, r.bound) <= 1e-4
    if r.bound_valid:
        assert r.bound >= 0.03125 - 1e-9
