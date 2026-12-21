"""#2752: the convex node bound trusted an evaluator that cancelled catastrophically.

``C (1 - (C w + 1)/(C w + 2))`` with ``C = 2**53`` is ``C/(C w + 2)``, about 1 at
``w = 1``, but evaluates to 2 there (slope -2 against ~-1). The node LP's tangent rows
``4 - 2x <= t + 2z`` and ``4 - 2y <= t + 2z`` with ``x + y = 2`` certified a lower bound
of 2 against the feasible point ``(1 + 2**-52, 1 - 2**-52, 1, 0)`` of objective 1. The
rows the bound reads are now enclosed by interval AD at the linearisation point and
widened by the enclosed value and slope errors.
"""

from __future__ import annotations

import numpy as np
from discopt import Model
from discopt.validation.feasibility import verify_point

C = 2**53


def _model():
    m = Model()
    x = m.continuous("x", lb=0.5, ub=1.5)
    y = m.continuous("y", lb=0.5, ub=1.5)
    t = m.continuous("t", lb=1, ub=3)
    z = m.binary("z")
    m.subject_to(x + y == 2)
    for w in (x, y):
        m.subject_to(C * (1 - (C * w + 1) / (C * w + 2)) <= t + 2 * z)
    m.minimize(t + 3 * z)
    return m


def test_no_valid_bound_above_a_verified_point():
    m = _model()
    p = verify_point(m, np.array([1 + 2.0**-52, 1 - 2.0**-52, 1.0, 0.0]), with_objective=True)
    assert p.ok and p.objective == 1.0
    r = m.solve(threads=1, time_limit=5)
    if r.bound_valid and r.bound is not None:
        assert r.bound <= 1.0 + 1e-9, (r.status, r.bound, r.bound_source)
