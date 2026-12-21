"""Native MILP presolve rounding that certified a false bound (#2754-#2756, #2758).

* #2754: ``65536 t - u <= 65535`` with ``t >= -2**e``: the minimum activity
  ``-2**(e+16) - 1`` loses its unit in binary64, propagation read ``t <= 65535/65536``
  with a zero residual and floored the optimum ``t = 1`` away. The activity sums now
  carry a round-off bound and implied bounds are widened outward before rounding.
* #2756: substituting ``s`` out of ``11 s - 9 t = -3.5`` left a coefficient one ulp
  off, ``(e + 2**-34) t + z <= e``, and presolve cut ``t = 1``. The substitution now
  relaxes each rewritten row by the exact rounding it introduced.
* #2755: equality probing took ``h b + h y + h z = h`` (``h = 2**-16``) as forcing
  on an absolute ``1e-9`` test that its ``h**2`` residual passed, pinned
  ``y + z = 1 + h`` at ``b = 0`` and cut the optimum 0. The test now accepts only the
  sums' own round-off.
* #2758: a dominated-pair raise ``w = 1 - 2**-19`` of a binary was rounded up to 1
  with a ``1e-6`` slack, fixing the column at a value the row forbids. The raise is
  now floored with no slack and accepted only when every row is proven to hold.

Each solve must return the exact optimum with an equal certified bound.
"""

from __future__ import annotations

import pytest
from discopt import Model


def _check(r, want):
    assert r.status == "optimal", r.status
    assert r.objective == pytest.approx(want, abs=1e-9)
    assert r.bound == pytest.approx(want, abs=1e-9)
    assert r.bound_valid and r.gap_certified


@pytest.mark.parametrize("e", [36, 37, 38])
@pytest.mark.parametrize("sense", ["max", "min"])
def test_2754_propagation_keeps_unit_lost_in_activity_sum(e, sense):
    m = Model()
    t = m.integer("t", lb=-(2**e), ub=2)
    u = m.binary("u")
    m.subject_to(65536 * t - u <= 65535)
    if sense == "max":
        m.maximize(t)
        want = 1.0
    else:
        m.minimize(-t)
        want = -1.0
    _check(m.solve(milp_backend="native", threads=1), want)


def test_2756_doubleton_substitution_rounding_keeps_optimum():
    m = Model()
    x = m.binary("x")
    b = m.binary("b")
    t = m.integer("t", lb=0, ub=2)
    s = m.continuous("s", lb=-1, ub=1)
    z = m.continuous("z", lb=0, ub=1)
    e = 2**-16
    m.subject_to(11 * s - 9 * t == -3.5)
    m.subject_to(583000 * s - (477000 - e) * t + z <= -185500 + e)
    m.subject_to(z <= x)
    m.subject_to(z <= b)
    m.subject_to(z >= x + b - 1)
    m.maximize(t)
    _check(m.solve(threads=1, milp_backend="native"), 1.0)


def test_2758_dominated_pair_raise_not_rounded_past_row():
    m = Model()
    j = m.binary("j")
    k = m.binary("k")
    t = m.binary("t")
    z = m.binary("z")
    a = 2**19
    m.subject_to(a * j + a * k + t - z <= a)
    m.maximize(2 * j + k + 3 * t - 4 * z)
    _check(m.solve(threads=1, milp_backend="native"), 3.0)


def test_2755_equality_probing_needs_exact_forcing_row():
    m = Model()
    h = 2**-16
    b = m.binary("b")
    y = m.continuous("y", lb=0, ub=0.5 + h)
    z = m.continuous("z", lb=0, ub=0.5)
    m.subject_to(h * b + h * y + h * z == h)
    m.minimize(65536 * y - 65536 * z + 0.5 * b)
    _check(m.solve(milp_backend="native", threads=1), 0.0)
