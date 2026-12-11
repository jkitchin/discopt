"""The cancellation floor's term scale on a bounded function of a huge argument (#2491).

``verify_point`` allows a row ``CANCELLATION_RTOL * max_j |J_ij x_j|`` of
floating-point noise. On ``c * y * sin(a - b)`` with ``a = 1.4e15`` that product is
about ``1.4e15 * c * y``, although the term is at most ``c * y``: deb8's
``oa_rounding`` point was accepted with residuals of 3e-3 on terms of 0.054.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
from discopt.validation import feasibility as F


def _trig_model():
    m = dm.Model("trig_row")
    a = m.continuous("a", lb=-1e16, ub=1e16)
    b = m.continuous("b", lb=-10, ub=10)
    w = m.continuous("w", lb=-10, ub=10)
    m.subject_to(5.68 * 0.42 * 0.0224 * dm.sin(a - b) - w == 0)
    m.minimize(w)
    return m


def _point(m, a, b, w):
    return np.array([a, b, w], dtype=np.float64)


def test_a_residual_on_a_huge_trig_argument_is_not_noise():
    m = _trig_model()
    a, b = 1.4e15, -0.82
    w = 5.68 * 0.42 * 0.0224 * math.sin(a - b) + 3.3e-3
    vr = F.verify_point(m, _point(m, a, b, w))
    assert not vr.ok, "a 3.3e-3 residual on a 0.053 term was accepted as rounding noise"


def test_the_same_row_at_its_value_still_verifies():
    m = _trig_model()
    a, b = 1.4e15, -0.82
    w = 5.68 * 0.42 * 0.0224 * math.sin(a - b)
    assert F.verify_point(m, _point(m, a, b, w)).ok


def test_polynomial_cancellation_noise_is_still_accepted():
    """``x**2 - z**2 - k <= 0`` at ``x ~ 2.9e8``: terms of 8.4e16 leave a residual
    of a few units of pure rounding (nd_netgen); the floor must still cover it."""
    m = dm.Model("poly_row")
    x = m.continuous("x", lb=0, ub=1e9)
    z = m.continuous("z", lb=0, ub=1e9)
    m.subject_to(38286 * 123.0**2 + x**2 - z**2 <= 0)
    m.minimize(z)
    xv = 289614530.9102251
    zv = math.sqrt(38286 * 123.0**2 + xv**2)
    pt = np.array([xv, zv])
    assert F.verify_point(m, pt).ok
