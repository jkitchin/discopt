"""The native kernel's incumbent pricer repairs a near-miss tight point
instead of declining the whole kernel.

A McCormick-tight LP point can miss a model row by a hair more than
``verify_point`` allows: each lifted term carries ``mccormick_tol`` of slack and
the slack composes through rows. Before this change any such miss returned
``"decline"`` and the solve left the kernel for the Python tree. Measured on
MINLPLib ex8_5_2 (with ``DISCOPT_KERNEL_UNI_TANGENT_CUTS=1``): one point missed a
row by 1.112e-6 (allowed 1.0e-6) and a 5.9 s certified kernel solve became a
30 s uncertified Python-tree run. A point that the repair moves far (#1842's
repro: every repair moved 0.59) still declines.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
from discopt.solver import _native_kernel_incumbent_value, _native_kernel_verify_point


def _model():
    m = dm.Model()
    x = m.continuous("x", lb=0.5, ub=4)
    y = m.continuous("y", lb=0.5, ub=4)
    m.subject_to(x * y == 2.0)
    m.minimize(x + 2 * y)
    return m


def _price(m, pt):
    price = _native_kernel_incumbent_value(m, None, 1.0, 0.0, 2)
    p = np.array(pt, dtype=np.float64)
    return price, p, price(p, float(p[0] + 2 * p[1]))


def test_near_miss_is_priced_at_a_verified_repaired_point():
    m = _model()
    price, p, value = _price(m, [1.0 + 3e-6, 2.0])
    assert not _native_kernel_verify_point(m, p)[0]  # the probe point really misses
    assert value != "decline"
    assert price.near_miss_repaired == 1
    rep = price.repaired[p.tobytes()]
    ok, obj = _native_kernel_verify_point(m, rep)
    assert ok
    assert value == obj


def test_far_miss_still_declines():
    m = _model()
    price, p, value = _price(m, [1.5, 2.0])
    assert not _native_kernel_verify_point(m, p)[0]
    assert value == "decline"
    assert price.near_miss_repaired == 0
