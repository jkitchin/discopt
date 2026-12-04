"""#2421: two producer crashes found by building specs at declared bounds.

``build_spatial_kernel_spec`` raised instead of declining on
(a) models with an SOS constraint (water3, waters, watersbp): ``_SOSConstraint``
    has no ``body`` and ``canonicalize`` read it; and
(b) long left-deep sums (autocorr_bern*, sporttournament*, hadamard_6):
    ``scalarize.static_shape`` recursed once per term.
"""

from __future__ import annotations

import sys

import discopt._relax.spatial_producer as sp
import discopt.modeling as dm
from discopt._relax import scalarize


def test_sos_model_is_declined_not_raised():
    m = dm.Model("sos")
    x = [m.continuous(f"x{i}", lb=0, ub=4) for i in range(3)]
    m.sos1(x)
    m.subject_to(x[0] + x[1] + x[2] >= 1)
    m.minimize(x[0] ** 2 + 2 * x[1] * x[2] - x[2])
    assert sp.build_spatial_kernel_spec(m) is None


def _long_chain(n):
    m = dm.Model("chain")
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=-1, ub=1)
    e = x * y
    for k in range(n):
        e = e + (k % 7 + 1) * x * y  # left-deep: depth grows by one per term
    return m, e


def test_static_shape_of_a_deep_chain_does_not_recurse():
    n = 4 * sys.getrecursionlimit()
    _m, e = _long_chain(n)
    assert scalarize.static_shape(e) == ()


def test_producer_on_a_deep_constraint_returns():
    """0.7x the recursion limit: past what ``static_shape`` (two frames per level)
    survived, within what the relaxation's one-frame-per-level walkers do. Those
    walkers still recurse; this pins the frame ``static_shape`` added."""
    m, e = _long_chain(int(0.7 * sys.getrecursionlimit()))
    m.subject_to(e <= 5)  # constraint bodies go through ``scalar_elements``
    m.minimize(m._variables[0])
    # Admit or decline are both fine; raising is the bug.
    sp.build_spatial_kernel_spec(m)


def test_affine_linearizer_walks_a_deep_sum_in_order():
    """(c) autocorr_bern20-15 and kin: ``_linearize_affine_expr_sparse`` recursed once
    per term of a left-deep linear sum. The explicit-stack walk keeps the recursive
    pre-order, so a repeated column accumulates in the same order (same floats)."""
    from discopt._relax.milp_relaxation import _linearize_affine_expr_sparse

    m = dm.Model("lin_chain")
    x = m.continuous("x", lb=-1, ub=1)
    y = m.continuous("y", lb=-1, ub=1)
    n = 4 * sys.getrecursionlimit()
    e = 0.5 * x
    want_x, want_y, want_c = 0.5, 0.0, 0.0
    for k in range(n):
        cx, cy = 0.1 * (k % 3 + 1), -(k % 5) / 7.0
        e = e + cx * x - cy * y + 0.25
        want_x += cx
        want_y += -cy
        want_c += 0.25
    coeff, const = _linearize_affine_expr_sparse(e, m, 2)
    assert coeff[0] == want_x and coeff[1] == want_y  # same order: bit-identical
    assert const == want_c
