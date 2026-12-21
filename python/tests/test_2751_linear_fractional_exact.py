"""#2751: the collinear linear-fractional rule lost its remainder to rounding.

``N = (C-1) x + C`` over ``D = C x + (C+1)`` with ``C = 2**27`` is ``alpha D + beta``
with ``alpha = (C-1)/C`` and ``beta = 2**-27``. In binary64 ``alpha*(C+1)`` rounds
(ties-to-even) onto ``C``, so ``beta`` read 0, the quotient was called AFFINE, and the
strictly concave objective ``(C-1) - C N/D = -1/D`` was certified convex with a lower
bound near 0 against the true minimum -1. The decomposition is now checked over the
rationals.
"""

from __future__ import annotations

import discopt.modeling as dm
from discopt._relax.convexity.lattice import Curvature, Sign
from discopt._relax.convexity.rules import _collinear_linear_fractional

C = 2**27


def _model():
    m = dm.Model("lf2751")
    x = m.continuous("x", lb=-1, ub=0)
    q = ((C - 1) * x + C) / (C * x + (C + 1))
    return m, x, q


def test_quotient_with_a_rounded_remainder_is_not_affine():
    m, _, q = _model()
    # D >= 1 on the box (the solve proves it from its linear context); a bare
    # classify_expr has no context, so the proven sign is passed in. beta = 2**-27 > 0
    # on D > 0: alpha + beta/D is convex, not the constant alpha.
    info = _collinear_linear_fractional(q, m, {}, Sign.POS)
    assert info is not None and info.curvature == Curvature.CONVEX
    neg = _collinear_linear_fractional(q, m, {}, Sign.NEG)
    assert neg is not None and neg.curvature == Curvature.CONCAVE


def test_no_valid_bound_above_the_minimum():
    m, _, q = _model()
    m.minimize((C - 1) - C * q)
    r = m.solve(threads=1, time_limit=5)
    assert r.objective is not None and r.objective <= -1 + 1e-6
    if r.bound_valid and r.bound is not None:
        assert r.bound <= -1 + 1e-6, (r.status, r.bound, r.bound_source)
