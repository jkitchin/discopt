"""#2660: the incremental-infeasible re-verify on a pool-extended node LP.

``MccormickLPRelaxer._reverify_incremental_infeasible`` equilibrates the assembled
node LP and re-solves it. Two defects:

1. A ``PoolColumnExtension`` widens the assembled ``A`` past ``inc.c``; the
   objective was not padded, so ``equilibrate_relaxation_lp`` raised
   ``ValueError: operands could not be broadcast``.
2. The re-solve passes ``c_override``, which makes ``solve_assembled_full`` drop
   ``obj_offset``; the recovered ``optimal`` bound omitted it, so a negative
   offset gave a lower bound above the LP optimum (unsound).

Both tests compare against ``solve_assembled_full`` on the same, unscaled system:
equilibration is an exact rescale, so the optimal values must agree.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.mccormick_lp import MccormickLPRelaxer

LB = np.array([-2.0, -1.0])
UB = np.array([3.0, 4.0])


def _relaxer(offset: float) -> MccormickLPRelaxer:
    m = dm.Model("rv2660")
    x = m.continuous("x", lb=float(LB[0]), ub=float(UB[0]))
    y = m.continuous("y", lb=float(LB[1]), ub=float(UB[1]))
    m.minimize(x * y + offset)
    m.subject_to(x + y >= 1)
    r = MccormickLPRelaxer(m)
    assert r._inc is not None
    return r


@pytest.mark.parametrize("offset", [-7.0, 0.0, 5.0])
def test_reverify_bound_carries_objective_offset(offset):
    r = _relaxer(offset)
    inc = r._inc
    assert inc.obj_offset == pytest.approx(offset)
    A, b, bounds = inc.assemble(LB, UB)
    status, bound, *_ = inc.solve_assembled_full(A, b, bounds)
    assert status == "optimal"
    rv = r._reverify_incremental_infeasible(inc, A, b, bounds)
    assert rv is not None and rv.status == "optimal"
    assert rv.lower_bound == pytest.approx(bound, abs=1e-7)
    # Sound against the true box minimum: x*y on the box with x+y>=1 reaches -8 at (-2, 4).
    assert rv.lower_bound <= -8.0 + offset + 1e-7


def test_reverify_on_column_extended_matrix():
    """An appended column (as ``PoolColumnExtension`` adds) must not crash the
    re-verify, and carries zero objective cost."""
    r = _relaxer(-7.0)
    inc = r._inc
    A, b, bounds = inc.assemble(LB, UB)
    A = np.asarray(A.toarray() if hasattr(A, "toarray") else A, dtype=np.float64)
    n = A.shape[1]
    assert inc.c.size == n
    # Extra column w with a row tying it to x: w - x <= 0, w in [-2, 3].
    A_ext = np.hstack([A, np.zeros((A.shape[0], 1))])
    row = np.zeros((1, n + 1))
    row[0, 0], row[0, n] = -1.0, 1.0
    A_ext = np.vstack([A_ext, row])
    b_ext = np.concatenate([np.asarray(b, dtype=np.float64), [0.0]])
    bounds_ext = np.vstack([np.asarray(bounds, dtype=np.float64), [[-2.0, 3.0]]])

    status, bound, *_ = inc.solve_assembled_full(A_ext, b_ext, bounds_ext)
    assert status == "optimal"
    rv = r._reverify_incremental_infeasible(inc, A_ext, b_ext, bounds_ext)
    assert rv is not None and rv.status == "optimal"
    assert rv.lower_bound == pytest.approx(bound, abs=1e-7)
    assert rv.x.shape == (2,)
