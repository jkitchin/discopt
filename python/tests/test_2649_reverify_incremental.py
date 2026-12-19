"""The incremental McCormick re-verify on a wider node LP, and its bound's offset (#2649).

``MccormickLPRelaxer._reverify_incremental_infeasible`` re-solves an equilibrated copy
of a node LP whose warm solve said ``infeasible`` without a certified ray. Two defects:

* A ``PoolColumnExtension`` (#1941) appends columns past the incremental structure's
  ``ncol``, and the re-verify passed the structure's unpadded objective, which did not
  broadcast against the wider matrix: a ``ValueError`` out of the node engine. Found
  on ``test_1656_spatial_certificates.py::test_python_tree_does_not_drop_an_empty_child
  [presolve_off]`` once #2649's pre-OBBT pump seed made one more relaxer call.
* The re-solve passes the objective as ``c_override``, which carries no objective
  offset, and an ``optimal`` result returned that value as the node's lower bound. With
  an objective constant of -100 the bound was 2.67 for a box whose true minimum is -96.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt._relax.mccormick_lp import MccormickLPRelaxer

_LB = np.array([0.5, 0.5])
_UB = np.array([4.0, 4.0])


def _bilinear_ge(const: float) -> dm.Model:
    m = dm.Model("bge")
    u = m.continuous("u", lb=0.5, ub=4.0)
    v = m.continuous("v", lb=0.5, ub=4.0)
    m.minimize(u + v + const)
    m.subject_to(u * v >= 4.0)
    return m


def _true_min(const: float) -> float:
    return 4.0 + const  # u = v = 2


@pytest.mark.parametrize("const", [-100.0, 0.0, 100.0])
def test_reverify_bound_carries_the_objective_offset(const):
    r = MccormickLPRelaxer(_bilinear_ge(const))
    inc = r._inc
    assert inc is not None and inc.obj_offset == const
    normal = r.solve_at_node(_LB, _UB)
    assert normal.status == "optimal"
    A, b, bounds = inc.assemble(_LB, _UB)
    rv = r._reverify_incremental_infeasible(inc, A, b, bounds)
    assert rv is not None and rv.status == "optimal"
    # The same LP as the normal path, so the same bound, and never above the optimum.
    assert rv.lower_bound == pytest.approx(normal.lower_bound, abs=1e-7)
    assert rv.lower_bound <= _true_min(const) + 1e-7


def test_reverify_accepts_a_node_lp_wider_than_the_structure():
    r = MccormickLPRelaxer(_bilinear_ge(-100.0))
    inc = r._inc
    assert inc is not None
    A, b, bounds = inc.assemble(_LB, _UB)
    A = sp.csr_matrix(A)
    assert A.shape[1] == np.asarray(inc.c).size
    # One appended column, as a PoolColumnExtension adds: no cost, in no row.
    A_wide = sp.hstack([A, sp.csr_matrix((A.shape[0], 1))], format="csr")
    bounds_wide = np.vstack([np.asarray(bounds, dtype=np.float64), [[0.0, 1.0]]])
    narrow = r._reverify_incremental_infeasible(inc, A, b, bounds)
    wide = r._reverify_incremental_infeasible(inc, A_wide, b, bounds_wide)
    assert narrow is not None and wide is not None
    assert wide.status == narrow.status == "optimal"
    assert wide.lower_bound == pytest.approx(narrow.lower_bound, abs=1e-7)
    assert wide.lower_bound <= _true_min(-100.0) + 1e-7
