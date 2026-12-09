"""#2498: the Rust MILP presolve returned a false optimum on a GBD master.

Dual-fix probing (HiGHS 1.16 port) substitutes ``eta = c0 + f*y2``. That holds to
3.6e-9 at ``y2 = 1``, and by cancellation it leaves one master cut as the singleton
row ``3.59e-9 * y2 <= 0``. The singleton-row rule divided by the coefficient, fixed
``y2 = 0``, and reported -87.5085 as optimal after one node. The optimum is -125.2714
at ``y = (0, 1, 1)``: scipy/HiGHS and highspy 1.16 agree, and enumerating the 8
binary points below confirms it. HiGHS's ``computeSingletonRowBounds`` drops such a
row as redundant within the feasibility tolerance. The port now does the same.

The GBD path through this bug is ``test_gbd.py::test_gbd_soundness_fuzz_vs_monolithic``,
which failed on ``main`` before this fix.
"""

import itertools

import numpy as np
import pytest
from discopt.solvers.milp_simplex import solve_milp

A = np.array(
    [
        [62.477711346409244, -87.50850299359075, -37.76290922359075, -1.0],
        [62.477711337333226, 62.477711337333226, 62.477711337333226, -1.0],
        [0.0, 0.0, 0.0, -1.0],
    ]
)
B = np.array([3.423281214054441e-09, 250.2268348861952, 125.27141222419601])
C = np.array([0.0, 0.0, 0.0, 1.0])


def _oracle():
    """Exact minimum by enumeration: for fixed binaries, eta = max_i (a_i y - b_i)."""
    best = np.inf
    for y in itertools.product((0.0, 1.0), repeat=3):
        y = np.array(y)
        eta = max(A[i, :3] @ y - B[i] for i in range(3))
        best = min(best, eta)
    return best


@pytest.mark.smoke
@pytest.mark.correctness
@pytest.mark.parametrize("dual_fix", ["1", "0"])
def test_gbd_master_keeps_its_optimum(monkeypatch, dual_fix):
    monkeypatch.setenv("DISCOPT_MILP_PRESOLVE_DUAL_FIX_PROBING", dual_fix)
    want = _oracle()
    assert want == pytest.approx(-125.2714122, abs=1e-6)
    r = solve_milp(
        C,
        A_ub=A,
        b_ub=B,
        bounds=[(0, 1)] * 3 + [(-1e12, 1e20)],
        integrality=np.array([1, 1, 1, 0]),
        time_limit=30,
    )
    assert r.status.name == "OPTIMAL"
    assert r.objective == pytest.approx(want, abs=1e-6)
    np.testing.assert_allclose(np.round(r.x[:3]), [0, 1, 1])
    # The returned point is feasible to tolerance.
    assert np.all(A @ r.x <= B + 1e-6)
