"""#2741: the order=2 degeneracy test on the KKT matrix must not depend on units.

``pounce_sensitivity(order=2)`` refused any KKT matrix whose unscaled
``matrix_rank`` fell short. ``min (x1 - p)² + (s·x2 - p²)²`` is well posed at
every ``s``, but at ``s = 1e-8`` or ``1e8`` the Hessian spans 1e16 and the
solve was refused as "a degenerate KKT point".
"""

import numpy as np
import pytest

pytest.importorskip("jax")

import discopt.modeling as dm  # noqa: E402
from discopt.solvers.sipopt import _equilibrated_rank, pounce_sensitivity  # noqa: E402


@pytest.mark.parametrize("scale", [1e-8, 1e8])
def test_second_order_is_not_refused_for_badly_scaled_units(scale):
    m = dm.Model("units")
    p = m.parameter("p", value=1.5)
    x1 = m.continuous("x1", lb=-1e12, ub=1e12)
    x2 = m.continuous("x2", lb=-1e12, ub=1e12)
    m.minimize((x1 - p) ** 2 + (scale * x2 - p**2) ** 2)
    sens = pounce_sensitivity(m, [p], order=2)
    # x1* = p, x2* = p²/s.
    np.testing.assert_allclose(sens.dx_dp.ravel(), [1.0, 3.0 / scale], rtol=1e-6)
    np.testing.assert_allclose(sens.d2x_dp2.ravel(), [0.0, 2.0 / scale], rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("spread", [1.0, 1e-8, 1e8])
def test_equilibrated_rank_is_unit_invariant(spread):
    rng = np.random.default_rng(2741)
    K = rng.standard_normal((5, 5))
    D = np.diag([1.0, spread, 1.0, 1.0 / spread, spread**0.5])
    assert _equilibrated_rank(D @ K @ D) == 5


@pytest.mark.parametrize("spread", [1.0, 1e-8, 1e8])
def test_equilibrated_rank_still_sees_true_singularity(spread):
    # A vanishing row and column (the degenerate-vertex shape, #1749) ...
    K = np.diag([2.0, 1.0, 0.0])
    K[0, 1] = K[1, 0] = 0.5
    D = np.diag([1.0, spread, 1.0])
    assert _equilibrated_rank(D @ K @ D) == 2
    # ... and a dependent row with no zero entries.
    B = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
    assert _equilibrated_rank(D @ B @ D) == 2
