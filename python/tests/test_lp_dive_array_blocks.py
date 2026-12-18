"""``lp_dive`` on a model with array variables (performance-plan 171).

``ModelRepr.propagate_box`` takes one interval per variable block, and the dive
passed one entry per column, so on any ``Model`` built with ``shape=`` it raised
``ValueError: propagate_box: lb/ub must have N entries`` and returned nothing.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._lp_dive import block_sizes, propagate_flat
from discopt._repr_cache import readonly_model_repr

pytest.importorskip("highspy")


def _array_minlp():
    m = dm.Model("array_dive")
    x = m.continuous("x", shape=(3,), lb=0, ub=4)
    y = m.binary("y", shape=(3,))
    for i in range(3):
        m.subject_to(x[i] <= 4 * y[i])
    m.subject_to(x[0] * x[1] + x[2] >= 3)
    m.subject_to(y[0] + y[1] + y[2] <= 2)
    m.minimize(x[0] + x[1] + x[2] + y[0] + 2 * y[1] + 3 * y[2])
    return m


def test_lp_dive_finds_a_point_on_array_variables():
    from discopt import heuristics as H
    from discopt.validation.feasibility import verify_point

    m = _array_minlp()
    r = H.lp_dive(m, time_limit=10)
    assert r.x is not None, r.stats
    flat = np.concatenate([np.ravel(r.x[v]) for v in m._variables])
    assert verify_point(m, flat).ok


def test_propagate_flat_intersects_the_block_hull_per_column():
    m = dm.Model("hull")
    x = m.continuous("x", shape=(2,), lb=[0.0, 2.0], ub=[1.0, 5.0])
    z = m.continuous("z", lb=0, ub=10)
    m.subject_to(z >= x[0] + 6)
    m.minimize(z)
    rep = readonly_model_repr(m)
    sizes = block_sizes(rep)
    assert sizes.tolist() == [2, 1]
    lb, ub = np.array([0.0, 2.0, 0.0]), np.array([1.0, 5.0, 10.0])
    lo, hi = propagate_flat(rep, sizes, lb, ub, None)
    # Each column keeps its own bounds (never widened to the block hull) ...
    assert lo[:2].tolist() == [0.0, 2.0] and hi[:2].tolist() == [1.0, 5.0]
    # ... and the scalar block is propagated: z >= x[0] + 6 >= 6.
    assert lo[2] >= 6.0 - 1e-9
    # z <= 5 contradicts z >= 6: proved empty.
    assert propagate_flat(rep, sizes, lb, np.array([1.0, 5.0, 5.0]), None) is None
