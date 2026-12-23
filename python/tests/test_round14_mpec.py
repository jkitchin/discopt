"""Complementarity routes: relaxed points, generated names, starts on box relations.

Each test failed before its fix. The reference optima come from enumerating the
branches of every relation as ordinary certified solves.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import mpec


def _two_pair_model():
    """max c'x over a polytope and two pairs; optimum 0.24 (branch enumeration)."""
    m = dm.Model()
    x = m.continuous("x", shape=(4,), lb=0, ub=3)
    A = np.array([[1.9, 0.1, -0.2, 0.4], [-0.7, 0.6, -0.2, 1.5]])
    for row, b in zip(A, [1.2, 2.1]):
        m.subject_to(row @ x <= b)
    m.maximize(np.array([0.2, 1.2, -0.2, 0.9]) @ x)
    pairs = [
        mpec.complementarity(x[1], x[0] + x[1] - 0.2),
        mpec.complementarity(x[3], x[2] - 0.1 * x[3] + 0.2),
    ]
    return m, pairs


def test_a_point_of_a_loose_relaxation_is_not_local_optimal():
    """The t=0.1 stage converged and the later ones stalled: 1.68 beats the optimum 0.24."""
    m, pairs = _two_pair_model()
    r = mpec.solve_mpec(m, pairs)
    x = r.x["x"]
    product = max(x[1] * (x[0] + x[1] - 0.2), x[3] * (x[2] - 0.1 * x[3] + 0.2))
    assert r.status == "local_limit" or product <= 1e-6
    assert r.objective <= 0.24 + 1e-5 or r.status == "local_limit"


def test_a_schedule_that_stops_at_a_large_t_is_not_local_optimal():
    """One converged stage at t=1 solves ``x*y <= 1``: x = y = 1, not a point of ``x _|_ y``."""
    m = dm.Model()
    x, y = m.continuous("x", lb=0, ub=3), m.continuous("y", lb=0, ub=3)
    m.minimize((x - 1) ** 2 + (y - 1) ** 2)
    r = mpec.solve_mpec(m, [mpec.complementarity(x, y)], max_iter=1)
    assert float(r.x["x"]) * float(r.x["y"]) > 0.5
    assert r.mpec_report.continuation.reported_point_certified
    assert r.status == "local_limit"


def test_unnamed_pairs_lower_to_sos1_together():
    """The second pair was named ``compl0`` too: "Name 'compl0_f_aux' already used"."""
    m, pairs = _two_pair_model()
    mpec.reformulate_sos1(m, pairs)
    r = m.solve(time_limit=60)
    assert len({p.name for p in pairs}) == 2
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.24, abs=1e-4)


def _box_model():
    """min (z-3)^2 + (x-1)^2 with ``x - z _|_ z in [-1, 2]``."""
    m = dm.Model()
    x, z = m.continuous("x", lb=-4, ub=4), m.continuous("z", lb=-4, ub=4)
    m.minimize((z - 3) ** 2 + (x - 1) ** 2)
    return m, [mpec.box_mcp(x - z, z, -1.0, 2.0)]


def test_a_start_on_a_box_relation_covers_the_split_columns():
    """The box adds two columns, so a source start had the wrong length and raised."""
    m, pairs = _box_model()
    r = mpec.solve_mpec(m, pairs, x0=np.array([1.5, 1.5]))
    assert r.status == "local_optimal"
    # z = 2 with x <= 2 gives (1)^2 + 0 = 1 at x = 1.
    assert r.objective == pytest.approx(1.0, abs=1e-3)


def test_multistart_on_a_box_relation():
    m, pairs = _box_model()
    z = m._variables[1]
    r = mpec.solve_mpec_multistart(m, pairs, [None, {z: 1.8}, np.array([0.5, 1.9])])
    assert r.status == "local_optimal"
    assert len(r.multistart) == 3
    assert r.objective == pytest.approx(1.0, abs=1e-3)


def test_a_start_of_the_wrong_length_is_refused_before_lowering():
    m, pairs = _box_model()
    with pytest.raises(ValueError, match="start has 3 entries; model has 2"):
        mpec.solve_mpec(m, pairs, x0=np.zeros(3))
    assert len(m._variables) == 2
