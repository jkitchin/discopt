"""#2893: a Python-tree exit without a bound reports the objective's interval bound.

A node gets that bound only after its relaxation and its NLP, so whether MINLPLib
``oil`` reported -3.09 or nothing depended on where the deadline fell.
"""

import discopt._relax.mccormick_lp as mccormick_lp
import discopt.modeling as dm
import discopt.solver as solver
import numpy as np
import pytest


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.usefixtures("python_routes")
def test_exit_without_a_bound_reports_the_interval_bound(monkeypatch, maximize):
    # oil's situation: the node LP is over the size cap, the root fallback proves
    # nothing, and the nodes are past the deadline when their interval bound is due.
    # alphaBB is off because it only runs up to 50 variables.
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    monkeypatch.setattr(mccormick_lp, "_lp_lift_too_large", lambda *a: True)
    monkeypatch.setattr(solver, "_root_relaxation_lower_bound", lambda *a, **k: None)
    monkeypatch.setattr(solver, "_interval_bound_past_deadline", lambda *a: True)
    monkeypatch.setattr(solver, "_compute_alphabb_bound", lambda *a: -np.inf)

    m = dm.Model("no_bound_exit")
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.subject_to(x * y + dm.sin(3 * x) >= 1.0)
    m.subject_to(x * y * y - dm.cos(y) * x <= 9.0)
    (m.maximize if maximize else m.minimize)(x * y - dm.exp(-x) * y)
    r = m.solve(time_limit=20, max_nodes=3)

    assert r.algorithm_route is None or "Python tree" in r.algorithm_route
    assert r.bound is not None and r.bound_valid
    assert r.status != "optimal"
    # Bounds every feasible value, so also the best point of a dense grid.
    gx, gy = np.meshgrid(np.linspace(0, 2, 401), np.linspace(0, 3, 601))
    ok = (gx * gy + np.sin(3 * gx) >= 1.0) & (gx * gy * gy - np.cos(gy) * gx <= 9.0)
    v = (gx * gy - np.exp(-gx) * gy)[ok]
    assert ok.sum() > 1000
    assert (r.bound >= v.max()) if maximize else (r.bound <= v.min())
