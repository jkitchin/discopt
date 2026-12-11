"""#2506: objective reconciliation (#2483 box projection) was skipped for N-D variables.

``Model._project_result_onto_declared_box`` broadcast each variable's bound array
straight to the flat ``(size,)``. A ``(3, 4)`` bound cannot broadcast to ``(12,)``,
so the ``ValueError`` reached ``_reconcile_objective_with_model``'s best-effort
guard, which logged "objective reconciliation skipped" and left both the box
projection and the objective re-evaluation undone for every model with a 2-D or
higher variable (every DAE collocation state).
"""

from __future__ import annotations

import logging

import discopt.modeling as dm
import numpy as np
from discopt._affine_evaluator import post_solve_evaluator
from discopt.modeling.core import SolveResult


def _result(point: dict, objective: float) -> SolveResult:
    return SolveResult(
        status="optimal",
        objective=objective,
        bound=objective,
        gap=0.0,
        x={k: np.asarray(v, float) for k, v in point.items()},
        wall_time=0.0,
        node_count=1,
        gap_certified=True,
    )


def _mixed_shape_model() -> dm.Model:
    m = dm.Model("nd2506")
    X = m.continuous("X", shape=(3, 4), lb=0.0, ub=10.0)
    y = m.continuous("y", lb=0.0, ub=10.0)
    z = m.continuous("z", shape=(2,), lb=0.0, ub=10.0)
    m.minimize(dm.sum(X) + y + dm.sum(z))
    m.subject_to(X[0, 0] + y <= 5.0)
    return m


def test_report_projects_an_nd_variable_onto_its_box(caplog):
    m = _mixed_shape_model()
    X = np.full((3, 4), -2e-8)  # inside the bound tolerance, outside the box
    point = {"X": X, "y": np.asarray(-2e-8), "z": np.full(2, -2e-8)}
    r = _result(point, objective=-15 * 2e-8)
    with caplog.at_level(logging.WARNING):
        m._reconcile_objective_with_model(r)
    skipped = [rec.message for rec in caplog.records if "reconciliation skipped" in rec.message]
    assert not skipped, f"reconciliation was skipped: {skipped}"
    assert np.shape(r.x["X"]) == (3, 4), "the projection must keep the variable's shape"
    assert np.shape(r.x["y"]) == () and np.shape(r.x["z"]) == (2,)
    for name in ("X", "y", "z"):
        assert np.all(np.asarray(r.x[name]) >= 0.0), f"{name} still outside its box"
    assert r.objective == 0.0, f"objective {r.objective!r} is not the in-box value"


def test_projection_flattens_nd_bounds_in_variable_order():
    """Distinct per-entry bounds, so a transposed or misaligned flattening shows."""
    m = dm.Model("order2506")
    lb = np.arange(6, dtype=float).reshape(2, 3)
    W = m.continuous("W", shape=(2, 3), lb=lb, ub=lb + 1.0)
    m.minimize(dm.sum(W))
    point = lb - 1e-8  # every entry just below its own bound
    r = _result({"W": point}, objective=float(np.sum(point)))
    out = m._project_result_onto_declared_box(r, point.ravel(), post_solve_evaluator(m))
    np.testing.assert_array_equal(out, lb.ravel())
    np.testing.assert_array_equal(np.asarray(r.x["W"]), lb)


def test_solving_an_nd_model_does_not_skip_reconciliation(caplog):
    """The issue's reproduction, end to end."""
    m = dm.Model("r2506")
    X = m.continuous("X", shape=(3, 4), lb=-1, ub=2)
    m.subject_to(X[0, 0] + X[2, 3] >= 1)
    m.minimize(X[2, 3] ** 2 + X[0, 0])
    with caplog.at_level(logging.WARNING):
        r = m.solve(time_limit=20)
    assert r.status == "optimal"
    assert abs(r.objective - 0.75) <= 1e-6
    skipped = [rec.message for rec in caplog.records if "reconciliation skipped" in rec.message]
    assert not skipped, f"reconciliation was skipped: {skipped}"
