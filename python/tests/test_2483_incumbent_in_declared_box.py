"""#2483: an incumbent priced outside the declared box can beat the true optimum.

An interior-point NLP relaxes every bound by ~1e-8 and may return columns a few
1e-9 outside them. Each passes the 1e-6 bound check, but the objective is priced
at the out-of-box point. Measured on ``tricp`` (MINLPLib, optimum 0, objective
the sum of ~110 columns with ``lb=0``): 109 columns up to 9.9e-9 below their
bound, and a 1-node ``optimal`` at ``-1.0890909e-06`` with the bound capped at
that same value, outside the 1e-6 absolute tolerance.

The fix places the point in the box at two places: the spatial tree's incumbent
funnel, before the point can prune, and the report, for routes that do not go
through the funnel. Each keeps the move only if the moved point still passes
the same feasibility test it would otherwise face.
"""

from __future__ import annotations

import os

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._affine_evaluator import post_solve_evaluator
from discopt.modeling.core import SolveResult
from discopt.solver import _project_into_evaluator_box

_DATA = os.path.join(os.path.dirname(__file__), "data")


class _BoxEvaluator:
    """The two members ``_project_into_evaluator_box`` reads."""

    def __init__(self, lb, ub):
        self.variable_bounds = (np.asarray(lb, float), np.asarray(ub, float))
        self.calls = 0

    def evaluate_objective(self, x):
        self.calls += 1
        return float(np.sum(x))


def test_funnel_projection_moves_an_out_of_box_point_and_reprices_it():
    ev = _BoxEvaluator(np.zeros(110), np.full(110, np.inf))
    x = np.full(110, -9.9e-9)
    xp, obj = _project_into_evaluator_box(ev, x, float(np.sum(x)))
    assert np.all(xp >= 0.0), "the projected point must lie in the box"
    assert obj == 0.0, f"the objective must be priced at the projected point, got {obj!r}"
    assert ev.calls == 1


def test_funnel_projection_leaves_an_in_box_point_untouched():
    """Same objects back, no evaluation: the caller tests identity for 'moved'."""
    ev = _BoxEvaluator([0.0, -1.0], [1.0, 1.0])
    x = np.array([0.5, -1.0])
    xp, obj = _project_into_evaluator_box(ev, x, 7.0)
    assert xp is x and obj == 7.0
    assert ev.calls == 0


def _sum_model(n: int = 6) -> dm.Model:
    m = dm.Model("box2483")
    x = m.continuous("x", shape=(n,), lb=0.0, ub=10.0)
    m.minimize(dm.sum(x))
    m.subject_to(x[0] + x[1] <= 5.0)
    return m


def _result(point: dict, objective: float, bound: float) -> SolveResult:
    return SolveResult(
        status="optimal",
        objective=objective,
        bound=bound,
        gap=0.0,
        x={k: np.asarray(v, float) for k, v in point.items()},
        wall_time=0.0,
        node_count=1,
        gap_certified=True,
    )


def test_report_moves_the_point_into_the_box_and_reports_its_objective():
    m = _sum_model()
    x = np.full(6, -2e-7)  # inside the 1e-6 bound tolerance, 1.2e-6 of objective
    r = _result({"x": x}, objective=float(np.sum(x)), bound=-1.3e-6)
    m._reconcile_objective_with_model(r)
    assert np.all(np.asarray(r.x["x"]) >= 0.0), "reported point still outside the box"
    assert r.objective == 0.0, f"objective {r.objective!r} is not the in-box value"
    assert np.shape(r.x["x"]) == (6,), "the projection must keep the variable's shape"


def test_report_refuses_a_move_that_violates_a_row(caplog):
    """a = -9e-7 sits inside a's bound tolerance and on the row 1000*a <= -9e-4;
    clipping a to its bound 0 violates that row by 9e-4, so the move is refused."""
    m = dm.Model("refuse2483")
    a = m.continuous("a", lb=0.0, ub=10.0)
    m.minimize(a)
    m.subject_to(1000.0 * a <= -9e-4)
    r = _result({"a": np.asarray(-9e-7)}, objective=-9e-7, bound=-9e-7)
    with caplog.at_level("WARNING"):
        out = m._project_result_onto_declared_box(r, np.array([-9e-7]), post_solve_evaluator(m))
    assert float(out[0]) == -9e-7, "a refused move must return the point as it came"
    assert float(r.x["a"]) == -9e-7, "a refused move changed result.x"
    assert any("outside the declared variable box" in rec.message for rec in caplog.records)


@pytest.mark.slow
@pytest.mark.correctness
def test_tricp_is_certified_at_its_optimum():
    """The instance the defect was measured on (MINLPLib optimum 0)."""
    from discopt.modeling.core import from_nl

    m = from_nl(os.path.join(_DATA, "tricp_2483.nl"))
    r = m.solve(time_limit=120)
    assert r.objective is not None
    assert r.objective >= -1e-6, f"objective {r.objective!r} beats the proven optimum 0"
    assert r.bound is not None and r.bound <= r.objective + 1e-9
    assert r.status == "optimal" and r.gap_certified, (
        f"status={r.status!r}, certified={r.gap_certified!r}: the fix must not cost the certificate"
    )


def test_report_projection_on_a_linear_model_builds_no_tape_evaluator(monkeypatch):
    """The report's projection judges the moved point with the post-solve evaluator.

    It used to call ``verify_point`` with no evaluator, which compiled a tape
    evaluator after the search had used its time limit and outside ``wall_time``:
    on a 25k-row facility-location MILP whose HiGHS point sat 2 columns outside
    its box, ``solve`` returned 3.0 s late while ``wall_time`` read 57.9 s. On an
    all-affine model the affine evaluator is enough, and nothing is compiled.
    """
    import discopt._tape_nlp_evaluator as te

    built = []
    real = te.make_evaluator

    def counting(*a, **k):
        built.append(1)
        return real(*a, **k)

    monkeypatch.setattr(te, "make_evaluator", counting)
    m = dm.Model("noTape2483")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.continuous("y", lb=0.0, ub=10.0)
    m.minimize(x + 2.0 * y)
    m.subject_to(x + y <= 5.0)
    r = _result(
        {"x": np.asarray(-1e-7), "y": np.asarray(1.0)}, objective=2.0 - 1e-7, bound=2.0 - 1e-7
    )
    m._reconcile_objective_with_model(r)
    assert float(r.x["x"]) == 0.0, "the projection did not run, so nothing was measured"
    assert r.objective == 2.0
    assert built == [], "the projection compiled a tape evaluator for an affine model"
