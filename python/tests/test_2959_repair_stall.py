"""#2959: a seed's repair stalled on a zero-derivative direction and withdrew a valid bound.

``x == 1e-4, x*x <= d*d, minimize d`` on ``[0, 1]^2`` has the unique optimum
``d = x = 1e-4``. The seed ``(1e-4, 0)`` violates ``x*x <= d*d`` by 1e-8, inside the 1e-6
row tolerance, and its objective 0 crosses the proved bound 1e-4. The contradiction
judge moves the seed onto its rows before deciding which side is wrong
(``_judge_contradiction``). At ``d = 0`` the row's derivative in ``d`` is zero, so the
minimum-norm Newton step can move only ``x``, which the equality pins: the repair
stalled, the judge said "unresolved", and the bound was withdrawn. Scaled by 1000 the
seed fails the tolerance and the same model certified 1e-4.

The repair the judge runs now takes a second-order step when the first-order one
stalls: along the negative curvature of the violated rows in the null space of the
active Jacobian, then Newton again. The moved point is judged exactly as before.
"""

from __future__ import annotations

import logging

import discopt
import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import SolveResult, _adopt_verified_incumbent, _judge_contradiction
from discopt.validation import feasibility as F

TRUE_OPT = 1e-4
SEED = {"x": 9.9999998e-05, "d": 0.0}  # the point v0.18.0 returned


def _model(scale: float = 1.0, power: int = 2):
    m = dm.Model("distance")
    x = m.continuous("x", lb=0, ub=1)
    d = m.continuous("d", lb=0, ub=1)
    m.subject_to(x == 0.0001)
    m.subject_to(scale * (x * x) <= scale * (d**power))
    m.minimize(d)
    return m


def _flat(x: dict) -> np.ndarray:
    return np.array([float(np.asarray(x["x"])), float(np.asarray(x["d"]))])


def _certified(bound: float) -> SolveResult:
    return SolveResult(
        status="optimal",
        objective=bound,
        bound=bound,
        gap=0.0,
        gap_certified=True,
        bound_valid=True,
        x={"x": TRUE_OPT, "d": bound},
        wall_time=0.0,
        node_count=1,
        python_time=0.0,
    )


def _excess(m, x: dict) -> float:
    from discopt._affine_evaluator import post_solve_evaluator

    ev = post_solve_evaluator(m)
    return F.absolute_feasibility_excess(m, _flat(x), evaluator=ev)[0]


def test_the_seed_is_inside_the_tolerance_and_stalls_first_order():
    """The premise: verified, past the bound, and the plain repair cannot fix it."""
    from discopt._affine_evaluator import post_solve_evaluator

    m = _model()
    assert F.verify_point(m, _flat(SEED)).ok
    ev = post_solve_evaluator(m)
    plain = F.repair_point(m, _flat(SEED), evaluator=ev)
    assert plain.excess_after > 0.0  # the stall #2959 traced: d stays at 0
    escaped = F.repair_point(m, _flat(SEED), evaluator=ev, second_order=True)
    assert escaped.x is not None and escaped.excess_after <= 0.0
    assert escaped.x[1] == pytest.approx(TRUE_OPT, rel=1e-6)
    assert escaped.x[1] >= escaped.x[0]


def test_a_correct_bound_survives_the_seed():
    """The judge's verdict on a correct bound is now "tolerance", not "unresolved"."""
    m = _model()
    bound = 9.9999999999e-05
    verdict, x, obj = _judge_contradiction(
        m, dict(SEED), lambda v: bound - v > 1e-12, infeasible=False
    )
    assert verdict == "tolerance"
    assert x == SEED and obj is None


def test_a_wrong_bound_is_still_refuted_at_a_truly_feasible_point():
    """Against a false bound the repaired seed refutes it, and is feasible to float noise."""
    m = _model()
    verdict, x, obj = _judge_contradiction(
        m, dict(SEED), lambda v: 0.5 - v > 1e-9, infeasible=False
    )
    assert verdict == "refuted"
    assert obj == pytest.approx(TRUE_OPT, rel=1e-6)
    assert _excess(m, x) <= 0.0
    assert float(x["d"]) >= float(x["x"])


def test_a_stall_with_no_curvature_left_stays_unresolved_and_withdraws(caplog):
    """``x*x <= d**4``: no first- or second-order move in ``d`` at 0, so nothing is settled.

    The bound 1e-2 is correct here (``d >= sqrt(x)``), but the judge cannot show it, and
    an unresolved contradiction keeps its conservative outcome: the bound is withdrawn.
    """
    m = _model(power=4)
    assert F.verify_point(m, _flat(SEED)).ok
    r = _certified(1e-2)
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        adopted = _adopt_verified_incumbent(
            m, r, 0.0, dict(SEED), None, what="test", issue="#2471", adopted_log="adopted"
        )
    assert adopted is True
    # The diagnostic asks for a new issue, not a report on the closed #2471.
    assert "could not be settled" in caplog.text
    assert "against #2471" not in caplog.text
    assert "https://github.com/jkitchin/discopt/issues" in caplog.text
    assert r.status == "feasible" and not r.gap_certified
    assert r.bound is None and not r.bound_valid
    assert r.solver_stats["certificate/unresolved_by_point"] == 1.0


def test_a_correct_certificate_is_kept_against_the_seed():
    m = _model()
    r = _certified(9.9999999999e-05)
    adopted = _adopt_verified_incumbent(
        m, r, 0.0, dict(SEED), None, what="test", issue="#2959", adopted_log="adopted"
    )
    assert adopted is False
    assert r.status == "optimal" and r.gap_certified and r.bound_valid
    assert r.bound == 9.9999999999e-05


_PYTHON_ROUTE = {
    # The presolve that eliminates ``x`` and the crate routes never meet the seed; the
    # Python GP route's early primal does (measured on main 37f457a7b).
    "DISCOPT_PRESOLVE_APPLY": "0",
    "DISCOPT_GEOMETRIC_CRATE": "0",
    "DISCOPT_SPATIAL_CRATE": "0",
}


@pytest.mark.parametrize("route", ["default", "python"])
@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_the_same_certified_optimum_at_both_scales(monkeypatch, scale, route):
    assert "discopt" in discopt.__file__
    if route == "python":
        for k, v in _PYTHON_ROUTE.items():
            monkeypatch.setenv(k, v)
    r = _model(scale).solve(threads=1, time_limit=20)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.bound)
    assert r.objective == pytest.approx(TRUE_OPT, rel=1e-4)
    assert r.bound is not None and r.bound_valid
    assert r.bound <= r.objective + 1e-12
    assert r.bound == pytest.approx(TRUE_OPT, rel=1e-4)
    assert float(np.asarray(r.x["d"])) >= float(np.asarray(r.x["x"])) - 1e-9


@pytest.mark.parametrize("sense", [1.0, -1.0])
def test_a_crossing_point_on_either_side_of_the_step_refutes(sense):
    """With ``d`` in ``[-1, 1]`` the second-order step lands at ``d = +-1e-4``.

    Minimizing ``+-d``, one landing point has objective ``1e-4`` and the other
    ``-1e-4``, on opposite sides of the false bound ``1e-5``, and both satisfy the rows
    exactly. Keeping only the one with the least excess threw away the crossing one
    for ``sense = +1`` and cleared the false bound ("tolerance"). Any crossing point
    refutes.
    """
    m = dm.Model("both_sides")
    x = m.continuous("x", lb=0, ub=1)
    d = m.continuous("d", lb=-1, ub=1)
    m.subject_to(x == 1e-4)
    m.subject_to(x * x <= d * d)
    m.minimize(sense * d)
    bound = 1e-5  # false: the optimum is -1
    verdict, moved, obj = _judge_contradiction(
        m, dict(SEED), lambda v: bound - v > 1e-12, infeasible=False
    )
    assert verdict == "refuted"
    assert obj is not None and obj < bound  # the crossing point, exactly on the rows
    assert _excess(m, moved) <= 0.0
    from discopt._affine_evaluator import post_solve_evaluator

    rep = F.repair_point(m, _flat(SEED), evaluator=post_solve_evaluator(m), second_order=True)
    # Landing points on both sides reach float noise and are reported, not only the best.
    landed = [q for q in (rep.x, *rep.alternatives) if q is not None]
    assert any(float(q[1]) < 0 for q in landed) and any(float(q[1]) > 0 for q in landed)
    assert all(_excess(m, {"x": q[0], "d": q[1]}) <= 0.0 for q in landed)
