"""A withdrawn incumbent keeps the limit the search stopped on (#2583).

When ``Model.solve`` withdraws an exit-gate-refused incumbent (#1775 G6.2), the
replacement status used to come from the wall clock alone. The spatial loop stops
on its deadline with the exit polish's reserve unspent, so ``wall_time`` can sit
just below ``time_limit``: the status read ``"unknown"`` and the GAMS link exported
MODELSTAT 13 / SOLVESTAT 10 (solver failure) for a clean time-limit stop. Reported
on a 3600 s GAMS run; reproduced here on a constructed result, no solve needed.
"""

import numpy as np
import pytest
from discopt.gams import link
from discopt.modeling.core import SolveResult, _withdraw_refused_incumbent


def _refused(termination, wall_time=9.9):
    return SolveResult(
        status="feasible",
        termination=termination,
        objective=348337.0,
        x={"x": np.array(0.0)},
        wall_time=wall_time,
        node_count=5,
        solver_stats={"spatial/exit_gate_refused": 1.0},
    )


@pytest.mark.smoke
@pytest.mark.parametrize("termination", ["time_limit", "node_limit", "iteration_limit"])
def test_withdrawal_keeps_the_recorded_limit(termination):
    # wall_time below the 10 s limit and node_count below max_nodes: only the
    # route's ``termination`` says a limit was hit.
    r = _refused(termination)
    _withdraw_refused_incumbent(r, 10.0, 100)
    assert r.x is None and r.objective is None
    assert r.status == termination
    assert not r.gap_certified


@pytest.mark.smoke
@pytest.mark.parametrize("termination", [None, "gap", "exhausted", "unresolved"])
def test_withdrawal_without_a_recorded_limit_is_still_unknown(termination):
    r = _refused(termination)
    _withdraw_refused_incumbent(r, 10.0, 100)
    assert r.status == "unknown"


@pytest.mark.smoke
def test_wall_clock_still_decides_without_a_termination():
    r = _refused(None, wall_time=10.5)
    _withdraw_refused_incumbent(r, 10.0, None)
    assert r.status == "time_limit"


@pytest.mark.smoke
@pytest.mark.parametrize("has_discrete", [False, True])
def test_withdrawn_time_limit_solve_exports_no_solution_resource(has_discrete):
    r = _refused("time_limit")
    _withdraw_refused_incumbent(r, 10.0, None)
    assert link.status_to_gams(r, has_discrete) == (
        link.MODELSTAT_NO_SOLUTION_RETURNED,
        link.SOLVESTAT_RESOURCE,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "termination, solve_stat",
    [
        ("time_limit", link.SOLVESTAT_RESOURCE),
        ("node_limit", link.SOLVESTAT_RESOURCE),
        ("iteration_limit", link.SOLVESTAT_ITERATION),
        ("interrupted", link.SOLVESTAT_USER_INTERRUPT),
    ],
)
def test_unknown_with_a_limit_termination_is_not_a_solver_failure(termination, solve_stat):
    r = SolveResult(status="unknown", termination=termination)
    assert link.status_to_gams(r, False) == (link.MODELSTAT_NO_SOLUTION_RETURNED, solve_stat)


@pytest.mark.unit
@pytest.mark.parametrize("status", ["unknown", "error"])
@pytest.mark.parametrize("termination", [None, "gap", "exhausted"])
def test_unknown_or_error_without_a_limit_stays_a_solver_failure(status, termination):
    r = SolveResult(status=status, termination=termination)
    assert link.status_to_gams(r, False) == (
        link.MODELSTAT_ERROR_NO_SOLUTION,
        link.SOLVESTAT_SOLVER_ERROR,
    )
