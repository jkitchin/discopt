"""A budget exit of the MIP-NLP route reports its limit, not ``error`` (#2696).

When ECP/OA stop on their iteration or time budget before any candidate verifies,
the OA producers return the best *refused* candidate, flagged
``oa/unverified_incumbent``. ``Model.solve``'s false-primal guard (#772) then
refused it again and replaced the limit status with ``status="error"`` and a
"presolve or heuristic bug" alarm.

Measured before the fix (7abab87), on the feasible convex MIQCP below (optimum 55
by brute force over all 21^3 integer points): ECP at ``max_nodes=2`` returned
``error``; OA at the same budget returned ``iteration_limit``. With ECP at a time
limit, ``nvs23`` (5 s) and ``smallinvDAXr1b100-110`` (20 s) returned ``error``
too; after the fix both return ``time_limit`` with no objective.

``mip-nlp``'s iteration limit is ``max_nodes``, so the test does not depend on
machine speed.
"""

import itertools

import discopt.modeling as dm
import pytest
from discopt.modeling.core import SolveResult
from discopt.solver import _withhold_unverified_route_incumbent
from discopt.solvers.oa import UNVERIFIED_EXIT_STATUS_KEY

_OPTIMUM = 55.0


def _miqcp() -> dm.Model:
    m = dm.Model("e")
    x = [m.integer(f"x{i}", lb=0, ub=20) for i in range(3)]
    m.subject_to(dm.sum([(x[i] - 7.3 - 2 * i) ** 2 for i in range(3)]) <= 2)
    m.minimize(dm.sum([(i + 1) * x[i] for i in range(3)]))
    return m


def test_oracle_optimum():
    best = min(
        sum((i + 1) * p[i] for i in range(3))
        for p in itertools.product(range(21), repeat=3)
        if sum((p[i] - 7.3 - 2 * i) ** 2 for i in range(3)) <= 2
    )
    assert best == _OPTIMUM


@pytest.mark.parametrize("method", ["ecp", "oa"])
def test_budget_exit_reports_iteration_limit(method):
    r = _miqcp().solve(time_limit=30, solver="mip-nlp", mip_nlp_method=method, max_nodes=2)
    assert r.status == "iteration_limit", (r.status, r.error)
    assert r.error is None
    assert r.objective is None and r.x is None and r.gap is None
    assert r.gap_certified is False
    assert not getattr(r, "incumbent_verification_failed", False)
    # The master bound is valid and kept.
    assert r.bound is not None and r.bound <= _OPTIMUM + 1e-6


def test_ecp_budget_exit_went_through_the_refused_point():
    # The probe fired: this exit is the refused-candidate path the fix targets, not
    # an ordinary no-incumbent exit (CLAUDE.md §6). If ECP stops producing a refused
    # point here, the test above no longer covers #2696 and needs a new instance.
    r = _miqcp().solve(time_limit=30, solver="mip-nlp", mip_nlp_method="ecp", max_nodes=2)
    assert (r.solver_stats or {}).get("oa/unverified_incumbent") == 1.0


@pytest.mark.parametrize("method", ["ecp", "oa"])
def test_larger_budget_still_certifies(method):
    r = _miqcp().solve(time_limit=30, solver="mip-nlp", mip_nlp_method=method, max_nodes=100)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(_OPTIMUM, abs=1e-6)


def _unverified(exit_status):
    trace = {} if exit_status is None else {UNVERIFIED_EXIT_STATUS_KEY: exit_status}
    return SolveResult(
        status="feasible",
        objective=-3.0,
        bound=-5.0,
        gap=0.4,
        x={"x": 1.0},
        solver_stats={"oa/unverified_incumbent": 1.0},
        mip_nlp_trace=trace,
        gap_certified=False,
    )


@pytest.mark.parametrize(
    "recorded, expected",
    [
        ("time_limit", "time_limit"),
        ("iteration_limit", "iteration_limit"),
        ("unknown", "unknown"),
        (None, "unknown"),
        # A refused point proves nothing: never published as a proof.
        ("infeasible", "unknown"),
        ("optimal", "unknown"),
    ],
)
def test_withhold_maps_the_recorded_exit(recorded, expected):
    r = _withhold_unverified_route_incumbent(_unverified(recorded))
    assert r.status == expected
    assert r.objective is None and r.x is None and r.gap is None
    assert r.gap_certified is False
    assert r.bound == -5.0
    assert r.solver_stats["oa/unverified_incumbent"] == 1.0


def test_withhold_leaves_a_verified_result_alone():
    r = SolveResult(status="feasible", objective=-3.0, bound=-5.0, x={"x": 1.0})
    assert _withhold_unverified_route_incumbent(r) is r
    assert r.status == "feasible" and r.objective == -3.0 and r.x == {"x": 1.0}
