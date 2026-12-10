"""#2491: the LP-guided dive heuristic (``heuristics.lp_dive``, ``discopt._lp_dive``)."""

from __future__ import annotations

import numpy as np
import pytest
from discopt import Model, heuristics
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.requires_highs


def _model() -> Model:
    """``x * x == y`` with ``y`` integer in ``[3, 10]``, ``x <= 2.5``, a binary ``z``:
    feasible integers 3..6 (interior to ``y``'s box)."""
    m = Model("lp_dive_small")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    z = m.binary("z")
    m.subject_to(x * x == y)
    m.subject_to(x + z <= 3.0)
    m.minimize((x - 2.2) ** 2 + z)
    return m


def test_registered_and_default_off():
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, HEURISTIC_KEYS, SolverTuning

    assert "lp_dive" in heuristics.available()
    assert "lp_dive" in HEURISTIC_KEYS
    assert "lp_dive" in DEFAULT_OFF_HEURISTICS
    assert not SolverTuning().heuristic_runs("lp_dive")
    assert SolverTuning().with_heuristics({"lp_dive": True}).heuristic_runs("lp_dive")


def test_finds_a_verified_point_and_restores_bounds():
    m = _model()
    before = [(np.array(v.lb, copy=True), np.array(v.ub, copy=True)) for v in m._variables]
    r = heuristics.lp_dive(m, time_limit=20.0)
    assert r.status == "found", (r.reason, r.stats)
    assert r.verified and r.x_flat is not None
    assert verify_point(m, r.x_flat, with_objective=True).ok
    assert r.stats["nodes"] >= 1 and r.stats["completions"] >= 1
    for (lb0, ub0), v in zip(before, m._variables):
        np.testing.assert_array_equal(lb0, np.asarray(v.lb))
        np.testing.assert_array_equal(ub0, np.asarray(v.ub))


def test_infeasible_model_returns_no_point():
    m = Model("lp_dive_infeasible")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * x >= y + 2.0)
    m.minimize(x)
    r = heuristics.lp_dive(m, time_limit=10.0)
    assert r.status in ("not_found", "time_limit") and r.x_flat is None


def test_needs_a_time_limit():
    r = heuristics.lp_dive(_model())
    assert r.status == "declined" and "time_limit" in r.reason


@pytest.mark.parametrize("on", [False, True])
def test_solve_runs_it_only_when_on_and_the_phase_found_nothing(on, monkeypatch):
    """``Model.solve`` calls ``lp_dive`` only under ``DISCOPT_HEUR_LP_DIVE=on`` and
    only when the heuristics-first phase returned no point."""
    import discopt.solver as S

    calls = []
    real = heuristics.lp_dive

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(heuristics, "lp_dive", spy)
    monkeypatch.setattr(S, "_heur_first_point", lambda *a, **k: None)
    # The #2471 early-primal pass finds this model's point first, and the
    # heuristics-first block (where lp_dive hooks in) is skipped when it does.
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    if on:
        monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    else:
        monkeypatch.delenv("DISCOPT_HEUR_LP_DIVE", raising=False)
    r = _model().solve(time_limit=20.0)
    assert bool(calls) is on
    assert r.objective is not None


def test_failed_assignment_keeps_the_rest_of_its_box():
    """A failed integral leaf must not discard the other assignments in its box: the
    dive used to drop the node and report "search exhausted" on gastrans582_warm15_95,
    whose reference point was inside the box (section 139.12)."""
    import time

    from discopt import _lp_dive

    # The root LP is integral (y = 0), so a dropped root ends the search.
    m = Model("lp_dive_integral_root")
    x = m.continuous("x", lb=0.0, ub=3.0)
    y = m.integer("y", lb=0, ub=5)
    m.subject_to(x * x == y)
    m.minimize(y)
    seen = []

    def complete(lo, hi, x_lp):
        seen.append(int(round(lo[1])))
        if len(seen) == 1:
            return None  # reject the first assignment the dive reaches
        return np.clip(x_lp, lo, hi)

    stats: dict = {}
    pt = _lp_dive.search(m, time.perf_counter() + 30.0, complete, threads=1, stats=stats)
    assert pt is not None, stats
    assert len(seen) == 2 and seen[0] != seen[1], seen


def test_branch_integral_children_cover_the_box():
    from discopt._lp_dive import _branch_integral

    lo, hi = np.array([0.0, 0.0, 3.0]), np.array([1.0, 1.0, 10.0])
    ints = np.array([1, 2])
    stack: list = []
    _branch_integral(stack, lo, hi, None, ints, np.array([False, True]), np.array([1.0, 5.0]))
    boxes = sorted((float(a[2]), float(b[2])) for a, b, _ in stack)
    assert boxes == [(3.0, 4.0), (5.0, 5.0), (6.0, 10.0)]
    # The child that moves the integer off its failed value is explored first.
    assert stack[-1][0][2] == 6.0
