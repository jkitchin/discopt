"""A node NLP's retries share the node's wall budget.

``_solve_node_nlp_pounce`` retries a failed solve from the box midpoint and an
off-center point. The retry deadline decided only whether a retry *started*; each
attempt was handed the node's whole ``max_wall_time``. On wallfix one node took
30.1 s of a 30 s solve (a 24.3 s cap; three attempts of 2.7, 14.5 and 13.0 s), and
``Model.solve(time_limit=30)`` returned at 35.8 s. Now each attempt gets what is left
of the node's budget; the solve returns at 30.0 s.

POUNCE is stubbed here: each attempt fails after ``min(cap, 0.45)`` s, so the three
attempts overrun a 1 s node budget unless the caps shrink.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
from discopt.solvers import NLPResult, SolveStatus


def _evaluator():
    from discopt._relax.nlp_evaluator import NLPEvaluator

    m = dm.Model("retry_budget")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=4.0)
    m.subject_to(x[0] * x[1] >= 1.0)
    m.minimize((x[0] - 1.0) ** 2 + (x[1] - 3.0) ** 2)
    return NLPEvaluator(m)


def _stub(calls):
    def solve_nlp(evaluator, x0, constraint_bounds=None, options=None):
        cap = float(options["max_wall_time"])
        calls.append((time.perf_counter(), cap))
        time.sleep(min(cap, 0.45))
        return NLPResult(status=SolveStatus.ERROR, x=np.asarray(x0), objective=np.inf)

    return solve_nlp


def test_retries_get_only_the_rest_of_the_node_budget(monkeypatch):
    import discopt.solvers.nlp_pounce as nlp_pounce
    from discopt.solver import _solve_node_nlp_pounce

    calls: list = []
    monkeypatch.setattr(nlp_pounce, "solve_nlp", _stub(calls))
    lb, ub = np.zeros(2), np.full(2, 4.0)
    ev = _evaluator()  # built before the clock starts (it takes ~0.4 s)
    t0 = time.perf_counter()
    res = _solve_node_nlp_pounce(ev, np.array([3.9, 0.1]), lb, ub, None, {"max_wall_time": 1.0})
    took = time.perf_counter() - t0
    assert res.status == SolveStatus.ERROR
    # First attempt, then the midpoint and off-center retries.
    assert len(calls) == 3
    caps = [cap for _, cap in calls]
    assert abs(caps[0] - 1.0) < 1e-2
    # Each attempt's cap is at most what was left of the 1 s node budget.
    for start, cap in calls:
        assert cap <= max(1.0 - (start - t0), 0.1) + 1e-3, (start - t0, cap)
    assert caps[1] < caps[0] and caps[2] < caps[1]
    # 3 x 0.45 s = 1.35 s with the full cap each; about 1 s with the budget
    # shared. The caps above are the exact check; this is a coarse backstop.
    assert took < 1.3, took


def test_a_deterministic_solve_still_gets_the_role1_remainder(monkeypatch):
    # #2120: under ``deterministic`` with a solve deadline, ``solve_nlp`` replaces
    # each attempt's ``max_wall_time`` with the role-1 remainder, so the cut above
    # cannot make a deterministic solve depend on machine speed. Checked at the
    # real ``solve_nlp`` boundary: the options POUNCE receives.
    import discopt.solvers.nlp_pounce as nlp_pounce
    from discopt import solver_tuning
    from discopt.solver import _ROLE1_DEADLINE, _solve_node_nlp_pounce

    seen: list = []
    real = nlp_pounce.subsolve_wall_options

    def spy(options, *a, **k):
        out = real(options, *a, **k)
        seen.append(options.get("max_wall_time"))
        return out

    monkeypatch.setattr(nlp_pounce, "subsolve_wall_options", spy)
    deadline = time.perf_counter() + 50.0
    tok = solver_tuning.set_current(solver_tuning.current().replace(deterministic=True))
    role1 = _ROLE1_DEADLINE.set(deadline)
    try:
        _solve_node_nlp_pounce(
            _evaluator(),
            np.array([3.9, 0.1]),
            np.zeros(2),
            np.full(2, 4.0),
            None,
            {"max_wall_time": 0.3},
        )
    finally:
        _ROLE1_DEADLINE.reset(role1)
        solver_tuning.reset_current(tok)
    assert seen, "the spy saw no POUNCE call"
    for cap in seen:
        # The role-1 remainder (about 50 s), not the 0.3 s node cap or a cut of it.
        assert cap > 40.0, cap
