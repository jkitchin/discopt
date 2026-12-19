"""#2667: the #2366 pinned-bound retry's iteration cap counts the WHOLE first solve.

PR #2624 capped the retry at the first solve's iteration count, read from the
published report's ``iterations`` log. When the first solve included a #1768
mid-path continuation, the published report is the continuation's, so the cap was
the continuation's few iterations. Measured on the issue's ternary flash (pounce-solver
0.22.0, start T=365 K): first solve 163 + 5 iterations, retry capped at 5, status
``local_limit``; with the cap at the first solve's total (168) the retry converges in
18 iterations and the status is ``local_optimal``, at the same point (T=373.996).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from discopt.solver import _pounce_first_solve_iterations
from discopt.solvers._pounce_report import record_attempts


def _report(n_iters: int) -> dict:
    """A minimal POUNCE report of one call that ran ``n_iters`` iterations."""
    return {
        "iterations": [{"iter": k} for k in range(n_iters + 1)],
        "statistics": {"iteration_count": n_iters},
        "solution": {"status": "max_iter"},
    }


@pytest.mark.smoke
def test_cap_counts_the_continuation_and_the_call_before_it():
    """The issue's counts: 163 iterations, then a 5-iteration continuation that is
    published. The cap is 168, not the published log's 5."""
    published = record_attempts([_report(163), _report(5)], 1)
    assert len(published["iterations"]) - 1 == 5  # what the cap used to read
    assert _pounce_first_solve_iterations(published) == 168


@pytest.mark.smoke
def test_cap_when_the_first_call_is_published():
    """A continuation that is not adopted publishes the first call, with the total."""
    published = record_attempts([_report(33), _report(5)], 0)
    assert _pounce_first_solve_iterations(published) == 38


@pytest.mark.smoke
def test_cap_falls_back_to_the_iteration_log_then_to_zero():
    """A single-call solve has no ``total_iteration_count``: its own log counts. No
    count at all gives 0, which sends the caller to the wall-clock cap."""
    single = _report(49)
    assert "total_iteration_count" not in single["statistics"]
    assert _pounce_first_solve_iterations(single) == 49
    assert _pounce_first_solve_iterations(None) == 0
    assert _pounce_first_solve_iterations({}) == 0
    assert _pounce_first_solve_iterations({"statistics": {"total_iteration_count": 0}}) == 0


# The issue's reproducer: a ternary isothermal flash with phase-existence
# complementarity written as product equalities. Antoine constants (mmHg, C).
_ANT = np.array(
    [[6.90565, 1211.033, 220.790], [6.95464, 1344.800, 219.482], [6.99052, 1453.430, 215.307]]
)
_P, _Z = 760.0, np.array([0.4, 0.4, 0.2])
_CP, _DH, _TF, _CH = 0.15, 32.0, 355.0, 0.01


def _flash(T0: float):
    import discopt.modeling as dm

    m = dm.Model("flash3")
    T = m.continuous("T", lb=355, ub=420)
    L = m.continuous("L", lb=0, ub=1)
    V = m.continuous("V", lb=0, ub=1)
    x = [m.continuous(f"x{i}", lb=0, ub=1) for i in range(3)]
    y = [m.continuous(f"y{i}", lb=0, ub=1) for i in range(3)]
    beta = m.continuous("beta", lb=0, ub=5)
    sL = m.continuous("sL", lb=0, ub=5)
    sV = m.continuous("sV", lb=0, ub=5)
    for i in range(3):
        K = dm.exp(np.log(10) * (_ANT[i, 0] - _ANT[i, 1] / (T - 273.15 + _ANT[i, 2]))) / _P
        m.subject_to(_Z[i] == L * x[i] + V * y[i])
        m.subject_to(y[i] == beta * K * x[i])
    m.subject_to(sum(x) == 1)
    m.subject_to(sum(y) == 1)
    m.subject_to(beta == 1 - sL + sV)
    m.subject_to(L * sL == 0)
    m.subject_to(V * sV == 0)
    m.subject_to(y[0] >= 0.6)
    m.maximize(V * y[0] - _CH * (_CP * (T - _TF) + _DH * V))
    start = {T: T0, L: 0.5, V: 0.5, beta: 1.0, sL: 0.1, sV: 0.1}
    start.update({u: 1 / 3 for u in x + y})
    return m, T, start


@pytest.mark.parametrize("T0", [365.0, 375.0])
def test_flash_retry_after_a_continuation_converges(monkeypatch, T0):
    """End to end: the first solve goes through a #1768 continuation, then the #2366
    retry. The retry's ``max_iter`` is the first solve's total, and it converges."""
    pytest.importorskip("pounce")
    import discopt.solver as solver_mod

    real = solver_mod._solve_continuous
    calls: list[tuple[dict, object, dict | None]] = []

    def recording(model, time_limit, options, *args, **kwargs):
        out = real(model, time_limit, options, *args, **kwargs)
        calls.append((dict(options or {}), kwargs.get("widen_columns"), out.solve_report))
        return out

    monkeypatch.setattr(solver_mod, "_solve_continuous", recording)
    m, T, start = _flash(T0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve(solver="pounce", initial_solution=start, pounce_options={"print_level": 0})
    assert [widen is not None for _, widen, _ in calls] == [False, True], (
        "the first solve no longer reaches the #2366 retry; re-measure"
    )
    first_stats = calls[0][2]["statistics"]
    assert len(first_stats["attempts"]) == 2, "no #1768 continuation in the first solve"
    assert calls[1][0]["max_iter"] == first_stats["total_iteration_count"]
    assert r.status == "local_optimal"
    assert r.algorithm_route.startswith("pounce:nlp [#2366 bound-slab retry")
    assert r.value(T) == pytest.approx(373.996, abs=1e-3)
