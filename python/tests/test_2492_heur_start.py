"""#2492: why discopt's sub-NLP / undercover found no point where SCIP's did.

Two of the causes the per-instance diagnosis found are fixed here:

* the heuristics-first phase ran outside the deep-recursion headroom the solve
  gives a deep model, so on pedigree_ex1058 ``linear_rounding`` raised
  ``RecursionError`` (logged and skipped);
* ``DISCOPT_HEUR_START_ITERATE``: when the NLP relaxation that a heuristic starts
  from stops on its time or iteration limit, start from its last iterate rather
  than the box midpoint (chp_shorttermplan2b, deb8, gams02).
"""

from __future__ import annotations

import logging

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt.solvers import NLPResult, SolveStatus


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    """The #2471 pass runs first; these tests exercise the #2469 phase."""
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")


def _deep_equality_model(n: int = 3000):
    """A left-deep equality row with a product term: the polynomial-root tightener
    in node FBBT expands it recursively, ~2n frames, past the default limit."""
    m = dm.Model("deep_eq")
    x = [m.continuous(f"x{i}", lb=0.0, ub=1.0) for i in range(n)]
    y = m.integer("y", lb=0, ub=5)
    e = x[0] * x[1]
    for i in range(1, n):
        e = e + x[i]
    m.subject_to(e + y == 2.5)
    m.subject_to(x[0] * x[1] >= 0.25)
    m.minimize(x[0] * x[1] + y)
    return m


def test_heur_first_phase_gets_deep_recursion_headroom(caplog, monkeypatch):
    """Before #2492 ``linear_rounding`` raised ``RecursionError`` in the phase (its
    sub-NLP's FBBT refutation) and was skipped with a WARNING."""
    import discopt.solver as S

    # The LP pump (first in the phase by default) is not the subject here and would
    # spend this small budget before linear_rounding is reached.
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    from discopt import solver_tuning as st
    from discopt._relax.factorable_reform import _max_expr_node_count
    from discopt.validation.feasibility import verify_point

    m = _deep_equality_model()
    assert _max_expr_node_count(m) > S._DEEP_SOLVE_DEPTH_GATE
    S.HEUR_FIRST_STATS.clear()
    # The heuristics ahead of it off, so linear_rounding (the heuristic that reached
    # the deep walk) runs.
    ahead = {"subnlp": False, "nl_dive": False, "undercover": False, "oa_rounding": False}
    tok = st.set_current(st.current().with_heuristics(ahead))
    try:
        with caplog.at_level(logging.WARNING, logger="discopt.solver"):
            out = S._heur_first_point(m, 30.0)
    finally:
        st.reset_current(tok)
    assert not [r for r in caplog.records if "RecursionError" in r.getMessage()]
    assert "linear_rounding:found" in S.HEUR_FIRST_STATS
    assert out is not None and out[2] == "linear_rounding"
    assert verify_point(m, out[0], with_objective=True).ok


def _box_model():
    m = dm.Model("b")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=4.0)
    m.subject_to(x[0] * x[1] >= 1.0)
    m.minimize(x[0] + x[1])
    return m


def _stub(status, x):
    def backend(evaluator, x0, *args, **kwargs):
        return NLPResult(status=status, x=None if x is None else np.asarray(x, float))

    return backend


@pytest.mark.parametrize("status", [SolveStatus.TIME_LIMIT, SolveStatus.ITERATION_LIMIT])
def test_relaxation_start_keeps_limited_iterate(monkeypatch, status):
    m = _box_model()
    ev = H._evaluator(m)
    monkeypatch.setenv("DISCOPT_HEUR_START_ITERATE", "1")
    x, src = H._relaxation_start(m, ev, _stub(status, [1.5, 9.0]), None)
    assert src == "nlp_relaxation_iterate"
    # Clipped into the box: the iterate is a start, never outside the model's box.
    np.testing.assert_array_equal(x, [1.5, 4.0])


def test_relaxation_start_iterate_default_on_and_opt_out(monkeypatch):
    m = _box_model()
    ev = H._evaluator(m)
    monkeypatch.delenv("DISCOPT_HEUR_START_ITERATE", raising=False)
    x, src = H._relaxation_start(m, ev, _stub(SolveStatus.TIME_LIMIT, [1.5, 3.0]), None)
    assert src == "nlp_relaxation_iterate"
    np.testing.assert_array_equal(x, [1.5, 3.0])
    monkeypatch.setenv("DISCOPT_HEUR_START_ITERATE", "0")
    x, src = H._relaxation_start(m, ev, _stub(SolveStatus.TIME_LIMIT, [1.5, 3.0]), None)
    assert src == "midpoint"
    np.testing.assert_array_equal(x, [2.0, 2.0])


@pytest.mark.parametrize(
    "status, x",
    [
        (SolveStatus.ERROR, [1.5, 3.0]),  # local infeasibility: not a usable iterate
        (SolveStatus.INFEASIBLE, [1.5, 3.0]),
        (SolveStatus.TIME_LIMIT, None),
        (SolveStatus.TIME_LIMIT, [np.nan, 3.0]),
    ],
)
def test_relaxation_start_refuses_unusable_iterates(monkeypatch, status, x):
    m = _box_model()
    ev = H._evaluator(m)
    monkeypatch.setenv("DISCOPT_HEUR_START_ITERATE", "1")
    xs, src = H._relaxation_start(m, ev, _stub(status, x), None)
    assert src == "midpoint"
    np.testing.assert_array_equal(xs, [2.0, 2.0])


def test_relaxation_start_optimal_unchanged_by_flag(monkeypatch):
    m = _box_model()
    ev = H._evaluator(m)
    for val in ("0", "1"):
        monkeypatch.setenv("DISCOPT_HEUR_START_ITERATE", val)
        x, src = H._relaxation_start(m, ev, _stub(SolveStatus.OPTIMAL, [1.0, 1.0]), None)
        assert src == "nlp_relaxation"
        np.testing.assert_array_equal(x, [1.0, 1.0])
