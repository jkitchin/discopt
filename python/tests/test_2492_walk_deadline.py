"""The exact pure-MILP probe stops at the solve's deadline (#2492).

``_exact_binary_multilinear_milp`` runs before the search, under no deadline: the
``binary.multilinear`` expansion and the term classifier of its result walked to the
end whatever the time limit said. Measured on MINLPLib's ``pedigree_ex1058`` (one
constraint of 289,441 nodes) at a 30 s limit: the solve returned at 34-35 s. The
probe now reads ``model._solve_deadline`` through a ``WalkDeadline``, checked every
``WALK_DEADLINE_STRIDE`` counted operations and between phases, and the same solve
returns at 30.7 s.

An unfinished probe is not an answer, so a deadline raise caches nothing, the
convex-MINLP route declines with a stated reason, and the reformulation block
adopts nothing. With time to spare the probe is unchanged.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import pytest
from discopt import solver
from discopt._relax import binary_multilinear_reform as bml
from discopt._relax import presolve_deadline as pd
from discopt._relax.term_classifier import classify_nonlinear_terms

pytestmark = pytest.mark.unit


def _model() -> dm.Model:
    m = dm.Model("bml_deadline")
    x = m.binary("x", shape=(6,))
    m.minimize(x[0] * x[1] * x[2] + x[3] * x[4] - x[5])
    m.subject_to(x[0] * x[3] + x[1] * x[4] + x[2] * x[5] >= 1)
    return m


# -- WalkDeadline ------------------------------------------------------------


def test_walk_deadline_none_never_raises():
    w = pd.WalkDeadline(None)
    w.tick(10 * pd.WALK_DEADLINE_STRIDE)
    w.check()
    assert w.ops == 0  # no deadline: not even counted


def test_walk_deadline_checks_clock_once_per_stride():
    w = pd.WalkDeadline(time.perf_counter() - 1.0)
    with pytest.raises(pd.WalkDeadlineReached):
        w.tick()  # the first tick reads the clock
    w2 = pd.WalkDeadline(time.perf_counter() + 3600.0)
    w2.tick()
    w2.deadline = time.perf_counter() - 1.0
    w2.tick(pd.WALK_DEADLINE_STRIDE - 1)  # ops = STRIDE: inside the stride, no clock read
    with pytest.raises(pd.WalkDeadlineReached):
        w2.tick(1)  # stride reached
    with pytest.raises(pd.WalkDeadlineReached):
        w2.check()


# -- the walks ---------------------------------------------------------------


def test_reform_past_deadline_raises():
    with pytest.raises(pd.WalkDeadlineReached):
        bml.reformulate_binary_multilinear(_model(), abort_deadline=time.perf_counter() - 1.0)


def test_reform_far_deadline_is_identical_to_none():
    a = bml.reformulate_binary_multilinear(_model())
    b = bml.reformulate_binary_multilinear(_model(), abort_deadline=time.perf_counter() + 3600.0)
    assert len(a._variables) == len(b._variables)
    assert [c.sense for c in a._constraints] == [c.sense for c in b._constraints]
    assert [repr(c.body) for c in a._constraints] == [repr(c.body) for c in b._constraints]


def test_term_classifier_past_deadline_raises():
    with pytest.raises(pd.WalkDeadlineReached):
        classify_nonlinear_terms(_model(), abort_deadline=time.perf_counter() - 1.0)
    assert classify_nonlinear_terms(_model()).trilinear  # unchanged without one


# -- the probe and its callers ------------------------------------------------


def test_probe_past_deadline_raises_and_caches_nothing():
    m = _model()
    m._solve_deadline = time.perf_counter() - 1.0
    with pytest.raises(pd.WalkDeadlineReached):
        solver._exact_binary_multilinear_milp(m)
    assert getattr(m, "_bml_exact_milp_cache", None) is None
    # The same model with time to spare gets its answer.
    m._solve_deadline = time.perf_counter() + 3600.0
    assert solver._exact_binary_multilinear_milp(m) is not None


def test_probe_without_deadline_unchanged():
    assert solver._exact_binary_multilinear_milp(_model()) is not None


def test_convex_route_declines_with_reason(monkeypatch):
    monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_EXACT_MILP_FIRST", "1")
    # The nonsmooth scan ahead of the probe has the same deadline (#2833): let it finish.
    monkeypatch.setattr(solver, "_model_contains_nonsmooth_node", lambda *a: False)
    m = _model()
    m._solve_deadline = time.perf_counter() - 1.0
    method, reason, opts = solver._convex_minlp_auto_route(m)
    assert method is None and opts == {}
    assert "time limit ran out in the exact pure-MILP probe" in reason


def test_solve_with_ample_time_unchanged():
    """End to end: with time to spare the probe still finds the exact MILP."""
    r = _model().solve(time_limit=60.0)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(-1.0)
