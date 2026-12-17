"""#2504: a standalone heuristic's ``time_limit`` bounds the passes it reaches.

Inside ``solve_model`` node FBBT's nonlinear pass stops at ``model._solve_deadline``.
A standalone call had no such deadline, so the pass ran unbounded: on
watercontamination0202 at ``time_limit=10``, ``integer_local_search`` returned after
46 s, 38 s of it in one node-FBBT pass of its repair ``subnlp``. These tests pin the
mechanism without a wall clock: they record the deadline every nonlinear pass is
handed and check it against the call's own.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import pytest
from discopt import heuristics as H
from discopt._relax import nonlinear_bound_tightening as nbt
from discopt.solver_tuning import ROLE1_DEADLINE
from discopt.solvers import _nlp_hard_stop as hs


def _model() -> dm.Model:
    m = dm.Model("ils_2504")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.integer("y", lb=0, ub=5)
    z = m.continuous("z", lb=0.0, ub=10.0)
    m.minimize(x + 2 * y + z)
    m.subject_to(x * y >= 2.0)
    m.subject_to(z * z + x >= 1.5)
    return m


@pytest.fixture
def seen(monkeypatch):
    """Every ``tighten_nonlinear_bounds`` deadline and every armed hard stop."""
    calls: dict[str, list] = {"nbt": [], "stop": []}
    orig = nbt.tighten_nonlinear_bounds

    def spy(model, lb, ub, *args, **kwargs):
        calls["nbt"].append(kwargs.get("deadline"))
        calls["stop"].append(hs.armed_deadline())
        return orig(model, lb, ub, *args, **kwargs)

    monkeypatch.setattr(nbt, "tighten_nonlinear_bounds", spy)
    return calls


def test_standalone_call_bounds_node_fbbt_by_its_time_limit(seen):
    m = _model()
    t0 = time.perf_counter()
    res = H.integer_local_search(m, start={"x": 1.0, "y": 1, "z": 1.0}, time_limit=30)
    t1 = time.perf_counter()
    assert res.status in ("found", "not_found", "time_limit")
    assert seen["nbt"], "no node-FBBT pass ran: the probe measured nothing"
    for deadline, stop in zip(seen["nbt"], seen["stop"]):
        assert deadline is not None, "a nonlinear pass ran with no deadline (#2504)"
        assert t0 + 30.0 <= deadline <= t1 + 30.0
        assert stop is not None and stop <= deadline + 1e-9
    # Restored: the model carries no deadline after the call, and no stop is armed.
    assert "_solve_deadline" not in m.__dict__
    assert hs.armed_deadline() is None


def test_existing_model_deadline_is_restored(seen):
    m = _model()
    m._solve_deadline = 123.0
    H.integer_local_search(m, start={"x": 1.0, "y": 1, "z": 1.0}, time_limit=30)
    assert seen["nbt"]
    assert all(d is not None and d != 123.0 for d in seen["nbt"])
    assert m._solve_deadline == 123.0


def test_untimed_standalone_call_is_unchanged(seen):
    m = _model()
    H.integer_local_search(m, start={"x": 1.0, "y": 1, "z": 1.0})
    assert seen["nbt"]
    assert all(d is None for d in seen["nbt"])
    assert all(s is None for s in seen["stop"])


def test_call_inside_a_solve_keeps_the_solve_deadline(seen):
    """With a role-1 deadline live, the solve's own deadline is left alone."""
    m = _model()
    m._solve_deadline = time.perf_counter() + 1000.0
    token = ROLE1_DEADLINE.set(m._solve_deadline)
    try:
        H.integer_local_search(m, start={"x": 1.0, "y": 1, "z": 1.0}, time_limit=30)
    finally:
        ROLE1_DEADLINE.reset(token)
    assert seen["nbt"]
    assert all(d == m._solve_deadline for d in seen["nbt"])


def test_state_restored_when_the_heuristic_raises(monkeypatch):
    m = _model()
    from discopt._relax import primal_heuristics as ph

    def boom(*args, **kwargs):
        assert m._solve_deadline is not None
        assert hs.armed_deadline() is not None
        raise RuntimeError("boom")

    monkeypatch.setattr(ph, "integer_local_search", boom)
    with pytest.raises(RuntimeError, match="boom"):
        H.integer_local_search(m, start={"x": 1.0, "y": 1, "z": 1.0}, time_limit=30)
    assert "_solve_deadline" not in m.__dict__
    assert hs.armed_deadline() is None


def test_every_registered_heuristic_is_scoped():
    for name, fn in H.available().items():
        assert getattr(fn, "__wrapped__", None) is not None, name
        assert getattr(fn.__wrapped__, "__wrapped__", None) is not None, name
