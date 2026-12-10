"""#2491: the nonlinear fix-and-propagate dive heuristic (``heuristics.nl_dive``).

The dive itself is Rust (``presolve/nl_dive.rs``, unit-tested there); these tests pin
the Python heuristic: it is registered, default OFF, switchable, returns only points
``verify_point`` accepts on the declared model, restores the model's bounds, and
handles array variable blocks.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt import Model, heuristics
from discopt.validation.feasibility import verify_point


def _interior_integer_model() -> Model:
    """``x * x == y`` with ``y`` integer in ``[3, 10]`` and ``x <= 2.5``: the feasible
    integers are 3..6, all interior to y's box."""
    m = Model("nl_dive_interior")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    z = m.binary("z")
    m.subject_to(x * x == y)
    m.subject_to(x + z <= 3.0)
    m.minimize((x - 2.2) ** 2 + z)
    return m


def test_registered_and_default_off():
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, HEURISTIC_KEYS, SolverTuning

    assert "nl_dive" in heuristics.available()
    assert "nl_dive" in HEURISTIC_KEYS
    assert "nl_dive" in DEFAULT_OFF_HEURISTICS
    assert not SolverTuning().heuristic_runs("nl_dive")
    assert SolverTuning().with_heuristics({"nl_dive": True}).heuristic_runs("nl_dive")


def test_finds_a_verified_point_and_restores_bounds():
    m = _interior_integer_model()
    before = [(np.array(v.lb, copy=True), np.array(v.ub, copy=True)) for v in m._variables]
    r = heuristics.nl_dive(m, time_limit=20.0, deterministic=True)
    after = [(np.asarray(v.lb), np.asarray(v.ub)) for v in m._variables]
    assert r.status == "found", r.reason
    assert r.verified and r.x_flat is not None
    vr = verify_point(m, r.x_flat, with_objective=True)
    assert vr.ok, vr.reason
    assert r.stats["leaves"] >= 1
    for (lb0, ub0), (lb1, ub1) in zip(before, after):
        np.testing.assert_array_equal(lb0, lb1)
        np.testing.assert_array_equal(ub0, ub1)


def test_array_blocks():
    """An array block keeps one interval in the Rust repr: the heuristic passes the
    block hull and intersects each leaf back into the scalar boxes."""
    m = Model("nl_dive_array")
    x = m.continuous("x", shape=(3,), lb=[0.0, 1.0, 2.0], ub=[4.0, 5.0, 6.0])
    k = m.integer("k", lb=0, ub=4)
    m.subject_to(x[0] * x[0] + x[1] >= k)
    m.subject_to(x[2] <= k + 1.5)
    m.minimize(x[0] + x[1] + x[2] - k)
    r = heuristics.nl_dive(m, time_limit=20.0, deterministic=True)
    assert r.status == "found", r.reason
    assert verify_point(m, r.x_flat).ok


def test_infeasible_model_returns_no_point():
    m = Model("nl_dive_infeasible")
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.integer("y", lb=5, ub=9)
    m.subject_to(x * x == y)
    m.minimize(x)
    r = heuristics.nl_dive(m, time_limit=10.0, deterministic=True)
    assert r.status in ("not_found", "time_limit")
    assert r.x_flat is None
    assert r.stats["leaves"] == 0
    assert r.stats["dive_root_infeasible"]


@pytest.mark.parametrize("on", [False, True])
def test_phase_runs_it_only_when_switched_on(on, monkeypatch):
    """The heuristics-first phase calls ``nl_dive`` only under
    ``DISCOPT_HEUR_NL_DIVE=on``; default OFF it is never called."""
    import discopt.solver as S

    calls = []
    real = heuristics.nl_dive

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(heuristics, "nl_dive", spy)
    if on:
        monkeypatch.setenv("DISCOPT_HEUR_NL_DIVE", "on")
    else:
        monkeypatch.delenv("DISCOPT_HEUR_NL_DIVE", raising=False)
    out = S._heur_first_point(_interior_integer_model(), 30.0)
    assert bool(calls) is on
    if on:
        assert out is not None and out[2] == "nl_dive"
