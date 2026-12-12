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


def test_registered_and_default_on():
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, HEURISTIC_KEYS, SolverTuning

    assert "nl_dive" in heuristics.available()
    assert "nl_dive" in HEURISTIC_KEYS
    assert "nl_dive" not in DEFAULT_OFF_HEURISTICS
    assert SolverTuning().heuristic_runs("nl_dive")
    assert not SolverTuning().with_heuristics({"nl_dive": False}).heuristic_runs("nl_dive")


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
def test_phase_runs_it_unless_switched_off(on, monkeypatch):
    """The heuristics-first phase calls ``nl_dive`` by default (graduated on its
    section 5 panel); ``DISCOPT_HEUR_NL_DIVE=off`` is the opt-out."""
    import discopt.solver as S

    calls = []
    real = heuristics.nl_dive

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(heuristics, "nl_dive", spy)
    # Main's pre-phase (LP-only undercover, the LP pump; #2492) runs before the
    # schedule under test; it is not the subject here.
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    if on:
        monkeypatch.delenv("DISCOPT_HEUR_NL_DIVE", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_HEUR_NL_DIVE", "off")
    out = S._heur_first_point(_interior_integer_model(), 30.0)
    assert bool(calls) is on
    if on:
        assert out is not None and out[2] == "nl_dive"


def test_unconverged_leaf_nlp_is_not_offered(monkeypatch):
    """A leaf NLP that stopped on its wall limit is not offered, even when its iterate
    would clear the scale-aware gate: on parabol5_2_3 such an iterate had absolute
    residuals of 3.9e-5 and failed the flag panel's independent 1e-5 check."""
    import dataclasses

    from discopt.solvers import SolveStatus

    real = heuristics._backend
    calls = []

    def relabelled(options):
        backend = real(options)

        def call(evaluator, x0, options=None):
            out = backend(evaluator, x0, options=options)
            calls.append(out.status)
            return dataclasses.replace(out, status=SolveStatus.TIME_LIMIT)

        return call

    monkeypatch.setattr(heuristics, "_backend", relabelled)
    r = heuristics.nl_dive(_interior_integer_model(), time_limit=20.0, deterministic=True)
    assert calls, "the leaf NLP never ran"
    assert SolveStatus.OPTIMAL in calls  # the unpatched solve would have been accepted
    assert r.status != "found" and r.x_flat is None
    assert r.stats["unconverged"] == len(calls)


def test_deterministic_dive_keeps_its_own_time_limit():
    """Under ``deterministic`` a leaf NLP's wall cap becomes the role-1 remainder
    (#2120). Inside the heuristics-first phase that remainder was the PHASE's: on
    heatexch_gen3 a 3.4 s dive ran 6.8 s and starved the heuristic after it. The
    dive narrows the remainder to its own ``time_limit``."""
    import time
    from pathlib import Path

    from discopt.modeling.core import from_nl
    from discopt.solver_tuning import ROLE1_DEADLINE

    nl = Path(__file__).parent / "data" / "minlplib_nl" / "heatexch_gen3.nl"
    m = from_nl(str(nl))
    tok = ROLE1_DEADLINE.set(time.perf_counter() + 120.0)
    try:
        t = time.perf_counter()
        r = heuristics.nl_dive(m, time_limit=2.0, deterministic=True)
        wall = time.perf_counter() - t
    finally:
        ROLE1_DEADLINE.reset(tok)
    assert r.stats["leaves"] >= 1, r.stats
    assert ROLE1_DEADLINE.get() is None  # restored
    assert wall < 4.0, (wall, r.stats)
