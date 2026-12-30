"""#2896 W6: a point adopted after the route returns can close the gap.

``Model.solve`` adopts verified points found outside the route (the heuristics-first
point, the early seed, the caller's own start) after the route's last certification
test. On MINLPLib tricp the tree stopped at its limit with bound 0 and incumbent 767.7,
the adopted point had objective 0, and the solve reported ``feasible`` with
``objective == bound``. The route is stubbed here so the case does not depend on a
wall clock.
"""

from __future__ import annotations

import dataclasses

import discopt.modeling as dm
import discopt.solver as solver_mod
import numpy as np
import pytest
from discopt.modeling.core import SolveResult

pytestmark = pytest.mark.usefixtures("no_shor_step")


def _solve(monkeypatch, *, maximize=False, seed=0.0, **route):
    """Solve ``min x**2 + y**2`` (or ``max`` of its negative), optimum 0, from a stubbed
    route whose incumbent is ``(1, 1)``, with ``(seed, 0)`` as the caller's point."""
    s = -1.0 if maximize else 1.0
    m = dm.Model("adopted2896")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    y = m.continuous("y", lb=-2.0, ub=2.0)
    m.subject_to(x * y >= -1.0)
    (m.maximize if maximize else m.minimize)(s * (x * x + y * y))
    calls = []

    def _route(model, *args, **kwargs):
        calls.append(1)
        fields = dict(
            status="feasible",
            objective=s * 2.0,
            bound=0.0,
            gap=1.0,
            gap_certified=False,
            bound_valid=True,
            bound_source="bnb_tree",
            x={"x": np.asarray(1.0), "y": np.asarray(1.0)},
            wall_time=0.0,
            node_count=7,
            python_time=0.0,
        )
        fields.update(route)
        judged = fields.pop("_judged_gap_tolerances", None)
        result = SolveResult(**fields)
        if judged is not None:
            result._judged_gap_tolerances = judged
        return result

    monkeypatch.setattr(solver_mod, "solve_model", _route)
    r = m.solve(time_limit=20, initial_solution={x: seed, y: 0.0})
    assert calls, "the stubbed route never ran, so the test exercised nothing"
    return r


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("status", ["feasible", "time_limit", "node_limit"])
@pytest.mark.usefixtures("python_routes")
def test_adopted_point_that_meets_the_bound_is_certified(monkeypatch, maximize, status):
    r = _solve(monkeypatch, maximize=maximize, status=status)
    assert r.objective == pytest.approx(0.0, abs=1e-9)
    assert r.bound == pytest.approx(0.0, abs=1e-9)
    assert r.status == "optimal" and r.gap_certified
    assert r.solver_stats["certificate/adopted_point"] == 1.0
    assert r.solver_stats["gap_criterion"] == "absolute"


@pytest.mark.parametrize(
    "why,route",
    [
        ("open gap", {"bound": -0.5}),
        ("no bound", {"bound": None, "bound_valid": False}),
        ("bound not proved", {"bound_valid": False}),
        ("exit gate refused", {"solver_stats": {"spatial/exit_gate_refused": 1.0}}),
    ],
)
@pytest.mark.usefixtures("python_routes")
def test_no_certificate_without_a_proved_closed_gap(monkeypatch, why, route):
    r = _solve(monkeypatch, **route)
    assert not r.gap_certified and r.status != "optimal", why
    assert "certificate/adopted_point" not in (r.solver_stats or {}), why


@pytest.mark.usefixtures("python_routes")
def test_a_route_pair_with_no_adoption_is_left_alone(monkeypatch):
    """The route's own verdict stands: it may withhold a certificate for a reason only
    it knows, so a closed pair it reported uncertified is not upgraded here."""
    r = _solve(
        monkeypatch,
        seed=1.0,
        objective=0.0,
        x={"x": np.asarray(0.0), "y": np.asarray(0.0)},
    )
    assert r.objective == pytest.approx(0.0, abs=1e-9)
    assert not r.gap_certified and r.status == "feasible"


@pytest.mark.parametrize("tols,certified", [((1e-4, 1e-6), False), ((1e-4, 1e-2), True)])
@pytest.mark.usefixtures("python_routes")
def test_the_gap_is_judged_at_the_routes_tolerances(monkeypatch, tols, certified):
    """The tolerances the route was judged at decide, not the caller's: the pair is 5e-3
    apart, which only the looser absolute tolerance closes."""
    r = _solve(monkeypatch, bound=-5e-3, _judged_gap_tolerances=tols)
    assert (r.status == "optimal" and r.gap_certified) is certified
    assert ("certificate/adopted_point" in (r.solver_stats or {})) is certified


@pytest.mark.usefixtures("python_routes")
def test_a_point_that_fails_verification_is_not_certified(monkeypatch):
    """The adopted point is verified again before it certifies anything. The second check
    is made to fail, and nothing else changes from the certified case."""
    import discopt.modeling.core as core
    import discopt.validation.feasibility as feas

    real_verify, real_adopt = feas.verify_point, core._adopt_verified_incumbent
    state = {"adopted": False, "refused": 0}

    def _adopt(*args, **kwargs):
        out = real_adopt(*args, **kwargs)
        state["adopted"] = state["adopted"] or bool(out)
        return out

    def _verify(*args, **kwargs):
        verdict = real_verify(*args, **kwargs)
        if state["adopted"]:
            state["refused"] += 1
            return dataclasses.replace(verdict, ok=False, reason="refused by the test")
        return verdict

    monkeypatch.setattr(core, "_adopt_verified_incumbent", _adopt)
    monkeypatch.setattr(feas, "verify_point", _verify)
    r = _solve(monkeypatch)
    assert state["adopted"] and state["refused"] > 0, "the second check never ran"
    assert not r.gap_certified and r.status != "optimal"
    assert "certificate/adopted_point" not in (r.solver_stats or {})
