"""#2896 W6: a point adopted after the route returns can close the gap.

``Model.solve`` adopts verified points found outside the route (the heuristics-first
point, the early seed, the caller's own start) after the route's last certification
test. On MINLPLib tricp the tree stopped at its limit with bound 0 and incumbent 767.7,
the adopted point had objective 0, and the solve reported ``feasible`` with
``objective == bound``. The route is stubbed here so the case does not depend on a
wall clock.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as solver_mod
import numpy as np
import pytest
from discopt.modeling.core import SolveResult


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
        return SolveResult(**fields)

    monkeypatch.setattr(solver_mod, "solve_model", _route)
    r = m.solve(time_limit=20, initial_solution={x: seed, y: 0.0})
    assert calls, "the stubbed route never ran, so the test exercised nothing"
    return r


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("status", ["feasible", "time_limit", "node_limit"])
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
def test_no_certificate_without_a_proved_closed_gap(monkeypatch, why, route):
    r = _solve(monkeypatch, **route)
    assert not r.gap_certified and r.status != "optimal", why
    assert "certificate/adopted_point" not in (r.solver_stats or {}), why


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
