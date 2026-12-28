"""A verified point of a constant-objective model is a certified optimum.

Every feasible point of ``min c`` attains ``c``, so the first point
``verify_point`` accepts closes the gap. Before this, a feasibility model whose
search found a point came back ``time_limit``/``feasible``, uncertified: measured
at 30 s on MINLPLib, 27 instances have a constant objective (all ``0``); camcns,
gancns and gastrans135 ended ``time_limit`` with a verified point and
``bound=0.0``, and gastrans582_cold13 given a verified point as
``initial_solution`` ran the full 30 s and returned ``feasible``, no bound.

Three pieces, all in ``Model.solve``:

* ``_certify_constant_objective`` certifies a verified incumbent of a constant
  objective;
* ``_constant_objective_pre_result`` skips the search when a verified point is
  already in hand: the caller's ``initial_solution`` / ``warm_start``, or a
  pre-setup finder's (#2471 early primal, #2469 trivial points and
  heuristics-first);
* a verified caller point is adopted into any result that lacks a better one,
  so it is never dropped (gancns, seeded with its optimum, returned no point).

Controls: a point ``verify_point`` rejects is not certified or adopted, a
non-constant objective is not certified, and a ``0 * x`` objective (constant in
value, not in form) keeps its route.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt import Model
from discopt import solver as solver_mod
from discopt.modeling.core import SolveResult, _scalar_constant_objective

pytestmark = pytest.mark.smoke


def _feasibility_minlp(objective=0.0):
    """A nonconvex MINLP: an integer column and a bilinear equality."""
    m = Model("constobj")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    z = m.integer("z", lb=0, ub=3)
    m.subject_to(x * y == 2.0)
    m.subject_to(x + y + z <= 5.0)
    m.subject_to(z >= 1)
    if callable(objective):
        m.minimize(objective(x, y, z))
    else:
        m.minimize(objective)
    return m


# A point of _feasibility_minlp: x*y = 2, x+y+z = 4 <= 5, z = 1.
_GOOD = {"x": np.array(1.0), "y": np.array(2.0), "z": np.array(1.0)}
# x*y = 1: violates the equality by 1.
_BAD = {"x": np.array(1.0), "y": np.array(1.0), "z": np.array(1.0)}


def _route_returns(monkeypatch, x, status="time_limit", objective=0.0):
    """Replace the route with one that stops at its limit holding ``x``.

    The pre-setup finders are switched off, so the result reaches the certifier
    only through the route (each would otherwise find a point of this model and
    end the solve before it).
    """
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL_EARLY", "0")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")
    calls = []

    def _fake(model, **kw):
        calls.append(1)
        return SolveResult(
            status=status,
            objective=objective,
            x={k: v.copy() for k, v in x.items()},
            wall_time=0.0,
            node_count=1,
        )

    monkeypatch.setattr(solver_mod, "solve_model", _fake)
    # The route replaced is the Python one, so the Rust solver must not answer first.
    monkeypatch.setattr(solver_mod, "_crate_declines", lambda options: "the Python routes")
    return calls


@pytest.mark.parametrize("status", ["time_limit", "feasible", "node_limit"])
@pytest.mark.parametrize("constant", [0.0, -3.5])
def test_verified_point_of_a_constant_objective_is_certified(monkeypatch, status, constant):
    m = _feasibility_minlp(constant)
    calls = _route_returns(monkeypatch, _GOOD, status=status, objective=constant)
    r = m.solve(time_limit=5)
    assert calls, "the route did not run: the result never reached the certifier"
    assert r.status == "optimal", f"status={r.status!r}"
    assert r.gap_certified is True
    assert r.objective == pytest.approx(constant)
    assert r.bound == pytest.approx(constant)
    assert r.gap == pytest.approx(0.0)
    assert r.solver_stats.get("certificate/constant_objective") == 1.0
    assert r.bound_valid is True
    assert r.bound_source == "constant_objective"


def test_maximize_is_certified_too(monkeypatch):
    m = _feasibility_minlp()
    m.maximize(2.0)
    calls = _route_returns(monkeypatch, _GOOD, objective=2.0)
    r = m.solve(time_limit=5)
    assert calls
    assert r.status == "optimal"
    assert r.gap_certified is True
    assert r.objective == pytest.approx(2.0)
    assert r.bound == pytest.approx(2.0)


def test_rejected_point_is_not_certified(monkeypatch):
    m = _feasibility_minlp()
    calls = _route_returns(monkeypatch, _BAD)
    r = m.solve(time_limit=5)
    assert calls
    assert r.status != "optimal"
    assert not r.gap_certified
    assert "certificate/constant_objective" not in (r.solver_stats or {})


def test_non_constant_objective_is_untouched(monkeypatch):
    m = _feasibility_minlp(lambda x, y, z: x + y)
    calls = _route_returns(monkeypatch, _GOOD, objective=3.0)
    r = m.solve(time_limit=5)
    assert calls
    assert r.status == "time_limit"
    assert not r.gap_certified
    assert "certificate/constant_objective" not in (r.solver_stats or {})


def test_detection_is_by_form_not_value():
    """``0 * x`` is constant in value but not a Constant node: not recognised."""
    assert _scalar_constant_objective(_feasibility_minlp(0.0)) == 0.0
    assert _scalar_constant_objective(_feasibility_minlp(lambda x, y, z: 0 * x)) is None
    assert _scalar_constant_objective(_feasibility_minlp(lambda x, y, z: x * y)) is None


def _must_not_run(model, **kw):
    raise AssertionError("solve_model ran although a verified point was in hand")


def test_heuristics_first_point_ends_the_solve(monkeypatch):
    """A verified heuristics-first point on a constant objective: no search."""
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL_EARLY", "0")
    m = _feasibility_minlp()
    flat = np.array([1.0, 2.0, 1.0])
    monkeypatch.setattr(solver_mod, "_heur_first_point", lambda *a, **k: (flat, 0.0, "fake"))
    monkeypatch.setattr(solver_mod, "solve_model", _must_not_run)
    r = m.solve(time_limit=20)
    assert r.status == "optimal"
    assert r.gap_certified is True
    assert r.bound == pytest.approx(0.0)
    assert "constant objective: verified heuristics-first point" in (r.algorithm_route or "")
    assert float(r.x["x"]) * float(r.x["y"]) == pytest.approx(2.0)


def test_early_primal_point_ends_the_solve(monkeypatch):
    """The #2471 pass runs before the phase and skips it when it finds a point."""
    monkeypatch.setattr(solver_mod, "solve_model", _must_not_run)
    r = _feasibility_minlp().solve(time_limit=20)
    assert r.status == "optimal"
    assert r.gap_certified is True
    assert "constant objective: verified" in (r.algorithm_route or "")


def test_heuristics_first_point_does_not_end_a_non_constant_solve(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL_EARLY", "0")
    m = _feasibility_minlp(lambda x, y, z: (x - 2.0) ** 2 + z)
    flat = np.array([1.0, 2.0, 1.0])
    monkeypatch.setattr(solver_mod, "_heur_first_point", lambda *a, **k: (flat, 2.0, "fake"))
    r = m.solve(time_limit=20)
    assert "constant objective: verified" not in (r.algorithm_route or "")


# --- the caller's own point (initial_solution) -----------------------------


def _seed(m, values):
    return {v: values[v.name] for v in m._variables}


def test_verified_initial_solution_ends_a_constant_objective_solve(monkeypatch):
    m = _feasibility_minlp()
    monkeypatch.setattr(solver_mod, "solve_model", _must_not_run)
    r = m.solve(time_limit=20, initial_solution=_seed(m, {"x": 1.0, "y": 2.0, "z": 1.0}))
    assert r.status == "optimal"
    assert r.gap_certified is True
    assert r.bound == pytest.approx(0.0)
    assert r.bound_source == "constant_objective"
    assert "constant objective: verified initial point" in (r.algorithm_route or "")
    assert float(r.x["x"]) * float(r.x["y"]) == pytest.approx(2.0)


def test_rejected_initial_solution_does_not_end_the_solve(monkeypatch):
    m = _feasibility_minlp()
    calls = _route_returns(monkeypatch, _GOOD)
    r = m.solve(time_limit=5, initial_solution=_seed(m, {"x": 1.0, "y": 1.0, "z": 1.0}))
    assert calls, "a seed verify_point rejects must not end the solve"
    assert "verified initial point" not in (r.algorithm_route or "")
    # The route's own verified point is still certified.
    assert r.status == "optimal" and r.gap_certified is True


@pytest.mark.parametrize("objective", [0.0, lambda x, y, z: (x - 2.0) ** 2 + z])
def test_verified_initial_solution_is_never_dropped(monkeypatch, objective):
    """The route ends with no point: the caller's verified point is reported."""
    m = _feasibility_minlp(objective)
    calls = _route_returns(monkeypatch, {}, status="time_limit", objective=None)
    if callable(objective):
        r = m.solve(time_limit=5, initial_solution=_seed(m, {"x": 1.0, "y": 2.0, "z": 1.0}))
        assert calls
        assert r.x, "the verified initial point was dropped from the result"
        assert float(r.x["x"]) * float(r.x["y"]) == pytest.approx(2.0)
        assert r.objective == pytest.approx(2.0)
        assert "verified initial point" in (r.algorithm_route or "")
    else:
        # Constant objective: the seed ends the solve before the route.
        r = m.solve(time_limit=5, initial_solution=_seed(m, {"x": 1.0, "y": 2.0, "z": 1.0}))
        assert not calls
        assert r.x and r.gap_certified is True


def test_rejected_initial_solution_is_not_adopted(monkeypatch):
    m = _feasibility_minlp(lambda x, y, z: (x - 2.0) ** 2 + z)
    _route_returns(monkeypatch, {}, status="time_limit", objective=None)
    r = m.solve(time_limit=5, initial_solution=_seed(m, {"x": 1.0, "y": 1.0, "z": 1.0}))
    assert not r.x


def test_initial_solution_does_not_bypass_an_incumbent_callback():
    """A callback that vetoes every point must see the seed too: no short-circuit,
    no adoption past it (the pre-setup finders' #2471 exclusions)."""
    m = _feasibility_minlp()
    r = m.solve(
        time_limit=5,
        initial_solution=_seed(m, {"x": 1.0, "y": 2.0, "z": 1.0}),
        incumbent_callback=lambda ctx, model, solution: False,
    )
    assert "verified initial point" not in (r.algorithm_route or "")
    assert r.bound_source != "constant_objective"
    assert not r.x
