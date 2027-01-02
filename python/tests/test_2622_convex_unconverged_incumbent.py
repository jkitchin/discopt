"""An unconverged NLP point must pass the incumbent verifier before it is reported (#2622).

A convex model that is infeasible by a small margin (1e-5 .. 1e-4) takes the
convex-NLP fast path. POUNCE gives up (code 2, ``Infeasible_Problem_Detected``) at
its least-infeasible iterate, whose violation equals the margin. That point passed
the deliberately loose false-primal screen (atol 1e-3), and #1493's promotion then
reported it as ``status="feasible"`` -- an incumbent that
``discopt.validation.feasibility`` rejects by 20-100x its 1e-6 row-scaled tolerance.

Measured on 9f3034f (before the fix), over 11 margins on these three shapes: 7 came back
``feasible`` with a point the verifier rejects; after it, 0. ``solver="amp"``
returned the same point (its convex shortcut calls the same function), and once
the point is withheld it returned a bare ``error``; it now falls through to its
own partitioning loop, which certifies ``infeasible``.

The invariant tested on every case: a returned ``x`` passes ``check_constraints``.
Where the solve is measured to prove infeasibility, that verdict is pinned too.
"""

import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation.feasibility import check_constraints


def _expdisk(eps: float) -> dm.Model:
    # exp(x) + y^2 <= 1 forces x <= 0, contradicting x >= eps.
    m = dm.Model("expdisk")
    x = m.continuous("x", lb=-5, ub=5)
    y = m.continuous("y", lb=-5, ub=5)
    m.subject_to(dm.exp(x) + y * y <= 1)
    m.subject_to(x >= eps)
    m.minimize(x + y)
    return m


def _disk(delta: float) -> dm.Model:
    # max x + z on the unit disk is sqrt(2).
    m = dm.Model("disk")
    x = m.continuous("x", lb=-5, ub=5)
    z = m.continuous("z", lb=-5, ub=5)
    m.subject_to(x * x + z * z <= 1)
    m.subject_to(x + z >= math.sqrt(2.0) + delta)
    m.minimize(x * x - z)
    return m


def _ball(delta: float) -> dm.Model:
    # max sum(v) on the unit 3-ball is sqrt(3).
    m = dm.Model("ball")
    v = m.continuous("v", shape=(3,), lb=-5, ub=5)
    m.subject_to(dm.sum(v * v) <= 1)
    m.subject_to(dm.sum(v) >= math.sqrt(3.0) + delta)
    m.minimize(-v[0])
    return m


def _flat(m: dm.Model, res) -> np.ndarray:
    return np.concatenate(
        [np.atleast_1d(np.asarray(res.x[v.name], dtype=float)).ravel() for v in m._variables]
    )


def _assert_no_unverified_incumbent(m: dm.Model, res) -> None:
    if res.x is None:
        assert res.objective is None
        return
    vr = check_constraints(m, _flat(m, res))
    assert vr.ok, (
        f"status={res.status!r} returned a point the incumbent verifier rejects: {vr.reason}"
    )


def _check_case(name, build, margin, proves):
    m = build(margin)
    res = m.solve(time_limit=60)  # backstop; the slowest case measured 14 s locally
    assert res.status != "feasible", (name, margin, res.status, res.algorithm_route)
    _assert_no_unverified_incumbent(m, res)
    if proves:
        assert res.status == "infeasible", (name, margin, res.status, res.error)
        assert res.gap_certified is True


@pytest.mark.parametrize("margin", [1e-5, 1e-4])
def test_small_margin_infeasible_expdisk_reports_no_false_incumbent(margin):
    _check_case("expdisk", _expdisk, margin, True)


# The disk and ball cases reach the spatial B&B after the withhold (5-14 s on a dev
# machine, ~3x that on CI), so they run in the slow correctness lane.
@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.parametrize(
    "name,build,margin,proves",
    [
        ("disk", _disk, 1e-5, True),
        ("disk", _disk, 1e-4, True),
        ("ball", _ball, 3e-5, False),  # measured "unknown": honest, not pinned
    ],
)
def test_small_margin_infeasible_convex_reports_no_false_incumbent(name, build, margin, proves):
    _check_case(name, build, margin, proves)


def test_withheld_point_is_handed_back_as_last_iterate():
    """The convex single NLP itself withholds the point and keeps it in last_iterate."""
    import time

    from discopt.solver import _solve_continuous

    m = _expdisk(1e-4)
    res = _solve_continuous(m, 20.0, None, time.perf_counter(), "pounce", certify_convex=True)
    assert res.status != "feasible"
    assert res.x is None and res.objective is None
    assert res.last_iterate is not None
    assert res.last_iterate_violation is not None and res.last_iterate_violation > 1e-6


@pytest.mark.parametrize("name,build,margin", [("expdisk", _expdisk, 1e-4), ("disk", _disk, 1e-3)])
def test_amp_falls_through_to_partitioning_and_proves_infeasible(name, build, margin):
    """AMP's convex shortcut no longer ends the solve on a failed NLP with no point."""
    m = build(margin)
    res = m.solve(time_limit=20, solver="amp")
    assert res.status == "infeasible", (name, margin, res.status, res.error)
    _assert_no_unverified_incumbent(m, res)


@pytest.mark.parametrize("solver", [None, "amp"])
def test_feasible_control_still_solves(solver):
    """A feasible twin is unaffected: the gate only removes unverifiable points."""
    m = _disk(-1e-2)
    kw = {} if solver is None else {"solver": solver}
    res = m.solve(time_limit=20, **kw)
    assert res.status == "optimal", (solver, res.status, res.error)
    _assert_no_unverified_incumbent(m, res)


def test_a_point_where_the_objective_has_no_value_is_not_feasible(monkeypatch):
    """Without rows nothing but the objective says that ``asin(x)`` ends at 1: the NLP's start
    in the middle of ``2 <= x <= 3`` came back as ``feasible`` with the objective NaN."""
    from discopt import solver
    from discopt._relax.convexity import rules

    # The look at the domain keeps such a model off this route: without it, as before.
    monkeypatch.setattr(rules, "_DOMAIN_ASKED", frozenset())
    monkeypatch.setattr(solver, "_crate_declines", lambda options: "the Python routes")
    m = dm.Model("no_value")
    x = m.continuous("x", lb=2, ub=3)
    m.minimize(dm.asin(x))
    res = m.solve(time_limit=20)
    assert res.x is None or not res.x, res.x
    assert res.objective is None
    assert res.status not in ("optimal", "feasible")
