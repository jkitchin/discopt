"""A box clip must not cost a point the exit gate passes.

An NLP can return columns ~1e-12 under a 1e-8 lower bound: inside verify_point's
1e-6 bound tolerance, with the rows feasible. Clipping such a point into its
box can push a row out by more than the 1e-6 exit gate allows, though still
inside the search's 1e-4 test. Two places did that, each enough on its own to
cost the certificate (measured on MINLPLib ``maxmineig2``, optimum 0.3955068972):

* the spatial incumbent funnel (#2483) kept the clipped point because its rows
  passed the 1e-4 arbiter; the tree closed against it at one node, and the exit
  gate then refused it;
* the #1537 E incumbent repair clipped first and then "repaired" the row the
  clip broke, moving 61 columns by up to 0.036 and publishing 0.39617 in place
  of the 0.3955067 the solve had certified.
"""

from __future__ import annotations

import logging
import os

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._affine_evaluator import post_solve_evaluator
from discopt.solver import (
    _infer_constraint_bounds,
    _make_evaluator,
    _project_into_evaluator_box,
    _revert_projection_for_exit_gate,
    _spatial_row_arbiter,
)
from discopt.validation.feasibility import repair_point, verify_point

_DATA = os.path.join(os.path.dirname(__file__), "data")


def _clip_breaks_row_model() -> dm.Model:
    m = dm.Model("clip_breaks_row")
    x = m.continuous("x", lb=1e-8, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.minimize(-y)
    m.subject_to(1000.0 * x + y == 1.0)
    return m


def _funnel_case(objective_on_x: bool):
    """The funnel's inputs for a point 1e-8 under x's bound that the clip breaks.

    With ``objective_on_x`` the objective is ``x`` itself, so the out-of-box
    point buys 1e-8 of objective per unit coefficient; scaled by 1e3 here it
    buys 1e-5, past the 1e-6 absolute gap tolerance.
    """
    m = _clip_breaks_row_model()
    if objective_on_x:
        x, y = m._variables
        m.minimize(1000.0 * x - 1e-3 * y)
    ev = _make_evaluator(m)
    cl, cu = _infer_constraint_bounds(m, ev)
    arb = _spatial_row_arbiter(ev, cl, cu, None, None)
    x0 = np.array([1e-12, 1.0 - 1e-9])
    obj0 = float(ev.evaluate_objective(x0))
    xp, objp = _project_into_evaluator_box(ev, x0, obj0)
    assert xp is not x0, "the fixture point must lie outside the box"
    return arb, xp, objp, x0, obj0


def test_funnel_reverts_a_projection_that_costs_the_exit_gate():
    """maxmineig2's case: the objective does not see the excursion."""
    arb, xp, objp, x0, obj0 = _funnel_case(objective_on_x=False)
    assert abs(objp - obj0) <= 1e-9
    assert _revert_projection_for_exit_gate(arb, xp, objp, x0, obj0, 1e-6)


def test_funnel_keeps_the_projection_when_the_excursion_buys_objective():
    """#2483's class: reverting would let the tree cap its bound at an objective
    priced outside the box, so the projection stands (and is judged as it is)."""
    arb, xp, objp, x0, obj0 = _funnel_case(objective_on_x=True)
    assert obj0 < objp - 1e-6, (obj0, objp)
    assert not _revert_projection_for_exit_gate(arb, xp, objp, x0, obj0, 1e-6)


def test_funnel_keeps_a_projection_the_exit_gate_accepts():
    m = _clip_breaks_row_model()
    ev = _make_evaluator(m)
    cl, cu = _infer_constraint_bounds(m, ev)
    arb = _spatial_row_arbiter(ev, cl, cu, None, None)
    x0 = np.array([1e-8 - 1e-12, 1.0 - 1e-5 + 1e-9])  # clip moves x by 1e-12
    obj0 = float(ev.evaluate_objective(x0))
    xp, objp = _project_into_evaluator_box(ev, x0, obj0)
    assert not _revert_projection_for_exit_gate(arb, xp, objp, x0, obj0, 1e-6)


def test_repair_does_not_repair_a_row_only_its_clip_broke():
    m = _clip_breaks_row_model()
    # x 1e-8 under its bound (inside the 1e-6 bound tolerance); the row holds
    # to 1e-15. Clipped to x = 1e-8 the row is 1e-5 out.
    x0 = np.array([1e-12, 1.0 - 1e-9])
    assert verify_point(m, x0, with_objective=True).ok
    clipped = np.array([1e-8, x0[1]])
    assert not verify_point(m, clipped).ok, "the fixture must have the clip break the row"

    ev = post_solve_evaluator(m)
    rep = repair_point(m, x0, evaluator=ev, variables=list(m._variables))
    out = x0 if rep.x is None else rep.x
    assert np.max(np.abs(out - x0)) <= 1e-9, (
        f"the repair moved the point to {out!r} ({rep.reason!r}); only the clip "
        "into the box violated a row, so there was nothing of the solver's to repair"
    )
    assert verify_point(m, out, with_objective=True).ok


def test_repair_still_repairs_the_solvers_own_residual_in_the_box():
    """The case #1537 E exists for is unchanged: an in-box point whose row
    residual is the solver's own is moved onto the row."""
    m = _clip_breaks_row_model()
    x0 = np.array([0.5e-3, 0.5 + 5e-7])  # in the box, row 5e-7 out
    ev = post_solve_evaluator(m)
    rep = repair_point(m, x0, evaluator=ev, variables=list(m._variables))
    assert rep.x is not None, rep.reason
    assert abs(1000.0 * rep.x[0] + rep.x[1] - 1.0) <= 1e-12
    assert np.all(rep.x >= np.array([1e-8, 0.0])) and np.all(rep.x <= np.array([1.0, 2.0]))


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.parametrize("route", ["kernel", "python"])
def test_maxmineig2_is_certified_at_its_optimum(route, caplog, monkeypatch):
    """The instance the defect was measured on; either fix alone leaves it
    ``feasible`` at 0.39617 with gap 1.7e-3.

    #2649: since #2593 root OBBT tightens this box, which is infeasible in exact
    arithmetic and feasible to ~1e-8. Two routes failed on it:

    * ``kernel`` (the default): the native kernel's root LP is empty only within
      the feasibility tolerance, its Farkas ray certified, and the kernel reported
      the root infeasible and handed the solve to the Python tree. The kernel's
      tolerance-robust Farkas rule bounds that root instead. Since #2715 the
      undercover sub-MIP on HiGHS seeds the kernel at 0.40455, not at the optimum,
      so the root no longer closes and the cutoff OBBT runs. Both children of the
      root were then fathomed by exact Farkas rays over boxes empty only within
      tolerance, and the kernel exited ``optimal`` at 0.39737 with that bound
      (performance-plan section 189). The tolerance-robust verdict now applies at
      every node (``DISCOPT_KERNEL_FARKAS_ROBUST_ALL_NODES``), and the kernel finds
      and certifies the optimum itself.
    * ``python`` (kernel off): every seed the NLP-relaxation pump solved over the
      tightened box ended at 0.697 or worse (``feasible`` at the 60 s limit). The
      pump's pre-OBBT seed supplies the optimum, the root gap closes, and the
      incumbent-cutoff OBBT is not launched after it."""
    import discopt._relax.obbt as obbt_mod
    import discopt.solver as S
    from discopt.modeling.core import from_nl

    if route == "python":
        monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
        S.PUMP_PRE_OBBT_STATS.clear()
    cutoff_calls = []
    _orig_obbt = obbt_mod.obbt_tighten_root

    def _spy(*a, **k):
        if k.get("incumbent_cutoff") is not None:
            cutoff_calls.append(k["incumbent_cutoff"])
        return _orig_obbt(*a, **k)

    monkeypatch.setattr(obbt_mod, "obbt_tighten_root", _spy)
    m = from_nl(os.path.join(_DATA, "maxmineig2_box.nl"))
    with caplog.at_level(logging.INFO, logger="discopt.solver"):
        r = m.solve(time_limit=60)
    msgs = [rec.getMessage() for rec in caplog.records]
    if route == "kernel":
        assert not any("root LP infeasible" in t for t in msgs), "kernel fathomed its root"
        assert any("native spatial kernel (#764) exited optimal" in t for t in msgs), msgs[-5:]
    else:
        assert any("pump (pre-OBBT box) found incumbent" in t for t in msgs), (
            "the pre-OBBT seed did not supply an incumbent"
        )
        # Started from the pre-OBBT box's own LP point, which does not depend on how
        # far the time-boxed root OBBT got (from the tightened root's LP point the
        # seed ended at 0.697 or 0.526 when OBBT got less far), and budgeted by
        # iterations, not a 3 s wall cap a loaded worker misses.
        assert S.PUMP_PRE_OBBT_STATS["pre_box_lp_start"] == 1, dict(S.PUMP_PRE_OBBT_STATS)
    if route == "python":
        assert cutoff_calls == [], cutoff_calls
    ref = 0.3955068972
    tol = 1e-6 + 1e-4 * abs(ref)
    # Soundness holds on every run: no bound above the optimum, no incumbent below it.
    assert r.bound is None or r.bound <= ref + tol, r.bound
    assert r.objective is None or r.objective >= ref - tol, r.objective
    assert r.status == "optimal" and r.gap_certified, (r.status, r.gap, r.objective)
    assert r.objective is not None
    assert abs(r.objective - ref) <= tol, r.objective
    assert r.bound is not None and r.bound <= r.objective + 1e-9
    fresh = from_nl(os.path.join(_DATA, "maxmineig2_box.nl"))
    flat = np.concatenate(
        [np.atleast_1d(np.asarray(r.x[v.name], float)).ravel() for v in fresh._variables]
    )
    assert verify_point(fresh, flat, with_objective=True).ok
