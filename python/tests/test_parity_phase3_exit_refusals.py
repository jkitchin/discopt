"""Parity phase 3: an exit-gate refusal must not erase what the search proved or held.

The spatial tree accepts an incumbent at the search's 1e-4 row arbiter, and the #1659 exit
gate judges the reported point at 1e-6. ``Model.solve`` withdraws a point the gate
refuses and no repair verifies (#1775 G6.2). Two losses followed from that gap:

- **The proof was lost (ex7_3_6, ``=inf=``).** The root batch was rigorously infeasible.
  The #2436 trivial point violated a row by 6.5e-5, which is inside 1e-4 and outside
  1e-6. It was withdrawn, and the solve reported ``unknown`` instead of a certified
  ``infeasible``. The route now marks ``spatial/root_proved_empty``, and the withdrawal
  reports ``infeasible``.
- **The point was lost (sepasequ_convent).** Incumbents 491.499, 489.082, 483.84 and
  472.95 arrived in turn. The last is below the best known dual bound 481.12 and was
  refused at row 172 by 8.9e-6, so the solve reported no point. The route now keeps the
  best tree incumbent that cleared the exit gate and reports it when the final one is
  refused (``DISCOPT_EXIT_VERIFIED_FALLBACK``, default ON).
"""

from __future__ import annotations

import os
import sys
import warnings

import discopt.modeling as dm
import discopt.solver as SV
import numpy as np
import pytest
from discopt.modeling.core import SolveResult, _withdraw_refused_incumbent

DATA = os.path.join(os.path.dirname(__file__), "data")


def _refused(stats):
    return SolveResult(
        status="feasible",
        objective=0.0,
        x={"x": np.array(0.0)},
        wall_time=1.0,
        node_count=1,
        solver_stats=stats,
    )


@pytest.mark.smoke
def test_withdrawal_after_a_root_emptiness_proof_reports_infeasible():
    r = _refused({"spatial/exit_gate_refused": 1.0, "spatial/root_proved_empty": 1.0})
    r.bound, r.bound_valid, r.bound_source = -1.0, True, "root_relaxation"
    _withdraw_refused_incumbent(r, 10.0, None)
    assert r.x is None and r.objective is None
    assert r.status == "infeasible" and r.gap_certified
    # #1856, #2893: an infeasible model has no dual bound.
    assert r.bound is None and not r.bound_valid and r.bound_source is None


@pytest.mark.smoke
def test_withdrawal_without_a_proof_is_still_unknown():
    r = _refused({"spatial/exit_gate_refused": 1.0})
    _withdraw_refused_incumbent(r, 10.0, None)
    assert r.x is None and r.status == "unknown" and not r.gap_certified


@pytest.mark.smoke
def test_a_repaired_point_wins_over_the_proof():
    """A point the #1537 repair verified is never withdrawn, whatever the route proved."""
    r = _refused(
        {
            "spatial/exit_gate_refused": 1.0,
            "spatial/root_proved_empty": 1.0,
            "certificate/incumbent_repaired": 1.0,
        }
    )
    _withdraw_refused_incumbent(r, 10.0, None)
    assert r.x is not None and r.status == "feasible"


@pytest.mark.slow
@pytest.mark.correctness
def test_ex7_3_6_is_certified_infeasible():
    """MINLPLib ex7_3_6 (``=inf=``): the trivial point used to turn ``infeasible`` into
    ``unknown``. Measured 8 s on a dev machine; the proof is at the root (1 node)."""
    m = dm.from_nl(os.path.join(DATA, "ex7_3_6.nl"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve(time_limit=120)
    stats = r.solver_stats or {}
    assert r.status == "infeasible", (r.status, stats.get("spatial/root_proved_empty"))
    # #2893: and an infeasible model has no dual bound, whichever step proved one.
    assert r.bound is None and not r.bound_valid and r.bound_source is None
    assert r.gap_certified and r.x is None


def _spatial_model():
    m = dm.Model("phase3_fallback")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.subject_to(x * y >= 1)
    m.subject_to(x + y <= 3.5)
    m.minimize(-x * y + 0.3 * x**2 - y)
    return m


def _refuse_first_terminal_verdict(monkeypatch):
    """Refuse only the first exit-gate verdict that ``solve_model``'s terminal block
    takes. The per-iteration recorder judges through ``_passes_exit_gate`` and sees the
    real rows, so it holds the (genuinely feasible) incumbent as the fallback."""
    real = SV._nonlinear_point_excess
    seen = {"terminal": 0, "recorder": 0}

    def excess(ev, x, *a, **k):
        caller = sys._getframe(1).f_code.co_name
        if caller == "_passes_exit_gate":
            if sys._getframe(2).f_code.co_name == "_record_exit_verified_incumbent":
                seen["recorder"] += 1
        elif caller == "solve_model":
            seen["terminal"] += 1
            if seen["terminal"] == 1:
                return 1.0, "row 0 (forced)", 1
        return real(ev, x, *a, **k)

    monkeypatch.setattr(SV, "_nonlinear_point_excess", excess)
    return seen


def _solve(monkeypatch, fallback):
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    monkeypatch.setenv("DISCOPT_INCUMBENT_REPAIR", "0")
    monkeypatch.setenv("DISCOPT_EXIT_VERIFIED_FALLBACK", fallback)
    seen = _refuse_first_terminal_verdict(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _spatial_model().solve(time_limit=30)
    assert seen["terminal"] >= 1, "the exit gate never ran"
    return r, seen


@pytest.mark.usefixtures("python_routes")
@pytest.mark.smoke
def test_refused_final_incumbent_falls_back_to_an_exit_verified_one(monkeypatch):
    r, seen = _solve(monkeypatch, "1")
    assert seen["recorder"] >= 1, "the exit-verified recorder never ran"
    stats = r.solver_stats or {}
    assert stats.get("spatial/exit_verified_fallback") == 1.0, stats
    assert "certificate/incumbent_withdrawn" not in stats
    assert r.x is not None and r.objective is not None
    from discopt.validation.feasibility import verify_point

    m = _spatial_model()
    flat = np.array([float(r.x[v.name]) for v in m._variables])
    assert verify_point(m, flat).ok
    # #2548 review: the tree pruned against the refused point's cutoff, so its bound
    # is not a proof for the fallback point; it is reported, never certified.
    assert not r.gap_certified and r.status != "optimal", (r.status, r.gap_certified)


@pytest.mark.usefixtures("python_routes")
@pytest.mark.smoke
def test_fallback_opt_out_restores_the_withdrawal(monkeypatch):
    r, _ = _solve(monkeypatch, "0")
    stats = r.solver_stats or {}
    assert "spatial/exit_verified_fallback" not in stats
    assert stats.get("certificate/incumbent_withdrawn") == 1.0, stats
    assert r.x is None


@pytest.mark.smoke
@pytest.mark.usefixtures("python_routes")
def test_a_cutoff_emptied_root_is_not_an_infeasibility_proof(monkeypatch):
    """#2548 review: ``node_infeasible_mask`` also holds incumbent-CUTOFF fathoms. A
    warm start that the 1e-4 arbiter accepts (row ``x*y >= 4`` short by 2e-5) but the
    1e-6 exit gate refuses has objective 1.99999, below the true optimum 2 at (2, 2).
    Its cutoff ``x <= 1.99999`` empties the root by FBBT, the point is withdrawn, and
    the branch head reported a certified ``infeasible`` for this feasible model. The
    exit polish (``_solve_node_nlp_kkt``) is made to fail so the point reaches the
    withdrawal, as it does when the NLP cannot repair a point."""
    import types

    from discopt.solvers import SolveStatus

    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    monkeypatch.setenv("DISCOPT_INCUMBENT_REPAIR", "0")
    # FBBT proves x >= 2 and y >= 1, so this model is a geometric program and the
    # #2589 GP route would solve it exactly before the spatial exit gate is reached.
    # The gate is what this test probes, so keep the model on the spatial path.
    monkeypatch.setenv("DISCOPT_GP_IMPLIED_POSITIVITY", "0")
    polish = {"calls": 0}

    def _failed_polish(*a, **k):
        polish["calls"] += 1
        return types.SimpleNamespace(
            status=SolveStatus.ERROR, x=None, objective=None, multipliers=None
        )

    monkeypatch.setattr(SV, "_solve_node_nlp_kkt", _failed_polish)
    m = dm.Model("phase3_cutoff_root")
    x = m.continuous("x", lb=-1.0, ub=4.0)
    y = m.continuous("y", lb=-1.0, ub=2.0)
    m.subject_to(x * y >= 4.0)
    m.minimize(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve(initial_solution={x: 2.0 - 1e-5, y: 2.0}, time_limit=30)
    stats = r.solver_stats or {}
    # The probe fired: the refused point reached the withdrawal.
    assert polish["calls"] >= 1
    assert stats.get("spatial/exit_gate_refused") == 1.0, stats
    assert stats.get("certificate/incumbent_withdrawn") == 1.0, stats
    assert "spatial/root_proved_empty" not in stats, stats
    assert r.status != "infeasible" and not r.gap_certified, (r.status, r.gap_certified)
