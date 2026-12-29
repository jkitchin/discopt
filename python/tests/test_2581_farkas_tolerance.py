"""#2581: an emptiness proof must hold beyond the feasibility tolerance.

MINLPLib ``maxmineig2`` is infeasible in exact arithmetic -- two of its rows sum
to ``x199 <= 0`` while ``x199 = x99 + (nonnegative products)`` and ``x99 >= 1e-8``
-- and feasible to ~1e-8, with optimum 0.3955068972. Once root FBBT derives
``x199 >= 1.09e-8`` (which it does since the #2581 node-space repr fix), every
node LP is exactly empty, and the in-house simplex verified a Farkas ray with
margin ``g0 = 8.7e-8`` that fathomed the root. Depending on timing the solve
then ended ``time_limit`` with no bound or ``infeasible``, on a model discopt
also reports optimal at 0.3955 with points its own 1e-6 check accepts.

A Farkas fathom now has to prove the box empty after widening it by
``_FARKAS_ROBUST_TOL`` (1e-8, relative; the measurement that bracketed it is in
its comment), and a node that is empty only within that tolerance is bounded over
the widened box instead of being left without a bound.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import rerun_with_env
from discopt.solvers import milp_simplex as MS

_DATA = os.path.join(os.path.dirname(__file__), "data")


def _one_var_lp(delta: float):
    """Std form of ``x in [0, 1]`` and ``x >= 1 + delta`` (row ``-x + s = -(1+delta)``)."""
    a_std = np.array([[-1.0, 1.0]])
    b = np.array([-(1.0 + delta)])
    lb = np.array([0.0, 0.0])
    ub = np.array([1.0, 1e20])
    return a_std, b, lb, ub


@pytest.mark.parametrize("ray", [np.array([1.0]), np.array([-1.0])])
def test_tiny_margin_ray_is_not_a_proof(monkeypatch, ray):
    """Empty by 1e-9: certified on the exact box, declined within tolerance."""
    a_std, b, lb, ub = _one_var_lp(1e-9)
    monkeypatch.setenv("DISCOPT_FARKAS_ROBUST_MARGIN", "0")
    exact = MS._farkas_certified_std(ray, a_std, b, lb, ub)
    monkeypatch.setenv("DISCOPT_FARKAS_ROBUST_MARGIN", "1")
    MS.FARKAS_OUTCOMES.clear()
    robust = MS._farkas_certified_std(ray, a_std, b, lb, ub)
    assert exact is True
    assert robust is False
    assert MS.FARKAS_OUTCOMES["declined_within_tolerance"] == 1


def test_real_margin_ray_is_still_a_proof(monkeypatch):
    """Empty by 0.5: the robust check certifies it too."""
    a_std, b, lb, ub = _one_var_lp(0.5)
    monkeypatch.setenv("DISCOPT_FARKAS_ROBUST_MARGIN", "1")
    MS.FARKAS_OUTCOMES.clear()
    assert MS._farkas_certified_std(np.array([1.0]), a_std, b, lb, ub) is True
    assert MS.FARKAS_OUTCOMES["certified"] == 1


def test_widened_box_only_loosens():
    a_std, b, lb, ub = _one_var_lp(0.0)
    w_lb, w_ub = MS._farkas_widened_box(a_std, b, lb, ub)
    assert np.all(w_lb <= lb) and np.all(w_ub >= ub)
    tol = MS._FARKAS_ROBUST_TOL
    # The 1e20 sentinel stays the sentinel; finite sides move by tol * max(1, |v|).
    assert w_ub[1] == 1e20
    assert w_ub[0] == pytest.approx(1.0 + tol, rel=0, abs=1e-15)
    # The slack column (row 0) widens by tol * max(1, |b_0|).
    assert w_lb[1] == pytest.approx(-tol, rel=0, abs=1e-15)


def test_one_sided_column_widens_by_its_own_bound():
    """An open side (the 1e20 sentinel) must not scale the finite side's pad.

    The first version padded by ``max(|lb|, |ub|)``, so ``x0 in [2, 1e20]`` had its
    lower bound moved by 1e12, and the certificate of ``x0 >= 2, x0 + s = 1`` (empty
    by a margin of 1) was declined.
    """
    a_std = sp.csr_matrix(np.array([[1.0, 1.0]]))
    b = np.array([1.0])
    lb = np.array([2.0, 0.0])
    ub = np.array([1e20, 1e20])
    w_lb, w_ub = MS._farkas_widened_box(a_std, b, lb, ub)
    tol = MS._FARKAS_ROBUST_TOL
    assert w_lb[0] == pytest.approx(2.0 - 2.0 * tol, rel=0, abs=1e-15)
    assert w_ub[0] == 1e20
    assert MS._farkas_certified_std(np.array([1.0]), a_std, b, lb, ub) is True


@pytest.mark.slow
@pytest.mark.correctness
def test_maxmineig2_certifies_within_tolerance(monkeypatch, request):
    """The regression: no bound at all before; the oracle-consistent optimum now.

    The primal's pivot refusal (#2894) is pinned off, as in the other tests that are older
    than it: with it the LPs of this route take about 25 times as long (it refuses six
    columns per pivot here), and 17 rays are declined instead of 25."""
    if rerun_with_env(request, {"DISCOPT_LP_PRIMAL_PIVOT_REFUSAL": "0"}):
        return
    from discopt._relax import obbt
    from discopt.modeling.core import from_nl

    monkeypatch.setenv("DISCOPT_FARKAS_ROBUST_MARGIN", "1")
    # The Python LP route is what this test pins. Since #2649 the native kernel
    # applies the same rule and solves maxmineig2 itself, so the Python node LPs
    # never run by default (that route: test_box_clip_exit_gate).
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    # Root OBBT tightens four columns, once. The rays are declined at the nodes, after it.
    # Under ``deterministic`` OBBT has no clock of its own, and here it took the whole
    # limit (400 LPs, 90 s): the relaxation is empty by 1e-8, so its LPs are as hard as
    # LPs get. With four columns: 8 s, the same incumbent and the same 25 declines as
    # with three full sweeps (measured 2026-12-28; docs/dev/performance-plan.md §289).
    full_obbt, tightened = obbt.obbt_tighten_root, []

    def _four_columns(*args, **kwargs):
        res = full_obbt(*args, **{**kwargs, "rounds": 1, "top_k": 4})
        tightened.append(res.n_tightened)
        return res

    monkeypatch.setattr(obbt, "obbt_tighten_root", _four_columns)
    MS.FARKAS_OUTCOMES.clear()
    m = from_nl(os.path.join(_DATA, "maxmineig2_box.nl"))
    r = m.solve(time_limit=120.0, max_nodes=50, deterministic=True)
    opt = 0.3955068972  # minlplib.solu
    # The probe fired: the root's exact-but-not-robust rays were declined.
    assert MS.FARKAS_OUTCOMES["declined_within_tolerance"] > 0
    assert tightened and tightened[0] > 0
    assert r.status == "optimal"
    assert r.bound is not None and r.bound <= opt + 1e-6
    # Optimal to the solve's own certificate (default relative gap 1e-4), not
    # tighter: since #2649 the incumbent comes from the pre-OBBT pump seed, whose
    # point verifies at 0.3955288 (5.5e-5 relative above the optimum). The
    # 0.3955070 this test saw before came from a start that only worked when root
    # OBBT finished tightening (0.697 with fewer bounds tightened).
    assert r.gap_certified
    assert r.objective is not None
    assert opt - 1e-6 <= r.objective <= opt + 1e-4 * abs(opt)
