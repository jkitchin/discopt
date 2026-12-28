"""MIP dual recovery respects the solve's deadline, and is counted in ``wall_time``.

Dual recovery (re-solve the relaxation with the integers fixed at the incumbent) is
reporting only. On a 125k-column stochastic facility-location MILP that used its
whole 56 s limit it ran 2.0 s past the deadline, and on the Rust MILP route the
reported ``wall_time`` left it out (57.8 s reported, 61.2 s measured).
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import discopt.solver as S
import pytest

SLEEP = 0.6


def test_recovery_is_skipped_with_no_time_left(monkeypatch):
    import discopt.solvers.lp_simplex as lp_simplex

    def must_not_run(*a, **k):
        raise AssertionError("dual-recovery LP ran with no time left")

    monkeypatch.setattr(lp_simplex, "solve_lp", must_not_run)
    for spent in (0.0, -3.0):
        got = S._mip_recover_relaxation_duals(
            None,
            lp_data=None,
            x_flat=None,
            n_orig=0,
            A_ub=None,
            b_ub=None,
            A_eq=None,
            b_eq=None,
            time_limit=spent,
        )
        assert got == (None, None, None)


def _slow_recovery(monkeypatch, calls):
    orig = S._mip_recover_relaxation_duals

    def slow(*a, **k):
        calls.append(k.get("time_limit"))
        time.sleep(SLEEP)
        return orig(*a, **k)

    monkeypatch.setattr(S, "_mip_recover_relaxation_duals", slow)


def _count(monkeypatch, name, calls):
    orig = getattr(S, name)

    def counted(*a, **k):
        calls.append(name)
        return orig(*a, **k)

    monkeypatch.setattr(S, name, counted)


@pytest.mark.usefixtures("python_routes")
def test_rust_milp_route_wall_time_includes_dual_recovery(monkeypatch):
    rec, route = [], []
    _slow_recovery(monkeypatch, rec)
    _count(monkeypatch, "_solve_milp_simplex", route)
    m = dm.Model("milp")
    x = m.integer("x", lb=0, ub=10)
    y = m.integer("y", lb=0, ub=10)
    m.minimize(x + 2 * y)
    m.subject_to(x + y >= 5, name="c1")
    res = m.solve(time_limit=60)
    assert route, "the Rust MILP route did not run"
    assert rec, "dual recovery did not run"
    assert res.status == "optimal"
    assert res.constraint_duals is not None
    assert res.wall_time >= SLEEP


@pytest.mark.usefixtures("python_routes")
def test_miqp_route_wall_time_includes_dual_recovery(monkeypatch, python_routes):
    # The convex-MINLP route takes this model by default; its opt-out reaches the
    # convex MIQP branch and bound.
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    rec, route = [], []
    _slow_recovery(monkeypatch, rec)
    _count(monkeypatch, "_solve_miqp_bb", route)
    m = dm.Model("miqp")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.integer("y", lb=0, ub=10)
    m.minimize((x - 0.5) ** 2 + (y - 2.0) ** 2)
    m.subject_to(x + y >= 5, name="c1")
    res = m.solve(time_limit=60)
    assert route, "the MIQP B&B route did not run"
    assert rec, "dual recovery did not run"
    assert res.status == "optimal"
    assert res.wall_time >= SLEEP
    # rust_time and python_time partition the wall; jax_time is a subset of
    # python_time (discopt._timing), so it is not added a second time.
    assert res.python_time + res.rust_time == pytest.approx(res.wall_time, abs=1e-6)
    assert res.jax_time <= res.python_time + 1e-9


def test_post_solve_guards_are_billed_to_wall_time(monkeypatch):
    """The certificate guards ``Model.solve`` runs after the route returns are part of
    the solve. On a linear model they built the affine evaluator unreported (2.0 s on
    the facility-location MILP above)."""
    calls = []
    orig = dm.Model._withhold_default_box_certificate

    def slow(self, result):
        calls.append(1)
        time.sleep(SLEEP)
        return orig(self, result)

    monkeypatch.setattr(dm.Model, "_withhold_default_box_certificate", slow)
    m = dm.Model("milp")
    x = m.integer("x", lb=0, ub=10)
    y = m.integer("y", lb=0, ub=10)
    m.minimize(x + 2 * y)
    m.subject_to(x + y >= 5, name="c1")
    res = m.solve(time_limit=60)
    assert calls, "the post-solve guard did not run"
    assert res.status == "optimal"
    assert res.wall_time >= SLEEP
