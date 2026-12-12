"""#2492: locks rounding (``heuristics.locks``, key ``locks``, default ON since its
§5 panel).

Every free integer column, most locked first, is fixed at the bound its rows lock
less; Rust FBBT over every row, nonlinear ones included, propagates each fixing, and
a refuted fixing is flipped. The assignment then goes to a sub-NLP. On MINLPLib
gabriel09 (SCIP's first point there comes from its ``locks`` heuristic) this gives a
verified point in the 30 s solve's heuristics phase where no other discopt heuristic
does; the lock point and the clique / shift dives of ``early_primal``, which see only
the linear rows, all leave a sub-NLP that fails.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._relax.locks_rounding import _fix_value, lock_counts, locks_fixing
from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, HEURISTIC_KEYS, SolverTuning
from discopt.validation.feasibility import verify_point


def _flip_model() -> dm.Model:
    """``y`` binary is down-locked twice (``y + w >= 0``, ``y + v >= 0``) and up-locked
    once (``y + x - z <= 0.5``), so its less-locked side is up. Root propagation keeps
    ``y`` in ``{0, 1}``; with ``y = 1`` the chain ``x <= z - 0.5`` and the nonlinear
    ``x^2 == z^2`` (``x, z >= 0``) pins ``x = z = 0.5`` and then breaks ``x <= z - 0.5``,
    so the fixing is refuted only by propagating through the nonlinear row."""
    m = dm.Model("locks_flip")
    x = m.continuous("x", lb=0, ub=1)
    z = m.continuous("z", lb=0, ub=1)
    w = m.continuous("w", lb=0, ub=1)
    v = m.continuous("v", lb=0, ub=1)
    y = m.binary("y")
    m.subject_to(x * x - z * z == 0)
    m.subject_to(y + x - z <= 0.5)
    m.subject_to(y + w >= 0)
    m.subject_to(y + v >= 0)
    m.minimize(x + w + v)
    return m


def _bounds(m):
    ev = H._evaluator(m)
    lb, ub = (np.asarray(b, dtype=np.float64) for b in ev.variable_bounds)
    return ev, lb, ub


def test_key_registered_default_on_with_opt_out(monkeypatch):
    assert "locks" in HEURISTIC_KEYS and "locks" not in DEFAULT_OFF_HEURISTICS
    t = SolverTuning()
    assert t.heuristic_mode("locks") == "auto" and t.heuristic_runs("locks")
    assert not t.with_heuristics({"locks": False}).heuristic_runs("locks")
    monkeypatch.setenv("DISCOPT_HEUR_LOCKS", "0")
    assert not SolverTuning().heuristic_runs("locks")


def test_lock_counts_linear_and_nonlinear():
    m = _flip_model()
    ev, lb, ub = _bounds(m)
    down, up = lock_counts(m, ev, lb, ub)
    # Columns are x, z, w, v, y in declaration order.
    assert (int(down[4]), int(up[4])) == (2, 1)
    # x: the nonlinear row locks it both ways, ``y + x - z <= 0.5`` once more up.
    assert (int(down[0]), int(up[0])) == (1, 2)
    # z: nonlinear both ways, and a < 0 in a row with a finite upper side: down.
    assert (int(down[1]), int(up[1])) == (2, 1)
    # w: a > 0 in a row with a finite lower side -> a down-lock.
    assert (int(down[2]), int(up[2])) == (1, 0)


def test_fix_value_prefers_the_less_locked_bound_and_handles_infinite_bounds():
    assert _fix_value(0.0, 1.0, True) == (1.0, 0.0)
    assert _fix_value(0.0, 1.0, False) == (0.0, 1.0)
    assert _fix_value(-np.inf, np.inf, True) == (0.0, 0.0)
    assert _fix_value(3.0, np.inf, True) == (3.0, 3.0)
    assert _fix_value(-np.inf, -2.0, False) == (-2.0, -2.0)


def test_fixing_flips_what_the_nonlinear_row_refutes():
    m = _flip_model()
    ev, lb, ub = _bounds(m)
    is_int = np.array([False, False, False, False, True])
    fx = locks_fixing(m, ev, lb, ub, is_int)
    assert fx.status == "fixed"
    assert fx.fixed == 1 and fx.flipped == 1
    assert fx.lb[4] == fx.ub[4] == 0.0
    assert fx.propagations >= 3  # start, the refuted y = 1, the kept y = 0


def test_locks_finds_a_verified_point():
    m = _flip_model()
    r = H.locks(m, time_limit=20, deterministic=True)
    assert r.status == "found"
    assert r.stats["flipped"] == 1
    x = H._to_flat(m, r.x, "x")
    assert verify_point(m, x).ok
    assert x[4] == 0.0


def test_locks_declines_without_integers():
    m = dm.Model("cont")
    x = m.continuous("x", lb=0, ub=2)
    m.subject_to(x * x >= 1)
    m.minimize(x)
    assert H.locks(m, time_limit=5).status == "declined"


def test_locks_rejects_unknown_options():
    with pytest.raises(TypeError, match="unknown options"):
        H.locks(_flip_model(), time_limit=5, bogus=1)


def test_phase_runs_locks_unless_switched_off(monkeypatch):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    off = {"locks": False, "undercover": False, "lp_feasibility_pump": False}
    S.HEUR_FIRST_STATS.clear()
    _flip_model().solve(time_limit=20, heuristics=off)
    assert not any(k.startswith("locks:") for k in S.HEUR_FIRST_STATS)
    # Locks runs after LP-only undercover and the LP pump (it must not take the
    # phase from them, #2492 panel): with undercover on, undercover finds the point
    # here and locks never starts.
    S.HEUR_FIRST_STATS.clear()
    _flip_model().solve(time_limit=20)
    assert S.HEUR_FIRST_STATS.get("undercover:found", 0) == 1, dict(S.HEUR_FIRST_STATS)
    assert not any(k.startswith("locks:") for k in S.HEUR_FIRST_STATS)
    S.HEUR_FIRST_STATS.clear()
    r = _flip_model().solve(
        time_limit=20, heuristics={"undercover": False, "lp_feasibility_pump": False}
    )
    assert S.HEUR_FIRST_STATS.get("locks:found", 0) == 1, dict(S.HEUR_FIRST_STATS)
    assert r.objective == pytest.approx(0.0, abs=1e-6)


def _tie_model() -> dm.Model:
    """``y`` binary appears only in the nonlinear row ``x * y <= 1``, so it is locked
    once each way (a tie); both ``y = 0`` and ``y = 1`` survive propagation."""
    m = dm.Model("locks_tie")
    x = m.continuous("x", lb=0, ub=2)
    y = m.binary("y")
    m.subject_to(x * y <= 1)
    m.minimize(x - y)
    return m


def test_tie_up_flag_default_on_with_opt_out(monkeypatch):
    from discopt._relax.locks_rounding import locks_tie_up_enabled

    monkeypatch.delenv("DISCOPT_LOCKS_TIE_UP", raising=False)
    assert locks_tie_up_enabled()
    monkeypatch.setenv("DISCOPT_LOCKS_TIE_UP", "0")
    assert not locks_tie_up_enabled()


@pytest.mark.parametrize("flag, expect", [("0", 0.0), ("1", 1.0)])
def test_a_tie_goes_up_unless_the_flag_is_off(monkeypatch, flag, expect):
    monkeypatch.setenv("DISCOPT_LOCKS_TIE_UP", flag)
    m = _tie_model()
    ev, lb, ub = _bounds(m)
    is_int = np.asarray(H._int_mask(m), bool)
    down, up = lock_counts(m, ev, lb, ub)
    j = int(np.flatnonzero(is_int)[0])
    assert (down[j], up[j]) == (1, 1)
    fx = locks_fixing(m, ev, lb, ub, is_int)
    assert fx.status == "fixed" and fx.ties == 1 and fx.flipped == 0
    assert fx.lb[j] == fx.ub[j] == expect
