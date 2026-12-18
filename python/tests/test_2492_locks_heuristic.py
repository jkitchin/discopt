"""#2492 class A: SCIP's locks heuristic (``heur_locks.c``) over the Rust fixing loop.

Standalone at 15 s on the #2492 instances it finds verified points on gabriel09
(1.98 s), portfol_robust200_03 (2.72 s), crudeoil_lee3_07 and transswitch0039r,
where the heuristics-first phase had none on the first two.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._relax import locks_heuristic as LH
from discopt._relax import primal_heuristics as PH
from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, HEURISTIC_KEYS
from discopt.solvers.nlp_ipopt import _infer_constraint_bounds
from discopt.validation.feasibility import verify_point


def _cover_model():
    """``y0 + y1 + y2 >= 2`` (every binary locked down), ``x**2 >= y0`` (``y0`` locked
    up by a nonlinear row), ``x <= 0.5`` (so ``y0 = 1`` has no point: ``x**2 <= 0.25``).
    Locks: ``y0`` up 1 down 1, ``y1``/``y2`` down 1 up 0."""
    m = dm.Model("cover")
    y = [m.binary(f"y{i}") for i in range(3)]
    x = m.continuous("x", lb=0.0, ub=0.5)
    m.subject_to(y[0] + y[1] + y[2] >= 2)
    m.subject_to(x * x >= y[0])
    m.minimize(x + y[0] + y[1] + y[2])
    return m


def test_rounding_locks_signs():
    m = _cover_model()
    ev = PH.cached_evaluator(m)
    lb, ub = (np.asarray(a, float) for a in PH._get_variable_bounds(m))
    cl, cu = (np.asarray(a, float) for a in _infer_constraint_bounds(ev))
    up, down = LH.rounding_locks(ev, lb, ub, cl, cu)
    # y0: down from the cover row, up from the nonlinear row (entry -1, lower side).
    assert (up[0], down[0]) == (1, 1)
    assert (up[1], down[1]) == (0, 1)
    assert (up[2], down[2]) == (0, 1)
    # x: entry 2x > 0 on a row with a lower side locks it down only.
    assert (up[3], down[3]) == (0, 1)


def test_fixing_plan_is_scips_rule():
    up = np.array([1, 0, 0, 2, 1])
    down = np.array([1, 1, 3, 0, 1])
    grad = np.array([1.0, 1.0, 1.0, 1.0, -1.0])
    cols, vals, prop = LH.fixing_plan(up, down, grad, np.array([0, 1, 2, 3, 4]))
    # Descending total locks, stable: 2 (3), then 0, 3, 4 (2), then 1 (1).
    assert list(cols) == [2, 0, 3, 4, 1]
    by_col = dict(zip(cols.tolist(), vals.tolist()))
    assert by_col[2] == 1.0  # more down locks -> up
    assert by_col[3] == 0.0  # more up locks -> down
    assert by_col[1] == 1.0
    assert by_col[4] == 1.0  # tie, objective coefficient <= 0 -> 1
    # Propagate only after a fixing with locks in its direction.
    pr = dict(zip(cols.tolist(), prop.tolist()))
    assert pr[2] is False and pr[3] is False and pr[4] is True
    # The tie at a positive coefficient is SCIP's seeded draw: same seed, same value.
    again = LH.fixing_plan(up, down, grad, np.array([0, 1, 2, 3, 4]))
    assert np.array_equal(vals, again[1])


def test_locks_finds_a_verified_point():
    """Root propagation fixes ``y0 = 0`` (``x**2 <= 0.25``), the cover row then needs
    ``y1 = y2 = 1``, which the locks rule picks; the sub-NLP completes ``x``. (The
    flip on a refuted fixing is covered by the Rust ``lock_fixings`` tests.)"""
    m = _cover_model()
    r = H.locks(m, time_limit=20.0, deterministic=True)
    assert r.status == "found", r.reason
    assert r.verified and verify_point(m, r.x_flat).ok
    assert np.allclose(r.x_flat[:3], [0.0, 1.0, 1.0])
    assert r.stats["stop"] == "found"
    assert r.stats["fix_fixed"] + r.stats["fix_already_fixed"] >= 1


def test_dead_end_returns_no_point():
    m = dm.Model("dead")
    y = [m.binary(f"y{i}") for i in range(2)]
    x = m.continuous("x", lb=0.0, ub=0.5)
    m.subject_to(y[0] + y[1] >= 1)
    m.subject_to(x * x >= y[0] + y[1])  # needs y0 + y1 <= 0.25: no point
    m.minimize(x)
    r = H.locks(m, time_limit=10.0, deterministic=True)
    assert r.status == "not_found"
    assert r.stats["stop"] == "cutoff"


def test_declines_without_binaries():
    m = dm.Model("cont")
    x = m.continuous("x", lb=0.0, ub=2.0)
    m.subject_to(x * x >= 1)
    m.minimize(x)
    r = H.locks(m, time_limit=5.0)
    assert r.status == "declined"


def test_registered_default_on():
    assert "locks" in HEURISTIC_KEYS
    assert "locks" not in DEFAULT_OFF_HEURISTICS


@pytest.mark.parametrize("mode", ["auto", "on", "off"])
def test_phase_runs_locks_unless_switched_off(mode):
    import time

    from discopt import solver as S
    from discopt import solver_tuning

    S.HEUR_FIRST_STATS.clear()
    m = _cover_model()
    tok = solver_tuning.set_current(solver_tuning.current().with_heuristics({"locks": mode}))
    try:
        t0 = time.perf_counter()
        got = S._heur_first_run(m, 10.0, t0, t0 + 10.0)
    finally:
        solver_tuning.reset_current(tok)
    ran = any(k.startswith("locks:") for k in S.HEUR_FIRST_STATS)
    if mode != "off":
        assert ran
        assert got is not None and got[2] == "locks"
        assert verify_point(m, got[0]).ok
    else:
        assert not ran
