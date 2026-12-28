"""Reported bound duals are judged against the box the USER declared (#1037 follow-up).

The solve tightens variable bounds in place and restores them on exit, so the
continuous route's "declared" box was already the working box: on
``nlp_cvx_204_010`` it read ``x in [-1, 1]`` where the user declared the default
+/-9.999e19 box, a 1.8e-9 barrier residue on the default side passed the #1037
check, and the examiner found ``lambda * |x - bound|`` = 1.75e12.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import discopt.solver as solver_mod
import numpy as np
import pytest
from discopt.modeling.core import solve_entry_box


def _rsoc() -> dm.Model:
    m = dm.Model("nlp_cvx_204_010")
    x = m.continuous("x")
    y = m.continuous("y")
    z = m.continuous("z", lb=1e-8)
    m.minimize(-y - x)
    m.subject_to(x**2 / z <= y)
    m.subject_to(x**2 + y**2 <= -z + 1)
    return m


@pytest.mark.usefixtures("python_routes")
def test_entry_box_is_the_declared_box_during_the_solve(monkeypatch):
    m = _rsoc()
    seen = []
    real = solver_mod._solve_continuous

    def spy(model, *a, **k):
        seen.append((solve_entry_box(model), [float(v.ub) for v in model._variables]))
        return real(model, *a, **k)

    monkeypatch.setattr(solver_mod, "_solve_continuous", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.solve()
    assert seen, "the continuous route never ran"
    box, working_ub = seen[0]
    assert box is not None
    np.testing.assert_array_equal(box[1], [9.999e19, 9.999e19, 9.999e19])
    assert working_ub[0] < 1e3  # the working box really was tightened in place
    assert solve_entry_box(m) is None  # nothing leaks past the solve


def test_bound_duals_satisfy_cs_against_the_declared_box():
    m = _rsoc()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve()
    assert r.status == "optimal"
    checks = 0
    for v in m._variables:
        xv = float(np.asarray(r.x[v.name]))
        for duals, bound in ((r.bound_duals_lower, v.lb), (r.bound_duals_upper, v.ub)):
            if duals is None:
                continue
            lam = float(np.asarray(duals[v.name]))
            assert abs(lam) * abs(xv - float(bound)) <= 1e-7, (v.name, lam, bound)
            checks += 1
    assert checks > 0


def _disc_duals(monkeypatch, mu, upper, *, cap=None):
    """``min -x`` on the unit disc at ``x = 1``, inside the declared ``[-2, 2]``: the
    multipliers are 1/2 on the row and 0 on the bounds. ``cap = (rhs, mu)`` adds the row
    ``x <= rhs``. Returns what ``_duals_against_declared_box`` makes of the multipliers,
    and how often it fitted."""
    import discopt._dual_recovery as recovery

    fits = []
    real = recovery.recover_multipliers
    monkeypatch.setattr(
        recovery, "recover_multipliers", lambda *a, **k: fits.append(1) or real(*a, **k)
    )
    m = dm.Model("disc")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    y = m.continuous("y", lb=-2.0, ub=2.0)
    m.minimize(-x)
    m.subject_to(x**2 + y**2 <= 1.0, name="disc")
    duals = {"disc": np.array([mu])}
    if cap is not None:
        m.subject_to(x <= cap[0], name="cap")
        duals["cap"] = np.array([cap[1]])
    zero = {"x": np.zeros(()), "y": np.zeros(())}
    got = solver_mod._duals_against_declared_box(
        model=m,
        evaluator=solver_mod._make_evaluator(m),
        x_flat=np.array([1.0, 0.0]),
        declared_lb=np.full(2, -2.0),
        declared_ub=np.full(2, 2.0),
        solved_lb=np.full(2, -1.0),
        solved_ub=np.full(2, 1.0),
        constraint_duals=duals,
        bound_duals_lower=zero,
        bound_duals_upper={**zero, "x": np.array(upper)},
    )
    return got, len(fits)


def test_residue_on_an_undeclared_bound_is_dropped_without_a_fit(monkeypatch):
    """#2921: the fit took 14 s on ``torsion100`` and ended with no duals, over 1e-12."""
    (rows, lower, upper), fits = _disc_duals(monkeypatch, 0.5 - 1e-7, 2e-7)
    assert fits == 0
    assert float(np.squeeze(rows["disc"])) == 0.5 - 1e-7  # as the backend gave it
    assert float(upper["x"]) == 0.0 and float(lower["x"]) == 0.0


def test_a_multiplier_that_carries_weight_is_still_refitted(monkeypatch):
    (rows, _lower, upper), fits = _disc_duals(monkeypatch, 0.204, 0.592)
    assert fits == 1
    np.testing.assert_allclose(np.squeeze(rows["disc"]), 0.5, atol=1e-6)
    np.testing.assert_allclose(upper["x"], 0.0, atol=1e-9)


@pytest.mark.parametrize("cap", [(1.5, 0.6), (1.0, -0.6)], ids=["slack row", "wrong sign"])
def test_a_row_dual_that_is_not_admissible_is_refitted(cap, monkeypatch):
    """Dropping the residue leaves stationarity met, by row duals that are no multipliers."""
    disc = (1.0 - cap[1]) / 2.0
    (rows, _lower, _upper), fits = _disc_duals(monkeypatch, disc, 2e-7, cap=cap)
    assert fits == 1
    on_disc, on_cap = (float(np.squeeze(rows[name])) for name in ("disc", "cap"))
    assert on_disc >= -1e-9 and on_cap >= -1e-9
    assert abs(on_cap * (1.0 - cap[0])) <= 1e-7
    np.testing.assert_allclose(2.0 * on_disc + on_cap, 1.0, atol=1e-6)


def test_constraint_duals_pack_back_to_the_flat_vector():
    m = dm.Model("pack")
    x = m.continuous("x", lb=0.0, ub=1.0, shape=(3,))
    m.minimize(dm.sum(x))
    m.subject_to(x[0] * x[1] <= 1.0, name="one")
    m.subject_to(x**2 <= 1.0, name="three")
    m.subject_to(x[1] ** 2 + x[2] <= 1.0)
    ev = solver_mod._make_evaluator(m)
    flat = np.arange(1.0, 1.0 + sum(int(k) for k in ev._constraint_flat_sizes))
    named = solver_mod._unpack_constraint_duals(ev, flat)
    np.testing.assert_array_equal(solver_mod._pack_constraint_duals(ev, named), flat)
    assert solver_mod._pack_constraint_duals(ev, None) is None
    named.pop("three")
    assert solver_mod._pack_constraint_duals(ev, named) is None
