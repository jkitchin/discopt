"""``DISCOPT_PRESOLVE_APPLY``: solve the substituted model, lift and verify its point.

The route (``discopt/modeling/_presolve_apply.py``) builds the model's Rust repr,
runs the linear substitution to a fixed point, solves the reduced model and maps
the point back through the postsolve chain. These tests pin:

* the flag is default OFF and the route records itself in ``algorithm_route``;
* the lifted point holds every ORIGINAL row and its objective equals the reduced
  one (min and max sense, scalar and vector variables);
* a column that sits inside a nonlinear term is not eliminated by an affine map
  (the dependency-effect fix in ``substitute.rs``), so such a model declines;
* a reduced ``infeasible`` falls back to the original solve;
* a lifted point the original rejects is withheld (#772 guard), not reported.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling import _presolve_apply as PA
from discopt.validation.feasibility import VerifyResult, verify_point

PREFIX = "[presolve-apply"


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setenv(PA.FLAG, "1")


def _flat(m, x):
    return np.concatenate([np.ravel(np.asarray(x[v.name], dtype=float)) for v in m._variables])


def _chain(sense="min"):
    """y and z are defined by linear rows over x and appear only linearly; the
    nonlinearity sits on x alone, so y and z are substituted out."""
    m = dm.Model("chain")
    x = m.continuous("x", lb=-3.0, ub=3.0)
    y = m.continuous("y", lb=-20.0, ub=20.0)
    z = m.continuous("z", shape=(2,), lb=-50.0, ub=50.0)
    m.subject_to(y - 2.0 * x == 1.0)
    m.subject_to(z[0] - y == 0.5)
    m.subject_to(z[1] + 3.0 * x == 2.0)
    m.subject_to(y + z[1] <= 6.0)
    obj = (x - 1.2) ** 2 + 0.1 * y - 0.05 * z[0] + 0.2 * z[1]
    if sense == "min":
        m.minimize(obj)
    else:
        m.maximize(-obj)
    return m


def test_flag_is_default_off(monkeypatch):
    monkeypatch.delenv(PA.FLAG, raising=False)
    assert not PA.apply_enabled()
    r = _chain().solve(time_limit=30)
    assert not str(r.algorithm_route or "").startswith(PREFIX)


@pytest.mark.parametrize("sense", ["min", "max"])
def test_route_fires_and_lifted_point_is_feasible(flag_on, monkeypatch, sense):
    m = _chain(sense)
    on = m.solve(time_limit=30)
    assert str(on.algorithm_route).startswith(PREFIX), on.algorithm_route
    assert on.solver_stats["presolve_apply/columns_after"] < on.solver_stats[
        "presolve_apply/columns_before"
    ]
    assert on.status == "optimal" and on.x is not None
    check = verify_point(m, _flat(m, on.x), with_objective=True)
    assert check.ok, check.reason
    assert check.objective == pytest.approx(on.objective, rel=1e-9, abs=1e-9)

    monkeypatch.setenv(PA.FLAG, "0")
    off = _chain(sense).solve(time_limit=30)
    assert not str(off.algorithm_route or "").startswith(PREFIX)
    assert on.objective == pytest.approx(off.objective, rel=1e-6, abs=1e-6)
    # Each defining row holds at the lifted point.
    x, y, z = (np.asarray(on.x[k], dtype=float) for k in ("x", "y", "z"))
    assert y == pytest.approx(2.0 * x + 1.0, abs=1e-7)
    assert z[0] == pytest.approx(y + 0.5, abs=1e-7)
    assert z[1] == pytest.approx(2.0 - 3.0 * x, abs=1e-7)


def test_nonlinear_column_is_not_eliminated(flag_on):
    """Every column appears in a nonlinear term, so the linear-only rule leaves
    nothing to substitute and the original model is solved as usual."""
    m = dm.Model("nl")
    x = m.continuous("x", lb=0.5, ub=3.0)
    y = m.continuous("y", lb=0.5, ub=7.0)
    m.subject_to(y - 2.0 * x == 1.0)
    m.minimize(x * y + dm.exp(-y))
    r = m.solve(time_limit=30)
    assert not str(r.algorithm_route or "").startswith(PREFIX), r.algorithm_route
    assert r.status == "optimal"


def test_reduced_infeasible_falls_back_to_the_original(flag_on):
    m = dm.Model("inf")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.subject_to(y - x == 5.0)  # y = x + 5 lies outside y's box
    m.minimize((x - 0.3) ** 2 + y)
    r = m.solve(time_limit=30)
    assert r.status == "infeasible"
    assert not str(r.algorithm_route or "").startswith(PREFIX)


def test_lifted_point_rejected_by_the_original_is_withheld(flag_on, monkeypatch):
    import discopt.validation.feasibility as F

    m = _chain()
    real = F.verify_point

    def fail_on_original(model, *a, **k):
        # Only the route's check of the ORIGINAL model fails; the reduced solve's
        # own guards see the real verifier.
        if model is m:
            return VerifyResult(False, None, "forced")
        return real(model, *a, **k)

    monkeypatch.setattr(F, "verify_point", fail_on_original)
    r = m.solve(time_limit=30)
    assert str(r.algorithm_route).startswith(PREFIX)
    assert r.x is None and r.objective is None
    assert r.status == "error" and not r.gap_certified
    assert r.solver_stats["presolve_apply/lifted_point_refused"] == 1.0


def test_declines_declared_logic():
    m = _chain()
    assert PA._decline_reason(m) is None
    m2 = dm.Model("noobj")
    m2.continuous("x", lb=0.0, ub=1.0)
    assert PA._decline_reason(m2) == "no objective"
