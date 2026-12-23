"""#2793: passes for nonlinear rows cost nothing, and change nothing, on linear models."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import nonlinear_bound_tightening as nbt
from discopt._relax import quadratic_cone, soc_rewrite

pytestmark = pytest.mark.unit


def _linear(n=6):
    m = dm.Model("lin")
    x, y = m.continuous("x", shape=(n,), lb=0, ub=9), m.binary("y", shape=(n,))
    for i in range(n):
        m.subject_to(x[i] <= 9 * (1 - y[i]))
    m.subject_to(dm.sum(x) >= 4)
    m.minimize(dm.sum(x) + dm.sum(y))
    return m


def _counted(monkeypatch, module, name):
    calls, real = [], getattr(module, name)

    def fn(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(module, name, fn)
    return calls


def test_no_cone_scan_on_linear_rows(monkeypatch):
    calls = _counted(monkeypatch, quadratic_cone, "cone_candidate")
    m = _linear()
    assert soc_rewrite.rewrite_squared_soc_rows(m) == (m, [])
    assert not calls
    # One quadratic row brings the scan back, and the cone is still found.
    x = m._variables[0]
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= x[2] ** 2)
    new, rows = soc_rewrite.rewrite_squared_soc_rows(m)
    assert len(rows) == 1 and new is not m


def test_negative_powers_only_linearize_rows_that_have_one(monkeypatch):
    m = _linear()
    z = m.continuous("z", lb=0.01, ub=50)
    m.subject_to(4 * z**-2 + m._variables[0][0] <= 1)
    calls = _counted(monkeypatch, nbt, "_linearize_affine_expr")
    lb, ub = np.zeros(13), np.r_[np.full(6, 9.0), np.ones(6), 50.0]
    lb[-1] = 0.01
    meta = nbt._cached_flat_metadata(m)
    lo, up = nbt.NegativePowerBoundsRule().tighten(m, lb, ub, meta)
    assert lo[-1] == pytest.approx(2.0) and np.array_equal(lo[:-1], lb[:-1])
    assert np.array_equal(up, ub)
    assert 0 < len(calls) <= 3


def test_dantzig_wolfe_skips_the_nonlinear_rules_only_on_linear_models(monkeypatch):
    from _dw_models import gap, nonconvex_blocks

    seen, real = [], nbt.tighten_nonlinear_bounds

    def spy(model, lb, ub, rules=nbt.DEFAULT_NONLINEAR_BOUND_RULES, **k):
        seen.append(len(rules))
        return real(model, lb, ub, rules, **k)

    monkeypatch.setattr(nbt, "tighten_nonlinear_bounds", spy)
    assert gap(0).solve(decomposition="dantzig_wolfe", time_limit=30).gap_certified
    assert seen[0] == 0
    seen.clear()
    nonconvex_blocks(0).solve(decomposition="dantzig_wolfe", time_limit=5)
    assert seen[0] == len(nbt.DEFAULT_NONLINEAR_BOUND_RULES)


def test_an_empty_integer_box_is_still_infeasible_at_once():
    m = _linear()
    m.integer("k", lb=1.2, ub=1.8)
    res = m.solve(decomposition="dantzig_wolfe", time_limit=30)
    assert res.status == "infeasible" and res.gap_certified
