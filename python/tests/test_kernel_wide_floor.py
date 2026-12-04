"""``DISCOPT_KERNEL_WIDE_FLOOR``: the kernel producer accepts a wide but finite floor.

``uniform_relax`` refuses the objective bound for three different reasons and now
records which (``_objective_bound_refusal``): ``free_cost`` and ``inf_floor`` mean
the LP may be unbounded below; ``garbage_floor`` (#248) means the box floor is
finite and sound but below ``-1e10``. The flag lets the native kernel producer
accept only the last. ``performance-plan.md`` section 123.5.

The model is ``min x**6 - 10*x**4`` on ``[-1000, 1000]``: the ``x**4`` aux has a
negative cost and range ``[0, 1e12]``, so the floor is about ``-1e13``. Its optimum
is ``-4000/27`` at ``x**2 = 20/3``.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.uniform_relax import build_uniform_relaxation

OPT = -4000.0 / 27.0
BOX = (np.array([-1000.0]), np.array([1000.0]))


def _wide():
    m = dm.Model("wide_floor")
    x = m.continuous("x", lb=-1000.0, ub=1000.0)
    m.minimize(x**6 - 10 * x**4)
    return m


def _relax(m, box):
    return build_uniform_relaxation(m, box=box, skip_separable_floor=True, skip_convex_lift=True)


def test_refusal_reasons():
    rel = _relax(_wide(), BOX)
    assert not rel.model._objective_bound_valid
    assert rel.model._objective_bound_refusal == "garbage_floor"
    assert np.isfinite(rel.model._objective_floor)

    m = dm.Model("free_cost")
    z = m.continuous("z", lb=-np.inf, ub=np.inf)
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.minimize(z + x**2)
    rel = _relax(m, (np.array([-np.inf, 0.0]), np.array([np.inf, 1.0])))
    assert not rel.model._objective_bound_valid
    assert rel.model._objective_bound_refusal == "free_cost"

    m = dm.Model("valid")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    m.minimize(x**4 - x**2)
    rel = _relax(m, (np.array([-2.0]), np.array([2.0])))
    assert rel.model._objective_bound_valid
    assert rel.model._objective_bound_refusal is None


def test_flag_admits_only_the_wide_floor(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_WIDE_FLOOR", "0")
    assert build_spatial_kernel_spec(_wide(), bounds=BOX) is None
    monkeypatch.setenv("DISCOPT_KERNEL_WIDE_FLOOR", "1")
    assert build_spatial_kernel_spec(_wide(), bounds=BOX) is not None


@pytest.mark.parametrize("flag", ["0", "1"])
def test_solve_agrees_on_both_arms(monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_KERNEL_WIDE_FLOOR", flag)
    r = _wide().solve(time_limit=30)
    assert r.algorithm_route.startswith("native-spatial") == (flag == "1")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(OPT, abs=1e-6)
    assert r.bound <= OPT + 1e-9


def test_default_is_on(monkeypatch):
    from discopt._relax.spatial_producer import _wide_floor_enabled

    monkeypatch.delenv("DISCOPT_KERNEL_WIDE_FLOOR", raising=False)
    assert _wide_floor_enabled()
