"""#2894: a squared cone whose head is signed by a linear row, and a point box read lazily.

MINLPLib ``nd_netgen`` writes ``c x**2 + y**2 <= z**2`` with ``z`` free and
``z = (s + b) / 2``, ``s, b >= 0``. The norm-form rewrite (#1933) read the sign of ``z``
from the box alone, left the 3,000 cones as written, and the solve ended with no bound.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.convexity.interval_ad import interval_hessian
from discopt._relax.soc_rewrite import rewrite_squared_soc_rows
from discopt.solvers.convex_node_bound import _point_box

pytestmark = pytest.mark.smoke

FLAG = "DISCOPT_SOC_ROW_SIGN"


def _netgen(kind: str = "eq", s_lb: float = 0.0):
    """One arc of the class: ``3 x**2 + y**2 <= z**2``, ``z`` signed by a linear row."""
    m = dm.Model("arc")
    x = m.continuous("x", lb=0, ub=10)
    s = m.continuous("s", lb=s_lb, ub=1e20)
    y = m.continuous("y", lb=-1e20, ub=1e20)
    z = m.continuous("z", lb=-1e20, ub=1e20)
    b = m.binary("b")
    m.subject_to(3 * x**2 + y**2 - z**2 <= 0)
    if kind == "eq":
        m.subject_to(-z + 0.5 * s + 0.5 * b == 0)
    elif kind == "ge":
        m.subject_to(z - 0.5 * s - 0.5 * b >= 0)
    elif kind == "le":
        m.subject_to(-z + 0.5 * s + 0.5 * b <= 0)
    else:  # an upper bound on z: no sign
        m.subject_to(z - 0.5 * s - 0.5 * b <= 0)
    m.subject_to(-y + 0.5 * s - 0.5 * b == 0)
    m.subject_to(x >= 2)
    m.minimize(s + 5 * b)
    return m


@pytest.mark.parametrize("kind", ["eq", "ge", "le"])
def test_a_linear_row_signs_the_cone(monkeypatch, kind):
    monkeypatch.delenv(FLAG, raising=False)
    m = _netgen(kind)
    new, rows = rewrite_squared_soc_rows(m, generic=False)
    assert [(r.index, r.form, r.generic) for r in rows] == [(0, "squared", False)]
    assert new._constraints[1:] == m._constraints[1:]
    monkeypatch.setenv(FLAG, "0")
    assert rewrite_squared_soc_rows(m, generic=False) == (m, [])


@pytest.mark.parametrize("m", [_netgen("upper"), _netgen("eq", s_lb=-1.0)], ids=["upper", "neg"])
def test_an_unsigned_head_is_left_alone(monkeypatch, m):
    """Without a proof of ``z >= 0`` the row is two sheets, and the norm form drops one."""
    monkeypatch.delenv(FLAG, raising=False)
    assert rewrite_squared_soc_rows(m, generic=False) == (m, [])


def test_the_other_sheet_is_not_cut_off(monkeypatch):
    """``z = s / 2`` with ``s`` in [-8, 1]: the optimum is on the sheet ``z < 0``."""
    monkeypatch.delenv(FLAG, raising=False)
    m = dm.Model("two_sheets")
    x = m.continuous("x", lb=2, ub=10)
    s = m.continuous("s", lb=-8, ub=1)
    z = m.continuous("z", lb=-1e20, ub=1e20)
    b = m.binary("b")
    m.subject_to(x**2 - z**2 <= 0)
    m.subject_to(-z + 0.5 * s == 0)
    m.minimize(x + 0.1 * b - 0.01 * s)
    r = m.solve(time_limit=20)
    # s <= -4 is forced by |z| >= 2, so x = 2, s = -4.
    assert r.objective == pytest.approx(2.04, abs=1e-4)
    assert r.bound is None or r.bound <= 2.04 + 1e-6


@pytest.mark.requires_rust_solver
def test_the_rust_solver_proves_the_model_convex_by_itself():
    """``z`` has no bounds (given as 1e20): the linear rows sign it, once they are read so."""
    r = _netgen().solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified, r.status
    assert r.objective == pytest.approx(17.0, abs=1e-3)
    assert r.bound <= 17.0 + 1e-4
    assert r.algorithm_route.startswith("rust-convex"), r.algorithm_route


@pytest.mark.usefixtures("python_routes")
def test_the_solve_takes_the_convex_route_and_is_right(monkeypatch):
    # b = 0: 12 + s**2/4 <= s**2/4 is empty, so b = 1 and s >= 12.
    for on in ("1", "0"):
        monkeypatch.setenv(FLAG, on)
        # The generic detector proves this one small cone too; it is what a large
        # model cannot afford.
        monkeypatch.setenv("DISCOPT_QUAD_CONE_DETECT", "0")
        # #2892 closes open factor bounds first, which signs this head by its box.
        monkeypatch.setenv("DISCOPT_OPEN_FACTOR_BOUNDS", "0")
        r = _netgen().solve(time_limit=30)
        assert r.status == "optimal" and r.gap_certified, r.status
        assert r.objective == pytest.approx(17.0, abs=1e-3)
        assert r.bound <= 17.0 + 1e-4
        assert ("certified convex" in (r.algorithm_route or "")) is (on == "1"), r.algorithm_route


def test_a_multi_term_head_asks_only_about_its_open_variables(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    m = dm.Model("sum_head")
    x = m.continuous("x", lb=0, ub=10)
    u = m.continuous("u", lb=0, ub=3)
    z = m.continuous("z", lb=-1e20, ub=1e20)
    m.subject_to(x**2 - (z + u - 1) ** 2 <= 0)
    m.subject_to(2 * z - u >= 2)  # z >= 1
    m.minimize(z - x)
    assert len(rewrite_squared_soc_rows(m, generic=False)[1]) == 1


def test_point_box_builds_only_what_is_read():
    m = _netgen()
    xh = np.arange(1.0, 6.0)
    box = _point_box(m, xh)
    assert box and len(box) == 0  # true while empty: ``box or {}`` must keep it
    ad = interval_hessian(m._constraints[0].body, m, box, compact=True)
    # 3 * 1 + 3**2 - 4**2, at the point and not on the declared box.
    assert float(ad.value.lo) <= -4.0 <= float(ad.value.hi)
    assert math.isclose(float(ad.value.lo), float(ad.value.hi), abs_tol=1e-9)
    assert {v.name for v in box} == {"x", "y", "z"}
    assert _netgen()._variables[0] not in box  # another model's variable
    fresh, v0 = _point_box(m, xh), m._variables[0]
    assert float(fresh.get(v0).lo) == 1.0 and fresh.get(_netgen()._variables[0]) is None
    with pytest.raises(KeyError):
        box[_netgen()._variables[0]]
    assert _point_box(m, xh[:-1]) is None
