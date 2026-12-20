"""#2691: implied-bound propagation indexed the per-BLOCK bounds by flat offset.

After a two-element vector, scalar ``x`` (block 1, offset 2) read and wrote
block 2 (``y``); ``x <= 2`` became ``y <= 2`` and opt-in propagation certified 4
instead of 12.
"""

import discopt._rust as R
import pytest
from discopt import Model


def _bounds(model):
    _, st = R.model_to_repr(model).presolve(passes=["implied_bounds"])
    return tuple(st["bounds_lo"]), tuple(st["bounds_hi"])


def _base(ylb=0.0):
    m = Model()
    m.continuous("v", shape=2, lb=0, ub=1)
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=ylb, ub=10)
    return m, x, y


def test_x_row_tightens_x_only():
    m, x, y = _base()
    m.subject_to(x <= 2)
    m.maximize(y)
    assert _bounds(m)[1] == (1.0, 2.0, 10.0)


def test_y_row_tightens_y():
    m, x, y = _base()
    m.subject_to(y <= 2)
    m.maximize(y)
    assert _bounds(m)[1] == (1.0, 10.0, 2.0)


def test_box_stays_feasible():
    m, x, y = _base(ylb=3.0)
    m.subject_to(x <= 2)
    m.maximize(y)
    lo, hi = _bounds(m)
    assert all(a <= b for a, b in zip(lo, hi))
    assert hi == (1.0, 2.0, 10.0)


def test_reads_use_the_right_block():
    m = Model()
    a = m.continuous("a", lb=0, ub=10)
    m.continuous("v", shape=2, lb=0, ub=1)
    x = m.continuous("x", lb=0, ub=10)
    m.continuous("y", lb=9, ub=10)
    m.subject_to(a + x <= 10)
    m.maximize(a)
    lo, hi = _bounds(m)
    assert hi[0] == 10.0 and lo[2] == 0.0  # a = 10, x = 0 survives


@pytest.mark.parametrize("width", [2, 1])
@pytest.mark.parametrize("setting", [None, "1"])
def test_public_solve_returns_12(width, setting, monkeypatch):
    if setting is None:
        monkeypatch.delenv("DISCOPT_PRESOLVE_BOUND_PROPAGATION", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_PRESOLVE_BOUND_PROPAGATION", setting)
    m = Model()
    v = m.continuous("v", shape=width, lb=0, ub=1)
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    m.subject_to(x <= 2)
    m.subject_to(y**2 <= 100)
    m.maximize(y + v[0] + v[width - 1])
    r = m.solve(threads=1, time_limit=30, abs_gap_tolerance=1e-6)
    assert r.bound >= 12.0 - 1e-6
    assert r.objective == pytest.approx(12.0, abs=1e-5)
