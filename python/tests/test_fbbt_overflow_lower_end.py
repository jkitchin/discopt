"""A lower interval end that overflows is ``DBL_MAX``, not ``inf``.

FBBT enclosed ``exp(y)`` for ``y in [1000, 1001]`` as ``[inf, inf]``, so ``x / exp(y)`` was
the point 0 and the backward pass fixed ``x = 0``: ``min x`` over ``x in [-3, 0.5]`` with
``x / exp(y) <= 0.1`` certified 0, and the optimum is -3.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt.tightening import fbbt_box


def _model(row, ylo, yhi, rhs=0.1, sense="<="):
    m = dm.Model("overflow")
    x = m.continuous("x", lb=-3.0, ub=0.5)
    y = m.continuous("y", lb=ylo, ub=yhi)
    body = row(x, y)
    m.subject_to(body <= rhs if sense == "<=" else body >= rhs)
    m.minimize(x)
    return m


ROWS = [
    pytest.param(lambda x, y: x / dm.exp(y), 1000.0, 1001.0, id="exp"),
    pytest.param(lambda x, y: x * y / dm.exp(y), 1000.0, 1001.0, id="product-over-exp"),
    pytest.param(lambda x, y: x / (1 + dm.exp(800 * y)), 1.0, 2.0, id="scaled-exp"),
    pytest.param(lambda x, y: x / dm.exp(dm.exp(y)), 7.0, 8.0, id="nested-exp"),
    # Also an OverflowError out of the denominator-clearing pass.
    pytest.param(lambda x, y: x / y**200, 100.0, 101.0, id="integer-power"),
]


@pytest.mark.parametrize("row,ylo,yhi", ROWS)
def test_fbbt_keeps_the_box(row, ylo, yhi):
    box = fbbt_box(_model(row, ylo, yhi))
    assert not box.infeasible
    assert box.lb[0] <= -3.0 and box.ub[0] >= 0.5


@pytest.mark.parametrize("row,ylo,yhi", ROWS)
def test_solve_reaches_the_optimum(row, ylo, yhi):
    r = _model(row, ylo, yhi).solve(threads=1, time_limit=30)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(-3.0, abs=1e-6)
    assert r.bound <= -3.0 + 1e-6


def test_log_of_an_underflowing_reciprocal_is_not_infeasible():
    # log(1 / exp(y)) = -y, so y <= 1000.5 is all the row says.
    m = _model(lambda x, y: dm.log(1 / dm.exp(y)), 1000.0, 1001.0, -1000.5, ">=")
    assert not fbbt_box(m).infeasible
