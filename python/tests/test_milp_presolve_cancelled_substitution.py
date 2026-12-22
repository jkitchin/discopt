"""Presolve steps that certified a wrong MILP bound after a coefficient cancelled.

Every model holds exactly at its planted point, which is checked in rationals.
"""

from __future__ import annotations

from fractions import Fraction as F

import pytest
from discopt import Model

INF = float("inf")


def _build(cols, rows, cost, x0):
    m = Model("cancel")
    v = [
        (m.integer if isint else m.continuous)(f"x{j}", lb=lb, ub=ub)
        for j, (lb, ub, isint) in enumerate(cols)
    ]
    for a, sense, r in rows:
        act = sum(F(c) * F(x0[j]) for j, c in a.items())
        assert act == F(r) if sense == "==" else act >= F(r)
        e = sum(c * v[j] for j, c in a.items())
        m.subject_to(e == r if sense == "==" else e >= r)
    m.minimize(sum(c * v[j] for j, c in cost.items()))
    return m


def _range_row(e):
    """The first two rows leave a range row with a free zero-cost column, so a row
    without sides, which Fourier-Motzkin read as a cut forcing ``x0 = 1``."""
    return _build(
        [(0, 1, True), (0.5, 10, False), (2.75, 4.75, False), (-INF, INF, False)],
        [
            ({0: 7.0, 1: -3.0}, "==", -1.5),
            ({2: -1.0, 3: 0.5, 0: 7000.0, 1: -(3000.0 - e)}, "==", -1501.875 + 0.5 * e),
            ({2: -1.0, 1: 2.0}, ">=", -2.75),
        ],
        {1: 1.0},
        [0.0, 0.5, 3.75, 3.75],
    )


def _open_column(lb):
    """Eliminating ``x3`` leaves ``6.5e-7 x0``, mostly rounding, on an open column."""
    return _build(
        [(lb, -0.25, False), (0, 5, True), (0, 1, True), (-INF, INF, False)],
        [
            ({0: -0.44, 1: 5.32}, ">=", 26.71),
            ({0: 6.0, 3: -35.0}, "==", -36.5),
            ({0: 59994.0, 2: 0.5, 3: -349964.9999961853}, "==", -364963.4999961853),
        ],
        {0: -1.0, 1: 0.5, 2: 0.5},
        [-0.25, 5.0, 0.0, 1.0],
    )


@pytest.mark.parametrize("e", [2.0**-12, 2.0**-16, 2.0**-20])
def test_a_row_without_sides_is_no_cut(e):
    r = _range_row(e).solve(threads=1, time_limit=20, milp_backend="native")
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("backend", [{}, {"milp_backend": "native"}])
@pytest.mark.parametrize("lb", [-INF, -1e9, -1e6])
def test_no_substitution_into_an_open_column_by_rounding(lb, backend):
    r = _open_column(lb).solve(threads=1, time_limit=20, **backend)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(2.75, abs=1e-6)
    assert r.bound <= 2.75 + 1e-6
