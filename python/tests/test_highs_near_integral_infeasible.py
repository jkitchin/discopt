"""HiGHS labels feasible near-integral integer equations infeasible; do not certify it.

``2 x + (4 + 2**-30) y = 8192 + 2**-19`` over integers in ``[0, 2048]`` holds exactly at
``(0, 2048)``. HiGHS (1.16.1) answers ``kInfeasible`` with presolve on and off, so the
route's cross-checks agree with it and the default solve certified ``infeasible``.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse as sp
from discopt import Model
from discopt.solvers import lp_milp_highs as H

E = 2.0**-30


def _model(with_free_column: bool = False) -> Model:
    m = Model("near_integral")
    x = m.integer("x", lb=0, ub=2048)
    y = m.integer("y", lb=0, ub=2048)
    m.subject_to(2 * x + (4 + E) * y == 8192 + 2048 * E)
    if with_free_column:
        z = m.continuous("z", lb=0, ub=1)
        m.minimize(x + z)
    else:
        m.minimize(x)
    return m


@pytest.mark.requires_highs
@pytest.mark.parametrize("with_free_column", [False, True])
def test_default_route_finds_the_exact_point(with_free_column):
    assert (Fraction(4) + Fraction(E)) * 2048 == Fraction(8192 + 2048 * E)
    r = _model(with_free_column).solve(threads=1, time_limit=20)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.0, abs=1e-6)


@pytest.mark.requires_highs
def test_explicit_highs_does_not_certify_infeasible():
    r = _model().solve(threads=1, time_limit=20, milp_backend="highs")
    assert not (r.status == "infeasible" and r.gap_certified), r.algorithm_route


@pytest.mark.requires_highs
def test_a_truly_infeasible_integer_equation_keeps_its_certificate():
    m = Model("parity")
    x = m.integer("x", lb=0, ub=2048)
    y = m.integer("y", lb=0, ub=2048)
    m.subject_to(2 * x + 4 * y == 4097)
    m.minimize(x)
    r = m.solve(threads=1, time_limit=20)
    assert r.status == "infeasible" and r.gap_certified


def _sf(row, ub, int_idx) -> H.StdForm:
    n = len(row)
    A = sp.csc_matrix(np.array([row], dtype=float))
    return H.StdForm.from_arrays(np.zeros(n), A, [1.0], np.zeros(n), ub, 0.0, int_idx)


@pytest.mark.parametrize(
    "row,ub,int_idx,want",
    [
        ([2.0, 4 + E], [2048.0, 2048.0], [0, 1], 1),
        ([0.75, 1.5 + E], [2048.0, 2048.0], [0, 1], 1),  # integral after scaling
        ([2.0, 3 + E], [2048.0, 2048.0], [0, 1], 1),  # ratio 3/2
        ([5.0, 1 - E, 53.0], [4096.0, 4096.0, 2.0], [0, 1, 2], 1),  # smallest is inexact
        ([1.875, 0.375 * (1 - E), 19.875], [4096.0, 4096.0, 2.0], [0, 1, 2], 1),
        ([2.0, 4 + E], [H.INF, H.INF], [0, 1], 1),  # open box: unbounded effect
        ([2.0, 4 + E], [10.0, 10.0], [0, 1], 0),  # moves the row by 1e-8 only
        ([2.0, 4.0], [2048.0, 2048.0], [0, 1], 0),  # exactly integral
        ([0.1, 0.3], [2048.0, 2048.0], [0, 1], 0),  # round-off only
        ([1.0, 2**0.5], [2048.0, 2048.0], [0, 1], 0),  # no integral scale
        ([2.0, 4 + E], [2048.0, 2048.0], [1], 0),  # a continuous column in the row
    ],
)
def test_near_integral_rows(row, ub, int_idx, want):
    assert H.near_integral_rows(_sf(row, ub, int_idx)) == want


@pytest.mark.parametrize(
    "provenance,withdrawn",
    [("highs", True), ("integer-feasibility-probe", True), ("farkas-root-lp", False)],
)
def test_guard_keeps_a_farkas_proof(provenance, withdrawn):
    out = H.HighsOutcome(
        "infeasible", gap_certified=True, labels={"milp/infeasible_provenance": provenance}
    )
    got = H._near_integral_infeasible_guard(_sf([2.0, 4 + E], [2048.0] * 2, [0, 1]), out)
    want = ("error", False) if withdrawn else ("infeasible", True)
    assert (got.status, got.gap_certified) == want


@pytest.mark.requires_highs
@pytest.mark.parametrize("width", [0.0, 2.0**-22])
def test_the_equation_written_as_two_inequalities(width):
    m = Model("pair")
    x = m.integer("x", lb=0, ub=4096)
    y = m.integer("y", lb=0, ub=4096)
    row = 2 * x + (4 + E) * y
    m.subject_to(row >= 16384 + 4096 * E)
    m.subject_to(row <= 16384 + 4096 * E + width)
    m.minimize(x)
    r = m.solve(threads=1, time_limit=20)  # exact at (0, 4096)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.0, abs=1e-6)


def _sf_rows(rows, ub, int_idx) -> H.StdForm:
    n = len(ub)
    A = sp.csc_matrix(np.array(rows, dtype=float))
    return H.StdForm.from_arrays(np.zeros(n), A, np.ones(len(rows)), np.zeros(n), ub, 0.0, int_idx)


def test_near_integral_rows_looks_past_a_slack():
    ub = [2048.0, 2048.0, H.INF]
    assert H.near_integral_rows(_sf_rows([[2.0, 4 + E, 1.0]], ub, [0, 1])) == 1
    # The continuous column is in a second row: no slack.
    assert H.near_integral_rows(_sf_rows([[2.0, 4 + E, 1.0], [0, 0, 1.0]], ub, [0, 1])) == 0


@pytest.mark.parametrize(
    "row,ub,want",
    [
        ([29997.0, -69992.9999961853, 1.0], [100.0, 4096.0, 1.0], 1),
        ([29997.0, -69993.0, 1.0], [100.0, 4096.0, 1.0], 0),  # exact cancellation
        ([29997.0, -69990.0, 1.0], [100.0, 4096.0, 1.0], 0),  # nothing near-cancels
        ([29997.0, -69992.9999961853, 1.0], [100.0, 0.01, 1.0], 0),  # moves 4e-8
        ([29997.0, 0.0, 1.0], [100.0, 4096.0, 1.0], 0),
    ],
)
def test_cancelling_doubleton_rows(row, ub, want):
    # x is continuous, y and z integer; z is also in a third row.
    sf = _sf_rows([[3.0, -7.0, 0.0], row, [0.0, 1.0, 1.0]], ub, [1, 2])
    assert H.cancelling_doubleton_rows(sf) == want


@pytest.mark.requires_highs
def test_a_cancelling_doubleton_is_not_certified_infeasible():
    """Found by fuzzing; the planted point below satisfies every row exactly."""
    x0 = [0.0, 3.75, 1.0, 5.0, 100.5, 3.75, 1.0]
    lb = [0.0, 3.75, 0.0, 0.0, 90.5, 2.75, 0.0]
    ub = [np.inf, 4.25, 1.0, 5.0, 1100.5, 3.75, 1.0]
    integer = {0, 2, 3, 6}
    rows = [
        ({1: 6.0, 3: -35.0}, -152.5),
        ({2: -1.0, 5: 1.0, 0: 0.5, 1: 6000.0, 3: -34999.9990234375}, -152497.2451171875),
        ({4: 49.0, 5: -5.0}, 4905.75),
        ({0: -1.0, 6: 0.5, 4: 489951.0, 5: -49994.999938964844}, 49052594.75022888),
    ]
    m = Model("cancel")
    v = [
        (m.integer if j in integer else m.continuous)(f"x{j}", lb=lb[j], ub=ub[j]) for j in range(7)
    ]
    for a, r in rows:
        assert sum(Fraction(c) * Fraction(x0[j]) for j, c in a.items()) == Fraction(r)
        m.subject_to(sum(c * v[j] for j, c in a.items()) == r)
    cost = [0.0, -3.0, 0.5, 1.0, -1.0, 2.0, -1.0]
    m.minimize(sum(c * v[j] for j, c in enumerate(cost) if c))
    r = m.solve(threads=1, time_limit=20)
    assert r.status != "infeasible", r.algorithm_route
    assert r.bound is None or r.bound <= -99.75 + 1e-5
