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
