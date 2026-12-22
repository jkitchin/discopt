"""Presolve rules that fix a column while its row stays must hold EXACTLY (#2539 class).

#2539 was dual-fix probing calling a row redundant within the feasibility tolerance,
fixing its columns and keeping the row: the optimum then violated the kept row, exact
search cuts removed it, and the MILP certified a false bound. The same pattern was in
three more rules of the Rust MILP presolve: forcing rows (columns fixed at a row end
reached only within a tolerance), column stuffing (a fit within ``feastol`` of the
row's slack) and the implied-bound domination fixing (``J`` implied within
``mip_feastol``). Each instance below came from a presolve differential fuzz (small
MILPs with near-tight rows and small coefficients, presolve on vs off; 12000
instances, 18 confirmed false dual bounds before, 0 after).

The contract checked is the certificate: the reported dual bound may not exceed the
objective of a point this test proves feasible in exact rational arithmetic.
"""

from __future__ import annotations

import logging
from fractions import Fraction

import numpy as np
import pytest
from discopt.solvers.milp_simplex import solve_milp

# (id, c, A_ub, b_ub, bounds, integrality, exactly feasible point)
CASES = [
    (
        "forcing_row_small_coefficient",
        [0.0, 1e4],
        [[-1.0, -2e-9]],
        [-1.0],
        [(0.0, 1.0), (0.0, 1e-3)],
        [0, 0],
        [1.0, 0.0],
    ),
    (
        "forcing_row_fuzz_3336",
        [3.0, 1.0],
        [[-0.5, -2e-09]],
        [-0.00025],
        [(0.0, 0.0005), (0.0, 0.0005)],
        [0, 0],
        [0.0005, 0.0],
    ),
    (
        "col_stuffing_fuzz_1443",
        [1.0, -1.0, -10000.0],
        [[1e-08, 1e-08, 1e-08], [-1.0000001, -0.0, -2e-09], [-0.0, -0.0, -1e-08]],
        [3.0000000000000004e-08, -5.9990000000000005e-09, -2.9000000000000005e-08],
        [(0.0, 2.0), (0.0, 0.0005), (0.0, 3.0)],
        [1, 0, 1],
        [0.0, 0.0, 3.0],
    ),
    (
        "col_stuffing_fuzz_11628",
        [10000.0, -1.0, 1.0, -10000.0],
        [[0.0, 0.0, -1.0, 0.0], [-0.0, -1.0000001, -2e-09, -0.0], [1.0, 1e-07, 0.0, 0.0]],
        [0.0, -0.00050000005, 1.99999950005],
        [(0.0, 2.0), (0.0, 0.0005), (0.0, 2.0), (0.0, 3.0)],
        [1, 0, 1, 1],
        [0.0, 0.0005, 0.0, 3.0],
    ),
    (
        "domcol_implied_fix_fuzz_1663",
        [1.0, 0.0, 3.0, 10000.0, -10000.0],
        [[0.5, -1e-08, 0.0, -1.0, 0.0], [-1e-07, -0.0, -0.0, -1.0, 1.0]],
        [-0.9999995, 5e-07],
        [(0.0, 3.0), (0.0, 3.0), (0.0, 0.001), (0.0, 1.0), (0.0, 1.0)],
        [1, 1, 0, 0, 0],
        [0.0, 0.0, 0.0, 0.9999995, 1.0],
    ),
]


def _exact_objective(c, A, b, bounds, ig, x) -> Fraction:
    """The objective at ``x``, after asserting ``x`` is feasible in exact arithmetic."""
    xs = [Fraction(v) for v in x]
    for j, (lo, hi) in enumerate(bounds):
        assert Fraction(lo) <= xs[j] <= Fraction(hi), j
        if ig[j]:
            assert xs[j].denominator == 1, j
    for i, row in enumerate(A):
        assert sum(Fraction(a) * v for a, v in zip(row, xs)) <= Fraction(b[i]), i
    return sum(Fraction(cj) * v for cj, v in zip(c, xs))


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_dual_bound_never_above_an_exactly_feasible_point(case):
    _, c, A, b, bounds, ig, x = case
    opt_ub = float(_exact_objective(c, A, b, bounds, ig, x))
    logging.disable(logging.WARNING)
    try:
        r = solve_milp(
            c=np.array(c),
            A_ub=np.array(A),
            b_ub=np.array(b),
            bounds=bounds,
            integrality=np.array(ig),
        )
    finally:
        logging.disable(logging.NOTSET)
    assert getattr(r.status, "value", r.status) == "optimal", r.status
    assert r.bound is not None
    # Min sense: a dual bound above a feasible objective is a false certificate.
    assert r.bound <= opt_ub + 1e-6 * (1.0 + abs(opt_ub)), (r.bound, opt_ub)


def test_a_worst_case_range_keeps_rows_with_a_relatively_tiny_coefficient():
    """#2793: the dominated-column rule skipped the only row of ``z``, whose coefficient is
    1e-9 of the row's largest, read "no limit" and fixed ``z = 1``. The engine certified
    1.0; ``x = y = z = 0`` is feasible with objective 0."""
    from discopt.solvers import lp_backend

    res = lp_backend.get_milp_solver(backend="simplex")(
        np.array([-1.9, 8.0, -7.0]),
        A_ub=np.array([[4000000002.0, -4000000003.0, 4.0]]),
        b_ub=np.array([2.0]),
        bounds=[(0, 1)] * 3,
        integrality=np.ones(3, dtype=int),
        gap_tolerance=0.0,
    )
    assert res.objective == 0.0
    assert res.bound <= 1e-9
