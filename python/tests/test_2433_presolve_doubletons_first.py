"""#2433: the MILP presolve substitutes doubleton equations before it aggregates.

Fixture: one OA master of MINLPLib ``portfol_roundlot`` (17 columns, 33 rows): round
lots ``z_i = L_i x_i`` (``z_i`` integer, ``L_i`` up to 1e5) under ``sum_i x_i = 1``, an
epigraph variable and OA cuts. With the sum row ahead of the lot rows, the presolve's
row sweep aggregated it first and then each lot row in turn, which left the last lot
row as ``z_7 + sum_i (78000 / L_i) z_i = 78000``: all integer and 78,000 times the sum
row's scale. Node LPs hold that row to their slack's 5e-7, so ``sum x`` to about 6e-12
where the original rows accept 2e-6; only exact lattice points were reachable, every
RENS neighbourhood was proved empty, and this master took 239,407 nodes (15 s) against
HiGHS's 2. HiGHS runs ``removeDoubletonEquations`` before ``aggregator``; in that order
``x_i = z_i / L_i`` is substituted and the sum row keeps its scale. The presolve rule
itself is pinned by the Rust test
``milp_presolve::tests::doubleton_equations_are_substituted_before_the_aggregator``.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
from discopt.solvers import SolveStatus
from discopt.solvers import milp_simplex as MS

DATA = os.path.join(os.path.dirname(__file__), "data", "portfol_roundlot_oa_master_2433.npz")

# A verified feasible point's objective (HiGHS at mip_feasibility_tolerance 1e-9 and
# gap 0, which proved 0.0282902100849 below it): no valid dual bound may exceed it.
FEASIBLE_OBJ = 0.028290210416069134

# Measured on this fixture (main 1246e14): 11,820 nodes with the doubletons first, 239,407
# without; on #2448's branch 2,588 and 3,633.
NODE_CAP = 60_000


def _load():
    z = np.load(DATA)
    a_ub = sp.csr_matrix(
        (z["Aub_data"], z["Aub_indices"], z["Aub_indptr"]), shape=tuple(z["Aub_shape"])
    )
    a_eq = sp.csr_matrix(
        (z["Aeq_data"], z["Aeq_indices"], z["Aeq_indptr"]), shape=tuple(z["Aeq_shape"])
    )
    bounds = [(float(lo), None if np.isinf(hi) else float(hi)) for lo, hi in zip(z["lb"], z["ub"])]
    return dict(
        c=z["c"],
        A_ub=a_ub,
        b_ub=z["b_ub"],
        A_eq=a_eq,
        b_eq=z["b_eq"],
        bounds=bounds,
        integrality=z["integrality"],
        gap_tolerance=float(z["gap_tolerance"]),
    )


def test_fixture_is_the_lot_size_master():
    """Premise: eight ``z_i - L_i x_i = 0`` doubletons with ``L_i`` >= 3.2e4 and one
    ``sum x = 1`` row ahead of them, so the old sweep reached the sum row first."""
    k = _load()
    ae = k["A_eq"].toarray()
    assert np.array_equal(ae[0] != 0, np.r_[np.ones(8), np.zeros(9)].astype(bool))
    lots = []
    for r in range(1, ae.shape[0]):
        nz = np.flatnonzero(ae[r])
        assert len(nz) == 2
        lots.append(-ae[r, nz].min())
    assert len(lots) == 8 and min(lots) >= 3.2e4, lots


def test_in_house_master_certifies_within_the_node_cap():
    """With the doubletons first the master certifies in about 12k nodes (it took
    239,407 before), and its bound is sound against a verified feasible point."""
    k = _load()
    r = MS.solve_milp(**k, max_nodes=NODE_CAP)
    assert r.status == SolveStatus.OPTIMAL, (r.status, r.node_count)
    assert r.node_count < NODE_CAP
    assert r.bound is not None and r.bound <= FEASIBLE_OBJ, r.bound
    assert r.objective - r.bound <= k["gap_tolerance"] * max(1.0, abs(r.objective))


def _first_reduction(order: str) -> str:
    """The top-level presolve's ``rows x cols -> rows x cols`` under one order."""
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import test_2433_presolve_doubletons_first as t\n"
        "from discopt.solvers import milp_simplex as MS\n"
        "MS.solve_milp(**t._load(), max_nodes=1)\n"
    ) % os.path.dirname(__file__)
    env = dict(
        os.environ, DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST=order, DISCOPT_MILP_PRESOLVE_LOG="1"
    )
    p = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=240
    )
    assert p.returncode == 0, p.stderr[-2000:]
    line = next((ln for ln in p.stderr.splitlines() if ln.startswith("MILP presolve: ")), None)
    assert line is not None, p.stderr[-2000:]
    return line.split("(")[0].removeprefix("MILP presolve: ").strip()


def test_the_flag_changes_the_reduced_problem():
    """``=0`` (aggregator inside the row sweep) presolves this master differently.

    This test used to assert the whole-solve consequence: with ``=0`` the master was
    still open at a third of the cap (main 1246e14: 239,407 nodes with ``=0`` against
    11,820). #2448's search work made the old order certify too (3,633 nodes with
    ``=0`` against 2,588), so the cap no longer separates the orders and that premise
    is retired. What still holds, and is deterministic, is that the flag reaches the
    presolve and the two orders produce different reduced problems; the rule itself is
    pinned by the Rust test named in the module docstring.
    """
    new, old = _first_reduction("1"), _first_reduction("0")
    assert new.split("->")[0] == old.split("->")[0], (new, old)
    assert new != old, (new, old)


@pytest.mark.parametrize("value", ["2", "maybe"])
def test_garbage_flag_is_refused(value):
    code = (
        "import numpy as np\n"
        "from discopt.solvers import milp_simplex as MS\n"
        "MS.solve_milp(np.array([1.0, 1.0]), A_eq=np.array([[1.0, 1.0, ]]),"
        " b_eq=np.array([1.0]), integrality=np.array([1, 0]))\n"
    )
    env = dict(os.environ, DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST=value)
    p = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=240
    )
    assert p.returncode != 0
    assert "DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST" in p.stderr
