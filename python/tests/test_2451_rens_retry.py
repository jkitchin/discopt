"""RENS/RINS retry after an infeasible sub-MIP (#2451).

HiGHS's RENS and RINS (``HighsPrimalHeuristics.cpp:633-655`` and ``:944-965``) do not
give up when their sub-MIP is infeasible at its root: they backtrack the dive to half
its depth, halve the target fixing rate, dive again and solve a new sub-MIP. Our port
had no retry, so on a master where the first neighbourhood is infeasible the search
ran with no incumbent.

The fixture is the 5th MILP master (0-based call 4) of an OA solve of
``portfol_roundlot`` with OA's exit gate forced to refuse
(``test_oa_exit_gate_verifies_incumbent.py``'s refusal case at 6 iterations): weights
``x_j`` tied to integer lots ``n_j = a_j x_j`` with ``a_j`` up to 1e5, ``sum x = 1``,
objective ``t`` above 10 OA cuts. The first RENS neighbourhood (lots fixed to 0 plus the
``[floor, ceil]`` box) is integer-infeasible: HiGHS proves it at node 0. Measured
without the retry: 161,726 nodes (with the #2445 dive reliability reset) and 1,708
without it; with the retry: 1 node, as HiGHS 1.16.1 (1 to 17 nodes over 10 seeds
without presolve, 24 to 1,286 with it).

``z_star`` is a witness HiGHS found at zero gap and a 1e-9 feasibility tolerance (one
lot, ``n_7 = 78000``); it is re-verified below before use (CLAUDE.md section 6).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

MASTER = Path(__file__).parent / "data" / "oa_masters" / "portfol_roundlot_master4_2451.npz"

# A node budget, not a wall clock: without the retry the search is still without an
# incumbent at 200 nodes (measured: no incumbent until node ~160k); with it the root
# closes the gap.
NODE_BUDGET = 200


def _load():
    d = np.load(MASTER)
    kw = dict(
        c=d["c"],
        bounds=list(zip(d["lb"].tolist(), d["ub"].tolist())),
        integrality=d["integrality"],
        gap_tolerance=float(d["gap_tolerance"]),
    )
    for mat, rhs in (("A_ub", "b_ub"), ("A_eq", "b_eq")):
        kw[mat] = sp.csr_matrix(
            (d[f"{mat}_data"], d[f"{mat}_indices"], d[f"{mat}_indptr"]),
            shape=tuple(d[f"{mat}_shape"]),
        )
        kw[rhs] = d[rhs]
    return kw, d["z_star"], float(d["z_star_objective"])


def test_the_witness_is_feasible():
    problem, z, attained = _load()
    assert np.max(problem["A_ub"] @ z - problem["b_ub"]) <= 1e-12
    assert np.max(np.abs(problem["A_eq"] @ z - problem["b_eq"])) <= 1e-9
    lo = np.array([b[0] for b in problem["bounds"]])
    hi = np.array([b[1] for b in problem["bounds"]])
    assert np.all(z >= lo) and np.all(z <= hi)
    ints = np.nonzero(problem["integrality"])[0]
    assert np.all(z[ints] == np.round(z[ints]))
    assert float(problem["c"] @ z) == pytest.approx(attained, abs=1e-15)


_CHILD = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
os.environ["DISCOPT_PROFILE"] = "1"
from test_2451_rens_retry import _load, NODE_BUDGET
from discopt import _rust
from discopt.solvers.milp_simplex import solve_milp
problem, _z, _a = _load()
res = solve_milp(time_limit=60.0, max_nodes=NODE_BUDGET, **problem)
ctr = _rust.profile_counters_py()
print("CHILD " + json.dumps({
    "status": res.status.value, "nodes": res.node_count, "obj": res.objective,
    "bound": res.bound, "retries": ctr.get("SubMipRensRetries", 0),
}))
"""


def _child(dive_backtrack: str | None) -> dict:
    """One solve in a child process: the dive switch is read once per process. `None`
    leaves it unset, i.e. the default."""
    env = {k: v for k, v in os.environ.items() if k != "DISCOPT_MILP_DIVE_BACKTRACK"}
    if dive_backtrack is not None:
        env["DISCOPT_MILP_DIVE_BACKTRACK"] = dive_backtrack
    # The fixture's premise is a first neighbourhood that is infeasible at its root.
    # Since 1d943f8 the dive propagates the objective against the RENS upper limit
    # (`HighsDomain::ObjectivePropagation`, gated by DISCOPT_HIGHS_SUBMIP_CUTOFF), which
    # tightens the continuous columns of the box the sub-MIP gets (column 0 to
    # [0.0258, 0.0806]). In that box the same lots-fixed-to-0 neighbourhood is
    # infeasible only marginally: its root LP plus the first path cut misses by 0.22 on
    # a row of magnitude 7.1e4 (measured with HiGHS), inside the relative row tolerance
    # our acceptance uses (0.071 there, `relax_row_slacks`), so the root does not
    # fathom it and the sub-MIP branches to 8 nodes; HiGHS fathoms it at its root on an
    # absolute 1e-6. With 8 nodes the failure is not `solveSubMip`'s (`node_count <= 1`)
    # and the retry correctly does not fire. The pin restores the dive the fixture was
    # measured on (presolve's dominated-column step then proves the neighbourhood
    # infeasible at 0 nodes); the retry it exercises is unchanged.
    env["DISCOPT_HIGHS_SUBMIP_CUTOFF"] = "0"
    # The trajectory the fixture was measured on, for the same reason: under #2894's
    # pivot rule the control below certifies this master inside the node budget (the
    # same optimum, 0.02829), so it no longer shows that the budget is short.
    env["DISCOPT_LP_PRIMAL_PIVOT_REFUSAL"] = "0"
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, str(Path(__file__).parent)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    line = [s for s in out.stdout.splitlines() if s.startswith("CHILD ")]
    assert line, out.stdout + out.stderr
    return json.loads(line[0][len("CHILD ") :])


@pytest.mark.smoke
def test_rens_retries_into_a_feasible_neighbourhood():
    _problem, _z, attained = _load()
    # The backtracking dive with the retry, opted in: default OFF since #2448 (measured
    # harmful on MIPLIB-38 with #2448's ports; #2454).
    got = _child("1")

    # The retry fired: without it this test measures nothing (CLAUDE.md section 6).
    assert got["retries"] > 0, got
    assert got["status"] == "optimal", got
    assert got["nodes"] <= 10, got
    # Sound: the bound stays at or below a point feasible for this very master, and
    # the incumbent is within the requested gap of it.
    assert got["bound"] is not None and got["bound"] <= attained + 1e-8, got
    gap = float(np.load(MASTER)["gap_tolerance"])
    assert got["obj"] is not None and got["obj"] <= attained + gap * max(1.0, abs(attained)), got


def test_without_the_backtracking_dive_the_budget_is_not_enough():
    """The control: the legacy dive (no retry) does not close this master within the
    same node budget, so the case above is not passing on an easy instance."""
    got = _child("0")
    assert got["retries"] == 0, got
    assert got["status"] != "optimal", got
