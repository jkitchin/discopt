"""#2664: the native MILP search reports a strong-branching commit's own box.

Strong branching can commit a node to one child (the other side proved infeasible or
bound-exceeding), evaluate it, and commit again, all inside one call to the search
environment's ``branch``. The control reported those committed children to the
debugger only after ``branch`` returned, and the debugger read each one's box from the
live domain, which by then held the *last* commit's box. On the knapsack below, a chain
of three commits (nodes 7 -> 8 -> 9) was reported as three identical boxes, each
already fixing the variables its children branch on. The boxes are now recorded at the
commit.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.debug.engine import Control
from discopt.debug.session import DebugSession

TOL = 1e-9

_W = [57, 60, 80, 96, 22, 31, 85, 95, 39, 44, 89, 53, 41, 86, 40, 52, 71, 63, 26, 22]
_V = [67, 70, 90, 106, 32, 41, 95, 105, 49, 54, 99, 63, 51, 96, 50, 62, 81, 73, 36, 32]


def _knapsack() -> dm.Model:
    m = dm.Model("knapsack_2664")
    x = m.binary("x", shape=(20,))
    m.maximize(sum(_V[i] * x[i] for i in range(20)))
    m.subject_to(sum(_W[i] * x[i] for i in range(20)) <= 576.5)
    return m


class _Boxes:
    """Records each selected node's box and lineage; never pauses the solve."""

    def __init__(self):
        self.boxes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.lineage: dict[int, tuple[int, int, str]] = {}

    def interact(self, ctx, session):
        if str(ctx.checkpoint) == "after_select" and ctx.batch_lb is not None:
            lin = ctx.batch_lineage
            for k, nid in enumerate(ctx.batch_ids):
                nid = int(nid)
                self.boxes[nid] = (
                    np.array(ctx.batch_lb[k], dtype=float),
                    np.array(ctx.batch_ub[k], dtype=float),
                )
                self.lineage[nid] = (int(lin.parent[k]), int(lin.branch_var[k]), lin.branch_side[k])
        return Control.STEPI


@pytest.fixture
def native_milp(monkeypatch):
    # The pure-Rust MILP engine (the native search with strong branching), not HiGHS.
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "rust")
    # The debugger's node checkpoints are the Python-driven native MILP's; step the
    # Rust solver aside so the solve runs it.
    from discopt import solver

    monkeypatch.setattr(solver, "_crate_declines", lambda options: "a test of the Python routes")


def test_committed_children_report_their_own_box(native_milp, monkeypatch):
    # With the #2674 stack and an uncapped root cut loop the knapsack closes at the
    # root, leaving no committed children to check (0 against the 10 below). HiGHS's
    # first-root round cap in its hard form (``DISCOPT_MILP_ROOT_SEPA_CAP=1``; the
    # default is the adaptive one, #2795) keeps a strong-branching tree;
    # ``milp_cuts=False`` cannot be combined with ``debug=``.
    monkeypatch.setenv("DISCOPT_MILP_ROOT_SEPA_CAP", "1")
    rec = _Boxes()
    res = _knapsack().solve(debug=DebugSession(rec), time_limit=60)
    assert res.status == "optimal"
    assert abs(res.objective - 706.0) < 1e-6
    assert "native-milp" in str(res.algorithm_route)

    checked = 0
    for nid, (parent, var, side) in rec.lineage.items():
        if parent < 0 or parent not in rec.boxes:
            continue
        lo, hi = rec.boxes[nid]
        plo, phi = rec.boxes[parent]
        assert np.all(lo <= hi + TOL), f"node {nid}: empty box"
        assert np.all(lo >= plo - TOL) and np.all(hi <= phi + TOL), (
            f"node {nid}: box leaves its parent {parent}'s box"
        )
        # The parent was branched on `var`, so its own box leaves `var` free.
        assert phi[var] - plo[var] > 0.5, (
            f"node {nid}: parent {parent}'s box already fixes branching var x{var} "
            f"to [{plo[var]:g}, {phi[var]:g}]"
        )
        # The child's box carries its own branch.
        if side == "up":
            assert lo[var] >= 1 - TOL
        else:
            assert hi[var] <= TOL
        checked += 1
    # Prove the check ran over the tree (20 child boxes at the time of the fix).
    assert checked >= 10, checked

    # A child's box differs from its parent's by at least its branch, so no two
    # selected nodes on one root path report the same box.
    for nid, (parent, _, _) in rec.lineage.items():
        if parent >= 0 and parent in rec.boxes:
            lo, hi = rec.boxes[nid]
            plo, phi = rec.boxes[parent]
            assert not (np.array_equal(lo, plo) and np.array_equal(hi, phi)), nid


def test_debugger_does_not_change_the_solve(native_milp):
    plain = _knapsack().solve(time_limit=60)
    debugged = _knapsack().solve(debug=DebugSession(_Boxes()), time_limit=60)
    assert plain.status == debugged.status == "optimal"
    assert plain.objective == debugged.objective
    assert plain.node_count == debugged.node_count
