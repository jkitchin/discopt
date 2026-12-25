"""Propagation must keep every point the solver accepts as feasible (#2826).

MINLPLib ``maxmineig2`` is infeasible in exact arithmetic; its optimum 0.3955068972 is
feasible to about 5e-9. The native kernel propagates a node's box before its LP, and it
deduced from the exact rows and from learned dual-proof rows that aggregate them at their
exact right-hand sides. Such a deduction cut an accepted point by about 1e-8, the next
ones started from a box that no longer held it, and the crossing grew until the box was
called empty. The node was fathomed at the incumbent's value and the tree returned
``optimal`` at whatever incumbent it had. ``DISCOPT_KERNEL_PROPAGATION_ROBUST`` (default
ON) relaxes every row and term by the tolerance first (performance-plan section 215).

In the reported solve (primal heuristics off) the deadline interrupted one node LP, which
chose the path: interrupting node 26 in a replay gives the reported 73 nodes and bound
0.5900657247577515, with the optimum discarded at node 64 by a learned row. The boxes of
``maxmineig2_propagation_box.npz`` need no deadline. Each holds ``point`` (value 0.3955)
and goes with the spec of ``maxmineig2_kernel_call.npz``:

* ``learned``: a node of such a replay (interrupted at node 22). The tree from here
  learns the row itself; with the switch OFF it certifies 0.4057621 in 17 nodes.
* ``rows``: a box that the model's own rows empty, with no learned row: OFF, it returns
  ``optimal`` at the seed with ``root_status = "propagation_fathom"``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.smoke

_DATA = os.path.join(os.path.dirname(__file__), "data")
OPT = 0.3955068972  # minlplib.solu
TOL = 1e-6 + 1e-4 * abs(OPT)
SEED = 0.59  # the incumbent of the reported false certificate
FEAS = 1e-8  # what propagation must tolerate (`FARKAS_ROBUST_TOL`)
NODES = {"learned": 17, "rows": 1}


def _load(box: str) -> tuple[dict, np.ndarray]:
    z = np.load(os.path.join(_DATA, "maxmineig2_kernel_call.npz"), allow_pickle=False)
    kw = json.loads(str(z["__scalars__"]))
    kw.update({k: z[k] for k in z.files if k != "__scalars__"})
    b = np.load(os.path.join(_DATA, "maxmineig2_propagation_box.npz"), allow_pickle=False)
    kw.update(
        global_lo=b[f"{box}_lo"],
        global_hi=b[f"{box}_hi"],
        initial_incumbent=SEED,
        max_nodes=NODES[box],
        time_limit_s=300.0,  # a backstop; the node budget bounds the work
        bound_time_extension_s=0.0,
        spatial_pscost_weight=1.0,  # as when the boxes were taken
    )
    return kw, b["point"]


def _replay(box: str) -> dict:
    import discopt._rust as rust

    out = rust.solve_spatial_tree_py(**_load(box)[0])
    return {k: out[k] for k in ("status", "root_status", "bound", "incumbent", "node_count")}


@pytest.mark.parametrize("box", NODES)
def test_the_point_is_in_the_box_and_feasible_to_tolerance(box):
    """The precondition: a box with an accepted point of value 0.3955 is not empty."""
    kw, p = _load(box)
    assert np.all(p >= kw["global_lo"]) and np.all(p <= kw["global_hi"])
    assert kw["c"] @ p + kw["obj_offset"] == pytest.approx(OPT, abs=TOL)
    checked = 0
    ptr = kw["fixed_row_ptr"]
    for r, rhs in enumerate(kw["fixed_rhs"]):
        s = slice(ptr[r], ptr[r + 1])
        assert kw["fixed_coeffs"][s] @ p[kw["fixed_cols"][s]] <= rhs + FEAS * max(1, abs(rhs))
        checked += 1

    def form(side: str, t: int) -> float:
        s = slice(kw[f"blf_{side}_ptr"][t], kw[f"blf_{side}_ptr"][t + 1])
        value = kw[f"blf_{side}_coeffs"][s] @ p[kw[f"blf_{side}_cols"][s]]
        return float(value + kw[f"blf_{side}_const"][t])

    for t, w in enumerate(kw["blf_w"]):
        assert abs(form("a", t) * form("b", t) - p[w]) <= FEAS * max(1, abs(p[w]))
        checked += 1
    # The spec has no other term kinds, so these are all of its relations.
    assert kw["term_kind"].size == 0 and kw["uni_meta"].size == 0
    assert checked == kw["fixed_rhs"].size + kw["blf_w"].size == 446


@pytest.mark.parametrize("box", NODES)
def test_no_bound_past_the_optimum_in_a_box_that_holds_it(box):
    out = _replay(box)
    assert out["root_status"] == "bounded", out
    assert out["bound"] <= OPT + TOL, out
    assert not (out["status"] == "optimal" and out["incumbent"] > OPT + TOL), out


@pytest.mark.parametrize("box", NODES)
def test_the_opt_out_restores_the_exact_deductions(box):
    """``=0`` is the arm of an A/B, and shows the boxes do exercise the defect."""
    code = f"import json, test_2826_propagation_robust as t; print(json.dumps(t._replay({box!r})))"
    run = subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "DISCOPT_KERNEL_PROPAGATION_ROBUST": "0",
            # #2858's dual routes take the ``learned`` box down another path, which does
            # not meet the false fathom inside this replay's node limit.
            "DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES": "0",
            # So does #2894's pivot refusal in the primal.
            "DISCOPT_LP_PRIMAL_PIVOT_REFUSAL": "0",
        },
        cwd=os.path.dirname(__file__),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out["status"] == "optimal" and out["bound"] > OPT + 0.01, out
    if box == "rows":
        assert out["root_status"] == "propagation_fathom", out
