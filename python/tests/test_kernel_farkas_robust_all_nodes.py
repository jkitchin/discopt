"""The native kernel's tolerance-robust Farkas verdict at every node (maxmineig2).

MINLPLib ``maxmineig2`` is infeasible in exact arithmetic and optimal at
0.3955068972 to 1e-8. With #2649's verdict at the root only, the kernel, seeded at
0.40455 (the undercover sub-MIP on HiGHS since #2715), fathomed both children of the
root by exact Farkas rays over boxes empty only within tolerance and exited
``optimal`` at its incumbent: a false bound. ``DISCOPT_KERNEL_FARKAS_ROBUST_ALL_NODES``
(default ON) applies the verdict at every node (performance-plan section 190).

These tests replay the kernel's main call of a solve of ``maxmineig2_box.nl``
(fixture ``maxmineig2_kernel_call.npz``, ``scripts/capture_spatial_kernel_call.py``)
under a node budget, so they are deterministic and cheap: the end-to-end solve spends
about 30 s before the tree whatever its node cap. Measured on the fixture with the
switch OFF: ``optimal`` at 0.4045546915 after 3 nodes (0.01 s). ON: 5 nodes reach
``node_limit`` with bound 0.3955037829 (0.6 s); 200 nodes certify 0.3955044067 in 43
nodes (7.5 s), bit-identical over 3 runs.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

_FIXTURE = os.path.join(os.path.dirname(__file__), "data", "maxmineig2_kernel_call.npz")
OPT = 0.3955068972  # minlplib.solu
TOL = 1e-6 + 1e-4 * abs(OPT)


def _replay(max_nodes: int) -> dict:
    import discopt._rust as rust

    z = np.load(_FIXTURE, allow_pickle=False)
    kw = json.loads(str(z["__scalars__"]))
    kw.update({k: z[k] for k in z.files if k != "__scalars__"})
    # The measured precondition: the worse seed the defect needs.
    assert kw["initial_incumbent"] == pytest.approx(0.4045546915443289, abs=1e-12)
    kw["max_nodes"] = max_nodes
    kw["time_limit_s"] = 300.0  # a backstop; the node budget bounds the work
    out = rust.solve_spatial_tree_py(**kw)
    assert out["node_count"] >= 1, "the kernel explored nothing (rule 6)"
    return out


@pytest.mark.smoke
def test_no_bound_past_the_optimum_within_five_nodes():
    out = _replay(5)
    assert out["bound"] <= OPT + TOL, (out["status"], out["bound"])
    # The incumbent the replay starts from is not the optimum, so no certificate.
    assert not (out["status"] == "optimal" and out["incumbent"] > OPT + TOL), out


@pytest.mark.slow
@pytest.mark.correctness
def test_kernel_certifies_the_optimum_from_the_worse_seed():
    out = _replay(200)
    assert out["status"] == "optimal", out["status"]
    assert out["bound"] <= OPT + TOL, out["bound"]
    assert abs(out["incumbent"] - OPT) <= TOL, out["incumbent"]
    assert out["bound"] <= out["incumbent"] + 1e-9
