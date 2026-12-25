"""#2202: an undecided native-kernel node LP is re-solved once from the slack basis.

``DISCOPT_NODE_LP_SLACK_RETRY`` (``SpatialTreeConfig::node_lp_slack_retry``, default
ON, ``=0`` opts out). A child's node LP starts from its ancestor's basis (#1935); on
MINLPLib ``nous1`` that start sends the warm dual into a breakdown and the cold
primal fallback ends ``Numerical`` too, so the node is undecided and branches with
its parent's bound. Under fixed-row permutations the cascade stalled nous1 at the
time limit with ~1,400 undecided nodes, with ``DISCOPT_DUAL_PROOF_PROPAGATION`` on
or off: the macOS/arm64 stall #2202 reported. The captured LPs themselves are pinned
in Rust (``bnb::spatial_kernel::tests::
inherited_basis_numerical_node_lp_is_decided_by_slack_retry_2202``); these tests pin
the solver-level wiring and the class.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import discopt.modeling as dm
import discopt.transformations as dt
import numpy as np
import pytest
from conftest import rerun_with_lp_rescue_off
from discopt import _rust

sys.path.insert(0, os.path.dirname(__file__))
import serialize_builder_cases as cases  # noqa: E402

FLAG = "DISCOPT_NODE_LP_SLACK_RETRY"
PROP_FLAG = "DISCOPT_KERNEL_UNDECIDED_RETRY"
NOUS1 = Path(__file__).parent / "data" / "issue_1871" / "nous1.nl"
NOUS1_OPT = 1.56707203257682


def _either_or():
    """#1995's case: the ``gdp.simplex`` lowering of a two-disjunct ``either_or``,
    whose objective cutoff collapses node boxes to slivers where the McCormick LP
    ends ``Numerical``."""
    return dt.create_using("gdp.simplex", cases._either_or("select_one")())


@pytest.mark.smoke
def test_the_retry_is_on_by_default_and_zero_opts_out(monkeypatch):
    from discopt.solver import _kernel_node_lp_slack_retry_enabled

    monkeypatch.delenv(FLAG, raising=False)
    assert _kernel_node_lp_slack_retry_enabled()
    for off in ("0", "false", "off"):
        monkeypatch.setenv(FLAG, off)
        assert not _kernel_node_lp_slack_retry_enabled()


@pytest.mark.smoke
def test_the_kernel_default_is_off():
    """The Rust default is the tree before the retry; only the solver turns it on."""
    sig = _rust.solve_spatial_tree_py.__text_signature__ or ""
    assert "node_lp_slack_retry=False" in sig, sig


@pytest.mark.smoke
def test_slack_retry_alone_decides_the_sliver_node(monkeypatch, request):
    """With #1995's pre-propagation re-solve OFF, the slack-basis re-solve on its own
    decides the sliver node LP and the lowering certifies; with both OFF the legacy
    stall is intact and nothing is counted. Run with the #2212 engine stage off: with
    it on, the engine decides the node LP and neither retry fires."""
    # #2430: with the kernel presolve on, this sliver is removed at the root (1 node)
    # and neither retry is reached; it is pinned off to test THIS mechanism.
    monkeypatch.setenv("DISCOPT_KERNEL_PRESOLVE", "0")
    # #2441 item 2: undercover's seed is the optimum, so the root certifies
    # with no node LP and neither retry is reached; pinned off for the same reason.
    monkeypatch.setenv("DISCOPT_HEUR_UNDERCOVER", "0")
    if rerun_with_lp_rescue_off(request):
        return
    monkeypatch.setenv(PROP_FLAG, "0")
    monkeypatch.delenv(FLAG, raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _either_or().solve(time_limit=30)
    stats = r.solver_stats or {}
    assert r.status == "optimal" and r.gap_certified, (r.status, r.node_count, r.bound)
    assert abs(r.objective - 5.0) <= 1e-6
    assert r.bound <= 5.0 + 1e-6
    assert stats.get("tree/prop_retries") == 0.0, stats
    assert stats.get("tree/slack_retry_decided", 0) >= 1, stats  # it fired (§6)
    assert stats["tree/slack_retry_decided"] <= stats["tree/slack_retries"]
    # #2202 also surfaced the kernel's dual-proof counters in ``solver_stats``.
    for k in ("rays", "global_lps", "learned", "tightenings", "fathoms"):
        assert f"tree/dual_proof_{k}" in stats, sorted(stats)

    monkeypatch.setenv(FLAG, "0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = _either_or().solve(time_limit=3)
    assert off.status != "optimal", (off.status, off.node_count)
    assert (off.solver_stats or {}).get("tree/slack_retries") == 0.0


def _permute_rows(kwargs: dict, seed: int) -> dict:
    """The kernel kwargs with the fixed rows permuted by ``seed`` (0 = unchanged): the
    same LP, a different order of floating-point work (#2202's platform class)."""
    k = dict(kwargs)
    if not seed:
        return k
    ptr = np.asarray(k["fixed_row_ptr"])
    cols = np.asarray(k["fixed_cols"])
    co = np.asarray(k["fixed_coeffs"])
    rhs = np.asarray(k["fixed_rhs"])
    perm = np.random.default_rng(seed).permutation(len(rhs))
    nc, ncf, nptr = [], [], [0]
    for q in perm:
        nc.append(cols[ptr[q] : ptr[q + 1]])
        ncf.append(co[ptr[q] : ptr[q + 1]])
        nptr.append(nptr[-1] + ptr[q + 1] - ptr[q])
    k["fixed_row_ptr"] = np.array(nptr, dtype=ptr.dtype)
    k["fixed_cols"] = np.concatenate(nc).astype(cols.dtype)
    k["fixed_coeffs"] = np.concatenate(ncf)
    k["fixed_rhs"] = rhs[perm].copy()
    return k


@pytest.mark.slow
@pytest.mark.correctness
def test_permuted_nous1_has_no_undecided_nodes(monkeypatch, request):
    """nous1's kernel tree under several fixed-row orders, 500 nodes each: every run
    ends with 0 undecided nodes, and the retry decides at least one node LP somewhere.

    WHICH order triggers the retry depends on the platform's floating-point order (the
    class this test is about): on Linux the unpermuted model and seeds 2, 7, 9 fire at
    this budget; on macOS/arm64 seed 5 never fires within 2,000 nodes while others do
    (#2209 review). So the "probe fired" guard (§6) is over the set, not one seed.
    Without the retry, seed 5 on Linux stalls at the time limit with ~1,400 undecided
    nodes. The kwargs are captured from one ``Model.solve`` and the kernel is then
    called directly; the Python primal hook and pricer are dropped for speed (the
    seeded initial incumbent stays), since the retry lives in the node LP.
    """
    # Also run with the #2212 engine stage off, where the retry is the safety net. That
    # arm runs on feral (``conftest.rerun_on_feral``): the Numerical node LPs the retry
    # decides come from feral's pivot path. On the default ``hfactor`` LU with the
    # rescues off, all six orders end with 0 undecided nodes and the retry never fires
    # (measured 2026-12-02: bounds 1.0104, 1.0389, 1.0397, 1.0032, 1.0245, 1.0298).
    if os.environ.get("DISCOPT_LP_LOGICAL_DUAL_RESCUE") != "0":
        rerun_with_lp_rescue_off(request, lu_feral=True)
    # With the products distributed (#2896, default ON) no order leaves an LP undecided,
    # so the retry has nothing to decide; the tree this test permutes is the other one.
    monkeypatch.setenv("DISCOPT_DISTRIBUTE_AFFINE_PRODUCTS", "0")
    monkeypatch.delenv(FLAG, raising=False)
    # #2892: best-bound order, whose trees hold the node LPs the retry is needed on. With
    # the plunge all six orders also end with 0 undecided nodes, but it never fires.
    monkeypatch.setenv("DISCOPT_KERNEL_PLUNGE", "0")
    orig = _rust.solve_spatial_tree_py
    captured: dict = {}

    def capture(*a, **k):
        if int(k.get("max_nodes", 10**9)) > 1 and not captured:
            captured.update(k)
        return orig(*a, **k)

    monkeypatch.setattr(_rust, "solve_spatial_tree_py", capture)
    dm.from_nl(str(NOUS1)).solve(
        time_limit=120, gap_tolerance=1e-4, deterministic=True, max_nodes=50
    )
    assert captured, "the kernel never ran"
    assert captured.get("node_lp_slack_retry") is True, "the solver must pass the retry"
    runs = []
    for seed in (0, 1, 2, 5, 7, 9):
        k = _permute_rows(captured, seed)
        for drop in ("primal_hook", "incumbent_value", "bound_time_extension_s"):
            k.pop(drop, None)
        k.update(max_nodes=500, time_limit_s=120.0)
        res = orig(**k)
        runs.append((seed, res["n_undecided"], res["n_slack_retry_decided"], res["bound"]))
    assert all(u == 0 for _, u, _, _ in runs), runs
    if os.environ.get("DISCOPT_LP_LOGICAL_DUAL_RESCUE") == "0":
        assert sum(d for _, _, d, _ in runs) >= 1, runs  # the retry fired somewhere (§6)
    else:
        # #2212: the LP engine decides these node LPs itself (its logical-basis dual
        # stage, default ON), so 0 undecided holds with the kernel's retry never firing.
        assert sum(d for _, _, d, _ in runs) == 0, runs
    assert all(b <= NOUS1_OPT + 1e-6 for _, _, _, b in runs), runs


@pytest.mark.smoke
def test_the_engine_decides_the_sliver_node_without_either_retry(monkeypatch):
    """#2212: with both caller-side retries OFF, the LP engine's own logical-basis dual
    stage (``DISCOPT_LP_LOGICAL_DUAL_RESCUE``, default ON) decides the sliver node LP
    and the lowering certifies -- the stall the two retries were written for no longer
    reaches them. (Skipped where the stage is switched off.)"""
    import os

    if os.environ.get("DISCOPT_LP_LOGICAL_DUAL_RESCUE") == "0":
        pytest.skip("the #2212 engine stage is off in this process")
    monkeypatch.setenv(PROP_FLAG, "0")
    monkeypatch.setenv(FLAG, "0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _either_or().solve(time_limit=30)
    stats = r.solver_stats or {}
    assert r.status == "optimal" and r.gap_certified, (r.status, r.node_count, r.bound)
    assert abs(r.objective - 5.0) <= 1e-6
    assert stats.get("tree/prop_retries") == 0.0 and stats.get("tree/slack_retries") == 0.0
