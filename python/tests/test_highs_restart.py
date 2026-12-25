"""`DISCOPT_HIGHS_RESTART`: HiGHS's `performRestart` on the Rust MILP engine.

The top-level search stops when the root has fixed enough integer columns (or the
tree looks huge), presolves again on the global box with the incumbent as an
objective cutoff, moves the LP's surviving cut rows into the root's cut pool, seeds
the pseudocosts and searches from a fresh root (plan §8.45-§8.46). Default ON since
its MIPLIB-38 panel (105 -> 114 certified, `incorrect_count=0`).

The instance below restarts at the root in about a second. The test checks that the
restart actually fired and carried what it should (CLAUDE.md §6: the probe must fire),
that the certified answer equals the `=0` (no restart) answer, and that garbage in
the variable is refused.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

INSTANCE = Path(__file__).parent / "data" / "issue_2362" / "2122_p2.mps.gz"

_SCRIPT = """
import json, sys
import discopt.modeling as dm
from discopt._rust import profile_counters_py, profile_reset_py
m = dm.from_mps(sys.argv[1])
profile_reset_py()
r = m.solve(time_limit=60.0, gap_tolerance=1e-4)
c = {k: int(v) for k, v in profile_counters_py().items() if "Restart" in k}
print("@@" + json.dumps({"status": str(r.status), "obj": r.objective, "bound": r.bound,
                         "cert": bool(r.gap_certified), "ctr": c}))
"""


def _solve(restart: str | None):
    env = dict(os.environ, DISCOPT_LP_ENGINE="rust", DISCOPT_PROFILE="1")
    # The incumbent repair's 16 dense least-squares solves take 0.24 s on one BLAS thread
    # and 5 to 6 s when four threads per process share busy cores, as under ``-n 4``.
    env["OMP_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("DISCOPT_HIGHS_RESTART", None)
    if restart is not None:
        env["DISCOPT_HIGHS_RESTART"] = restart
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(INSTANCE)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    return out


def _result(out):
    assert out.returncode == 0, out.stderr[-2000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("@@")]
    assert line, out.stdout[-2000:]
    return json.loads(line[-1][2:])


def test_restart_fires_and_keeps_the_certified_answer():
    on = _result(_solve(None))
    off = _result(_solve("0"))
    ctr = on["ctr"]
    # The probe fired: a restart happened, and it carried cuts to the root's pool and
    # pseudocosts to the restarted search.
    assert ctr.get("HighsRestartsRoot", 0) + ctr.get("HighsRestartsTree", 0) >= 1, ctr
    assert ctr.get("HighsRestartCutsPooled", 0) > 0, ctr
    assert ctr.get("HighsRestartPscostCarried", 0) >= 1, ctr
    # Off, nothing restarts.
    assert not any(off["ctr"].values()), off["ctr"]
    # Both certify the same optimum (the instance maximises, so the bound is above the
    # incumbent), within the gap tolerance, with the bound on the same side.
    assert on["cert"] and off["cert"], (on, off)
    assert on["obj"] == pytest.approx(off["obj"], rel=1e-4, abs=1e-6)
    for r in (on, off):
        assert abs(r["bound"] - r["obj"]) <= 1e-4 * max(1.0, abs(r["obj"])) + 1e-6, r
    assert (on["bound"] - on["obj"]) * (off["bound"] - off["obj"]) >= 0, (on, off)


def test_restart_switch_refuses_garbage():
    out = _solve("sometimes")
    assert out.returncode != 0
    assert "DISCOPT_HIGHS_RESTART" in out.stderr


_SPLIT_SCRIPT = """
import json
import numpy as np
from discopt._rust import profile_counters_py, profile_reset_py
from discopt.solvers import milp_simplex
rng = np.random.default_rng(20260828)
a = rng.integers(0, 100, size=(4, 30)).astype(float)
b = np.floor(a.sum(axis=1) / 2.0)
profile_reset_py()
r = milp_simplex.solve_milp(c=np.zeros(30), A_eq=a, b_eq=b, bounds=[(0.0, 1.0)] * 30,
                            integrality=np.ones(30, dtype=int), max_nodes=5000)
c = {k: int(v) for k, v in profile_counters_py().items() if "Restart" in k}
print("@@" + json.dumps({"status": str(r.status), "nodes": int(r.node_count), "ctr": c}))
"""


def test_restarted_model_keeps_its_rows_and_pools_every_carried_cut():
    """`HPresolve::moveCutsToPool` runs on every restart, whatever else presolve does.

    A 4-row Cornuejols-Dawande market split (the instance of
    `test_issue_1066_milp_cut_budget`) restarts in the tree, and the restart's presolve
    reduces nothing. The carried cuts used to stay in the restarted model as rows when
    presolve reduced nothing, and every later restart appended its cuts on top: 4 -> 19
    -> 36 -> ... -> 95 model rows over six restarts, which doubled the wall time of the
    node-capped solve at equal node counts. HiGHS 1.16.1 restarts the same instance six
    times in 55001 nodes and reports "Model after restart has 4 rows" each time.
    """
    env = dict(os.environ, DISCOPT_PROFILE="1", DISCOPT_MILP_CUT_BUDGET="0")
    env.pop("DISCOPT_HIGHS_RESTART", None)
    out = subprocess.run(
        [sys.executable, "-c", _SPLIT_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    r = _result(out)
    ctr = r["ctr"]
    # The probe fired: at least two restarts, so a restarted model was restarted again.
    assert ctr.get("HighsRestartsTree", 0) >= 2, r
    assert ctr.get("HighsRestartCutsCarried", 0) > 0, r
    # The carried cuts reached the cut pool, and no restarted search started from more
    # than the model's 4 rows (the cuts are not model rows).
    assert ctr.get("HighsRestartCutsPooled", 0) > 0, r
    assert 1 <= ctr.get("HighsRestartModelRowsMax", 0) <= 4, r
    assert r["nodes"] <= 5000, r


def _dump_counters(stderr: str) -> list[dict[str, int]]:
    """The per-solve counter blocks ``DISCOPT_PROFILE=1`` prints to stderr, in order."""
    blocks: list[dict[str, int]] = []
    for ln in stderr.splitlines():
        if ln.startswith("--- simplex pivot categorization ---"):
            blocks.append({})
            continue
        parts = ln.split()
        if blocks and len(parts) == 2 and parts[1].isdigit() and ln.startswith("  "):
            blocks[-1][parts[0]] = int(parts[1])
    return blocks


def test_restart_does_not_reset_the_solve_profile():
    """#2457: the per-solve profile a restarting solve prints covers every one of its
    searches, not only the last.

    A restarted search re-enters the driver at depth 0 after the search it replaces
    has returned, and ``profile::begin_solve`` used to reset the counters there, so the
    block ``DISCOPT_PROFILE=1`` prints (what the flag panels parse) held only the last
    restarted search. In-process readers did not see it: ``profile_counters_py`` reads
    run totals, which ``reset`` leaves alone. Measured on this instance (one root
    restart): ``PreRootHeurRuns`` 1 -> 2 (once per top-level root),
    ``HighsRestartCutsCarried`` 0 -> 67 (counted before the restarted search starts),
    ``RootCutRounds`` 28 -> 54; the solve's answer is unchanged.
    """
    env = dict(os.environ, DISCOPT_LP_ENGINE="rust", DISCOPT_PROFILE="1")
    # The incumbent repair's 16 dense least-squares solves take 0.24 s on one BLAS thread
    # and 5 to 6 s when four threads per process share busy cores, as under ``-n 4``.
    env["OMP_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("DISCOPT_HIGHS_RESTART", None)
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(INSTANCE)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    r = _result(out)
    blocks = [b for b in _dump_counters(out.stderr) if b.get("HighsRestartsRoot", 0) > 0]
    assert len(blocks) == 1, (len(blocks), out.stderr[-2000:])
    b = blocks[0]
    searches = b["HighsRestartsRoot"] + b.get("HighsRestartsTree", 0) + 1
    # Every top-level root ran the pre-root heuristics, so the block counts at least
    # one per search (the #2457 block held only the last search's: 1 for 2). Not
    # ``==``: a top-level fallback search on the unreduced box (a restarted problem
    # whose reduced answer did not verify) is a further top-level root and runs them
    # too unless a repaired point seeds it. Measured on this instance: main 2 runs for 2
    # searches (the fallback was seeded); #2225's branch 3 (an unseeded fallback).
    assert b.get("PreRootHeurRuns", 0) >= searches, (b.get("PreRootHeurRuns"), searches)
    # The restart's own telemetry (incremented before the restarted search begins)
    # survived.
    assert b.get("HighsRestartCutsCarried", 0) > 0, b.get("HighsRestartCutsCarried")
    assert r["cert"], r
