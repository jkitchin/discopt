"""#2224's Lights-Out fixture, after ``DISCOPT_MILP_PREINC_SCORE`` was retired.

The fixture ``data/issue_2224/enlight8_perm3.mps.gz`` is MIPLIB 2017 ``enlight8`` (8x8
Lights-Out parity rows ``x_c + sum_{4-nbrs} x - 2 y_c = 1``, ``x`` binary, ``y`` integer)
with its columns and rows permuted by ``numpy.random.default_rng(3).permutation`` (the
performance-variability probe of the #2224 entry experiment). The optimum is 27 (MIPLIB
2017 ``.solu``; HiGHS 1.15.1 proves it on this copy).

History. #2224 raised the cutoff/inference branching weight from HiGHS's ``1e-4`` to 1
while the search had no incumbent, because on this puzzle HiGHS's weights then ended
5,000 nodes with no incumbent. From ``effb024`` (#2425) HiGHS's weights certify it, in
fewer nodes than the raised weight (1,287 vs 4,314 on ``34e0728``; #2457). The flag's
re-panel (``highs-mip-replacement-plan.md`` §8.16 amendment) found it no help anywhere
and worse where it fired, so it was retired (flag audit row).

What this guards now: the HiGHS-design search with HiGHS's weights certifies the puzzle
under a work budget, and the retired variable is not read (setting it, even to garbage,
changes nothing). Work budget, not a wall clock: the ``time_limit`` is a backstop well
above the measured ~5 s per run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.correctness]

FIXTURE = Path(__file__).parent / "data" / "issue_2224" / "enlight8_perm3.mps.gz"
OPTIMUM = 27.0

_PROBE = r"""
import json, sys
import discopt._rust as R
import discopt.modeling as dm
m = dm.from_mps(sys.argv[1])
R.profile_reset_py()
r = m.solve(time_limit=600, gap_tolerance=1e-4, max_nodes=5000, deterministic=True)
c = {k: int(v) for k, v in R.profile_counters_py().items()}
print("ROW " + json.dumps({"status": r.status, "cert": bool(r.gap_certified),
                           "obj": r.objective, "bound": r.bound, "nodes": int(r.node_count),
                           "runs": c.get("HighsMipSearchRuns", 0),
                           "counters": sorted(c)}))
"""


def _run(retired_value: str | None) -> dict:
    """One solve on the in-house MILP engine, the route the retired flag acted in.

    #2226: HiGHS is the default MILP route under ``DISCOPT_LP_ENGINE=auto``, so a bare
    environment never reaches the HiGHS-design search; pin the Rust engine.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env["DISCOPT_LP_ENGINE"] = "rust"
    env["DISCOPT_PROFILE"] = "1"
    if retired_value is not None:
        env["DISCOPT_MILP_PREINC_SCORE"] = retired_value
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, str(FIXTURE)],
        env=env, capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    rows = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
    assert p.returncode == 0 and len(rows) == 1, p.stderr[-3000:]
    return json.loads(rows[0][4:])


def test_highs_weights_certify_the_permuted_lights_out_puzzle():
    base = _run(None)
    # The HiGHS-design search ran and certified the optimum within the node budget.
    assert base["runs"] > 0, base
    assert base["cert"], base
    assert base["obj"] == pytest.approx(OPTIMUM, abs=1e-6), base
    assert base["bound"] <= OPTIMUM + 1e-6, base
    assert "PreIncScoreBranchings" not in base["counters"], base["counters"]
    # The retired variable is not read: garbage neither panics nor changes the search.
    junk = _run("maybe")
    for k in ("status", "cert", "obj", "bound", "nodes"):
        assert junk[k] == base[k], (k, junk, base)
