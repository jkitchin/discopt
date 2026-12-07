"""#2225: the root batch the HiGHS search takes over runs no strong branching.

(The HiGHS search is the Rust port in discopt-core; this needs no highspy.)

Its hint and pseudocost samples were discarded by that search, so the probes were
dead work: on a MIPcc27 ``neos-5115982-kedron`` IIS probe one root call took 88.8 s
of a 95.7 s solve (HiGHS: 0.15 s). ``DISCOPT_HIGHS_ROUTE_ROOT_SB=1`` restores it.
Run in subprocesses: the switch and the profile counters are read once per process.
"""

import json
import os
import subprocess
import sys

import pytest

SCRIPT = r"""
import json, numpy as np
import discopt._rust as R
from discopt.solvers.milp_handle import MilpHandle
rng = np.random.default_rng(7)
n, m = 30, 12
A = rng.integers(1, 20, size=(m, n)).astype(float)
c = -rng.integers(1, 30, size=n).astype(float)
rhs = A.sum(1) * 0.37
h = MilpHandle(c, A, np.full(m, -np.inf), rhs, np.zeros(n), np.ones(n), np.ones(n, bool))
r = h.solve(time_limit=60)
ctr = R.profile_counters_py()
print(json.dumps(dict(status=r.status, obj=r.objective, nodes=r.nodes,
    skipped=ctr["HighsRouteRootSbSkipped"], runs=ctr["HighsMipSearchRuns"])))
"""


def _run(extra):
    env = {k: v for k, v in os.environ.items() if k != "DISCOPT_HIGHS_ROUTE_ROOT_SB"}
    env.update(DISCOPT_PROFILE="1", DISCOPT_PROFILE_QUIET="1", **extra)
    p = subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=240
    )
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_root_strong_branching_is_skipped_on_the_highs_route_2225():
    new = _run({})
    old = _run({"DISCOPT_HIGHS_ROUTE_ROOT_SB": "1"})
    assert new["runs"] >= 1 and old["runs"] >= 1  # the HiGHS route ran in both
    assert new["skipped"] >= 1, new
    assert old["skipped"] == 0, old
    # Dead work: the same tree and the same optimum either way.
    assert new["status"] == old["status"] == "optimal"
    assert new["nodes"] == old["nodes"]
    assert new["obj"] == pytest.approx(old["obj"], abs=1e-9)
