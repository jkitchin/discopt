"""#2225: the root repair dive carries its dual steepest-edge weights between steps.

Each step re-solves from the previous step's optimal basis with one bound changed;
recomputing exact weights there cost one BTRAN per row per step (on a MIPcc27
``neos-5115982-kedron`` IIS probe: 118 exact starts, the dive 2.04 s -> 0.81 s with the
carry). ``DISCOPT_DIVE_DSE_CARRY=0`` restores the recomputation. Pricing only: the
optimum is the same either way. Subprocesses: the switch is read once per process.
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
rng = np.random.default_rng(11)
n, m = 40, 8
A = rng.integers(1, 20, size=(m, n)).astype(float)
c = -rng.integers(1, 30, size=n).astype(float)
# Equality rows through a random 0/1 point: feasible, and rounding the root LP
# point almost never satisfies them, so the root runs its repair dive.
rhs = A @ (rng.random(n) < 0.5)
h = MilpHandle(c, A, rhs, rhs, np.zeros(n), np.ones(n), np.ones(n, bool))
r = h.solve(time_limit=120)
ctr = R.profile_counters_py()
print(json.dumps(dict(status=r.status, obj=r.objective, dives=ctr["DiveRuns"],
    steps=ctr["DiveSteps"], hits=ctr["DualDseCarryHits"])))
"""


def _run(extra):
    env = {k: v for k, v in os.environ.items() if not k.endswith("DSE_CARRY")}
    env.update(DISCOPT_PROFILE="1", DISCOPT_PROFILE_QUIET="1", **extra)
    p = subprocess.run(
        [sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=240
    )
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_repair_dive_carries_its_dse_weights_2225():
    # ``DISCOPT_LP_DUAL_DSE_CARRY`` (default ON since the #2674 bundle) carries weights
    # outside the dive too and counts into the same ``DualDseCarryHits``; pinned off in
    # both arms so the count isolates the dive's carry.
    new = _run({"DISCOPT_LP_DUAL_DSE_CARRY": "0"})
    old = _run({"DISCOPT_LP_DUAL_DSE_CARRY": "0", "DISCOPT_DIVE_DSE_CARRY": "0"})
    assert new["dives"] >= 1 and new["steps"] >= 2, new  # the dive ran and stepped
    assert new["hits"] >= 1, new
    assert old["hits"] == 0, old
    assert new["status"] == old["status"] == "optimal"
    assert new["obj"] == pytest.approx(old["obj"], abs=1e-9)
