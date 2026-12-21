"""#2747: a primal unbounded ray is not refused over FTRAN roundoff entries.

``data/lp_2747_gas11.mps.gz`` is HiGHS 1.15.1's ``check/instances/gas11.mps`` (MIT; see
``THIRD_PARTY_NOTICES.md``), an unbounded LP. On the Rust engine under the synthetic
refactorization clock (#2705), primal phase 2 met a ray whose free column carried
d_j = -1.07e-14 against max|d| = 82.7 (roundoff floor ``eps * 82.7`` = 1.8e-14), alone in
its row. The ray certificate's relative row test read that as a residual of 1 and refused
the ray, so the LP ended ``Numerical``, and the dense and feral retries re-ran the whole
solve four times per entry: 3,456 phase-1 pivots and 68 refactorizations instead of 846 and
20. ``ray_certifies_unbounded`` now zeroes entries at or below ``eps * max|d|`` before
checking the cleaned ray.

Second, the pure-LP route's cold dual (``cold_dual_csc``) leaves gas11 to its fallback, the
primal from the slack start, which certifies the ray, and then refused that verdict
(it kept only ``Optimal`` and ``Infeasible``), so the binding re-solved the LP by the cold
primal to reach the same ``Unbounded``: 9.5 ms of a 25 ms solve. The verdict is now kept
when its ray certifies on the original data.

The verdict was ``unbounded`` before the fix too (a retry reached it); what the test pins is
that no solve on the way is refused: no ray rejected, no ``Numerical`` verdict, no retry.
The clock is read once per process, so the solve runs in a subprocess with it at its
default.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

FIXTURE = Path(__file__).parent / "data" / "lp_2747_gas11.mps.gz"

CHILD = r"""
import gzip, json, os, sys, tempfile, warnings
warnings.simplefilter("ignore")
import discopt._rust as _rust
import discopt.modeling as dm

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "gas11.mps")
    with open(path, "wb") as f:
        f.write(gzip.decompress(open(sys.argv[1], "rb").read()))
    model = dm.from_mps(path)
_rust.profile_reset_py()
r = model.solve(time_limit=60)
print(json.dumps({"status": r.status, "ctr": _rust.profile_counters_py()}))
"""


def test_gas11_unbounded_ray_certifies_without_a_retry():
    env = dict(os.environ, DISCOPT_LP_ENGINE="rust", DISCOPT_PROFILE="1")
    env.pop("DISCOPT_LP_REFAC_SYNTHETIC_CLOCK", None)
    p = subprocess.run(
        [sys.executable, "-c", CHILD, str(FIXTURE)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert p.returncode == 0, p.stderr[-3000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    ctr = out["ctr"]
    assert out["status"] == "unbounded", out["status"]
    # Prove the probe fired (CLAUDE.md §6): the primal certified a ray.
    assert ctr.get("UnboundedRayCertified", 0) > 0, ctr
    # The defect: a refused ray, a `Numerical` verdict, and the retries it triggers.
    for name in (
        "UnboundedRejectRowResidual",
        "LpVerdictNumerical",
        "LpDenseRetries",
        "LuHFactorFeralRetries",
    ):
        assert ctr.get(name, 0) == 0, (name, ctr)
    # And the roundoff zeroing is what let the ray through.
    assert ctr.get("UnboundedRayRoundoffZeroed", 0) > 0, ctr
    # The cold dual's fallback primal decides the LP, and the verdict is kept: no
    # second, cold primal solve to reach the same `Unbounded` (one certified ray).
    assert ctr.get("ColdDualUnboundedKept", 0) == 1, ctr
    assert ctr.get("UnboundedRayCertified", 0) == 1, ctr
