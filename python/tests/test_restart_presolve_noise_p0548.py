"""A HiGHS-design restart must not certify a bound above the optimum on p0548.

p0548 (MIPLIB 3, ``data/milp_search_sepa/p0548.mps.gz``, optimum 8691) restarts at the
root three times on the Rust engine. Before the fix, the third restart's presolve left a
cancellation leftover ``1.7e-10 x_24 + s = 304.0000000001871`` with
``s >= 304.0000000001871`` in the reduced model. Presolve's own rules refuse such an
entry (``Work::is_noise``), but the search's root FBBT read the row exactly, fixed the
binary ``x_24 = 0`` that the optimum has at 1, and the solve certified 8763 with bound
8763 (``DISCOPT_HIGHS_RESTART=0`` certified 8691). ``Work::cancel_entry`` now removes a
leftover up to HiGHS's ``small_matrix_value`` (1e-9) when its reach over the column's
box is at most 1e-9, relaxing the row's sides by that reach; the Rust unit test
``a_small_matrix_value_leftover_with_a_tiny_reach_is_removed`` pins the rule.

The test checks that restarts happened (so the path is exercised, CLAUDE.md §6) and that
the certified objective and bound are the known optimum.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

INSTANCE = Path(__file__).parent / "data" / "milp_search_sepa" / "p0548.mps.gz"
OPTIMUM = 8691.0

_SCRIPT = """
import json, sys
import discopt.modeling as dm
from discopt._rust import profile_counters_py, profile_reset_py
m = dm.from_mps(sys.argv[1])
profile_reset_py()
r = m.solve(time_limit=120.0, gap_tolerance=1e-4)
c = {k: int(v) for k, v in profile_counters_py().items() if "Restart" in k}
print("@@" + json.dumps({"obj": r.objective, "bound": r.bound,
                         "cert": bool(r.gap_certified), "ctr": c}))
"""


def test_p0548_restarts_certify_the_optimum():
    env = dict(os.environ, DISCOPT_LP_ENGINE="rust", DISCOPT_PROFILE="1")
    env.pop("DISCOPT_HIGHS_RESTART", None)
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(INSTANCE)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("@@")]
    assert line, out.stdout[-2000:]
    r = json.loads(line[-1][2:])
    c = r["ctr"]
    assert c.get("HighsRestartsRoot", 0) + c.get("HighsRestartsTree", 0) >= 1, c
    assert r["cert"], r
    assert abs(r["obj"] - OPTIMUM) <= 1e-6, r
    assert r["bound"] <= OPTIMUM + 1e-6, r
