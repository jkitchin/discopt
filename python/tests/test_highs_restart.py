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
