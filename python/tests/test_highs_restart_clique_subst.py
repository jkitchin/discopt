"""`DISCOPT_HIGHS_RESTART_CLIQUE_SUBST` (#2452 item 2): clique substitutions in a restart.

HiGHS counts the columns its clique table substituted out (`x_c = x_r` or
`x_c = 1 - x_r`) as inactive when it decides to restart
(`percentageInactiveIntegers`), and the restart's presolve removes them
(`applyConflictGraphSubstitutions`). With the flag on, the Rust engine does both: the
restart triggers count the substituted columns, and each restart hands the
substitutions to its re-presolve as equations. Default ON since its §5 panel
(2026-12-07); `=0` opts out.

fiber (MIPLIB 3, `data/milp_search_sepa/fiber.mps.gz`, optimum 405935.18) restarts at
the root four times with three substitutions in its clique table (about 1.5 s per solve
on the Rust engine, with `DISCOPT_HIGHS_LURKING_REDCOST=0`; see `_solve`). The test
checks that the substitutions reached the restarts (CLAUDE.md §6), that OFF hands over
none, that both arms certify the known optimum, and that garbage in the variable is
refused.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

INSTANCE = Path(__file__).parent / "data" / "milp_search_sepa" / "fiber.mps.gz"
OPTIMUM = 405935.18

_SCRIPT = """
import json, sys
import discopt.modeling as dm
from discopt._rust import profile_counters_py, profile_reset_py
m = dm.from_mps(sys.argv[1])
profile_reset_py()
r = m.solve(time_limit=120.0, gap_tolerance=1e-4)
c = {k: int(v) for k, v in profile_counters_py().items() if "Restart" in k or "Subst" in k}
print("@@" + json.dumps({"obj": r.objective, "bound": r.bound,
                         "cert": bool(r.gap_certified), "ctr": c}))
"""


def _solve(value: str | None):
    env = dict(os.environ, DISCOPT_LP_ENGINE="rust", DISCOPT_PROFILE="1")
    env.pop("DISCOPT_HIGHS_RESTART_CLIQUE_SUBST", None)
    env.pop("DISCOPT_HIGHS_RESTART", None)
    # The lurking bounds (`DISCOPT_HIGHS_LURKING_REDCOST`, default ON) fix fiber's root
    # columns before its clique table substitutes any: with them on, fiber restarts once
    # with no substitutions. Off here so the test reaches this flag's mechanism.
    env["DISCOPT_HIGHS_LURKING_REDCOST"] = "0"
    if value is not None:
        env["DISCOPT_HIGHS_RESTART_CLIQUE_SUBST"] = value
    return subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(INSTANCE)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _result(out):
    assert out.returncode == 0, out.stderr[-2000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("@@")]
    assert line, out.stdout[-2000:]
    return json.loads(line[-1][2:])


def test_clique_substitutions_reach_the_restart_and_keep_the_answer():
    on = _result(_solve(None))  # the default
    off = _result(_solve("0"))
    c = on["ctr"]
    # The probe fired: the table had substitutions, a restart happened, and the
    # substitutions were handed to it.
    assert c.get("HighsCliqueSubstAtSearchStart", 0) > 0, c
    assert c.get("HighsRestartsRoot", 0) + c.get("HighsRestartsTree", 0) >= 1, c
    assert c.get("HighsRestartCliqueSubst", 0) > 0, c
    # `=0`: none handed over (the diagnostic count still sees the table).
    assert off["ctr"].get("HighsRestartCliqueSubst", 0) == 0, off["ctr"]
    assert on["cert"] and off["cert"], (on, off)
    for r in (on, off):
        assert r["obj"] == pytest.approx(OPTIMUM, rel=1e-6, abs=1e-6), r
    for r in (on, off):
        assert r["bound"] <= r["obj"] + 1e-6 * max(1.0, abs(r["obj"])), r


def test_clique_subst_switch_refuses_garbage():
    out = _solve("sometimes")
    assert out.returncode != 0
    assert "DISCOPT_HIGHS_RESTART_CLIQUE_SUBST" in out.stderr
