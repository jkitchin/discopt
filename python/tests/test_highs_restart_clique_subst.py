"""`DISCOPT_HIGHS_RESTART_CLIQUE_SUBST` (#2452 item 2): clique substitutions in a restart.

HiGHS counts the columns its clique table substituted out (`x_c = x_r` or
`x_c = 1 - x_r`) as inactive when it decides to restart
(`percentageInactiveIntegers`), and the restart's presolve removes them
(`applyConflictGraphSubstitutions`). With the flag on, the Rust engine does both: the
restart triggers count the substituted columns, and each restart hands the
substitutions to its re-presolve as equations. Default ON since its §5 panel
(2026-12-07); `=0` opts out.

`issue-2446` (from HiGHS's `check/instances`, MIT; `data/milp_search_sepa/
issue-2446.mps.gz`, optimum -785.3552363) restarts at the root once with two
substitutions in its clique table (about 1.6 s per solve on the Rust engine). fiber
(MIPLIB 3), the first fixture, lost its substitutions when the lurking bounds and the
#2448 base's later changes fixed its columns first. The test checks that the
substitutions reached the restart (CLAUDE.md §6), that OFF hands over none, that both
arms certify the same optimum, and that garbage in the variable is refused.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

INSTANCE = Path(__file__).parent / "data" / "milp_search_sepa" / "issue-2446.mps.gz"
OPTIMUM = -785.3552363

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


# One solve per test: together they took 5.8 to 16.1 s in CI, over the 15 s budget twice.
@pytest.mark.parametrize("value", [None, "0"], ids=["default", "off"])
def test_clique_substitutions_reach_the_restart_and_keep_the_answer(value):
    r = _result(_solve(value))
    c = r["ctr"]
    if value is None:
        # The probe fired: the table had substitutions, a restart happened, and the
        # substitutions were handed to it.
        assert c.get("HighsCliqueSubstAtSearchStart", 0) > 0, c
        assert c.get("HighsRestartsRoot", 0) + c.get("HighsRestartsTree", 0) >= 1, c
        assert c.get("HighsRestartCliqueSubst", 0) > 0, c
    else:
        # `=0`: none handed over (the diagnostic count still sees the table).
        assert c.get("HighsRestartCliqueSubst", 0) == 0, c
    assert r["cert"], r
    assert r["obj"] == pytest.approx(OPTIMUM, rel=1e-6, abs=1e-6), r
    # The instance is a MAXIMIZATION (`OBJSENSE MAX`): the dual bound is an upper
    # bound, so a sound one is at least the optimum, and a certificate at
    # `gap_tolerance=1e-4` puts it within that gap of the incumbent. (This check once
    # read `bound <= obj + 1e-6|obj|`, the minimization direction; it passed only while
    # the certified gap happened to be under 1e-6, and failed on a valid bound of
    # -785.3319, gap 2.97e-5, when #2705's refactorization clock changed the path.)
    assert r["bound"] >= OPTIMUM - 1e-6 * abs(OPTIMUM), r
    assert r["bound"] - r["obj"] <= 1e-4 * abs(r["obj"]) + 1e-9, r


def test_clique_subst_switch_refuses_garbage():
    out = _solve("sometimes")
    assert out.returncode != 0
    assert "DISCOPT_HIGHS_RESTART_CLIQUE_SUBST" in out.stderr
