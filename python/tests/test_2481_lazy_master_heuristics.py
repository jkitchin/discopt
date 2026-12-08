"""#2481: the in-house MILP engine runs its primal heuristics under a lazy separator.

Before #2481 a lazy hook switched off the driver's pre-root heuristics and every
heuristic on its sub-MIP base, so the LP/NLP-BB master found a point only where a
node LP came out integral (``fo9``: 0 separator calls in 7,813 master nodes).
``DISCOPT_MILP_LAZY_HEUR`` runs them, and every point they find goes through the
separator (the fixed NLP) before it can become the incumbent.

The profile counters that show it are process-global and armed at start-up, so each
solve runs in its own interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_TLS2 = Path(__file__).parent / "data" / "minlplib_nl" / "tls2.nl"
_TLS2_OPT = 5.3  # minlplib.solu

_PROBE = r"""
import json, sys
import numpy as np
import discopt._rust as R
from discopt.modeling.core import from_nl
from discopt.warm_start import check_feasibility
m = from_nl(sys.argv[1])
r = m.solve(time_limit=60)
p = R.profile_counters_py()
feas = None
if r.x is not None:
    flat = np.concatenate([np.asarray(r.x[v.name], float).ravel() for v in m._variables])
    feas = check_feasibility(m, flat, tol=1e-5)[0]
print("RESULT " + json.dumps(dict(
    status=r.status, obj=r.objective, bound=r.bound, route=r.algorithm_route, feas=feas,
    separated=p["LazyHeurSeparated"], accepted=p["LazyHeurAccepted"])))
"""


def _solve_tls2(flag: str) -> dict:
    env = dict(
        os.environ,
        DISCOPT_PROFILE="1",
        DISCOPT_MILP_LAZY_HEUR=flag,
        # The HiGHS primal phase is off so the in-house engine's own points are measured.
        DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE="0",
    )
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, str(_TLS2)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, p.stderr[-2000:]
    out = json.loads(lines[0][len("RESULT ") :])
    # The route under test is the convex single tree on the in-house master.
    assert out["route"] and out["route"].startswith("mip-nlp/lp_nlp_bb"), out["route"]
    assert "master=simplex" in out["route"], out["route"]
    return out


@pytest.mark.parametrize("flag", ["0", "1"])
def test_tls2_certifies_with_a_verified_point_either_arm(flag):
    out = _solve_tls2(flag)
    assert out["status"] == "optimal"
    assert out["feas"] is True
    assert out["obj"] == pytest.approx(_TLS2_OPT, abs=1e-4)
    assert out["bound"] <= _TLS2_OPT + 1e-4


def test_heuristic_points_reach_the_separator_only_under_the_flag():
    on = _solve_tls2("1")
    off = _solve_tls2("0")
    # §6: the counters fired, and a heuristic point became the incumbent.
    assert on["separated"] > 0
    assert 0 < on["accepted"] <= on["separated"]
    assert off["separated"] == 0 and off["accepted"] == 0


def test_garbage_flag_is_refused():
    env = dict(os.environ, DISCOPT_MILP_LAZY_HEUR="maybe")
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, str(_TLS2)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "RESULT " not in p.stdout
    assert "DISCOPT_MILP_LAZY_HEUR" in p.stderr
