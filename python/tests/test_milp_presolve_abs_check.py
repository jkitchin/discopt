"""`DISCOPT_MILP_PRESOLVE_ABS_CHECK`: HiGHS's absolute check of a postsolved MILP point.

The MILP driver verifies a postsolved point on the original rows at
``1e-6 * (1 + |activity|)``. HiGHS checks the same point at an absolute
``mip_feasibility_tolerance`` (1e-6) and repairs it with the fixed-integer LP when it
misses. On a row with a large activity the relative check keeps a point HiGHS would
repair. Fixture: the clay0203 GDP master of ``test_milp_default_box`` (one row of
activity 7467 missed by 7e-6 after ``strengthenInequalities``; HiGHS returns the
vertex at 1.4e-14). With the flag on, the repair replaces the point when it verifies
absolutely and keeps the reduced verdict; otherwise the point is kept as before.
Default ON since its MIPLIB-38 panel (114/114 either way, `incorrect_count=0`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

_SCRIPT = """
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import test_milp_default_box as t
from discopt.solvers import milp_simplex as ms
from discopt._rust import profile_counters_py, profile_reset_py
c, a_ub, b_ub, bounds, integ = t._load()
profile_reset_py()
r = ms.solve_milp(c, a_ub, b_ub, None, None, bounds, integ, time_limit=60.0)
ctr = {k: int(v) for k, v in profile_counters_py().items() if k.startswith("MilpPresolveAbs")}
viol = float(np.max(a_ub @ np.asarray(r.x) - b_ub))
print("@@" + json.dumps({"status": r.status.name, "obj": r.objective, "bound": r.bound,
                         "viol": viol, "ctr": ctr}))
"""

_TRUE_OPT = 41420.2719511956


def _run(flag: str | None, probe: str = "0"):
    # Big-M tightening at the entry makes this model's point exact on its own, so the
    # check has nothing to do; off by default here to keep the polish path covered.
    env = dict(os.environ, DISCOPT_PROFILE="1", DISCOPT_MILP_NOISE_PROBE=probe)
    env.pop("DISCOPT_MILP_PRESOLVE_ABS_CHECK", None)
    if flag is not None:
        env["DISCOPT_MILP_PRESOLVE_ABS_CHECK"] = flag
    return subprocess.run(
        [sys.executable, "-c", _SCRIPT, os.path.dirname(__file__)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )


def _result(out):
    assert out.returncode == 0, out.stderr[-2000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("@@")]
    assert line, out.stdout[-2000:]
    return json.loads(line[-1][2:])


def test_absolute_check_polishes_the_point():
    on = _result(_run("1"))
    off = _result(_run("0"))
    # The probe fired (CLAUDE.md section 6): with the flag on the check failed once and
    # the repair replaced the point; with it off neither counter moved.
    assert on["ctr"]["MilpPresolveAbsCheckFailed"] >= 1, on
    assert on["ctr"]["MilpPresolveAbsPolished"] >= 1, on
    assert not any(off["ctr"].values()), off
    # The premise: the relative check alone keeps a point that misses absolutely.
    assert off["viol"] > 1e-6, off
    # On: the point meets every row absolutely, the answer is the true optimum, and the
    # certificate holds.
    for r in (on, off):
        assert r["status"] == "OPTIMAL", r
        assert r["bound"] <= _TRUE_OPT + 1e-6 * abs(_TRUE_OPT), r
        assert r["bound"] <= r["obj"] + 1e-9 * abs(r["obj"]), r
    assert on["viol"] <= 1e-6, on
    assert on["obj"] == pytest.approx(_TRUE_OPT, rel=1e-9), on


def test_the_default_point_is_exact():
    r = _result(_run(None, probe="1"))
    assert r["status"] == "OPTIMAL", r
    assert r["viol"] <= 1e-6, r
    assert r["obj"] == pytest.approx(_TRUE_OPT, rel=1e-9), r


def test_absolute_check_switch_refuses_garbage():
    out = _run("sometimes")
    assert out.returncode != 0
    assert "DISCOPT_MILP_PRESOLVE_ABS_CHECK" in out.stderr
