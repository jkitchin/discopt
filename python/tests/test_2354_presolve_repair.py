"""#2354: a postsolved MILP point that misses an original row is repaired, not discarded.

The MILP driver solves a presolved (reduced) problem, postsolves its incumbent and
re-checks it on the original rows at 1e-6. Before #2354 a point that failed that
check threw the whole reduced search away and the original problem was solved cold.
Now the integers are fixed and the original LP is re-solved for the continuous columns
(HiGHS's ``transformNewIntegerFeasibleSolution`` repair). The repaired point must pass
the same, unchanged check.

Fixture: a captured OA master of ``portfol_roundlot`` (MINLPLib; master 29 of the
``mip-nlp``/``oa`` solve with ``DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST=0``). Lot rows pin
each holding at ``n_k / lot_k``; under the old aggregation order the reduced search's
point misses an original row, the fixed-integer LP repairs it, and the result
certifies at 0.0282902105 (measured on #2448's branch: 1 attempt, 1 repair, 0 seeds).
The first capture of this test (measured on ``origin/main`` 16e678f2d before the
repair existed) was re-solved cold after the reduced search; it stopped reaching the
repair after #2448's search changes and was replaced by master 28. Master 28 stops
reaching it under ``DISCOPT_HIGHS_ROOT_RC_CUTOFF=1`` (default OFF) and was replaced by
master 29, which in turn stopped reaching it once main's #2445 dive reliability reset and
#2451 RENS retry were merged in (it ran to the 5000-node limit, uncertified). This is
master 21 of a fresh capture on that merged build, same instance and pin (1 attempt, 1
repair, 0 seeds, certifies 0.0282902100 in 1031 nodes; 1003 with #2448's defaults, which
turn those two main flags back off, #2454).
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

DATA = pathlib.Path(__file__).parent / "data" / "milp_2354_presolve_repair.npz"

_PROBE = r"""
import sys, numpy as np
import discopt._rust as R
d = np.load(sys.argv[1])
a = [d[f"a{i}"] for i in range(14)]
args = [a[0], int(a[1]), int(a[2]), a[3], a[4], a[5], a[6], a[7], a[8], a[9], int(a[10]),
        float(a[11]), int(a[12]), float(a[13])]
out = R.solve_milp_csc_py(*args, root_cuts=int(d["root_cuts"]), cut_rounds=int(d["cut_rounds"]),
                          cut_select=True, cmir_cuts=True, time_limit_s=120.0)
np.save(sys.argv[2], np.asarray(out[1], dtype=float))
print("RESULT", out[0], repr(out[2]), repr(out[3]), out[4], flush=True)
ctr = dict(R.profile_counters_py())
print("COUNTERS", ctr["MilpPresolveRepairAttempts"], ctr["MilpPresolveRepaired"],
      ctr["MilpPresolveRepairSeeded"], flush=True)
"""


# The fixture reaches the repair only on the search trajectory it was captured on.
# ``DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST`` (#2433) changes the reduced problem itself:
# the lot rows are substituted before the budget row is aggregated, the reduced budget
# row keeps its own scale, and the reduced search's point passes the check directly.
# The repair arm pins the aggregation order the fixture was captured under, and only
# that: the "default" arm holds the shipped defaults to the same result and point check.
# Retiring that flag's ``=0`` therefore needs a new repair fixture first.
# Re-captured once already (#2448): the first capture also pinned
# ``DISCOPT_MILP_CONFLICT``, ``DISCOPT_MILP_CLIQUE_DOMAIN`` and
# ``DISCOPT_LP_PERTURB_PRIMAL_CLEANUP`` off, and the HiGHS-design search work of #2448
# moved its trajectory so that no pin combination reached the repair any more.
# ``DISCOPT_HIGHS_NODE_BASIS`` (default ON since the #2674 bundle) restores a node's
# basis HiGHS's way, which moves the reduced search off the captured trajectory; the
# repair arm pins it off too (measured 2026-12-21: with it on, the repair is not reached).
# ``DISCOPT_LP_PRIMAL_PIVOT_REFUSAL`` (#2894) moves it off too, and is pinned likewise.
_ARMS = {
    "repair": {
        "DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST": "0",
        "DISCOPT_HIGHS_NODE_BASIS": "0",
        "DISCOPT_LP_PRIMAL_PIVOT_REFUSAL": "0",
    },
    "default": {},
}


@pytest.mark.parametrize("arm", sorted(_ARMS))
def test_postsolved_point_is_repaired_and_verifies(tmp_path, arm):
    xfile = tmp_path / "x.npy"
    env = dict(os.environ, DISCOPT_MILP_PRESOLVE_LOG="1", RAYON_NUM_THREADS="1")
    for k in (
        "DISCOPT_MILP_CONFLICT",
        "DISCOPT_MILP_CLIQUE_DOMAIN",
        "DISCOPT_LP_PERTURB_PRIMAL_CLEANUP",
        "DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST",
        "DISCOPT_HIGHS_NODE_BASIS",
        "DISCOPT_LP_PRIMAL_PIVOT_REFUSAL",
    ):
        env.pop(k, None)
    env.update(_ARMS[arm])
    # The repair counters accumulate only under DISCOPT_PROFILE; the probe reads the
    # cumulative totals (`profile_counters_py`), which the end-of-solve dump leaves intact.
    env["DISCOPT_PROFILE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(DATA), str(xfile)],
        capture_output=True,
        text=True,
        env=env,
        timeout=240,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    log = proc.stderr
    # Neither arm may give up on the reduced search and re-solve the original cold.
    assert "failed verification; solving the original" not in log
    assert "repair did not verify" not in log
    if arm == "repair":
        _assert_repair_path(proc)
    _assert_point_verifies(proc, xfile)


def _assert_repair_path(proc):
    log = proc.stderr
    # The fixture must still reach the path under test (CLAUDE.md section 6). If a
    # presolve change stops it from failing verification, this test no longer
    # exercises the repair and has to be re-captured.
    assert "postsolved point failed verification" in log, log[-4000:]
    assert "repaired by the fixed-integer LP" in log, log[-4000:]
    # The instrument must see the path the log shows (section 6): a counter reading 0
    # here would let a probe report "no repairs" on a run that made one.
    ctr = next(s for s in proc.stdout.splitlines() if s.startswith("COUNTERS"))
    attempts, repaired, seeded = (int(v) for v in ctr.split()[1:])
    assert attempts >= 1 and repaired >= 1, ctr
    assert seeded == 0, ctr


def _assert_point_verifies(proc, xfile):
    line = next(s for s in proc.stdout.splitlines() if s.startswith("RESULT"))
    _, status, obj, bound, _nodes = line.split()
    obj, bound = float(obj), float(bound)
    assert status == "optimal", line
    assert bound <= obj, line

    # The returned point passes the original-model check: equality rows of the
    # standard form, the box, integrality and the reported objective.
    d = np.load(DATA)
    c, m, n = d["a0"], int(d["a1"]), int(d["a2"])
    col_ptr, row_idx, vals = d["a3"], d["a4"], d["a5"]
    b, lb, ub, ints, ns = d["a6"], d["a7"], d["a8"], d["a9"], int(d["a10"])
    x = np.load(xfile)
    assert x.shape == (n,) or x.shape == (ns,), x.shape
    xs = np.zeros(n)
    xs[: x.shape[0]] = x
    checked = 0
    act = np.zeros(m)
    for j in range(ns):
        for k in range(col_ptr[j], col_ptr[j + 1]):
            act[row_idx[k]] += vals[k] * xs[j]
    # Row i is `act_i + s_i = b_i` with its slack column(s) boxed: the implied slack
    # value must lie in the slack's box, within the 1e-6 relative check.
    slack_of = {}
    for j in range(ns, n):
        for k in range(col_ptr[j], col_ptr[j + 1]):
            slack_of.setdefault(row_idx[k], []).append((j, vals[k]))
    for i in range(m):
        r = b[i] - act[i]
        tol = 1e-6 * (1.0 + abs(act[i]))
        cols = slack_of.get(i, [])
        if not cols:
            assert abs(r) <= tol, (i, r)
        else:
            assert len(cols) == 1, (i, cols)
            j, a = cols[0]
            lo, hi = sorted((a * lb[j], a * ub[j]))
            assert lo - tol <= r <= hi + tol, (i, r, lo, hi)
        checked += 1
    for j in range(ns):
        t = 1e-6 * (1.0 + abs(xs[j]))
        assert lb[j] - t <= xs[j] <= ub[j] + t, (j, xs[j])
        checked += 1
    for j in ints:
        assert abs(xs[j] - round(xs[j])) <= 1e-5, (j, xs[j])
        checked += 1
    assert abs(float(c[:ns] @ xs[:ns]) + float(d["a11"]) - obj) <= 1e-9 * (1 + abs(obj))
    assert checked == m + ns + len(ints) and checked > 0
