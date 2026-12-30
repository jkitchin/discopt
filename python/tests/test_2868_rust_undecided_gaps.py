"""#2868: two places where the Rust engine came back undecided and HiGHS did not.

1. A node LP infeasible by a small real margin, but feasible once every row is relaxed
   by its full *relative* tolerance, was neither fathomed nor given a point, and the MILP
   ended ``unknown`` (``DISCOPT_MILP_TOL_ROBUST_ABS``).
2. ex14_1_7's root LP: the Rust simplex's dual carries entries of ~1e-10 where the exact
   dual is zero, and column bounds of 1e9 turned them into a bound 5.4e-5 short.
"""

from __future__ import annotations

import os
import subprocess
import sys

import discopt.modeling as dm
import numpy as np
from discopt.solvers import lp_milp_highs as L

NL = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl", "ex14_1_7.nl")

_BAND = """
import discopt.modeling as dm
import discopt.solver as S
# The Python MILP route, which reads DISCOPT_MILP_TOL_ROBUST_ABS (the python_routes fixture,
# in the child process).
S._crate_declines = lambda options: "a test of the Python routes"
def solve(t, half):
    # leaf0: x <= t - half; leaf1: x >= t + half; and x == t.
    m = dm.Model("band")
    x0 = m.continuous("x0", lb=0, ub=2 * t)
    x = m.continuous("x", lb=0, ub=2 * t)
    z = m.binary("z", shape=(2,))
    m.subject_to(z[0] + z[1] == 1)
    m.subject_to(x <= t - half + (t + half) * (1 - z[0]))
    m.subject_to(x >= (t + half) * z[1])
    m.subject_to(x == x0)
    m.subject_to(x0 == t)
    m.minimize(x0)
    return m.solve(time_limit=20).status
for t, half in {cases}:
    print("RESULT", t, half, solve(t, half))
"""


def _statuses(cases, **env):
    """Statuses in a fresh process: the Rust switches are read once per process."""
    full = {k: v for k, v in os.environ.items() if k != "DISCOPT_MILP_TOL_ROBUST_ABS"}
    full.update({"DISCOPT_LP_ENGINE": "rust"}, **env)
    out = subprocess.run(
        [sys.executable, "-c", _BAND.replace("{cases}", repr(cases))],
        env=full, capture_output=True, text=True, timeout=120, check=True,
    )  # fmt: skip
    got = [ln.split()[-1] for ln in out.stdout.splitlines() if ln.startswith("RESULT")]
    assert len(got) == len(cases), out.stdout + out.stderr
    return got


def test_small_real_infeasibility_is_proved():
    cases = [(t, 1e-5) for t in (1.0, 2.0, 3.0, 5.0)]
    assert _statuses(cases) == ["infeasible"] * 4
    # The probe bites: without the absolute-tolerance proof these are undecided.
    assert "unknown" in _statuses(cases, DISCOPT_MILP_TOL_ROBUST_ABS="0")


def test_miss_inside_the_tolerance_is_not_called_infeasible():
    """Every row can be met to 2e-7, inside the 1e-6 the solver accepts."""
    got = _statuses([(t, 2e-7) for t in (1.0, 2.0, 5.0)])
    assert "infeasible" not in got, got


def test_rust_certifies_the_ex14_1_7_root_lp(monkeypatch):
    from discopt._relax import mccormick_lp as ML
    from discopt.tightening import fbbt_box

    seen = []
    solve = L.solve_lp_std

    def spy(sf, **kw):
        seen.append(solve(sf, **{**kw, "engine": "rust"}))
        return seen[-1]

    monkeypatch.setattr(L, "solve_lp_std", spy)
    m = dm.from_nl(NL)
    bt = fbbt_box(m)
    r = ML.MccormickLPRelaxer(m).solve_at_node(bt.lb, bt.ub, time_limit=30.0)
    assert seen, "the verified LP route never ran"
    assert seen[-1].status == "optimal" and seen[-1].gap_certified, seen[-1].message
    assert -1e-6 <= r.lower_bound <= 1e-9


def test_denoised_dual_drops_only_noise():
    y = np.array([-0.5, 1.4e-10, 0.0, 1e-6])
    np.testing.assert_array_equal(L.denoised_dual(y), [-0.5, 0.0, 0.0, 1e-6])
    assert L.denoised_dual(np.array([1.0, 0.0, -2.0])) is None
    assert L.denoised_dual(np.zeros(3)) is None
    assert L.denoised_dual(np.zeros(0)) is None
