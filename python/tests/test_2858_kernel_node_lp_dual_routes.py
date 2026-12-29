"""#2858: the native kernel's node LPs are solved by the dual simplex first.

``DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES`` sends a node LP whose warm dual breaks down to a
presolved dual before the cold primal, and ``DISCOPT_LP_DUAL_SLIVER_COLUMNS`` lets the
dual ratio test use a column whose box is narrower than the tolerance. Both change how an
LP is solved, not what it proves, so every arm certifies the same optimum. The flags are
read once per process, hence the subprocesses.

The LP-level regression tests are the ``*_2858`` tests in
``crates/discopt-core/src/lp/simplex/dual.rs``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

SLIVER = "DISCOPT_LP_DUAL_SLIVER_COLUMNS"
ROUTES = "DISCOPT_KERNEL_NODE_LP_DUAL_ROUTES"

_CHILD = """
import json
import discopt.modeling as dm
from discopt._rust import profile_counters_py

m = dm.Model("pool")
y = m.binary("y", shape=(3,))
x = m.continuous("x", shape=(3,), lb=0, ub=10)
q = m.continuous("q", shape=(2,), lb=0.5, ub=3)
m.subject_to(x[0] * q[0] + x[1] * q[1] >= 12)
m.subject_to(x[2] * q[0] <= 9)
m.subject_to(x[0] + x[1] + x[2] >= 7)
for i in range(3):
    m.subject_to(x[i] <= 10 * y[i])
m.minimize(3 * x[0] + 2 * x[1] + x[2] + 5 * q[0] + 7 * q[1] + 4 * (y[0] + y[1] + y[2]))
r = m.solve(time_limit=60, deterministic=True)
print("@@" + json.dumps(dict(
    status=r.status, cert=bool(r.gap_certified), obj=r.objective, bound=r.bound,
    route=r.algorithm_route,
    decided=dict(profile_counters_py()).get("NodeLpDualRoutesDecided", 0),
)))
"""


def _run(**flags: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in (SLIVER, ROUTES)}
    env.update(flags, DISCOPT_PROFILE="1")
    # The routes are the native kernel's; a ``deterministic=True`` solve goes to the
    # Rust crate since #2972, so keep it on the Python routes.
    for which in ("LP", "LINEAR", "CONVEX", "CONTINUOUS", "GEOMETRIC", "LOGIC", "SPATIAL"):
        env[f"DISCOPT_{which}_CRATE"] = "0"
    return subprocess.run(
        [sys.executable, "-c", _CHILD], env=env, capture_output=True, text=True, timeout=200
    )


def _solve(**flags: str) -> dict:
    p = _run(**flags)
    lines = [ln[2:] for ln in p.stdout.splitlines() if ln.startswith("@@")]
    assert lines, p.stderr[-2000:]
    r = json.loads(lines[0])
    assert r["route"].startswith("native-spatial"), r["route"]
    assert r["status"] == "optimal" and r["cert"]
    return r


def test_the_routes_decide_node_lps_by_default_and_keep_the_optimum():
    on = _solve()
    off = _solve(**{SLIVER: "0", ROUTES: "0"})
    assert on["decided"] > 0, "no node LP went through the dual routes"
    assert off["decided"] == 0, "=0 must restore the old route"
    assert on["obj"] == pytest.approx(off["obj"], rel=1e-6)
    assert on["bound"] <= on["obj"] + 1e-6


def test_an_unknown_value_is_refused():
    p = _run(**{ROUTES: "yes"})
    assert p.returncode != 0
    assert "is not recognized (0|1)" in p.stderr
