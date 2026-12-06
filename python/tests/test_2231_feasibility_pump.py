"""#2231: HiGHS's root feasibility pump (``DISCOPT_MILP_FEASIBILITY_PUMP``) supplies the
first incumbent on a generated Lights-Out MILP.

The model: a 10x10 Lights-Out puzzle whose target pattern is ``A x0 mod 2`` for a random
press pattern ``x0`` drawn from ``numpy.random.default_rng(13)``; rows
``x_c + sum_{4-nbrs} x - 2 y_c = b_c`` with ``x`` binary and ``y`` integer in ``[0, 2]``,
minimize ``sum x``. The 10x10 neighbourhood matrix is nonsingular over GF(2), so the
puzzle has exactly one solution and every feasible point is the optimum, 59 (HiGHS 1.16.1
proves 59 in 3,898-5,782 nodes).

Selected by a measured property, not by name (2026-12-06, build ``e6bfb5e``, Rust engine,
``deterministic=True``): screened were the six in-repo ``.mps.gz`` fixtures and generated
Lights-Out n = 8, 9 x seeds 1..6 (200 nodes), generated Lights-Out n = 9..13 x seeds 7..16
(root only), and 18 planted equality-constrained binary programs (50 nodes). The root ended
without an incumbent, so the pump ran, on 43 of 86; this instance is the only one on which
it returned a point (``FeasPumpFound`` = 1, after 42 rounds). With
``DISCOPT_MILP_FEASIBILITY_PUMP=0`` the same solve has **no incumbent** at 1, 20, 100,
1,000 and 5,000 deterministic nodes.

The test runs the default (the pump is default ON) and ``=0`` on the Rust MILP engine, and
asserts: the pump ran and produced the point; the point is integral, inside its bounds,
satisfies every row (recomputed here from the generator, not read back from the solver)
and has objective 59; and the ``=0`` arm, with the same work budget, has no incumbent.
So it fails if the pump stops firing, stops being the default, or stops mattering.
Work budget, not a wall clock: the ``time_limit`` is a backstop (the pump's own wall share
is 10% of what is left of it, ~60 s here against ~1 s used).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.correctness]

N, SEED, OPTIMUM = 10, 13, 59.0

_GEN = """
import numpy as np


def nbrs(n, i, j):
    for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = i + di, j + dj
        if 0 <= a < n and 0 <= b < n:
            yield a * n + b


def target(n, seed):
    x0 = np.random.default_rng(seed).integers(0, 2, n * n)
    return np.array([sum(x0[k] for k in nbrs(n, i, j)) % 2 for i in range(n) for j in range(n)])
"""

_PROBE = (
    _GEN
    + """
import json, sys
import discopt._rust as R
import discopt.modeling as dm

n, seed = int(sys.argv[1]), int(sys.argv[2])
b = target(n, seed)
m = dm.Model("lights_out")
x = m.binary("x", shape=(n * n,))
y = m.integer("y", shape=(n * n,), lb=0, ub=2)
for i in range(n):
    for j in range(n):
        r = i * n + j
        m.subject_to(sum(x[k] for k in nbrs(n, i, j)) - 2 * y[r] == float(b[r]))
m.minimize(sum(x[k] for k in range(n * n)))
R.profile_reset_py()
r = m.solve(max_nodes=1, deterministic=True, time_limit=600, gap_tolerance=1e-4)
c = R.profile_counters_py()
has = r.objective is not None
print("ROW " + json.dumps({
    "status": str(r.status), "obj": r.objective, "bound": r.bound,
    "x": np.asarray(r.value(x)).tolist() if has else None,
    "y": np.asarray(r.value(y)).tolist() if has else None,
    "route": str(r.algorithm_route),
    **{k: int(c[k]) for k in ("FeasPumpRuns", "FeasPumpRounds", "FeasPumpFound")},
}))
"""
)

_ns: dict = {}
exec(_GEN, _ns)  # the same generator the probe uses, for the independent row check
nbrs, target = _ns["nbrs"], _ns["target"]


def _run(flag: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    # The pump lives in the Rust MILP engine's root (`milp_driver.rs`); under
    # `DISCOPT_LP_ENGINE=auto` a pure MILP goes to HiGHS and never reaches it.
    env["DISCOPT_LP_ENGINE"] = "rust"
    env["DISCOPT_PROFILE"] = "1"
    if flag is not None:
        env["DISCOPT_MILP_FEASIBILITY_PUMP"] = flag
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, str(N), str(SEED)],
        env=env, capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    rows = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
    assert p.returncode == 0 and len(rows) == 1, p.stderr[-3000:]
    return json.loads(rows[0][4:])


def test_feasibility_pump_supplies_the_first_incumbent():
    checks = 0
    on = _run(None)
    off = _run("0")

    # The pump ran at the root (no incumbent there) and returned the point.
    assert on["FeasPumpRuns"] == 1 and on["FeasPumpRounds"] > 0, on
    assert on["FeasPumpFound"] == 1, on
    assert on["obj"] == pytest.approx(OPTIMUM, abs=1e-6), on
    assert on["bound"] <= OPTIMUM + 1e-6, on
    checks += 4

    # The point, checked independently of the solver: integral, in bounds, every row.
    x, y = np.asarray(on["x"]), np.asarray(on["y"])
    assert x.shape == (N * N,) and y.shape == (N * N,)
    assert np.all(np.abs(x - np.round(x)) <= 1e-6) and np.all(np.abs(y - np.round(y)) <= 1e-6)
    assert np.all((x > -1e-6) & (x < 1 + 1e-6)) and np.all((y > -1e-6) & (y < 2 + 1e-6))
    checks += 3
    b = target(N, SEED)
    for i in range(N):
        for j in range(N):
            r = i * N + j
            act = sum(x[k] for k in nbrs(N, i, j)) - 2 * y[r]
            assert abs(act - b[r]) <= 1e-6, (r, act, b[r])
            checks += 1
    assert abs(x.sum() - on["obj"]) <= 1e-6, (x.sum(), on["obj"])
    checks += 1

    # `=0`: the pump never runs, and the same work budget ends with no incumbent
    # (measured: still none at 5,000 deterministic nodes).
    assert off["FeasPumpRuns"] == 0 and off["FeasPumpFound"] == 0, off
    assert off["obj"] is None, off
    assert off["bound"] <= OPTIMUM + 1e-6, off
    checks += 3

    # CLAUDE.md section 6: the probe fired (100 row checks plus the rest).
    assert checks == 11 + N * N, checks


def test_feasibility_pump_refuses_garbage():
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env["DISCOPT_LP_ENGINE"] = "rust"
    env["DISCOPT_MILP_FEASIBILITY_PUMP"] = "maybe"
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, "4", "1"],
        env=env, capture_output=True, text=True, timeout=900,
    )  # fmt: skip
    assert "DISCOPT_MILP_FEASIBILITY_PUMP" in p.stderr and "not recognized" in p.stderr, (
        p.returncode,
        p.stderr[-2000:],
    )
