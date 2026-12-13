"""#2492: fixed-shape node LPs in the native spatial kernel (``DISCOPT_KERNEL_FIXED_ROWS``).

The kernel regenerates its envelope rows per box and leaves out the rows a box makes
undefined. Below, the square of a sum of two integers degenerates once branching fixes
both, so a child's node LP has fewer rows than its parent's, the parent's basis does
not fit (``tree/warm_shape_mismatch``) and the child is solved cold. Under the flag
(default OFF) every generator keeps its row count (empty rows stand in) and a rank-1
singular parent basis is repaired, so children warm-start. The flag is read once per
process by the Rust kernel, hence one subprocess per arm. The counters are asserted, not inferred
(CLAUDE.md section 6).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

_SCRIPT = r"""
import json
from discopt.modeling.core import Model

m = Model("shape")
k = 5
y = [m.integer(f"y{i}", lb=0, ub=4) for i in range(k)]
x = [m.continuous(f"x{i}", lb=0.0, ub=3.0) for i in range(k)]
obj = 0
for i in range(k - 1):
    obj = obj + (y[i] + y[i + 1] - 2.5 - 0.3 * i) ** 2 + x[i] * (y[i] - x[i + 1])
m.subject_to(sum(x) >= 1.7)
m.minimize(obj)
r = m.solve(time_limit=120)
s = r.solver_stats or {}
print(json.dumps({
    "route": r.algorithm_route,
    "status": r.status,
    "objective": r.objective,
    "bound": r.bound,
    "certified": bool(r.gap_certified),
    "warm": s.get("tree/warm_starts"),
    "mismatch": s.get("tree/warm_shape_mismatch"),
    "pivots": s.get("tree/node_pivots"),
}))
"""


def _solve(flag: str | None) -> dict:
    env = dict(os.environ)
    env.pop("DISCOPT_KERNEL_FIXED_ROWS", None)
    if flag is not None:
        env["DISCOPT_KERNEL_FIXED_ROWS"] = flag
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT], env=env, capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def arms() -> dict:
    return {"default": _solve(None), "0": _solve("0"), "1": _solve("1")}


def test_the_kernel_solves_the_model(arms):
    for name, r in arms.items():
        assert r["route"].startswith("native-spatial"), (name, r["route"])
        assert r["status"] == "optimal" and r["certified"], (name, r)


def test_flag_is_default_off(arms):
    # Kept OFF: kall_congruentcircles_c51 loses its certificate under it
    # (performance-plan section 154; test_2472_kernel_bound_stall covers c51).
    assert arms["default"]["mismatch"] == arms["0"]["mismatch"] > 0
    assert arms["default"]["warm"] == arms["0"]["warm"]


def test_children_warm_start_only_under_the_flag(arms):
    off, on = arms["0"], arms["1"]
    assert off["mismatch"] > 0, "the model no longer changes the LP shape"
    assert on["mismatch"] == 0
    assert on["warm"] > off["warm"]


def test_both_arms_certify_the_same_optimum(arms):
    ref = arms["0"]["objective"]
    for name, r in arms.items():
        assert r["objective"] == pytest.approx(ref, rel=1e-6, abs=1e-6), name
        for other in arms.values():
            # minimize: every certified bound lies below every arm's incumbent.
            assert r["bound"] <= other["objective"] + 1e-6 * (1 + abs(ref)), (name, r)
