"""Integer columns with no bound (infinite, or the ``1e20`` sentinel).

* The nonlinear dive (Rust ``presolve/nl_dive.rs``) treated ``+-1e20`` as a finite
  bound, bisected down to floats where ``m + 1 == m`` and never returned.
* A search that splits an unbounded integer column outward reaches boxes like
  ``[-inf, -1.8e308]``; choosing a split there, and the in-tree LNS on such a node's
  point, raised ``OverflowError`` out of ``Model.solve()``.
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import discopt
import discopt.modeling as dm
import numpy as np
import pytest

# The dive runs in a child process: a regression is a call that never returns, holds
# the GIL, and so cannot be timed out from inside.
_DIVE = """
import numpy as np
import discopt.modeling as dm
from discopt._repr_cache import readonly_model_repr

m = dm.Model()
x0 = m.binary("x0")
x1 = m.integer("x1", lb=-1e20, ub=1)
x2 = m.binary("x2")
x3 = m.integer("x3", lb=-1e20, ub=1e20)
m.subject_to(x0 - 2 * x1 + x3 + dm.sin(x2) <= -3.158)
m.minimize(0 * x0)
lb = np.array([0.0, -1e20, 0.0, -1e20])
ub = np.array([1.0, 1.0, 1.0, 1e20])
leaves, stats = readonly_model_repr(m).nl_dive(lb, ub, None, 6, 100_000, 8, None)
assert len(leaves) > 0
for lo, hi, *_ in leaves:
    lo, hi = np.asarray(lo), np.asarray(hi)
    assert np.array_equal(lo, hi) and np.isfinite(lo).all()
    assert lo[0] - 2 * lo[1] + lo[3] + np.sin(lo[2]) <= -3.158 + 1e-6
print("leaves", len(leaves))
"""


def test_nl_dive_returns_on_sentinel_bounds():
    env = {**os.environ, "PYTHONPATH": str(Path(discopt.__file__).parents[1])}
    out = subprocess.run(
        [sys.executable, "-c", _DIVE], capture_output=True, text=True, timeout=60, env=env
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("leaves ")


@pytest.mark.parametrize(
    "lo, hi, value",
    [
        (-np.inf, -np.finfo(float).max, -np.inf),
        (np.finfo(float).max, np.inf, np.inf),
        (2.0**60, 2.0**61, 2.0**60),
        (-np.inf, np.inf, np.nan),
    ],
)
def test_split_skips_a_column_with_no_off_integer_value(lo, hi, value):
    from discopt.solver import _veto_split_column

    lb, ub, sol = np.array([lo, 0.0]), np.array([hi, 3.0]), np.array([value, 1.0])
    assert _veto_split_column(sol[:1], lb[:1], ub[:1], [0], [1]) is None
    # The next integer column is still split.
    assert _veto_split_column(sol, lb, ub, [0, 1], [1, 1]) == (1, 1.5)


@pytest.mark.parametrize("bound", [math.inf, 1e20])
def test_solve_with_a_free_integer_does_not_overflow(bound):
    m = dm.Model()
    x = m.integer("x", lb=-bound, ub=bound)
    m.subject_to(2 * x <= 1)
    m.minimize(x + dm.exp(-0.2 * dm.abs(x)) + 2 * (x + 2) ** 2)
    r = m.solve(time_limit=20, max_nodes=400)
    best = min(k + math.exp(-0.2 * abs(k)) + 2 * (k + 2) ** 2 for k in range(-20, 1))
    assert r.status in ("optimal", "feasible")
    assert r.objective == pytest.approx(best, abs=1e-5)
    assert r.bound is None or r.bound <= best + 1e-5


@pytest.mark.parametrize("which", ["node", "root"])
def test_tree_lns_skips_a_node_point_with_an_infinite_coordinate(which):
    from discopt._relax import lns

    m = dm.Model()
    x = m.integer("x", shape=(4,), lb=-math.inf, ub=math.inf)
    m.minimize(dm.sum((x - 1) ** 2))
    fine = np.array([1.2, 0.4, 0.0, 1.0])
    bad = np.array([1.2, -np.inf, 0.0, 1.0])
    pool = [lns.PoolSolution(x=np.zeros(4), obj=4.0, source="test")]
    seen = []

    def solve(*args, **kwargs):
        seen.append(args)
        raise AssertionError("no sub-problem may be built around an infinite point")

    driver = lns.InTreeLns(m, ["dins", "gins", "alns"])
    out = driver.run(
        10**6,
        bad if which == "node" else fine,
        bad if which == "root" else fine,
        pool,
        0,
        None,
        time_limit_per_call=1.0,
        verify=lambda p: None,
        solve=solve,
    )
    assert out == [] and seen == []
