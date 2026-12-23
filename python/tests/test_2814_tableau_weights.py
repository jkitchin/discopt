"""`DISCOPT_HIGHS_SEPA_TABLEAU_WEIGHTS` is default ON and `=0` opts out (#2814).

HiGHS's tableau separator may try only so many rows of the basis inverse per round, and
ranks the fractional ones by the dual simplex's steepest-edge weights. The Rust port had
the ranking but its LP adapter returned no weights, so it tried a random sample instead.

The fixture is a minimum vertex cover on a sparse random graph: its LP is half-integral,
with more fractional basic variables than tries. The solve runs in a subprocess because
the flag is read from the environment and the profile counters are process-global.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

_PROBE = r"""
import json
import numpy as np
import discopt._rust as R
import discopt.modeling as dm

n, n_edges = 1000, 1500
rng = np.random.default_rng(1)
m = dm.Model("vertex_cover")
x = m.binary("x", shape=(n,))
edges = set()
while len(edges) < n_edges:
    i, j = sorted(int(k) for k in rng.integers(0, n, 2))
    if i != j:
        edges.add((i, j))
for i, j in sorted(edges):
    m.subject_to(x[i] + x[j] >= 1)
m.minimize(dm.sum([x[i] for i in range(n)]))
R.profile_reset_py()
r = m.solve(time_limit=120, deterministic=True, threads=1)
c = R.profile_counters_py()
v = np.asarray(r.x["x"])
print("ROW " + json.dumps({
    "status": r.status, "obj": r.objective, "bound": r.bound,
    "covers": bool(all(v[i] + v[j] >= 1 - 1e-6 for i, j in edges)),
    "by_weight": int(c["HighsSepaTableauByWeight"]),
    "no_weight": int(c["HighsSepaTableauNoWeight"]),
}))
"""


def _run(flag: str | None) -> subprocess.CompletedProcess[str]:
    # The flag acts only in the Rust MILP engine; `auto` sends a pure MILP to HiGHS.
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env.update(DISCOPT_LP_ENGINE="rust", DISCOPT_PROFILE="1", RAYON_NUM_THREADS="1")
    if flag is not None:
        env["DISCOPT_HIGHS_SEPA_TABLEAU_WEIGHTS"] = flag
    return subprocess.run(
        [sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, timeout=280
    )


def _row(flag: str | None) -> dict:
    p = _run(flag)
    assert p.returncode == 0, p.stderr[-4000:]
    rows = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
    assert rows, p.stdout[-2000:] + p.stderr[-2000:]
    return json.loads(rows[-1][4:])


@pytest.mark.smoke
def test_tableau_rows_are_ranked_by_edge_weights_by_default():
    on, off = _row(None), _row("0")
    for r in (on, off):
        assert r["status"] == "optimal" and r["covers"], r
        assert r["obj"] == pytest.approx(474.0, abs=1e-6), r
        assert r["bound"] <= r["obj"] + 1e-6, r
    assert on["by_weight"] > 0, on
    assert off["by_weight"] == 0 and off["no_weight"] > 0, off
