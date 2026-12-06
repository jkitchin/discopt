"""#2432: ``DISCOPT_HIGHS_SEARCH_LAZY`` runs a lazy-constraint master on the HiGHS-design search.

Before #2432 any solve with a lazy hook (the LP/NLP-BB master, ``solve_milp_with_lazy_cuts``)
took the batched search, which needs 5-13x the nodes of the HiGHS-design search on the
layout OA masters (fo7_ar25_1's master, given its optimum: 22,635 nodes to certify on the
HiGHS-design search, still open after 51,026 on the batched one). With the flag the hook is
enforced inside that search: every integer-feasible point it would adopt is separated first.

The probe: random MILPs ``A x <= b`` whose rows are split between the matrix and a
``lazy_callback`` that returns the violated hidden rows. With the flag ON the search must run
(profile counter ``HighsMipSearchRuns``), call the separator, and reach the optimum SciPy's
HiGHS finds with every row explicit, returning a point that satisfies the hidden rows; with
the flag OFF the route must not run (so the test fails if the flag stops gating the route).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")

_PROBE = r"""
import json, sys
import numpy as np
import discopt._rust as R
from discopt.solvers.milp_simplex import solve_milp_with_lazy_cuts
from scipy.optimize import Bounds, LinearConstraint, milp

seed = int(sys.argv[1])
rng = np.random.default_rng(seed)
out = []
for k in range(12):
    ns = int(rng.integers(6, 12))
    m_all = int(rng.integers(6, 11))
    m_vis = int(rng.integers(1, m_all // 2 + 1))
    A = rng.integers(-5, 8, size=(m_all, ns)).astype(float)
    A[rng.random((m_all, ns)) < 0.35] = 0.0
    b = rng.integers(0, 26, size=m_all).astype(float)
    lo = rng.integers(-3, 1, size=ns).astype(float)
    hi = lo + rng.integers(1, 7, size=ns)
    c = rng.integers(-9, 10, size=ns) + 0.5 * rng.integers(0, 2, size=ns)
    integ = np.ones(ns) if k % 2 == 0 else (rng.random(ns) < 0.6).astype(float)
    ref = milp(c, constraints=LinearConstraint(A, -np.inf, b), bounds=Bounds(lo, hi),
               integrality=integ)
    hidden = (A[m_vis:], b[m_vis:])
    calls = [0]

    def sep(x, hidden=hidden, calls=calls):
        calls[0] += 1
        Ah, bh = hidden
        viol = Ah @ np.asarray(x) > bh + 1e-7
        return [(Ah[i], float(bh[i])) for i in np.flatnonzero(viol)]

    R.profile_reset_py()
    r = solve_milp_with_lazy_cuts(c, A_ub=A[:m_vis], b_ub=b[:m_vis],
                                  bounds=list(zip(lo, hi)), integrality=integ,
                                  time_limit=60, gap_tolerance=1e-9, lazy_callback=sep)
    runs = int(R.profile_counters_py().get("HighsMipSearchRuns", 0))
    x = None if r.x is None else [float(v) for v in r.x]
    out.append(dict(ref_status=int(ref.status), ref_obj=None if ref.fun is None else float(ref.fun),
                    status=r.status.value, obj=r.objective, x=x, calls=calls[0], runs=runs,
                    A=A.tolist(), b=b.tolist()))
print("ROW " + json.dumps(out))
"""


def _run(flag: str) -> list[dict]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("DISCOPT_")}
    env["DISCOPT_PROFILE"] = "1"
    env["DISCOPT_HIGHS_SEARCH_LAZY"] = flag
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, "2432"],
        env=env, capture_output=True, text=True, timeout=600,
    )  # fmt: skip
    rows = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
    assert p.returncode == 0 and len(rows) == 1, p.stderr[-3000:]
    return json.loads(rows[0][4:])


def test_lazy_master_on_the_highs_design_search_matches_explicit_rows():
    on = _run("1")
    checks = 0
    for k, r in enumerate(on):
        assert r["runs"] > 0, f"problem {k}: the HiGHS-design search did not run"
        assert r["calls"] > 0, f"problem {k}: the separator was never called"
        if r["ref_status"] == 0:
            assert r["status"] == "optimal", (k, r["status"])
            tol = 1e-6 * (1.0 + abs(r["ref_obj"]))
            assert abs(r["obj"] - r["ref_obj"]) <= tol, (k, r["obj"], r["ref_obj"])
            ax = np.asarray(r["A"]) @ np.asarray(r["x"])
            assert np.all(ax <= np.asarray(r["b"]) + 1e-6), f"problem {k}: row violated"
            checks += 1
        elif r["ref_status"] == 2:
            assert r["status"] == "infeasible", (k, r["status"])
            checks += 1
    assert checks >= 8, f"only {checks} problems checked"
    off = _run("0")
    assert all(r["runs"] == 0 for r in off), "flag OFF still ran the HiGHS-design search"
