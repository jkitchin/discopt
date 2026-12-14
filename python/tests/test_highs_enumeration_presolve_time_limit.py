"""HiGHS presolve's enumeration rule ignores ``time_limit`` on dense set partitioning.

HiGHS 1.16's ``HPresolve::enumerateSolutions`` (``presolve_rule_off`` bit 16,
``kPresolveRuleEnumeration``) enumerates every 0/1 fixing of up to 400 short binary rows
and propagates the whole domain at each leaf. It polls neither ``time_limit`` nor the
interrupt callbacks: the only time check in presolve runs once per 1024 reductions
(``HPresolve::checkLimits``), and a dense set-partitioning model makes few. Measured with
plain ``highspy`` 1.16.1 (threads 2, ``time_limit=30``) on random set-partitioning models:

* 1000 rows x 5000 columns, 5% dense: 82.2 s, 82.21 s of it presolve, 0 nodes, no
  incumbent and no bound. With bit 16 off: 30.6 s and an incumbent;
* 200 x 20000, 18% dense: still running when killed at 300 s. With bit 16 off: 30.2 s.

During the 79 s run the MIP interrupt callback fired once, after presolve: the route
cannot stop the rule from outside. Probing (bit 15, the stage HiGHS's own log blames) off
alone changed nothing (81.1 s); bisecting ``presolve_rule_off`` isolated bit 16. The route
therefore runs HiGHS with the rule off (:data:`lp_milp_highs.MILP_PRESOLVE_RULE_OFF`).

The model below is the smallest of a size sweep that reproduces it: 100 x 2000, 18% dense,
``time_limit=1``. Plain HiGHS took 5.74 s with the rule on and 1.01 s with it off.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
from discopt.solvers import lp_milp_highs as L
from discopt.solvers import milp_highs as MH

ENUMERATION = 1 << 16


@pytest.fixture(autouse=True)
def _highs_milp_route(monkeypatch):
    pytest.importorskip("highspy")
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "highs")


def test_enumeration_is_off_for_the_route_and_the_masters():
    assert L.MILP_PRESOLVE_RULE_OFF & ENUMERATION
    assert L.MILP_PRESOLVE_RULE_OFF & (1 << 13)  # parallel rows/cols stays off (#1634)
    assert not L.MILP_PRESOLVE_RULE_OFF & (1 << 14)  # sparsify stays on (#2335)
    assert MH.MASTER_PRESOLVE_RULE_OFF & ENUMERATION


SPP_SCRIPT = textwrap.dedent(
    """\
    import sys, time
    import numpy as np
    import scipy.sparse as sp
    import highspy
    import discopt, discopt.modeling as dm

    seen = []
    _set = highspy.Highs.setOptionValue

    def spy(self, key, value):
        if key == "presolve_rule_off":
            seen.append(int(value))
        return _set(self, key, value)

    highspy.Highs.setOptionValue = spy
    R, C, d = 100, 2000, 0.18
    r = np.random.default_rng(0)
    cols = []
    perm = r.permutation(R)
    i = 0
    while i < R:  # a planted exact cover keeps the model feasible
        k = int(r.integers(2, 6))
        cols.append(np.sort(perm[i:i + k]))
        i += k
    while len(cols) < C:
        on = np.flatnonzero(r.random(R) < d)
        cols.append(on if on.size else np.array([int(r.integers(R))]))
    cost = r.integers(1, 11, len(cols)).astype(float)
    rows = np.concatenate(cols)
    js = np.concatenate([np.full(len(c), j) for j, c in enumerate(cols)])
    A = sp.coo_matrix((np.ones(rows.size), (rows, js)), shape=(R, len(cols)))
    m = dm.Model("spp")
    x = m.binary("x", shape=(len(cols),))
    m.add_linear_constraints(A, x, "==", np.ones(R), name="cover")
    m.add_linear_objective(cost, x)
    print("FILE", discopt.__file__, flush=True)
    t0 = time.perf_counter()
    res = m.solve(time_limit=float(sys.argv[1]))
    wall = time.perf_counter() - t0
    print("RESULT", res.status, wall, ",".join(map(str, sorted(set(seen)))), flush=True)
    """
)


def test_dense_set_partitioning_returns_within_its_time_limit():
    tl = 1.0
    proc = subprocess.run(
        [sys.executable, "-u", "-c", SPP_SCRIPT, str(tl)],
        capture_output=True,
        text=True,
        timeout=120,
        env=dict(os.environ),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, proc.stdout
    _, status, wall, seen = line[0].split()
    # The route did hand HiGHS a rule mask, and every mask it handed had the rule off.
    masks = [int(v) for v in seen.split(",") if v]
    assert masks, "the HiGHS MILP route set no presolve_rule_off"
    assert all(v & ENUMERATION for v in masks), masks
    assert status in ("time_limit", "optimal", "feasible"), status
    # Rule on: HiGHS alone takes 5.74 s here. The allowance covers the route's
    # set-up and post-solve checks, not presolve.
    assert float(wall) < tl + 2.5, f"m.solve(time_limit={tl}) took {float(wall):.2f} s"
