"""The Rust MILP presolve's probing stage honours ``time_limit``.

The in-house MILP presolve (``bnb::milp_presolve``) runs HiGHS's presolve probing,
enumeration and clique merging, ported from ``HPresolve::runProbing`` /
``enumerateSolutions`` / ``runCliqueMerging``. The presolve passes poll the deadline,
but these three loops never did: they stop on work budgets only, as HiGHS's do. On dense
set partitioning those budgets are large. Measured with ``DISCOPT_LP_ENGINE=rust``:

* 200 rows x 20000 columns, 18% dense, ``time_limit=30``: 79-82 s, no incumbent. Native
  stacks (gdb) put every sample from 28 s on in ``Prober::run_probing`` and
  ``CliqueTable::run_clique_merging``. With the deadline polled there: 30.17 s.
* The model below, 100 x 2000, 18% dense, ``time_limit=1``: 2.63 s before, 1.02 s after.

Stopping these loops early only skips reductions; every reduction already made stands,
so a run that finishes inside its budget is unchanged.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import scipy.sparse as sp


def _dense_set_partitioning(n_rows: int, n_cols: int, density: float, seed: int):
    rng = np.random.default_rng(seed)
    cols = []
    perm = rng.permutation(n_rows)
    i = 0
    while i < n_rows:  # a planted exact cover keeps the model feasible
        k = int(rng.integers(2, 6))
        cols.append(np.sort(perm[i : i + k]))
        i += k
    while len(cols) < n_cols:
        on = np.flatnonzero(rng.random(n_rows) < density)
        cols.append(on if on.size else np.array([int(rng.integers(n_rows))]))
    cost = rng.integers(1, 11, len(cols)).astype(float)
    rows = np.concatenate(cols)
    js = np.concatenate([np.full(len(c), j) for j, c in enumerate(cols)])
    amat = sp.coo_matrix((np.ones(rows.size), (rows, js)), shape=(n_rows, len(cols)))
    m = dm.Model("spp")
    x = m.binary("x", shape=(len(cols),))
    m.add_linear_constraints(amat, x, "==", np.ones(n_rows), name="cover")
    m.add_linear_objective(cost, x)
    return m


def test_rust_milp_presolve_probing_stops_at_the_time_limit(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
    m = _dense_set_partitioning(100, 2000, 0.18, seed=0)
    tl = 1.0
    t0 = time.perf_counter()
    res = m.solve(time_limit=tl)
    wall = time.perf_counter() - t0
    assert "native-milp" in (res.algorithm_route or ""), res.algorithm_route
    assert res.status in ("time_limit", "optimal", "feasible"), res.status
    # Before the fix: 2.63 s (probing ran on past the deadline). After: 1.02 s.
    assert wall < tl + 0.75, f"m.solve(time_limit={tl}) took {wall:.2f} s"
