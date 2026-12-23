"""``DISCOPT_HIGHS_RESTART_ROUND_EXTEND``: a restarted root of the Rust MILP engine
separates past the rounds a restart allows when those left its bound where it started.

Assignment roots are dual degenerate: the first rounds of cuts only move between
vertices of equal value. Stopped after one round, the restarted root lost the whole
bound the root before it had reached, and the tree had to win it back.
"""

from __future__ import annotations

import discopt._rust as _rust
import discopt.modeling as dm
import numpy as np
import pytest


def _assignment(seed: int) -> dm.Model:
    """Items to bins of different capacity, some pairs forbidden, paying for overflow."""
    g = np.random.default_rng(seed)
    ni, nj = int(g.integers(22, 36)), int(g.integers(8, 18))
    w = g.integers(5, 40, ni)
    cap = (w.sum() / nj * g.uniform(0.7, 1.2, nj)).astype(int)
    allowed = g.random((ni, nj)) < 0.7
    allowed[:, 0] = True
    m = dm.Model("assignment")
    x = m.binary("x", shape=(ni, nj))
    p = m.continuous("p", shape=(nj,), lb=0)
    price = g.integers(1, 6, nj)
    for i in range(ni):
        m.subject_to(sum(x[i, j] for j in range(nj)) == 1)
        for j in range(nj):
            if not allowed[i, j]:
                m.subject_to(x[i, j] == 0)
    for j in range(nj):
        m.subject_to(sum(int(w[i]) * x[i, j] for i in range(ni)) - p[j] <= int(cap[j]))
    m.minimize(sum(int(price[j]) * p[j] for j in range(nj)))
    return m


def test_a_restarted_root_whose_bound_did_not_move_keeps_separating(monkeypatch):
    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    nodes = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_HIGHS_RESTART_ROUND_EXTEND", flag)
        _rust.profile_reset_py()
        r = _assignment(57).solve(milp_backend="native", time_limit=60)
        c = dict(_rust.profile_counters_py())
        assert r.status == "optimal" and r.gap_certified
        assert r.objective == pytest.approx(13.0, abs=1e-5)  # HiGHS 1.16.1
        # Both arms restart under the cap; only the flag goes past it.
        assert c.get("HighsRestartRoundsCapped", 0) > 0
        assert (c.get("HighsRestartRoundsExtended", 0) > 0) == (flag == "1")
        nodes[flag] = r.node_count
    # Measured 225 and 1 nodes.
    assert nodes["1"] < nodes["0"] / 4
