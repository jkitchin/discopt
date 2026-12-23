"""Symmetry reductions after a strong-branching commit in the Rust MILP engine.

When strong branching closes one side of a variable, the search commits the node to the
other side and keeps probing. The symmetry reductions of those probes must count the
commit as a branching. They did not, so orbital fixing closed probes that held the
optimum, and the engine certified a wrong value (70 for 69).
"""

from __future__ import annotations

import discopt._rust as _rust
import discopt.modeling as dm
import pytest

# (weights, capacities, second weights, second capacity, optimum). The optima are from
# HiGHS 1.16.1 at zero gap.
BALANCING = {
    "11x7": (
        [37, 15, 17, 13, 16, 12, 33, 32, 35, 12, 18],
        [33, 30, 33, 30, 33, 30, 33],
        [4, 10, 4, 18, 9, 16, 1, 3, 16, 15, 14],
        17,
        38.0,
    ),
    "13x6": (
        [11, 36, 23, 31, 23, 35, 16, 12, 16, 30, 21, 27, 36],
        [44, 44, 44, 44, 44, 44],
        [4, 16, 3, 5, 2, 8, 12, 8, 2, 6, 1, 7, 19],
        13,
        69.0,
    ),
}


def _balancing(w, cap, w2, cap2) -> dm.Model:
    """Items to bins, every bin used, paying for overflow of two capacities. Bins of
    equal capacity are interchangeable."""
    items, bins = range(len(w)), range(len(cap))
    m = dm.Model("balancing")
    x = m.binary("x", shape=(len(w), len(cap)))
    p = m.continuous("p", shape=(len(cap),), lb=0)
    q = m.continuous("q", shape=(len(cap),), lb=0)
    for i in items:
        m.subject_to(sum(x[i, j] for j in bins) == 1)
    for j in bins:
        m.subject_to(sum(x[i, j] for i in items) >= 1)
        m.subject_to(sum(w[i] * x[i, j] for i in items) - p[j] <= cap[j])
        m.subject_to(sum(w2[i] * x[i, j] for i in items) - q[j] <= cap2)
    m.minimize(sum(p[j] + q[j] for j in bins))
    return m


def _solve(m: dm.Model, monkeypatch) -> tuple:
    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    _rust.profile_reset_py()
    r = m.solve(milp_backend="native", time_limit=60)
    return r, dict(_rust.profile_counters_py())


@pytest.mark.parametrize("name", BALANCING)
def test_probes_after_a_strong_branching_commit_keep_the_optimum(name, monkeypatch):
    *data, optimum = BALANCING[name]
    r, c = _solve(_balancing(*data), monkeypatch)
    assert c.get("MilpSymSbChildren", 0) > 0, "no probe used the symmetry reductions"
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(optimum, abs=1e-5)
