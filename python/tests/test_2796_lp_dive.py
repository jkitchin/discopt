"""The LP dive's parent basis across boxes with different envelope rows (#2796).

A lifted term's envelope has a box-dependent number of rows (``tanh`` has its secant and
tangents on a box where it is convex or concave, none on one where it is neither). On
gastrans582 the count differed between parent and child at a quarter to a third of the
dive's nodes, and the Rust engine then dropped the parent's basis and solved the node LP
cold, which cost it the time the dive needed. The parent's statuses are now carried over
row by row (``discopt._lp_dive._carry_statuses``) and completed to a basis
(``PersistentLp.set_start_statuses``).

The dive also leaves a subtree that gives no point for the shallowest open node
(``_lp_dive._JUMP_NODES``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt import _lp_dive as LD
from discopt._rust import profile_counters_py, profile_reset_py


def _model() -> Model:
    """A small network with an odd, saturating flow law ``3 tanh(f) == p_i - p_j``."""
    m = Model("tanh_network")
    f = m.continuous("f", shape=(6,), lb=-2.0, ub=2.0)
    p = m.continuous("p", shape=(5,), lb=0.0, ub=6.0)
    y = m.integer("y", lb=0, ub=3)
    arcs = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 3), (1, 4)]
    for k, (i, j) in enumerate(arcs):
        m.subject_to(3.0 * dm.tanh(f[k]) == p[i] - p[j])
    m.subject_to(f[0] + f[4] == y)
    m.subject_to(f[3] + f[5] >= 1.0)
    m.minimize(p[0] + p[2] - 0.5 * f[1] + 0.25 * y)
    return m


def _engine() -> LD._KernelNodeLP:
    m = _model()
    lb = np.concatenate((np.full(6, -2.0), np.zeros(5), [0.0]))
    ub = np.concatenate((np.full(6, 2.0), np.full(5, 6.0), [3.0]))
    e = LD.make_node_lp(m, LD.RUST, lb, ub, {})
    assert type(e) is LD._KernelNodeLP
    return e


engine = pytest.fixture(_engine, name="engine")


def _boxes(e):
    """The root box, then boxes fixing the sign of more and more flows, then back."""
    lo, hi = e.lo0.copy(), e.hi0.copy()
    out = [(lo, hi)]
    for k, side in [(0, 1), (3, 1), (1, -1), (5, 1), (2, -1), (4, 1)]:
        lo, hi = lo.copy(), hi.copy()
        if side > 0:
            lo[k] = 0.1
        else:
            hi[k] = -0.1
        out.append((lo, hi))
    return out + out[2::-1]


@pytest.mark.smoke
def test_row_keys_name_each_row(engine):
    """Strictly increasing, one per LP row, and the fixed rows' keys are the same on
    every box."""
    counts, first = set(), None
    for lo, hi in _boxes(engine):
        r = engine.rust_lp(lo, hi)
        assert r.row_keys.size == r.m and np.all(np.diff(r.row_keys) > 0)
        fixed = r.row_keys[r.row_keys < 1 << 32]
        first = fixed if first is None else first
        np.testing.assert_array_equal(fixed, first)
        counts.add(r.m)
    assert first is not None and first.size == int(engine._fixed_keep.sum())
    assert len(counts) > 1, "every box gave the same number of rows: nothing is tested"


@pytest.mark.smoke
def test_row_keys_belong_to_the_lp_they_came_with(engine):
    """The dive's workers build node LPs at the same time (#2676). Kept on the shared
    builder, one LP's keys could be read for another's, or the build failed with
    "Already borrowed"."""
    from concurrent.futures import ThreadPoolExecutor

    boxes = _boxes(engine)
    want = [engine.rust_lp(lo, hi).row_keys for lo, hi in boxes]
    jobs = [i % len(boxes) for i in range(600)]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda i: engine.rust_lp(*boxes[i]).row_keys, jobs))
    assert len(got) == 600 and len({w.size for w in want}) > 1
    for i, k in zip(jobs, got):
        np.testing.assert_array_equal(k, want[i])


def _probe() -> dict:
    """The box sequence, each LP solved fresh and from its predecessor's basis: how many
    changed their row count, and how many of those were solved cold."""

    def far():
        return time.perf_counter() + 60.0

    e = _engine()
    basis, changed, cold, worst = None, 0, 0, 0.0
    for lo, hi in _boxes(e):
        s0, x0, _ = e.solve(lo, hi, None, far())
        profile_reset_py()
        st, x, b2 = e.solve(lo, hi, basis, far())
        assert s0 == st == "optimal"
        c = e.c[: x.size]
        worst = max(worst, float(abs(c @ x - c @ x0) / (1.0 + abs(c @ x0))))
        if basis is not None and basis[1].size != b2[1].size:
            changed += 1
            cold += bool(profile_counters_py().get("ColdDualAttempts", 0))
        basis = b2
    # The counters are live: a solve without a start goes to the cold dual.
    profile_reset_py()
    e.solve(e.lo0, e.hi0, None, far())
    live = profile_counters_py().get("ColdDualAttempts", 0)
    return {"changed": changed, "cold": cold, "worst": worst, "live": live}


@pytest.mark.smoke
def test_child_with_other_rows_starts_from_the_parent():
    """The parent's basis on a child with more or fewer rows: the optimum of a fresh
    solve, and no cold solve on the way. Before, each such child was solved cold.
    A subprocess, because the counters are switched on at process start."""
    p = subprocess.run(
        [sys.executable, os.path.abspath(__file__)],
        capture_output=True,
        text=True,
        env={**os.environ, "DISCOPT_PROFILE": "1"},
        timeout=240,
    )
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and len(lines) == 1, p.stderr[-3000:]
    res = json.loads(lines[0][len("RESULT ") :])
    assert res["live"] >= 1, "the counter is off: nothing is tested"
    assert res["changed"] >= 3, res
    assert res["cold"] == 0, "a parent's basis was dropped"
    assert res["worst"] <= 1e-7, res


@pytest.mark.smoke
def test_carry_statuses():
    status = np.array([1, 0, 2, 0, 1, 2], dtype=np.int8)  # 2 columns, rows 10 20 30 40
    keys = np.array([10, 20, 30, 40])
    out = LD._carry_statuses(status, keys, np.array([5, 20, 35, 40, 50]))
    assert out.dtype == np.int8
    np.testing.assert_array_equal(out, [1, 0, 1, 0, 1, 2, 1])
    none = LD._carry_statuses(status[:2], keys[:0], np.array([1, 2]))
    np.testing.assert_array_equal(none, [1, 0, 1, 1])


@pytest.mark.smoke
def test_start_statuses_of_the_wrong_length_are_refused(engine):
    lo, hi = engine.lo0, engine.hi0
    p = engine.rust_lp(lo, hi).open()
    r = engine.rust_lp(lo, hi)
    assert not p.set_start_statuses(np.zeros(r.n + r.m - 1, dtype=np.int8))
    assert p.set_start_statuses(np.zeros(r.n + r.m, dtype=np.int8))


@pytest.mark.smoke
@pytest.mark.parametrize("every", [1, 3, 10**9])
def test_jumps_reorder_the_dive_and_lose_no_assignment(every, monkeypatch):
    """Moving to the shallowest open node every few nodes changes the order only: a
    dive whose completions all fail still hands over every assignment and ends "search
    exhausted". (Some twice, with or without jumps: the batch child's box is part of its
    siblings'.)"""
    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", "rust")
    monkeypatch.setattr(LD, "_JUMP_NODES", every)
    m = Model("all_assignments")
    x = m.continuous("x", lb=0.0, ub=3.0)
    y = m.integer("y", shape=(3,), lb=0, ub=2)
    m.subject_to(x * x == y[0] + y[1] + 0.5)
    m.subject_to(y[0] + y[2] <= 3)
    m.minimize(y[0] - 0.7 * y[1] + 0.3 * y[2])
    seen = []

    def complete(lo, hi, x_lp):
        seen.append(tuple(int(round(v)) for v in lo[1:4]))
        return None

    stats: dict = {}
    assert LD.search(m, time.perf_counter() + 60.0, complete, threads=1, stats=stats) is None
    assert stats["reason"] == "search exhausted", stats
    every_one = [(a, b, c) for a in range(3) for b in range(3) for c in range(3) if a + c <= 3]
    assert sorted(set(seen)) == every_one
    assert (stats.get("jumps", 0) > 0) is (every < 10**9)


if __name__ == "__main__":
    print("RESULT " + json.dumps(_probe()))
