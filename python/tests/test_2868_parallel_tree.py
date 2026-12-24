"""``DISCOPT_MILP_THREADS`` (#2868): the Rust MILP engine's parallel tree search."""

from __future__ import annotations

import os

import discopt._rust as _rust
import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solver import _milp_tree_threads


def _multiknapsack(seed: int = 3, n: int = 40, m: int = 6) -> dm.Model:
    """A tree of a second or two: past the work at which the search forks."""
    g = np.random.default_rng(seed)
    a = g.integers(5, 100, (m, n))
    c = a.mean(axis=0) + g.integers(0, 20, n)
    model = dm.Model("multiknapsack")
    x = model.binary("x", shape=(n,))
    for i in range(m):
        model.subject_to(sum(int(a[i, j]) * x[j] for j in range(n)) <= int(a[i].sum() * 0.5))
    model.maximize(sum(int(c[j]) * x[j] for j in range(n)))
    return model


def _solve(monkeypatch, threads: str, **kw):
    monkeypatch.setenv("DISCOPT_MILP_THREADS", threads)
    monkeypatch.setenv("DISCOPT_PROFILE", "1")
    _rust.profile_reset_py()
    r = _multiknapsack().solve(milp_backend="native", time_limit=60, **kw)
    return r, dict(_rust.profile_counters_py()).get("HighsTreeForks", 0)


def test_the_parallel_tree_certifies_the_serial_optimum(monkeypatch):
    serial, forks = _solve(monkeypatch, "1")
    assert serial.status == "optimal" and serial.gap_certified and forks == 0
    parallel, forks = _solve(monkeypatch, "4")
    assert forks == 1, "the search never forked: the model is too small"
    assert parallel.status == "optimal" and parallel.gap_certified
    assert parallel.objective == pytest.approx(serial.objective, abs=1e-6)


def test_a_deterministic_solve_stays_serial(monkeypatch):
    r, forks = _solve(monkeypatch, "4", deterministic=True)
    assert r.gap_certified and forks == 0


@pytest.mark.parametrize("raw", ["0", "-1", "two", "1.5"])
def test_a_bad_value_is_refused(monkeypatch, raw):
    monkeypatch.setenv("DISCOPT_MILP_THREADS", raw)
    with pytest.raises(ValueError, match="DISCOPT_MILP_THREADS"):
        _milp_tree_threads()


def test_the_thread_count(monkeypatch):
    monkeypatch.setenv("DISCOPT_MILP_THREADS", "3")
    assert _milp_tree_threads() == 3
    for raw in ("auto", "", None):
        if raw is None:
            monkeypatch.delenv("DISCOPT_MILP_THREADS")
        else:
            monkeypatch.setenv("DISCOPT_MILP_THREADS", raw)
        assert 1 <= _milp_tree_threads() <= 4
    # macOS and Windows have no affinity call.
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    assert _milp_tree_threads() == 2
