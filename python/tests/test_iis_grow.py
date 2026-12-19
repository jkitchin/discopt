"""The grown-row-subset start of the IIS filter (order flag ``g``, ``_iis_grow``)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import scipy.sparse as sp
from discopt import _iis_grow, _iis_milp
from discopt._iis_milp import DEFAULT_PORTFOLIO, _parse_order, milp_iis_arrays
from scipy.optimize import Bounds, LinearConstraint, milp

INF = 1e20


def _arrays(A, lo, hi, lb, ub, is_int, groups=None):
    A = sp.csr_matrix(np.asarray(A, dtype=float))
    groups = groups or {i: np.array([i]) for i in range(A.shape[0])}
    return (
        A,
        np.asarray(lo, float),
        np.asarray(hi, float),
        groups,
        np.asarray(lb, float),
        np.asarray(ub, float),
        np.asarray(is_int, bool),
    )


def _buried(n_noise=400, n=60, seed=0):
    """A three-row infeasible core on columns n..n+2 (pairwise sums of three binaries
    at most 1 while all three sum to at least 2), behind ``n_noise`` satisfiable rows
    over other columns. Constraint ids are not row numbers."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n_noise + 4, n + 3))
    lo, hi = np.full(n_noise + 4, -INF), np.full(n_noise + 4, INF)
    for i in range(n_noise):
        A[i, rng.choice(n, 3, replace=False)] = 1.0
        lo[i] = 1.0  # x = 1 satisfies every noise row
    c = n_noise
    for k, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        A[c + k, [n + a, n + b]] = 1.0
        hi[c + k] = 1.0
    A[c + 3, n : n + 3] = 1.0
    lo[c + 3] = 2.0
    perm = rng.permutation(n_noise + 4)
    groups = {1000 + i: np.array([i]) for i in range(n_noise + 4)}
    arr = _arrays(
        A[perm], lo[perm], hi[perm], np.zeros(n + 3), np.ones(n + 3), [True] * (n + 3), groups
    )
    core = {1000 + int(np.flatnonzero(perm == c + k)[0]) for k in range(4)}
    return arr, core


def _infeasible(arrays, cons):
    """Independent verdict (scipy) on the rows of ``cons`` with every box and type."""
    A, lo, hi, groups, lb, ub, is_int = arrays
    rows = np.concatenate([groups[c] for c in cons])
    r = milp(
        np.zeros(lb.size),
        constraints=LinearConstraint(A[rows], lo[rows], hi[rows]),
        bounds=Bounds(lb, ub),
        integrality=is_int.astype(int),
    )
    return r.status == 2


@pytest.mark.parametrize("engine", ["highs", "rust"])
def test_grow_finds_a_small_infeasible_subset(engine):
    if engine == "highs":
        pytest.importorskip("highspy")
    arrays, core = _buried()
    cons = _iis_grow.grow_rows(arrays, engine, time.perf_counter() + 60)
    assert cons is not None and core <= set(cons)
    assert len(cons) < len(arrays[3]) / 2
    assert _infeasible(arrays, cons)


def test_grow_returns_none_on_a_feasible_model_and_without_time():
    arrays = _arrays([[1, 1], [1, -1]], [1, 0], [INF, INF], [0, 0], [1, 1], [True, True])
    assert _iis_grow.grow_rows(arrays, "rust", time.perf_counter() + 30) is None
    buried, _ = _buried()
    assert _iis_grow.grow_rows(buried, "rust", time.perf_counter() - 1) is None


def test_grow_keeps_constraints_of_several_rows_whole():
    arrays, core = _buried(n_noise=100)
    groups = {k: np.array([2 * k, 2 * k + 1]) for k in range(52)}
    arrays = (*arrays[:3], groups, *arrays[4:])
    cons = _iis_grow.grow_rows(arrays, "rust", time.perf_counter() + 60)
    assert cons is not None
    assert {(c - 1000) // 2 for c in core} <= set(cons)
    sub, _ = _iis_grow.restrict(arrays, cons)
    for k, c in enumerate(cons):
        assert sub[3][c].tolist() == [2 * k, 2 * k + 1]


def test_random_subsets_are_infeasible():
    """Never a feasible set, on random small models of both kinds."""
    rng = np.random.default_rng(5)
    n_found = n_feasible = 0
    for _ in range(40):
        A = rng.integers(-3, 4, size=(14, 5)) * (rng.random((14, 5)) < 0.6)
        lo = rng.integers(-7, 3, size=14)
        arrays = _arrays(
            A, lo, np.full(14, INF), np.full(5, -2), np.full(5, 2), rng.random(5) < 0.6
        )
        cons = _iis_grow.grow_rows(arrays, "rust", time.perf_counter() + 30)
        if cons is None:
            n_feasible += 1
            assert not _infeasible(arrays, list(arrays[3]))
        else:
            n_found += 1
            assert _infeasible(arrays, cons)
    assert n_found >= 5 and n_feasible >= 5


@pytest.mark.parametrize("total", [None, 60.0])
def test_the_flag_gives_the_core_in_the_models_own_indices(total):
    arrays, core = _buried()
    res = milp_iis_arrays(arrays, order="CIB-g", total_time_limit=total)
    assert res.grown_rows is not None and res.grown_rows < len(arrays[3])
    assert res.order == "CIB-g" and res.complete
    assert set(res.constraints) <= core
    assert min(res.integrality, default=60) >= 60
    assert all(j >= 60 for j, _ in res.bounds)
    # Certificates: full-length points that meet the kept rows but the element's own.
    A, lo, hi, groups, *_ = arrays
    assert res.certificates
    for key, x in res.certificates.items():
        assert x.shape == (63,)
        for c in res.constraints:
            a = float((A[groups[c]] @ x)[0])
            met = lo[groups[c]][0] - 1e-6 <= a <= hi[groups[c]][0] + 1e-6
            assert met == (key != ("constraint", c))


def test_a_subset_that_is_feasible_falls_back_to_the_whole_model(monkeypatch):
    """A wrong proposal costs time, not correctness."""
    arrays, core = _buried(n_noise=60)
    wrong = sorted(set(arrays[3]) - core)
    monkeypatch.setattr(_iis_grow, "grow_rows", lambda *a: wrong)
    res = milp_iis_arrays(arrays, order="CIB-g", total_time_limit=60.0)
    assert res.grown_rows is None and res.order == "CIB-g"
    assert set(res.constraints) <= core and res.complete


def test_no_subset_falls_back_and_a_feasible_model_still_raises(monkeypatch):
    feasible = _arrays([[1, 1]], [1], [INF], [0, 0], [1, 1], [True, True])
    with pytest.raises(ValueError, match="feasible"):
        milp_iis_arrays(feasible, order="CIB-g")
    arrays, core = _buried(n_noise=60)
    monkeypatch.setattr(_iis_grow, "grow_rows", lambda *a: None)
    res = milp_iis_arrays(arrays, order="CIB-g")
    assert res.grown_rows is None and set(res.constraints) <= core


def test_the_growing_stage_leaves_budget_for_the_filter(monkeypatch):
    seen = {}

    def grow(arrays, engine, stop):
        seen["left"] = stop - time.perf_counter()
        return None

    monkeypatch.setattr(_iis_grow, "grow_rows", grow)
    arrays, _ = _buried(n_noise=20)
    milp_iis_arrays(arrays, order="CIB-g", total_time_limit=50.0)
    assert seen["left"] <= 0.4 * 50.0


def test_flag_parses_and_is_in_the_default_portfolio():
    assert _parse_order("CIB-g") == ("CIB", False, True, False)
    assert _parse_order("ICB-gn") == ("ICB", False, False, False)
    with pytest.raises(ValueError, match="order"):
        _parse_order("ICB-gg")
    # Last: with fewer workers than members the orders measured earlier run first.
    assert DEFAULT_PORTFOLIO[-1] == "CIB-g"
    assert _iis_milp.MilpIIS([], [], []).grown_rows is None
