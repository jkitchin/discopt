"""#2595: the primal-only LP presolve (``discopt._lp_primal_presolve``) keeps every
column's minimum and maximum, and the dive's OBBT round probes the reduced LP under
``DISCOPT_LP_DIVE_OBBT_PRESOLVE`` (default ON)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from discopt import _lp_dive as LD
from discopt._lp_primal_presolve import presolve

highspy = pytest.importorskip("highspy")
pytestmark = pytest.mark.requires_highs


def _highs(A, rl, ru, lo, hi, rowwise=False):
    A = sp.csr_matrix(A) if rowwise else sp.csc_matrix(A)
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    lp.num_row_, lp.num_col_ = A.shape
    lp.col_cost_ = np.zeros(A.shape[1])
    lp.col_lower_ = np.where(np.isfinite(lo), lo, -inf)
    lp.col_upper_ = np.where(np.isfinite(hi), hi, inf)
    lp.row_lower_ = np.where(np.isfinite(rl), rl, -inf)
    lp.row_upper_ = np.where(np.isfinite(ru), ru, inf)
    lp.a_matrix_.format_ = (
        highspy.MatrixFormat.kRowwise if rowwise else highspy.MatrixFormat.kColwise
    )
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(lp)
    return h, lp


def _extreme(h, n, j, sense):
    c = np.zeros(n)
    c[j] = sense
    h.changeColsCost(n, np.arange(n, dtype=np.int32), c)
    h.run()
    st = h.getModelStatus()
    if st == highspy.HighsModelStatus.kOptimal:
        return sense * h.getInfo().objective_function_value
    return st


def _random_lp(rng, n=14):
    """A feasible box-bounded LP holding every reduction: fixed columns, singleton
    rows, doubleton equalities, redundant rows and dense rows."""
    x0 = rng.uniform(-3, 3, n)
    lo = x0 - rng.uniform(0.5, 4, n)
    hi = x0 + rng.uniform(0.5, 4, n)
    fixed = rng.choice(n, 2, replace=False)
    lo[fixed] = hi[fixed] = x0[fixed]
    rows, rl, ru = [], [], []

    def add(coef, kind):
        v = float(coef @ x0)
        rows.append(coef)
        if kind == "eq":
            rl.append(v)
            ru.append(v)
        elif kind == "le":
            rl.append(-np.inf)
            ru.append(v + rng.uniform(0, 1))
        else:
            rl.append(v - rng.uniform(0, 1))
            ru.append(v + rng.uniform(0, 1))

    for _ in range(3):  # singleton rows
        c = np.zeros(n)
        c[rng.integers(n)] = rng.choice([-2.0, 0.5, 3.0])
        add(c, rng.choice(["le", "range"]))
    for _ in range(4):  # doubleton equalities, some chained
        i, j = rng.choice(n, 2, replace=False)
        c = np.zeros(n)
        c[i], c[j] = rng.uniform(0.5, 2) * rng.choice([-1, 1]), rng.uniform(0.5, 2)
        add(c, "eq")
    c = np.zeros(n)  # a row the box implies
    c[:3] = 1e-3
    rows.append(c)
    rl.append(-1e3)
    ru.append(1e3)
    for _ in range(6):  # dense rows
        c = rng.normal(size=n) * (rng.random(n) < 0.5)
        add(c, rng.choice(["le", "range", "eq"]))
    return sp.csr_matrix(np.array(rows)), np.array(rl), np.array(ru), lo, hi


def test_presolve_keeps_every_column_extreme():
    rng = np.random.default_rng(2595)
    checks = reduced_any = 0
    for _ in range(40):
        A, rl, ru, lo, hi = _random_lp(rng)
        red = presolve(A, rl, ru, lo, hi)
        assert red is not None
        n = A.shape[1]
        reduced_any += red.A.shape[0] < A.shape[0] and red.A.shape[1] < n
        ho, _ = _highs(A, rl, ru, lo, hi)
        hr, _ = _highs(red.A, red.row_lo, red.row_hi, red.col_lo, red.col_hi)
        nr = red.A.shape[1]
        for j in range(n):
            for s in (1.0, -1.0):
                v = _extreme(ho, n, j, s)
                assert isinstance(v, float)
                k, a, b = red.k[j], red.a[j], red.b[j]
                if k < 0:
                    w = b
                else:
                    w = a * _extreme(hr, nr, int(k), s * np.sign(a)) + b
                assert abs(v - w) <= 1e-7 * (1 + abs(v)), (j, s, v, w)
                checks += 1
    assert checks == 40 * 14 * 2
    assert reduced_any >= 30


def test_presolve_doubleton_chain_maps_to_one_column():
    # x0 = 2 x1 + 1, x1 = 3 x2 (x2 in [0, 1]); x3 free of them.
    A = sp.csr_matrix(np.array([[1.0, -2.0, 0, 0], [0, 1.0, -3.0, 0], [1.0, 0, 0, 1.0]]))
    rl = np.array([1.0, 0.0, -np.inf])
    ru = np.array([1.0, 0.0, 20.0])
    lo = np.array([-100.0, -100.0, 0.0, 0.0])
    hi = np.array([100.0, 100.0, 1.0, 10.0])
    red = presolve(A, rl, ru, lo, hi)
    assert red is not None and red.stats["doubleton"] == 2
    assert red.k[0] == red.k[1] == red.k[2] >= 0
    # x0 = 6 x2 + 1 and x1 = 3 x2 on the kept column (x0, x1 or x2 survives).
    kept = int(red.k[0])
    lo_k, hi_k = red.col_lo[kept], red.col_hi[kept]
    vals = {j: sorted((red.a[j] * lo_k + red.b[j], red.a[j] * hi_k + red.b[j])) for j in range(3)}
    np.testing.assert_allclose(vals[2], [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(vals[1], [0.0, 3.0], atol=1e-12)
    np.testing.assert_allclose(vals[0], [1.0, 7.0], atol=1e-12)


def test_presolve_reports_an_empty_lp():
    A = sp.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0]]))
    rl, ru = np.array([2.0, -np.inf]), np.array([np.inf, 1.0])
    red = presolve(A, rl, ru, np.zeros(2), np.full(2, 5.0))
    assert red is None
    # A box that crosses.
    red = presolve(sp.csr_matrix(np.ones((1, 1))), [-1.0], [1.0], [2.0], [1.0])
    assert red is None


def test_presolve_deadline_declines():
    A, rl, ru, lo, hi = _random_lp(np.random.default_rng(1))
    assert presolve(A, rl, ru, lo, hi, deadline=0.0) is None


class _StubLP:
    """An ``obbt_round`` node LP over a fixed HiGHS LP."""

    engine = "stub"

    def __init__(self, lp):
        self.highspy = highspy
        self._lp = lp

    def lp(self, lb, ub):
        return self._lp, int(self._lp.num_col_)


def test_obbt_round_presolved_matches(monkeypatch):
    rng = np.random.default_rng(7)
    rounds = 0
    for t in range(10):
        A, rl, ru, lo, hi = _random_lp(rng)
        # The kernel engine's LP is column-wise, the Python engine's row-wise.
        _, lp = _highs(A, rl, ru, lo, hi, rowwise=bool(t % 2))
        node = _StubLP(lp)
        cols = np.arange(A.shape[1])
        out = {}
        for flag in ("0", "1"):
            monkeypatch.setenv("DISCOPT_LP_DIVE_OBBT_PRESOLVE", flag)
            st: dict = {}
            r = LD.obbt_round(node, lo.copy(), hi.copy(), cols, 1e18, 2, st)
            assert r is not None
            out[flag] = (r, st)
        (a0, b0), _ = out["0"]
        (a1, b1), st1 = out["1"]
        assert st1["obbt_presolve_rows"] < A.shape[0]
        np.testing.assert_allclose(a1, a0, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(b1, b0, atol=1e-5, rtol=1e-5)
        # Never tighter than the true extremes (valid bounds).
        h, _ = _highs(A, rl, ru, lo, hi)
        for j in cols:
            assert a1[j] <= _extreme(h, A.shape[1], int(j), 1.0) + 1e-9
            assert b1[j] >= _extreme(h, A.shape[1], int(j), -1.0) - 1e-9
        rounds += 1
    assert rounds == 10


def test_flag_default_on(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_DIVE_OBBT_PRESOLVE", raising=False)
    assert LD._obbt_presolve_enabled() is True
    monkeypatch.setenv("DISCOPT_LP_DIVE_OBBT_PRESOLVE", "0")
    assert LD._obbt_presolve_enabled() is False
