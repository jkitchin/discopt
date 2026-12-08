"""#2469: the #1981 LP sign range is memoized per model, exactly.

``BilinearProductEqualityRule`` takes an affine factor's range by an LP over the
model's linear rows when the box interval straddles 0. On gabriel09 (1868 vars,
10088 rows) at 30 s these LPs cost 17.7 s of setup over 76 ranges, 52 of them an
exact repeat of an earlier (factor, box) pair. The rows are now built once per
model and each range is memoized on the factor and the exact box bytes, so a hit
returns the floats a re-solve would (bound-neutral, CLAUDE.md 5).
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import nonlinear_bound_tightening as N
from discopt._relax import poles


def _hhfair_like():
    """``x * (y - 0.255905 z) == 1`` with ``y >= 0.25846405 z``, ``z in [100, 200]``."""
    m = dm.Model("lp_sign_memo")
    x = m.continuous("x")
    y = m.continuous("y", lb=0.0, ub=1e4)
    z = m.continuous("z", lb=100.0, ub=200.0)
    m.subject_to(x * (y - 0.255905 * z) == 1)
    m.subject_to(y - 0.25846405 * z >= 0)
    m.minimize(x)
    return m


@pytest.fixture
def lp_calls(monkeypatch):
    monkeypatch.setenv("DISCOPT_FBBT_SIGN_DOMAIN", "1")
    calls = {"n": 0}
    real = poles._LinearRows._lp

    def counting(self, c, bounds, time_limit=None):
        calls["n"] += 1
        return real(self, c, bounds, time_limit)

    monkeypatch.setattr(poles._LinearRows, "_lp", counting)
    return calls


def _tighten(m, lb, ub):
    return N.BilinearProductEqualityRule().tighten(m, lb, ub, N._cached_flat_metadata(m))


@pytest.mark.unit
def test_a_repeated_range_is_not_resolved_and_is_bit_identical(lp_calls):
    m = _hhfair_like()
    lb, ub = np.array([-np.inf, 0.0, 100.0]), np.array([np.inf, 1e4, 200.0])
    lo1, hi1 = _tighten(m, lb, ub)
    assert lp_calls["n"] == 2, "control: the box straddles 0, so one range (two LPs) is solved"
    assert 0.0 < lo1[0] and np.isfinite(hi1[0])
    lo2, hi2 = _tighten(m, lb, ub)
    assert lp_calls["n"] == 2, "an identical (factor, box) re-solved the LP"
    np.testing.assert_array_equal(lo1, lo2)
    np.testing.assert_array_equal(hi1, hi2)
    # A fresh model (no memo) gives the same floats: the memo changes no bound.
    lo3, hi3 = _tighten(_hhfair_like(), lb, ub)
    assert lp_calls["n"] == 4
    np.testing.assert_array_equal(lo1, lo3)
    np.testing.assert_array_equal(hi1, hi3)


@pytest.mark.unit
def test_a_different_box_is_solved_again(lp_calls):
    m = _hhfair_like()
    lb, ub = np.array([-np.inf, 0.0, 100.0]), np.array([np.inf, 1e4, 200.0])
    _, hi1 = _tighten(m, lb, ub)
    ub2 = ub.copy()
    ub2[2] = 150.0
    lo2, hi2 = _tighten(m, lb, ub2)
    assert lp_calls["n"] == 4, "a changed box must miss the memo"
    # Soundness on the new box: feasible points keep x inside the bound.
    for zv in np.linspace(100.0, 150.0, 6):
        for yv in (0.25846405 * zv, 0.3 * zv, 1e3):
            xv = 1.0 / (yv - 0.255905 * zv)
            assert lo2[0] <= xv <= hi2[0], (zv, yv, xv)


@pytest.mark.unit
def test_a_row_body_replaced_in_place_rebuilds_the_rows(lp_calls):
    m = _hhfair_like()
    x, y, z = m._variables
    lb, ub = np.array([-np.inf, 0.0, 100.0]), np.array([np.inf, 1e4, 200.0])
    lo1, _ = _tighten(m, lb, ub)
    assert 0.0 < lo1[0]
    # Same constraint object, new body (what the #2090 exact pass does): the row
    # no longer keeps the factor positive, so a stale memo or row set would keep
    # a bound the model no longer implies.
    # The row is stored as ``body <= 0``; the new body says only ``y >= 0``.
    assert m._constraints[1].sense == "<="
    m._constraints[1].body = 0.0 * z - y
    lo2, hi2 = _tighten(m, lb, ub)
    assert lp_calls["n"] == 4, "the replaced body must rebuild the rows and re-solve"
    assert lo2[0] == -np.inf and hi2[0] == np.inf, (lo2[0], hi2[0])


@pytest.mark.unit
def test_the_memo_is_bounded(lp_calls, monkeypatch):
    monkeypatch.setattr(N, "_LP_SIGN_MEMO_MAX", 3)
    m = _hhfair_like()
    lb = np.array([-np.inf, 0.0, 100.0])
    for k in range(6):
        ub = np.array([np.inf, 1e4, 200.0 - k])
        _tighten(m, lb, ub)
    rows = N._lp_rows_for_sign(m)
    assert len(rows.memo) == 3
    assert lp_calls["n"] == 12


@pytest.mark.unit
def test_a_spent_deadline_solves_no_lp_claims_nothing_and_is_not_memoized(lp_calls):
    import time

    m = _hhfair_like()
    lb, ub = np.array([-np.inf, 0.0, 100.0]), np.array([np.inf, 1e4, 200.0])
    lo, hi = N.BilinearProductEqualityRule().tighten(
        m, lb, ub, N._cached_flat_metadata(m), deadline=time.perf_counter() - 1.0
    )
    assert lp_calls["n"] == 0, "an LP was started past the deadline"
    assert lo[0] == -np.inf and hi[0] == np.inf, "an unsolved range made a claim"
    assert len(N._lp_rows_for_sign(m).memo) == 0, "a deadline-stopped range was memoized"
    # Without the deadline the same range is solved and tightens: the stop forwent
    # a bound, it did not record the absence of one.
    lo2, _ = _tighten(m, lb, ub)
    assert lp_calls["n"] == 2 and 0.0 < lo2[0]


@pytest.mark.unit
def test_range_until_reports_a_deadline_stop():
    import time

    m = _hhfair_like()
    rows = poles._LinearRows(m)
    lo, hi, complete = rows.range_until({1: 1.0, 2: -0.255905}, 0.0, None)
    assert complete and lo > 0.0 and np.isfinite(hi)
    lo, hi, complete = rows.range_until({1: 1.0, 2: -0.255905}, 0.0, time.perf_counter() - 1)
    assert not complete and lo == -np.inf and hi == np.inf


def _undecidable_rows(n_rows: int):
    """``n_rows`` rows ``x_i * (y_i - z_i) == 1`` whose factor the linear rows
    cannot keep away from 0, plus one hhfair-like row the LP decides."""
    m = dm.Model("lp_sign_useless")
    for i in range(n_rows):
        x = m.continuous(f"x{i}")
        y = m.continuous(f"y{i}", lb=0.0, ub=10.0)
        z = m.continuous(f"z{i}", lb=0.0, ub=10.0)
        m.subject_to(x * (y - z) == 1)
        m.subject_to(y + z <= 15.0)  # a linear row on the factor's support
    m.minimize(m._variables[0])
    return m


@pytest.mark.unit
@pytest.mark.parametrize("limited", [False, True])
def test_the_useless_limit_stops_the_sign_lps(lp_calls, monkeypatch, limited):
    monkeypatch.setenv("DISCOPT_FBBT_SIGN_LP_USELESS_LIMIT", "1" if limited else "0")
    n_rows = N._LP_SIGN_MAX_USELESS + 7
    m = _undecidable_rows(n_rows)
    lb = np.array([v.lb for v in m._variables], dtype=np.float64).ravel()
    ub = np.array([v.ub for v in m._variables], dtype=np.float64).ravel()
    lo, hi = _tighten(m, lb, ub)
    expect = N._LP_SIGN_MAX_USELESS if limited else n_rows
    assert lp_calls["n"] == 2 * expect, (lp_calls["n"], expect)
    # Nothing was decidable, so the limit changed no bound here.
    np.testing.assert_array_equal(lo[0::3], lb[0::3])
    np.testing.assert_array_equal(hi[0::3], ub[0::3])


@pytest.mark.unit
def test_a_deciding_range_resets_the_useless_count(lp_calls, monkeypatch):
    monkeypatch.setenv("DISCOPT_FBBT_SIGN_LP_USELESS_LIMIT", "1")
    m = _hhfair_like()
    rows = N._lp_rows_for_sign(m)
    rows.n_useless = N._LP_SIGN_MAX_USELESS - 1
    lb, ub = np.array([-np.inf, 0.0, 100.0]), np.array([np.inf, 1e4, 200.0])
    lo, _ = _tighten(m, lb, ub)
    assert 0.0 < lo[0] and rows.n_useless == 0
