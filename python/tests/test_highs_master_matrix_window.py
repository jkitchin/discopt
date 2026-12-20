"""The HiGHS MILP master must fit whole-model rows to HiGHS's coefficient window.

``passModel`` drops every ``|a_ij| <= small_matrix_value`` (1e-9) and answers
``kWarning``. The lazy path already fitted each cut with ``_prepare_cut_row``
(#1066), but ``solve_milp`` -- the master plain OA rebuilds every iteration --
passed rows as given and read the warning as ``HiGHS rejected the master model``.
With HiGHS as the convex route's default master that raise sent ``st_test1``,
``nvs12``, ``cvxnonsep_psig30`` and ``clay0303hfsg`` straight to the spatial
fallback without running OA at all (measured on the route panel, 2026-10-04).
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("highspy")

from discopt.solvers import SolveStatus  # noqa: E402
from discopt.solvers.milp_highs import _fit_rows_to_window, solve_milp  # noqa: E402


@pytest.fixture(autouse=True)
def _pin_highs_oa_master(monkeypatch):
    """These tests cover the HiGHS OA master, an opt-out since highs-parity D3 flipped
    the default to the in-house master (2026-11-07). Pin it, as a test that sets the
    variable itself still overrides."""
    monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_OA_MASTER", "highs")


DATA = pathlib.Path(__file__).parent / "data"


def test_a_row_with_a_tiny_entry_is_rescaled_not_rejected():
    """``x + 1e-11 y <= 3.5``: an exact power-of-two rescale lifts the entry."""
    r = solve_milp(
        c=np.array([-1.0, 0.0]),
        A_ub=np.array([[1.0, 1e-11]]),
        b_ub=np.array([3.5]),
        bounds=[(0, 10), (0, 5)],
        integrality=np.array([1, 0]),
    )
    assert r.status == SolveStatus.OPTIMAL
    assert r.objective == pytest.approx(-3.0)
    assert r.bound <= r.objective + 1e-9


def test_rows_without_a_tiny_entry_pass_bit_for_bit():
    a = sp.csr_matrix(np.array([[1.0, 2.0], [3.0, 0.0]]))
    rhs = np.array([1.0, 2.0])
    out_a, out_rhs = _fit_rows_to_window(
        a, rhs, np.zeros(2), np.ones(2), 1e-9, 1e15, equality=False
    )
    assert out_a is a and out_rhs is rhs


def test_a_dropped_term_loosens_the_row_on_its_valid_side():
    """Span 1e-14..1e11 exceeds the window: the tiny term is dropped and absorbed."""
    a = sp.csr_matrix(np.array([[1e11, -1e-14]]))
    out_a, out_rhs = _fit_rows_to_window(
        a, np.array([1.0]), np.zeros(2), np.array([10.0, 5.0]), 1e-9, 1e15, equality=False
    )
    row = out_a.toarray().ravel()
    assert row[1] == 0.0
    scale = row[0] / 1e11
    # Implied by the original: every x the original row admits, this one admits.
    assert out_rhs >= scale * (1.0 + 5e-14)


def test_an_unbounded_binding_column_is_refused():
    a = sp.csr_matrix(np.array([[1e11, -1e-14]]))
    with pytest.raises(ValueError, match="unbounded on the binding side"):
        _fit_rows_to_window(
            a,
            np.array([1.0]),
            np.zeros(2),
            np.array([10.0, np.inf]),
            1e-9,
            1e15,
            equality=False,
        )


def test_an_equality_row_that_would_lose_a_term_is_refused():
    a = sp.csr_matrix(np.array([[1e11, 1e-14]]))
    with pytest.raises(ValueError, match="equality row 0"):
        _fit_rows_to_window(a, np.array([1.0]), np.zeros(2), np.ones(2), 1e-9, 1e15, equality=True)


def test_an_equality_row_is_exactly_rescaled_when_it_fits():
    a = sp.csr_matrix(np.array([[1.0, 1e-11]]))
    out_a, out_rhs = _fit_rows_to_window(
        a, np.array([2.0]), np.zeros(2), np.ones(2), 1e-9, 1e15, equality=True
    )
    row = out_a.toarray().ravel()
    scale = row[0]
    assert np.frexp(scale)[0] == 0.5  # a power of two: exact
    assert row[1] == 1e-11 * scale and out_rhs[0] == 2.0 * scale


def test_st_test1_runs_oa_on_the_highs_master_instead_of_falling_back(monkeypatch):
    from discopt.modeling.core import from_nl

    monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_OA_MASTER", "highs")
    path = next(DATA.glob("minlplib*/st_test1.nl"))
    r = from_nl(str(path)).solve(time_limit=20)
    route = r.algorithm_route or ""
    assert "master=highs" in route
    assert "fell back" not in route, route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.0, abs=1e-6)


def test_a_row_with_an_oversize_entry_is_scaled_down_not_rejected():
    """``1e16 x + y <= 3.5e16``: HiGHS refuses ``|a| >= 1e15`` outright (kError)."""
    r = solve_milp(
        c=np.array([-1.0, 0.0]),
        A_ub=np.array([[1e16, 1.0]]),
        b_ub=np.array([3.5e16]),
        bounds=[(0, 10), (0, 5)],
        integrality=np.array([1, 0]),
    )
    assert r.status == SolveStatus.OPTIMAL
    assert r.objective == pytest.approx(-3.0)


def test_the_lazy_cut_row_is_scaled_down_by_a_power_of_two():
    from discopt.solvers.milp_highs import _prepare_cut_row

    idx, vals, rhs = _prepare_cut_row(
        np.array([1.6e22, 2.0]), 4.0e22, np.zeros(2), np.ones(2), 1e-9, 1e15
    )
    scale = vals[0] / 1.6e22
    assert np.frexp(scale)[0] == 0.5 and scale < 1.0
    assert np.abs(vals).max() < 1e15
    assert list(idx) == [0, 1] and vals[1] == 2.0 * scale and rhs == 4.0e22 * scale


# ------------------------------------------- #2492: fitting by row slice, not dense rows
def _dense_reference_fit(a, rhs, lb, ub, small_tol, large_tol, equality):
    """The dense-row fitting ``_fit_rows_to_window`` used before #2492, kept as the
    reference: every misfit row densified, fitted, and written back."""
    from discopt.solvers.milp_highs import HighsRowRefusal, _prepare_cut_row

    if a.nnz == 0:
        return a, rhs
    misfit = np.zeros(a.shape[0], dtype=bool)
    rows_of_nz = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    a_abs = np.abs(a.data)
    misfit[rows_of_nz[(a_abs <= small_tol) | (a_abs >= large_tol)]] = True
    if not misfit.any():
        return a, rhs
    a = a.tolil(copy=True)
    rhs = rhs.copy()
    for i in np.flatnonzero(misfit):
        dense = a.getrow(i).toarray().ravel()
        nnz_before = int(np.count_nonzero(dense))
        idx, vals, new_rhs = _prepare_cut_row(
            dense, float(rhs[i]), lb, ub, small_tol, large_tol, drop_negligible=not equality
        )
        if equality and idx.size != nnz_before:
            raise HighsRowRefusal(f"equality row {i}")
        row = np.zeros(a.shape[1])
        row[idx] = vals
        a[i, :] = row
        rhs[i] = new_rhs
    return a.tocsr(), rhs


def _random_rows(rng, raw: bool):
    m, n = int(rng.integers(1, 9)), int(rng.integers(1, 9))
    nnz = int(rng.integers(0, m * n + 4))
    r, c = rng.integers(0, m, nnz), rng.integers(0, n, nnz)
    v = 10.0 ** rng.uniform(-14, 18, nnz) * rng.choice([-1.0, 1.0], nnz)
    v[rng.random(nnz) < 0.1] = 0.0  # explicit zeros
    if raw:  # unsorted columns, duplicates: a CSR as a caller may build it
        order = np.argsort(r, kind="stable")
        r, c, v = r[order], c[order], v[order]
        ptr = np.concatenate(([0], np.cumsum(np.bincount(r, minlength=m))))
        a = sp.csr_matrix((v, c, ptr), shape=(m, n))
    else:
        a = sp.csr_matrix((v, (r, c)), shape=(m, n))
    lb = np.where(rng.random(n) < 0.2, -1e30, rng.uniform(-5.0, 0.0, n))
    ub = np.where(rng.random(n) < 0.2, 1e30, rng.uniform(0.0, 5.0, n))
    lb[rng.random(n) < 0.15] = 0.0
    rhs = rng.normal(size=m) * 10.0 ** rng.uniform(-3, 3, m)
    return a, rhs, lb, ub


def test_slice_fitting_is_the_dense_fitting_bit_for_bit():
    """The row-slice fitting returns the dense route's matrix and right-hand side
    exactly (same entries, same order, same floats) and refuses the same rows."""
    from discopt.solvers.milp_highs import HighsRowRefusal

    rng = np.random.default_rng(2492)
    outcomes = {"ok": 0, "refused": 0}
    for trial in range(1500):
        a, rhs, lb, ub = _random_rows(rng, raw=bool(trial % 2))
        equality = bool(rng.random() < 0.3)
        try:
            ref = _dense_reference_fit(a.copy(), rhs.copy(), lb, ub, 1e-9, 1e15, equality)
        except HighsRowRefusal:
            with pytest.raises(HighsRowRefusal):
                _fit_rows_to_window(a.copy(), rhs.copy(), lb, ub, 1e-9, 1e15, equality=equality)
            outcomes["refused"] += 1
            continue
        got = _fit_rows_to_window(a.copy(), rhs.copy(), lb, ub, 1e-9, 1e15, equality=equality)
        ra, ga = sp.csr_matrix(ref[0]), sp.csr_matrix(got[0])
        assert ra.shape == ga.shape
        assert np.array_equal(ra.indptr, ga.indptr), trial
        assert np.array_equal(ra.indices, ga.indices), trial
        assert np.array_equal(ra.data, ga.data), trial
        assert np.array_equal(ref[1], got[1]), trial
        outcomes["ok"] += 1
    # Both outcomes exercised (CLAUDE.md section 6).
    assert outcomes["ok"] > 500 and outcomes["refused"] > 50, outcomes


def test_a_refusal_names_model_columns():
    """A row passed by its nonzeros still names its model columns in a refusal."""
    from discopt.solvers.milp_highs import HighsRowRefusal

    a = sp.csr_matrix(np.array([[0.0, 0.0, 1.0, 1e-30, 0.0, 1e9]]))
    lb, ub = np.zeros(6), np.full(6, 2.0)
    lb[3] = -1e30  # binding side open for the positive tiny term
    with pytest.raises(HighsRowRefusal, match=r"columns \[3\]"):
        _fit_rows_to_window(a, np.array([1.0]), lb, ub, 1e-9, 1e15, equality=False)


def test_fitting_never_densifies_a_row(monkeypatch):
    """#2492: the dense route cost O(rows x columns): 23 s of Python on the 15413
    misfit rows of an undercover sub-MIP (9191 columns) that HiGHS then solved in
    under 1 s. The slice route reads no dense row and builds no LIL matrix."""

    def refuse(*args, **kwargs):
        raise AssertionError("densified a row")

    monkeypatch.setattr(sp.csr_matrix, "tolil", refuse)
    monkeypatch.setattr(sp.lil_matrix, "getrow", refuse)
    a = sp.csr_matrix(np.array([[1.0, 1e-11, 0.0], [0.0, 2.0, 3.0], [1e-12, 0.0, 4.0]]))
    out_a, out_rhs = _fit_rows_to_window(
        a, np.array([3.5, 1.0, 2.0]), np.zeros(3), np.ones(3), 1e-9, 1e15, equality=False
    )
    assert out_a.shape == (3, 3) and out_rhs.shape == (3,)
    assert np.abs(out_a.data).min() > 1e-9
