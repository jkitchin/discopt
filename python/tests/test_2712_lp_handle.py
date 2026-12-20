"""#2712: ``LpHandle``, a persistent LP re-solved warm after bound edits, certified.

The handle may change how fast an answer comes, never what is certified: every
re-solve is compared against a cold solve and against ``lp_simplex.solve_lp`` on the
same LP, and the proved verdicts (infeasible, unbounded) are checked.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from discopt.solver import FeasRows, _matrix_solution_feasible
from discopt.solvers import SolveStatus
from discopt.solvers._box_bounds import BoxBounds
from discopt.solvers.lp_handle import RUST_INF, LpHandle
from discopt.solvers.lp_simplex import solve_lp


def _transport(seed: int = 0, F: int = 6, C: int = 8):
    rng = np.random.default_rng(seed)
    tc = rng.uniform(1, 20, (F, C))
    cap = np.full(F, 3.0 * C)
    A_dem = sp.kron(sp.csr_matrix(np.ones((1, F))), sp.identity(C)).tocsr()
    A_cap = sp.kron(sp.identity(F), sp.csr_matrix(np.ones((1, C)))).tocsr()
    A = sp.vstack([A_dem, A_cap]).tocsr()
    n = F * C
    row_lo = np.concatenate([rng.uniform(1, 10, C), np.full(F, -np.inf)])
    row_hi = np.concatenate([np.full(C, np.inf), cap])
    return tc.ravel(), A, row_lo, row_hi, np.zeros(n), np.full(n, 40.0), rng


def _reference(c, A, row_lo, row_hi, col_lb, col_ub):
    """The same LP through ``solve_lp`` (one-sided rows), as the independent oracle."""
    A = sp.csr_matrix(A)
    hi_rows = np.flatnonzero(row_hi < RUST_INF)
    lo_rows = np.flatnonzero(row_lo > -RUST_INF)
    A_ub = sp.vstack([A[hi_rows], -A[lo_rows]], format="csr")
    b_ub = np.concatenate([row_hi[hi_rows], -row_lo[lo_rows]])
    return solve_lp(c, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(col_lb, col_ub)))


def _random_lp(rng, m: int, n: int):
    """A bounded random LP with ranged, one-sided and free rows; feasible at x0."""
    A = sp.random(m, n, density=0.3, random_state=rng, format="csr")
    A.data = rng.uniform(-3, 3, A.data.size)
    col_lb = rng.uniform(-2, 0, n)
    col_ub = col_lb + rng.uniform(0.5, 4, n)
    x0 = rng.uniform(col_lb, col_ub)
    act = A @ x0
    row_lo = act - rng.uniform(0, 2, m)
    row_hi = act + rng.uniform(0, 2, m)
    kind = rng.integers(0, 4, m)
    row_lo[kind == 1] = -np.inf
    row_hi[kind == 2] = np.inf
    row_lo[kind == 3] = row_hi[kind == 3] = act[kind == 3]  # equality rows
    return rng.normal(size=n), A, row_lo, row_hi, col_lb, col_ub, x0


def test_rhs_sweep_warm_matches_cold_and_reference():
    c, A, row_lo, row_hi, col_lb, col_ub, rng = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    cold = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    C = 8
    compared = warm_seen = 0
    for _ in range(25):
        d = rng.uniform(1, 10, C)
        h.change_row_bounds(np.arange(C), d, np.inf)
        cold.change_row_bounds(np.arange(C), d, np.inf)
        r = h.solve()
        r0 = cold.solve(warm=False)
        ref = _reference(c, A, np.r_[d, row_lo[C:]], row_hi, col_lb, col_ub)
        assert r.status == r0.status == "optimal", (r.status, r.message)
        assert ref.status == SolveStatus.OPTIMAL
        tol = 1e-9 * (1 + abs(ref.objective))
        assert abs(r.objective - ref.objective) <= tol
        assert abs(r0.objective - ref.objective) <= tol
        # The certificate: a valid bound no worse than the HiGHS route's tolerance.
        assert r.bound is not None and r.bound <= r.objective
        assert r.objective - r.bound <= 1e-6 + 1e-9 * abs(r.objective)
        # Reduced costs are c - Aᵀy over the reported row dual.
        np.testing.assert_allclose(r.col_dual, c - A.T @ r.row_dual, atol=1e-12)
        assert _matrix_solution_feasible(
            r.x, sp.vstack([A, -A]), np.r_[row_hi, -np.r_[d, row_lo[C:]]], None, None,
            list(zip(col_lb, col_ub)),
        )  # fmt: skip
        warm_seen += r.warm
        compared += 1
    assert compared == 25
    # Every solve after the first starts from the previous basis.
    assert warm_seen == 24


@pytest.mark.parametrize("seed", range(8))
def test_random_lp_family_bound_edits_match_reference(seed):
    rng = np.random.default_rng(100 + seed)
    m, n = 12, 18
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _random_lp(rng, m, n)
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    checked = 0
    for _ in range(12):
        # Edit a few row and column bounds around a point that stays feasible.
        x0 = rng.uniform(col_lb, col_ub)
        act = A @ x0
        rows = rng.choice(m, 3, replace=False)
        lo_new = np.where(np.isfinite(row_lo[rows]), act[rows] - rng.uniform(0, 1, 3), -np.inf)
        hi_new = np.where(np.isfinite(row_hi[rows]), act[rows] + rng.uniform(0, 1, 3), np.inf)
        row_lo[rows], row_hi[rows] = lo_new, hi_new
        h.change_row_bounds(rows, lo_new, hi_new)
        cols = rng.choice(n, 2, replace=False)
        col_lb[cols] = np.minimum(col_lb[cols], x0[cols])
        col_ub[cols] = np.maximum(col_ub[cols], x0[cols])
        h.change_col_bounds(cols, col_lb[cols], col_ub[cols])
        # Rows of x0 changed by other edits may no longer hold: re-center them.
        act = A @ x0
        lo_fix = np.where(np.isfinite(row_lo), np.minimum(row_lo, act), -np.inf)
        hi_fix = np.where(np.isfinite(row_hi), np.maximum(row_hi, act), np.inf)
        row_lo[:], row_hi[:] = lo_fix, hi_fix
        h.change_row_bounds(np.arange(m), row_lo, row_hi)
        r = h.solve()
        ref = _reference(
            c, A, np.clip(row_lo, -RUST_INF, RUST_INF), np.clip(row_hi, -RUST_INF, RUST_INF),
            col_lb, col_ub,
        )  # fmt: skip
        assert ref.status == SolveStatus.OPTIMAL
        assert r.status == "optimal", (r.status, r.message)
        assert abs(r.objective - ref.objective) <= 1e-8 * (1 + abs(ref.objective))
        checked += 1
    assert checked == 12


def test_infeasible_edit_is_proved_and_recovers():
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    assert h.solve().status == "optimal"
    # Demand far above total capacity: infeasible, proved by phase 1.
    h.change_row_bounds(np.arange(8), 1e4, np.inf)
    r = h.solve()
    assert r.status == "infeasible", r.message
    h.change_row_bounds(np.arange(8), row_lo[:8], np.inf)
    r = h.solve()
    assert r.status == "optimal"
    ref = _reference(c, A, row_lo, row_hi, col_lb, col_ub)
    assert abs(r.objective - ref.objective) <= 1e-9 * (1 + abs(ref.objective))


def test_crossed_box_is_infeasible_without_a_solve():
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    h.change_col_bounds(3, 2.0, 1.0)
    r = h.solve()
    assert r.status == "infeasible" and "column 3" in r.message
    h.change_col_bounds(3, 0.0, 40.0)
    h.change_row_bounds(-1, 5.0, 4.0)
    r = h.solve()
    assert r.status == "infeasible" and "row 13" in r.message


def test_unbounded_is_verified():
    # min -x0 - x1  s.t.  x0 - x1 <= 1, x >= 0: the ray (1, 1) is unbounded.
    A = sp.csr_matrix(np.array([[1.0, -1.0]]))
    h = LpHandle([-1.0, -1.0], A, [-np.inf], [1.0], [0.0, 0.0], [np.inf, np.inf])
    assert h.solve().status == "unbounded"
    # Boxing the columns makes it bounded again.
    h.change_col_bounds([0, 1], 0.0, 5.0)
    r = h.solve()
    assert r.status == "optimal" and abs(r.objective - (-10.0)) <= 1e-9


def test_failed_warm_start_is_retried_cold(monkeypatch):
    import discopt._rust as rust

    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    first = h.solve()
    assert first.status == "optimal" and not first.warm
    real = rust.solve_lp_warm_csc_py
    calls = {"warm": 0, "cold": 0}

    def fake(*args, **kw):
        if args[9] is not None:
            calls["warm"] += 1
            out = list(real(*args, **kw))
            out[0] = "numerical"
            return tuple(out)
        calls["cold"] += 1
        return real(*args, **kw)

    monkeypatch.setattr(rust, "solve_lp_warm_csc_py", fake)
    r = h.solve()
    assert calls == {"warm": 1, "cold": 1}
    assert r.status == "optimal" and not r.warm
    assert abs(r.objective - first.objective) <= 1e-9 * (1 + abs(first.objective))


def test_point_failing_the_arbiter_is_not_optimal(monkeypatch):
    import discopt._rust as rust

    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    real = rust.solve_lp_warm_csc_py

    def corrupt(*args, **kw):
        out = list(real(*args, **kw))
        x = np.array(out[1])
        x[:] = 0.0  # inside its box, short on every demand row
        out[1] = x
        return tuple(out)

    monkeypatch.setattr(rust, "solve_lp_warm_csc_py", corrupt)
    r = h.solve()
    assert r.status == "error" and "fails its own constraints" in r.message
    assert r.x is None and r.objective is None


def test_zero_time_limit_reports_time_limit():
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    assert h.solve(time_limit=0.0).status == "time_limit"


def test_bad_input_is_refused():
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    with pytest.raises(ValueError, match="NaN"):
        LpHandle(c, A, np.r_[np.nan, row_lo[1:]], row_hi, col_lb, col_ub)
    with pytest.raises(ValueError, match="shape"):
        LpHandle(c[:-1], A, row_lo, row_hi, col_lb, col_ub)
    with pytest.raises(ValueError, match="finite"):
        LpHandle(np.r_[np.inf, c[1:]], A, row_lo, row_hi, col_lb, col_ub)
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    with pytest.raises(IndexError):
        h.change_row_bounds(99, 0.0, 1.0)
    with pytest.raises(ValueError, match="NaN"):
        h.change_col_bounds(0, np.nan, 1.0)
    with pytest.raises(TypeError):
        h.change_col_bounds(0.5, 0.0, 1.0)


@pytest.mark.parametrize("dense", [False, True])
def test_feas_rows_same_verdict_as_matrix(dense):
    rng = np.random.default_rng(7)
    checked = flipped = 0
    for _ in range(60):
        m, n = rng.integers(1, 9), rng.integers(1, 9)
        A = sp.random(m, n, density=0.5, random_state=rng, format="csr")
        A.data = rng.uniform(-5, 5, A.data.size) * 10.0 ** rng.integers(-3, 4, A.data.size)
        A = A.toarray() if dense else A
        x = rng.normal(size=n) * 10.0 ** rng.integers(-2, 3)
        act = np.asarray(A @ x).ravel()
        b = act + rng.normal(size=m) * 10.0 ** rng.integers(-9, 0)
        box = BoxBounds(x - rng.uniform(0, 1e-5, n), x + rng.uniform(0, 1, n))
        for A_ub, b_ub, A_eq, b_eq in ((A, b, None, None), (None, None, A, b), (A, b, A, b)):
            plain = _matrix_solution_feasible(x, A_ub, b_ub, A_eq, b_eq, box)
            prep = _matrix_solution_feasible(
                x,
                None if A_ub is None else FeasRows.of(A_ub),
                b_ub,
                None if A_eq is None else FeasRows.of(A_eq),
                b_eq,
                box,
            )
            assert plain == prep
            checked += 1
            flipped += not plain
    assert checked == 180
    # Both verdicts were exercised.
    assert 0 < flipped < checked


def test_duals_match_highs():
    highspy = pytest.importorskip("highspy")
    c, A, row_lo, row_hi, col_lb, col_ub, rng = _transport(seed=3)
    m, n = A.shape
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    H = highspy.Highs()
    H.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c, col_lb, col_ub
    lp.row_lower_, lp.row_upper_ = row_lo, row_hi
    Ac = A.tocsc()
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = Ac.indptr, Ac.indices, Ac.data
    H.passModel(lp)
    compared = 0
    for _ in range(10):
        d = rng.uniform(1, 10, 8)
        h.change_row_bounds(np.arange(8), d, np.inf)
        H.changeRowsBounds(8, np.arange(8, dtype=np.int32), d, np.full(8, highspy.kHighsInf))
        H.run()
        r = h.solve()
        sol = H.getSolution()
        oh = H.getInfo().objective_function_value
        assert r.status == "optimal"
        assert abs(r.objective - oh) <= 1e-9 * (1 + abs(oh))
        np.testing.assert_allclose(r.row_dual, np.array(sol.row_dual), atol=1e-8)
        np.testing.assert_allclose(r.col_dual, np.array(sol.col_dual), atol=1e-8)
        compared += 1
    assert compared == 10


def _stub_rust(monkeypatch, edit):
    import discopt._rust as rust

    real = rust.solve_lp_warm_csc_py

    def stub(*args, **kw):
        out = list(real(*args, **kw))
        edit(out)
        return tuple(out)

    monkeypatch.setattr(rust, "solve_lp_warm_csc_py", stub)


def test_feasible_suboptimal_point_is_feasible_not_optimal(monkeypatch):
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    opt = h.solve().objective

    def shift(out):
        x = np.array(out[1])
        x[0] += 5.0  # still on its rows (more supply, capacity slack): feasible, worse
        out[1] = x

    _stub_rust(monkeypatch, shift)
    r = h.solve(warm=False)
    assert r.status == "feasible"
    assert r.objective > opt + 1.0
    # The bound still comes from the dual and is valid for the true optimum.
    assert r.bound is not None and r.bound <= opt + 1e-9 * abs(opt)


def test_simplex_infeasible_label_needs_a_proof(monkeypatch):
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)

    def lie(out):
        out[0] = "infeasible"

    _stub_rust(monkeypatch, lie)
    r = h.solve()
    assert r.status == "error" and "not proved infeasible" in r.message


def test_simplex_unbounded_label_needs_a_verified_ray(monkeypatch):
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)

    def lie(out):
        out[0] = "unbounded"
        out[7] = np.ones(np.asarray(out[1]).shape)

    _stub_rust(monkeypatch, lie)
    r = h.solve()
    assert r.status == "error" and "unverified ray" in r.message


def test_small_box_violation_is_snapped_onto_the_box(monkeypatch):
    c, A, row_lo, row_hi, col_lb, col_ub, _ = _transport()
    h = LpHandle(c, A, row_lo, row_hi, col_lb, col_ub)
    x_ref = h.solve().x
    at_lb = np.flatnonzero(x_ref == 0.0)
    assert at_lb.size

    def nudge(out):
        x = np.array(out[1])
        x[at_lb] = -1e-7  # a hair outside the box, as the scaled simplex can return
        out[1] = x

    _stub_rust(monkeypatch, nudge)
    r = h.solve(warm=False)
    assert r.status == "optimal"
    assert np.all(r.x[at_lb] == 0.0)


@pytest.mark.parametrize("dense", [False, True])
def test_feas_rows_fields_match_a_dense_reference(dense):
    """``FeasRows`` holds what the arbiter used to compute per call: ``A`` as float64,
    ``|A|`` and ``‖A_i‖_∞`` (implicit zeros included, so an empty row has 0)."""
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(40):
        m, n = rng.integers(1, 9), rng.integers(1, 9)
        A = sp.random(m, n, density=0.4, random_state=rng, format="coo")
        A.data = rng.uniform(-5, 5, A.data.size) * 10.0 ** rng.integers(-3, 4, A.data.size)
        ref = A.toarray()
        P = FeasRows.of(ref.astype(np.float32).astype(np.float64) if dense else A)
        if dense:
            ref = ref.astype(np.float32).astype(np.float64)
        got_A = P.A.toarray() if sp.issparse(P.A) else P.A
        got_abs = P.abs_A.toarray() if sp.issparse(P.abs_A) else P.abs_A
        assert sp.issparse(P.A) == (not dense)
        if not dense:
            assert P.A.format == "csr" and P.A.dtype == np.float64
        np.testing.assert_array_equal(got_A, ref)
        np.testing.assert_array_equal(got_abs, np.abs(ref))
        np.testing.assert_array_equal(P.grad_inf, np.abs(ref).max(axis=1))
        assert FeasRows.of(P) is P
        checked += 1
    assert checked == 40
