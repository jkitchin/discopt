"""#2706: the per-solve fixed cost of a small LP, cut without changing any answer.

Every change here is bound-neutral (CLAUDE.md §5): the tests pin that each fast path
returns exactly, bit for bit, what the path it bypasses returns.

- ``constraint_linear_rows`` (one Rust call for every row) against the per-row
  ``constraint_quadratic_form`` reading, through the two helpers of
  ``_lp_rows_from_repr``, on the in-repo MINLPLib corpus and on fast-API models.
- The Rust fast path for flat linear rows inside ``quadratic_form`` has its own
  bit-identity test against the general walk in ``crates/discopt-core/src/expr.rs``
  (``test_flat_linear_fast_path_matches_general_walk``).
"""

from __future__ import annotations

import os

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt._relax import problem_classifier as pc
from discopt.modeling.core import from_nl

DATA = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")


def _per_row(repr_):
    """The per-row reading, or the exception it raises."""
    try:
        return pc._lp_row_coo_per_row(repr_, repr_.n_vars, repr_.n_constraints, False)
    except pc._NotQuadraticError as e:
        return e


def _same_layout(bulk, per_row) -> None:
    kinds, rows, cols, vals, b = bulk
    n_eq, n_ineq, block, p_rows, p_cols, p_vals, p_b = per_row
    assert kinds.count("eq") == n_eq and len(kinds) == n_eq + n_ineq
    k = len(rows)
    # The per-row lists also carry the logical block, appended later by the caller:
    # they hold only the structural entries here, the same count as the bulk arrays.
    assert rows.tolist() == p_rows[:k] and len(p_rows) == k
    assert cols.tolist() == p_cols[:k]
    # Bitwise: -0.0 against 0.0 and every last ulp count.
    assert np.array_equal(
        np.asarray(vals, np.float64).view(np.uint64), np.asarray(p_vals, np.float64).view(np.uint64)
    )
    assert np.array_equal(
        np.asarray(b, np.float64).view(np.uint64), np.asarray(p_b, np.float64).view(np.uint64)
    )


def _corpus():
    return sorted(f for f in os.listdir(DATA) if f.endswith(".nl"))


@pytest.mark.parametrize("name", _corpus())
def test_bulk_rows_match_per_row_reading_on_corpus(name):
    m = from_nl(os.path.join(DATA, name))
    repr_ = pc._model_repr_or_decline(m, pc._NotLinearError)
    bulk = pc._lp_row_coo_bulk(repr_)
    per_row = _per_row(repr_)
    if bulk is None:
        # The bulk call declines exactly when some row is not linear: the per-row
        # reading must then refuse too (and name the row).
        assert isinstance(per_row, pc._NotQuadraticError), name
    else:
        assert not isinstance(per_row, Exception), (name, per_row)
        _same_layout(bulk, per_row)


def _fast_api_model(seed: int) -> dm.Model:
    rng = np.random.default_rng(seed)
    m = dm.Model(f"fast{seed}")
    x = m.continuous("x", shape=(7,), lb=np.zeros(7), ub=np.ones(7))
    Y = m.continuous("Y", shape=(3, 4), lb=np.zeros((3, 4)), ub=np.ones((3, 4)))
    z = m.continuous("z", lb=-1.0, ub=1.0)
    w = m.continuous("w", lb=0.0, ub=2.0)
    for sense in ("<=", ">=", "=="):
        A = sp.random(4, 7, density=0.5, random_state=rng, format="csr")
        A.data = rng.choice([1.0, -1.0, 0.5, -0.0, 3.25, 1e-300], size=A.nnz)
        m.add_linear_constraints(A, x, sense, rng.uniform(-1, 1, 4))
    B = sp.random(3, 12, density=0.4, random_state=rng, format="csr")
    m.add_linear_constraints(B, Y, "<=", rng.uniform(0, 2, 3))
    m.add_linear_constraints(sp.csr_matrix(np.array([[1.0, -2.0]])), [z, w], "==", [0.25])
    m.subject_to(dm.sum(x) + 2 * z <= 3.0)  # an expression row beside the fast-API rows
    m.add_linear_objective(rng.uniform(-1, 1, 7), x)
    return m


@pytest.mark.parametrize("seed", range(8))
def test_bulk_rows_match_per_row_reading_on_fast_api(seed):
    m = _fast_api_model(seed)
    repr_ = pc._model_repr_or_decline(m, pc._NotLinearError)
    bulk = pc._lp_row_coo_bulk(repr_)
    assert bulk is not None
    per_row = _per_row(repr_)
    assert not isinstance(per_row, Exception)
    _same_layout(bulk, per_row)


def test_bulk_rows_decline_a_quadratic_row():
    m = dm.Model("q")
    x = m.continuous("x", shape=(3,), lb=np.zeros(3), ub=np.ones(3))
    m.add_linear_constraints(sp.identity(3, format="csr"), x, "<=", np.ones(3))
    m.subject_to(x[0] * x[1] <= 0.5)
    m.minimize(dm.sum(x))
    repr_ = pc._model_repr_or_decline(m, pc._NotLinearError)
    assert pc._lp_row_coo_bulk(repr_) is None
    assert isinstance(_per_row(repr_), pc._NotQuadraticError)


# ── Dual naming: the vectorized row matching against the reference loop ──────────


def _lp_models():
    rng = np.random.default_rng(2706)
    out = []
    for k in range(6):
        n, m_rows = int(rng.integers(4, 60)), int(rng.integers(2, 30))
        m = dm.Model(f"lp{k}")
        x = m.continuous("x", shape=(n,), lb=np.zeros(n), ub=rng.uniform(1, 5, n))
        A = sp.random(m_rows, n, density=0.3, random_state=rng, format="csr")
        A.data[::5] = 0.0  # explicit zeros the matching must drop
        m.add_linear_constraints(A, x, "<=", A @ np.full(n, 0.5) + 1.0, name="cap")
        E = sp.random(2, n, density=0.5, random_state=rng, format="csr")
        m.add_linear_constraints(E, x, "==", E @ rng.uniform(0, 1, n), name="bal")
        m.add_linear_objective(rng.normal(size=n), x)
        out.append(m)
    # Duplicate and sign-flipped rows: their duals are not identifiable and must be
    # omitted by both paths alike.
    m = dm.Model("dup")
    x = m.continuous("x", shape=(3,), lb=np.zeros(3), ub=np.full(3, 4.0))
    A = sp.csr_matrix(np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 2.0]]))
    m.add_linear_constraints(A, x, "<=", np.array([2.0, 2.0, 3.0]), name="dup")
    m.add_linear_constraints(
        sp.csr_matrix(np.array([[-1.0, -1.0, 0.0]])), x, ">=", [-2.0], name="flip"
    )
    m.subject_to(x[0] - x[2] >= -1.0, name="expr")
    m.minimize(-dm.sum(x))
    out.append(m)
    # A transportation LP, the #2706 reproducer's shape.
    F, C = 6, 9
    tc = rng.uniform(1, 20, (F, C))
    m = dm.Model("transport")
    y = m.continuous("y", shape=(F, C), lb=np.zeros((F, C)), ub=np.full((F, C), 50.0))
    m.add_linear_constraints(
        sp.kron(sp.csr_matrix(np.ones((1, F))), sp.identity(C)).tocsr(),
        y,
        ">=",
        rng.uniform(1, 10, C),
        name="dem",
    )
    m.add_linear_constraints(
        sp.kron(sp.identity(F), sp.csr_matrix(np.ones((1, C)))).tocsr(),
        y,
        "<=",
        np.full(F, 20.0),
        name="cap",
    )
    m.add_linear_objective(tc.ravel(), y)
    out.append(m)
    return out


def _duals_bits(r):
    cd = r.constraint_duals
    if cd is None:
        return None
    return {k: np.asarray(v, np.float64).tobytes() for k, v in cd.items()}


@pytest.mark.usefixtures("python_routes")
def test_vectorized_dual_matching_matches_reference_loop(monkeypatch):
    import discopt.solver as S

    fired = []
    real = S._match_rows_vectorized

    def spy(*a, **k):
        got = real(*a, **k)
        fired.append(got is not None)
        return got

    compared = 0
    for m in _lp_models():
        monkeypatch.setattr(S, "_match_rows_vectorized", spy)
        fast = m.solve(time_limit=30)
        monkeypatch.setattr(S, "_match_rows_vectorized", lambda *a, **k: None)
        ref = m.solve(time_limit=30)
        assert fast.status == ref.status == "optimal", m.name
        assert _duals_bits(fast) == _duals_bits(ref), m.name
        assert fast.objective == ref.objective
        compared += 1
    # The probe fired: the vectorized path answered on every model it was offered.
    assert compared == len(_lp_models()) and fired and all(fired), fired
    # And the duplicate rows really were withheld (the fail-closed rule ran).
    dup = _lp_models()[-2].solve(time_limit=30)
    assert "dup" not in (dup.constraint_duals or {}) and "flip" not in (dup.constraint_duals or {})


# ── The builder linear objective read off its block, against the expression walk ─


def _walk_objective_row(m, n):
    """What ``AffineEvaluator.try_build`` computed before #2706, verbatim."""
    from discopt._affine_evaluator import _csr_rows
    from discopt._relax.affine_array import affine_of, scalar_linear_of

    obj = m._objective_expression()
    lin = scalar_linear_of(obj, m._flat_var_offset, n)
    if lin is not None:
        cols, vals, c0 = lin
        return _csr_rows(sp.csr_matrix((vals, (np.zeros_like(cols), cols)), shape=(1, n)), n), c0
    aff = affine_of(obj, m._flat_var_offset, n)
    return (None if aff.M is None else _csr_rows(aff.M, n)), float(aff.b[0])


def _row_bits(c):
    if c is None:
        return None
    return (
        c.shape,
        np.asarray(c.indptr, np.int64).tobytes(),
        np.asarray(c.indices, np.int64).tobytes(),
        c.data.view(np.int64).tobytes(),
    )


def test_builder_linear_objective_row_matches_expression_walk():
    from discopt._affine_evaluator import _builder_linear_objective_row

    rng = np.random.default_rng(27061)
    # Every kind of value the builder accepts; NaN and infinities are refused there
    # (test_round11_empty_variables_infinite_rows.py), so neither reader sees one.
    special = np.array([0.0, -0.0, 1.0, -2.5, 1e300, -1e300, -1e-300, 5e-324])
    taken = compared = 0
    for case in range(240):
        m = dm.Model(f"o{case}")
        m.continuous("lead", shape=(int(rng.integers(0, 3)),), lb=0, ub=1)
        shape = [(), (1,), (int(rng.integers(2, 9)),), (2, int(rng.integers(2, 5)))][case % 4]
        y = m.continuous("y", shape=shape, lb=0, ub=1)
        m.continuous("tail", shape=(2,), lb=0, ub=1)
        size = int(np.prod(shape)) if shape else 1
        c = rng.choice(special, size) if case % 3 else rng.normal(size=size)
        if case % 7 == 0:
            c = np.zeros(size)
        constant = float(rng.choice([0.0, -0.0, 0.25, -1e300, 3.0]))
        m.add_linear_objective(c.reshape(shape) if shape else float(c[0]), y, constant=constant)
        n = int(sum(v.size for v in m._variables))
        got = _builder_linear_objective_row(m, n)
        if got is None:
            continue
        taken += 1
        want = _walk_objective_row(m, n)
        assert _row_bits(got[0]) == _row_bits(want[0]), case
        assert np.float64(got[1]).tobytes() == np.float64(want[1]).tobytes(), case
        compared += 1
    assert compared == taken and taken > 30, (taken, compared)


# ── Nonlinear bound tightening: a non-applying rule is skipped, result unchanged ─


def test_tightening_skip_is_bit_identical(monkeypatch):
    import discopt._relax.nonlinear_bound_tightening as N
    from discopt.solver import flat_variable_bounds

    def run_both(m):
        lb, ub = flat_variable_bounds(m)
        fast = N.tighten_nonlinear_bounds(m, lb, ub)
        with monkeypatch.context() as mp:
            mp.setattr(N, "_same_bits", lambda a, b: False)
            ref = N.tighten_nonlinear_bounds(m, lb, ub)
        return fast, ref

    names = sorted(f[:-3] for f in os.listdir(DATA) if f.endswith(".nl"))
    compared = 0
    for name in names:
        m = from_nl(os.path.join(DATA, name + ".nl"))
        (flb, fub, fst), (rlb, rub, rst) = run_both(m)
        assert flb.tobytes() == rlb.tobytes() and fub.tobytes() == rub.tobytes(), name
        assert fst == rst, name
        compared += 1
    assert compared == len(names) > 50


# ── Slack-row orientation: vectorized against the scan it replaced ──────────────


def _orientation_loop(A, n_orig, n_slack, col_ub):
    """The pre-#2706 body of ``_slack_row_orientation``'s inference path, verbatim."""
    from discopt.solver import _fixed_col_mask

    m = A.shape[0]
    indptr, indices, data = A.indptr, A.indices, A.data
    is_ub = np.zeros(m, dtype=bool)
    sign = np.ones(m, dtype=np.float64)
    fixed = _fixed_col_mask(col_ub, A.shape[1])
    if n_slack > 0:
        for i in range(m):
            best_abs = 0.0
            best_val = 0.0
            for k in range(indptr[i], indptr[i + 1]):
                if indices[k] < n_orig or (fixed is not None and fixed[indices[k]]):
                    continue
                a = abs(data[k])
                if a > best_abs:
                    best_abs = a
                    best_val = data[k]
            if best_abs > 1e-15:
                is_ub[i] = True
                sign[i] = 1.0 if best_val > 0 else -1.0
    return is_ub, sign


def test_slack_row_orientation_matches_scan():
    from discopt.solver import _slack_row_orientation

    rng = np.random.default_rng(27062)
    vals = np.array([0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 1e-16, -1e-16, 1e-15, 3.0, np.nan])
    compared = picked = 0
    for case in range(300):
        m, n_orig, n_slack = (
            int(rng.integers(0, 12)),
            int(rng.integers(0, 6)),
            int(rng.integers(0, 6)),
        )
        n = n_orig + n_slack
        if n == 0:
            continue
        dense = np.where(rng.random((m, n)) < 0.5, rng.choice(vals, (m, n)), 0.0)
        A = sp.csr_matrix(dense)
        if case % 3 == 0 and A.nnz:  # explicit stored zeros and an unsorted row order
            A.data[rng.random(A.nnz) < 0.2] = 0.0
            for i in range(m):
                lo, hi = A.indptr[i], A.indptr[i + 1]
                p = rng.permutation(hi - lo) + lo
                A.indices[lo:hi], A.data[lo:hi] = A.indices[p], A.data[p].copy()
            A.has_sorted_indices = False
        col_ub = None
        if case % 2:
            col_ub = np.where(rng.random(n) < 0.3, 0.0, np.inf)
        got = _slack_row_orientation(A, n_orig, n_slack, col_ub)
        want = _orientation_loop(A, n_orig, n_slack, col_ub)
        assert got[0].tobytes() == want[0].tobytes(), case
        assert got[1].tobytes() == want[1].tobytes(), case
        compared += 1
        picked += int(want[0].sum())
    assert compared > 250 and picked > 200, (compared, picked)


# ── The whole row block: bulk arrays against the per-row lists, end to end ──────


def _rows_bits(rows):
    A = rows.A_eq
    if sp.issparse(A):
        A = sp.csr_matrix(A)
        a = (
            "sp",
            A.shape,
            A.indptr.tobytes(),
            A.indices.tobytes(),
            A.data.view(np.uint64).tobytes(),
        )
    else:
        a = ("dn", A.shape, np.asarray(A, np.float64).view(np.uint64).tobytes())
    rs = None if rows.row_sense is None else np.asarray(rows.row_sense).tobytes()
    return (
        a,
        np.asarray(rows.b_eq, np.float64).view(np.uint64).tobytes(),
        np.asarray(rows.x_l, np.float64).view(np.uint64).tobytes(),
        np.asarray(rows.x_u, np.float64).view(np.uint64).tobytes(),
        rows.n_slack,
        rs,
    )


def test_lp_rows_bulk_matches_per_row_end_to_end(monkeypatch):
    models = [_fast_api_model(s) for s in range(8)]
    for name in _corpus():
        m = from_nl(os.path.join(DATA, name))
        repr_ = pc._model_repr_or_decline(m, pc._NotLinearError)
        if pc._lp_row_coo_bulk(repr_) is not None:
            models.append(m)
    compared = 0
    for m in models:
        repr_ = pc._model_repr_or_decline(m, pc._NotLinearError)
        for force_sparse in (False, True):
            token = pc._FORCE_SPARSE_A.set(force_sparse)
            try:
                fast = pc._lp_rows_from_repr(m, repr_)
                with monkeypatch.context() as mp:
                    mp.setattr(pc, "_lp_row_coo_bulk", lambda r: None)
                    ref = pc._lp_rows_from_repr(m, repr_)
            finally:
                pc._FORCE_SPARSE_A.reset(token)
            if force_sparse:
                assert sp.issparse(fast.A_eq) or fast.A_eq.shape[0] == 0
            assert _rows_bits(fast) == _rows_bits(ref), (m.name, force_sparse)
            compared += 1
    assert compared >= 2 * 20, compared


def _random_csr(rng, m, n, *, zeros=False, dups=False):
    """A random CSR with optional explicit zeros and (non-canonical) duplicates."""
    nnz = int(rng.integers(0, max(1, m * n // 2) + 1))
    r = rng.integers(0, m, nnz) if m else np.zeros(0, dtype=np.int64)
    c = rng.integers(0, n, nnz)
    v = rng.normal(size=nnz)
    if zeros and nnz:
        v[rng.random(nnz) < 0.2] = 0.0
    if not dups:
        key = np.unique(r * n + c, return_index=True)[1]
        r, c, v = r[key], c[key], v[key]
    order = rng.permutation(r.size)
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.add.at(indptr, r + 1, 1)
    indptr = np.cumsum(indptr)
    rows_sorted = np.argsort(r[order], kind="stable")
    idx = order[rows_sorted]
    return sp.csr_matrix((v[idx], c[idx], indptr), shape=(m, n))


def test_std_form_csc_arrays_match_hstack_reference():
    """#2706: the direct ``[A | I]`` CSC build equals the stacked reference bitwise."""
    from discopt.solvers.lp_simplex import _std_form_csc_arrays

    rng = np.random.default_rng(2706)
    compared = direct = unsorted = 0
    for trial in range(300):
        m, n = int(rng.integers(0, 12)), int(rng.integers(1, 12))
        A = _random_csr(rng, m, n, zeros=trial % 3 == 0, dups=trial % 5 == 0)
        if trial % 7 == 0:
            A.has_sorted_indices = False  # force the scipy check either way
        got = _std_form_csc_arrays(A, m, n)
        if m:
            ref = sp.hstack([A, sp.identity(m, format="csc")], format="csc").tocsc()
            ref.sort_indices()
            want = (ref.indptr, ref.indices, ref.data)
        else:
            want = (np.zeros(n + 1), np.zeros(0), np.zeros(0))
        for g, w, dt in zip(got, want, (np.int64, np.int64, np.float64)):
            assert g.dtype == dt
            np.testing.assert_array_equal(g, np.asarray(w, dtype=dt))
            if dt == np.float64:
                assert np.asarray(w, dtype=dt).view(np.int64).tolist() == g.view(np.int64).tolist()
        compared += 1
        direct += int(m > 0 and A.tocsc().has_canonical_format)
        unsorted += int(m > 0 and not A.has_sorted_indices and A.tocsc().has_canonical_format)
    assert compared == 300 and direct > 150 and unsorted > 50, (compared, direct, unsorted)


def test_box_bounds_is_the_pair_list_and_refuses_mutation():
    import copy
    import pickle

    from discopt.solvers._box_bounds import BoxBounds, bounds_arrays

    lo = np.array([0.0, -0.0, -1e20, np.nan, 2.5])
    hi = np.array([1.0, 3.0, 1e20, np.inf, 2.5])
    bb = BoxBounds(lo, hi)
    plain = list(zip(lo.tolist(), hi.tolist()))
    assert isinstance(bb, list) and len(bb) == len(plain)
    for (a, b), (c, d) in zip(bb, plain):
        assert np.array([a, b]).tobytes() == np.array([c, d]).tobytes()
    got = bounds_arrays(bb)
    assert got is not None
    assert got[0].tobytes() == np.array([p[0] for p in plain]).tobytes()
    assert got[1].tobytes() == np.array([p[1] for p in plain]).tobytes()
    assert bounds_arrays(plain) is None
    with pytest.raises(ValueError):
        got[0][0] = 1.0
    for op in (lambda: bb.append((0, 1)), lambda: bb.__setitem__(0, (0, 1)), lambda: bb.pop()):
        with pytest.raises(TypeError):
            op()
    for clone in (copy.deepcopy(bb), pickle.loads(pickle.dumps(bb))):
        assert type(clone) is BoxBounds
        assert clone.lo.tobytes() == bb.lo.tobytes() and clone.hi.tobytes() == bb.hi.tobytes()
        assert np.array(clone).tobytes() == np.array(bb).tobytes()


@pytest.mark.parametrize("seed", range(6))
def test_simplex_solve_lp_box_bounds_bit_identical(seed):
    """The Rust ``solve_lp``, the feasibility gate and the NS certificate give the
    same bits for a :class:`BoxBounds` as for the plain pair list it stands for."""
    from discopt import solver as S
    from discopt.solvers._box_bounds import BoxBounds
    from discopt.solvers.lp_simplex import solve_lp

    rng = np.random.default_rng(seed)
    n, m_ub, m_eq = int(rng.integers(3, 40)), int(rng.integers(1, 20)), int(rng.integers(0, 5))
    A_ub = sp.random(m_ub, n, density=0.4, random_state=seed, format="csr")
    A_eq = sp.random(m_eq, n, density=0.4, random_state=seed + 1, format="csr")
    x0 = rng.uniform(0, 1, n)
    b_ub = A_ub @ x0 + rng.uniform(0, 1, m_ub)
    b_eq = A_eq @ x0
    lo = np.where(rng.random(n) < 0.2, -1e20, 0.0)
    hi = np.where(rng.random(n) < 0.2, 1e20, rng.uniform(1, 3, n))
    c = rng.normal(size=n)
    box, plain = BoxBounds(lo, hi), list(zip(lo.tolist(), hi.tolist()))
    kw = dict(A_ub=A_ub, b_ub=b_ub, A_eq=A_eq if m_eq else None, b_eq=b_eq if m_eq else None)
    r1, r2 = solve_lp(c, bounds=box, **kw), solve_lp(c, bounds=plain, **kw)
    assert r1.status == r2.status
    for f in ("x", "dual_values", "reduced_costs", "rc_absum"):
        a, b = getattr(r1, f), getattr(r2, f)
        assert (a is None) == (b is None)
        if a is not None:
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), f
    assert repr(r1.objective) == repr(r2.objective)
    if r1.x is None:
        return
    feas = [
        S._matrix_solution_feasible(r1.x, A_ub, b_ub, kw["A_eq"], kw["b_eq"], bb)
        for bb in (box, plain)
    ]
    assert feas[0] == feas[1]
    certs = [
        S._native_lp_ns_certificate(
            c, A_ub, b_ub, kw["A_eq"], kw["b_eq"], bb, r1.x, r1.dual_values, 0.0, None
        )
        for bb in (box, plain)
    ]
    assert repr(certs[0]) == repr(certs[1])


def test_simplex_bound_snap_same_for_box_bounds(monkeypatch):
    """The near-bound snap reads the box from the arrays; it must snap exactly as
    from the pair list (both sides, and leave a large violation alone)."""
    import discopt._rust as R
    from discopt.solvers import lp_simplex as LS
    from discopt.solvers._box_bounds import BoxBounds

    lo = np.array([0.0, 1.0, 2.0, -5.0])
    hi = np.array([4.0, 3.0, 2.5, 5.0])
    tol = LS._BOUND_SNAP_TOL
    x_raw = np.array([-0.5 * tol, 3.0 + 0.5 * tol, 2.25, -5.0 - 10.0], dtype=np.float64)

    def fake(c, m, ncols, *a, **k):
        x = np.concatenate([x_raw, np.zeros(ncols - x_raw.size)])
        return "optimal", x, 0.0, 1, None, None, np.zeros(m), None

    monkeypatch.setattr(R, "solve_lp_warm_csc_py", fake)
    A = sp.csr_matrix(np.ones((1, 4)))
    got = [
        LS.solve_lp(np.ones(4), A_ub=A, b_ub=np.array([10.0]), bounds=bb).x
        for bb in (BoxBounds(lo, hi), list(zip(lo.tolist(), hi.tolist())))
    ]
    assert got[0].tobytes() == got[1].tobytes()
    np.testing.assert_array_equal(got[0], [0.0, 3.0, 2.25, -15.0])


def test_flat_metadata_is_integer_matches_var_types():
    """``FlatVariableMetadata.is_integer`` is the per-column type test it replaced."""
    from discopt._relax.nonlinear_bound_tightening import build_flat_variable_metadata
    from discopt.modeling.core import VarType

    models = [from_nl(os.path.join(DATA, f)) for f in _corpus()]
    m = dm.Model("mix")
    m.continuous("a", shape=(3, 2))
    m.integer("b", shape=(4,), lb=0, ub=5)
    m.binary("c")
    m.continuous("d")
    models += [m, dm.Model("empty")]
    checked = 0
    for mod in models:
        md = build_flat_variable_metadata(mod)
        ref = [t in (VarType.INTEGER, VarType.BINARY) for t in md.flat_var_types]
        assert md.is_integer.dtype == bool and md.is_integer.tolist() == ref
        assert not md.is_integer.flags.writeable
        checked += 1
    assert checked == len(models) and any(build_flat_variable_metadata(m).is_integer)


def test_flat_variable_bounds_matches_list_reference():
    """``flat_variable_bounds`` is bitwise the list round-trip it replaced, and fresh."""
    from discopt._relax.model_utils import flat_variable_bounds

    def ref(model):
        lbs, ubs = [], []
        for v in model._variables:
            lbs.extend(np.asarray(v.lb, dtype=np.float64).ravel().tolist())
            ubs.extend(np.asarray(v.ub, dtype=np.float64).ravel().tolist())
        return np.array(lbs, dtype=np.float64), np.array(ubs, dtype=np.float64)

    models = [from_nl(os.path.join(DATA, f)) for f in _corpus()]
    m = dm.Model("mix")
    a = m.continuous("a", shape=(3, 2), lb=-0.0, ub=np.arange(6.0).reshape(3, 2))
    m.integer("b", shape=(4,), lb=-3, ub=5)
    m.binary("c")
    m.continuous("d", lb=None, ub=np.inf)
    models += [m, dm.Model("empty")]
    checked = 0
    for mod in models:
        got, want = flat_variable_bounds(mod), ref(mod)
        for g, w in zip(got, want):
            assert g.dtype == np.float64 and g.shape == w.shape
            assert g.tobytes() == w.tobytes()
            assert g.flags.writeable and g.flags.owndata
        checked += 1
    lb, _ = flat_variable_bounds(m)
    lb[:] = 7.0
    assert np.asarray(a.lb).tobytes() == np.full((3, 2), -0.0).tobytes()
    assert checked == len(models)


def _csr_bits(A):
    return (
        A.shape,
        A.indptr.dtype.str,
        A.indices.dtype.str,
        A.indptr.tolist(),
        A.indices.tolist(),
        A.data.view(np.uint64).tolist(),
        bool(A.has_canonical_format),
    )


def test_canonical_csr_from_coo_matches_scipy():
    """The direct CSR build equals ``csr_matrix((v, (r, c)))`` exactly when taken."""
    rng = np.random.default_rng(27061)
    taken = declined = 0
    for trial in range(400):
        hi = 15 if trial % 2 else 80  # large enough that only a stable sort keeps order
        m, n = int(rng.integers(1, hi)), int(rng.integers(1, hi))
        k = int(rng.integers(1, m * n + 1))
        flat = rng.choice(m * n, size=k, replace=trial % 4 == 0)  # dups on some
        r, c = (flat // n).astype(np.intp), (flat % n).astype(np.intp)
        if trial % 3:  # the extractor layout: rows ascending columns, then a block
            o = np.lexsort((c, r))
            r, c = r[o], c[o]
            if trial % 6 == 1:  # a trailing block of later columns, rows interleaved
                extra_r = rng.permutation(m)[: max(1, m // 2)]
                r = np.concatenate([r, extra_r]).astype(np.intp)
                c = np.concatenate([c, np.full(extra_r.size, n - 1)]).astype(np.intp)
        v = rng.normal(size=r.size)
        v[rng.random(r.size) < 0.1] = 0.0
        v[rng.random(r.size) < 0.05] = -0.0
        got = pc._canonical_csr_from_coo(r, c, v, m, n)
        ref = sp.csr_matrix((v, (r, c)), shape=(m, n))
        if got is None:
            declined += 1
            continue
        assert _csr_bits(got) == _csr_bits(ref), trial
        taken += 1
    assert taken > 100 and declined > 50, (taken, declined)


def test_objective_vector_matches_dict_replay():
    """``_objective_vector_from_repr`` is the dict replay it replaced, bitwise."""
    import discopt._rust as R

    class _Fake:
        def __init__(self, ci, cd, const):
            self.f = ([], [], [], ci, cd, const)

        def objective_quadratic_form(self):
            return self.f

    def ref(ci, cd, n_full):
        c = np.zeros(n_full)
        for j, val in {int(j): float(val) for j, val in zip(ci, cd) if val != 0.0}.items():
            c[j] = val
        return c

    rng = np.random.default_rng(27062)
    cases = [
        ([0, 3, 4], [1.5, -0.0, np.nan], 2.0),
        ([2, 2, 5], [1.0, 3.0, np.inf], -1.0),  # repeated column: last wins
        ([], [], 0.5),
        ([1, 4], [0.0, -2.0], 0.0),
    ]
    for _ in range(40):
        k = int(rng.integers(0, 9))
        cases.append((rng.integers(0, 8, k).tolist(), rng.normal(size=k).tolist(), 1.0))
    for ci, cd, const in cases:
        got, g0 = pc._objective_vector_from_repr(_Fake(ci, cd, const), 8)
        assert got.tobytes() == ref(ci, cd, 8).tobytes() and g0 == const
    assert len(cases) == 44
    # And on real reprs: the corpus and a fast-API model.
    checked = 0
    for f in _corpus():
        m = from_nl(os.path.join(DATA, f))
        rp = R.model_to_repr(m, None)
        try:
            ci, cd, const = pc._linear_form_from_repr(rp, None)
        except pc._NotQuadraticError:
            continue
        n_full = int(rp.n_vars) + 3
        got, _ = pc._objective_vector_from_repr(rp, n_full)
        assert got.tobytes() == ref(ci, cd, n_full).tobytes(), f
        checked += 1
    assert checked > 10


def test_diag_rows_matmul_matches_spgemm():
    """``_diag_rows_matmul`` is ``diags(s) @ M`` bit for bit: order, dropped zeros, flags."""
    from discopt.solver import _diag_rows_matmul

    rng = np.random.default_rng(27063)
    taken = 0
    for trial in range(300):
        m, n = int(rng.integers(1, 30)), int(rng.integers(1, 30))
        M = _random_csr(rng, m, n, zeros=trial % 2 == 0, dups=trial % 5 == 0)
        if trial % 7 == 0 and M.nnz:
            M.data[rng.integers(0, M.nnz)] = np.nan
        if trial % 11 == 0 and M.nnz:
            M.data[rng.integers(0, M.nnz)] = -0.0
        s = rng.choice([-1.0, 1.0, 2.5], size=m)
        got, ref = _diag_rows_matmul(s, M), sp.diags(s) @ M
        assert type(got) is type(ref)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert got.indptr.dtype == ref.indptr.dtype and got.indices.dtype == ref.indices.dtype
        assert got.indptr.tolist() == ref.indptr.tolist(), trial
        assert got.indices.tolist() == ref.indices.tolist(), trial
        assert got.data.view(np.uint64).tolist() == ref.data.view(np.uint64).tolist(), trial
        assert got.has_sorted_indices == ref.has_sorted_indices
        taken += int(trial % 5 != 0)
    assert taken > 200
