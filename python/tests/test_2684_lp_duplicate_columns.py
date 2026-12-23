"""#2684: dominated duplicate columns are solved on one representative.

HiGHS's presolve removes duplicate columns itself (``detectParallelRowsAndCols``), but on
wide LPs with many of them that rule is most of the solve: OR-Library ``sppnw04`` (36 x
87,482) took 10.3 s with HiGHS's presolve and 0.27 s once its exact duplicates were
removed first. ``lp_duplicate_columns`` fixes the dearer copy at its lower bound, solves,
and prices the fixed copies against the dual; one that does not price out goes back in.
The answer is then checked on the full LP by ``solve_lp_std`` as before.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

H = pytest.importorskip("discopt.solvers.lp_milp_highs")
D = pytest.importorskip("discopt.solvers.lp_duplicate_columns")


def _sf(c, A, b, xl, xu):
    return H.StdForm.from_arrays(c, sp.csc_matrix(np.asarray(A, dtype=float)), b, xl, xu)


def test_finds_exact_duplicates_only():
    nxt = np.nextafter(1.0, 2.0)
    A = [
        [1.0, 1.0, 1.0, nxt, 1.0, 0.0, 1.0],
        [2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0],
    ]
    c = [3.0, 1.0, 2.0, 0.5, 0.5, 0.0, 0.0]
    xl = [0.0, 0.0, 0.0, 0.0, -np.inf, 0.0, 0.0]
    xu = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    sf = _sf(c, A, [1.0, 2.0], xl, xu)
    dup, rep = D.duplicate_columns(sf)
    # Columns 0, 1, 2 are one group; 1 is the cheapest. Column 3 differs by one ulp,
    # column 4 has an infinite lower bound, column 5 is empty, 6 is a different column.
    assert sorted(dup.tolist()) == [0, 2]
    assert set(rep.tolist()) == {1}


def test_different_box_is_not_a_duplicate():
    sf = _sf([1.0, 2.0], [[1.0, 1.0]], [1.0], [0.0, 0.0], [1.0, 2.0])
    dup, _ = D.duplicate_columns(sf)
    assert dup.size == 0


def test_tie_keeps_lowest_index():
    sf = _sf([1.0, 1.0, 1.0], [[1.0, 1.0, 1.0]], [1.0], [0.0] * 3, [1.0] * 3)
    dup, rep = D.duplicate_columns(sf)
    assert sorted(dup.tolist()) == [1, 2] and set(rep.tolist()) == {0}


def _solve(sf, monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_LP_DUPLICATE_COLUMNS", flag)
    return H.solve_lp_std(sf, engine="highs")


@pytest.mark.requires_highs
def test_binding_upper_bound_is_priced_back(monkeypatch):
    # x1, x2 are duplicates in [0, 1]; the representative x1 hits its upper bound, so
    # the reduced LP has to use x3 (cost 5 per 2 units of row). Its dual prices x2 at
    # 1.2 - 2.5 < 0: x2 goes back in and the optimum is x1 = 1, x2 = 0.5 (1.6).
    sf = _sf([1.0, 1.2, 5.0], [[1.0, 1.0, 2.0]], [1.5], [0.0] * 3, [1.0] * 3)
    out = _solve(sf, monkeypatch, "1")
    assert out.status == "optimal" and out.gap_certified
    assert out.objective == pytest.approx(1.6, abs=1e-9)
    assert out.stats["lp/dup_cols_priced_back"] == 1.0
    assert out.stats["lp/dup_cols_rounds"] == 2.0


@pytest.mark.requires_highs
def test_reduction_that_makes_lp_infeasible_resolves_full(monkeypatch):
    # x1 + x2 = 2 with both in [0, 1]: fixing x2 at 0 leaves no feasible point.
    sf = _sf([1.0, 2.0], [[1.0, 1.0]], [2.0], [0.0, 0.0], [1.0, 1.0])
    out = _solve(sf, monkeypatch, "1")
    assert out.status == "optimal" and out.gap_certified
    assert out.objective == pytest.approx(3.0, abs=1e-9)
    assert out.stats["lp/dup_cols_full_resolve"] == 1.0


@pytest.mark.requires_highs
def test_nonzero_lower_bound_is_shifted(monkeypatch):
    # The dearer copy x2 sits at its lower bound 0.25; the row's right-hand side moves.
    sf = _sf([1.0, 3.0, 0.0], [[1.0, 1.0, 1.0]], [1.0], [0.25, 0.25, 0.0], [5.0, 5.0, 5.0])
    on = _solve(sf, monkeypatch, "1")
    off = _solve(sf, monkeypatch, "0")
    assert on.status == off.status == "optimal" and on.gap_certified
    assert on.objective == pytest.approx(off.objective, abs=1e-12)
    assert on.objective == pytest.approx(0.25 + 0.75, abs=1e-12)
    assert on.x[1] == 0.25
    assert on.stats["lp/dup_cols_fixed"] == 1.0


def _set_partitioning(rng, m, n_supports, copies):
    """A random set-partitioning LP relaxation with ``copies`` priced copies of each
    support (the shape of the OR-Library ``spp*`` instances), plus a feasible cover."""
    cols = [rng.choice(m, size=rng.integers(2, 6), replace=False) for _ in range(n_supports)]
    cols += [np.array([i]) for i in range(m)]  # singleton columns keep it feasible
    rows, idx, cost = [], [], []
    j = 0
    for k, s in enumerate(cols):
        reps = copies if k < n_supports else 1
        for _ in range(reps):
            rows.append(s)
            idx.append(np.full(s.size, j))
            cost.append(float(rng.integers(1, 100)) * s.size + (1e3 if k >= n_supports else 0))
            j += 1
    r, cc = np.concatenate(rows), np.concatenate(idx)
    A = sp.csc_matrix((np.ones(r.size), (r, cc)), shape=(m, j))
    return H.StdForm.from_arrays(np.array(cost), A, np.ones(m), np.zeros(j), np.ones(j))


@pytest.mark.requires_highs
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_set_partitioning_matches_unreduced_solve(monkeypatch, seed):
    sf = _set_partitioning(np.random.default_rng(seed), m=12, n_supports=300, copies=4)
    on = _solve(sf, monkeypatch, "1")
    off = _solve(sf, monkeypatch, "0")
    assert on.status == off.status == "optimal"
    assert on.gap_certified and off.gap_certified
    assert on.objective == pytest.approx(off.objective, rel=1e-9, abs=1e-9)
    assert on.stats["lp/dup_cols_found"] > 0
    assert "lp/dup_cols_found" not in off.stats
    # The lifted dual is a dual of the full LP: every column prices out.
    d = sf.c - sf.A.T @ on.row_dual
    at_lo = on.x <= sf.xl + 1e-9
    assert np.all(d[at_lo] >= -1e-7)


@pytest.mark.requires_highs
def test_presolve_false_skips_the_reduction(monkeypatch):
    """The reduction belongs to the HiGHS LP route (it works around HiGHS's own
    presolve rule), the opt-in since #2868."""
    import discopt.modeling as dm

    monkeypatch.delenv("DISCOPT_LP_DUPLICATE_COLUMNS", raising=False)
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
    sf = _set_partitioning(np.random.default_rng(3), m=8, n_supports=50, copies=3)
    m = dm.Model("spp")
    x = m.continuous("x", shape=(sf.n,), lb=np.zeros(sf.n), ub=np.ones(sf.n))
    m.add_linear_constraints(sp.csr_matrix(sf.A), x, "==", sf.b, name="cover")
    m.add_linear_objective(sf.c, x)
    on = m.solve()
    off = m.solve(presolve=False)
    assert on.status == off.status == "optimal"
    assert on.objective == pytest.approx(off.objective, rel=1e-9)
    assert on.solver_stats.get("lp/dup_cols_fixed", 0) > 0
    assert "lp/dup_cols_found" not in off.solver_stats


# ── LP extraction straight from the fast-API blocks ─────────────────────────────
#
# A model built only from ``add_linear_constraints`` + ``add_linear_objective`` used to
# be read back through the Rust arena one Python dict per row: 35 s and +1.9 GB on the
# 145 x 1,053,137 ``sppus01`` LP. ``_extract_lp_data_builder_blocks`` reads the blocks'
# CSR arrays instead and must return exactly what the arena walk returns.


def _bits(a):
    a = np.asarray(a.toarray() if sp.issparse(a) else a)
    return a.view(np.uint64) if a.dtype == np.float64 else a


def _random_block_model(rng, trial):
    import discopt.modeling as dm
    from discopt.modeling.core import VarBlock

    m = dm.Model("blocks")
    x = m.continuous("x", shape=(7,), lb=-rng.uniform(0, 2, 7), ub=rng.uniform(1, 3, 7))
    y = m.continuous("y", shape=(3,), lb=0, ub=5)
    z = m.continuous("z", lb=-1, ub=1)
    for _ in range(int(rng.integers(1, 4))):
        nr = int(rng.integers(1, 5))
        target = [x, VarBlock([x, y]), VarBlock([y, z]), z][int(rng.integers(0, 4))]
        A = sp.random(nr, target.size, density=0.6, random_state=int(rng.integers(1e9)))
        A = sp.csr_matrix(A)
        A.data = np.round(A.data * 10 - 5, 3)
        if trial % 3 == 0:
            A.data[0] = 0.0  # a stored zero
        sense = ["<=", "==", ">="][int(rng.integers(0, 3))]
        m.add_linear_constraints(A, target, sense, rng.uniform(-1, 1, nr))
    c = np.round(rng.uniform(-3, 3, 7), 2)
    c[0] = 0.0
    m.add_linear_objective(
        c, x, constant=float(rng.uniform(-2, 2)), sense=["minimize", "maximize"][trial % 2]
    )
    return m


def test_block_extraction_matches_arena_walk_bit_for_bit():
    from discopt._relax import problem_classifier as P

    rng = np.random.default_rng(2684)
    checks = 0
    for trial in range(30):
        m = _random_block_model(rng, trial)
        before = [
            (A.data.copy(), A.indices.copy(), A.indptr.copy()) for A, *_ in m._builder_linear_blocks
        ]
        for for_qp in (False, True):
            for force_sparse in (False, True):
                tok = P._FORCE_SPARSE_A.set(force_sparse)
                try:
                    a = P._extract_lp_data_builder_blocks(m, for_qp=for_qp)
                    b = P._extract_lp_data_from_repr(m, for_qp=for_qp)
                finally:
                    P._FORCE_SPARSE_A.reset(tok)
                assert a is not None
                assert type(a.A_eq) is type(b.A_eq)
                for f in ("c", "b_eq", "x_l", "x_u", "row_sense", "A_eq"):
                    assert np.array_equal(_bits(getattr(a, f)), _bits(getattr(b, f))), f
                assert a.obj_const == b.obj_const
                checks += 1
        # The rung reads the model's own block records; it must not change them.
        for (d0, i0, p0), (A, *_) in zip(before, m._builder_linear_blocks):
            assert np.array_equal(d0, A.data) and np.array_equal(i0, A.indices)
            assert np.array_equal(p0, A.indptr)
    assert checks == 120


def test_block_extraction_declines_outside_its_class():
    import discopt.modeling as dm
    from discopt._relax import problem_classifier as P

    A = sp.csr_matrix(np.array([[1.0, 2.0]]))
    # An expression constraint alongside the blocks.
    m = dm.Model("mixed")
    x = m.continuous("x", shape=(2,), lb=0, ub=1)
    m.add_linear_constraints(A, x, "<=", [1.0])
    m.subject_to(x[0] >= 0.25)
    m.add_linear_objective([1.0, 1.0], x)
    assert P._extract_lp_data_builder_blocks(m) is None
    # An expression objective.
    m = dm.Model("exprobj")
    x = m.continuous("x", shape=(2,), lb=0, ub=1)
    m.add_linear_constraints(A, x, "<=", [1.0])
    m.minimize(x[0] + x[1])
    assert P._extract_lp_data_builder_blocks(m) is None
    # A builder quadratic objective.
    m = dm.Model("quadobj")
    x = m.continuous("x", shape=(2,), lb=0, ub=1)
    m.add_linear_constraints(A, x, "<=", [1.0])
    m.add_quadratic_objective(sp.identity(2), [1.0, 1.0], x)
    assert P._extract_lp_data_builder_blocks(m) is None
