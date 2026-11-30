"""#2387: OA cuts read Jacobian rows sparsely, and a one-row call costs one row.

On squfl030-100persp (6100 rows x 6400 columns) every OA support point built the
dense ``(m, n)`` Jacobian (312 MB) and then looped over all ``m`` rows to keep one:
29 s of an 86 s solve. The rows are now read from the evaluator's CSR Jacobian and
``rows=`` restricts the loop. Both must be exact: same cuts, same skips for the
rows considered.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
from discopt._relax.cutting_planes import (
    generate_oa_cuts_from_evaluator_report,
    jacobian_row_reader,
)
from discopt._tape_nlp_evaluator import cached_tape_evaluator


def _model():
    m = dm.Model()
    x = m.continuous("x", shape=(6,), lb=-2, ub=3)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= 4)
    m.subject_to(dm.exp(x[2]) + x[0] * x[3] <= 5)  # nonconvex: masked out below
    m.subject_to(x[4] ** 2 + x[4] * x[5] + x[5] ** 2 + x[0] <= 3)
    m.subject_to(x[1] + 2 * x[5] >= -1)
    m.minimize(x.sum())
    return m


def test_rows_match_the_dense_jacobian():
    ev = cached_tape_evaluator(_model())
    rng = np.random.default_rng(2387)
    for _ in range(5):
        x = rng.uniform(-2, 3, size=6)
        dense = np.asarray(ev.evaluate_jacobian(x))
        row = jacobian_row_reader(ev, x)
        for k in range(dense.shape[0]):
            np.testing.assert_array_equal(row(k), dense[k])


class _DenseOnly:
    """An evaluator without a sparse Jacobian: the reader falls back to dense."""

    def __init__(self, ev):
        self._ev = ev

    def evaluate_jacobian(self, x):
        return self._ev.evaluate_jacobian(x)


def test_reader_falls_back_without_a_sparse_jacobian():
    ev = cached_tape_evaluator(_model())
    x = np.linspace(-1, 2, 6)
    row = jacobian_row_reader(_DenseOnly(ev), x)
    np.testing.assert_array_equal(row(2), np.asarray(ev.evaluate_jacobian(x))[2])


def test_rows_restriction_is_the_full_report_filtered():
    ev = cached_tape_evaluator(_model())
    senses = ["<=", "<=", "<=", ">="]
    mask = [True, False, True, True]
    x = np.array([0.5, -1.0, 1.0, 2.0, 0.3, -0.7])
    full = generate_oa_cuts_from_evaluator_report(ev, x, constraint_senses=senses, convex_mask=mask)
    for rows in [(0,), (1,), (2,), (0, 2, 3), ()]:
        part = generate_oa_cuts_from_evaluator_report(
            ev, x, constraint_senses=senses, convex_mask=mask, rows=rows
        )
        want = [(k, c) for k, c in zip(full.rows, full.cuts, strict=True) if k in rows]
        assert part.rows == tuple(k for k, _ in want)
        for got, (_, ref) in zip(part.cuts, want, strict=True):
            np.testing.assert_array_equal(got.coeffs, ref.coeffs)
            assert got.rhs == ref.rhs and got.sense == ref.sense
        assert [s.constraint_index for s in part.skipped] == [
            s.constraint_index for s in full.skipped if s.constraint_index in rows
        ]


class _SparseNotDeclaredExact(_DenseOnly):
    """Has a sparse Jacobian but does not declare it equal to the dense one."""

    def evaluate_sparse_jacobian(self, x):
        raise AssertionError("must not be read without sparse_jacobian_is_exact")


def test_reader_needs_the_exactness_declaration():
    ev = cached_tape_evaluator(_model())
    assert ev.sparse_jacobian_is_exact is True
    x = np.linspace(-1, 2, 6)
    row = jacobian_row_reader(_SparseNotDeclaredExact(ev), x)
    np.testing.assert_array_equal(row(0), np.asarray(ev.evaluate_jacobian(x))[0])


# --- stored cut rows and provenance are sparse (#2387) -------------------------
#
# Every OA cut used to be stored as a full-width row in ``oa_A_rows`` and again as
# two full-width tuples of Python floats in its provenance record. On
# squfl030-100persp (6400 columns, ~7400 support cuts of 3-4 nonzeros) that is
# ~95 M float objects. Both now keep the nonzeros only; the dense views and the
# dedup semantics are unchanged.

from discopt.solvers.oa import (  # noqa: E402
    MIPNLPCutProvenance,
    MIPNLPCutRecord,
    _append_master_cut,
    _SparseRow,
)


def test_record_stores_nonzeros_and_keeps_the_dense_views():
    coeffs = np.zeros(1000)
    coeffs[[3, 17, 999]] = [1.5, -2.0, 0.25]
    point = np.linspace(0.0, 1.0, 1000)
    rec = MIPNLPCutRecord.from_row("oa", coeffs, 4.0, global_valid=True, supporting_point=point)
    assert rec.coef_idx.tolist() == [3, 17, 999]
    assert rec.coef_val.tolist() == [1.5, -2.0, 0.25]
    assert rec.width == 1000
    assert isinstance(rec.point, np.ndarray)
    assert rec.coefficients == tuple(float(v) for v in coeffs)
    assert rec.supporting_point == tuple(float(v) for v in point)
    assert rec.violation == max(0.0, float(np.dot(coeffs, point)) - 4.0)
    np.testing.assert_array_equal(rec.row().toarray(), coeffs)


def test_dedup_key_equality_matches_the_dense_key():
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(40):
        r = np.zeros(12)
        r[rng.choice(12, size=3, replace=False)] = rng.integers(-2, 3, size=3)
        rows.append(r)
    rows.append(np.zeros(12))
    neg_zero = np.zeros(12)
    neg_zero[4] = -0.0
    rows.append(neg_zero)  # -0.0 is a zero in the dense tuple key too
    rows.append(np.zeros(13))  # same nonzeros, different width
    for a in rows:
        for b in rows:
            for ra, rb in [(1.0, 1.0), (1.0, 2.0)]:
                dense_eq = (tuple(map(float, a)), ra) == (tuple(map(float, b)), rb)
                ka = MIPNLPCutRecord.from_row("oa", a, ra, global_valid=True).dedup_key
                kb = MIPNLPCutRecord.from_row("oa", b, rb, global_valid=True).dedup_key
                assert (ka == kb) == dense_eq


def test_appended_master_cut_is_stored_sparse_with_the_dense_values():
    A, b = [], []
    prov = MIPNLPCutProvenance()
    coeffs = np.zeros(50)
    coeffs[[1, 40]] = [2.0, -1.0]
    _append_master_cut(A, b, coeffs, 3.0, cut_provenance=prov, source="oa", global_valid=True)
    assert isinstance(A[0], _SparseRow)
    assert len(A[0]) == 50
    np.testing.assert_array_equal(np.asarray(A[0]), coeffs)
    assert prov.records[-1].coefficients == tuple(map(float, coeffs))


def test_row_transforming_wrappers_read_their_own_rows():
    """#2387 review: the row-equilibrating and row-subset wrappers forward unknown
    attributes, so the sparse Jacobian (and ``sparse_jacobian_is_exact``) came from
    the inner evaluator: unscaled rows, in the full row space. Each must give the
    rows of its own ``evaluate_jacobian``."""
    from discopt._relax.primal_heuristics import _RowSubsetEvaluator
    from discopt.solvers.oa import _RowEquilibratedEvaluator

    ev = cached_tape_evaluator(_model())
    x = np.linspace(-1, 2, 6)
    lb, ub = ev.variable_bounds
    scaled = _RowEquilibratedEvaluator(ev, np.array([2.0, 3.0, 5.0, 7.0]))
    subset = _RowSubsetEvaluator(ev, np.array([1, 3]), lb, ub)
    checked = 0
    for wrapped in (scaled, subset):
        dense = np.asarray(wrapped.evaluate_jacobian(x), dtype=np.float64)
        row = jacobian_row_reader(wrapped, x)
        for k in range(dense.shape[0]):
            np.testing.assert_array_equal(row(k), dense[k])
            checked += 1
    assert checked == 6
