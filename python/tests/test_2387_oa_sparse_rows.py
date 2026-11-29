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
