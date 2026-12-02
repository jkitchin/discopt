"""#2387: the LP/NLP-BB lazy-cut hot path works on a row's nonzeros.

On squfl030-150persp one solve tested 354,000 stored OA rows for violation and
appended 258,000. Each test scattered the row into a master-width vector first, and
each append re-ran ``flatnonzero`` over the dense gradient and copied the support
point once per row. The sparse versions must give the *same* answers, since the
change is bound-neutral (measured there: objective, bound and node count identical
before and after):

* ``_sparse_row_exceeds`` decides ``np.dot(dense_row, x) > threshold`` exactly,
  falling back to the dense dot inside the round-off margin or on a non-finite ``x``;
* ``_round_single_integer_entries`` is ``_round_single_integer_cut`` on ``(cols, vals)``;
* the OA report's per-cut ``nonzeros`` are ``flatnonzero(cut.coeffs)``;
* a frozen support point is shared by the cut records, and nothing else is.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import scipy.sparse as sp
from discopt._relax.cutting_planes import generate_oa_cuts_from_evaluator_report
from discopt._tape_nlp_evaluator import cached_tape_evaluator
from discopt.solvers import oa
from discopt.solvers.oa import (
    MIPNLPCutRecord,
    _frozen_point,
    _round_single_integer_cut,
    _round_single_integer_entries,
    _sparse_row_exceeds,
)


def _dense_exceeds(cols, vals, x, threshold, n):
    row = np.zeros(n)
    row[cols] = vals
    return bool(float(np.dot(row, x)) > threshold)


def test_sparse_violation_test_matches_the_dense_one():
    rng = np.random.default_rng(2387)
    n = 400
    compared = 0
    for _ in range(300):
        k = int(rng.integers(1, 30))
        cols = np.sort(rng.choice(n, size=k, replace=False)).astype(np.intp)
        vals = rng.normal(size=k) * 10.0 ** rng.uniform(-6, 6, size=k)
        x = rng.normal(size=n) * 10.0 ** rng.uniform(-3, 3, size=n)
        dense = float(np.dot(np.bincount(cols, vals, minlength=n), x))
        # Thresholds at the dense value itself and a few ulps either side: the cases
        # where summation order could flip a naive sparse comparison.
        for thr in (
            dense,
            np.nextafter(dense, np.inf),
            np.nextafter(dense, -np.inf),
            dense + 1e-3 * abs(dense),
            dense - 1e-3 * abs(dense),
        ):
            got = _sparse_row_exceeds(cols, vals, x, thr, n, x_finite=True)
            assert got == _dense_exceeds(cols, vals, x, thr, n)
            compared += 1
    assert compared == 1500


def test_sparse_violation_test_retests_dense_near_the_threshold():
    oa._SPARSE_ROW_DENSE_RETESTS[0] = 0
    cols = np.array([0, 1], dtype=np.intp)
    vals = np.array([1.0, 1.0])
    x = np.array([0.1, 0.2, 5.0])
    thr = float(np.dot(np.array([1.0, 1.0, 0.0]), x))
    assert _sparse_row_exceeds(cols, vals, x, thr, 3, x_finite=True) is False
    assert oa._SPARSE_ROW_DENSE_RETESTS[0] == 1
    # Far from the threshold the sparse sum decides alone.
    assert _sparse_row_exceeds(cols, vals, x, thr - 1.0, 3, x_finite=True) is True
    assert oa._SPARSE_ROW_DENSE_RETESTS[0] == 1


def test_non_finite_point_takes_the_dense_test():
    # The dense dot sees 0 * inf = NaN in a column the row does not touch, and NaN
    # compares False. The sparse sum never reads that column, so it must defer.
    cols = np.array([0], dtype=np.intp)
    vals = np.array([1.0])
    x = np.array([5.0, np.inf])
    assert _dense_exceeds(cols, vals, x, 0.0, 2) is False
    assert _sparse_row_exceeds(cols, vals, x, 0.0, 2, x_finite=False) is False
    empty = np.array([], dtype=np.intp)
    assert _sparse_row_exceeds(empty, np.array([]), x, -1.0, 2, x_finite=False) is False
    assert _sparse_row_exceeds(empty, np.array([]), np.zeros(2), -1.0, 2, x_finite=True) is True


def test_sparse_rounding_matches_the_dense_rounding():
    integ = np.array([True, False, True])
    cases = [
        (np.array([-0.5, 0.0, 0.0]), -0.5000002),  # x0 >= 1.0000004 -> x0 >= 2
        (np.array([2.0, 0.0, 0.0]), 5.4),  # x0 <= 2
        (np.array([1.0, 0.0, 0.0]), 2.0 - 1e-12),  # stays at the integer
        (np.array([0.0, 1.0, 0.0]), 2.5),  # continuous column: untouched
        (np.array([1.0, 0.0, 1.0]), 2.5),  # two columns: untouched
        (np.array([0.0, 0.0, -3.0]), 7.0),  # x2 >= ceil(-7/3)
        (np.array([0.0, 0.0, 1e-300]), 1e300),  # too large to round
    ]
    for row, rhs in cases:
        d_row, d_rhs = _round_single_integer_cut(row, rhs, integ)
        nz = np.flatnonzero(row)
        cols, vals, s_rhs = _round_single_integer_entries(nz, row[nz], rhs, integ)
        scattered = np.zeros_like(row)
        scattered[cols] = vals
        np.testing.assert_array_equal(scattered, d_row)
        assert s_rhs == d_rhs
        assert (cols is nz) == (d_row is row)


def _model():
    m = dm.Model()
    x = m.continuous("x", shape=(6,), lb=-2, ub=3)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= 4)
    m.subject_to(x[4] ** 2 + x[4] * x[5] + x[5] ** 2 + x[0] <= 3)
    m.subject_to(x[1] + 2 * x[5] >= -1)
    m.subject_to(x[2] * 0.0 + x[3] ** 2 <= 1)  # an explicit-zero coefficient
    m.minimize(x.sum())
    return m


def test_report_nonzeros_are_flatnonzero_of_the_cut():
    ev = cached_tape_evaluator(_model())
    rng = np.random.default_rng(7)
    checked = 0
    for x in [np.zeros(6), *rng.uniform(-2, 3, size=(5, 6))]:
        rep = generate_oa_cuts_from_evaluator_report(ev, x)
        assert len(rep.nonzeros) == len(rep.cuts) > 0
        for cut, nz in zip(rep.cuts, rep.nonzeros):
            np.testing.assert_array_equal(nz, np.flatnonzero(cut.coeffs))
            checked += 1
    assert checked >= 24


class _StoredZeros:
    """A CSR Jacobian with stored ``0.0`` and ``-0.0`` entries and duplicates."""

    sparse_jacobian_is_exact = True
    n_constraints = 1

    def evaluate_constraints(self, x):
        return np.array([0.0])

    def evaluate_sparse_jacobian(self, x):
        rows = np.array([0, 0, 0, 0, 0])
        cols = np.array([3, 0, 1, 3, 2])
        data = np.array([1.0, 0.0, -0.0, 2.0, 4.0])
        return sp.coo_matrix((data, (rows, cols)), shape=(1, 5))

    def evaluate_jacobian(self, x):
        return self.evaluate_sparse_jacobian(x).toarray()


def test_report_nonzeros_drop_stored_zeros():
    rep = generate_oa_cuts_from_evaluator_report(_StoredZeros(), np.zeros(5))
    (cut,) = rep.cuts
    np.testing.assert_array_equal(cut.coeffs, [0.0, 0.0, 4.0, 3.0, 0.0])
    np.testing.assert_array_equal(rep.nonzeros[0], [2, 3])


def test_dense_evaluator_reports_no_nonzeros():
    class Dense:
        n_constraints = 1

        def evaluate_constraints(self, x):
            return np.array([0.0])

        def evaluate_jacobian(self, x):
            return np.array([[1.0, 0.0]])

    rep = generate_oa_cuts_from_evaluator_report(Dense(), np.zeros(2))
    assert len(rep.cuts) == 1 and rep.nonzeros == ()
    assert oa._report_nonzeros(rep) == (None,)


def test_frozen_point_is_shared_and_other_points_are_copied():
    row = np.array([0.0, 3.0])
    frozen = _frozen_point([1.0, 2.0])
    assert frozen.flags.owndata and not frozen.flags.writeable
    rec = MIPNLPCutRecord.from_row("t", row, 1.0, global_valid=True, supporting_point=frozen)
    assert rec.point is frozen

    writable = np.array([1.0, 2.0])
    rec = MIPNLPCutRecord.from_row("t", row, 1.0, global_valid=True, supporting_point=writable)
    assert rec.point is not writable
    writable[0] = 99.0
    assert rec.point[0] == 1.0

    # A read-only VIEW of a writable array can still change through its base.
    base = np.array([1.0, 2.0])
    view = base[:]
    view.setflags(write=False)
    rec = MIPNLPCutRecord.from_row("t", row, 1.0, global_valid=True, supporting_point=view)
    assert rec.point is not view
    base[0] = 99.0
    assert rec.point[0] == 1.0
