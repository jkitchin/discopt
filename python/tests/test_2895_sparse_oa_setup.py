"""#2895 W5: OA set-up reads affine rows by their nonzeros.

``_decompose_model`` scattered every affine row into an ``n``-long vector and scanned
it back, O(rows * columns): 45 s of set-up on a 107,209 x 106,711 model
(``watercontamination0202``). These tests pin that no full-width row is built, and
that the rows are bit-identical to the dense ones.
"""

from __future__ import annotations

import discopt._relax.convexity.rules as rules
import discopt._relax.cutting_planes as cutting_planes
import discopt._relax.tangent_rounding as tangent_rounding
import discopt.modeling as dm
import discopt.solvers.oa as oa
import numpy as np
import pytest
from discopt._relax.gdp_reformulate import _extract_body_coeffs
from discopt._tape_nlp_evaluator import make_evaluator

pytestmark = pytest.mark.smoke


def _model():
    m = dm.Model("w5")
    x = m.continuous("x", shape=(6,), lb=-3, ub=5)
    y = m.binary("y", shape=(2,))
    # Unsorted columns, a repeated column, a cancelled column and an offset.
    m.subject_to(3 * x[4] - 2 * x[1] + x[4] + 1.5 <= 7)
    m.subject_to(x[5] - x[0] - x[5] >= -4)
    m.subject_to(0.1 * x[2] + 0.2 * x[2] + 0.3 * y[1] == 0.25)
    m.subject_to(dm.sum(x) <= 11)  # declined by the scalar extractor
    m.subject_to(x[0] ** 2 + x[3] ** 2 <= 9 * y[0])
    m.minimize(x[0] ** 2 + x[1] + y[0])
    return m


def test_from_terms_is_the_dense_round_trip():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(50):
        n = int(rng.integers(1, 40))
        cols = rng.permutation(n)[: int(rng.integers(0, n + 1))]
        terms = {int(c): float(v) for c, v in zip(cols, rng.normal(size=cols.size))}
        for c in cols[::3]:
            terms[int(c)] = -0.0 if c % 2 else 0.0
        dense = np.zeros(n)
        for c, v in terms.items():
            dense[c] = v
        want, got = oa._SparseRow.from_dense(dense), oa._SparseRow.from_terms(terms, n)
        assert got.n == want.n == n
        assert got.idx.dtype == want.idx.dtype
        np.testing.assert_array_equal(got.idx, want.idx)
        assert got.val.tobytes() == want.val.tobytes()
        checked += want.idx.size
    assert checked > 0


def test_decompose_builds_no_full_width_row(monkeypatch):
    m = _model()
    dense = [
        c if c is None else (oa._SparseRow.from_dense(c[0]), c[1])
        for c in (_extract_body_coeffs(con.body, m, 8) for con in m._constraints)
    ]

    def refuse(*_a, **_k):
        raise AssertionError("a full-width row was built")

    monkeypatch.setattr(oa._SparseRow, "from_dense", refuse)
    monkeypatch.setattr(cutting_planes, "jacobian_row_reader", refuse)
    d = oa._decompose_model(m)
    assert d.nonlinear_indices == [4]
    assert len(d.linear_A_rows) == 4
    for k in range(3):
        row, off = dense[k]
        np.testing.assert_array_equal(d.linear_A_rows[k].idx, row.idx)
        assert d.linear_A_rows[k].val.tobytes() == row.val.tobytes()
        assert d.linear_b_rows[k] == -off
    np.testing.assert_array_equal(d.linear_A_rows[3].toarray(), [1, 1, 1, 1, 1, 1, 0, 0])


def test_exact_affine_rows_match_the_dense_reader():
    ev = make_evaluator(_model())
    assert ev.sparse_jacobian_is_exact is True

    class Dense:
        sparse_jacobian_is_exact = False

        def __getattr__(self, name):
            return getattr(ev, name)

    sparse = tangent_rounding.exact_affine_rows(ev)
    dense = tangent_rounding.exact_affine_rows(Dense())
    assert sorted(sparse) == sorted(dense) == [0, 1, 2, 3]
    for r, (cols, vals, const) in dense.items():
        np.testing.assert_array_equal(sparse[r][0], cols)
        assert sparse[r][1].tobytes() == vals.tobytes()
        assert sparse[r][2] == const


def test_affine_rows_skip_the_curvature_walk(monkeypatch):
    m = _model()
    seen = []
    real = rules.classify_constraint

    def spy(c, *a, **k):
        seen.append(c)
        return real(c, *a, **k)

    monkeypatch.setattr(rules, "classify_constraint", spy)
    fast = rules.classify_oa_cut_convexity(m)
    assert seen == [m._constraints[4]]
    monkeypatch.setattr(tangent_rounding, "is_affine_expression", lambda e: False)
    seen.clear()
    assert rules.classify_oa_cut_convexity(m) == fast
    assert len(seen) == len(m._constraints)
