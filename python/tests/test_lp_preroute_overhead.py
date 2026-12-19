"""Pre-route passes must not build one expression per scalar column on a model that
cannot use it.

``bigm_hull._flat_columns`` built a ``Variable.__getitem__`` expression for every flat
column, and both pre-router passes (#2588 hull cuts, #2591 shared service) call it on
every solve. On a 97,500-column LP that was ~0.7 s of the solve before HiGHS ran, and
about half of the fixed cost of a small LP. The columns are now a lazy sequence that
builds an expression only when a pass indexes it, and ``find_blocks`` leaves before
indexing anything when the model has no binary column.

``_format_bad_bound_entries`` looped over every scalar in Python to find the few with
large bounds; it now finds them with one vectorized test. Both changes are bound-neutral:
the tests pin the outputs to the eager semantics.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import bigm_hull
from discopt.solver import _format_bad_bound_entries


def _mixed_model():
    m = dm.Model("mixed")
    s = m.continuous("s", lb=-2.0, ub=5.0)
    x = m.continuous("x", shape=(2, 3), lb=np.arange(6).reshape(2, 3) - 1.0, ub=10.0)
    y = m.binary("y", shape=(4,))
    z = m.integer("z", shape=(3,), lb=-1, ub=3)
    w = m.integer("w", shape=(2,), lb=0, ub=1)
    m.minimize(s + dm.sum(x) + dm.sum(y) + dm.sum(z) + dm.sum(w))
    return m, [s, x, y, z, w]


def _eager_reference(variables):
    cols, isint, lb, ub = [], [], [], []
    for v in variables:
        lbv = np.broadcast_to(np.asarray(v.lb, dtype=float), v.shape).ravel()
        ubv = np.broadcast_to(np.asarray(v.ub, dtype=float), v.shape).ravel()
        for j in range(int(v.size)):
            cols.append((v, None if v.shape == () else np.unravel_index(j, v.shape)))
            isint.append(v.var_type in (dm.VarType.BINARY, dm.VarType.INTEGER))
            lb.append(lbv[j])
            ub.append(ubv[j])
    isint = np.array(isint)
    lb, ub = np.array(lb), np.array(ub)
    return cols, isint, isint & (lb >= 0) & (ub <= 1), lb, ub


def test_flat_columns_match_eager_semantics():
    m, variables = _mixed_model()
    cols, isint, isbin, lb, ub = bigm_hull._flat_columns(m)
    ref_cols, ref_isint, ref_isbin, ref_lb, ref_ub = _eager_reference(variables)
    assert len(cols) == len(ref_cols) == 1 + 6 + 4 + 3 + 2
    np.testing.assert_array_equal(isint, ref_isint)
    np.testing.assert_array_equal(isbin, ref_isbin)
    np.testing.assert_array_equal(lb, ref_lb)
    np.testing.assert_array_equal(ub, ref_ub)
    checked = 0
    for k, (v, idx) in enumerate(ref_cols):
        got = cols[k]
        if idx is None:
            assert got is v
        else:
            assert got.base is v and tuple(got.index) == tuple(idx)
        assert cols[k] is got  # cached: the same object on a second lookup
        checked += 1
    assert checked == len(ref_cols)
    assert cols[-1] is cols[len(cols) - 1]
    assert cols[1:3] == [cols[1], cols[2]]
    with pytest.raises(IndexError):
        cols[len(cols)]


def test_find_blocks_on_pure_lp_builds_no_column_expression():
    m = dm.Model("lp")
    x = m.continuous("x", shape=(200,), lb=0.0, ub=1e4)
    m.subject_to(dm.sum(x) >= 1.0)
    m.minimize(dm.sum(x))
    blocks, _rows, (cols, _lb, _ub), rep = bigm_hull.find_blocks(m)
    assert blocks == []
    assert rep.skipped["no_binary"] == 1
    assert len(cols) == 200
    assert cols._cache == {}


def test_empty_model_flat_columns():
    m = dm.Model("empty")
    cols, isint, isbin, lb, ub = bigm_hull._flat_columns(m)
    assert len(cols) == 0 and isint.size == isbin.size == lb.size == ub.size == 0


def test_bad_bound_entries_match_per_scalar_rule():
    m = dm.Model("bounds")
    a = m.continuous("a", shape=(5,), lb=[-1.0, -2e15, 0.0, -np.inf, 3.0], ub=[1, 1, 3e15, 2, 4])
    b = m.continuous("b", lb=-5.0, ub=5.0)
    c = m.continuous("c", shape=(2, 2))  # default box on every side
    m.minimize(dm.sum(a) + b + dm.sum(c))
    flat_lb = np.concatenate([np.ravel(v.lb) * np.ones(v.size) for v in (a, b, c)])
    flat_ub = np.concatenate([np.ravel(v.ub) * np.ones(v.size) for v in (a, b, c)])
    flat_ub[6] = np.nan  # a non-finite side must still be reported (c[0])
    got = _format_bad_bound_entries(m, flat_lb, flat_ub)
    names = [e.split(" ")[0] for e in got]
    assert names == ["a[1]", "a[2]", "a[3]", "c[0]", "c[1]", "c[2]", "c[3]"], got
