"""``np.append`` of an int32 array and a Python int warns on numpy 2.6.

numpy 2.6 deprecates converting the Python scalar to an array *before* choosing the
result dtype: today the result is int64, and it will become int32 (which would overflow
past 2**31 columns). Two call sites appended a Python int to int32 data: the separable
epigraph's pooled tangent row (``A.indices``, CSR int32) and the MILP relaxation's
integrality flags when an objective-tangent column is added. Both now build the row with
an explicit int64 dtype: the dtype they had, with no warning. Bound-neutral.
"""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import discopt.modeling as dm
import numpy as np
from discopt import Model
from discopt._relax.milp_relaxation import _append_tangents
from discopt._relax.separable_epigraph import separable_epigraph_for


def _sum_model():
    m = Model("sums")
    x = m.continuous("x", shape=(3,), lb=0.5, ub=3.0)
    m.minimize((x[0] - 1) ** 2 + dm.exp(-x[1]) - 2 * dm.log(x[2]))
    return m


def test_pool_rows_do_not_warn_and_keep_int64_columns():
    m = _sum_model()
    lb = np.concatenate([np.ravel(v.lb) for v in m._variables]).astype(float)
    ub = np.concatenate([np.ravel(v.ub) for v in m._variables]).astype(float)
    block = separable_epigraph_for(m, [], lb, ub)
    assert block is not None
    assert block.A.indices.dtype == np.int32  # the case that warned
    block.add_point(np.array([1.5, 1.0, 2.0]))
    start = 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        rows = block.pool_rows(start)
    assert rows, "the probe built no pooled row"
    for i, (cols, vals, _) in enumerate(rows):
        assert cols.dtype == np.int64
        assert cols[-1] == start + block.pool_term[i]
        assert vals[-1] == -1.0


def test_append_tangents_keeps_int64_integrality_without_warning():
    milp = SimpleNamespace(
        _c=np.array([1.0, 0.0]),
        _A_ub=None,
        _b_ub=None,
        _bounds=[(0.0, 1.0), (0.0, 1.0)],
        _integrality=np.array([1, 0], dtype=np.int32),
        _obj_offset=0.0,
        _objective_bound_valid=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        # One tangent of the objective's value (n_orig + 1 entries) adds a column.
        _append_tangents(milp, 2, [(np.array([1.0, 1.0, -1.0]), 0.0)])
    assert milp._integrality.dtype == np.int64
    assert milp._integrality.tolist() == [1, 0, 0]
    assert milp._bounds[-1] == (-math.inf, math.inf)


def test_a_solve_through_the_pool_rows_emits_no_np_append_warning():
    """The notebook path that showed it: NLP-BB on a separable exp objective."""
    m = dm.Model("exp_facility")
    y = m.binary("y", shape=(3,))
    x = m.continuous("x", shape=(3,), lb=0, ub=8.0)
    m.minimize(
        sum(
            c * y[i] + dm.exp(a * x[i]) for i, (c, a) in enumerate([(5, 0.3), (8, 0.25), (6, 0.35)])
        )
    )
    m.subject_to(x[0] + x[1] + x[2] >= 10.0)
    for i in range(3):
        m.subject_to(x[i] <= 8.0 * y[i])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = m.solve(nlp_bb=True)
    assert r.status == "optimal"
    hits = [w for w in caught if "np.append" in str(w.message)]
    assert not hits, [f"{w.filename}:{w.lineno}" for w in hits]
