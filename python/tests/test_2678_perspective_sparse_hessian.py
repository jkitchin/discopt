"""#2678: the perspective pass must not densify the objective Hessian.

``perspective._objective_hessian`` used to call ``dense_Q(Q)``, allocating
8*n**2 bytes even for a linear objective (``nnz == 0``): 9.1 GiB on a
34,940-variable flow MILP, which died with ``_ArrayMemoryError`` inside
``Model.solve()`` via ``bigm_hull.add_hull_cuts -> oa._decompose_model ->
perspective_objective_terms``.

The change is bound-neutral (CLAUDE.md §5 regime 1): the candidate set must be
exactly what the dense reading produced. The second half of this file checks that
against an independent dense reimplementation of the two gates.
"""

from __future__ import annotations

import tracemalloc

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import perspective
from discopt._relax.perspective import (
    _objective_hessian,
    find_candidates,
    perspective_objective_terms,
)
from discopt._relax.problem_classifier import dense_Q


def _linear_binary_model(n: int) -> dm.Model:
    m = dm.Model("lin")
    x = m.binary("x", shape=(n,))
    m.subject_to(dm.sum(x) >= 3)
    m.minimize(dm.sum(np.arange(1.0, n + 1) * x))
    return m


def test_linear_objective_memory_is_not_quadratic_in_n():
    """n = 8000: the dense Hessian is 488 MiB; the pass must stay far below it.

    Before the fix the measured peak was 490.1 MiB (issue body). 8000 is past the
    extractor's 256 MiB dense budget, so the old code built CSR and then
    re-densified it in ``dense_Q``.
    """
    n = 8000
    m = _linear_binary_model(n)
    tracemalloc.start()
    try:
        terms = perspective_objective_terms(m)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    dense_bytes = 8 * n * n
    assert terms == []
    assert peak < dense_bytes / 20, (
        f"peak {peak / 2**20:.1f} MiB vs dense Hessian {dense_bytes / 2**20:.1f} MiB"
    )


def test_small_linear_objective_is_not_densified_either():
    """Below the dense budget the extractor used to build dense ``Q`` itself."""
    n = 3000  # 8*n**2 = 68.7 MiB, inside the 256 MiB dense budget
    m = _linear_binary_model(n)
    tracemalloc.start()
    try:
        assert perspective_objective_terms(m) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 * n * n / 10, f"peak {peak / 2**20:.1f} MiB"


def test_objective_hessian_is_sparse():
    m = _linear_binary_model(10)
    Q, n = _objective_hessian(m)
    import scipy.sparse as sp

    assert sp.issparse(Q)
    assert Q.shape == (n, n)
    assert Q.nnz == 0


def test_linear_objective_returns_before_reading_rows(monkeypatch):
    """``nnz == 0`` short-circuits: no semicontinuity scan is needed."""
    calls: list[int] = []

    def _spy(model):
        calls.append(1)
        return {}

    monkeypatch.setattr(perspective, "_semicontinuity_rows", _spy)
    assert find_candidates(_linear_binary_model(5)) == []
    assert calls == []


# ── bound-neutrality: the candidate set equals the dense reading ────────────


def _dense_reference(model: dm.Model) -> list[tuple[int, int, float]]:
    """The pre-#2678 gates, on the dense Hessian, reimplemented independently."""
    from discopt._relax.perspective import (
        _ZERO_TOL,
        _bound,
        _compute_var_offset,
        _semicontinuity_rows,
    )
    from discopt.modeling.core import VarType

    hess = _objective_hessian(model)
    if hess is None:
        return []
    Q = dense_Q(hess[0])
    assert isinstance(Q, np.ndarray)
    rows = _semicontinuity_rows(model)
    out = []
    for v in model._variables:
        if v.var_type == VarType.BINARY:
            continue
        base = _compute_var_offset(v, model)
        for e in range(v.size):
            flat = base + e
            if rows.get(flat) is None or flat >= Q.shape[0]:
                continue
            if Q[flat, flat] <= _ZERO_TOL:
                continue
            if float(np.delete(np.abs(Q[flat, :]), flat).sum()) != 0.0:  # #2692
                continue
            if _bound(v, e, "lb") < -_ZERO_TOL:
                continue
            out.append((flat, 0.5 * float(Q[flat, flat])))
    return out


def _model_mixed(maximize: bool = False) -> dm.Model:
    m = dm.Model("mixed")
    x = m.continuous("x", shape=(5,), lb=0.0, ub=10.0)
    w = m.continuous("w", lb=-5.0, ub=5.0)
    y = m.binary("y", shape=(5,))
    yw = m.binary("yw")
    for i in range(5):
        m.subject_to(x[i] - 4.0 * y[i] <= 0)
    m.subject_to(w - 3.0 * yw <= 0)
    # x0: convex separable (candidate); x1: cross-term with x2 (both rejected);
    # x3: concave (rejected); x4: linear only (rejected); w: lb < 0 (rejected).
    obj = (
        2.0 * x[0] * x[0]
        + x[1] * x[1]
        + x[2] * x[2]
        + 1e-3 * x[1] * x[2]
        - 3.0 * x[3] * x[3]
        + 5.0 * x[4]
        + w * w
        + dm.sum(y)
    )
    if maximize:
        m.maximize(-obj)
    else:
        m.minimize(obj)
    return m


def _model_tiny_cross() -> dm.Model:
    """A cross-term far below the diagonal (#1397 yardstick case).

    ``a`` and ``b`` share a 1e-5 cross-term beside a 1e12 diagonal and must both be
    rejected; ``c`` is separable and must be accepted.
    """
    m = dm.Model("tiny")
    a = m.continuous("a", lb=0.0, ub=10.0)
    b = m.continuous("b", lb=0.0, ub=10.0)
    c = m.continuous("c", lb=0.0, ub=10.0)
    ya = m.binary("ya")
    yb = m.binary("yb")
    yc = m.binary("yc")
    m.subject_to(a - 5.0 * ya <= 0)
    m.subject_to(b - 5.0 * yb <= 0)
    m.subject_to(c - 5.0 * yc <= 0)
    m.minimize(1e12 * a * a + 1e-5 * a * b + 3.0 * b * b + 7.0 * c * c)
    return m


@pytest.mark.parametrize(
    "build",
    [
        lambda: _model_mixed(False),
        lambda: _model_mixed(True),
        _model_tiny_cross,
    ],
    ids=["mixed-min", "mixed-max", "tiny-cross"],
)
def test_candidates_match_dense_reference(build):
    m = build()
    got = [(c.flat, c.q) for c in find_candidates(m)]
    ref = _dense_reference(m)
    assert got == ref
    assert len(got) >= 1, "the fixture must exercise the accepting arm"
    terms = perspective_objective_terms(m)
    assert [(t[0], t[2]) for t in terms] == ref


def test_mixed_fixture_accepts_exactly_the_separable_convex_square():
    m = _model_mixed(False)
    got = [(c.flat, c.q) for c in find_candidates(m)]
    assert got == [(0, pytest.approx(2.0))]
