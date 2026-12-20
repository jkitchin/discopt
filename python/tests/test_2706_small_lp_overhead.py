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
