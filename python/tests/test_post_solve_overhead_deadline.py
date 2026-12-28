"""``Model.solve``'s own work before and after the search stays inside ``time_limit``
and is reported in ``wall_time``.

Measured on a 125k-column, 130k-row stochastic facility-location MILP at
``time_limit=56`` (Rust MILP engine): the solve returned 2.0 s late. The search ended
on time, but the post-solve affine evaluator (incumbent repair, #1537 E) was built for
the first time after it, 1.27 s, almost all of it decomposing every builder row into
a Python coefficient dict and term list that the evaluator never reads. Separately,
the pre-work that ``Model.solve`` charges to the budget (#911) was missing from
``wall_time``, except for the convex-kernel attempt (#1422): 0.6 s unreported.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp


def _builder_lp(n: int = 40):
    m = dm.Model("builder_rows")
    x = m.continuous("x", shape=(n,), lb=0.0, ub=10.0)
    rng = np.random.default_rng(7)
    A = sp.random(n, n, density=0.2, random_state=rng, format="csr") + sp.eye(n, format="csr")
    A.data[::5] = 0.0  # explicit zeros are skipped, as in the eager decomposition
    m.add_linear_constraints(A, x, ">=", np.ones(n))
    m.add_linear_constraints(sp.csr_matrix(np.ones((1, n))), x, "<=", np.array([5.0 * n]))
    m.minimize(dm.sum(x))
    return m


def _eager_rows(model):
    """The decomposition ``iter_builder_linear_rows`` did before its rows became lazy."""
    from discopt.export._common import block_columns, block_flat_columns, variable_flat_offsets

    offsets = variable_flat_offsets(model)
    out = []
    for A, x, sense, b, name in model._builder_linear_blocks:
        flat = block_flat_columns(x, offsets)
        col_vars, col_pos, col_local = block_columns(x)
        b_arr = np.broadcast_to(np.asarray(b, dtype=np.float64), (A.shape[0],))
        for r in range(A.shape[0]):
            coeffs: dict[int, float] = {}
            terms = []
            for k in range(int(A.indptr[r]), int(A.indptr[r + 1])):
                coeff = float(A.data[k])
                if coeff == 0.0:
                    continue
                col = int(A.indices[k])
                gidx = int(flat[col])
                coeffs[gidx] = coeffs.get(gidx, 0.0) + coeff
                terms.append((col_vars[int(col_pos[col])], int(col_local[col]), coeff))
            row_name = f"{name}_{r}" if name else f"blk{len(out)}"
            out.append((coeffs, sense, float(b_arr[r]), row_name, terms))
    return out


def test_lazy_builder_rows_match_the_eager_decomposition():
    from discopt.export._common import iter_builder_linear_rows

    m = _builder_lp()
    want = _eager_rows(m)
    got = iter_builder_linear_rows(m)
    assert len(got) == len(want) > 0
    for row, (coeffs, sense, rhs, name, terms) in zip(got, want):
        assert (row.sense, row.rhs, row.name) == (sense, rhs, name)
        assert row.coeffs == coeffs
        assert [(id(v), loc, c) for v, loc, c in row.terms] == [
            (id(v), loc, c) for v, loc, c in terms
        ]


def test_affine_evaluator_does_not_decompose_builder_rows():
    """The evaluator reads each row's name and sense only; the decomposition was the
    1.27 s. Nothing may read ``coeffs`` or ``terms`` while it is built."""
    import discopt.export._common as C
    from discopt._affine_evaluator import AffineEvaluator

    m = _builder_lp()
    decomposed = []
    orig = C.BuilderLinearRow._decompose

    def spy(self):
        decomposed.append(self.name)
        return orig(self)

    C.BuilderLinearRow._decompose = spy  # type: ignore[method-assign]
    try:
        ev = AffineEvaluator.try_build(m)
    finally:
        C.BuilderLinearRow._decompose = orig  # type: ignore[method-assign]
    assert ev is not None
    assert ev.n_constraints == 41
    assert decomposed == []


@pytest.mark.usefixtures("python_routes")
def test_affine_evaluator_is_built_inside_the_budget(monkeypatch):
    """Built before ``solve_model`` starts (charged to ``time_limit``), not after it."""
    import discopt._affine_evaluator as AE
    import discopt.solver as S

    events = []
    orig_build = AE.AffineEvaluator.try_build.__func__
    orig_solve = S.solve_model

    def build(cls, model):
        events.append("build")
        return orig_build(cls, model)

    def solve(*a, **k):
        events.append("solve_model")
        return orig_solve(*a, **k)

    monkeypatch.setattr(AE.AffineEvaluator, "try_build", classmethod(build))
    monkeypatch.setattr(S, "solve_model", solve)
    res = _builder_lp().solve(time_limit=30.0)
    assert res.status == "optimal"
    assert "build" in events and "solve_model" in events
    assert events.index("build") < events.index("solve_model"), events


SLEEP = 0.5


def test_pre_work_is_reported_in_wall_time(monkeypatch):
    """Pre-work charged to the budget is also in ``wall_time``, and the
    ``rust_time + python_time == wall_time`` partition holds."""
    import discopt._relax.factorable_reform as FR

    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL", "0")
    calls = []
    orig = FR._max_expr_node_count

    def slow(model):
        # Only the first call, ``Model.solve``'s sizing before ``solve_model``:
        # ``solve_model``'s recursion gate calls it again inside its own clock.
        if not calls:
            time.sleep(SLEEP)
        calls.append(1)
        return orig(model)

    monkeypatch.setattr(FR, "_max_expr_node_count", slow)
    t0 = time.perf_counter()
    res = _builder_lp().solve(time_limit=30.0)
    measured = time.perf_counter() - t0
    assert calls, "the stand-in pre-work never ran"
    assert res.wall_time >= SLEEP, f"pre-work missing from wall_time ({res.wall_time:.3f}s)"
    assert res.wall_time <= measured + 1e-3
    assert res.rust_time + res.python_time == pytest.approx(res.wall_time, rel=1e-6, abs=1e-6)
