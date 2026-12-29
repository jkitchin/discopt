"""A long row that a column's move just meets does not hold up the MILP presolve.

``min sum(x)`` over ``sum(x) >= 1`` with 1,001 binaries or more ended without a point at any time
limit: the domination pass scanned the row for every pair of columns, and for longer rows it ran
past the limit too. The pass itself is tested in ``milp_presolve.rs``.
"""

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.requires_rust_solver

N = 5000


def _model(kind):
    m = dm.Model(kind)
    if kind == "integer":
        x = m.integer("x", shape=(N,), lb=0, ub=5)
        m.subject_to(dm.sum(x) >= 5)
        m.minimize(dm.sum(x))
        return m, 5.0
    x = m.binary("x", shape=(N,))
    if kind == "cover":
        m.subject_to(dm.sum(x) >= 1)
        m.minimize(dm.sum(x))
        return m, 1.0
    if kind == "two_rows":
        m.subject_to(dm.sum(x[: N // 2]) >= 1)
        m.subject_to(dm.sum(x[N // 2 :]) >= 1)
        m.minimize(dm.sum(x))
        return m, 2.0
    m.subject_to(dm.sum(x) <= N - 1)
    m.maximize(dm.sum(x))
    return m, N - 1.0


@pytest.mark.parametrize("kind", ["cover", "two_rows", "pack", "integer"])
def test_a_long_row_is_solved(kind):
    m, best = _model(kind)
    # 0.1 s; the limit is only there to end a pass that scans the row for each pair.
    result = m.solve(time_limit=20)
    assert result.status == "optimal", result.status
    assert result.objective == pytest.approx(best, abs=1e-6)
    assert result.bound == pytest.approx(best, abs=1e-6)
