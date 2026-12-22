"""#2793: rows added in bulk (``add_linear_constraints``, ``from_mps``) in the decompositions.

They live in the Rust builder, not in ``model._constraints``. ``solve_benders`` read only
the latter and certified 2.0 on the model below, whose optimum is 11.0.
"""

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt.decomposition import solve_benders, solve_dantzig_wolfe, solve_gbd, solve_lagrangian


def two_stage():
    m = dm.Model("bulk")
    x = m.binary("x", shape=(2,))
    y = m.continuous("y", shape=(2,), lb=0, ub=10)
    m.subject_to(y[0] + 3 * x[0] >= 2, name="a")
    m.subject_to(y[1] + 3 * x[1] >= 2)
    m.minimize(x[0] + x[1] + 5 * y[0] + 5 * y[1])
    m.add_linear_constraints(sp.csr_matrix([[1.0, 1.0]]), x, "<=", np.array([1.0]), name="link")
    m.first_stage(x)
    m.second_stage(y)
    return m


def knapsacks(bulk_objective):
    """Two knapsacks under one covering row; every row (and the objective) in bulk."""
    m = dm.Model("knap")
    x = m.binary("x", shape=(6,))
    A = sp.csr_matrix([[1, 1, 1, 1, 1, 1.0], [3, 2, 2, 0, 0, 0], [0, 0, 0, 3, 2, 2]])
    m.add_linear_constraints(A[:1], x, ">=", np.array([4.0]), name="cover")
    m.add_linear_constraints(A[1:], x, "<=", np.array([4.0, 5.0]))
    c = np.array([1.0, 2, 3, 1, 2, 3])
    if bulk_objective:
        m.add_linear_objective(c, x)
    else:
        m.minimize(dm.sum(c * x))
    return m


@pytest.mark.parametrize("driver", [solve_benders, solve_gbd, solve_lagrangian])
def test_other_decompositions_refuse_bulk_rows(driver):
    with pytest.raises(NotImplementedError, match="bulk row"):
        driver(two_stage())


def test_the_advisor_leaves_a_model_with_bulk_rows_alone():
    m = two_stage()
    assert [c.method.value for c in m.analyze_decomposition().candidates()] == ["none"]
    res = m.solve(decomposition="auto")
    assert res.gap_certified and res.objective == pytest.approx(11.0)


@pytest.mark.parametrize("bulk_objective", [True, False])
def test_dantzig_wolfe_solves_bulk_rows(bulk_objective):
    res = solve_dantzig_wolfe(knapsacks(bulk_objective), time_limit=30)
    ref = knapsacks(bulk_objective).solve()
    assert ref.gap_certified and res.gap_certified
    assert res.objective == pytest.approx(ref.objective, abs=1e-6)


@pytest.mark.parametrize("spelling", ["terms", "dm.sum"])
def test_dantzig_wolfe_solves_a_mix_of_bulk_and_ordinary_rows(spelling):
    m = dm.Model("mix")
    x = m.binary("x", shape=(6,))
    m.subject_to((dm.sum(x) if spelling == "dm.sum" else sum(x[i] for i in range(6))) >= 3)
    m.subject_to(3 * x[0] + 2 * x[1] + 2 * x[2] <= 4)
    m.subject_to(3 * x[3] + 2 * x[4] + 2 * x[5] <= 5)
    m.add_linear_constraints(sp.csr_matrix([[1, 0, 0, 1, 0, 0.0]]), x, "<=", np.array([0.0]))
    m.minimize(x[0] + 2 * x[1] + 3 * x[2] + x[3] + 2 * x[4] + 3 * x[5])
    res = solve_dantzig_wolfe(m, time_limit=30)
    assert res.gap_certified and res.objective == pytest.approx(7.0)
