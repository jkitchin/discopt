"""#2793: rows added in bulk (``add_linear_constraints``, ``from_mps``) in the decompositions.

They live in the Rust builder, not in ``model._constraints``. ``solve_benders`` read only
the latter and certified 2.0 on the model below, whose optimum is 11.0. Benders, Lagrangian
and Dantzig-Wolfe read them; Generalized Benders refuses.
"""

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt.decomposition import (
    detect_decomposition,
    solve_benders,
    solve_dantzig_wolfe,
    solve_gbd,
    solve_lagrangian,
)
from discopt.decomposition._linear import bulk_row_id


def two_stage(bulk=True):
    m = dm.Model("bulk")
    x = m.binary("x", shape=(2,))
    y = m.continuous("y", shape=(2,), lb=0, ub=10)
    m.subject_to(y[0] + 3 * x[0] >= 2, name="a")
    m.subject_to(y[1] + 3 * x[1] >= 2)
    m.minimize(x[0] + x[1] + 5 * y[0] + 5 * y[1])
    if bulk:
        one = np.array([1.0])
        m.add_linear_constraints(sp.csr_matrix([[1.0, 1.0]]), x, "<=", one, name="link")
    else:
        m.subject_to(x[0] + x[1] <= 1, name="link")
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


def test_generalized_benders_refuses_bulk_rows():
    with pytest.raises(NotImplementedError, match="bulk row"):
        solve_gbd(two_stage())


def test_benders_with_a_nonlinear_model_refuses_bulk_rows():
    m = two_stage()
    y = m._variables[1]
    m.subject_to(y[0] ** 2 + y[1] ** 2 <= 50)
    with pytest.warns(UserWarning, match="Generalized"):
        with pytest.raises(NotImplementedError, match="bulk row"):
            solve_benders(m)


@pytest.mark.parametrize("route", ["direct", "solve"])
def test_benders_reads_bulk_rows(route):
    m = two_stage()
    r = solve_benders(m) if route == "direct" else m.solve(decomposition="benders")
    assert r.gap_certified and r.objective == pytest.approx(11.0)  # 2.0 without the bulk row


@pytest.mark.parametrize("mark", [None, "link", "link_0"])
def test_lagrangian_dualizes_a_bulk_row(mark):
    m = two_stage()
    if mark:
        m.mark_coupling(mark)
    s = detect_decomposition(m)
    # Without a mark the detector sees arrays x and y only, which every row links.
    assert s.coupling_constraints == ([bulk_row_id(0)] if mark else [])
    r = solve_lagrangian(m, time_limit=30)
    assert r.bound <= 11.0 + 1e-6 and r.objective >= 11.0 - 1e-6
    twin = two_stage(bulk=False)
    twin.mark_coupling("link")
    t = solve_lagrangian(twin, time_limit=30)
    assert (r.bound, r.objective) == pytest.approx((t.bound, t.objective))


def test_lagrangian_keeps_an_unmarked_bulk_row_in_its_block():
    m = two_stage()
    m.mark_coupling("a")
    r = solve_lagrangian(m, time_limit=30)
    assert r.bound <= 11.0 + 1e-6
    assert r.objective is None or r.objective == pytest.approx(11.0)
    assert r.bound > 2.0 + 1e-6  # the relaxation without the bulk row


@pytest.mark.parametrize("bulk_objective", [True, False])
@pytest.mark.parametrize("driver", [solve_benders, solve_lagrangian])
def test_every_row_in_bulk(driver, bulk_objective):
    ref = knapsacks(bulk_objective).solve()
    r = driver(knapsacks(bulk_objective), time_limit=30)
    assert r.bound <= ref.objective + 1e-6
    assert r.objective == pytest.approx(ref.objective)


def test_one_marked_row_of_a_block_is_the_only_one_dualized():
    m = dm.Model()
    x = m.integer("x", shape=(2,), lb=0, ub=4)
    y = m.integer("y", shape=(2,), lb=0, ub=4)
    A = np.array([[1.0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0]])
    m.add_linear_constraints(A, [x, y], ">=", np.array([2.0, 2, 3]), name="r")
    m.minimize(2 * x[0] + x[1] + 2 * y[0] + y[1])
    assert detect_decomposition(m).coupling_constraints == [bulk_row_id(2)]  # detected
    m.mark_coupling("r_2")
    s = detect_decomposition(m)
    assert s.coupling_constraints == [bulk_row_id(2)] and s.blocks == [["x"], ["y"]]
    ref = m.solve()
    r = solve_lagrangian(m, time_limit=30)
    assert r.bound == pytest.approx(ref.objective, abs=1e-3)  # this dual has no gap
    assert r.bound <= ref.objective + 1e-6 and r.objective >= ref.objective - 1e-6
    assert solve_dantzig_wolfe(m, time_limit=30).objective == pytest.approx(ref.objective)


def test_dec_file_round_trips_bulk_rows(tmp_path):
    from discopt.decomposition.graph.export import write_dec

    m = two_stage()
    m.mark_coupling("link")
    s = detect_decomposition(m)
    write_dec(s, m, str(tmp_path / "m.dec"))
    assert "link_0" in (tmp_path / "m.dec").read_text().split("MASTERCONSS")[1]
    back = detect_decomposition(m, dec_file=str(tmp_path / "m.dec"))
    assert back.coupling_constraints == s.coupling_constraints and back.blocks == s.blocks


@pytest.mark.parametrize("driver", [solve_benders, solve_lagrangian])
def test_a_model_read_from_mps(driver, tmp_path):
    src = dm.Model()
    x = src.integer("x", shape=(4,), lb=0, ub=4)
    y = src.continuous("y", shape=(2,), lb=0, ub=9)
    src.subject_to(3 * x[0] + 2 * x[1] - y[0] <= 7)
    src.subject_to(2 * x[2] + 5 * x[3] - y[1] <= 9)
    src.subject_to(x[0] + x[1] + x[2] + x[3] >= 11)
    src.minimize(x[0] + 2 * x[1] + 3 * x[2] + x[3] + 1.5 * y[0] + y[1])
    src.to_mps(str(tmp_path / "m.mps"))
    m = dm.from_mps(str(tmp_path / "m.mps"))
    assert not m._constraints  # every row is a bulk row
    ref = src.solve()
    r = driver(m, time_limit=30)
    assert ref.gap_certified and r.bound <= ref.objective + 1e-6
    assert r.objective == pytest.approx(ref.objective)


def test_the_advisor_lists_only_dantzig_wolfe_for_bulk_rows():
    m = two_stage()
    advisor = m.analyze_decomposition()  # the other generators do not see those rows
    assert {c.method.value for c in advisor.candidates()} == {"none", "dantzig_wolfe"}
    assert advisor.recommendation().recommendation.value == "none"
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
