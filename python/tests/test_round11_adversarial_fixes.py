"""Fixes from the eleventh adversarial round: integer models with kinks, block symmetry of
array-form models, and input checks of the standalone heuristics."""

import discopt._relax.block_symmetry as B
import discopt._relax.tangent_rounding as tangent_rounding
import discopt.modeling as dm
import discopt.solver as solver
import numpy as np
import pytest
from discopt import heuristics, solver_tuning
from discopt.solvers import oa


# --- integers that enter only an intrinsic keep the LP relaxation ---------------------
def _kink_model(kind, rhs=2.23):
    m = dm.Model(kind)
    x = m.integer("x", shape=(3,), lb=[1, -3, -1], ub=[4, -1, 0])
    d = x[1] - x[2]
    kink = abs(d) if kind == "abs" else dm.maximum(d, -d)
    m.subject_to(3 * kink - 2.61 * x[2] - rhs <= 0)
    m.minimize(x[0] + (0 if rhs < 3 else -x[1]))
    return m


@pytest.mark.parametrize("kind", ["abs", "max"])
def test_infeasible_integer_kink_is_proved(kind, monkeypatch):
    """All 24 points violate the row, and so does the root LP. The LP used to be dropped,
    and the solve ended in ``time_limit`` after a stalled local NLP."""
    calls = []
    real = solver._solve_root_node_multistart
    monkeypatch.setattr(
        solver, "_solve_root_node_multistart", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    r = _kink_model(kind).solve(time_limit=30)
    assert r.status == "infeasible"
    assert not calls  # the LP proof makes the root NLP unnecessary


def test_feasible_integer_kink_matches_enumeration():
    m = _kink_model("abs", rhs=5.0)
    pts = [
        (a, b, c)
        for a in range(1, 5)
        for b in range(-3, 0)
        for c in range(-1, 1)
        if 3 * abs(b - c) - 2.61 * c - 5.0 <= 0
    ]
    best = min(a - b for a, b, _ in pts)
    r = m.solve(time_limit=30)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(best, abs=1e-6)
    assert r.bound <= best + 1e-6


# --- block symmetry reads array rows --------------------------------------------------
W = np.array([5.0, 7.0, 7.0, 11.0, 4.0])
N, K = len(W), 3


def _loads(form):
    m = dm.Model(form)
    x = m.binary("x", shape=(N, K))
    load = m.continuous("load", shape=(K,), lb=0, ub=100)
    if form == "scalar":
        for i in range(N):
            m.subject_to(sum(x[i, k] for k in range(K)) == 1)
        for k in range(K):
            m.subject_to(load[k] >= sum(W[i] * x[i, k] for i in range(N)))
        m.minimize(sum(load[k] ** 2 for k in range(K)))
        return m
    if form == "rows":
        for i in range(N):
            m.subject_to(dm.sum(x[i, :]) == 1)
        for k in range(K):
            m.subject_to(load[k] >= W @ x[:, k])
    else:
        m.subject_to(dm.sum(x, axis=1) == 1)
        m.subject_to(load >= W @ x)
    m.minimize(dm.sum(load**2))
    return m


def _poly(m):
    d = oa._decompose_model(m, classify_convexity=False)
    return d, B.poly_model(d.evaluator, d.lb, d.ub, d.int_indices, d.constraint_senses)


@pytest.mark.parametrize("form", ["rows", "vector"])
def test_array_rows_read_as_the_scalar_ones(form):
    _, want = _poly(_loads("scalar"))
    d, got = _poly(_loads(form))
    assert got is not None and not got.pinned.any()
    assert got.objective == want.objective
    assert got.rows == want.rows
    z = np.random.default_rng(0).uniform(-1, 1, got.n)
    values = [
        sum(float(c) * np.prod([z[j] for j in key]) for key, c in t.items()) for _, t in got.rows
    ]
    np.testing.assert_allclose(values, d.evaluator.evaluate_constraints(z), atol=1e-12)
    found, ref = B.break_block_symmetry(got), B.break_block_symmetry(want)
    assert found is not None and ref is not None and found.n_fixed == ref.n_fixed > 0
    np.testing.assert_array_equal(found.ub, ref.ub)


def test_unreadable_array_row_pins_its_columns():
    m = _loads("vector")
    x = m._variables[0]
    m.subject_to(dm.exp(W @ x) <= 1e9)
    _, p = _poly(m)
    assert p is not None and p.pinned[: N * K].all()
    assert B.break_block_symmetry(p) is None


def test_parameter_elements_are_not_expanded(monkeypatch):
    """A parameter's value may change, so its row stays unread, and at no cost."""
    calls = []
    real = tangent_rounding.expand_array_node
    monkeypatch.setattr(
        tangent_rounding, "expand_array_node", lambda *a: calls.append(1) or real(*a)
    )
    m = _loads("scalar")
    x = m._variables[0]
    cap = m.parameter("cap", np.array([20.0, 20.0, 20.0]))
    m.subject_to(x[0, 0] + x[1, 0] <= cap[0])
    _, p = _poly(m)
    assert p is not None and p.pinned.sum() == 2
    assert 0 < len(calls) < 5


def test_array_expansion_is_bounded(monkeypatch):
    monkeypatch.setattr(B, "_MAX_SIZE", 40)
    _, p = _poly(_loads("vector"))
    assert p is None


# --- input checks of the standalone heuristics ----------------------------------------
def _square():
    m = dm.Model("h")
    x = m.integer("x", shape=(2,), lb=0, ub=5)
    m.minimize((x[0] - 2) ** 2 + (x[1] - 3) ** 2)
    return m


COUNTS = [
    ("integer_neighborhood", "max_work"),
    ("dins", "max_nodes"),
    ("lp_feasibility_pump", "max_rounds"),
    ("nonconvex_pump", "max_iterations"),
    ("undercover", "max_nodes"),
]


@pytest.mark.parametrize("bad", [0, -3, 2.7, "5", True, float("nan"), float("inf"), None])
@pytest.mark.parametrize("name,option", COUNTS)
def test_count_options_are_checked(name, option, bad):
    before = solver_tuning.current()
    kw = {"incumbent": np.zeros(2)} if name in ("integer_neighborhood", "dins") else {}
    with pytest.raises(ValueError, match=f"{name}: {option} must be a positive integer"):
        getattr(heuristics, name)(_square(), deterministic=True, **kw, **{option: bad})
    assert solver_tuning.current() == before


def test_count_option_accepts_numpy_integers():
    r = heuristics.integer_neighborhood(_square(), incumbent=np.zeros(2), max_work=np.int64(3))
    assert r.stats["work"] <= 3 + 1


@pytest.mark.parametrize("as_dict", [False, True])
def test_masked_points_are_refused(as_dict):
    hidden = np.ma.masked_array([1.0, 4.0], mask=[False, True])
    m = _square()
    point = {"x": hidden} if as_dict else hidden
    with pytest.raises(ValueError, match="incumbent.*masked"):
        heuristics.integer_neighborhood(m, incumbent=point)
    with pytest.raises(ValueError, match="start.*masked"):
        heuristics.subnlp(m, start=point)
    whole = np.ma.masked_array([1.0, 4.0], mask=False)
    got = heuristics.integer_neighborhood(m, incumbent=whole, max_work=2)
    assert got.status != "declined"
