"""#2895 -- tangents of univariate convex terms added inside the MILP engine's tree.

A plain round of the convex route bounds the tangents its master had when it started, so
``p_ball_20b_5p_3d_m`` needed five trees of 40 s each. ``solve_milp(convex_terms=...)``
gives the engine the terms, and one tree ends at the optimum of the convex problem.
"""

from __future__ import annotations

import itertools
import time
import types

import discopt.modeling as dm
import discopt.solvers.oa as oa
import numpy as np
import pytest
from discopt import Model
from discopt._relax.separable_epigraph import separable_epigraph_for
from discopt.solvers import SolveStatus
from discopt.solvers.milp_simplex import solve_milp, terms_unmet


def _model():
    """Balls and an exponential row over integers, a square in the objective."""
    m = Model("terms")
    x = m.integer("x", shape=(4,), lb=0, ub=4)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize((x[0] - 1.6) ** 2 + 2 * (x[1] - 2.3) ** 2 - 3 * x[2] - 2 * x[3] - y)
    m.subject_to((x[2] - 1) ** 2 + (x[3] - 2) ** 2 + x[0] <= 5.5)
    m.subject_to(dm.exp(0.5 * x[2]) - x[1] <= 2.2)
    m.subject_to((x[0] - x[3]) ** 2 + (y - 1) ** 2 <= 2.5)
    return m


def _optimum():
    best = np.inf
    for a, b, c, d in itertools.product(range(5), repeat=4):
        room = 2.5 - (a - d) ** 2
        if (c - 1) ** 2 + (d - 2) ** 2 + a <= 5.5 and np.exp(0.5 * c) - b <= 2.2 and room >= 0.0:
            y = min(3.0, 1.0 + np.sqrt(room))
            best = min(best, (a - 1.6) ** 2 + 2 * (b - 2.3) ** 2 - 3 * c - 2 * d - y)
    return best


def _master(grid):
    """``solve_milp`` arguments of the model's epigraph form with ``grid`` tangents a term."""
    m = _model()
    lb = np.array([0.0] * 5)
    ub = np.array([4.0] * 4 + [3.0])
    rows = [(i, i + 1, con) for i, con in enumerate(m._constraints)]
    block = separable_epigraph_for(m, rows, lb, ub)
    assert block is not None and block.has_objective and block.rows == {0, 1, 2}
    assert len(block.folded) == 1
    if grid:
        block.add_grid(grid)
    start, n = 5, 5 + block.n_cols
    entries = block.link_rows(start) + block.pool_rows(start)
    A = np.zeros((len(entries), n))
    b = np.zeros(len(entries))
    for i, (cols, vals, rhs) in enumerate(entries):
        A[i, cols], b[i] = vals, rhs
    c = np.zeros(n)
    cols, vals, const = block.objective(start)
    c[cols] = vals
    return (
        block,
        const,
        dict(
            c=c,
            A_ub=A,
            b_ub=b,
            bounds=[*zip(lb, ub), *((float(t), 1e20) for t in block.t_lo)],
            integrality=np.array([1] * 4 + [0] * (n - 4)),
            gap_tolerance=1e-7,
            time_limit=60.0,
        ),
    )


@pytest.mark.smoke
@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("grid", [0, 3])
def test_one_solve_ends_at_the_optimum_of_the_convex_problem(grid, threads):
    best = _optimum()
    block, const, kw = _master(grid)
    plain = solve_milp(**kw)
    # Without the terms the master is only a relaxation, and its point violates them.
    assert plain.bound + const < best - 0.1 and block.understates(plain.x, 5)
    r = solve_milp(**kw, tree_threads=threads, convex_terms=block.engine_terms(5))
    assert r.status == SolveStatus.OPTIMAL
    assert r.objective + const == pytest.approx(best, abs=1e-5)
    assert r.bound + const <= best + 1e-6
    assert not block.understates(r.x, 5)


def _steep():
    """``max x`` over ``x`` in ``{0, 1}`` with ``exp(20 x) <= 10``: the tangent at 1 has a
    slope no row may carry, so nothing cuts that point off."""
    terms = dict(
        kind=[1], power=[0.0], sign=[1.0], const=[0.0], lo=[0.0], hi=[20.0], mag=[20.0],
        col=[-1], arg_ptr=[0, 1], arg_col=[0], arg_val=[20.0], rhs=[10.0],
        term_ptr=[0, 1], term=[0], weight=[1.0], lin_ptr=[0, 0], lin_col=[], lin_val=[],
    )  # fmt: skip
    row = dict(A_ub=np.array([[1.0]]), b_ub=np.array([1.0]))
    return dict(c=np.array([-1.0]), bounds=[(0.0, 1.0)], integrality=np.array([1]), **row), terms


@pytest.mark.smoke
def test_a_point_that_misses_the_terms_is_not_called_optimal():
    kw, terms = _steep()
    r = solve_milp(**kw, convex_terms=terms)
    assert r.status == SolveStatus.ITERATION_LIMIT and terms_unmet(r)
    assert r.bound == pytest.approx(-1.0) and r.x[0] == pytest.approx(1.0)
    # Without the terms the same point is the answer to the question asked.
    plain = solve_milp(**kw)
    assert plain.status == SolveStatus.OPTIMAL and not terms_unmet(plain)


@pytest.mark.smoke
def test_the_rounds_end_when_such_a_point_adds_no_row():
    kw, terms = _steep()
    master = types.SimpleNamespace(A_eq=None, b_eq=None, **kw)
    seen = []
    res, stats = oa._run_plain_finish(
        lambda: master,
        lambda x: bool(seen.append(x)),
        lambda x: False,
        incumbent_value=lambda: np.inf,
        cutoff=lambda: None,
        checkin=lambda bound, nodes: False,
        deadline=time.perf_counter() + 20.0,
        gap_tolerance=1e-6,
        convex_terms=lambda _: terms,
    )
    assert stats["rounds"] == 1 and len(seen) == 1
    assert str(stats["exit"]).startswith("no_new_row")
    assert res.status == SolveStatus.ITERATION_LIMIT and res.bound == pytest.approx(-1.0)


@pytest.mark.smoke
def test_the_sums_hold_at_a_point_exactly_when_the_block_says_so():
    """``engine_terms`` lists each term with its own column, argument and sums."""
    block, _, kw = _master(0)
    d = block.engine_terms(5)
    k = block.n_cols
    assert len(d["kind"]) == k and d["col"].count(-1) == 1 and d["rhs"].count(None) == 1
    x = np.array([1.0, 2.0, 3.0, 1.0, 0.5])
    for i in range(k):
        a = slice(d["arg_ptr"][i], d["arg_ptr"][i + 1])
        u = d["const"][i] + sum(v * x[j] for j, v in zip(d["arg_col"][a], d["arg_val"][a]))
        assert u == pytest.approx(block.arguments(x)[i])
        assert d["lo"][i] <= u <= d["hi"][i]


@pytest.mark.smoke
@pytest.mark.parametrize(
    "broken",
    [
        {"kind": [7]},
        {"col": [99]},
        {"weight": [-1.0]},
        {"arg_ptr": [0, 9]},
        {"term": [4]},
        {"rhs": [float("nan")]},
        {"power": []},
    ],
    ids=lambda d: next(iter(d)),
)
def test_terms_that_do_not_fit_the_model_are_refused(broken):
    good = dict(
        kind=[0], power=[2.0], sign=[1.0], const=[0.0], lo=[0.0], hi=[3.0], mag=[3.0], col=[1],
        arg_ptr=[0, 1], arg_col=[0], arg_val=[1.0], rhs=[4.5],
        term_ptr=[0, 1], term=[0], weight=[1.0], lin_ptr=[0, 0], lin_col=[], lin_val=[],
    )  # fmt: skip
    kw = dict(
        c=np.array([-1.0, 0.0]),
        A_ub=np.array([[0.0, 1.0]]),
        b_ub=np.array([4.5]),
        bounds=[(0, 3), (0, 1e20)],
        integrality=np.array([1, 0]),
    )
    assert solve_milp(**kw, convex_terms=good).objective == pytest.approx(-2.0)
    with pytest.raises(ValueError, match="convex_terms"):
        solve_milp(**kw, convex_terms={**good, **broken})


def _packing(n=5):
    """Balls in one of two boxes: the centres of a pair in the same box keep a distance in
    one of two directions. Every nonlinear row is a switched sum of squares."""
    rng = np.random.default_rng(5)
    anchor = rng.uniform(0, 10, size=(n, 2)).round(2)
    m = Model("packing")
    x = m.continuous("x", shape=(n, 2), lb=0.0, ub=10.0)
    r = m.continuous("r", shape=(n,), lb=0.0, ub=10.0)
    z = m.binary("z", shape=(n, 2))
    centre = np.array([[2.5, 3.0], [7.0, 6.5]])
    m.minimize(dm.sum([r[i] for i in range(n)]))
    for i in range(n):
        m.subject_to(z[i, 0] + z[i, 1] == 1)
        for d in range(2):
            m.subject_to(x[i, d] - anchor[i, d] <= r[i])
            m.subject_to(anchor[i, d] - x[i, d] <= r[i])
        for k in range(2):
            m.subject_to(
                (x[i, 0] - centre[k, 0]) ** 2 + (x[i, 1] - centre[k, 1]) ** 2
                <= 1.0 + 200 * (1 - z[i, k])
            )
    m.subject_to(dm.sum([z[i, 0] for i in range(n)]) <= n // 2)
    m.subject_to(dm.sum([z[i, 1] for i in range(n)]) <= n - n // 2)
    return m


def test_the_route_needs_one_round_with_the_terms_in_the_tree(monkeypatch):
    runs = {}
    finish = oa._run_plain_finish

    def spy(*args, **kw):
        out = finish(*args, **kw)
        runs[arm] = (kw["convex_terms"] is not None, out[1]["rounds"])
        return out

    monkeypatch.setattr(oa, "_run_plain_finish", spy)
    got = {}
    for arm in ("0", "1"):
        monkeypatch.setenv("DISCOPT_OA_IN_TREE_TERMS", arm)
        r = oa.solve_lp_nlp_bb(_packing(), time_limit=60.0)
        assert r.gap_certified
        got[arm] = r.objective
    assert got["0"] == pytest.approx(got["1"], rel=2e-4)
    assert runs["1"] == (True, 1)
    assert runs["0"][0] is False and runs["0"][1] > 1
