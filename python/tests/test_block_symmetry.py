"""Interchangeable blocks on the LP/NLP outer-approximation route (netmod_kar1, #2838)."""

import itertools
import time

import discopt._relax.block_symmetry as B
import discopt.modeling as dm
import numpy as np
import pytest
from discopt._work_budget import WorkBudget
from discopt.solvers import oa

# A 6-node graph whose best 3-clustering is not unique up to relabelling only.
EDGES = [(0, 1, 3), (0, 2, 2), (1, 2, 4), (2, 3, 1), (3, 4, 3), (4, 5, 2), (3, 5, 2), (0, 5, 1)]
N, K = 6, 3


def _cluster_model(*, free_edges=False, edge_columns=True, cost=None, seed=None):
    """Nodes to interchangeable clusters: reward kept edges, charge squared sizes."""
    m = dm.Model("clusters")
    x = m.binary("x", shape=(N, K))
    s = m.continuous("s", shape=(K,), lb=0, ub=N)
    y = m.continuous("y", shape=(K,), lb=-1e20, ub=1e20)
    e = [
        [
            m.continuous(f"e{i}_{k}", lb=-1e20 if free_edges and (i + k) % 3 == 0 else 0.0, ub=1e20)
            for k in range(K)
        ]
        for i in range(len(EDGES))
    ]
    for i in range(N):
        m.subject_to(sum(x[i, k] for k in range(K)) == 1)
    for k in range(K):
        m.subject_to(s[k] == sum(x[i, k] for i in range(N)))
        m.subject_to(y[k] == sum(w * e[i][k] for i, (_, _, w) in enumerate(EDGES)))
        for i, (a, b, _) in enumerate(EDGES):
            m.subject_to(e[i][k] <= x[a, k])
            m.subject_to(e[i][k] <= x[b, k])
    extra = 0 if cost is None else cost(x)
    m.minimize(sum(0.4 * s[k] ** 2 - y[k] for k in range(K)) + extra)
    return m


def _poly(m):
    d = oa._decompose_model(m, classify_convexity=False)
    p = B.poly_model(d.evaluator, d.lb, d.ub, d.int_indices, d.constraint_senses)
    assert p is not None
    return d, p


def _value(labels):
    sizes = [labels.count(k) for k in range(K)]
    kept = sum(w for a, b, w in EDGES if labels[a] == labels[b])
    return 0.4 * sum(s * s for s in sizes) - kept


def _allowed(found):
    """The assignments the reduced box admits (``x`` is the first variable)."""
    ub = found.ub[: N * K].reshape(N, K)
    for labels in itertools.product(range(K), repeat=N):
        if all(ub[i, k] == 1.0 for i, k in enumerate(labels)):
            yield labels


def _partition(labels):
    return frozenset(
        frozenset(i for i in range(N) if labels[i] == k) for k in range(K) if k in labels
    )


@pytest.mark.parametrize("free_edges", [False, True])
def test_every_solution_keeps_a_copy(free_edges):
    _, p = _poly(_cluster_model(free_edges=free_edges))
    found = B.break_block_symmetry(p)
    assert found is not None and found.n_fixed == K * (K - 1) // 2
    assert all(B._is_automorphism(p, q) for q in found.automorphisms) or free_edges
    every = {_partition(t) for t in itertools.product(range(K), repeat=N)}
    kept = list(_allowed(found))
    assert {_partition(t) for t in kept} == every
    assert len(kept) < K**N
    assert min(map(_value, kept)) == min(map(_value, itertools.product(range(K), repeat=N)))


def test_free_bounds_that_do_not_matter_hide_the_symmetry():
    """netmod_kar1's shape: some edge columns are free, their siblings are ``>= 0``."""
    _, p = _poly(_cluster_model(free_edges=True))
    assert B._find_groups(p, WorkBudget())[0] == []
    found = B.break_block_symmetry(p)
    assert found is not None and found.n_dominated == sum(
        (i + k) % 3 == 0 for i in range(len(EDGES)) for k in range(K)
    )


def test_a_bound_that_matters_is_not_moved():
    """An edge column that costs, or that an equality holds down, keeps its bound."""
    for build in (
        lambda m, e, x: m.minimize(e - x[0]),  # raising ``e`` costs
        lambda m, e, x: (m.subject_to(e + x[0] == 0), m.minimize(-e)),  # held by a row
        lambda m, e, x: (m.subject_to(e**2 <= 4), m.minimize(-e)),  # nonlinear
    ):
        m = dm.Model("t")
        x = m.binary("x", shape=(2,))
        e = m.continuous("e", lb=-1e20, ub=1e20)
        m.subject_to(e <= x[0])
        m.subject_to(x[0] + x[1] == 1)
        build(m, e, x)
        _, p = _poly(m)
        assert B._dominated_bounds(p)[0][2] == p.lb[2]
    m = dm.Model("t")
    x = m.binary("x", shape=(2,))
    e = m.continuous("e", lb=-1e20, ub=1e20)
    m.subject_to(2 * e <= x[0] - 3)
    m.subject_to(x[0] + x[1] == 1)
    m.minimize(-e)
    _, p = _poly(m)
    # The row lets ``e`` reach -1.5 whatever ``x`` is, and no further for sure.
    assert B._dominated_bounds(p)[0][2] == -1.5


@pytest.mark.parametrize(
    "cost",
    [
        lambda x: 1e-9 * x[4, 2],  # a cost far below any tolerance
        lambda x: 0.1 * x[0, 0] * x[0, 0] + 0.1 * x[1, 0],  # nonlinear, one cluster
        lambda x: sum((k + 1) * x[i, k] for i in range(N) for k in range(K)),
    ],
)
def test_near_misses_find_nothing_wrong(cost):
    """One changed coefficient: whatever is still found maps the model onto itself."""
    m = _cluster_model(cost=cost)
    _, p = _poly(m)
    found = B.break_block_symmetry(p)
    values = {}
    for t in itertools.product(range(K), repeat=N):
        x = np.eye(K)[list(t)]
        values[t] = _value(t) + float(cost(x))
    if found is None:
        return
    assert min(values[t] for t in _allowed(found)) == pytest.approx(min(values.values()), abs=1e-15)
    assert found.n_fixed == 1  # two of the three clusters are still alike


def test_a_transposition_that_is_no_automorphism_is_refused():
    _, p = _poly(_cluster_model())
    q = list(range(p.n))
    q[0], q[1] = 1, 0  # one node changes cluster, its edges do not
    assert not B._is_automorphism(p, q)
    assert B._is_automorphism(p, list(range(p.n)))
    assert not B._is_automorphism(p, [0] * p.n)


def test_columns_of_an_unread_row_are_pinned():
    m = _cluster_model()
    x = m._variables[0]
    m.subject_to(dm.exp(x[0, 0]) + dm.exp(x[1, 0]) <= 9)
    _, p = _poly(m)
    assert p.pinned.sum() == 2
    found = B.break_block_symmetry(p)
    assert found is not None and found.n_fixed == 1  # clusters 1 and 2
    assert found.ub[0] == found.ub[K] == 1.0


@pytest.mark.parametrize("free_edges", [False, True])
def test_the_route_uses_it_and_certifies_the_same_optimum(monkeypatch, free_edges):
    best = min(map(_value, itertools.product(range(K), repeat=N)))
    nodes = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_OA_BLOCK_SYMMETRY", flag)
        B.BLOCK_SYMMETRY_STATS.clear()
        r = oa.solve_lp_nlp_bb(_cluster_model(free_edges=free_edges), time_limit=60)
        assert r.status == "optimal" and r.gap_certified
        assert r.objective == pytest.approx(best, abs=1e-5)
        assert r.bound <= best + 1e-6
        assert B.BLOCK_SYMMETRY_STATS["applied"] == int(flag)
        nodes[flag] = r.node_count
    assert nodes["1"] <= nodes["0"]


def test_an_infeasible_model_stays_infeasible():
    m = _cluster_model()
    x = m._variables[0]
    for k in range(K):
        m.subject_to(sum(x[i, k] for i in range(N)) <= 1)
    B.BLOCK_SYMMETRY_STATS.clear()
    r = oa.solve_lp_nlp_bb(m, time_limit=60)
    assert B.BLOCK_SYMMETRY_STATS["applied"] == 1
    assert r.status == "infeasible"


def test_flag_is_strict(monkeypatch):
    monkeypatch.setenv("DISCOPT_OA_BLOCK_SYMMETRY", "maybe")
    with pytest.raises(ValueError, match="DISCOPT_OA_BLOCK_SYMMETRY"):
        B.block_symmetry_enabled()


@pytest.mark.parametrize("stop", ["work", "deadline"])
def test_a_search_cut_at_once_finds_nothing_and_does_not_raise(monkeypatch, stop):
    """The budget can end inside the first refinement, before any group exists."""
    if stop == "work":
        monkeypatch.setattr(B, "_MAX_TERMS", 1)
    d = oa._decompose_model(_cluster_model(), classify_convexity=False)
    deadline = time.perf_counter() + (60.0 if stop == "work" else -1.0)
    before = B.BLOCK_SYMMETRY_STATS["out_of_budget"]
    assert oa._break_block_symmetry(d, deadline) == 0
    assert B.BLOCK_SYMMETRY_STATS["out_of_budget"] == before + 1


def test_the_search_is_decided_by_work_not_by_the_clock(monkeypatch):
    """#912: a clock may end the solve, not choose how much symmetry is broken."""
    budgets = []

    def spy(*args, **kwargs):
        budgets.append(WorkBudget(*args, **kwargs))
        return budgets[-1]

    monkeypatch.setattr(B, "WorkBudget", spy)
    d = oa._decompose_model(_cluster_model(), classify_convexity=False)
    assert oa._break_block_symmetry(d, time.perf_counter() + 60.0) > 0
    (budget,) = budgets
    assert budget.limits == {B.TERM: B._MAX_TERMS}
    assert budget.spent(B.TERM) > 0 and budget.deterministic
