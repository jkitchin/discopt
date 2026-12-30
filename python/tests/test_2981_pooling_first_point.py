"""#2981: a large pooling model has a first point from linear programs.

No local solve of such a model ends in the time there is before the search, and with a time
limit of 30 s ``main`` had a point on 2 of the 27 ``pooling_spp*`` models of MINLPLib. With the
proportions of the pools held the rest is a linear program (``bnb/sides.rs``, where the unit
tests are). This one is for the whole route.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation.feasibility import verify_point

pytestmark = [pytest.mark.requires_rust_solver, pytest.mark.slow, pytest.mark.correctness]


def _pooling(seed: int, sources: int, pools: int, products: int, qualities: int, arcs: float):
    """The pq-formulation: ``q`` is the share of each source in each pool, ``y`` what goes from
    a pool to a product, and what comes from a source through a pool is their product. A
    product has limits on its qualities."""
    r = np.random.default_rng(seed)
    quality = r.uniform(0, 10, (sources, qualities))
    cost = 12 - 0.6 * quality.mean(1) + r.uniform(-1, 1, sources)
    price = r.uniform(12, 18, products)
    most = r.uniform(3.5, 5.5, (products, qualities))
    demand = r.uniform(20, 80, products)
    supply = r.uniform(30, 90, sources)
    room = r.uniform(80, 200, pools)
    into = [np.flatnonzero(r.random(sources) < arcs) for _ in range(pools)]
    out = [np.flatnonzero(r.random(products) < arcs) for _ in range(pools)]
    m = dm.Model("pooling")
    profit, through = [], {}
    for p in range(pools):
        q = {i: m.continuous(f"q_{p}_{i}", lb=0.0, ub=1.0) for i in into[p]}
        y = {j: m.continuous(f"y_{p}_{j}", lb=0.0, ub=float(demand[j])) for j in out[p]}
        m.subject_to(sum(q.values()) == 1)
        m.subject_to(sum(y.values()) <= float(room[p]))
        for i in into[p]:
            for j in out[p]:
                through[i, p, j] = q[i] * y[j]
                profit.append(float(price[j] - cost[i]) * through[i, p, j])
        for j in out[p]:
            m.subject_to(sum(through[i, p, j] for i in into[p]) == y[j])
        for i in into[p]:
            m.subject_to(sum(through[i, p, j] for j in out[p]) <= float(room[p]) * q[i])
    for i in range(sources):
        if used := [v for (s, _, _), v in through.items() if s == i]:
            m.subject_to(sum(used) <= float(supply[i]))
    for j in range(products):
        if got := [(s, v) for (s, _, t), v in through.items() if t == j]:
            m.subject_to(sum(v for _, v in got) <= float(demand[j]))
            for k in range(qualities):
                over = [float(quality[s, k] - most[j, k]) * v for s, v in got]
                m.subject_to(sum(over) <= 0)
    m.maximize(sum(profit))
    return m


def test_a_pooling_model_has_a_good_first_point():
    """Deterministic. At the root node it has 3,574.8 with a bound of 3,849.2, after two local
    solves that were stopped and 5 s where this was written; the time limit is a backstop.
    Without the change it has 2,340.1 there, after five local solves."""
    m = _pooling(1, sources=24, pools=8, products=16, qualities=5, arcs=0.5)
    r = m.solve(time_limit=60, deterministic=True, gap_tolerance=0.2, max_nodes=1)
    assert r.algorithm_route.startswith("rust-spatial")
    assert r.status == "optimal", (r.status, r.objective, r.bound)
    assert 0.8 * r.bound <= r.objective <= r.bound
    assert r.solver_stats["rust/local_calls"] <= 2
    x = np.concatenate([np.ravel(r.x[v.name]) for v in m._variables])
    assert verify_point(m, x).ok
