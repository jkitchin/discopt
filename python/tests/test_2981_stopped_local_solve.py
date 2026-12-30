"""#2981: a local solve that its budget stops is gone on with, so a pooling model has a point.

A call of the local solver has fewer iterations the larger the model is. On these blending
models that is fewer than a solve takes, and each stopped solve was dropped for a new start,
which was stopped as well: no point after 180 s, where one solve of a few seconds has one. The
unit tests are in ``bnb/spatial_solve.rs`` (when it goes on) and ``pounce_local.rs`` (that the
solve ends where it would have); this one is for the whole route.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation.feasibility import verify_point

pytestmark = [pytest.mark.requires_rust_solver, pytest.mark.slow, pytest.mark.correctness]


def _blending(seed: int, periods: int, crudes: int, tanks: int, products: int, qualities: int):
    """Tanks that keep what is in them from one period to the next: the share ``x`` of each crude
    in each tank is unknown, and what leaves is ``x * y``. After the model of the issue."""
    r = np.random.default_rng(seed)
    q = np.round(r.uniform(0.5, 4.5, (crudes, qualities)), 1)
    mean = 18 - 2 * q.mean(1) + r.uniform(-1, 1, crudes)
    cost = np.round(mean, 1) * r.uniform(0.85, 1.15, (periods, crudes))
    price = r.uniform(16, 22, products) * r.uniform(0.85, 1.15, (periods, products))
    demand = r.uniform(20, 80, (periods, products))
    most = r.uniform(1.8, 3.2, (products, qualities))
    cap = r.uniform(80, 160, tanks)
    available = r.uniform(20, 60, (periods, crudes))
    # What is in the tanks at first is one more crude, of mean quality.
    q = np.vstack([q, q.mean(0)])
    first = 0.3 * cap
    m = dm.Model("blending")
    N, L, J = range(crudes + 1), range(tanks), range(products)

    def var(name, ub, lb=0.0):
        return m.continuous(name, lb=float(lb), ub=float(ub))

    before = [[float(first[k] * (i == crudes)) for i in N] for k in L]
    profit = []
    for t in range(periods):
        f = [
            [var(f"f_{t}_{i}_{k}", min(available[t, i], cap[k])) for k in L] for i in range(crudes)
        ]
        y = [[var(f"y_{t}_{k}_{j}", min(cap[k], demand[t, j])) for j in J] for k in L]
        last = t == periods - 1
        level = [var(f"V_{t}_{k}", cap[k], first[k] if last else 0.0) for k in L]
        x = [[var(f"x_{t}_{k}_{i}", 1) for i in N] for k in L]
        a = [[var(f"a_{t}_{k}_{i}", cap[k]) for i in N] for k in L]
        for i in range(crudes):
            m.subject_to(sum(f[i]) <= float(available[t, i]))
        for k in L:
            m.subject_to(sum(x[k]) == 1)
            m.subject_to(sum(a[k]) == level[k])
            for j in J:
                m.subject_to(sum(x[k][i] * y[k][j] for i in N) == y[k][j])
            for i in N:
                m.subject_to(a[k][i] == x[k][i] * level[k])
                goes = sum(x[k][i] * y[k][j] for j in J)
                comes = f[i][k] if i < crudes else 0.0
                m.subject_to(a[k][i] + goes == before[k][i] + comes)
                m.subject_to(a[k][i] + goes <= float(cap[k]) * x[k][i])
        for j in J:
            sold = sum(y[k][j] for k in L)
            m.subject_to(sold <= float(demand[t, j]))
            profit.append(float(price[t, j]) * sold)
            for p in range(qualities):
                over = [float(q[i, p] - most[j, p]) * (x[k][i] * y[k][j]) for k in L for i in N]
                m.subject_to(sum(over) <= 0)
        profit += [-float(cost[t, i]) * f[i][k] for i in range(crudes) for k in L]
        before = a
    m.maximize(sum(profit))
    return m


def test_a_pooling_model_gets_a_point():
    """Deterministic, and it ends at the first point within 20% of the bound, after 10 to 12 s
    where this was written; the time limit is a backstop. Without the change it ends there, and
    with no point."""
    m = _blending(2, periods=3, crudes=8, tanks=4, products=6, qualities=4)
    r = m.solve(time_limit=60, deterministic=True, gap_tolerance=0.2)
    assert r.algorithm_route.startswith("rust-spatial")
    assert r.objective is not None, r.status
    assert r.status == "optimal"
    # The best point known has 3763.2, and the bound of the root is 3985.4.
    assert 0.8 * r.bound <= r.objective <= r.bound
    x = np.concatenate([np.ravel(r.x[v.name]) for v in m._variables])
    assert verify_point(m, x).ok
