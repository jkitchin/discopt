"""Veto repair on the lazy-constraint MILP route (``DISCOPT_MILP_LAZY_REPAIR``).

After the separator vetoes a point that beats the incumbent, the tree asks for a
verified point (#2302) and the route answers with a small sub-MIP around the vetoed
point, run with the same separator. On an orienteering problem a vetoed point is the
depot's tour plus a detached subtour; the repair keeps the acceptable part, or joins
the parts through the rows they share.

Checked against an exact Held-Karp oracle: the repair must fire, its point must be
adopted, and the certified optimum must be the oracle's, with it on and off.
"""

from __future__ import annotations

import itertools

import discopt
import numpy as np
import pytest
from discopt.callbacks import CutResult


def op(n=12, seed=7, frac=0.35):
    rng = np.random.default_rng(seed)
    P = rng.uniform(0, 100, (n, 2))
    D = np.round(np.linalg.norm(P[:, None] - P[None], axis=2))
    prize = rng.integers(1, 20, n).astype(float)
    prize[0] = 0.0
    budget = float(np.round(frac * D.sum() / n * 2))
    return D, prize, budget


def hk(D, prize, budget):
    n = len(D)
    best = 0.0
    dp: dict = {}
    for j in range(1, n):
        dp[(1 << j, j)] = D[0, j]
    for size in range(1, n):
        for S in itertools.combinations(range(1, n), size):
            m = sum(1 << j for j in S)
            tour = min(dp[(m, j)] + D[j, 0] for j in S)
            if tour <= budget and size >= 2:
                best = max(best, prize[list(S)].sum())
            if size < n - 1:
                for k in range(1, n):
                    if m >> k & 1:
                        continue
                    v = min(dp[(m, j)] + D[j, k] for j in S)
                    key = (m | 1 << k, k)
                    if v < dp.get(key, np.inf):
                        dp[key] = v
    return best


def model(D, prize, budget):
    n = len(D)
    E = list(itertools.combinations(range(n), 2))
    m = discopt.Model("op")
    x = m.binary("x", shape=(len(E),))
    y = m.binary("y", shape=(n,))
    for v in range(n):
        m.subject_to(sum(x[e] for e, (i, j) in enumerate(E) if v in (i, j)) == 2 * y[v])
    m.subject_to(sum(D[i, j] * x[e] for e, (i, j) in enumerate(E)) <= budget)
    m.subject_to(y[0] == 1)
    for e, (i, j) in enumerate(E):
        m.subject_to(x[e] <= y[i])
        m.subject_to(x[e] <= y[j])
    m.maximize(sum(prize[v] * y[v] for v in range(n)))

    def lazy(ctx, mod):
        xv = np.asarray(ctx.x_relaxation)[: len(E)]
        adj = {v: [] for v in range(n)}
        for e in np.flatnonzero(xv > 0.5):
            i, j = E[e]
            adj[i].append(j)
            adj[j].append(i)
        seen, cuts = set(), []
        for s in range(n):
            if s in seen or not adj[s]:
                continue
            st, comp = [s], set()
            while st:
                u = st.pop()
                if u not in comp:
                    comp.add(u)
                    st.extend(adj[u])
            seen |= comp
            if 0 in comp:
                continue
            ins = [e for e, (i, j) in enumerate(E) if i in comp and j in comp]
            for k in comp:
                cuts.append(
                    CutResult(
                        [(x[e], 1.0) for e in ins] + [(y[i], -1.0) for i in comp if i != k],
                        "<=",
                        0.0,
                    )
                )
        return cuts

    return m, lazy


# Seeds the repair fires on and whose repaired point the tree adopts. Re-measured
# 2026-12-21 (#2674) after the feasibility jump's objective sign was fixed: its
# earlier incumbent now leaves no vetoed point to repair on seeds 0, 4, 5, 6. Of
# seeds 0-23 the repair runs and is adopted on 1, 2, 3, 7-10, 12-15, 17, 20, 23,
# identically over 3 repetitions on 1, 2, 3, 8, 10, 13.
@pytest.mark.parametrize("seed", [1, 2, 8])
def test_repair_fires_is_adopted_and_keeps_the_optimum(seed):
    D, prize, budget = op(seed=seed)
    opt = hk(D, prize, budget)
    m, lazy = model(D, prize, budget)
    r = m.solve(lazy_constraints=lazy, time_limit=60)
    st = r.solver_stats
    assert st["milp_lazy/repair_attempts"] >= 1, st
    assert st["milp_lazy/repair_adopted"] >= 1, st
    # The engine's own count of offers (``incumbent_offers``) agrees with this side's.
    assert st["milp_lazy/repair_offered"] == st["milp_lazy/repair_found"]
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(opt)


def test_opt_out_runs_no_repair_and_reaches_the_same_optimum(monkeypatch):
    monkeypatch.setenv("DISCOPT_MILP_LAZY_REPAIR", "0")
    D, prize, budget = op(seed=1)  # a seed the repair fires on (see above)
    m, lazy = model(D, prize, budget)
    r = m.solve(lazy_constraints=lazy, time_limit=60)
    assert r.solver_stats["milp_lazy/repair_attempts"] == 0
    assert r.status == "optimal"
    assert r.objective == pytest.approx(hk(D, prize, budget))


def test_an_offer_the_tree_rejects_is_not_counted_as_adopted(monkeypatch):
    """The adoption counter must be able to read 0 for an offer.

    The repair sub-MIP is replaced by one that returns a point violating the
    model's rows with an unbeatable objective. The tree's row check rejects it
    before re-separating it, so it is offered and never adopted, and the solve's
    answer is untouched.
    """
    import discopt.solvers.milp_simplex as ms
    from discopt.solvers import MILPResult, SolveStatus

    real = ms.solve_milp_with_lazy_cuts

    def fake(c, *a, **kw):
        cb = kw.get("lazy_callback")
        if getattr(cb, "__name__", "") != "_separate_sub":
            return real(c, *a, **kw)
        bad = np.ones(len(c))  # every edge and city: breaks every degree row
        return MILPResult(status=SolveStatus.OPTIMAL, x=bad, objective=-1e9, bound=-1e9)

    monkeypatch.setattr(ms, "solve_milp_with_lazy_cuts", fake)
    D, prize, budget = op(seed=1)  # a seed the repair fires on (see above)
    m, lazy = model(D, prize, budget)
    r = m.solve(lazy_constraints=lazy, time_limit=60)
    st = r.solver_stats
    assert st["milp_lazy/repair_offered"] >= 1, st
    assert st["milp_lazy/repair_adopted"] == 0, st
    assert r.status == "optimal"
    assert r.objective == pytest.approx(hk(D, prize, budget))
