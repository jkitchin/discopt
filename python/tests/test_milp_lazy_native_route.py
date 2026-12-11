"""A pure linear MILP with ``lazy_constraints`` runs on the LP branch-and-cut.

Before: every such model was sent to the Python spatial tree (#748), which solves
each node as an NLP and runs NLP diving at the root. On a 100-city orienteering
problem with subtour-elimination lazy cuts it processed 3 nodes in 60 s, never
called the separator and returned no solution. The LP branch-and-cut
(``milp_simplex.solve_milp_with_lazy_cuts``, #1060/#1365) separates every
integer-feasible point the same way, at LP cost per node.

``DISCOPT_MILP_LAZY_NATIVE=0`` restores the spatial route.
"""

from __future__ import annotations

import itertools

import discopt
import numpy as np
import pytest
from discopt.callbacks import CutResult

_N = 7
_rng = np.random.default_rng(1234)
_PTS = _rng.uniform(0.0, 100.0, size=(_N, 2))
_D = np.round(np.linalg.norm(_PTS[:, None, :] - _PTS[None, :, :], axis=2))
_EDGES = list(itertools.combinations(range(_N), 2))


def _tsp_optimum() -> float:
    best = np.inf
    for perm in itertools.permutations(range(1, _N)):
        tour = (0, *perm, 0)
        best = min(best, sum(_D[tour[i], tour[i + 1]] for i in range(_N)))
    return float(best)


def _components(xv: np.ndarray) -> list[set[int]]:
    adj: dict[int, list[int]] = {i: [] for i in range(_N)}
    for e in np.flatnonzero(xv > 0.5):
        i, j = _EDGES[e]
        adj[i].append(j)
        adj[j].append(i)
    seen: set[int] = set()
    comps = []
    for s in range(_N):
        if s in seen:
            continue
        stack, comp = [s], set()
        while stack:
            u = stack.pop()
            if u not in comp:
                comp.add(u)
                stack.extend(adj[u])
        seen |= comp
        comps.append(comp)
    return comps


def _tsp(sense: str = "<="):
    """Symmetric TSP: degree-2 rows only; subtours are cut lazily.

    ``sense`` picks how the subtour cut is written: ``x(E(S)) <= |S| - 1`` or the
    equivalent ``-x(E(S)) >= 1 - |S|``, so the ``>=`` conversion is exercised.
    """
    m = discopt.Model("tsp_lazy")
    x = m.binary("x", shape=(len(_EDGES),))
    for v in range(_N):
        m.subject_to(sum(x[e] for e, (i, j) in enumerate(_EDGES) if v in (i, j)) == 2)
    m.minimize(sum(_D[i, j] * x[e] for e, (i, j) in enumerate(_EDGES)))
    log = {"calls": 0, "cuts": 0, "integral": True, "incumbents": []}

    def lazy(ctx, model):
        log["calls"] += 1
        xv = np.asarray(ctx.x_relaxation)[: len(_EDGES)]
        log["integral"] &= bool(np.all(np.abs(xv - np.round(xv)) <= 1e-6))
        log["incumbents"].append(ctx.incumbent_obj)
        cuts = []
        comps = _components(xv)
        if len(comps) > 1:
            for S in comps:
                ins = [e for e, (i, j) in enumerate(_EDGES) if i in S and j in S]
                if sense == "<=":
                    cuts.append(CutResult([(x[e], 1.0) for e in ins], "<=", len(S) - 1.0))
                else:
                    cuts.append(CutResult([(x[e], -1.0) for e in ins], ">=", 1.0 - len(S)))
        log["cuts"] += len(cuts)
        return cuts

    return m, x, lazy, log


@pytest.mark.parametrize("sense", ["<=", ">="])
def test_lazy_tsp_is_solved_on_the_lp_branch_and_cut(sense):
    m, x, lazy, log = _tsp(sense)
    r = m.solve(lazy_constraints=lazy, time_limit=60)
    assert log["calls"] > 0 and log["cuts"] > 0, log  # the separator ran and cut
    assert r.algorithm_route.startswith("native-milp-lazy"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(_tsp_optimum(), abs=1e-6)
    assert r.bound == pytest.approx(r.objective, abs=1e-6)
    xv = np.asarray(r.x["x"]).ravel()
    assert len(_components(xv)) == 1, "the published tour has a subtour"
    assert log["integral"], "the separator was handed a fractional point"
    # Every user call is accounted for: the tree's separator, the repair sub-MIPs'
    # separator (DISCOPT_MILP_LAZY_REPAIR), and the final re-check of the point.
    st = r.solver_stats
    assert (
        st["milp_lazy/separator_calls"] + st.get("milp_lazy/repair_separator_calls", 0) + 1
        == log["calls"]
    )


def test_ctx_incumbent_obj_tracks_accepted_points():
    m, x, lazy, log = _tsp()
    r = m.solve(lazy_constraints=lazy, time_limit=60)
    seen = [v for v in log["incumbents"] if v is not None]
    assert seen, "no call ever saw an incumbent"
    assert all(v >= r.objective - 1e-6 for v in seen)
    assert seen == sorted(seen, reverse=True), "incumbent_obj got worse"


def test_opt_out_restores_the_spatial_route(monkeypatch):
    monkeypatch.setenv("DISCOPT_MILP_LAZY_NATIVE", "0")
    m, x, lazy, log = _tsp()
    r = m.solve(lazy_constraints=lazy, time_limit=120)
    assert log["calls"] > 0
    assert not r.algorithm_route.startswith("native-milp-lazy"), r.algorithm_route
    assert r.objective == pytest.approx(_tsp_optimum(), abs=1e-6)


def test_equality_cut_becomes_two_rows():
    m = discopt.Model("eq_cut")
    x = m.integer("x", lb=0, ub=5)
    y = m.integer("y", lb=0, ub=5)
    m.maximize(x + 2 * y)

    def lazy(ctx, model):
        xv, yv = np.asarray(ctx.x_relaxation)[:2]
        if abs(xv - yv) > 0.5:
            return [CutResult([(x, 1.0), (y, -1.0)], "==", 0.0)]
        return []

    r = m.solve(lazy_constraints=lazy, time_limit=30)
    assert r.algorithm_route.startswith("native-milp-lazy"), r.algorithm_route
    assert r.status == "optimal"
    assert r.objective == pytest.approx(15.0)
    assert float(r.x["x"]) == pytest.approx(float(r.x["y"]))


def test_a_vetoed_box_ends_unknown_not_time_limit():
    """A separator that vetoes every point leaves nothing to publish; the search ended
    on its own, so the status names no clock."""
    m = discopt.Model("veto_all")
    x = m.binary("x", shape=(2,))
    m.maximize(x[0] + x[1])
    r = m.solve(
        lazy_constraints=lambda ctx, model: [CutResult([(x[0], 1.0)], "<=", 99.0)],
        time_limit=60,
    )
    assert r.algorithm_route.startswith("native-milp-lazy"), r.algorithm_route
    assert r.status == "unknown" and r.x is None
