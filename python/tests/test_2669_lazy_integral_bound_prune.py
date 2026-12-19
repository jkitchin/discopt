"""#2669: the LP branch-and-cut's lazy route prunes an integral node by its bound
before calling the user's separator.

An integral vertex whose node LP bound already meets the tree's cutoff is pruned at
import whatever the separator says, so separating it only cost a callback (and, on a
veto, a re-queue and another callback). The fractional separator already skipped such
nodes. The test checks that the gate fires (``milp_lazy/bound_pruned``), that every
separator call is made at a point that can still improve the incumbent within the
gap, and that the certified answer equals brute-force enumeration.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.callbacks import CutResult

N = 8


def _data():
    rng = np.random.default_rng(2669)
    f = rng.uniform(5.0, 15.0, N)
    w = rng.uniform(1.0, 4.0, N)
    q = rng.uniform(-3.0, 3.0, (N, N))
    q = 0.5 * (q + q.T)
    return f, w, q


def _h(y, q):
    """A nonconvex recourse cost over binaries, known only to the separator."""
    return float(40.0 + y @ q @ y)


def _brute_force():
    f, w, q = _data()
    best = np.inf
    for bits in itertools.product((0, 1), repeat=N):
        y = np.array(bits, dtype=float)
        if w @ y < 6.0:
            continue
        best = min(best, float(f @ y) + max(0.0, _h(y, q)))
    return best


def _solve():
    f, w, q = _data()
    big_m = float(np.abs(q).sum() + 40.0)
    m = dm.Model("t2669")
    y = m.binary("y", shape=(N,))
    eta = m.continuous("eta", lb=0.0, ub=big_m)
    m.minimize(dm.sum(lambda i: float(f[i]) * y[i], over=range(N)) + eta)
    m.subject_to(dm.sum(lambda i: float(w[i]) * y[i], over=range(N)) >= 6.0)
    calls = {"n": 0, "not_improving": 0}

    def sep(ctx, model):
        calls["n"] += 1
        xr = np.asarray(ctx.x_relaxation).ravel()
        yh = np.round(xr[:N])
        eta_h = float(xr[N])
        cand = float(f @ yh) + eta_h
        inc = ctx.incumbent_obj
        if inc is not None and cand >= inc + 1e-6 * max(1.0, abs(inc)):
            calls["not_improving"] += 1
        need = max(0.0, _h(yh, q))
        if eta_h >= need - 1e-7:
            return []
        # No-good cut, valid for binary y: eta >= need - M * hamming(y, yh).
        terms = [(eta, 1.0)]
        rhs = need
        for i in range(N):
            if yh[i] > 0.5:
                terms.append((y[i], -big_m))
                rhs -= big_m
            else:
                terms.append((y[i], big_m))
        return [CutResult(terms=terms, sense=">=", rhs=rhs)]

    r = m.solve(lazy_constraints=sep, time_limit=120)
    return r, calls


@pytest.fixture(scope="module")
def solved():
    return _solve()


def test_route_is_the_native_lazy_branch_and_cut(solved):
    r, _ = solved
    assert (r.algorithm_route or "").startswith("native-milp-lazy")


def test_answer_matches_enumeration(solved):
    r, _ = solved
    assert r.status == "optimal"
    assert r.objective == pytest.approx(_brute_force(), rel=1e-6, abs=1e-6)
    assert r.bound <= r.objective + 1e-6


def test_the_gate_fires(solved):
    r, calls = solved
    stats = r.solver_stats or {}
    assert "milp_lazy/bound_pruned" in stats
    assert stats["milp_lazy/bound_pruned"] > 0
    assert calls["n"] > 0


def test_no_separator_call_at_a_point_above_the_incumbent(monkeypatch):
    # The tree's cutoff is at or below the incumbent, so with the gate no integral
    # vertex of the tree at or above the incumbent reaches the separator. The repair
    # heuristic's sub-MIPs (``DISCOPT_MILP_LAZY_REPAIR``) call the separator on their
    # own points and are switched off here; measured, every such call on this model
    # came from them (188 of 1046 with them on, 0 of 349 with them off).
    monkeypatch.setenv("DISCOPT_MILP_LAZY_REPAIR", "0")
    r, calls = _solve()
    assert r.status == "optimal"
    assert r.objective == pytest.approx(_brute_force(), rel=1e-6, abs=1e-6)
    assert calls["n"] > 0
    assert calls["not_improving"] == 0, calls


def test_route_string_counts_repair_calls_and_prunes(solved):
    r, calls = solved
    route = r.algorithm_route or ""
    stats = r.solver_stats or {}
    assert f"{int(stats['milp_lazy/separator_calls'])} separator calls" in route
    assert f"{int(stats['milp_lazy/repair_separator_calls'])} more in repair sub-MIPs" in route
    assert f"{int(stats['milp_lazy/bound_pruned'])} pruned by bound" in route
