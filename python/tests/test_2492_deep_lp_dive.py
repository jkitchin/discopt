"""#2492: the LP dive after the heuristics-first phase gets the phase's recursion headroom.

A model deeper than ``solver._DEEP_SOLVE_DEPTH_GATE`` never gets the concurrent dive
(a plain thread has the default stack), so its dive runs after the phase. The phase
itself ran on the deep-recursion worker; the dive did not, and on pedigree_ex1058
(depth 289441) it raised ``RecursionError`` in ``milp_relaxation._collect_affine_powers``
on every solve (``performance-plan.md`` section 183).
"""

from __future__ import annotations

import sys
import time

import discopt.modeling as dm
import discopt.solver as S
from discopt._relax.factorable_reform import _max_expr_node_count

_DEEP = 5000  # recursion depth the fake dive needs: 5x CPython's default limit


def _chain_model(n: int):
    m = dm.Model(f"chain{n}")
    x = m.continuous("x", shape=(n,), lb=0.0, ub=1.0)
    y = m.integer("y", lb=0, ub=3)
    e = x[0] * y
    for i in range(1, n):
        e = e + x[i] * x[i - 1]
    m.subject_to(e >= 1.0)
    m.minimize(e + y)
    return m


def _recurse(k: int) -> int:
    return 0 if k == 0 else 1 + _recurse(k - 1)


def _fake_dive(seen: list):
    def fake(model, budget, deadline, stop=None, threads=4, **kw):
        seen.append(sys.getrecursionlimit())
        assert _recurse(_DEEP) == _DEEP  # what a deep model's relaxation walk needs
        return model, 1.0, "lp_dive"

    return fake


def test_a_deep_models_dive_runs_with_the_phases_headroom(monkeypatch):
    m = _chain_model(400)
    assert _max_expr_node_count(m) > S._DEEP_SOLVE_DEPTH_GATE
    seen: list = []
    monkeypatch.setattr(S, "_lp_dive_scoped", _fake_dive(seen))
    out = S._lp_dive_point(m, 12.0, time.perf_counter())
    assert out is not None and out[2] == "lp_dive"
    assert seen and seen[0] > _DEEP


def test_a_shallow_models_dive_runs_inline(monkeypatch):
    m = _chain_model(3)
    assert _max_expr_node_count(m) <= S._DEEP_SOLVE_DEPTH_GATE
    seen: list = []

    def fake(model, budget, deadline, stop=None, threads=4, **kw):
        seen.append(sys.getrecursionlimit())
        return None

    monkeypatch.setattr(S, "_lp_dive_scoped", fake)
    assert S._lp_dive_point(m, 12.0, time.perf_counter()) is None
    assert seen == [sys.getrecursionlimit()]
