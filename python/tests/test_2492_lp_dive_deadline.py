"""The LP dive ends at its published deadline (#2492).

Measured on pedigree_ex1058 at a 4.9 s dive budget: the dive returned 0.78-0.85 s
late, in two pieces. The kernel spec build reached the deadline and declined, and
``make_node_lp`` then built the Python engine anyway (0.52 s, after the deadline,
for a dive that could not use it). ``_lp_dive_scoped`` also handed ``lp_dive`` the
whole ``budget`` again after the deep-recursion worker and the context copy had
spent part of it (about 0.2 s). After both fixes: 0.03-0.06 s late.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _lp_dive as LD
from discopt import solver

pytestmark = pytest.mark.unit


def _model() -> dm.Model:
    m = dm.Model("dive_deadline")
    x = m.continuous("x", lb=0.0, ub=4.0)
    z = m.binary("z")
    m.subject_to(x * x <= 4.0 * z + 1.0)
    m.minimize((x - 2.2) ** 2 + z)
    return m


def _box(m):
    from discopt.heuristics import _box as box

    lb, ub = (np.asarray(v, float) for v in box(m))
    return lb, ub


def test_python_engine_not_built_past_the_deadline(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_DIVE_KERNEL", "0")  # straight to the Python engine
    built = []
    orig = LD._NodeLP.__init__

    def spy(self, *a, **k):
        built.append(1)
        orig(self, *a, **k)

    monkeypatch.setattr(LD._NodeLP, "__init__", spy)
    m = _model()
    lb, ub = _box(m)
    stats: dict = {}
    eng = LD.make_node_lp(m, LD.lp_engine_arg(), lb, ub, stats, deadline=time.perf_counter() - 1)
    assert eng is None and not built
    assert stats["engine_note"]
    # No deadline, or one ahead: the engine is built as before.
    assert LD.make_node_lp(m, LD.lp_engine_arg(), lb, ub, {}) is not None
    later = time.perf_counter() + 3600.0
    assert LD.make_node_lp(m, LD.lp_engine_arg(), lb, ub, {}, deadline=later) is not None
    assert len(built) == 2


def test_search_stops_when_no_engine(monkeypatch):
    monkeypatch.setattr(LD, "make_node_lp", lambda *a, **k: None)
    stats: dict = {}
    out = LD.search(_model(), time.perf_counter() + 60.0, lambda *a: None, stats=stats)
    assert out is None and stats["reason"] == "time limit"


def test_scoped_dive_gets_the_time_left_not_the_budget(monkeypatch):
    from discopt import heuristics as H

    seen: list[float] = []

    def fake(model, *, time_limit, **k):
        seen.append(time_limit)
        return H.HeuristicResult("lp_dive", "time_limit", stats={})

    monkeypatch.setattr(H, "lp_dive", fake)
    budget = 10.0
    deadline = time.perf_counter() + 2.0  # 8 s of the budget already spent
    assert solver._lp_dive_scoped(_model(), budget, deadline) is None
    assert len(seen) == 1 and 0.0 < seen[0] <= 2.0
    # A deadline already past gives a zero limit, never a negative one.
    seen.clear()
    solver._lp_dive_scoped(_model(), budget, time.perf_counter() - 1.0)
    assert seen == [0.0]
