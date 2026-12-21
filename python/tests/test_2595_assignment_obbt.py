"""#2595: one OBBT round on each presolved assignment spec before the dive's refuter
branches (``_lp_dive._assignment_obbt``, ``DISCOPT_LP_DIVE_ASSIGNMENT_OBBT``)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from discopt import Model

pytestmark = pytest.mark.requires_highs


def _disk(c0: float) -> Model:
    """``x^2 + w^2 <= 1`` and ``x + w >= c0 + 0.01 y``, ``x, w in [0, 1]``, ``y``
    integer in ``[0, 3]``. ``x + w`` is at most ``sqrt(2) = 1.4142`` on the disk."""
    m = Model("disk")
    x = m.continuous("x", lb=0.0, ub=1.0)
    w = m.continuous("w", lb=0.0, ub=1.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * x + w * w <= 1.0)
    m.subject_to(x + w >= c0 + 0.01 * y)
    m.minimize(x)
    return m


def _engine(m: Model):
    import highspy
    from discopt._lp_dive import _KernelNodeLP, make_node_lp
    from discopt._relax.model_utils import flat_variable_bounds

    lb, ub = flat_variable_bounds(m)
    stats: dict = {}
    eng = make_node_lp(m, highspy, np.asarray(lb, float), np.asarray(ub, float), stats)
    assert isinstance(eng, _KernelNodeLP), stats
    return eng


def _assignment_box(eng, yv: int):
    lo, hi = eng.lo0.copy(), eng.hi0.copy()
    lo[2] = hi[2] = yv
    return lo, hi


def test_flag_default_on_and_opt_out(monkeypatch):
    from discopt._lp_dive import _assignment_obbt_enabled

    monkeypatch.delenv("DISCOPT_LP_DIVE_ASSIGNMENT_OBBT", raising=False)
    assert _assignment_obbt_enabled()
    monkeypatch.setenv("DISCOPT_LP_DIVE_ASSIGNMENT_OBBT", "0")
    assert not _assignment_obbt_enabled()


@pytest.mark.parametrize("flag, expected", [("1", "refuted"), ("0", "open")])
def test_obbt_refutes_an_assignment_the_branching_has_no_nodes_for(monkeypatch, flag, expected):
    """``y = 2`` needs ``x + w >= 1.42`` on the unit disk: infeasible, but neither the
    kernel's propagation nor the assignment presolve sees it. With no nodes to branch
    (both caps 0), only the OBBT round can refute it; before the change it stayed
    open."""
    import discopt._lp_dive as LD

    monkeypatch.setattr(LD, "_QUICK_REFUTE_NODES", 0)
    monkeypatch.setattr(LD, "_REDUCED_REFUTE_NODES", 0)
    monkeypatch.setenv("DISCOPT_LP_DIVE_ASSIGNMENT_OBBT", flag)
    eng = _engine(_disk(1.40))
    stats: dict = {}
    verdict, _ = LD.refute_assignment(
        eng, *_assignment_box(eng, 2), time.perf_counter() + 30.0, 0, stats
    )
    assert stats.get("assignment_presolved") == 1, stats
    assert verdict == expected, stats
    assert stats.get("assignment_obbt_refuted", 0) == (1 if flag == "1" else 0)


@pytest.mark.parametrize("yv", [0, 1])
def test_a_feasible_assignment_is_never_refuted(monkeypatch, yv):
    """``y = 0, 1`` (``x + w >= 1.40, 1.41``) have points; ON must leave them open."""
    import discopt._lp_dive as LD

    monkeypatch.setattr(LD, "_QUICK_REFUTE_NODES", 0)
    monkeypatch.setattr(LD, "_REDUCED_REFUTE_NODES", 0)
    monkeypatch.setenv("DISCOPT_LP_DIVE_ASSIGNMENT_OBBT", "1")
    eng = _engine(_disk(1.40))
    stats: dict = {}
    verdict, _ = LD.refute_assignment(
        eng, *_assignment_box(eng, yv), time.perf_counter() + 30.0, 0, stats
    )
    assert verdict != "refuted", stats
    assert stats.get("assignment_obbt_lps", 0) > 0, stats


def test_the_obbt_box_keeps_every_feasible_point():
    """The tightened box contains every sampled feasible point of the assignment."""
    from discopt._lp_dive import _assignment_obbt

    eng = _engine(_disk(1.0))
    lo, hi = _assignment_box(eng, 0)
    out = _assignment_obbt(eng, lo, hi, time.perf_counter() + 30.0, 1, {})
    assert out is not None
    nlo, nhi = out
    assert np.all(nlo >= lo - 1e-9) and np.all(nhi <= hi + 1e-9)
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(4000):
        x, w = rng.uniform(0.0, 1.0, 2)
        if x * x + w * w <= 1.0 and x + w >= 1.0:
            assert nlo[0] - 1e-6 <= x <= nhi[0] + 1e-6, (x, nlo[0], nhi[0])
            assert nlo[1] - 1e-6 <= w <= nhi[1] + 1e-6, (w, nlo[1], nhi[1])
            checked += 1
    assert checked > 500
