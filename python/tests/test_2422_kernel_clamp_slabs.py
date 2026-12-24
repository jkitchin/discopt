"""#2422: the clamp-and-slab cover that admits an open-box model to the native kernel.

``DISCOPT_KERNEL_CLAMP_SLABS`` (default ON) runs the kernel on the box clamped at ``+-1e3`` and
keeps the run only when every slab outside the clamp has a rigorous floor at or
above the kernel's dual bound (``_relax/clamp_slabs.py``). These tests pin the cover
geometry, the acceptance rule in both directions, and a whole solve each way: one
whose optimum is inside the clamp (accepted, kernel route) and one whose optimum is
outside it (refused, the Python tree finds it).
"""

from __future__ import annotations

import collections
from types import SimpleNamespace

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt._relax.clamp_slabs import (
    CLAMP_HALF_WIDTH,
    clamped_box,
    open_sides,
    relaxation_floor,
    slab_box,
    slab_floor,
)

pytestmark = pytest.mark.smoke

INF = float("inf")


@pytest.fixture(autouse=True)
def _clamp_route_only(monkeypatch):
    """This file tests the clamp cover. The #2610 sublevel box runs before it and
    would solve these models first, so it is pinned off."""
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_BOX", "0")


def _model(shift: float, lb: float = 0.0):
    """``min (x - shift)^2 + x*y``, ``x >= lb`` open above, ``y in [1, 2]``.

    The bilinear term has no envelope on the open box, so the producer declines it.
    Optimum: ``x = max(lb, shift - y/2)`` with ``y = 1`` when ``shift`` is large
    (``2999.75`` at ``shift = 3000``), and ``0`` at ``x = 0`` when ``shift = 0``.
    """
    m = dm.Model(f"clamp_slab_{shift:g}")
    x = m.continuous("x", lb=lb, ub=INF)
    y = m.continuous("y", lb=1.0, ub=2.0)
    m.minimize((x - shift) ** 2 + x * y)
    return m


def test_cover_geometry():
    lb = np.array([0.0, -INF, -INF, 5.0, 2000.0])
    ub = np.array([INF, 3.0, INF, 6.0, INF])
    sides = open_sides(lb, ub)
    assert sorted(sides) == [(0, "hi"), (1, "lo"), (2, "hi"), (2, "lo"), (4, "hi")]
    lb_c, ub_c = clamped_box(lb, ub)
    assert np.all(np.isfinite(lb_c)) and np.all(np.isfinite(ub_c))
    assert np.all(lb_c <= ub_c)
    # A finite side is never moved; an open one is at +-C, or C past the other side.
    assert lb_c[0] == 0.0 and ub_c[0] == CLAMP_HALF_WIDTH
    assert lb_c[1] == -CLAMP_HALF_WIDTH and ub_c[1] == 3.0
    assert lb_c[4] == 2000.0 and ub_c[4] == 2000.0 + CLAMP_HALF_WIDTH
    # Every slab shares its clamp face, so clamp + slabs cover the original box.
    n_checked = 0
    for col, side in sides:
        lo, hi = slab_box(lb, ub, lb_c, ub_c, col, side)
        if side == "hi":
            assert lo[col] == ub_c[col] and hi[col] == INF
        else:
            assert hi[col] == lb_c[col] and lo[col] == -INF
        others = np.arange(lb.size) != col
        assert np.array_equal(lo[others], lb[others]) and np.array_equal(hi[others], ub[others])
        n_checked += 1
    assert n_checked == 5


def test_slab_floor_values():
    """The slab ``x >= 1e3`` of the shift-0 model has floor ``>= 1e6`` (x^2 there);
    of the shift-3000 model it lies below the clamped root floor, so it is refused."""
    lb, ub = np.array([0.0, 1.0]), np.array([INF, 2.0])
    m0 = _model(0.0)
    f0 = slab_floor(m0, lb, ub, screen=relaxation_floor(m0, *clamped_box(lb, ub)))
    assert f0 is not None and f0 >= 1e6 - 1.0

    m3 = _model(3000.0)
    stats: collections.Counter = collections.Counter()
    screen = relaxation_floor(m3, *clamped_box(lb, ub))
    assert screen is not None and screen > 2999.75  # the clamp excludes the optimum
    assert slab_floor(m3, lb, ub, screen=screen, stats=stats) is None
    assert stats["slab_unprovable"] == 1


def _fake_kernel(status: str, bound, seen=None, x=None, objective=None):
    def run(lb_c, ub_c, time_limit):
        if seen is not None:
            seen.append((np.array(lb_c), np.array(ub_c), time_limit))
        return SimpleNamespace(status=status, bound=bound, x=x, objective=objective)

    return run


@pytest.mark.parametrize(
    "status,bound,accepted",
    [
        ("optimal", 0.0, True),  # b_K far below the slab floor (>= 1e6)
        ("time_limit", 5e5, False),  # sound, but uncertified on half the budget
        ("optimal", 2e6, False),  # b_K above the slab floor: the slab may hold better
        ("time_limit", None, False),  # no kernel bound to compare
        ("infeasible", None, False),  # the slab is not proven empty
    ],
)
def test_acceptance_rule(status, bound, accepted):
    m = _model(0.0)
    lb, ub = np.array([0.0, 1.0]), np.array([INF, 2.0])
    S.KERNEL_CLAMP_SLAB_STATS.clear()
    res = S._try_native_kernel_clamped(m, lb, ub, 2, 0.0, INF, None, _fake_kernel(status, bound))
    assert (res is not None) == accepted
    assert S.KERNEL_CLAMP_SLAB_STATS["accepted"] == int(accepted)
    assert S.KERNEL_CLAMP_SLAB_STATS["slab_lp"] == 1


@pytest.mark.parametrize(
    "status,bound,objective,handed_on",
    [
        ("time_limit", 5e5, 3.0, True),  # discarded, holds an incumbent: hand it on
        ("time_limit", 5e5, None, False),  # discarded, no incumbent
        ("optimal", 0.0, 0.0, False),  # accepted: the run is the result
    ],
)
def test_discarded_run_hands_its_incumbent_on(status, bound, objective, handed_on):
    """#2421: a clamped run the cover discards keeps its incumbent for the Python
    tree (a point of the clamped box is a point of the original box)."""
    m = _model(0.0)
    lb, ub = np.array([0.0, 1.0]), np.array([INF, 2.0])
    x = {"x": 1.5, "y": 1.0} if objective is not None else None
    discard: dict = {}
    S.KERNEL_CLAMP_SLAB_STATS.clear()
    S._try_native_kernel_clamped(
        m,
        lb,
        ub,
        2,
        0.0,
        INF,
        None,
        _fake_kernel(status, bound, x=x, objective=objective),
        discard=discard,
    )
    assert ("x" in discard) == handed_on
    assert S.KERNEL_CLAMP_SLAB_STATS["incumbent_handed_on"] == int(handed_on)
    if handed_on:
        assert discard["x"] == x


def test_clamped_run_box_and_budget():
    """The rerun gets the clamped box and half of the remaining budget."""
    import time

    m = _model(0.0)
    lb, ub = np.array([0.0, 1.0]), np.array([INF, 2.0])
    seen: list = []
    t0 = time.perf_counter()
    S._try_native_kernel_clamped(
        m, lb, ub, 2, t0, 100.0, t0 + 100.0, _fake_kernel("optimal", 0.0, seen)
    )
    assert len(seen) == 1
    lb_c, ub_c, limit = seen[0]
    assert np.array_equal(lb_c, [0.0, 1.0]) and np.array_equal(ub_c, [CLAMP_HALF_WIDTH, 2.0])
    spent = time.perf_counter() - t0
    assert 50.0 <= limit <= spent + 50.0


def test_gate_lps_do_not_get_the_whole_solve(monkeypatch):
    """#2893: the screen and slab LPs share a capped slice of the remaining budget. With
    the solve deadline as their only limit one screen LP took 19.8 of pinene50's last 20 s."""
    import time

    from discopt._relax import clamp_slabs

    limits: list = []
    real = clamp_slabs.relaxation_floor

    def spy(*a, time_limit=None, **k):
        limits.append(time_limit)
        return real(*a, time_limit=time_limit, **k)

    monkeypatch.setattr(clamp_slabs, "relaxation_floor", spy)
    m = _model(0.0)
    lb, ub = np.array([0.0, 1.0]), np.array([INF, 2.0])
    for total, cap in ((20.0, 2.0), (3600.0, 3.0)):
        limits.clear()
        t0 = time.perf_counter()
        S._try_native_kernel_clamped(
            m, lb, ub, 2, t0, total, t0 + total, _fake_kernel("optimal", 0.0)
        )
        assert len(limits) == 2  # the screen and one slab
        assert all(0.0 < x <= cap for x in limits)


def test_whole_solve_optimum_inside_clamp(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_CLAMP_SLABS", "1")
    S.KERNEL_CLAMP_SLAB_STATS.clear()
    r = _model(0.0).solve(time_limit=60)
    assert S.KERNEL_CLAMP_SLAB_STATS["accepted"] == 1
    assert r.status == "optimal"
    assert r.algorithm_route.startswith("native-spatial")
    assert abs(r.objective) <= 1e-6 and r.bound <= r.objective + 1e-9


def test_whole_solve_optimum_outside_clamp(monkeypatch):
    """The optimum ``x = 2999.5`` is outside ``x <= 1e3``: the cover must refuse the
    clamped run (its bound there is >= 4e6), and the Python tree must find 2999.75."""
    monkeypatch.setenv("DISCOPT_KERNEL_CLAMP_SLABS", "1")
    S.KERNEL_CLAMP_SLAB_STATS.clear()
    r = _model(3000.0).solve(time_limit=60)
    assert S.KERNEL_CLAMP_SLAB_STATS["fired"] == 1
    assert S.KERNEL_CLAMP_SLAB_STATS["accepted"] == 0
    assert r.status == "optimal"
    assert r.objective == pytest.approx(2999.75, abs=1e-4)
    assert r.bound <= 2999.75 + 1e-4


def test_clamped_rerun_takes_the_callers_nlp_options(monkeypatch):
    """#2421 review, defect 3: the clamped rerun forwarded every argument except
    ``nlp_options``, so the clamped kernel's NLP solves ignored the caller's
    ``ipopt_options``."""
    monkeypatch.setenv("DISCOPT_KERNEL_CLAMP_SLABS", "1")
    orig = S._try_native_spatial_kernel
    seen: list = []

    def spy(*a, **kw):
        seen.append(kw.get("nlp_options"))
        return orig(*a, **kw)

    monkeypatch.setattr(S, "_try_native_spatial_kernel", spy)
    S.KERNEL_CLAMP_SLAB_STATS.clear()
    opts = {"tol": 1e-9}
    r = _model(0.0).solve(time_limit=60, ipopt_options=opts)
    assert S.KERNEL_CLAMP_SLAB_STATS["accepted"] == 1, dict(S.KERNEL_CLAMP_SLAB_STATS)
    assert len(seen) == 2, seen  # the open-box call, then the clamped rerun
    assert seen == [opts, opts], seen
    assert r.status == "optimal"


def test_default_on(monkeypatch):
    monkeypatch.delenv("DISCOPT_KERNEL_CLAMP_SLABS", raising=False)
    assert S._kernel_clamp_slabs_enabled()


def test_opt_out_is_inert(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_CLAMP_SLABS", "0")
    S.KERNEL_CLAMP_SLAB_STATS.clear()
    r = _model(0.0).solve(time_limit=60)
    assert sum(S.KERNEL_CLAMP_SLAB_STATS.values()) == 0
    assert r.algorithm_route.startswith("spatial-bb")


def test_the_screen_lp_is_bounded_by_the_solve_deadline(monkeypatch):
    """#2469: the clamped box's screen LP gets the time left to the solve deadline,
    as every slab LP does; past the deadline it is not started."""
    import time

    from discopt._relax import clamp_slabs

    m = _model(0.0)
    lb, ub = np.array([0.0, 1.0]), np.array([INF, 2.0])
    seen: list = []
    real = clamp_slabs.relaxation_floor

    def spy(model, lo, hi, *, time_limit=None):
        seen.append(time_limit)
        return real(model, lo, hi, time_limit=time_limit)

    monkeypatch.setattr(clamp_slabs, "relaxation_floor", spy)
    t0 = time.perf_counter()
    S._try_native_kernel_clamped(m, lb, ub, 2, t0, 100.0, t0 + 100.0, _fake_kernel("optimal", 0.0))
    assert seen, "the screen LP never ran"
    assert seen[0] is not None and 0.0 < seen[0] <= 100.0, seen
    seen.clear()
    res = S._try_native_kernel_clamped(
        m, lb, ub, 2, t0 - 200.0, 100.0, t0 - 100.0, _fake_kernel("optimal", 0.0)
    )
    assert res is None and seen == [], "an LP was started past the deadline"
