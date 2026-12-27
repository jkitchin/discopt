"""#2610: a finite box around ``{x : f(x) <= U}`` admits an open-box model to the kernel.

``DISCOPT_KERNEL_SUBLEVEL_BOX`` (``solver._try_native_kernel_sublevel``,
``_relax/sublevel_box.py``). These tests pin the property everything rests on (no
feasible point at or below the cutoff is outside the box), each rule that closes a
side, the acceptance rule in both directions, and whole solves.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt._relax.sublevel_box import SublevelSetEmpty, sublevel_box
from discopt.modeling.core import SolveResult

pytestmark = pytest.mark.smoke

INF = float("inf")


def _free(m, *names):
    return [m.continuous(n, lb=-INF, ub=INF) for n in names]


def _coercive(maximize=False):
    """``2x^2 - 1.05x^4 + x^6/6 + xy + y^2``: terms of both signs, so interval
    arithmetic gives no bound over an open box; the separable minorant does."""
    m = dm.Model("coercive")
    x, y = _free(m, "x", "y")
    f = 2 * x**2 - 1.05 * x**4 + (1 / 6) * x**6 + x * y + y**2
    (m.maximize if maximize else m.minimize)(-1 * f if maximize else f)
    return m, lambda p: 2 * p[0] ** 2 - 1.05 * p[0] ** 4 + p[0] ** 6 / 6 + p[0] * p[1] + p[1] ** 2


def _wells():
    """``-1/((x-4)^2+(y-4)^2+0.1) - 1/((x-1)^2+(y-1)^2+0.2)``: tends to 0 at infinity,
    so only a tail's floor against a negative cutoff bounds it (the slab rule)."""
    m = dm.Model("wells")
    x, y = _free(m, "x", "y")
    m.minimize(-1 / ((x - 4) ** 2 + (y - 4) ** 2 + 0.1) - 1 / ((x - 1) ** 2 + (y - 1) ** 2 + 0.2))
    return (
        m,
        lambda p: (
            -1 / ((p[0] - 4) ** 2 + (p[1] - 4) ** 2 + 0.1)
            - 1 / ((p[0] - 1) ** 2 + (p[1] - 1) ** 2 + 0.2)
        ),
    )


def _epigraph():
    """``min t`` with ``|x - 10| <= t`` and ``y == x**2``: the feasible set is unbounded
    in every column; ``t <= U`` bounds them all (``ex7_3_4``'s shape)."""
    m = dm.Model("epigraph")
    t, x, y = _free(m, "t", "x", "y")
    m.minimize(t)
    m.subject_to(x - 10 <= t)
    m.subject_to(10 - x <= t)
    m.subject_to(y == x**2)
    return m


@pytest.mark.parametrize(
    "build,cutoff,bounded",
    [
        (_coercive, 0.5, True),
        (_coercive, 40.0, True),
        (lambda: _coercive(maximize=True), 0.5, True),
        (_wells, -0.5, True),
        # f < 0 everywhere, so f <= 0 is the whole plane: nothing may be closed.
        (_wells, 0.0, False),
    ],
)
def test_box_holds_every_point_below_the_cutoff(build, cutoff, bounded):
    m, f = build()
    open_box = np.full(2, -INF), np.full(2, INF)
    lb, ub = sublevel_box(m, *open_box, cutoff)
    rng = np.random.default_rng(2610)
    pts = np.concatenate([rng.uniform(-s, s, (4000, 2)) for s in (3.0, 30.0, 3000.0)])
    below = np.array([p for p in pts if f(p) <= cutoff])
    assert below.shape[0] > 0
    assert np.all(below >= lb) and np.all(below <= ub)
    if bounded:
        assert np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))
    else:
        assert np.all(np.isinf(lb)) and np.all(np.isinf(ub))


def test_epigraph_columns_are_bounded_by_the_objective():
    m = _epigraph()
    lb, ub = sublevel_box(m, np.full(3, -INF), np.full(3, INF), 2.0)
    assert np.all(np.isfinite(lb)) and np.all(np.isfinite(ub))
    # {t <= 2}: x in [8, 12], y in [64, 144].
    assert lb[1] <= 8.0 and ub[1] >= 12.0 and lb[2] <= 64.0 and ub[2] >= 144.0
    assert ub[1] - lb[1] < 4.1


def test_a_side_the_cutoff_does_not_close_stays_open():
    """``y`` is free in the feasible set at any objective value."""
    m = dm.Model("ray")
    x, y = _free(m, "x", "y")
    m.minimize(x**2)
    m.subject_to(x * y <= 1)
    lb, ub = sublevel_box(m, np.full(2, -INF), np.full(2, INF), 1.0)
    assert np.isfinite(lb[0]) and np.isfinite(ub[0])
    assert lb[1] == -INF and ub[1] == INF


def test_an_impossible_cutoff_raises():
    m = dm.Model("square")
    (x,) = _free(m, "x")
    m.minimize(x**2)
    with pytest.raises(SublevelSetEmpty):
        sublevel_box(m, np.array([-INF]), np.array([INF]), -1.0)


def _run(monkeypatch, status, objective, bound, incumbent=1.0):
    """The acceptance rule on a fake kernel run, with a held incumbent of 1.0."""
    monkeypatch.setattr(S, "_open_box_held_value", lambda *a, **k: incumbent)
    monkeypatch.setattr(S, "_open_box_searched_value", lambda *a, **k: None)
    m = _epigraph()
    seen: list = []

    def rerun(lb, ub, limit, *model, _stall=None):
        seen.append((lb, ub, limit))
        x = None if objective is None else {"t": objective, "x": 10.0, "y": 100.0}
        return SimpleNamespace(
            status=status, objective=objective, bound=bound, bound_valid=bound is not None, x=x
        )

    discard: dict = {}
    S.KERNEL_SUBLEVEL_BOX_STATS.clear()
    ran, res = S._try_native_kernel_sublevel(
        m,
        np.full(3, -INF),
        np.full(3, INF),
        3,
        0.0,
        INF,
        None,
        rerun,
        gap_tolerance=1e-4,
        discard=discard,
    )
    return ran, res, seen, discard


@pytest.mark.parametrize(
    "status,objective,bound,accepted",
    [
        ("optimal", 0.0, 0.0, True),
        # Certified on the box, but its value is above the cutoff: a point outside the
        # box may be better, so the certificate does not carry over.
        ("optimal", 5.0, 5.0, False),
        ("optimal", 0.0, 5.0, False),
        ("time_limit", 0.5, 0.0, False),
        ("optimal", None, 0.0, False),
    ],
)
def test_acceptance_rule(monkeypatch, status, objective, bound, accepted):
    ran, res, seen, discard = _run(monkeypatch, status, objective, bound)
    assert ran and len(seen) == 1
    assert np.all(np.isfinite(seen[0][0])) and np.all(np.isfinite(seen[0][1]))
    assert (res is not None) == accepted
    assert S.KERNEL_SUBLEVEL_BOX_STATS["accepted"] == int(accepted)
    if status == "time_limit":
        assert discard["x"]["t"] == objective


@pytest.mark.parametrize(
    "status,objective,bound,capped",
    [
        ("time_limit", 0.5, 0.25, False),
        ("time_limit", None, -3.0, False),
        # Points outside the box are only known to be above the cutoff.
        ("time_limit", 5.0, 4.0, True),
        ("optimal", 5.0, 5.0, True),
    ],
)
def test_uncertified_run_hands_on_the_bound_of_the_whole_problem(
    monkeypatch, status, objective, bound, capped
):
    _, res, _, discard = _run(monkeypatch, status, objective, bound)
    assert res is None
    if capped:
        assert 1.0 <= discard["bound"] <= 1.0 + 1e-3  # the incumbent plus the gap slack
    else:
        assert discard["bound"] == bound


def _result(status="feasible", objective=10.0, bound=2.0):
    x = None if objective is None else {"x": np.array([0.0])}
    return SolveResult(status=status, objective=objective, bound=bound, x=x)


def _merge(res, bound, is_max=False):
    return S._merge_kernel_bound(res, bound, is_max, 1e-4, 1e-6)


def test_merge_takes_the_tighter_bound_in_both_senses():
    r = _merge(_result(), 6.0)
    assert r.bound == 6.0 and r.bound_valid and r.status == "feasible"
    assert r.gap == pytest.approx(0.4)
    assert _merge(_result(), 1.0).bound == 2.0
    assert _merge(_result(bound=50.0), 12.0, is_max=True).bound == 12.0
    assert _merge(_result(bound=50.0), 60.0, is_max=True).bound == 50.0
    assert _merge(_result("time_limit", None, None), 6.0).bound == 6.0


def test_merge_certifies_only_a_closed_gap_and_refuses_a_crossing():
    r = _merge(_result(), 10.0 - 1e-5)
    assert r.status == "optimal" and r.gap_certified and r.bound <= r.objective
    S.KERNEL_SUBLEVEL_BOX_STATS.clear()
    r = _merge(_result(), 11.0)
    assert r.status == "feasible" and r.bound == 2.0
    assert S.KERNEL_SUBLEVEL_BOX_STATS["bound_crossed"] == 1
    for status in ("infeasible", "unbounded", "error"):
        r = _merge(_result(status, None, None), 6.0)
        assert r.status == status and r.bound is None


@pytest.mark.parametrize("maximize", [False, True])
def test_whole_solve_reports_the_carried_bound(monkeypatch, maximize):
    """A kernel run that ends uncertified: the solve goes on in the Python tree and its
    result carries the proved bound. A nested solve must not pass its own out."""
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_BOX", "1")
    proved = 1e-3 if maximize else -1e-3  # the optimum is 0
    calls: list = []

    def uncertified(*a, discard=None, **k):
        calls.append(1)
        discard["bound"] = proved
        return True, None

    monkeypatch.setattr(S, "_try_native_kernel_sublevel", uncertified)
    S.KERNEL_SUBLEVEL_BOX_STATS.clear()
    m, _ = _coercive(maximize)
    r = m.solve(time_limit=60, max_nodes=1)
    assert calls and r.algorithm_route.startswith("spatial-bb")
    assert r.bound is not None and r.bound_valid
    assert (r.bound <= proved) if maximize else (r.bound >= proved)
    assert (r.bound >= 0.0) if maximize else (r.bound <= 0.0)

    @S._carries_kernel_bound
    def outer():
        @S._carries_kernel_bound
        def inner():
            S._KERNEL_CARRIED_BOUND.get().update(
                bound=6.0, is_max=False, gap_tolerance=1e-4, abs_gap_tol=1e-6
            )
            return _result()

        assert inner().bound == 6.0
        return _result()

    assert outer().bound == 2.0


def test_no_incumbent_no_run(monkeypatch):
    ran, res, seen, _ = _run(monkeypatch, "optimal", 0.0, 0.0, incumbent=None)
    assert not ran and res is None and not seen
    assert S.KERNEL_SUBLEVEL_BOX_STATS["no_seed"] == 1


@pytest.mark.parametrize("maximize", [False, True])
def test_whole_solve_coercive(monkeypatch, maximize):
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_BOX", "1")
    S.KERNEL_SUBLEVEL_BOX_STATS.clear()
    m, _ = _coercive(maximize)
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert S.KERNEL_SUBLEVEL_BOX_STATS["accepted"] == 1
    assert abs(r.objective) <= 1e-6
    assert "native-spatial" in r.algorithm_route


def test_whole_solve_runs_the_posed_model(monkeypatch):
    """The factorable rewrite expands the squares; on it the kernel's bound does not
    leave the root value (-15 here). The posed model certifies in a few nodes."""
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_BOX", "1")
    S.KERNEL_SUBLEVEL_BOX_STATS.clear()
    m, f = _wells()
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert S.KERNEL_SUBLEVEL_BOX_STATS["posed_model"] == 1
    assert S.KERNEL_SUBLEVEL_BOX_STATS["accepted"] == 1
    grid = np.linspace(3.9, 4.1, 401)
    best = min(f((a, b)) for a in grid for b in grid)
    assert r.bound <= best + 1e-9
    assert abs(r.objective - best) <= 1e-3 * abs(best)


def test_flag_off_does_not_fire(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_BOX", "0")
    S.KERNEL_SUBLEVEL_BOX_STATS.clear()
    m, _ = _coercive()
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    assert not S.KERNEL_SUBLEVEL_BOX_STATS


def _searched(monkeypatch, *, value, left, limit=30.0, finite=True, kernel_obj=None):
    """One route call whose only feasible point comes from a (faked) seed search."""
    calls: list = []
    point = np.array([value, 10.0, 100.0]) if value is not None else None

    def search(*a, **k):
        calls.append(1)
        return value, point

    for name in ("_native_kernel_early_seed", "_native_kernel_trivial_seed"):
        monkeypatch.setattr(S, name, lambda *a, **k: None)
    monkeypatch.setattr(S, "_native_kernel_seed", search)
    if not finite:
        import discopt._relax.sublevel_box as B

        monkeypatch.setattr(B, "sublevel_box", lambda model, lb, ub, *a, **k: (lb, ub))

    def rerun(*a, **k):
        return SimpleNamespace(
            status="time_limit",
            objective=kernel_obj,
            bound=0.0,
            bound_valid=True,
            x={"t": kernel_obj, "x": 10.0, "y": 100.0},
        )

    discard: dict = {}
    S.KERNEL_SUBLEVEL_BOX_STATS.clear()
    m = _epigraph()
    names = [v.name for v in m._variables]
    now = time.perf_counter()
    ran, _ = S._try_native_kernel_sublevel(
        m,
        np.full(3, -INF),
        np.full(3, INF),
        3,
        now + left - limit,
        limit,
        now + left,
        rerun,
        gap_tolerance=1e-4,
        discard=discard,
    )
    return ran, calls, discard, names


def test_a_late_seed_search_is_not_started(monkeypatch):
    """Nor is the producer asked: its build took the Python tree's last second."""
    import discopt._relax.spatial_producer as producer

    def build(*a, **k):
        raise AssertionError("the producer ran")

    monkeypatch.setattr(producer, "build_spatial_kernel_spec", build)
    ran, calls, discard, _ = _searched(monkeypatch, value=1.0, left=10.0)
    assert not ran and not calls and not discard
    assert S.KERNEL_SUBLEVEL_BOX_STATS["search_late"] == 1


@pytest.mark.parametrize("left", [1.0, 29.0])
def test_no_seed_search_under_deterministic(left):
    """Only a clock bounds the search; the time left must not decide the route."""
    from discopt.solver_tuning import SolverTuning, reset_current, set_current

    token = set_current(SolverTuning(deterministic=True))
    try:
        assert S._open_box_search_is_late(time.perf_counter() + left, 30.0)
    finally:
        reset_current(token)
    assert S._open_box_search_is_late(time.perf_counter() + left, 30.0) is (left == 1.0)


def test_the_slab_rule_stops_at_its_lp_cap(monkeypatch):
    """Ten sides no LP can close: the pass gives up instead of pricing all 40 slabs."""
    import discopt._relax.sublevel_box as B

    calls: list = []
    monkeypatch.setattr(B, "relaxation_floor", lambda *a, **k: calls.append(1))
    m = dm.Model("rays")
    x = _free(m, *[f"x{i}" for i in range(10)])
    m.minimize(sum(x[i] * x[i + 1] for i in range(9)))
    lb, ub = sublevel_box(m, np.full(10, -INF), np.full(10, INF), 1.0)
    assert len(calls) == B._MAX_SLAB_LPS
    assert not np.isfinite(lb).all()


def test_searched_point_is_handed_on_when_the_box_stays_open(monkeypatch):
    ran, calls, discard, names = _searched(monkeypatch, value=1.0, left=29.0, finite=False)
    assert not ran and calls and S.KERNEL_SUBLEVEL_BOX_STATS["box_open"] == 1
    assert [float(np.ravel(discard["x"][n])[0]) for n in names] == [1.0, 10.0, 100.0]


@pytest.mark.parametrize("kernel_obj,kept", [(0.5, 0.5), (5.0, 1.0)])
def test_the_better_of_searched_and_kernel_point_is_handed_on(monkeypatch, kernel_obj, kept):
    ran, _, discard, names = _searched(monkeypatch, value=1.0, left=29.0, kernel_obj=kernel_obj)
    assert ran and S.KERNEL_SUBLEVEL_BOX_STATS["kernel_uncertified"] == 1
    assert float(np.ravel(discard["x"][names[0]])[0]) == kept


def test_default_on_with_an_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_KERNEL_SUBLEVEL_BOX", raising=False)
    assert S._kernel_sublevel_box_enabled()
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_BOX", "0")
    assert not S._kernel_sublevel_box_enabled()


@pytest.mark.parametrize("keep", ["0", "1"])
@pytest.mark.parametrize("limit", [6, 600])
def test_only_the_open_box_route_stops_a_stalled_kernel(monkeypatch, limit, keep):
    """The route passes the stall time; no other kernel run does. It is a share of half
    the budget, capped: a share alone costs minutes at a long limit. The run's own limit is
    that half, or all of the budget when the run may keep it (#2892)."""
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_KEEP", keep)
    half = S._KERNEL_CLAMP_BUDGET_FRAC if keep == "1" else 1.0
    from discopt import _rust

    stalls: list = []
    real = _rust.solve_spatial_tree_py

    def spy(*a, **k):
        if "stall_time_s" in k:
            stalls.append((k["stall_time_s"], k["time_limit_s"]))
        return real(*a, **k)

    monkeypatch.setattr(_rust, "solve_spatial_tree_py", spy)
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_BOX", "1")
    m, _ = _coercive()
    assert m.solve(time_limit=limit).gap_certified
    assert stalls
    for stall, tree_limit in stalls:
        share = S._KERNEL_SUBLEVEL_STALL_FRAC * half * tree_limit
        assert stall == pytest.approx(min(share, S._KERNEL_SUBLEVEL_STALL_MAX_S))
        assert (stall < share) is (limit == 600)
    stalls.clear()
    b = dm.Model("boxed")
    x = b.continuous("x", lb=-2, ub=2)
    y = b.continuous("y", lb=-2, ub=2)
    b.minimize(x * y + x**4 - y**2)
    assert b.solve(time_limit=30).gap_certified and not stalls
