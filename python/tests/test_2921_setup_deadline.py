"""#2921: a ``time_limit`` that runs out before any solver ran ends the solve there.

``Model.solve`` walks the whole model many times before its search, and none of the walks
knew the limit: ``acopf_caseactivsg70k_qcqp`` ran 218 s of a 30 s limit and then reported
that no engine had started. The walks now poll ``discopt._setup_clock``.

What must hold: the solve stops soon after the limit, wherever in the set-up that is; it
never stops once there is a point to lose, on a small model, or for an engine the caller
chose; and the caller's model is as it was.
"""

from __future__ import annotations

import time
import types

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _early_primal, _setup_clock
from discopt import solver as _solver


def _chain(n):
    """``n`` curved equalities that no trivial point meets."""
    m = dm.Model("chain")
    x = m.continuous("x", shape=(n + 1,), lb=-5.0, ub=5.0)
    for i in range(n):
        m.subject_to(x[i] * x[i + 1] + dm.sin(x[i]) - x[i + 1] ** 2 == 0.3 + 0.001 * (i % 7))
    m.minimize(sum((x[i] - 1.0) ** 2 for i in range(0, n, max(1, n // 50))))
    return m


def _with_trivial_point():
    m = dm.Model("trivial")
    x = m.continuous("x", shape=(3,), lb=0.0, ub=4.0)
    m.minimize((x[0] - 1.0) ** 2 * x[1] - x[2])
    m.subject_to(x[0] * x[1] + dm.sin(x[2]) <= 1.0)
    m.subject_to(x[1] * x[2] <= 2.0)
    return m


def _expire_at(monkeypatch, phase, *, seen=None):
    """The clock passes the deadline when the set-up reaches ``phase``, on any model."""

    def now():
        clock = _setup_clock._CLOCK.get()
        if seen is not None:
            seen.add(clock.phase)
        return np.inf if clock.phase == phase else -np.inf

    monkeypatch.setattr(_setup_clock, "FREE_WORK", -1)
    monkeypatch.setattr(_setup_clock, "time", types.SimpleNamespace(perf_counter=now))


#: In the order a solve of ``_chain`` reaches them on the routes after the Rust crate.
PHASES = [
    "validating the model",
    "the presolve route",
    "the class of the model",
    "the recentring check",
    "recording the declared model",
    "building the point check",
    "the domain check",
    "the declared-box check",
    "the early point pass",
    "the trivial points",
    "the first point search",
    "the search",
]

#: The searches before a phase that would find a point of ``_chain`` and stop the clock.
_EARLY, _TRIVIAL, _FIRST = (
    (_early_primal, "run"),
    (_solver, "_trivial_early_point"),
    (_solver, "_heur_first_point"),
)
_POINTS_BEFORE = {
    "the trivial points": (_EARLY,),
    "the first point search": (_EARLY, _TRIVIAL),
    "the search": (_EARLY, _TRIVIAL, _FIRST),
}


@pytest.mark.smoke
@pytest.mark.parametrize("phase", PHASES)
def test_expiry_in_any_phase_ends_the_solve_without_an_engine(phase, monkeypatch, python_routes):
    m = _chain(4)
    rows = [(id(c), c.sense) for c in m._constraints]
    bounds = [(v.lb.copy(), v.ub.copy()) for v in m._variables]
    with monkeypatch.context() as patch:
        for name in _POINTS_BEFORE.get(phase, ()):
            patch.setattr(*name, lambda *a, **k: None)
        _expire_at(patch, phase)
        patch.setattr(_solver, "solve_model", lambda *a, **k: pytest.fail("an engine ran"))
        r = m.solve(time_limit=30)
    assert r.status == "time_limit" and r.x is None
    assert r.bound is None and not r.gap_certified
    assert r.wall_time >= 0.0
    # The caller's model is untouched and still solves.
    assert rows == [(id(c), c.sense) for c in m._constraints]
    for v, (lo, hi) in zip(m._variables, bounds, strict=True):
        assert np.array_equal(v.lb, lo) and np.array_equal(v.ub, hi)
    # On any route: the default one takes 0.03 s, the Python tree 2.5 s (15 s on CI).
    monkeypatch.undo()
    assert m.solve(time_limit=30).x is not None


@pytest.mark.smoke
def test_the_phases_are_the_ones_a_solve_goes_through(monkeypatch, python_routes):
    seen: set = set()
    for name in _POINTS_BEFORE["the search"]:
        monkeypatch.setattr(*name, lambda *a, **k: None)
    _expire_at(monkeypatch, None, seen=seen)
    assert _chain(4).solve(time_limit=30).x is not None
    assert set(PHASES) <= seen


@pytest.mark.smoke
@pytest.mark.requires_rust_solver
def test_the_look_at_a_model_for_the_crate_ends_too(monkeypatch):
    """The default route of a nonconvex model (#2610) looks at it before it asks the crate."""
    look = "the look at the model for the Rust crate"
    seen: set = set()
    with monkeypatch.context() as patch:
        _expire_at(patch, look, seen=seen)
        patch.setattr(_solver, "_ask_crate", lambda *a, **k: pytest.fail("the crate ran"))
        r = _chain(4).solve(time_limit=30)
    assert look in seen and r.status == "time_limit" and r.x is None and r.bound is None
    assert _chain(4).solve(time_limit=30).x is not None


@pytest.mark.smoke
@pytest.mark.requires_rust_solver
@pytest.mark.parametrize("found", ["the optimum", "a bound", "nothing"])
def test_what_the_crate_found_is_not_lost(found, monkeypatch):
    """The crate often ends at the limit. The deadline passes as it returns here: what it
    found is still checked and reported, and nothing is checked when it found nothing."""
    from discopt import _rust

    late = []
    real = _rust.solve_model_py

    def ends_at_the_limit(*args, **kwargs):
        raw = real(*args, **kwargs)
        if found != "the optimum":
            raw.update(status="time_limit", x=None, bound=raw["bound"], nodes=17)
        if found == "nothing":
            raw.update(bound=None, root_bound=None)
        late.append(raw["bound"])
        return raw

    monkeypatch.setattr(_rust, "solve_model_py", ends_at_the_limit)
    monkeypatch.setattr(_setup_clock, "FREE_WORK", -1)
    clock = types.SimpleNamespace(perf_counter=lambda: np.inf if late else -np.inf)
    monkeypatch.setattr(_setup_clock, "time", clock)
    checked = []
    real_check = _solver._check_model_scaling
    monkeypatch.setattr(
        _solver, "_check_model_scaling", lambda m: checked.append(m) or real_check(m)
    )
    r = _chain(4).solve(time_limit=30)
    assert len(late) == 1 and "rust-spatial" in r.algorithm_route
    assert bool(checked) is (found != "nothing")
    if found == "the optimum":
        assert r.x is not None and r.gap_certified
    else:
        assert r.status == "time_limit" and r.x is None and r.node_count == 17
        assert r.bound == (late[0] if found == "a bound" else None)
        assert r.wall_time == pytest.approx(r.rust_time + r.python_time)


def _crate_or_python_tree(crate, monkeypatch):
    """``"1"``: the default (the Rust crate is asked); ``"0"``: it steps aside."""
    if crate == "0":
        monkeypatch.setattr(
            _solver, "_crate_declines", lambda options: "a test of the Python routes"
        )


#: The phases that walk every row, and which of its walks, by whether the Rust crate is asked
#: first. The second one of the set-up finds the depth of the expressions. The later phases
#: that need it have it from there, and walk nothing: the look at the model for the crate and
#: the declared-box check.
_WALKS = {
    "1": [("the set-up", 0), ("the set-up", 1), ("validating the model", 0)],
    "0": [("building the point check", 0), ("the domain check", 0)],
}


@pytest.mark.smoke
@pytest.mark.requires_rust_solver
@pytest.mark.parametrize("crate, phase, nth", [(c, *w) for c, ws in _WALKS.items() for w in ws])
def test_a_walk_stops_in_the_middle(crate, phase, nth, monkeypatch):
    """Each walk looks at the clock at least once a row, so a large model does not have to
    reach the end of one. Counted, not timed: the same on any machine."""
    _crate_or_python_tree(crate, monkeypatch)
    rows = 60
    for name in _POINTS_BEFORE["the search"]:
        monkeypatch.setattr(*name, lambda *a, **k: None)
    looks, last = 0, nth * rows + rows // 2

    def now():
        nonlocal looks
        looks += _setup_clock._CLOCK.get().phase == phase
        return np.inf if looks == last else -np.inf

    monkeypatch.setattr(_setup_clock, "FREE_WORK", -1)
    monkeypatch.setattr(_setup_clock, "time", types.SimpleNamespace(perf_counter=now))
    r = _chain(rows).solve(time_limit=5)
    assert looks == last, "it did not look, or went on after the deadline"
    assert r.status == "time_limit" and r.x is None and r.bound is None
    assert phase in r.algorithm_route


@pytest.mark.parametrize("crate", ["1", "0"])
def test_a_large_model_stops_soon_after_its_limit(crate, monkeypatch):
    """Against the same solve with the clock off, which walks the whole model. The limit is
    over before anything could be found, however fast the machine is."""
    _crate_or_python_tree(crate, monkeypatch)
    models = [_chain(8000) for _ in range(6)]
    took = {"off": np.inf, "on": np.inf}
    for i, m in enumerate(models):
        arm = ("off", "on")[i % 2]
        monkeypatch.setattr(_setup_clock, "FREE_WORK", np.inf if arm == "off" else 10_000)
        t0 = time.perf_counter()
        r = m.solve(time_limit=1e-3)
        took[arm] = min(took[arm], time.perf_counter() - t0)
        assert r.status == "time_limit" and r.x is None, r.algorithm_route
    assert took["off"] > 2.0 * took["on"], took


@pytest.mark.smoke
@pytest.mark.parametrize("phase", ["the search", "the first point search"])
def test_a_known_point_is_not_lost(phase, monkeypatch):
    _expire_at(monkeypatch, phase)
    r = _with_trivial_point().solve(time_limit=30)
    assert r.x is not None


@pytest.mark.smoke
def test_a_small_model_is_never_stopped(monkeypatch):
    """The set-up of a small model is not worth interrupting, and it may find a point."""
    free = _setup_clock.FREE_WORK
    seen: set = set()
    _expire_at(monkeypatch, "validating the model", seen=seen)
    monkeypatch.setattr(_setup_clock, "FREE_WORK", free)
    assert _chain(4).solve(time_limit=30).x is not None
    assert not seen, "the clock was read"


@pytest.mark.smoke
@pytest.mark.parametrize("phase", ["validating the model", "the search"])
def test_the_limit_binds_under_deterministic_too(phase, monkeypatch, python_routes):
    """It is the caller's ``time_limit``, which that mode keeps (#1371); the shares of it
    that size a step are what the mode drops."""
    _expire_at(monkeypatch, phase)
    r = _chain(20).solve(time_limit=30, deterministic=True)
    assert r.status == "time_limit" and r.x is None and r.bound is None
    assert phase in r.algorithm_route


@pytest.mark.smoke
def test_the_opt_out_is_not_stopped(monkeypatch):
    _expire_at(monkeypatch, "validating the model")
    monkeypatch.setenv("DISCOPT_PRESOLVE_DEADLINE", "0")
    assert _chain(4).solve(time_limit=30).x is not None


@pytest.mark.smoke
def test_the_limit_binds_before_a_chosen_engine_too(monkeypatch):
    """The set-up is the same for each of them, and no engine starts after the limit."""
    _expire_at(monkeypatch, "validating the model")
    for solver in ("bb", "amp", "surrogate", "mip-nlp", "pounce"):
        r = _chain(4).solve(time_limit=30, solver=solver)
        assert r.status == "time_limit" and r.x is None, solver


@pytest.mark.smoke
def test_the_clock():
    ran = 0
    _setup_clock.poll()  # no clock published: nothing happens
    past = time.perf_counter() - 1.0
    with _setup_clock.setup_clock(past):
        _setup_clock.poll(_setup_clock.FREE_WORK)  # still free
        with _setup_clock.setup_clock(None):
            _setup_clock.poll(10**9)  # an inner scope without a deadline hides it
        with pytest.raises(_setup_clock.SetupExpired):
            _setup_clock.poll()
        with pytest.raises(_setup_clock.SetupExpired) as caught:
            _setup_clock.checkpoint("a step")
        assert caught.value.phase == "a step"
        with pytest.raises(_setup_clock.SetupExpired):
            with _setup_clock.until("a search"):
                ran += 1  # not reached: the step does not start
        _setup_clock.disarm()
        with _setup_clock.until("a search"):
            ran += 1
        _setup_clock.poll()
    with _setup_clock.setup_clock(time.perf_counter() + 3600.0):
        with _setup_clock.until("a search"):
            raise _setup_clock.SetupExpired("a search")  # ends the search only
    assert ran == 1
    assert not issubclass(_setup_clock.SetupExpired, Exception)


@pytest.mark.smoke
def test_the_first_point_search_gets_only_what_is_left():
    now = time.perf_counter()
    whole = _solver._heur_first_budgets(100.0, now, now)[0]
    assert whole > 5.0
    assert _solver._heur_first_budgets(100.0, now, now - 95.0)[0] == pytest.approx(5.0)
    assert _solver._heur_first_budgets(100.0, now, now - 120.0)[0] <= 0.0
