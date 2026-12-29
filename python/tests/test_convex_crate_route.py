"""``DISCOPT_CONVEX_CRATE`` (#2610): a default solve of an integer model that the Rust
crate proves convex runs in the crate, and nothing the caller asked for is dropped."""

from __future__ import annotations

import inspect
import logging
import re
from pathlib import Path

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt import _rust
from discopt.modeling.core import Model, from_nl
from discopt.solver_tuning import SolverTuning
from discopt.solvers._gap import reported_gap

DATA = Path(__file__).parent / "data" / "minlplib_nl"

needs_crate = pytest.mark.skipif(
    not hasattr(_rust, "solve_if_convex_py"), reason="built without the solver feature"
)


def route_of(result) -> str:
    """The route of a solve, without the note of the presolve-apply route (default ON)."""
    return re.sub(r"^\[presolve-apply [^\]]*\] ", "", result.algorithm_route or "")


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("DISCOPT_CONVEX_CRATE", "1")
    monkeypatch.setenv("DISCOPT_LINEAR_CRATE", "0")
    monkeypatch.setenv("DISCOPT_SPATIAL_CRATE", "0")
    monkeypatch.setenv("DISCOPT_CONTINUOUS_CRATE", "0")


@pytest.fixture
def crate(monkeypatch):
    """The crate's answers, one entry per time a solve asked it."""
    asked: list = []
    real = S._solve_by_crate

    def spy(*args, **kwargs):
        result = real(*args, **kwargs)
        asked.append(None if result is None else (result.status, kwargs))
        return result

    monkeypatch.setattr(S, "_solve_by_crate", spy)
    return asked


def _model(sense: str = "min") -> Model:
    """Optimum 1.25 at x = 1.5, n = 2, b = 1 (its negative when maximised)."""
    m = Model("convex")
    x = m.continuous("x", lb=0, ub=4)
    n = m.integer("n", lb=0, ub=4)
    b = m.binary("b")
    cost = (x - 1.5) ** 2 + (n - 1.5) ** 2 + b
    m.minimize(cost) if sense == "min" else m.maximize(-cost)
    m.subject_to(dm.exp(x) <= 60 * b)
    m.subject_to(x + n >= 3.5)
    return m


def _nonconvex() -> Model:
    m = Model("nonconvex")
    x = m.continuous("x", lb=0, ub=4)
    n = m.integer("n", lb=1, ub=4)
    m.minimize(-x * n + x)
    m.subject_to(x * n <= 6.5)
    return m


@needs_crate
@pytest.mark.smoke
@pytest.mark.parametrize("sense", ["min", "max"])
def test_a_convex_model_is_solved_by_the_crate(crate, sense):
    m = _model(sense)
    r = m.solve(time_limit=30)
    sign = 1.0 if sense == "min" else -1.0
    assert len(crate) == 1 and crate[0][0] == "optimal"
    assert route_of(r).startswith("rust-convex")
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(sign * 1.25, abs=1e-5)
    assert sign * r.bound <= sign * r.objective + 1e-9
    assert r.solver_stats["gap_criterion"]
    assert r.gap == reported_gap(r.objective, r.bound, abs_tol=1e-6) <= 1e-4
    assert set(r.x) == {"x", "n", "b"}
    assert r.termination == "gap" and r.bound_source == "bnb_tree"
    assert sign * r.root_bound <= sign * r.objective + 1e-9 and r.root_gap >= 0.0
    # Multipliers at the point: x + n >= 3.5 holds with equality, where the cost is flat in x.
    assert r.constraint_duals and r.bound_duals_lower and r.bound_duals_upper
    # The wall is the call's, native time is native, and the two buckets are the wall.
    assert 0 < r.rust_time <= r.wall_time
    assert r.rust_time + r.python_time == pytest.approx(r.wall_time, abs=1e-6)


@needs_crate
@pytest.mark.parametrize("name, optimum", [("syn05hfsg", 837.7324009), ("gbd", 2.2)])
def test_the_flag_changes_the_route_and_not_the_answer(crate, monkeypatch, name, optimum):
    found = {}
    for arm in ("1", "0"):
        monkeypatch.setenv("DISCOPT_CONVEX_CRATE", arm)
        found[arm] = from_nl(str(DATA / f"{name}.nl")).solve(time_limit=60)
        assert found[arm].gap_certified
        assert found[arm].objective == pytest.approx(optimum, rel=2e-4)
    # The flags of the other classes are on, and none of them takes a convex model.
    assert [c is None for c in crate] == [False, True], "another class took the model"
    assert route_of(found["1"]).startswith("rust-convex")
    assert not route_of(found["0"]).startswith("rust")


def test_a_nonconvex_model_is_unchanged(crate, monkeypatch):
    found = []
    for arm in ("1", "0"):
        monkeypatch.setenv("DISCOPT_CONVEX_CRATE", arm)
        found.append(_nonconvex().solve(time_limit=30))
    on, off = found
    assert crate == [None, None]
    assert (on.status, on.objective, on.bound, on.node_count, on.algorithm_route) == (
        off.status,
        off.objective,
        off.bound,
        off.node_count,
        off.algorithm_route,
    )


def test_an_extension_without_the_crate_runs_the_other_routes(crate, monkeypatch, caplog):
    monkeypatch.delattr(_rust, "solve_if_convex_py", raising=False)
    with caplog.at_level(logging.WARNING, logger="discopt"):
        r = _model().solve(time_limit=30)
    assert crate == [None]
    assert r.gap_certified and not route_of(r).startswith("rust")
    assert r.objective == pytest.approx(1.25, abs=1e-5)
    assert not caplog.records


#: What the crate does not honour, one call per option of ``Model.solve``.
_DECLINED = {
    "sensitivity": True,
    "partitions": 2,
    "skip_convex_check": True,
    "nlp_bb": True,
    "gauss_newton": True,
    "tuning": SolverTuning(),
    "solver": "mip-nlp",
}


@pytest.mark.parametrize("option", sorted(_DECLINED))
def test_an_option_the_crate_lacks_keeps_the_other_routes(option):
    assert S._crate_declines("convex", {option: _DECLINED[option]}) == f"option {option}"


def test_every_option_of_model_solve_is_honoured_or_declined():
    """A new option of ``Model.solve`` must be placed here and at the call."""
    handled = {
        # Honoured by the crate or by the part of ``Model.solve`` around it.
        "time_limit",
        "gap_tolerance",
        "abs_gap_tolerance",
        "initial_solution",
        "warm_start",
        "threads",
        "llm",
        "validate",
        "verify_incumbent",
        # One thread and work caps for the crate's role-2 clocks (#2610).
        "deterministic",
        # A streaming solve leaves ``Model.solve`` before the crate is asked;
        # ``heuristics`` arrives as a tuning.
        "stream",
        "heuristics",
        # The debugger listens to the crate's search (#2933), and so do the callbacks
        # (test_2610_node_callback.py, test_2610_feasibility_callbacks.py,
        # test_2610_cut_callback.py).
        "debug",
        "node_callback",
        "lazy_constraints",
        "incumbent_callback",
        "cut_callback",
        "trust_cuts",  # judges the finished result, whichever route ran
        "self",
        "kwargs",
    }
    assert set(inspect.signature(Model.solve).parameters) == handled | set(_DECLINED)


def test_every_option_of_solve_model_declines_when_it_is_set():
    checked = 0
    for name, p in inspect.signature(S.solve_model).parameters.items():
        if name in S._CRATE_HONOURS or p.default is inspect.Parameter.empty:
            continue
        if name.endswith("_callback") or name == "lazy_constraints":
            continue  # the convex class has a tree to call them from
        other = (not p.default) if isinstance(p.default, bool) else "something else"
        assert S._crate_declines("convex", {name: p.default}) is None, name
        assert S._crate_declines("convex", {name: other}) == f"option {name}"
        checked += 1
    assert checked > 40
    assert S._crate_declines("convex", {"an_option_of_another_backend": 1})
    assert S._crate_declines("convex", {"pounce_options": {}}) is None  # asks for nothing


@pytest.mark.parametrize(
    "key", ["DISCOPT_CONVEX_MINLP_ROUTE", "DISCOPT_CONVEX_KERNEL", "DISCOPT_CONVEX_ROUTE_METHOD"]
)
def test_a_setting_of_the_other_routes_names_them(monkeypatch, key):
    assert S._crate_declines("convex", {}) is None
    monkeypatch.setenv(key, "1")
    assert S._crate_declines("convex", {}) == key


@pytest.mark.parametrize(
    "options",
    [
        {"heuristics": {}},
        {"rens": False},
        {"tuning": SolverTuning()},
    ],
    ids=lambda o: next(iter(o)),
)
def test_such_a_solve_does_not_ask_the_crate(crate, options):
    r = _model().solve(time_limit=30, **options)
    assert crate == []
    assert not route_of(r).startswith("rust")
    assert r.objective == pytest.approx(1.25, abs=1e-4)


@needs_crate
def test_deterministic_reaches_the_crate(crate):
    """#2610: the crate honours ``deterministic`` and answers such a solve itself."""
    r = _model().solve(time_limit=30, deterministic=True)
    (_, kwargs) = crate[0]
    assert kwargs["deterministic"] is True
    assert route_of(r).startswith("rust") and r.gap_certified
    assert r.objective == pytest.approx(1.25, abs=1e-5)


@needs_crate
def test_tolerances_node_limit_and_start_reach_the_crate(crate):
    m = _model()
    x, n, b = m._variables
    start = {x: np.array(2.0), n: np.array(3.0), b: np.array(1.0)}
    r = m.solve(
        time_limit=30,
        gap_tolerance=1e-3,
        abs_gap_tolerance=1e-4,
        max_nodes=0,
        initial_solution=start,
    )
    (_, kwargs) = crate[0]
    assert kwargs["gap_tolerance"] == 1e-3 and kwargs["abs_gap_tolerance"] == 1e-4
    assert kwargs["max_nodes"] == 0
    assert np.allclose(kwargs["initial_point"], [2.0, 3.0, 1.0])
    # The start is a point of the model, so the answer is no worse.
    assert r.objective <= 0.25 + 2.25 + 1.0 + 1e-9
    assert r.status in ("optimal", "node_limit")


@needs_crate
def test_a_warm_start_is_the_start(crate):
    m = _model()
    first = m.solve(time_limit=30)
    again = m.solve(time_limit=30, warm_start=first)
    assert np.allclose(crate[1][1]["initial_point"], [first.x[k] for k in ("x", "n", "b")])
    assert again.gap_certified and again.objective == pytest.approx(1.25, abs=1e-5)


@needs_crate
def test_the_log_goes_to_the_solvers_logger(caplog):
    with caplog.at_level(logging.INFO, logger="discopt.solver"):
        from_nl(str(DATA / "syn05hfsg.nl")).solve(time_limit=60)
    lines = [r.getMessage() for r in caplog.records if r.name == "discopt.solver"]
    assert any(line.startswith("node ") and "bound" in line for line in lines), lines


def _faked(monkeypatch, **changes):
    """Let the crate answer the optimum with ``changes``."""
    answer = {
        "status": "optimal",
        "method": "convex",
        "x": [1.5, 2.0, 1.0],
        "objective": 1.25,
        "bound": 1.25,
        "root_bound": 1.0,
        "root_time_s": 0.0,
        "nodes": 1,
        "local_calls": 0,
        "rejected_points": 0,
        **changes,
    }
    if answer["x"] is not None:
        answer["x"] = np.asarray(answer["x"])
    monkeypatch.setattr(_rust, "solve_if_convex_py", lambda *a, **k: answer, raising=False)


def test_an_open_result_goes_on_with_its_point_and_bound(crate, monkeypatch):
    _faked(monkeypatch, status="unresolved", bound=1.0)
    r = _model().solve(time_limit=30)
    assert len(crate) == 1 and crate[0][0] != "optimal"
    assert r.gap_certified and not route_of(r).startswith("rust-convex")
    assert r.objective == pytest.approx(1.25, abs=1e-5)


@pytest.mark.parametrize(
    "changes",
    [
        {"objective": 1.0, "bound": 1.0, "x": [0.0, 0.0, 0.0]},  # not a point of the model
        {"bound": 3.0},  # past the point it came with
    ],
)
def test_a_wrong_answer_of_the_crate_is_not_published(monkeypatch, changes):
    _faked(monkeypatch, **changes)
    r = _model().solve(time_limit=30)
    assert r.gap_certified and r.algorithm_route and not route_of(r).startswith("rust-")
    assert r.objective == pytest.approx(1.25, abs=1e-5)
    assert r.bound == pytest.approx(1.25, abs=2e-4)


def test_a_panic_of_the_crate_leaves_the_model_to_the_other_routes(monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise RuntimeError("the solver panicked: index out of bounds")

    monkeypatch.setattr(_rust, "solve_if_convex_py", broken, raising=False)
    with caplog.at_level(logging.WARNING, logger="discopt"):
        r = _model().solve(time_limit=30)
    assert r.gap_certified and r.objective == pytest.approx(1.25, abs=1e-5)
    assert any("panicked" in rec.getMessage() for rec in caplog.records)


@needs_crate
@pytest.mark.parametrize("offset", [1e3, 1e5, 1e6])
@pytest.mark.parametrize(
    "name, optimum",
    [("st_miqp2", 2.0), ("st_miqp3", -6.0), ("st_miqp4", -4574.0), ("st_testgr3", -20.59)],
)
def test_a_translated_model_keeps_its_certificate(name, optimum, offset, monkeypatch):
    """#1543 on the route that is the default now: with the box far from 0, the earlier
    route once certified wrong values here."""
    from test_1543_real_instance_shift import _path, _translate

    monkeypatch.setenv("DISCOPT_RECENTRE", "0")
    r = _translate(from_nl(str(_path(f"{name}.nl"))), offset).solve(time_limit=60)
    tol = 1e-4 * max(1.0, abs(optimum))
    assert r.gap_certified and abs(r.objective - optimum) <= tol
    assert r.bound <= optimum + tol


@needs_crate
@pytest.mark.parametrize("sense", ["min", "max"])
def test_an_objective_past_its_resolution_is_not_certified(sense, crate, monkeypatch):
    """#1551 on the crate: a bound may stay, if it is one in exact arithmetic."""
    from fractions import Fraction

    from test_1551_objective_eval_error import BAD_C, _expanded

    monkeypatch.setenv("DISCOPT_RECENTRE", "0")
    m, _, opt = _expanded(BAD_C, sense)
    r = m.solve(time_limit=30)
    assert crate, "the crate was not asked"
    assert r.objective is not None and not r.gap_certified and r.status != "optimal"
    if r.bound is not None:
        assert Fraction(r.bound) <= opt if sense == "min" else Fraction(r.bound) >= -opt
