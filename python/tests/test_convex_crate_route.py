"""The convex class of the Rust crate (#2610): a default solve of an integer model that the Rust
crate proves convex runs in the crate, and nothing the caller asked for is dropped."""

from __future__ import annotations

import inspect
import logging
import re
import warnings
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


def _python_routes(monkeypatch):
    """Step the crate aside, as an option it does not honour does."""
    monkeypatch.setattr(S, "_crate_declines", lambda options: "the Python tree")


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
def test_the_crate_changes_the_route_and_not_the_answer(crate, monkeypatch, name, optimum):
    found = {}
    for arm in ("1", "0"):
        if arm == "0":
            _python_routes(monkeypatch)
        found[arm] = from_nl(str(DATA / f"{name}.nl")).solve(time_limit=60)
        assert found[arm].gap_certified
        assert found[arm].objective == pytest.approx(optimum, rel=2e-4)
    assert [c is None for c in crate] == [False], "another class took the model"
    assert route_of(found["1"]).startswith("rust-convex")
    assert not route_of(found["0"]).startswith("rust")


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
    "partitions": 2,
    "skip_convex_check": True,
    "nlp_bb": True,
    "gauss_newton": True,
    "tuning": SolverTuning(),
    "solver": "mip-nlp",
}


@pytest.mark.parametrize("option", sorted(_DECLINED))
def test_an_option_the_crate_lacks_keeps_the_other_routes(option):
    assert S._crate_declines({option: _DECLINED[option]}) == f"option {option}"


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
        # Run on the crate's result.
        "sensitivity",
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
        assert S._crate_declines({name: p.default}) is None, name
        assert S._crate_declines({name: other}) == f"option {name}"
        checked += 1
    assert checked > 40
    assert S._crate_declines({"an_option_of_another_backend": 1})
    assert S._crate_declines({"pounce_options": {}}) is None  # asks for nothing


@pytest.mark.parametrize(
    "options",
    [
        {"heuristics": {}},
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


@pytest.mark.parametrize(
    "changes",
    [
        {"objective": 1.0, "bound": 1.0, "x": [0.0, 0.0, 0.0]},  # not a point of the model
        {"bound": 3.0},  # past the point it came with
    ],
)
def test_a_wrong_answer_of_the_crate_is_not_published(monkeypatch, changes):
    """A point off the model is reported as no point and no bound (logged as an error); a
    bound past its point is a defect, and the next class of the crate answers. Neither
    publishes the wrong answer, and the answer of the crate is the solve's."""
    _faked(monkeypatch, **changes)
    r = _model().solve(time_limit=30)
    if route_of(r).startswith("rust-convex"):
        assert (r.status, r.objective, r.bound, r.gap_certified) == ("unknown", None, None, False)
    if r.objective is not None:
        assert r.objective == pytest.approx(1.25, abs=1e-5)
    if r.bound is not None:
        assert r.bound <= 1.25 + 2e-4
    assert r.gap_certified == (r.status == "optimal")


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


@needs_crate
@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("open_side", [-np.inf, -9.999e19])
@pytest.mark.parametrize("term", [dm.exp, lambda z: z**2 + dm.sin(z)])
def test_an_objective_without_end_is_unbounded(whole, open_side, term):
    """``y`` falls for ever, whatever the convex terms are. The local solve of a continuous one
    stopped somewhere, and ``feasible`` came back with -1e23; an integer one went to the routes
    behind the crate, which ended as ``feasible`` or ``unknown`` at the time limit. That
    ``z**2 + sin(z)`` is convex only the package proves, and it kept the model from the crate."""
    m = Model("no_end")
    x = m.integer("x", lb=-3, ub=3) if whole else m.continuous("x", lb=-3, ub=3)
    z = m.continuous("z", lb=-2, ub=2)
    y = m.continuous("y", lb=open_side, ub=5)
    m.subject_to(z**2 + y <= 4)
    m.minimize(x**2 + term(z) + 2 * y)
    r = m.solve(time_limit=20)
    assert r.status == "unbounded", (r.status, r.objective, r.algorithm_route)
    assert r.algorithm_route.startswith("rust-unbounded")
    # A row that holds `y` up ends it.
    m.subject_to(y + x >= -6)
    r = m.solve(time_limit=20)
    z = np.linspace(-2, 2, 40001)
    least = np.min(np.exp(z) if term is dm.exp else z**2 + np.sin(z))
    grid = [(v**2 + 2 * (-6 - v)) for v in (range(-3, 4) if whole else [1.0])]
    assert r.status == "optimal"
    assert r.objective == pytest.approx(min(grid) + least, abs=1e-4)


@needs_crate
def test_a_node_callback_does_not_hide_that_there_is_no_end():
    """One local solve has no nodes, with the callback or without. With it the crate was not
    asked, and the local solve of the other route came back as ``feasible`` with -1e23."""
    m = Model("told")
    x, y = m.continuous("x", lb=-3, ub=3), m.continuous("y")
    m.subject_to(x + y <= 5)
    m.minimize(x**2 + 2 * y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # that it was not called
        r = m.solve(time_limit=20, node_callback=lambda *args: None)
        assert r.status == "unbounded", (r.status, r.objective, r.algorithm_route)
        m.subject_to(y >= x - 1)
        r = m.solve(time_limit=20, node_callback=lambda *args: None)
    assert r.status == "optimal" and r.objective == pytest.approx(-3.0, abs=1e-6)


@needs_crate
def test_dependent_rows_do_not_leave_a_convex_model_open():
    """An equation as two rows, or one more than there are variables, leaves the multipliers of
    one local solve without a limit or its point off the rows. The routes behind it made one
    local solve too, and the answer was ``feasible``."""
    m = Model("two_rows")
    x = m.continuous("x", shape=(2,), lb=-1, ub=4)
    m.subject_to(x[0] - 3 * x[1] <= -3)
    m.subject_to(x[0] - 3 * x[1] >= -3)
    m.minimize(0.5 * (x[0] + x[1]) ** 2 + 0.5 * (x[1] + x[0]) ** 2)
    r = m.solve(time_limit=20)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.0, abs=1e-6)
    assert r.constraint_duals is not None

    m = Model("three_equations")
    x = m.continuous("x", shape=(2,), lb=0, ub=4)
    for a, b, c in [(2, -3, 2), (-1, 2, -1), (-1, 3, -1)]:
        m.subject_to(a * x[0] + b * x[1] == c)
    m.maximize(3 * x[0] + x[1] - dm.sum((x - 1.5) ** 2))
    r = m.solve(time_limit=20, gap_tolerance=1e-8)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.5, abs=1e-7)
    assert r.bound == pytest.approx(0.5, abs=2e-6)
    assert r.constraint_duals is not None


def _no_end(name):
    """A model whose objective has no end along a curve, and a row that gives it one with the
    least value it then has."""
    m = Model(name)
    if name == "cube":
        x = m.continuous("x")
        m.minimize(x**3 + 2 * x)
        return m, lambda: (x >= -2), -12.0
    if name == "cube_of_integers":
        x = m.integer("x", lb=-np.inf, ub=np.inf)
        m.minimize(x**3 - x**2)
        return m, lambda: (x >= -2.5), -12.0
    if name == "logarithm":
        x = m.continuous("x", lb=0)
        m.minimize(-dm.log(x + 1))
        return m, lambda: (x <= np.e - 1), -1.0
    if name == "product":
        x, y = m.continuous("x"), m.continuous("y", lb=-1, ub=1)
        m.minimize(x * y)
        return m, lambda: (x**2 <= 9), -3.0
    assert name == "under_a_parabola"
    x, y = m.continuous("x"), m.continuous("y")
    m.subject_to(y <= x**2)
    m.minimize(5 * x - y)
    return m, lambda: (x**2 <= 4), -14.0


@needs_crate
@pytest.mark.parametrize("solver", [None, "rust"])
@pytest.mark.parametrize(
    "name", ["cube", "cube_of_integers", "logarithm", "product", "under_a_parabola"]
)
def test_an_objective_without_end_along_a_curve_is_unbounded(name, solver):
    """No straight direction shows it. Each of these ended as ``feasible`` with a point near the
    end of the box of the local solve, or at the time limit."""
    options = {} if solver is None else {"solver": solver}
    m, row, least = _no_end(name)
    r = m.solve(time_limit=20, **options)
    assert r.status == "unbounded", (r.status, r.objective, r.algorithm_route)
    assert not r.gap_certified and r.bound is None
    m.subject_to(row())
    r = m.solve(time_limit=20, **options)
    assert r.status == "optimal", (r.status, r.objective, r.bound)
    assert r.objective == pytest.approx(least, abs=1e-4)


@needs_crate
@pytest.mark.parametrize("solver", [None, "rust"])
def test_a_line_of_optima_has_a_bound(solver):
    """Along ``x = y`` nothing changes, and the box of both is open there: the search of the crate
    split it for ever, with the bound of its root."""
    options = {} if solver is None else {"solver": solver}
    m = Model("line")
    x, y = m.continuous("x"), m.continuous("y")
    m.minimize((x - y) ** 2 + x - y)
    r = m.solve(time_limit=20, **options)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    assert r.objective == pytest.approx(-0.25, abs=1e-6)
    assert float(r.value(x) - r.value(y)) == pytest.approx(-0.5, abs=1e-3)

    m = Model("wave")
    x, y = m.continuous("x"), m.continuous("y")
    k = m.integer("k", lb=-np.inf, ub=np.inf)
    u = x - 2 * y + k
    m.minimize(dm.sin(3 * u) + 0.25 * u**2)
    r = m.solve(time_limit=20, **options)
    grid = np.linspace(-10, 10, 2_000_001)
    assert r.status == "optimal", (r.status, r.objective, r.bound)
    assert r.objective == pytest.approx(np.min(np.sin(3 * grid) + 0.25 * grid**2), abs=1e-5)


@needs_crate
@pytest.mark.parametrize("solver", [None, "rust"])
@pytest.mark.parametrize(
    "rows, sides, weights, least",
    [
        # `-9 x + 6 y` is a multiple of 3, so 3 is its least value from 1 on.
        ([[-9, 6]], [1], [3], 9),
        # `8 x + 2 y + 8 z` is even, so at least 4, and the other row is at least 10.
        ([[8, 2, 8], [1, -3, -3]], [3, 10], [3, 2], 32),
    ],
)
def test_integers_without_bounds_that_keep_a_relaxation_flat(rows, sides, weights, least, solver):
    """The objective is a sum of the rows, so that it is the same along whole lines or planes of
    the relaxation, and no split of one integer raises the bound. These two ended at the time
    limit, after 86,943 and 72,273 nodes, with points worth 18 and 42."""
    options = {} if solver is None else {"solver": solver}
    rows = np.array(rows)
    m = Model("flat")
    x = m.integer("x", shape=(rows.shape[1],), lb=-np.inf, ub=np.inf)
    for row, side in zip(rows, sides):
        m.subject_to(dm.sum(row * x) >= side)
    m.minimize(dm.sum((np.array(weights) @ rows) * x))
    r = m.solve(time_limit=20, **options)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    assert r.objective == pytest.approx(least, abs=1e-6)
    point = np.asarray(r.value(x))
    assert np.array_equal(point, np.round(point))
    assert np.all(rows @ point >= sides) and weights @ rows @ point == least


@needs_crate
@pytest.mark.parametrize("solver", [None, "rust"])
@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize(
    "f, end",
    [
        (lambda t: dm.sqrt(t), 10.0),
        (lambda t: dm.log(t), 10.0),
        (lambda t: dm.log1p(t), 11.0),
        (lambda t: t * dm.log(t), 10.0),
        (lambda t: t**1.5, 10.0),
        (lambda t: t**-0.5, 10.0),
        (lambda t: dm.asin(1 - t), 10.0),
        (lambda t: dm.acos(1 - t), 10.0),
        (lambda t: dm.atanh(1 - t), 10.0),
        (lambda t: dm.acosh(1 + t), 10.0),
    ],
    ids=["sqrt", "log", "log1p", "xlogx", "power", "root", "asin", "acos", "atanh", "acosh"],
)
def test_a_row_without_a_side_is_still_a_domain(f, end, whole, solver):
    """``f(10 - z) + x <= 0`` holds for some free ``x`` wherever ``f`` has a value, and only there.

    The reduction of directions along which a model stays the same dropped such a row, and the
    objective was called unbounded.
    """
    m = Model("domain")
    z, u, v = m.continuous("z"), m.continuous("u"), m.continuous("v")
    x = m.integer("x", lb=-np.inf, ub=np.inf) if whole else m.continuous("x")
    m.subject_to(f(10 - z) + x <= 0)
    m.maximize(z + dm.sin(u - v))
    r = m.solve(time_limit=60, **({} if solver is None else {"solver": solver}))
    assert r.status == "optimal", r
    assert r.objective == pytest.approx(end + 1, abs=1e-3)
    assert r.bound >= end + 1 - 1e-6


def test_a_bound_past_the_largest_number_is_no_bound():
    """``log(1 + exp(x))`` falls below every number as ``x`` does. The box of the model came out
    of the tightening with an upper bound of ``-inf``, and the local solve refused it with a
    ``ValueError``. No point meets the row exactly, and many do within its tolerance, so that
    either answer is right."""
    m = Model("deep")
    x, y = m.continuous("x", ub=3), m.continuous("y")
    m.subject_to(2 * dm.log(1 + dm.exp(x)) + 2 * y**2 <= 0)
    m.minimize(y)
    r = m.solve(time_limit=5)
    assert r.status in ("optimal", "feasible", "infeasible", "unknown", "time_limit"), r.status
    assert r.objective is None or abs(r.objective) <= 1e-3
