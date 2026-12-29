"""``DISCOPT_SPATIAL_CRATE`` and ``DISCOPT_LINEAR_CRATE`` (#2610): a default solve of a
nonconvex or a linear model runs in the Rust crate, and nothing the caller asked for or
reads from the result is dropped. ``test_convex_crate_route.py`` has the convex class, and
every option of ``Model.solve``, whose table the three classes share."""

from __future__ import annotations

import functools
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import _rust, mpec, operators
from discopt.modeling.core import Constant, Model, SolveResult, from_nl, objective_sense_sign
from discopt.solver_tuning import SolverTuning
from discopt.validation.feasibility import verify_point

DATA = Path(__file__).parent / "data"

needs_crate = pytest.mark.requires_rust_solver


def route_of(result) -> str:
    """The route of a solve, without the note of the presolve-apply route (default ON)."""
    return re.sub(r"^\[presolve-apply [^\]]*\] ", "", result.algorithm_route or "")


def flag_of(which: str) -> str:
    return f"DISCOPT_{which.upper()}_CRATE"


def of_the_crate(result) -> bool:
    return ": discopt-solver" in route_of(result)


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    # A lane of CI sets DISCOPT_LP_ENGINE, which names a route the crate stands in for.
    routes = tuple(p for kind in S._CRATE_CLASSES.values() for p in kind.yields_to)
    for name in [n for n in os.environ if n.startswith(routes)]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("DISCOPT_SPATIAL_CRATE", "1")
    monkeypatch.setenv("DISCOPT_LINEAR_CRATE", "1")
    monkeypatch.setenv("DISCOPT_LOGIC_CRATE", "1")
    monkeypatch.setenv("DISCOPT_LP_CRATE", "1")
    monkeypatch.setenv("DISCOPT_GEOMETRIC_CRATE", "1")
    # Asked before the spatial class; its own tests are in test_convex_crate_route.py.
    monkeypatch.setenv("DISCOPT_CONVEX_CRATE", "0")
    monkeypatch.setenv("DISCOPT_CONTINUOUS_CRATE", "0")


@pytest.fixture
def crate(monkeypatch):
    """What the crate was asked and said, one ``(class, status or None)`` per time."""
    asked: list = []
    real = S._ask_crate

    def spy(model, which, *args):
        result = real(model, which, *args)
        asked.append((which, None if result is None else result.status))
        return result

    monkeypatch.setattr(S, "_ask_crate", spy)
    return asked


def _nonconvex(sense: str = "min") -> Model:
    """Optimum -9 at x = 4, n = 3 (its negative when maximised)."""
    m = Model("nonconvex")
    x = m.continuous("x", lb=0, ub=4)
    n = m.integer("n", lb=1, ub=4)
    cost = -(x - 1) * n
    m.minimize(cost) if sense == "min" else m.maximize(-cost)
    m.subject_to(x * n <= 12)
    return m


def _continuous(lb: float = -2.0) -> Model:
    """Optimum -9 at x = 3, y = -3."""
    m = Model("bilinear")
    x = m.continuous("x", lb=lb, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    m.minimize(x * y)
    m.subject_to(x + y >= -4)
    return m


def _convex() -> Model:
    m = Model("convex")
    x = m.continuous("x", lb=0, ub=4)
    n = m.integer("n", lb=0, ub=4)
    m.minimize((x - 1.5) ** 2 + (n - 1.5) ** 2)
    m.subject_to(x + n >= 3.5)
    return m


def _milp(sense: str = "min") -> Model:
    """Optimum -12 at x = 3, y = 1.5 (its negative when maximised)."""
    m = Model("milp")
    x = m.integer("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    cost = -3 * x - 2 * y
    m.minimize(cost) if sense == "min" else m.maximize(-cost)
    m.subject_to(2 * x + y <= 7.5, name="cap")
    m.subject_to(x + 3 * y <= 9)
    return m


def _lp(sense: str = "max") -> Model:
    """Optimum 11 at x = (3, 1)."""
    m = Model("lp")
    x = m.continuous("x", shape=(2,), lb=0, ub=[3, 10])
    gain = 3 * x[0] + 2 * x[1]
    m.maximize(gain) if sense == "max" else m.minimize(-gain)
    m.subject_to(x[0] + x[1] <= 4, name="cap")
    m.subject_to(x[0] + 4 * x[1] <= 8, name="slack")
    return m


@needs_crate
@pytest.mark.smoke
@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize(
    "build, which, optimum",
    [(_nonconvex, "spatial", -9.0), (_milp, "linear", -12.0)],
)
def test_a_model_of_the_class_is_solved_by_the_crate(crate, build, which, optimum, sense):
    r = build(sense).solve(time_limit=30)
    sign = 1.0 if sense == "min" else -1.0
    assert crate == [(which, "optimal")]
    assert route_of(r).startswith(f"rust-{which}")
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(sign * optimum, abs=1e-4)
    assert sign * r.bound <= sign * r.objective + 1e-9
    assert r.solver_stats["gap_criterion"]
    assert r.termination == "gap" and r.bound_source == "bnb_tree"
    # The wall is the call's, native time is native, and the two buckets are the wall.
    assert 0 < r.rust_time <= r.wall_time
    assert r.rust_time + r.python_time == pytest.approx(r.wall_time, abs=1e-6)


@needs_crate
@pytest.mark.parametrize("sense", ["min", "max"])
def test_duals_and_the_root_bound_of_a_milp_are_there(crate, monkeypatch, sense):
    on = _milp(sense).solve(time_limit=30)
    monkeypatch.setenv("DISCOPT_LINEAR_CRATE", "0")
    off = _milp(sense).solve(time_limit=30)
    assert crate == [("linear", "optimal")] and not of_the_crate(off)
    assert np.any(on.constraint_duals["cap"] != 0)
    for field in ("constraint_duals", "bound_duals_lower", "bound_duals_upper"):
        a, b = getattr(on, field), getattr(off, field)
        assert set(a) == set(b)
        for name in a:
            assert np.allclose(a[name], b[name], atol=1e-7), (field, name)
    sign = 1.0 if sense == "min" else -1.0
    assert sign * on.root_bound <= sign * on.objective + 1e-9 and on.root_gap >= 0


def _infeasible(which: str) -> Model:
    m = Model("infeasible")
    x = m.integer("x", lb=0, ub=5)
    y = m.continuous("y", lb=0, ub=5)
    m.minimize(x + y)
    if which == "linear":
        m.subject_to(2 * x + 4 * y == 7)
        m.subject_to(y == 1)
    else:
        m.subject_to(x * y == 4)
        m.subject_to(x + y <= 3.5)
    return m


@needs_crate
@pytest.mark.parametrize("which", ["linear", "spatial"])
def test_an_infeasible_model(crate, monkeypatch, which):
    on = _infeasible(which).solve(time_limit=30)
    assert crate == [(which, "infeasible")]
    assert on.status == "infeasible" and on.gap_certified and on.x is None
    assert on.termination == "presolve"  # refuted before the search has a node
    monkeypatch.setenv(flag_of(which), "0")
    assert _infeasible(which).solve(time_limit=30).status == "infeasible"


@needs_crate
@pytest.mark.parametrize("ub", [np.inf, None])
def test_an_unbounded_linear_model(ub):
    """``ub=None`` leaves the side to the default box: the answer is not its corner."""
    m = Model("unbounded")
    side = {} if ub is None else {"ub": ub}
    x = m.continuous("x", lb=0, **side)
    n = m.integer("n", lb=0, ub=3)
    m.minimize(-x + n)
    m.subject_to(x >= 2 + n)
    r = m.solve(time_limit=30)
    assert r.status == "unbounded" and not r.gap_certified


@needs_crate
def test_an_unbounded_nonconvex_model_has_no_optimum(crate):
    m = Model("unbounded")
    x = m.continuous("x", lb=0, ub=np.inf)
    y = m.continuous("y", lb=-1, ub=1)
    m.minimize(x * y)
    r = m.solve(time_limit=10, max_nodes=200)
    assert [c for c, _ in crate] == ["spatial"]
    assert r.status != "optimal" and not r.gap_certified and r.bound is None


def test_each_flag_takes_its_own_class(crate, monkeypatch):
    builds = {"linear": _milp, "spatial": _nonconvex}
    for on, flag in (("linear", "DISCOPT_SPATIAL_CRATE"), ("spatial", "DISCOPT_LINEAR_CRATE")):
        monkeypatch.setenv("DISCOPT_SPATIAL_CRATE", "1")
        monkeypatch.setenv("DISCOPT_LINEAR_CRATE", "1")
        monkeypatch.setenv(flag, "0")
        crate.clear()
        for build in builds.values():
            assert build().solve(time_limit=30).gap_certified
        assert [c for c, _ in crate] == [on]


def test_the_classes_are_on_by_default(crate, monkeypatch):
    for which in S._CRATE_CLASSES:
        monkeypatch.delenv(flag_of(which), raising=False)
    for build in (_milp, _nonconvex, _convex):
        assert build().solve(time_limit=30).gap_certified
    assert of_the_crate(_continuous().solve(time_limit=30))
    # The spatial model is first asked whether it is convex.
    asked = ["linear", "convex", "spatial", "convex", "continuous"]
    assert [which for which, _ in crate] == asked
    crate.clear()
    for which in S._CRATE_CLASSES:
        monkeypatch.setenv(flag_of(which), "0")
    for build in (_milp, _nonconvex, _convex, _continuous):
        assert build().solve(time_limit=30).gap_certified
    assert crate == []


def test_a_convex_model_is_not_searched_as_a_nonconvex_one(crate, monkeypatch):
    """The spatial flag alone leaves it to the earlier route; the convex flag asks first."""
    r = _convex().solve(time_limit=30)
    assert crate == [] and r.gap_certified and r.constraint_duals
    monkeypatch.setenv("DISCOPT_CONVEX_CRATE", "1")
    _convex().solve(time_limit=30)
    assert [c for c, _ in crate] == ["convex"]
    crate.clear()
    _nonconvex().solve(time_limit=30)
    assert [c for c, _ in crate] == ["convex", "spatial"]


def test_the_root_bound_of_a_spatial_search_is_there(crate):
    r = _nonconvex().solve(time_limit=30)
    assert crate == [("spatial", "optimal")]
    assert r.root_bound <= r.bound + 1e-9 and r.root_gap >= 0.0


@needs_crate
@pytest.mark.parametrize("engine", [None, "rust"])
@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.parametrize(
    "build, which",
    [
        (lambda sense: _milp(sense), "linear"),
        (lambda sense: _convex(), "convex"),
        (lambda sense: _continuous(sense), "continuous"),
        (lambda sense: _geometric(sense), "geometric"),
        (lambda sense: _nonconvex(sense), "spatial"),
    ],
    ids=["linear", "convex", "continuous", "geometric", "spatial"],
)
def test_the_time_of_the_root_is_there(crate, monkeypatch, build, which, sense, engine):
    monkeypatch.setenv(f"DISCOPT_{which.upper()}_CRATE", "1")
    r = build(sense).solve(time_limit=30, solver=engine)
    assert r.gap_certified and crate == ([] if engine else [(which, "optimal")])
    sign = objective_sense_sign(build(sense))
    assert sign * r.root_bound <= sign * r.bound <= sign * r.objective
    assert r.root_gap >= 0.0
    assert 0.0 < r.root_time <= r.wall_time


@needs_crate
def test_the_time_of_the_root_counts_from_the_start_of_the_solve(crate, monkeypatch):
    """The crate is asked for a convex method first, which takes a while and has none."""

    def slow(*args, **kwargs):
        time.sleep(0.3)

    monkeypatch.setenv("DISCOPT_CONVEX_CRATE", "1")
    monkeypatch.setattr(_rust, "solve_if_convex_py", slow)
    r = _nonconvex().solve(time_limit=30)
    assert crate == [("convex", None), ("spatial", "optimal")]
    assert 0.3 <= r.root_time <= r.wall_time


@needs_crate
def test_the_crate_route_imports_no_jax():
    code = """
import sys
from discopt.modeling.core import from_nl
r = from_nl(sys.argv[1]).solve(time_limit=30)
print(r.algorithm_route, r.gap_certified, any(k.split(".")[0] == "jax" for k in sys.modules))
"""
    nl = Path(__file__).parent / "data/minlplib_nl/ex1221.nl"
    env = {k: v for k, v in os.environ.items() if not k.endswith("_CRATE")}
    out = subprocess.run(
        [sys.executable, "-c", code, str(nl)], env=env, capture_output=True, text=True, check=True
    )
    route, certified, jax = out.stdout.split("\n")[-2].rsplit(" ", 2)
    assert "rust-spatial" in route and (certified, jax) == ("True", "False")


def test_an_infeasible_milp_names_its_proof(crate):
    m = Model("inf")
    n = m.integer("n", shape=(3,), lb=0, ub=9)
    m.subject_to(2 * n[0] + 4 * n[1] - 6 * n[2] == 3)
    m.minimize(n[0])
    r = m.solve(time_limit=30)
    assert r.status == "infeasible" and [c for c, _ in crate] == ["linear"]
    (how,) = [k for k in r.solver_stats if k.startswith("milp/infeasible_provenance_")]
    assert r.algorithm_route.endswith("; milp/infeasible_provenance=" + how[27:].replace("_", "-"))


def test_an_expanded_square_is_convex_for_the_switch_too(crate):
    """Convex but for the rounding of its coefficients, which the QP route allows for
    (#1682): the search of the crate had no use for that and stayed open."""
    from test_1682_convex_charge import _ls_model

    m = _ls_model(-0.3, 0.2, maximize=False)[0]
    assert m.solve(time_limit=30).gap_certified and crate == []


def test_without_a_bound_the_other_routes_go_on():
    def left(status="node_limit", **k):
        r = SolveResult(status=status, solver_stats={"rust/class": "spatial"}, **k)
        return S._crate_left_open(r)

    assert left(x={"x": np.zeros(1)}, objective=0.0)
    assert not left(x={"x": np.zeros(1)}, objective=0.0, bound=-1.0)
    assert not left("time_limit", x={"x": np.zeros(1)}, objective=0.0)


def test_perspectives_of_balls_keep_the_convex_kernel(crate):
    """Convex by the kernel's form, where the classifier says no (``p_ball_10b_5p_2d_h``):
    the point nearest 0 of two balls of radius 1, at 3 and at 5."""
    m = Model("balls")
    x = m.continuous("x", shape=(2,), lb=0, ub=10)
    b = m.binary("b", shape=(2,))
    t = m.continuous("t", lb=0, ub=20)
    for k, centre in enumerate((3.0, 5.0)):
        scale = 0.0001 + 0.9999 * b[k]
        shift = 0.0001 * (centre**2 - 1)
        m.subject_to(((centre - x[k] / scale) ** 2 - 1) * scale + shift * b[k] - shift <= 0)
        m.subject_to(x[k] <= 10 * b[k])
    m.subject_to(b[0] + b[1] == 1)
    m.subject_to(t >= x[0] + x[1])
    m.minimize(t)
    assert m.convexity().is_convex is not True
    assert S._proved_convex_here(m, 1.0)
    r = m.solve(time_limit=30)
    assert r.gap_certified and crate == [] and r.objective == pytest.approx(2.0, abs=1e-3)


@pytest.mark.parametrize("value", [0.0, 3.5])
def test_a_constant_objective_keeps_the_routes_that_end_at_a_point(crate, value):
    """The answer is any point, and the earlier routes end at the first one their finders
    verify. The crate asks for that only after a search of its own, and eight ``gastrans582``
    models of MINLPLib were left open at 30 s (#2925)."""
    m = Model("any point")
    x = m.continuous("x", shape=(3,), lb=-2, ub=4)
    b = m.binary("b", shape=(2,))
    m.subject_to(x[0] * x[1] == 2 + b[0])
    m.subject_to(x[1] * x[2] + b[1] == 1)
    m.subject_to(b[0] + b[1] == 1)
    m.minimize(Constant(value))
    r = m.solve(time_limit=30)
    assert crate == []
    point = np.concatenate([np.ravel(r.x[v.name]) for v in m._variables])
    assert r.gap_certified and r.objective == pytest.approx(value) and verify_point(m, point).ok


def _expanded_squares(n: int = 6) -> tuple[Model, np.ndarray]:
    """``|A x - b|^2`` with its square multiplied out, at integers in a wide box: the Hessian
    has two eigenvalues, the others are 0 but for rounding, and the box makes much of that."""
    rng = np.random.default_rng(2925)
    a = rng.uniform(-3, 3, (2, n))
    want = rng.integers(-3, 4, n).astype(float)
    hessian, linear = a.T @ a, -2.0 * (a @ want) @ a
    m = Model("squares")
    x = m.integer("x", shape=(n,), lb=-100_000, ub=100_000)
    m.subject_to(dm.sum(x) == want.sum())
    m.minimize(
        dm.sum([hessian[i, j] * x[i] * x[j] for i in range(n) for j in range(n)])
        + dm.sum([linear[i] * x[i] for i in range(n)])
    )
    return m, hessian


def test_a_quadratic_that_is_convex_but_for_rounding_is_not_searched_as_nonconvex():
    """``watercontamination0202r`` (#2925): the charge for the rounding is judged against the
    value of a point, and there is none before the crate is asked."""
    m, hessian = _expanded_squares()
    least = np.linalg.eigvalsh(hessian)[0]
    assert -1e-12 < least < 1e-12
    assert S._convex_but_for_rounding(m) and S._proved_convex_here(m, 5.0)
    # Not for rounding: a negative curvature that the data has.
    x = m._variables[0]
    m.minimize(m._objective.expression - 0.01 * x[0] * x[0])
    assert not S._convex_but_for_rounding(m)
    # And not where a row is nonlinear, whatever the objective.
    m, _ = _expanded_squares()
    m.subject_to(m._variables[0][0] * m._variables[0][1] <= 5)
    assert not S._convex_but_for_rounding(m)


def test_products_of_binaries_are_solved_exactly(crate):
    m = Model("products")
    b = m.binary("b", shape=(4,))
    m.minimize(2 * b[0] * b[1] - 3 * b[1] * b[2] * b[3] - b[0])
    m.subject_to(b[0] + b[1] >= 1)
    r = m.solve(time_limit=30)
    assert crate == [("spatial", "optimal")]
    assert r.gap_certified and abs(r.objective + 3) < 1e-6


def _continuous(sense: str = "min", offset: float = 0.0) -> Model:
    """``-sqrt(5) + offset`` at the point of the unit disc against ``(1, 2)``."""
    m = Model("disc")
    x = m.continuous("x", shape=(2,), lb=-3, ub=3)
    cost = x[0] + 2 * x[1] + offset
    m.minimize(cost) if sense == "min" else m.maximize(-cost)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= 1, name="disc")
    return m


@pytest.mark.parametrize("sense", ["min", "max"])
def test_a_continuous_convex_model_is_one_local_solve(crate, monkeypatch, sense):
    answers = []
    for arm in ("1", "0"):
        monkeypatch.setenv("DISCOPT_CONTINUOUS_CRATE", arm)
        answers.append(_continuous(sense, 3.0).solve(time_limit=30))
    on, off = answers
    assert crate == [("continuous", "optimal")]
    assert route_of(on).startswith("rust-convex") and not of_the_crate(off)
    sign = 1 if sense == "min" else -1
    for r in answers:
        assert r.gap_certified and abs(r.objective - sign * (3 - 5**0.5)) < 1e-5
        assert sign * r.bound <= sign * r.objective + 1e-9
        np.testing.assert_allclose(r.x["x"], [-(0.2**0.5), -2 * 0.2**0.5], atol=1e-4)
    np.testing.assert_allclose(
        on.constraint_duals["disc"], off.constraint_duals["disc"], rtol=1e-3, atol=1e-6
    )


def _arms(monkeypatch, build, **options):
    """The answers of the crate and of the route it stands in for."""
    answers = []
    for arm in ("1", "0"):
        monkeypatch.setenv("DISCOPT_CONTINUOUS_CRATE", arm)
        answers.append(build().solve(time_limit=30, **options))
    assert route_of(answers[0]).startswith("rust-convex") and not of_the_crate(answers[1])
    return answers


def _rows_and_bounds(sense: str) -> Model:
    """Every kind of row, one of them an array, and an active bound."""
    m = Model("rows")
    x = m.continuous("x", shape=(2,), lb=-3, ub=3)
    y = m.continuous("y", lb=0.2, ub=2.5)
    cost = (x[0] - 1) ** 2 + dm.exp(x[1]) + (y - 4) ** 2 + 7
    m.minimize(cost) if sense == "min" else m.maximize(-cost)
    m.subject_to(x[0] + y >= 4, name="ge")
    m.subject_to(x[0] - x[1] == 0.5, name="eq")
    m.subject_to(x <= np.array([2.9, 2.0]), name="array")
    return m


@pytest.mark.parametrize("sense", ["min", "max"])
def test_the_local_solve_reports_what_its_route_does(monkeypatch, sense):
    on, off = _arms(monkeypatch, lambda: _rows_and_bounds(sense))
    assert abs(on.objective - off.objective) < 1e-6 and on.convex_fast_path
    assert on.bound_source == off.bound_source == "convex_proof"
    compared = 0
    for field in ("constraint_duals", "bound_duals_lower", "bound_duals_upper"):
        a, b = getattr(on, field), getattr(off, field)
        assert list(a) == list(b)
        for name in a:
            assert np.shape(a[name]) == np.shape(b[name])
            np.testing.assert_allclose(a[name], b[name], atol=1e-5)
            compared += 1
    assert compared == 7
    assert abs(on.bound_duals_upper["y"]) > 1 and set(on.kkt) == set(off.kkt)
    assert on.kkt["kkt_error"] < 1e-6
    a, b = on.solve_report, off.solve_report
    assert a["schema"] == b["schema"] and set(b) <= set(a)
    assert len(a["iterations"]) == a["statistics"]["iteration_count"] + 1
    assert a["solution"]["objective"] == pytest.approx(on.objective, abs=1e-6)


def test_the_local_solve_starts_from_an_earlier_answer(monkeypatch):
    monkeypatch.setenv("DISCOPT_CONTINUOUS_CRATE", "1")
    cold = _rows_and_bounds("min").solve(time_limit=30)
    m = _rows_and_bounds("min")
    warm = m.solve(time_limit=30, warm_start=cold)
    assert route_of(warm).startswith("rust-convex") and warm.gap_certified
    assert abs(warm.objective - cold.objective) < 1e-6
    steps = [r.solve_report["statistics"]["iteration_count"] for r in (warm, cold)]
    assert steps[0] < steps[1] / 2, steps


def _far_box(m: Model) -> None:
    x = m.continuous("x", lb=0.0, ub=3.0)
    y = m.continuous("y", lb=-1e15, ub=1e15)
    m.minimize((x - 1.0) ** 2 + y)


def _no_interior(m: Model) -> None:
    x = m.continuous("x", lb=1.0, ub=10.0)
    m.subject_to((x - 3.0) ** 2 <= 0.0)
    m.minimize(x)


def _pole(m: Model) -> None:
    m.minimize(1 / m.continuous("x", lb=0, ub=5))


@needs_crate
@pytest.mark.parametrize("presolve", [None, "0"])
@pytest.mark.parametrize("build, best", [(_far_box, -1e15), (_no_interior, 3.0), (_pole, 0.2)])
def test_a_default_solve_proves_what_the_earlier_route_leaves_open(
    monkeypatch, build, best, presolve
):
    """Their tests of the earlier route are pinned to it (#1319, #849, #1493). The bound from
    the multipliers is rigorous whatever they are. By default the presolve fixes the column of
    the second before any method is asked; without it all three are the crate's."""
    for name in [n for n in os.environ if n.startswith("DISCOPT_")]:
        monkeypatch.delenv(name)
    if presolve is not None:
        monkeypatch.setenv("DISCOPT_PRESOLVE_APPLY", presolve)
    m = Model("proved")
    build(m)
    r = m.solve(time_limit=30)
    settled = presolve is None and build is _no_interior
    assert ("discopt-solver" in r.algorithm_route) != settled, r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(best, rel=1e-9, abs=1e-6)
    assert r.bound <= best + 1e-9 * abs(best)


@pytest.mark.parametrize("arm", ["1", "0"])
def test_a_defect_of_the_lowering_is_raised_on_both_routes(monkeypatch, arm):
    from discopt import transformations

    monkeypatch.setenv("DISCOPT_LOGIC_CRATE", arm)

    def broken(self, *args, **kwargs):
        raise RuntimeError("a guard is missing")

    m = Model("logic")
    x = m.continuous("x", lb=0, ub=4)
    m.either_or([[x >= 3], [x <= 1]])
    m.minimize((x - 2.5) ** 2)
    monkeypatch.setattr(transformations.Transformation, "apply", broken)
    with pytest.raises(RuntimeError, match="a guard is missing"):
        m.solve(time_limit=30)


def test_a_refuted_proof_of_infeasibility_is_told(caplog):
    m = Model("refuted")
    x = m.integer("x", lb=0, ub=4)
    m.minimize((x - 2) ** 2)
    raw = dict(
        status="unresolved", method="spatial", x=np.array([1.0]), objective=1.0, bound=None,
        nodes=3, local_calls=0, rejected_points=0, refuted="spatial",
    )  # fmt: skip
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        r = S._rust_result(m, raw, wall_time=0.1, start=None)
    assert r.x is not None and not r.gap_certified
    assert r.solver_stats["rust/refuted"] == "spatial"
    assert "called the model infeasible" in caplog.text


def test_the_point_of_an_open_local_solve_is_kept(crate, monkeypatch):
    """Three points in the plane, one of them the best place: the norm there has no slope, so
    the multipliers prove little, and the other route goes on from the point."""
    monkeypatch.setenv("DISCOPT_CONTINUOUS_CRATE", "1")
    monkeypatch.setenv("DISCOPT_PRESOLVE_APPLY", "0")
    m = Model("median")
    x = m.continuous("x", shape=(2,), lb=-1e3, ub=1e3)
    d = m.continuous("d", shape=(3,), lb=0, ub=1e4)
    for k, (a, b) in enumerate([(0.0, 0.0), (3.0, 0.0), (0.0, 4.0)]):
        m.subject_to((x[0] - a) ** 2 + (x[1] - b) ** 2 <= d[k] ** 2)
    m.minimize(10 * d[0] + d[1] + d[2])
    r = m.solve(time_limit=30)
    assert crate == [("continuous", "feasible")]
    assert r.gap_certified and r.objective == pytest.approx(7.0, abs=1e-3) and r.bound <= 7 + 1e-9


def test_what_the_local_solve_leaves_open_goes_on(crate, monkeypatch):
    """A nonconvex one, one without a bound and an infeasible one: the other routes answer."""
    monkeypatch.setenv("DISCOPT_CONTINUOUS_CRATE", "1")
    monkeypatch.setenv("DISCOPT_SPATIAL_CRATE", "0")
    m = Model("two wells")
    x = m.continuous("x", lb=-2, ub=2)
    m.minimize(x**4 - x**2 + 0.1 * x)
    assert m.solve(time_limit=30).gap_certified
    m = Model("open")
    x = m.continuous("x", lb=-1e30, ub=1e30)
    m.minimize(dm.exp(x) + x)
    # It has no bound to find, so the search takes all the time it gets.
    assert not m.solve(time_limit=2).gap_certified
    m = _continuous()
    m.subject_to(m._variables[0][0] >= 1.5)
    assert m.solve(time_limit=30).status == "infeasible"
    assert crate == [("continuous", None)] * len(crate) and crate


def test_a_registered_function_costs_a_model_nothing(crate):
    """Naming a term kept the model from the crate, and five of these then ended without a
    certificate where the model written with the term itself has one in seconds."""
    name = "crate_route_atom"

    def body(x):
        return x * (1 - x) * (12 * x - 12) + dm.xlogx(x) + dm.xlogx(1 - x)

    f = operators.register_function(name, body, replace=True)
    try:
        results = []
        for term in (body, f):
            m = Model("registered")
            xs = [m.continuous(f"x{i}", lb=1e-9, ub=1 - 1e-9) for i in range(5)]
            m.minimize(dm.sum([term(x) for x in xs]))
            m.subject_to(dm.sum(xs) == 1.85)
            results.append(m.solve(time_limit=60))
        plain, named = results
        assert len(crate) == 2 and named.status == "optimal"
        assert (named.objective, named.node_count) == (plain.objective, plain.node_count)
    finally:
        operators._REGISTRY.pop(name, None)


def _geometric(sense: str = "min") -> Model:
    """Optimum 2 at x = y = 1 (minimised), or 8 at x = 2, y = 2 (maximised)."""
    m = Model("gp")
    x = m.continuous("x", lb=0.1, ub=10)
    y = m.continuous("y", lb=0.1, ub=10)
    if sense == "min":
        m.minimize(x / y + y)
        m.subject_to(1 / (x * y) <= 1)
        m.subject_to(1 / x <= 1)
    else:
        m.maximize(x * y**2)
        m.subject_to(x + y <= 4)
        m.subject_to(y / x <= 1)
    return m


@needs_crate
@pytest.mark.parametrize("sense, optimum", [("min", 2.0), ("max", 8.0)])
def test_a_geometric_program_runs_in_the_crate(crate, monkeypatch, sense, optimum):
    on = _geometric(sense).solve(time_limit=30)
    assert crate == [("geometric", "optimal")]
    assert route_of(on).startswith("rust-geometric") and on.convex_fast_path
    monkeypatch.setenv("DISCOPT_GEOMETRIC_CRATE", "0")
    off = _geometric(sense).solve(time_limit=30)
    assert len(crate) == 1 and route_of(off).startswith("gp")
    sign = 1.0 if sense == "min" else -1.0
    for r in (on, off):
        assert r.gap_certified and r.objective == pytest.approx(optimum, rel=1e-4)
        assert sign * r.bound <= sign * r.objective + 1e-9


@needs_crate
def test_a_geometric_program_without_a_point_is_infeasible(crate):
    m = _geometric()
    x, y = m._variables
    m.subject_to(x * y <= 0.5)
    r = m.solve(time_limit=30)
    assert crate == [("geometric", "infeasible")] and r.status == "infeasible" and r.x is None


def _an_lp(kind: str = "min") -> Model:
    """Optimum -7 at x = (1, 3), with a free column at -3 and an array row."""
    m = Model("lp")
    x = m.continuous("x", shape=(2,), lb=0, ub=3)
    t = m.continuous("t")
    cost = -x[0] - 3 * x[1] - t
    m.minimize(cost) if kind != "max" else m.maximize(-cost)
    if kind != "unbounded":
        m.subject_to(t + x[1] <= 0, name="link")
    m.subject_to(np.array([[1.0, 1.0], [1.0, -1.0]]) @ x <= np.array([4.0, 2.0]), name="rows")
    if kind == "infeasible":
        m.subject_to(x[0] + x[1] >= 7)
    return m


@needs_crate
@pytest.mark.parametrize("kind", ["min", "max", "infeasible", "unbounded"])
def test_an_lp_gives_what_its_earlier_route_gave(crate, monkeypatch, kind):
    on = _an_lp(kind).solve(time_limit=30)
    want = "optimal" if kind in ("min", "max") else kind
    assert crate == [("lp", want)] and route_of(on).startswith("rust-lp")
    monkeypatch.setenv("DISCOPT_LP_CRATE", "0")
    off = _an_lp(kind).solve(time_limit=30)
    assert len(crate) == 1 and of_the_crate(on) and not of_the_crate(off)
    assert on.status == off.status == want
    if want != "optimal":
        assert on.x is None and off.x is None
        return
    assert on.objective == pytest.approx(off.objective, abs=1e-9)
    assert on.objective == pytest.approx(-7.0 if kind == "min" else 7.0, abs=1e-9)
    assert on.gap_certified and on.bound == pytest.approx(on.objective, abs=1e-6)
    compared = 0
    for side in ("constraint_duals", "bound_duals_lower", "bound_duals_upper"):
        a, b = getattr(on, side), getattr(off, side)
        assert set(a) == set(b)
        for name in a:
            np.testing.assert_allclose(a[name], b[name], atol=1e-9, err_msg=f"{side} {name}")
            compared += 1
    assert compared >= 6


@needs_crate
@pytest.mark.parametrize("sense", ["min", "max"])
def test_the_multipliers_of_rows_of_every_sense(crate, monkeypatch, sense):
    """min 2x + 3y + z, x + y >= 4, x - z == 1, y <= 3 (as a row), z >= 0.5: by hand x = 1.5,
    y = 2.5, z = 0.5, of value 11, with 3 on the first row, -1 on the second and 0 on the third."""

    def build():
        m = Model("senses")
        x, y, z = (m.continuous(n, lb=lb, ub=9) for n, lb in (("x", 0), ("y", 0), ("z", 0.5)))
        cost = 2 * x + 3 * y + z
        m.minimize(cost) if sense == "min" else m.maximize(-cost)
        m.subject_to(x + y >= 4, name="ge")
        m.subject_to(x - z == 1, name="eq")
        m.subject_to(y + 0 * x <= 3, name="le")
        return m

    on = build().solve(time_limit=30)
    assert crate == [("lp", "optimal")]
    monkeypatch.setenv("DISCOPT_LP_CRATE", "0")
    off = build().solve(time_limit=30)
    assert abs(on.objective) == pytest.approx(11.0) and len(crate) == 1
    sizes = {name: abs(float(v)) for name, v in on.constraint_duals.items()}
    assert sizes == pytest.approx({"ge": 3.0, "eq": 1.0, "le": 0.0}, abs=1e-9)
    for side in ("constraint_duals", "bound_duals_lower", "bound_duals_upper"):
        a, b = getattr(on, side), getattr(off, side)
        assert set(a) == set(b)
        for name in b:
            np.testing.assert_allclose(a[name], b[name], atol=1e-9, err_msg=f"{side} {name}")


def test_the_shor_relaxation_stays_in_front(crate):
    """Its certificate needs no search, so a model it settles never reaches the crate."""
    m = Model("tight")
    x = m.continuous("x", shape=(2,), lb=-2, ub=2)
    m.minimize(-(x[0] ** 2) - x[1] ** 2 + 0.5 * x[0])
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= 1)
    r = m.solve(time_limit=30)
    assert crate == [] and r.gap_certified and abs(r.objective + 1.5) < 1e-5
    assert "lagrangian" in r.algorithm_route


@needs_crate
def test_the_set_up_clock_does_not_reach_into_the_crate(monkeypatch):
    """#2921: the crate can hold a point when it calls back into Python, so a walk there
    must not end the solve."""
    from discopt import _setup_clock

    seen = []
    real = _rust.solve_model_py

    def spy(*args, **kwargs):
        clock = _setup_clock._CLOCK.get()
        seen.append(clock is None or clock.deadline is None)
        return real(*args, **kwargs)

    monkeypatch.setattr(_rust, "solve_model_py", spy)
    r = _nonconvex().solve(time_limit=30)
    assert seen == [True] and r.gap_certified


def _either(m, x, y):
    m.either_or([[x**2 + y**2 <= 1], [(x - 4) ** 2 + (y - 1) ** 2 <= 1, y >= 1]])
    m.minimize((x - 3) ** 2 + (y - 3) ** 2)


def _indicator(m, x, y):
    on = m.binary("on")
    m.if_then(on, [x + y >= 5])
    m.minimize(x + 2 * y - 3 * on)


def _formula(m, x, y):
    a, b = m.boolean("a"), m.boolean("b")
    m.logical(a | b)
    m.if_then(a, [x >= 3])
    m.if_then(b, [y >= 2])
    m.minimize(x + 2 * y)


def _one_of_two(m, x, y):
    m.sos1([x, y])
    m.maximize(x + 2 * y - 0.25 * y**2)


def _pair(m, x, y):
    m.complementarity(x, y)
    m.minimize((x - 1) ** 2 + (y - 2) ** 2)


_LOGIC = {
    "either": (_either, (5**0.5 - 1) ** 2),
    "indicator": (_indicator, 0.0),
    "formula": (_formula, 3.0),
    "sos": (_one_of_two, 4.0),
    "pair": (_pair, 1.0),
}


@pytest.mark.parametrize("arm", ["1", "0"])
@pytest.mark.parametrize("kind", list(_LOGIC))
def test_declared_logic_is_solved_on_its_rows(crate, monkeypatch, kind, arm):
    """The answer is one of the model as declared, and the flag chooses the route."""
    monkeypatch.setenv("DISCOPT_LOGIC_CRATE", arm)
    build, optimum = _LOGIC[kind]
    m = Model(kind)
    x, y = (m.continuous(name, lb=0, ub=4) for name in "xy")
    build(m, x, y)
    r = m.solve(time_limit=30)
    assert r.gap_certified and r.objective == pytest.approx(optimum, abs=2e-4)
    assert {"x", "y"} <= set(r.x)
    assert crate == ([("logic", "optimal")] if arm == "1" else [])


@pytest.mark.parametrize("arm", ["1", "0"])
@pytest.mark.parametrize("cost, cap, low", [("linear", 1.0, 0.0), ("quadratic", 4.0, 0.0)])
def test_a_model_with_logic_has_the_multipliers_of_its_own_rows(monkeypatch, cost, cap, low, arm):
    """``x + y <= 3`` binds with ``x >= 1`` chosen: the rate of the cost is that of ``y``."""
    monkeypatch.setenv("DISCOPT_LOGIC_CRATE", arm)
    m = Model("rates")
    x, y = (m.continuous(name, lb=0, ub=4) for name in "xy")
    m.either_or([[x >= 1], [x >= 2]])
    m.subject_to(x + y <= 3, name="cap")
    m.minimize(2 * x - y if cost == "linear" else 2 * x + (y - 4) ** 2)
    r = m.solve(time_limit=30)
    assert r.gap_certified and r.x["x"] == pytest.approx(1.0, abs=1e-5)
    assert abs(float(r.constraint_duals["cap"])) == pytest.approx(cap, abs=1e-3)
    assert float(r.bound_duals_lower["y"]) == pytest.approx(low, abs=1e-3)


@needs_crate
@pytest.mark.parametrize("far", [1e18, 1e19, 5e19, 9.99e19])
def test_an_lp_keeps_a_far_bound_that_was_written(far):
    m = Model("far")
    m.maximize(m.continuous("x", lb=0, ub=far))
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(far, rel=1e-9)


@needs_crate
def test_an_lp_with_a_long_chain_of_sums(crate):
    """Walked link by link it overflowed the stack of the crate's thread."""
    m = Model("chain")
    x = m.continuous("x", shape=(3,), lb=0.1, ub=5)
    m.subject_to(sum(x[i % 3] * float(i + 1) for i in range(12000)) <= 1e9)
    m.minimize(x[0])
    r = m.solve(time_limit=30)
    assert crate == [("lp", "optimal")] and r.objective == pytest.approx(0.1)


@needs_crate
@pytest.mark.parametrize("off", sorted(S._CRATE_CLASSES))
def test_the_flag_of_a_class_leaves_the_other_classes_on(crate, monkeypatch, off):
    """``DISCOPT_LP_CRATE=0`` must not read as a ``DISCOPT_LP_*`` setting of another route."""
    monkeypatch.setenv(flag_of(off), "0")
    for which, m in (("lp", _an_lp()), ("geometric", _geometric())):
        crate.clear()
        m.solve(time_limit=30)
        assert ((which, "optimal") in crate) == (which != off)


def test_a_pair_kept_as_a_product_keeps_its_own_branching(crate):
    m = Model("native")
    x, y = (m.continuous(name, lb=0, ub=4) for name in "xy")
    m.minimize((x - 1) ** 2 + (y - 2) ** 2)
    r = mpec.solve_mpec(m, [mpec.complementarity(x, y)], method="native", time_limit=30)
    assert r.objective == pytest.approx(1.0, abs=1e-4)
    assert crate == []


def test_a_condition_is_met_as_it_is_written():
    """A big-M row may be off by 1e-6 of its big M, and the disc it stands for by 1e-6.

    The search ended on a point of the rows that fails the disjunction, so there was no
    answer.
    """
    m = Model("discs")
    x = m.continuous("x", shape=(3, 2), lb=0, ub=30)
    size = [(2.3, 1.4), (1.2, 2.7), (2.9, 1.1)]
    to = [(11.0, 3.0), (13.0, 12.0), (25.0, 20.0)]
    for i, (w, h) in enumerate(size):
        corners = [(u * w / 2, v * h / 2) for u in (-1, 1) for v in (-1, 1)]
        m.either_or(
            [
                [(x[i, 0] + a - p) ** 2 + (x[i, 1] + b - q) ** 2 <= 42.25 for a, b in corners]
                for p, q in ((8, 8), (20, 10))
            ]
        )
    m.minimize(dm.sum((x[i, k] - to[i][k]) ** 2 for i in range(3) for k in range(2)))
    r = m.solve(time_limit=30)
    assert r.gap_certified and route_of(r).startswith("rust-logic")
    assert r.bound <= r.objective + 1e-6


@pytest.mark.parametrize("which", ["linear", "spatial"])
@pytest.mark.parametrize(
    "option, value",
    [
        ("gdp_method", "simplex"),
        ("gdp_method", "binary_multiplication"),
        ("gdp_method", "loa"),
        ("sensitivity", True),
        ("lazy_constraints", lambda ctx, model: []),
        ("incumbent_callback", lambda ctx, model, sol: True),
        ("cut_callback", lambda ctx, model: []),
        ("solution_pool", True),
        ("solution_pool_capacity", 5),
        ("milp_backend", "highs"),
        ("highs_options", {"presolve": "off"}),
        ("nlp_solver", "simplex"),
        ("branching_rule", "most_fractional"),
        ("tuning", SolverTuning()),
        ("solver", "mip-nlp"),
    ],
)
def test_an_option_the_crate_lacks_keeps_the_other_routes(which, option, value):
    assert S._crate_declines(which, {option: value}) == f"option {option}"
    assert S._crate_declines(which, {"time_limit": 5.0, "max_nodes": 7}) is None


@pytest.mark.parametrize(
    "which, key",
    [
        ("linear", "DISCOPT_LP_ENGINE"),
        ("linear", "DISCOPT_LP_MILP_BACKEND"),
        ("linear", "DISCOPT_MILP_THREADS"),
        ("spatial", "DISCOPT_NATIVE_SPATIAL_KERNEL"),
        ("spatial", "DISCOPT_KERNEL_RELAX_MILP"),
        ("spatial", "DISCOPT_HEUR_RENS"),
        ("spatial", "DISCOPT_INTEGER_MULTILINEAR_REFORM"),
        ("continuous", "DISCOPT_NLP_EVAL"),
    ],
)
def test_a_setting_of_the_other_routes_names_them(monkeypatch, which, key):
    assert S._crate_declines(which, {}) is None
    monkeypatch.setenv(key, "1")
    assert S._crate_declines(which, {}) == key


@pytest.mark.parametrize("build", [_milp, _nonconvex])
@pytest.mark.parametrize(
    "options",
    [
        {"cut_callback": lambda ctx, model: []},
        {"tuning": SolverTuning()},
    ],
    ids=lambda o: next(iter(o)),
)
def test_such_a_solve_does_not_ask_the_crate(crate, build, options):
    r = build().solve(time_limit=30, **options)
    assert crate == [] and not of_the_crate(r)
    assert r.objective == pytest.approx({_milp: -12.0, _nonconvex: -9.0}[build], abs=1e-4)


@needs_crate
@pytest.mark.parametrize("build", [_milp, _nonconvex])
def test_a_deterministic_solve_is_the_crate_s(crate, build):
    """#2610: the crate honours ``deterministic``, so such a solve stays on it."""
    assert S._crate_declines("spatial", {"deterministic": True}) is None
    r = build().solve(time_limit=30, deterministic=True)
    assert crate and of_the_crate(r)
    assert r.objective == pytest.approx({_milp: -12.0, _nonconvex: -9.0}[build], abs=1e-4)


@pytest.mark.parametrize("build", [_milp, _nonconvex])
def test_an_extension_without_the_crate_runs_the_other_routes(monkeypatch, caplog, build):
    monkeypatch.delattr(_rust, "solve_model_py", raising=False)
    with caplog.at_level(logging.WARNING, logger="discopt"):
        r = build().solve(time_limit=30)
    assert r.gap_certified and not of_the_crate(r)
    assert not caplog.records


def _raises(error):
    @functools.wraps(S.solve_model)  # the signature is read
    def broken(*args, **kwargs):
        raise error

    return broken


@pytest.mark.parametrize("build, optimum", [(_milp, -12.0), (_nonconvex, -9.0)])
def test_a_refusal_goes_on_with_the_time_that_is_left(crate, monkeypatch, build, optimum):
    refusal = ValueError("function: not covered")
    monkeypatch.setattr(_rust, "solve_model_py", _raises(refusal), raising=False)
    limits = []
    real = S.solve_model

    @functools.wraps(real)  # the signature is read
    def spy(*args, **kwargs):
        limits.append(kwargs["time_limit"])
        return real(*args, **kwargs)

    monkeypatch.setattr(S, "solve_model", spy)
    r = build().solve(time_limit=30)
    assert len(crate) == 1 and crate[0][1] is None
    assert r.gap_certified and r.objective == pytest.approx(optimum, abs=1e-4)
    assert limits and max(limits) < 30


@pytest.mark.parametrize("build, optimum", [(_milp, -12.0), (_nonconvex, -9.0)])
def test_a_panic_goes_on_with_a_warning(monkeypatch, caplog, build, optimum):
    panic = RuntimeError("the Rust solver panicked")
    monkeypatch.setattr(_rust, "solve_model_py", _raises(panic), raising=False)
    with caplog.at_level(logging.WARNING, logger="discopt"):
        r = build().solve(time_limit=30)
    assert r.gap_certified and r.objective == pytest.approx(optimum, abs=1e-4)
    assert any("panicked" in rec.getMessage() for rec in caplog.records)


def _faked(monkeypatch, **answer):
    answer = {
        "status": "unresolved",
        "method": "spatial",
        "x": None,
        "objective": None,
        "bound": None,
        "root_bound": None,
        "root_time_s": None,
        "nodes": 1,
        "local_calls": 0,
        "rejected_points": 0,
        **answer,
    }
    if answer["x"] is not None:
        answer["x"] = np.asarray(answer["x"], dtype=float)
    monkeypatch.setattr(_rust, "solve_model_py", lambda *a, **k: answer, raising=False)


def test_an_open_spatial_search_with_a_point_is_not_followed_by_another(monkeypatch):
    _faked(monkeypatch, x=[2.0, 3.0], objective=-3.0, bound=-20.0)
    monkeypatch.setattr(S, "solve_model", _raises(AssertionError("a second search")))
    r = _nonconvex().solve(time_limit=30)
    assert route_of(r).startswith("rust-spatial") and not r.gap_certified
    assert (r.status, r.objective, r.bound) == ("feasible", -3.0, -20.0)


def test_an_open_spatial_search_without_a_point_goes_on(crate, monkeypatch):
    _faked(monkeypatch, bound=-20.0)
    r = _nonconvex().solve(time_limit=30)
    assert crate == [("spatial", "unknown")]
    assert r.gap_certified and not of_the_crate(r)


def test_a_model_without_an_answer_from_the_crate_gets_one():
    """``sign(x) == 0`` holds at one point, which the crate's search does not close on."""
    m = Model("sign")
    x = m.continuous("x", lb=-2, ub=2)
    m.subject_to(dm.sign(x) == 0)
    m.minimize((x - 1) ** 2)
    r = m.solve(time_limit=30)
    assert r.objective == pytest.approx(1.0, abs=1e-5)


def test_the_crate_is_given_a_way_to_a_first_point(monkeypatch):
    """The pass of ``discopt._early_primal``, unless the caller gave a point."""
    kept = {}

    def solver(repr_, **options):
        kept.update(options)
        raise ValueError("not this one")

    monkeypatch.setattr(_rust, "solve_model_py", solver)
    m = Model("integers and products")
    n = m.integer("n", lb=0, ub=5)
    x = m.continuous("x", lb=0, ub=5)
    m.maximize(n * x)
    m.subject_to(n + x <= 5.5)
    assert m.solve(time_limit=30).gap_certified
    point = kept["finder"]()
    assert verify_point(m, point).ok
    kept.clear()
    m.solve(time_limit=30, initial_solution={n: 1, x: 1})
    assert kept["start"] is not None and "finder" not in kept


@pytest.mark.parametrize("build, which", [(_milp, "linear"), (_convex, "convex")])
def test_the_crate_searches_with_the_threads_of_the_milp_engine(crate, monkeypatch, build, which):
    """One was passed for a MILP until #2914, where the route it stands in for took four."""
    monkeypatch.setenv(flag_of(which), "1")
    monkeypatch.setattr(S, "_milp_tree_threads", lambda: 3)
    entry = S._CRATE_CLASSES[which].entry
    real, kept = getattr(_rust, entry), []

    def spy(repr_, **options):
        kept.append(options.get("threads"))
        return real(repr_, **options)

    monkeypatch.setattr(_rust, entry, spy)
    assert build().solve(time_limit=30).gap_certified
    assert kept == [3] and [c for c, _ in crate] == [which]


@pytest.fixture
def threads_of(monkeypatch):
    """The ``threads`` that each call of the extension got, ``None`` where it got none."""
    kept: list = []
    for entry in {kind.entry for kind in S._CRATE_CLASSES.values()}:

        def spy(repr_, *args, _real=getattr(_rust, entry), **options):
            kept.append(options.get("threads"))
            return _real(repr_, *args, **options)

        monkeypatch.setattr(_rust, entry, spy)
    return kept


@needs_crate
@pytest.mark.parametrize("asked, passed", [(2, 2), (3.0, 3), (1, 7), (0, 7)])
@pytest.mark.parametrize("build, which", [(_milp, "linear"), (_convex, "convex")])
def test_the_crate_searches_with_the_threads_asked_for(
    crate, threads_of, monkeypatch, build, which, asked, passed
):
    """``threads=2`` sent the model to the older routes, which do not read it. 1 is the
    default, so it leaves the number to the engine as 0 does."""
    monkeypatch.setenv(flag_of(which), "1")
    monkeypatch.setattr(S, "_milp_tree_threads", lambda: 7)
    r = build().solve(time_limit=30, threads=asked)
    assert r.gap_certified and of_the_crate(r)
    assert threads_of == [passed] and crate == [(which, "optimal")]


@needs_crate
@pytest.mark.parametrize("build", [_nonconvex, _geometric, _an_lp])
def test_a_serial_search_is_the_same_with_threads(crate, build):
    """A class without a parallel tree keeps its route and its answer."""
    one, two = (build().solve(time_limit=30, threads=n) for n in (1, 2))
    assert one.gap_certified and of_the_crate(two)
    assert (two.status, two.objective, two.bound, two.node_count, two.algorithm_route) == (
        one.status,
        one.objective,
        one.bound,
        one.node_count,
        one.algorithm_route,
    )
    assert crate[: len(crate) // 2] == crate[len(crate) // 2 :] != []


@needs_crate
def test_the_presolved_twin_gets_the_threads(crate, threads_of):
    m = Model("twin")
    x, k = m.integer("x", shape=(3,), lb=0, ub=9), m.continuous("k", lb=0, ub=50)
    m.subject_to(k == 2 * x[0] + 1)
    m.subject_to(3 * x[0] + 5 * x[1] + 7 * x[2] >= 31.5)
    m.minimize(k + 3 * x[1] + 4 * x[2])
    r = m.solve(time_limit=30, threads=2)
    assert r.gap_certified and of_the_crate(r)
    assert threads_of == [2] and len(crate) == 1


@needs_crate
@pytest.mark.parametrize("value", [-1, 1.5, "two"])
def test_a_number_of_threads_that_is_none_is_refused(value):
    with pytest.raises(ValueError, match="threads must be a whole number"):
        _milp().solve(threads=value)


@needs_crate
@pytest.mark.parametrize("method", ["big-m", "hull", "mbigm", "auto"])
@pytest.mark.parametrize("kind", list(_LOGIC))
def test_the_crate_solves_the_rows_of_the_gdp_method_asked_for(crate, monkeypatch, kind, method):
    """``gdp_method="hull"`` sent the model to the older routes for a lowering that the
    crate can take as well."""
    from discopt import transformations

    used = []
    real = transformations.Transformation.apply

    def spy(self, model, **options):
        if self.name == "gdp":
            used.append(options.get("method"))
        return real(self, model, **options)

    monkeypatch.setattr(transformations.Transformation, "apply", spy)
    build, optimum = _LOGIC[kind]
    m = Model(kind)
    x, y = (m.continuous(name, lb=0, ub=4) for name in "xy")
    build(m, x, y)
    r = m.solve(time_limit=30, gdp_method=method)
    assert r.gap_certified and r.objective == pytest.approx(optimum, abs=2e-4)
    assert crate == [("logic", "optimal")] and of_the_crate(r)
    point = np.concatenate([np.ravel(r.x[v.name]) for v in m._variables])
    assert verify_point(m, point).ok
    assert set(used) <= {method} and (used or kind == "pair")


@needs_crate
def test_the_hull_gives_the_crate_other_rows_than_big_m():
    """The method reaches the lowering: the hull has a copy of the variables per disjunct."""
    columns = {}
    for method in ("big-m", "hull"):
        m = Model("either")
        x, y = (m.continuous(name, lb=0, ub=4) for name in "xy")
        _either(m, x, y)
        r = m.solve(time_limit=30, gdp_method=method)
        assert r.gap_certified and of_the_crate(r)
        columns[method] = len(r.x)
    assert columns["hull"] > columns["big-m"]


@needs_crate
@pytest.mark.parametrize("method", ["big-m", "hull"])
def test_a_long_row_inside_a_disjunct_is_lowered(crate, method):
    """The lowering recurses per level of a row, and ran without the guard for deep ones:
    ``RecursionError``. pytest has a limit of 3000 frames."""
    m = Model("long")
    x = m.continuous("x", shape=(3,), lb=0, ub=1)
    row = functools.reduce(lambda total, i: total + x[i % 3], range(1, 6000), x[0])
    m.either_or([[row <= 100], [x[0] >= 0.5]])
    m.minimize(-x[0] - x[1])
    r = m.solve(time_limit=60, gdp_method=method)
    assert crate == [("logic", "optimal")] and r.objective == pytest.approx(-2.0, abs=1e-6)


@pytest.mark.parametrize("which", ["linear", "convex", "spatial"])
def test_the_time_of_the_first_point_is_told(crate, monkeypatch, which):
    monkeypatch.setenv("DISCOPT_CONVEX_CRATE", "1" if which == "convex" else "0")
    m = {"linear": _milp, "spatial": _nonconvex}.get(which, Model)()
    if which == "convex":
        x = m.continuous("x", lb=0, ub=4)
        n = m.integer("n", lb=0, ub=4)
        m.subject_to(x**2 + n**2 <= 9.5)
        m.minimize((x - 3) ** 2 + (n - 2.4) ** 2)
    r = m.solve(time_limit=30)
    assert crate == [(which, "optimal")] and of_the_crate(r)
    first = r.solver_stats["heuristics"]["time_to_first_feasible"]
    assert first is not None and 0.0 < first <= r.wall_time


@pytest.mark.parametrize("build", [_milp, _nonconvex])
def test_the_first_point_of_the_crate_counts_from_the_start_of_the_solve(monkeypatch, build):
    entry = _rust.solve_model_py
    monkeypatch.setattr(
        _rust, "solve_model_py", lambda *a, **k: {**entry(*a, **k), "first_point_s": 1e-9}
    )
    r = build().solve(time_limit=30)
    assert of_the_crate(r)
    first = r.solver_stats["heuristics"]["time_to_first_feasible"]
    assert 1e-9 < first < r.wall_time


@pytest.mark.parametrize("build", [_milp, _nonconvex])
def test_no_time_limit_is_none_for_the_crate(crate, build):
    r = build().solve(time_limit=float("inf"))
    assert [status for _, status in crate] == ["optimal"]
    assert r.gap_certified and of_the_crate(r)


def test_an_open_linear_search_goes_on(crate, monkeypatch):
    _faked(monkeypatch, method="linear", x=[0.0, 0.0], objective=0.0, bound=-20.0)
    r = _milp().solve(time_limit=30)
    assert crate == [("linear", "feasible")]
    assert r.gap_certified and not of_the_crate(r)
    assert r.objective == pytest.approx(-12.0, abs=1e-6)


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["min", "max"])
def test_a_bound_past_a_point_of_the_model_is_not_published(monkeypatch, sign):
    _faked(monkeypatch, status="optimal", x=[2.0, 3.0], objective=-3.0 * sign, bound=-2.0 * sign)
    r = _nonconvex("min" if sign > 0 else "max").solve(time_limit=30)
    assert not of_the_crate(r)
    assert r.gap_certified and r.objective == pytest.approx(-9.0 * sign, abs=1e-4)


@needs_crate
def test_a_term_past_the_lps_infinity_does_not_hide_the_optimum():
    """``x**6`` is 1.6e22 at the optimum -10; the search used its limit and gave -9.215."""
    m = Model("far")
    x, y = m.continuous("x", lb=2e3, ub=1e4), m.continuous("y", lb=0, ub=10)
    m.subject_to(y - x**6 <= 0)
    m.minimize(1e-6 * (x - 5e3) ** 2 - y)
    r = m.solve(time_limit=60, max_nodes=200)
    assert of_the_crate(r) and r.gap_certified
    assert r.objective == pytest.approx(-10.0, abs=2e-3) and r.bound <= -10.0 + 1e-6


@pytest.mark.parametrize("solver", [None, "rust"])
def test_infeasible_is_refused_where_the_start_passes(monkeypatch, solver):
    _faked(monkeypatch, status="infeasible")
    m = _nonconvex()
    x, n = m._variables
    kw = {"time_limit": 30, "initial_solution": {x: np.array(2.0), n: np.array(3.0)}}
    if solver:
        with pytest.raises(RuntimeError, match="the start passes"):
            m.solve(solver=solver, **kw)
        return
    r = m.solve(**kw)
    assert not of_the_crate(r)
    assert r.gap_certified and r.objective == pytest.approx(-9.0, abs=1e-4)


@needs_crate
@pytest.mark.parametrize("solver", [None, "rust"])
@pytest.mark.parametrize("shape", ["linear", "spatial"])
def test_an_unbounded_model_is_never_certified_at_the_edge_of_the_box(shape, solver):
    m = Model(shape)
    if shape == "linear":
        x, y = m.integer("x", lb=0), m.continuous("y", lb=0)
        m.subject_to(x - y <= 3)
        m.maximize(x + y)
    else:
        x, y = m.continuous("x", lb=0), m.continuous("y", lb=1, ub=2)
        m.subject_to(x * y >= 1)
        m.maximize(x * y - x)
    r = m.solve(time_limit=2, **({"solver": solver} if solver else {}))
    assert r.status != "optimal" and not r.gap_certified
    assert r.bound is None or r.bound >= 1e19


@needs_crate
def test_limits_tolerances_start_and_log_reach_the_crate(monkeypatch, caplog):
    got = {}
    real = _rust.solve_model_py

    def spy(repr_, **kwargs):
        got.update(kwargs)
        return real(repr_, **kwargs)

    monkeypatch.setattr(_rust, "solve_model_py", spy)
    m = _milp()
    x, y = m._variables
    with caplog.at_level(logging.INFO, logger="discopt.solver"):
        r = m.solve(
            time_limit=30,
            gap_tolerance=1e-3,
            abs_gap_tolerance=1e-5,
            max_nodes=50,
            initial_solution={x: np.array(1.0), y: np.array(2.0)},
        )
    assert got["rel_gap"] == 1e-3 and got["abs_gap"] == 1e-5 and got["max_nodes"] == 50
    assert 0 < got["time_limit_s"] <= 30 and np.allclose(got["start"], [1.0, 2.0])
    assert r.objective <= -7.0 and got["log"] is not None


SPATIAL = [
    "minlplib_nl/ex1221",
    "minlplib_nl/ex1222",
    "minlplib_nl/ex1225",
    "minlplib_nl/nvs02",
    "minlplib_nl/nvs04",
    "minlplib_nl/nvs06",
    "minlplib_nl/nvs07",
    "minlplib_nl/nvs13",
    "minlplib_nl/nvs14",
    "minlplib_nl/nvs21",
    "minlplib_nl/st_e11",
    "minlplib_nl/st_e13",
    "minlplib_nl/st_e38",
    "minlplib_nl/oaer",
    "minlplib_nl/haverly",
    "minlplib/ex8_1_1",
    "minlplib/nvs18",
]


@needs_crate
@pytest.mark.parametrize("name", SPATIAL)
def test_the_spatial_flag_changes_the_route_and_not_the_answer(crate, monkeypatch, name):
    _same_answers(crate, monkeypatch, "spatial", lambda: from_nl(str(DATA / f"{name}.nl")))


#: Masters and node problems recorded for the HiGHS parity work.
LINEAR = [
    "R3__clay0303hfsg_nlpbb__002",
    "R3__cvxnonsep_psig40r_nlpbb__003",
    "R3__flay02m_nlpbb__010",
    "R3__flay03m_nlpbb__011",
    "R3__m3_nlpbb__012",
    "R3__portfol_roundlot__008",
    "R3__syn05m_nlpbb__000",
    "R3__tls2_nlpbb__001",
]


def _matrix_model(name: str) -> Model:
    d = np.load(DATA / "highs_parity" / f"{name}.npz", allow_pickle=True)
    a = sp.csr_matrix((d["A_data"], d["A_indices"], d["A_indptr"]), shape=tuple(d["A_shape"]))
    whole = d["is_int"] if "is_int" in d.files else np.zeros(a.shape[1], dtype=bool)
    m = Model(name)
    x = [
        (m.integer if whole[j] else m.continuous)(f"x{j}", lb=lo, ub=hi)
        for j, (lo, hi) in enumerate(zip(d["col_lo"], d["col_hi"]))
    ]
    m.minimize(dm.sum([c * v for c, v in zip(d["c"], x)]) + float(d["obj_const"]))
    for i in range(a.shape[0]):
        row = a.getrow(i)
        body = dm.sum([c * x[j] for j, c in zip(row.indices, row.data)])
        lo, hi = float(d["row_lo"][i]), float(d["row_hi"][i])
        if lo == hi:
            m.subject_to(body == lo)
            continue
        if lo > -1e20:
            m.subject_to(body >= lo)
        if hi < 1e20:
            m.subject_to(body <= hi)
    return m


@needs_crate
@pytest.mark.parametrize("name", LINEAR)
def test_the_linear_flag_changes_the_route_and_not_the_answer(crate, monkeypatch, name):
    on = _same_answers(crate, monkeypatch, "linear", lambda: _matrix_model(name))
    assert on.constraint_duals is not None


def _random_milp(seed: int) -> Model:
    rng = np.random.default_rng(seed)
    m = Model(f"random{seed}")
    x = [
        m.integer(f"n{j}", lb=int(rng.integers(-3, 1)), ub=int(rng.integers(3, 7)))
        for j in range(5)
    ]
    x += [m.continuous(f"x{j}", lb=-2, ub=5) for j in range(3)]
    point = [float(rng.integers(0, 3)) for _ in x]  # each row holds here
    for i in range(4):
        a = rng.integers(-6, 7, len(x))
        body, at = dm.sum([int(c) * v for c, v in zip(a, x)]), float(a @ point)
        m.subject_to(body == at if i == 0 else body <= at + 1.5)
    cost = dm.sum([int(c) * v for c, v in zip(rng.integers(-9, 10, len(x)), x)]) + 2.5
    m.maximize(cost) if seed % 2 else m.minimize(cost)
    return m


@needs_crate
@pytest.mark.parametrize("seed", range(6))
def test_random_milps_have_the_same_answers(crate, monkeypatch, seed):
    _same_answers(crate, monkeypatch, "linear", lambda: _random_milp(seed))


def _same_answers(crate, monkeypatch, which, build):
    m = build()
    sign = objective_sense_sign(m)
    on = m.solve(time_limit=60)
    monkeypatch.setenv(flag_of(which), "0")
    off = build().solve(time_limit=60)
    assert crate == [(which, "optimal")]
    assert route_of(on).startswith(f"rust-{which}") and not of_the_crate(off)
    assert on.gap_certified and off.gap_certified
    assert on.objective == pytest.approx(off.objective, rel=2e-4, abs=2e-6)
    # Neither bound passes the other's point, by more than the points' tolerances.
    room = 1e-6 * max(1.0, abs(off.objective))
    assert sign * on.bound <= sign * off.objective + room
    assert sign * off.bound <= sign * on.objective + room
    return on
