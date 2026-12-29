"""``incumbent_callback`` and ``lazy_constraints`` in the Rust crate's searches (#2610).

They say which points are solutions. The crate asks about each point that would be the best
one, and its answer is the best of those that are kept: here against the enumeration of the
integers, or against the same model with the rows written out.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.callbacks import CallbackContext, CutResult
from discopt.modeling.core import from_nl, objective_sense_sign
from discopt.solver import FeasibilityCallbackError

pytestmark = pytest.mark.requires_rust_solver

DATA = Path(__file__).parent / "data" / "minlplib_nl"


@pytest.fixture(autouse=True)
def _the_crate(monkeypatch):
    # A lane of CI names a route of its own.
    for name in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND", "DISCOPT_LP_BACKEND"):
        monkeypatch.delenv(name, raising=False)


def _knapsack(n: int = 14, seed: int = 1, *, mixed: bool = False):
    """A two-row knapsack, and its value over the 0/1 points in the rows, best first."""
    rng = np.random.default_rng(seed)
    size = rng.integers(5, 40, (2, n))
    worth = size.sum(0) + rng.integers(0, 9, n)
    m = dm.Model()
    x = m.binary("x", n)
    for row in size:
        m.subject_to(dm.sum([int(w) * x[j] for j, w in enumerate(row)]) <= int(row.sum() // 2))
    goal = dm.sum([int(c) * x[j] for j, c in enumerate(worth)])
    if mixed:
        y = m.continuous("y", lb=0, ub=3)
        m.subject_to(y + x[0] <= 2.5)
        goal = goal + y
    m.maximize(goal)
    points = np.array(list(itertools.product((0, 1), repeat=n)))
    points = points[np.all(points @ size.T <= size.sum(1) // 2, axis=1)]
    values = points @ worth + (2.5 - points[:, 0] if mixed else 0.0)
    order = np.argsort(-values, kind="stable")
    return m, points[order], values[order]


def _quadratic(convex: bool):
    """Integers in a box and one row, with the objective at each point."""
    m = dm.Model()
    x = m.integer("x", 3, lb=0, ub=4)
    m.subject_to(x[0] + 2 * x[1] + x[2] <= 9)

    def goal(v):
        if convex:
            return (v[0] - 2.4) ** 2 + (v[1] - 3.3) ** 2 + (v[0] - v[2] + 1.2) ** 2
        return v[0] * v[1] - 1.7 * v[1] * v[2] + 0.4 * v[2] * v[2] - 0.3 * v[0]

    m.minimize(goal(x))
    points = np.array(list(itertools.product(range(5), repeat=3)))
    points = points[points @ [1, 2, 1] <= 9]
    values = np.array([goal(p) for p in points.astype(float)])
    order = np.argsort(values, kind="stable")
    return m, points[order], values[order]


def _rule(x) -> bool:
    """What no linear row says, and what has nothing to do with the objective."""
    x = np.rint(np.asarray(x)).astype(int)
    return int((x * np.arange(1, x.size + 1)).sum()) % 7 == 3


ENGINES = {
    "linear": _knapsack,
    "convex": lambda: _quadratic(True),
    "spatial": lambda: _quadratic(False),
}


@pytest.mark.smoke
@pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])
@pytest.mark.parametrize("which", ENGINES)
def test_the_best_point_that_is_kept_is_found_and_proven(which, options):
    m, points, values = ENGINES[which]()
    truth = next(v for p, v in zip(points, values) if _rule(p))
    assert truth != values[0]
    seen = []

    def screen(ctx, model, solution):
        assert model is m and list(solution) == ["x"]
        assert np.array_equal(solution["x"], ctx.x_relaxation)
        seen.append((ctx, _rule(solution["x"])))
        solution["x"][:] = -9  # a copy
        return seen[-1][1]

    r = m.solve(time_limit=60, incumbent_callback=screen, **options)
    assert "discopt-solver" in r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(truth, abs=1e-6)
    assert _rule(r.x["x"])
    refused = [ctx for ctx, kept in seen if not kept]
    assert refused
    asked = [ctx.x_relaxation.tobytes() for ctx, _ in seen]
    assert len(set(asked)) == len(asked)
    # What it is told is in the sense of the model, and true.
    sign = objective_sense_sign(m)
    for ctx, _ in seen:
        assert isinstance(ctx, CallbackContext)
        at = np.flatnonzero((points == np.rint(ctx.x_relaxation)).all(axis=1))
        assert ctx.node_bound == pytest.approx(values[at[0]], abs=1e-6)
        assert ctx.best_bound is None or sign * ctx.best_bound <= sign * truth + 1e-6
        assert ctx.incumbent_obj is None or sign * ctx.incumbent_obj >= sign * truth - 1e-6
        assert (ctx.gap is None) == (ctx.best_bound is None or ctx.incumbent_obj is None)


def _answer(r):
    x = None if r.x is None else {k: np.asarray(v).tolist() for k, v in r.x.items()}
    return r.status, r.objective, r.bound, r.node_count, r.algorithm_route, x


@pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])
@pytest.mark.parametrize("name", ["", "flay03m", "st_e36", "nvs09", "ex1224"])
def test_a_callback_that_keeps_every_point_changes_nothing(name, options):
    def build():
        return from_nl(str(DATA / f"{name}.nl")) if name else _knapsack()[0]

    plain = build().solve(time_limit=120, **options)
    values = []

    def keep(ctx, model, solution):
        values.append(ctx.node_bound)

    m = build()
    r = m.solve(time_limit=120, incumbent_callback=keep, **options)
    assert _answer(r) == _answer(plain)
    # Each point was the best one when it was asked about, and the last is the answer.
    sign = objective_sense_sign(m)
    assert values and values == sorted(values, key=lambda v: -sign * v)
    assert values[-1] == pytest.approx(r.objective, rel=1e-6)


@pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])
def test_a_refusal_with_a_continuous_variable_claims_no_more_than_it_knows(options):
    m, points, values = _knapsack(mixed=True)
    truth = next(v for p, v in zip(points, values) if _rule(p))
    r = m.solve(time_limit=60, incumbent_callback=lambda c, m, s: _rule(s["x"]), **options)
    assert r.objective == pytest.approx(truth, abs=1e-6)
    # Other values of `y` with the refused `x` were not asked about.
    assert r.status == "feasible" and not r.gap_certified
    assert r.bound >= values[0] - 1e-6
    if not options:
        assert "discopt-solver" in r.algorithm_route  # and no second search for the same


@pytest.mark.parametrize("name, proven", [("st_e13", 2.0), ("ex1225", 31.0), ("alan", 2.925)])
def test_a_refused_choice_of_the_integers_does_not_take_all_the_time(name, proven):
    """No split of the continuous variables ends the search below a refused choice: these ran
    to the time limit."""
    m = from_nl(str(DATA / f"{name}.nl"))
    columns = itertools.accumulate([v.size for v in m._variables], initial=0)
    integer = np.concatenate(
        [
            np.arange(k, k + v.size)
            for k, v in zip(columns, m._variables)
            if v.var_type is not dm.VarType.CONTINUOUS
        ]
    )
    best = from_nl(str(DATA / f"{name}.nl")).solve(time_limit=60)
    at = np.concatenate([np.ravel(best.x[v.name]) for v in m._variables])
    unwanted = np.rint(at[integer])
    refused = []

    def other(ctx, model, solution):
        same = np.array_equal(np.rint(ctx.x_relaxation[integer]), unwanted)
        refused.append(same)
        return not same

    r = m.solve(time_limit=60, incumbent_callback=other)
    assert sum(refused) > 0 and len(refused) < 200
    assert r.status == "feasible" and r.node_count < 1000
    assert r.objective > proven + 1e-3
    assert r.bound == pytest.approx(proven, rel=1e-4)


def test_nothing_is_kept():
    m, points, _ = _quadratic(False)
    seen = []
    r = m.solve(time_limit=60, incumbent_callback=lambda c, m, s: seen.append(1) or False)
    # Every point was asked about, or is worse than one: with none kept there is none.
    assert r.status == "infeasible" and r.x is None
    assert len(seen) == len(points)


def _at_most(m, k: int):
    """``lazy_constraints`` for: the sum of ``x`` is at most ``k``."""
    x = next(v for v in m._variables if v.name == "x")
    calls = []

    def rows(ctx, model):
        assert model is m
        calls.append(ctx)
        if ctx.x_relaxation[: x.size].sum() <= k + 1e-6:
            return []
        return [CutResult(terms=[(x[i], 1.0) for i in range(x.size)], sense="<=", rhs=float(k))]

    return rows, calls


@pytest.mark.smoke
@pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])
@pytest.mark.parametrize("which, k", [("linear", 4), ("convex", 4), ("spatial", 3)])
def test_a_lazy_row_counts_like_one_of_the_model(which, k, options):
    m, points, values = ENGINES[which]()
    truth = next(v for p, v in zip(points, values) if p.sum() <= k)
    assert truth != values[0]
    rows, calls = _at_most(m, k)
    r = m.solve(time_limit=60, lazy_constraints=rows, **options)
    assert r.status == "optimal" and r.gap_certified and len(calls) > 1
    assert r.objective == pytest.approx(truth, abs=1e-6)
    assert np.sum(r.x["x"]) <= k + 1e-6
    if which != "linear" or options:  # it has a route of its own, on the same engine
        assert "discopt-solver" in r.algorithm_route
    # The rows of the callback are none of the model's.
    assert len(m._constraints) == {"linear": 2}.get(which, 1)


@pytest.mark.parametrize("which, k", [("linear", 6), ("convex", 5), ("spatial", 4)])
def test_both_callbacks_together(which, k):
    m, points, values = ENGINES[which]()
    truth = next(v for p, v in zip(points, values) if p.sum() <= k and _rule(p))
    rows, _ = _at_most(m, k)
    screened = []

    def screen(ctx, model, solution):
        # Only a point in the rows gets here.
        assert np.sum(solution["x"]) <= k + 1e-6
        screened.append(1)
        return _rule(solution["x"])

    r = m.solve(time_limit=60, lazy_constraints=rows, incumbent_callback=screen)
    assert "discopt-solver" in r.algorithm_route and screened
    assert r.status == "optimal"
    assert r.objective == pytest.approx(truth, abs=1e-6)


@pytest.mark.parametrize("sense, rhs", [(">=", 7.0), ("==", 6.0)])
def test_the_senses_of_a_lazy_row(sense, rhs):
    m, points, values = _quadratic(True)
    keeps = {">=": lambda s: s >= rhs, "==": lambda s: s == rhs}[sense]
    truth = next(v for p, v in zip(points, values) if keeps(p.sum()))
    x = m._variables[0]

    def rows(ctx, model):
        # Also where the point keeps it: that is no refusal.
        return [CutResult(terms=[(x[i], 1.0) for i in range(3)], sense=sense, rhs=rhs)]

    r = m.solve(time_limit=60, lazy_constraints=rows)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(truth, abs=1e-6)
    assert "discopt-solver" in r.algorithm_route


@pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])
@pytest.mark.parametrize("which", ENGINES)
@pytest.mark.parametrize("name", ["incumbent_callback", "lazy_constraints"])
def test_a_callback_that_raises_refuses_the_result(name, which, options):
    m, _, _ = ENGINES[which]()

    calls = []

    def broken(*args):
        calls.append(1)
        raise ValueError("mine")

    with pytest.raises(FeasibilityCallbackError, match=name) as error:
        m.solve(time_limit=60, **{name: broken}, **options)
    assert str(error.value.__cause__) == "mine"
    assert len(calls) == 1 or (name, which) == ("lazy_constraints", "linear")
    # Nothing of it is left for the next solve.
    assert m.solve(time_limit=60).status == "optimal"


@pytest.mark.parametrize("which", ENGINES)
def test_a_malformed_cut_is_an_error(which):
    m, _, _ = ENGINES[which]()
    other = dm.Model()
    z = other.integer("z", lb=0, ub=1)
    for cut in (
        CutResult(terms=[(z, 1.0)], sense="<=", rhs=0.0),
        CutResult(terms=[(m._variables[0][0], math.nan)], sense="<=", rhs=0.0),
    ):
        with pytest.raises(ValueError, match="not found|not finite"):
            # With the other callback also a linear model is one for the crate's own search.
            m.solve(
                time_limit=60,
                lazy_constraints=lambda ctx, model, cut=cut: [cut],
                incumbent_callback=lambda c, m, s: True,
            )


def test_a_row_of_other_columns_does_not_read_as_a_refused_model():
    """The extension refuses a model with a ``ValueError``, after which another engine solves
    it (the review of #2971)."""
    from discopt import _rust

    repr_ = _rust.model_to_repr(_knapsack()[0], None)
    asked = []

    def on_point(nodes, bound, best, value, x):
        asked.append(x)
        return [([x.size], [1.0], None, 0.0)]

    with pytest.raises(IndexError, match="a row of other columns"):
        _rust.solve_model_py(repr_, on_point=on_point, writes_rows=True)
    assert len(asked) == 1


@pytest.mark.parametrize("which", ENGINES)
def test_a_row_that_the_point_keeps_certifies_nothing_past_it(which):
    """The caller refuses the point, and the row does not say why (#1954)."""
    m, _, values = ENGINES[which]()
    sign = objective_sense_sign(m)
    x = m._variables[0]
    second = next(v for v in values if sign * v > sign * values[0] + 1e-6)
    asked = []

    def lazy(ctx, model):
        value = ctx.node_bound
        asked.append(value)
        if sign * value < sign * second - 1e-6:
            return [CutResult(terms=[(x[0], 1.0)], sense="<=", rhs=1e3)]
        return []

    # With the other callback also a linear model is one for the crate's own search.
    r = m.solve(
        time_limit=60, lazy_constraints=lazy, incumbent_callback=lambda c, m, s: True, solver="rust"
    )
    assert any(sign * v < sign * second - 1e-6 for v in asked)
    assert r.status == "feasible" and not r.gap_certified
    assert r.objective == pytest.approx(second, abs=1e-6)
    assert r.bound == pytest.approx(values[0], abs=1e-6)


def test_ctrl_c_in_a_callback_is_raised():
    m, _, _ = _quadratic(False)

    def stop(ctx, model, solution):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        m.solve(time_limit=60, incumbent_callback=stop)


def test_declared_logic_gets_the_declared_model():
    def build():
        m = dm.Model()
        x = m.integer("x", 2, lb=0, ub=10)
        m.either_or([[x[0] <= 3, x[1] >= 4], [x[0] >= 5, x[1] <= 6]])
        m.maximize(3 * x[0] - 2 * x[1])
        return m

    m = build()
    assert m.solve(time_limit=60).objective == pytest.approx(30)
    seen = []

    def screen(ctx, model, solution):
        assert model is m and list(solution) == ["x"] and ctx.x_relaxation.shape == (2,)
        seen.append(solution["x"].copy())
        return solution["x"][0] % 2 == 1 and solution["x"][1] >= 1

    r = m.solve(time_limit=60, incumbent_callback=screen)
    assert r.status == "optimal" and "discopt-solver" in r.algorithm_route
    assert r.objective == pytest.approx(25) and len(seen) > 1


def test_a_start_is_asked_about():
    m, points, values = _quadratic(False)
    x = m._variables[0]
    best = points[0].astype(float)
    seen = []

    def screen(ctx, model, solution):
        seen.append(solution["x"].copy())
        return not np.array_equal(solution["x"], best)

    r = m.solve(time_limit=60, initial_solution={x: best}, incumbent_callback=screen)
    assert np.array_equal(seen[0], best)
    assert sum(np.array_equal(s, best) for s in seen) == 1
    assert r.status == "optimal" and "discopt-solver" in r.algorithm_route
    assert r.objective == pytest.approx(values[1], abs=1e-6)


def test_the_debugger_goes_along():
    from discopt.debug import DebugSession
    from discopt.debug.engine import Control

    class Steps:
        def __init__(self):
            self.stops = 0

        def interact(self, ctx, session):
            self.stops += 1
            return Control.STEPI

    m, points, values = _knapsack(10)
    truth = next(v for p, v in zip(points, values) if _rule(p))
    steps = Steps()
    r = m.solve(
        time_limit=60,
        debug=DebugSession(steps),
        incumbent_callback=lambda c, m, s: _rule(s["x"]),
    )
    assert r.status == "optimal" and steps.stops
    assert r.objective == pytest.approx(truth, abs=1e-6)
