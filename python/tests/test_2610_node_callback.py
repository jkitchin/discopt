"""``node_callback`` in the Rust crate's searches (#2610).

The callback only looks: the solve does the same with it as without. What it is told is about
the model as declared, whatever form of it the crate searches.
"""

from __future__ import annotations

import logging
import math
import warnings
from pathlib import Path

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt.modeling.core import from_nl, objective_sense_sign

pytestmark = pytest.mark.requires_rust_solver

DATA = Path(__file__).parent / "data" / "minlplib_nl"


def _milp() -> dm.Model:
    rng = np.random.default_rng(3)
    m = dm.Model()
    x = m.binary("x", 25)
    size = rng.integers(20, 90, (3, 25))
    worth = size.sum(0) + rng.integers(0, 12, 25)
    for row in size:
        m.subject_to(dm.sum([int(w) * x[j] for j, w in enumerate(row)]) <= int(row.sum()) // 2)
    m.maximize(dm.sum([int(c) * x[j] for j, c in enumerate(worth)]))
    return m


def _logic() -> dm.Model:
    m = dm.Model()
    x = m.continuous("x", 2, lb=0, ub=10)
    m.either_or([[x[0] <= 3, x[1] >= 4], [x[0] >= 5, x[1] <= 6]])
    m.either_or([[x[0] + x[1] <= 5], [x[0] - x[1] >= 2]])
    m.minimize((x[0] - 4) ** 2 + (x[1] - 3) ** 2 + 0.1 * x[0] * x[1])
    return m


def _array() -> dm.Model:
    """Nonconvex, over a matrix: the crate has a variable for each of its entries."""
    m = dm.Model()
    x = m.continuous("x", (2, 2), lb=-2, ub=2)
    n = m.integer("n", lb=0, ub=3)
    m.subject_to(dm.sum(x) >= n - 1)
    m.maximize(x[0, 0] * x[1, 1] - x[0, 1] * x[1, 0] * n - (x[0, 0] - 0.3 * n) ** 4)
    return m


def _listed(name: str):
    return lambda: from_nl(str(DATA / f"{name}.nl"))


CASES = {
    "linear": _milp,
    "logic": _logic,
    "convex": _listed("flay03m"),
    "spatial": _listed("st_e36"),
    "spatial, over a matrix": _array,
}


@pytest.fixture(autouse=True)
def _the_crate(monkeypatch):
    # A lane of CI names a route of its own.
    for name in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND", "DISCOPT_LP_BACKEND"):
        monkeypatch.delenv(name, raising=False)


def _answer(r):
    x = None if r.x is None else {k: np.asarray(v).tolist() for k, v in r.x.items()}
    return r.status, r.objective, r.bound, r.node_count, r.algorithm_route, x


@pytest.mark.smoke
@pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])
@pytest.mark.parametrize("which", CASES)
def test_the_nodes_are_told_of_and_the_solve_is_the_same(which, options):
    build = CASES[which]
    plain = build().solve(time_limit=120, **options)
    m, seen = build(), []

    def look(ctx, model):
        assert model is m
        seen.append(ctx)

    r = m.solve(time_limit=120, node_callback=look, **options)
    assert _answer(r) == _answer(plain)
    assert "discopt-solver" in r.algorithm_route
    assert r.status == "optimal" and seen

    sign = objective_sense_sign(m)
    room = 1e-6 * max(1.0, abs(r.objective))
    size = sum(int(v.size) for v in m._variables)
    counts = [c.node_count for c in seen]
    assert counts == sorted(counts) and 1 <= counts[0]
    bound, best = -math.inf, math.inf
    for c in seen:
        assert c.x_relaxation.shape == (size,)
        assert 0.0 <= c.elapsed_time <= r.wall_time
        assert math.isfinite(c.node_bound)
        if c.best_bound is not None:
            # It never says more than the answer proves.
            assert bound <= sign * c.best_bound <= sign * r.bound + 1e-9 * max(1, abs(r.bound))
            bound = sign * c.best_bound
        if c.incumbent_obj is not None:
            assert sign * r.objective - room <= sign * c.incumbent_obj <= best
            best = sign * c.incumbent_obj
        if c.best_bound is None or c.incumbent_obj is None:
            assert c.gap is None
        else:
            size_of = max(1.0, abs(c.incumbent_obj))
            assert c.gap == pytest.approx(abs(c.incumbent_obj - c.best_bound) / size_of)
    assert math.isfinite(bound) and math.isfinite(best)
    # The nodes' own bounds have the sense of the model too: those above the optimum allow it.
    assert min(sign * c.node_bound for c in seen) <= sign * r.objective + room


def test_the_point_of_a_node_is_in_the_declared_columns():
    """Each keeps the rows and bounds that are linear, also where columns were taken out."""
    m = dm.Model()
    n = m.integer("n", 3, lb=0, ub=7)
    fixed = m.continuous("fixed", lb=2.5, ub=2.5)
    twice = m.continuous("twice", lb=0, ub=14)
    x = m.continuous("x", 2, lb=0, ub=5)
    m.subject_to(twice == 2 * x[0])
    m.subject_to(7 * n[0] + 5 * n[1] + 4 * n[2] + twice >= 31.5)
    m.minimize(
        (n[0] - 1.4) ** 2 + 3 * (n[1] - 0.6) ** 2 + 2 * (n[2] - 1.5) ** 2 + fixed * x[0] + x[1] ** 2
    )
    seen = []
    r = m.solve(node_callback=lambda ctx, _: seen.append(ctx.x_relaxation))
    assert r.status == "optimal" and seen
    for p in seen:
        assert p[3] == pytest.approx(2.5)
        assert p[4] == pytest.approx(2 * p[5], abs=1e-6)
        assert 7 * p[0] + 5 * p[1] + 4 * p[2] + p[4] >= 31.5 - 1e-6


def test_a_callback_that_raises_does_not_end_the_solve(caplog):
    def bad(ctx, model):
        raise RuntimeError("of the caller")

    plain = _milp().solve()
    with caplog.at_level(logging.WARNING, logger="discopt"):
        r = _milp().solve(node_callback=bad)
    assert _answer(r) == _answer(plain)
    assert "of the caller" in caplog.text


def test_an_interrupt_in_a_callback_ends_the_solve():
    calls = []

    def stop(ctx, model):
        calls.append(ctx)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _milp().solve(node_callback=stop)
    assert len(calls) == 1


def test_a_solve_in_a_callback_has_nodes_of_its_own():
    inner, outer = [], []

    def look(ctx, model):
        outer.append(ctx.x_relaxation.size)
        if len(outer) == 1:
            r = _logic().solve(node_callback=lambda c, _: inner.append(c.x_relaxation.size))
            assert r.status == "optimal"

    r = _milp().solve(node_callback=look)
    assert r.status == "optimal"
    assert set(outer) == {25} and set(inner) == {2} and len(outer) > 1


@pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])
def test_a_solve_without_a_node_says_so(options):
    m = dm.Model()
    n = m.integer("n", 2, lb=0, ub=9)
    m.subject_to(2 * n[0] + 2 * n[1] == 7)
    m.minimize(n[0])
    seen = []
    with pytest.warns(UserWarning, match="node_callback not called"):
        r = m.solve(node_callback=lambda ctx, _: seen.append(ctx), **options)
    assert r.status == "infeasible" and not seen
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _milp().solve(node_callback=lambda ctx, _: None, **options)


def test_only_a_class_with_a_tree_takes_it(monkeypatch):
    """The option passes ``_crate_declines``; ``_solve_by_crate`` asks only a class with a tree."""
    assert S._crate_declines({"node_callback": lambda ctx, model: None}) is None
    asked = []
    ask = S._ask_crate

    def spy(model, which, *args, **kwargs):
        asked.append(which)
        return ask(model, which, *args, **kwargs)

    monkeypatch.setattr(S, "_ask_crate", spy)
    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=0.0, ub=4.0)
    m.subject_to(x[0] + x[1] <= 3.0)
    m.maximize(x[0] + 2.0 * x[1])
    seen = []
    r = m.solve(node_callback=lambda ctx, _: seen.append(ctx))
    assert "lp" not in asked and r.status == "optimal"
    _milp().solve(node_callback=lambda ctx, _: seen.append(ctx))
    assert "linear" in asked and seen


def test_the_python_routes_still_call_it(python_routes):
    seen = []
    r = _milp().solve(node_callback=lambda ctx, _: seen.append(ctx))
    assert r.algorithm_route.startswith("native-milp") and seen


def test_a_debugger_and_a_callback_both_look():
    from discopt.debug.engine import Control
    from discopt.debug.session import DebugSession

    class Steps:
        kinds: set[str] = set()

        def interact(self, ctx, session):
            self.kinds.add(str(ctx.checkpoint))
            return Control.STEPI

    steps, seen = Steps(), []
    plain = _milp().solve()
    debug = DebugSession(steps)
    r = _milp().solve(node_callback=lambda ctx, _: seen.append(ctx), debug=debug)
    assert {"iter_start", "terminated"} <= steps.kinds
    assert [c.node_count for c in seen] == sorted(c.node_count for c in seen) and len(seen) > 1
    assert (r.objective, r.bound, r.node_count) == (plain.objective, plain.bound, plain.node_count)


def _concave_maximum() -> dm.Model:
    """A convex problem written as a maximum, whose value is far from 0."""
    rng = np.random.default_rng(1)
    m = dm.Model()
    x = m.integer("x", 8, lb=0, ub=9)
    m.maximize(
        100 - dm.sum([(x[i] - c) ** 2 for i, c in enumerate(rng.uniform(0, 9, 8))]) - x[0] ** 4
    )
    for row in rng.integers(2, 12, (3, 8)):
        m.subject_to(dm.sum([int(w) * x[i] for i, w in enumerate(row)]) <= 2 * int(row.sum()))
    return m


def _has_the_sense_of(seen, objective):
    """Whether every value and bound told of for a maximum lies on its side of ``objective``."""
    room = 1e-4 * abs(objective)
    best = [c.incumbent_obj for c in seen if c.incumbent_obj is not None]
    bounds = [c.best_bound for c in seen if c.best_bound is not None]
    assert best and bounds
    assert all(0 < v <= objective + room for v in best)
    assert all(b >= objective - room for b in bounds)
    assert max(c.node_bound for c in seen) >= objective - room


@pytest.mark.parametrize(
    "build, route, options",
    [
        (_milp, "native-milp", {}),
        # A convex MINLP reaches NLP-BB only when asked: its automatic pick is deleted.
        (_concave_maximum, "nlp-bb", {"nlp_bb": True}),
        (_array, "spatial-bb", {}),
    ],
    ids=["linear", "convex", "spatial"],
)
def test_the_engines_behind_the_crate_give_the_sense_of_the_model_too(
    python_routes, build, route, options
):
    seen = []
    r = build().solve(time_limit=120, node_callback=lambda ctx, model: seen.append(ctx), **options)
    assert r.algorithm_route.startswith(route) and r.status == "optimal"
    _has_the_sense_of(seen, r.objective)


def test_the_sign_stays_when_another_engine_goes_on(monkeypatch):
    """The review of #2970: the crate leaves a maximum open and the Python spatial tree, the
    engine that goes on from it, calls the same callback."""
    seen, from_the_crate = [], []
    ask = S._ask_crate

    def left_open(*args, **kwargs):
        result = ask(*args, **kwargs)
        from_the_crate.append(len(seen))
        return result

    monkeypatch.setattr(S, "_ask_crate", left_open)
    monkeypatch.setattr(S, "_crate_left_open", lambda result: True)
    r = _concave_maximum().solve(time_limit=120, node_callback=lambda ctx, model: seen.append(ctx))
    assert "spatial-bb" in r.algorithm_route and r.status == "optimal"
    told = from_the_crate[-1]
    assert 0 < told < len(seen)  # both engines called it
    _has_the_sense_of(seen[:told], r.objective)
    _has_the_sense_of(seen[told:], r.objective)
