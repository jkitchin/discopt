"""#2892: finite bounds for the open factors of a mixed-integer model
(``discopt._relax.open_factor_bounds``), and the heuristics-first hand-offs around it."""

from __future__ import annotations

import time
from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import open_factor_bounds as ofb
from discopt._relax.block_symmetry import PolyModel
from discopt._relax.model_utils import flat_variable_bounds
from discopt._tape_nlp_evaluator import build_evaluator, jax_fallback_evaluator

INF = np.inf


def _poly(objective, rows, lb, ub, integer):
    n = len(lb)

    def exact(terms):
        return {tuple(sorted(k)): Fraction(c) for k, c in terms.items()}

    is_int = np.zeros(n, dtype=bool)
    is_int[list(integer)] = True
    return PolyModel(
        n=n,
        objective=exact(objective),
        rows=[(s, exact(t)) for s, t in rows],
        lb=np.array(lb, dtype=float),
        ub=np.array(ub, dtype=float),
        integer=is_int,
        pinned=np.zeros(n, dtype=bool),
    )


def _square(a, b):
    """``(x_a - x_b)**2`` as terms."""
    return {(a, a): 1, (a, b): -2, (b, b): 1}


def _times(terms, j, c):
    return {(*k, j): c * v for k, v in terms.items()}


def test_dominated_level_behind_a_square():
    # min x0  s.t. (b1 - b2)**2 * (x0 - 50) >= 0
    s = _square(1, 2)
    row = {**_times(s, 0, 1), **{k: -50 * v for k, v in s.items()}}
    m = _poly({(0,): 1}, [(">=", row)], [0, 0, 0], [INF, 1, 1], [1, 2])
    lb, ub, implied, dominated = ofb.open_factor_bounds(m)
    assert (implied, dominated) == (0, 1)
    assert ub[0] == 50.0 and lb[0] == 0.0


def test_no_dominated_bound_when_growing_helps():
    s = _square(1, 2)
    row = {**_times(s, 0, 1), **{k: -50 * v for k, v in s.items()}}
    m = _poly({(0,): -1}, [(">=", row)], [0, 0, 0], [INF, 1, 1], [1, 2])
    assert ofb.open_factor_bounds(m) is None


def test_no_dominated_bound_when_the_coefficient_changes_sign():
    # (b1 - b2) (x0 - 50) >= 0: with b1 = 0, b2 = 1 it is x0 <= 50, with b1 = 1 x0 >= 50.
    row = {(0, 1): 1, (0, 2): -1, (1,): -50, (2,): 50}
    m = _poly({(0,): 1}, [(">=", row)], [0, 0, 0], [INF, 1, 1], [1, 2])
    assert ofb.open_factor_bounds(m) is None


def test_no_dominated_bound_through_another_equality():
    # x0 also sets x3 (a bounded column), so lowering x0 moves x3.
    s = _square(1, 2)
    row = {**_times(s, 0, 1), **{k: -50 * v for k, v in s.items()}}
    link = {(0,): 1, (3, 1): -1000, (3,): -1}
    m = _poly({(0,): 1}, [(">=", row), ("==", link)], [0] * 4, [INF, 1, 1, INF], [1, 2])
    assert ofb.open_factor_bounds(m) is None


def test_implied_bound_needs_the_one_hot_row():
    # x0 (b1 + 2 b2 + 3 b3) <= x4 <= 60
    row = {(0, 1): 1, (0, 2): 2, (0, 3): 3, (4,): -1}
    pick = {(1,): 1, (2,): 1, (3,): 1, (): -1}
    lb, ub = [0] * 5, [INF, 1, 1, 1, 60]
    args = ({(0,): -1}, lb, ub, [1, 2, 3])
    m = _poly(args[0], [("<=", row), ("==", pick)], *args[1:])
    out = ofb.open_factor_bounds(m)
    assert out is not None and out[2] == 1 and out[1][0] == 60.0
    # Without the row every binary can be 0, and x0 has no bound.
    assert ofb.open_factor_bounds(_poly(args[0], [("<=", row)], *args[1:])) is None


def test_mirror_side_and_ge_row():
    # -x0 (1 + b1) >= x2 - 10 with x0 open below: x0 >= -10 ... mirrored.
    row = {(0,): 1, (0, 1): 1, (2,): -1, (): 10}  # x0 (1 + b1) - x2 + 10 >= 0
    m = _poly({(0,): 1}, [(">=", row)], [-INF, 0, 0], [5, 1, 4], [1])
    lb, _ub, implied, _d = ofb.open_factor_bounds(m)
    assert implied == 1
    assert lb[0] == -10.0


def test_a_column_open_on_both_sides():
    # x0 * (1 + b) <= 6 and x0 * (1 + b) >= -4, x0 free
    prod = {(0,): 1, (0, 1): 1}
    m = _poly(
        {(1,): 1},
        [("<=", {**prod, (): -6}), (">=", {**prod, (): 4})],
        [-INF, 0],
        [INF, 1],
        [1],
    )
    lb, ub, implied, dominated = ofb.open_factor_bounds(m)
    assert (implied, dominated) == (2, 0)
    assert (lb[0], ub[0]) == (-4.0, 6.0)


def test_a_convex_model_is_left_alone():
    m = dm.Model("convex")
    x = m.continuous("x", shape=(2,), lb=0)
    k = m.integer("k", lb=0, ub=5)
    m.subject_to(x[0] + x[1] >= 1.5 * k)
    m.minimize(x[0] ** 2 + x[1] ** 2 - 3 * k)
    before = [np.array(v.ub) for v in m._variables]
    hits = ofb.OPEN_FACTOR_STATS["convex"]
    ev = build_evaluator(m, lambda: jax_fallback_evaluator(m))
    assert ofb.close_open_factors(m, ev, time.perf_counter() + 5.0) == 0
    assert ofb.OPEN_FACTOR_STATS["convex"] == hits + 1
    assert all(np.array_equal(a, v.ub) for a, v in zip(before, m._variables))


def test_random_models_keep_their_optimum():
    """Differential: closing the bounds changes neither the optimal value (enumeration over
    a wide integer box) nor cuts every optimum."""
    rng = np.random.default_rng(2892)
    closed = 0
    wide = np.arange(0, 41)
    for _ in range(300):
        c0 = int(rng.integers(-1, 3))
        level = int(rng.integers(0, 12))
        q = rng.integers(-2, 3, size=3)
        # q-form squared times (x - level) >= 0, and x (a + b1 + b2) <= r + 5 b1
        sq = {}
        for i, qi in enumerate((q[0], q[1], q[2]), start=1):
            for k, qk in enumerate((q[0], q[1], q[2]), start=1):
                key = tuple(sorted((i, k)))
                sq[key] = sq.get(key, 0) + int(qi * qk)
        rows = [(">=", {**_times(sq, 0, 1), **{k: -level * v for k, v in sq.items()}})]
        a, rhs = int(rng.integers(0, 2)), int(rng.integers(0, 30))
        if rng.random() < 0.5:
            rows.append(("<=", {(0,): a, (0, 1): 1, (0, 2): 1, (): -rhs, (1,): -5}))
            if rng.random() < 0.5:
                rows.append(("==", {(1,): 1, (2,): 1, (3,): 1, (): -1}))
        c = rng.integers(-3, 4, size=3)
        obj = {(0,): c0, (1,): int(c[0]), (2,): int(c[1]), (3,): int(c[2])}
        rows = [(s, {k: v for k, v in t.items() if v}) for s, t in rows]
        rows = [(s, t) for s, t in rows if t]
        m = _poly({k: v for k, v in obj.items() if v}, rows, [0] * 4, [INF, 1, 1, 1], [1, 2, 3])
        out = ofb.open_factor_bounds(m)
        if out is None:
            continue
        closed += 1

        def best(top):
            values = []
            for x in wide[wide <= top + 1e-9]:
                for bits in range(8):
                    p = (int(x), bits & 1, bits >> 1 & 1, bits >> 2 & 1)

                    def value(t):
                        return sum(v * np.prod([p[j] for j in k]) for k, v in t.items())

                    if all(
                        value(t) >= 0 if s == ">=" else value(t) <= 0 if s == "<=" else not value(t)
                        for s, t in rows
                    ):
                        values.append(value(obj))
            return min(values, default=None)

        assert out[1][0] < 40, "the enumeration box must hold the closed one"
        assert best(out[1][0]) == best(40)
    assert closed > 50


def _switch_cost_model():
    """A ``wager``-like model: a cost column behind the square of a binary difference."""
    m = dm.Model("switch")
    x = m.continuous("x", lb=0)
    w = m.continuous("w", lb=0)
    b = m.binary("b", shape=(3,))
    m.subject_to((b[0] - b[1]) ** 2 * x - 100 * (b[0] - b[1]) ** 2 >= 0)
    m.subject_to(w * (b[0] + 2 * b[1] + 3 * b[2]) <= 30)
    m.subject_to(b[0] + b[1] + b[2] == 1)
    m.minimize(x - w * b[0] - 5 * w * b[2] + 120 * b[2])
    return m


def _close(model):
    ev = build_evaluator(model, lambda: jax_fallback_evaluator(model))
    return ofb.close_open_factors(model, ev, time.perf_counter() + 10.0)


def test_close_open_factors_on_a_model():
    m = _switch_cost_model()
    assert _close(m) == 2
    _lb, ub = flat_variable_bounds(m)
    assert ub[0] == 100.0 and ub[1] == 30.0


def test_continuous_and_disjunctive_models_are_left_alone():
    m = dm.Model("c")
    x = m.continuous("x", lb=0)
    y = m.continuous("y", lb=1, ub=2)
    m.subject_to(x * y >= 1)
    m.minimize(x)
    assert _close(m) == 0

    g = _switch_cost_model()
    z = g._variables[0]
    g.either_or([[z >= 3], [z <= 1]], name="d")
    assert _close(g) == 0


@pytest.mark.usefixtures("python_routes")
@pytest.mark.parametrize("flag", ["0", "1"])
def test_solve_restores_the_box_and_agrees(monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_OPEN_FACTOR_BOUNDS", flag)
    before = ofb.OPEN_FACTOR_STATS["applied"]
    m = _switch_cost_model()
    r = m.solve(time_limit=20)
    _lb, ub = flat_variable_bounds(m)
    assert not np.isfinite(ub[0]) or ub[0] > 1e18
    assert ofb.OPEN_FACTOR_STATS["applied"] - before == int(flag)
    if r.objective is not None:
        assert r.objective >= 70.0 - 1e-3  # b2 = 1: x = 0, w = 10, 120 - 50
    if flag == "1":
        assert r.status == "optimal"
        assert r.objective == pytest.approx(70.0, abs=1e-3)


@pytest.mark.parametrize("proved", [False, True])
def test_a_model_proved_convex_is_left_alone(monkeypatch, proved):
    """The look before the crate writes rows as cones, which the quick one here does not:
    its answer stands (59 bounds of MINLPLib ``ndcc12persp`` were closed for nothing)."""
    import discopt.solver as solver

    def look(*_args, on_convex=None, **_kwargs):
        if proved:
            on_convex()

    monkeypatch.setattr(solver, "_solve_by_crate", look)
    before = ofb.OPEN_FACTOR_STATS["calls"]
    _switch_cost_model().solve(time_limit=60, max_nodes=1)
    assert (ofb.OPEN_FACTOR_STATS["calls"] - before == 0) == proved


def test_flag_refuses_garbage(monkeypatch):
    monkeypatch.setenv("DISCOPT_OPEN_FACTOR_BOUNDS", "maybe")
    with pytest.raises(ValueError, match="DISCOPT_OPEN_FACTOR_BOUNDS"):
        ofb.open_factor_bounds_enabled()


def test_a_dive_point_ends_the_phase(monkeypatch):
    from discopt import solver as S

    point = (np.zeros(2), 1.5, "lp_dive")

    class Dive:
        t0 = time.perf_counter()

        def __init__(self, ready):
            self.ready = ready

        def has_point(self):
            return self.ready

        def result(self, deadline=None):
            return point

    for ready, want in ((True, point), (False, None)):
        token = S._HEUR_FIRST_DIVE.set(Dive(ready))
        try:
            assert S._heur_first_dive_answer() is want
        finally:
            S._HEUR_FIRST_DIVE.reset(token)
    assert S._heur_first_dive_answer() is None
