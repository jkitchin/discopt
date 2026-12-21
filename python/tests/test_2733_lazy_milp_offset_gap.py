"""#2733: the native lazy MILP stops on the objective the caller is handed.

``Model.solve(lazy_constraints=...)`` on a pure MILP runs the in-house lazy master,
which keeps the objective constant out of its LP (``obj_const=0``) and adds it
back afterwards. Its stopping test used the constant-free objective for the
relative denominator and the decomposition master's absolute tolerance, so a
shifted objective stopped at the root with a gap far above ``gap_tolerance``
(published ``feasible``), and a tight ``abs_gap_tolerance`` did not move where
the search stopped. The engine now takes the constant (for the relative
denominator only; every value it returns stays constant-free) and the caller's
absolute tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt.callbacks import CutResult
from discopt.modeling import Model

N = 30


def _knapsack(offset, scale=1.0, maximize=False, cardinality=None):
    m = Model()
    rng = np.random.default_rng(3)
    x = [m.binary(f"x{i}") for i in range(N)]
    w = rng.integers(20, 60, N)
    p = rng.integers(20, 60, N)
    for v in (w, np.roll(w, -3)):
        m.subject_to(sum(float(a) * b for a, b in zip(v, x)) <= int(w.sum() // 2))
    if cardinality is not None:
        m.subject_to(sum(x) <= cardinality)
    e = -sum((float(a) * scale) * b for a, b in zip(p, x)) + offset
    if maximize:
        m.maximize(-e)
    else:
        m.minimize(e)
    return m, x


def _noop(ctx, model):
    return []


def _solve(m, lazy, rel, absolute):
    return m.solve(
        lazy_constraints=lazy,
        threads=1,
        time_limit=60,
        gap_tolerance=rel,
        abs_gap_tolerance=absolute,
    )


def _assert_route(r):
    assert r.algorithm_route.startswith("native-milp-lazy"), r.algorithm_route


@pytest.mark.parametrize("maximize", [False, True], ids=["min", "max"])
@pytest.mark.parametrize("scaled", ["1", "0"], ids=["scaled", "legacy"])
def test_shifted_objective_searches_until_its_own_gap_closes(maximize, scaled, monkeypatch):
    monkeypatch.setenv("DISCOPT_OA_MASTER_GAP_SCALED", scaled)
    m, _ = _knapsack(757.0, maximize=maximize)
    r = _solve(m, _noop, 0.1, 1e-10)
    _assert_route(r)
    assert r.status == "optimal", (r.status, r.objective, r.bound, r.node_count)
    assert r.gap_certified
    assert abs(r.objective) == pytest.approx(0.0, abs=1e-6)
    assert abs(r.objective - r.bound) <= 0.1 * max(abs(r.objective), abs(r.bound)) + 1e-10


def test_large_offset_does_not_cancel_the_absolute_gap():
    # A constant that dwarfs the gap: the published pair is certified on the
    # absolute arm, computed before the constant is added.
    m, _ = _knapsack(1e9)
    r = _solve(m, _noop, 1e-12, 1e-6)
    _assert_route(r)
    assert r.status == "optimal", (r.status, r.objective, r.bound)
    m0, _ = _knapsack(0.0)
    r0 = _solve(m0, _noop, 1e-12, 1e-6)
    assert r.objective - 1e9 == pytest.approx(r0.objective, abs=1e-6)


def test_tight_absolute_tolerance_keeps_the_search_going():
    m, _ = _knapsack(0.0, scale=1e-7)
    loose = _solve(m, _noop, 1e-9, 1e-6)
    m, _ = _knapsack(0.0, scale=1e-7)
    tight = _solve(m, _noop, 1e-9, 1e-10)
    _assert_route(tight)
    assert loose.status == "optimal"
    assert tight.status == "optimal", (tight.status, tight.objective, tight.bound)
    assert tight.node_count > loose.node_count
    assert tight.objective - tight.bound <= 1e-10 + 1e-12


def test_rejecting_callback_on_a_shifted_objective():
    """A callback that vetoes points (so the master may restart) still certifies
    the shifted optimum, which matches the model with the row stated up front."""
    k = 6
    m, x = _knapsack(757.0, cardinality=None)
    calls = {"rejected": 0}

    def lazy(ctx, model):
        xr = [round(float(ctx.x_relaxation[i])) for i in range(N)]
        if sum(xr) > k:
            calls["rejected"] += 1
            return [CutResult(terms=[(v, 1.0) for v in x], sense="<=", rhs=float(k))]
        return []

    r = _solve(m, lazy, 0.1, 1e-10)
    _assert_route(r)
    assert calls["rejected"] > 0, "the callback never vetoed a point"
    ref_m, _ = _knapsack(757.0, cardinality=k)
    ref = ref_m.solve(threads=1, time_limit=60, gap_tolerance=1e-9)
    assert ref.status == "optimal"
    assert r.status == "optimal", (r.status, r.objective, r.bound)
    assert r.objective <= ref.objective + 0.1 * abs(ref.objective) + 1e-9
    assert r.bound <= ref.objective + 1e-9
