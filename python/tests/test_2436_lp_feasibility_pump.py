"""#2436 step 2: the LP feasibility pump on the McCormick relaxation, and its use on the
native kernel route after the capped trial finds nothing, on a model with too many free
integers for the seed to enumerate: a verified pump point seeds a second kernel pass.

Measured alone at 30 s on #2436's 16 crudeoil / nuclear14 / waterno2 / chp instances:
9 verified points, against 2 for ``primal_heuristics.feasibility_pump`` (performance
plan section 124).
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import discopt.solver as S
import pytest
from discopt._relax.lp_feasibility_pump import (
    lp_feasibility_pump,
    lp_feasibility_pump_enabled,
)
from discopt._relax.primal_heuristics import _get_integer_mask, _get_variable_bounds
from discopt.validation.feasibility import verify_point

FLAG = "DISCOPT_LP_FEASIBILITY_PUMP"


def _cardinality_model(n: int = 12):
    """Half of ``n`` binaries on; a continuous ``x_i`` lives only under ``y_i``, and
    ``sum x_i^2`` needs most of them near their top; x = 0 violates ``sum y = n/2``."""
    m = dm.Model("pump")
    # Scalar variables, as ``from_nl`` builds them: the kernel seed indexes the
    # flat vector by variable.
    y = [m.binary(f"y{i}") for i in range(n)]
    x = [m.continuous(f"x{i}", lb=0, ub=2) for i in range(n)]
    m.subject_to(sum(y) == n // 2)
    for i in range(n):
        m.subject_to(x[i] <= 2 * y[i])
    m.subject_to(sum(xi * xi for xi in x) >= 3.0 * n / 2)
    m.subject_to(x[0] * x[1] + y[2] <= 1.5)
    m.minimize(sum(x) + sum(dm.exp(xi) * 0.01 for xi in x))
    return m


def test_flag_is_default_on(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert lp_feasibility_pump_enabled()
    monkeypatch.setenv(FLAG, "0")
    assert not lp_feasibility_pump_enabled()


@pytest.mark.smoke
def test_pump_yields_a_point_that_verifies():
    m = _cardinality_model()
    lb, ub = _get_variable_bounds(m)
    stats: dict = {}
    pump = lp_feasibility_pump(
        m, lb, ub, _get_integer_mask(m), time.perf_counter() + 20.0, stats=stats
    )
    x = next(pump, None)
    pump.close()
    assert x is not None, stats
    assert verify_point(m, x).ok
    assert stats["built"] == 1 and stats["rounds"] >= 2 and stats["subnlps"] >= 1


def test_pump_does_nothing_past_its_deadline():
    m = _cardinality_model()
    lb, ub = _get_variable_bounds(m)
    stats: dict = {}
    pts = list(
        lp_feasibility_pump(m, lb, ub, _get_integer_mask(m), time.perf_counter() - 1.0, stats=stats)
    )
    assert pts == [] and stats == {}


def test_pump_without_integers_yields_nothing():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(x * x >= 0.25)
    m.minimize(x)
    lb, ub = _get_variable_bounds(m)
    assert list(lp_feasibility_pump(m, lb, ub, _get_integer_mask(m), time.perf_counter() + 5)) == []


def _pump_seed(monkeypatch, flag: str, n: int = 12):
    monkeypatch.setenv(FLAG, flag)
    m = _cardinality_model(n)
    lb, ub = _get_variable_bounds(m)
    S.LP_PUMP_STATS.clear()
    val, x = S._native_kernel_lp_pump_seed(
        m, lb, ub, 1.0, 0.0, lb.shape[0], time.perf_counter() + 20.0
    )
    return m, val, x


def test_pump_seed_returns_a_verified_point_on_many_free_integers(monkeypatch):
    """12 free binaries exceed the seed's enumeration cap (10)."""
    m, val, x = _pump_seed(monkeypatch, "1")
    assert S.LP_PUMP_STATS["fired"] == 1 and S.LP_PUMP_STATS["found"] == 1
    vr = verify_point(m, x, with_objective=True)
    assert vr.ok and val == pytest.approx(vr.objective)

    _m, val, x = _pump_seed(monkeypatch, "0")
    assert (val, x) == (None, None) and S.LP_PUMP_STATS["fired"] == 0


def test_pump_seed_skips_when_enumeration_applies(monkeypatch):
    _m, val, _x = _pump_seed(monkeypatch, "1", n=8)  # within the enumeration cap
    assert val is None and S.LP_PUMP_STATS["fired"] == 0


def test_seed_phase_no_longer_runs_the_pump(monkeypatch):
    """Ahead of the trial the pump took 6 s on batch0812_nc for nothing (the trial
    then certifies) and cost oil the point its trial finds."""
    monkeypatch.delenv(FLAG, raising=False)
    m = _cardinality_model()
    lb, ub = _get_variable_bounds(m)
    S.LP_PUMP_STATS.clear()
    gen = S._native_kernel_seed_candidates(m, lb, ub, lb.shape[0], time.perf_counter() + 20.0)
    next(gen, None)
    gen.close()
    assert S.LP_PUMP_STATS["fired"] == 0


def test_a_pump_point_seeds_a_second_kernel_pass_after_an_empty_trial(monkeypatch):
    """The capped trial (forced to one node here) ends with no incumbent; the pump's
    verified point then seeds a second, uncapped kernel pass."""
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "1")
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL", "0")
    monkeypatch.setattr(S, "_native_kernel_seed", lambda *a, **k: (None, None))
    from discopt import _rust

    real = _rust.solve_spatial_tree_py
    calls: list = []

    def wrapped(**kw):
        if "rel_gap_tol" not in kw:  # the root probe, not the main kernel call
            return real(**kw)
        calls.append(kw.get("initial_incumbent"))
        if len(calls) == 1:
            kw = dict(kw, max_nodes=1)
            res = real(**kw)
            res["incumbent"] = None
            res["status"] = "node_limit"
            return res
        return real(**kw)

    monkeypatch.setattr(_rust, "solve_spatial_tree_py", wrapped)
    S.LP_PUMP_STATS.clear()
    S.KERNEL_SEED_GATE_STATS.clear()
    r = _cardinality_model().solve(time_limit=60, max_nodes=500)
    if not r.algorithm_route.startswith("native-spatial") and len(calls) < 1:
        pytest.skip(f"model not on the kernel route here: {r.algorithm_route}")
    assert S.KERNEL_SEED_GATE_STATS["trial"] == 1
    assert S.KERNEL_SEED_GATE_STATS["pump_seeded"] == 1
    assert len(calls) == 2 and calls[0] is None and calls[1] is not None
    assert r.algorithm_route.startswith("native-spatial")
    assert r.x is not None and r.objective is not None


def test_pump_stops_at_its_round_cap_with_no_clock():
    """Under ``deterministic=True`` the seed deadline can be infinite; the round cap
    is what ends a pump that finds nothing."""
    m = dm.Model("never")
    y = [m.binary(f"y{i}") for i in range(12)]
    m.subject_to(sum(y) == 6)
    m.subject_to(sum(y[:6]) >= 7)  # infeasible: the pump can only cycle
    m.minimize(sum(y))
    lb, ub = _get_variable_bounds(m)
    stats: dict = {}
    pts = list(
        lp_feasibility_pump(
            m, lb, ub, _get_integer_mask(m), float("inf"), max_rounds=5, stats=stats
        )
    )
    assert pts == []
    assert stats.get("rounds", 0) <= 6  # the first LP plus at most 5 projections
