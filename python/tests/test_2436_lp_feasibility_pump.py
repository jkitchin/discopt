"""#2436 step 2: the LP feasibility pump on the McCormick relaxation, and its use as the
native kernel's first seed source on a model with too many free integers to enumerate.

Measured alone at 30 s on #2436's 16 crudeoil / nuclear14 / waterno2 / chp instances:
9 verified points, against 2 for ``primal_heuristics.round_and_fix`` (performance
plan section 125).
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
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


def _seed_candidates(monkeypatch, flag: str):
    monkeypatch.setenv(FLAG, flag)
    m = _cardinality_model()
    lb, ub = _get_variable_bounds(m)
    S.LP_PUMP_STATS.clear()
    origin: list = []
    gen = S._native_kernel_seed_candidates(
        m, lb, ub, lb.shape[0], time.perf_counter() + 20.0, origin=origin
    )
    # All candidates, not the first: since #2441 item 3 the nonconvex pump runs
    # ahead of the LP pump, and it must not keep the LP pump from running.
    cands = list(gen)
    return m, cands


def test_seed_runs_the_pump_first_on_many_free_integers(monkeypatch):
    """12 free binaries exceed the seed's enumeration cap (10), so before #2436 the
    seed's candidate came from the NLP relaxation's rounding sub-NLP. The LP pump
    now runs there and supplies one (after the nonconvex pump of #2441 item 3, whose
    points do not close its gate).

    Undercover's LP reference is off here: since #2492 graduated it, undercover finds
    this model's point in the seed and closes the gate (as #2456 measured undercover
    should); ``test_seed_undercover_lp_reference_closes_the_pump_gate`` pins that."""
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "0")
    m, cands = _seed_candidates(monkeypatch, "1")
    assert S.LP_PUMP_STATS["fired"] == 1 and S.LP_PUMP_STATS["found"] == 1
    assert cands and any(verify_point(m, c).ok for c in cands)

    _m, _cands = _seed_candidates(monkeypatch, "0")
    assert S.LP_PUMP_STATS["fired"] == 0


def test_seed_undercover_lp_reference_closes_the_pump_gate(monkeypatch):
    """#2492: with undercover's LP reference (default ON) the seed's undercover yields a
    verified point on this model, so the LP pump's "nothing found yet" gate stays shut."""
    monkeypatch.delenv("DISCOPT_UNDERCOVER_LP_REF", raising=False)
    m, cands = _seed_candidates(monkeypatch, "1")
    assert cands and verify_point(m, cands[0]).ok
    assert S.LP_PUMP_STATS["fired"] == 0


def test_seed_skips_the_pump_when_enumeration_applies(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    m = _cardinality_model(n=8)  # 8 free binaries: within the enumeration cap
    lb, ub = _get_variable_bounds(m)
    S.LP_PUMP_STATS.clear()
    gen = S._native_kernel_seed_candidates(m, lb, ub, lb.shape[0], time.perf_counter() + 10.0)
    next(gen, None)
    gen.close()
    assert S.LP_PUMP_STATS["fired"] == 0
    assert np.all(np.isfinite(lb))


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


# --- #2436 step 0: the projection's LP engine, its fallback, the sub-NLP cap ---


@pytest.mark.parametrize(
    "engine, highs, expected",
    [
        ("auto", True, ("auto", "highs")),
        ("highs", True, ("auto", "highs")),
        ("rust", True, ("auto",)),
        ("auto", False, ("auto",)),
    ],
)
def test_projection_engines_follow_the_engine_switch(monkeypatch, engine, highs, expected):
    """The pre-step-0 engine first; HiGHS only as the fallback, and never under
    ``DISCOPT_LP_ENGINE=rust`` or without ``highspy``."""
    import discopt._optional_highs as OH
    from discopt._relax.lp_feasibility_pump import _projection_engines

    monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    monkeypatch.setattr(OH, "highs_available", lambda: highs)
    assert _projection_engines() == expected


def test_projection_falls_back_to_the_other_engine(monkeypatch):
    """A projection the first engine returns no point for is retried on the next."""
    import discopt._relax.lp_feasibility_pump as P
    import discopt._relax.milp_relaxation as MR

    calls: list[str] = []
    real = MR.MilpRelaxationModel.solve

    def solve(self, *a, backend="auto", **k):
        calls.append(backend)
        if backend == "first":
            return MR.MilpRelaxationResult(status="error")
        return real(self, *a, backend="simplex", **k)

    monkeypatch.setattr(P, "_projection_engines", lambda: ("first", "simplex"))
    monkeypatch.setattr(MR.MilpRelaxationModel, "solve", solve)
    m = _cardinality_model()
    lb, ub = _get_variable_bounds(m)
    stats: dict = {}
    pump = lp_feasibility_pump(
        m, lb, ub, _get_integer_mask(m), time.perf_counter() + 20.0, stats=stats
    )
    x = next(pump, None)
    pump.close()
    assert x is not None and verify_point(m, x).ok
    assert calls[:2] == ["first", "simplex"]
    assert stats["engine_fallbacks"] == stats["rounds"] >= 2


def test_first_projection_without_an_optimum_starts_from_any_point(monkeypatch):
    """The model objective's LP has no optimum (on a declared box it can be
    unbounded): the pump starts from a zero-objective projection instead of quitting
    after one round (unitcommit2: 1 round, 1.2 s)."""
    import discopt._relax.lp_feasibility_pump as P
    import discopt._relax.milp_relaxation as MR

    seen: list[bool] = []
    real = MR.MilpRelaxationModel.solve

    def solve(self, *a, **k):
        first = not seen
        seen.append(bool(np.any(self._c)))
        if first:
            return MR.MilpRelaxationResult(status="error")
        return real(self, *a, **k)

    monkeypatch.setattr(P, "_projection_engines", lambda: ("simplex",))
    monkeypatch.setattr(MR.MilpRelaxationModel, "solve", solve)
    m = _cardinality_model()
    lb, ub = _get_variable_bounds(m)
    stats: dict = {}
    pump = lp_feasibility_pump(
        m, lb, ub, _get_integer_mask(m), time.perf_counter() + 20.0, stats=stats
    )
    x = next(pump, None)
    pump.close()
    assert x is not None and verify_point(m, x).ok
    assert seen[0] is True and seen[1] is False  # model objective, then zero
    assert stats["rounds"] >= 3


def test_pump_sub_nlp_cap_bounds_its_refutation(monkeypatch):
    """Every pump sub-NLP passes ``bound_refutation=True``, so ``time_budget`` holds
    the node-FBBT refutation pass too (#2431; ct4: 12.1 s of a 5 s cap)."""
    import discopt._relax.primal_heuristics as PH

    kw_seen: list[dict] = []
    real = PH.subnlp

    def spy(*a, **k):
        kw_seen.append(k)
        return real(*a, **k)

    monkeypatch.setattr(PH, "subnlp", spy)
    m = _cardinality_model()
    lb, ub = _get_variable_bounds(m)
    pump = lp_feasibility_pump(m, lb, ub, _get_integer_mask(m), time.perf_counter() + 20.0)
    next(pump, None)
    pump.close()
    assert kw_seen, "the pump ran no sub-NLP"
    assert all(k.get("bound_refutation") is True and k.get("time_budget") for k in kw_seen)


def test_seed_pump_is_charged_to_the_ledger_and_switched(monkeypatch):
    """#2441 ledger: the seed's pump call is ``lp_feasibility_pump``; inside a solve
    switched off it declines without running."""
    from discopt import _heuristic_ledger as ledger
    from discopt import solver_tuning
    from discopt._relax import lp_feasibility_pump as P
    from discopt.solver_tuning import SolverTuning

    ran = []

    def fake_pump(*a, **k):
        ran.append(1)
        yield np.zeros(2)
        yield np.ones(2)

    monkeypatch.setattr(P, "lp_feasibility_pump", fake_pump)
    args = (None, np.zeros(2), np.ones(2), np.ones(2, dtype=bool), float("inf"))
    kw = dict(evaluator=None, backend=None, nlp_options=None)
    with ledger.scope() as led:
        px = S._lp_pump_first_point(*args, **kw)
    np.testing.assert_array_equal(px, np.zeros(2))
    assert led.per["lp_feasibility_pump"]["calls"] == 1
    assert led.per["lp_feasibility_pump"]["found"] == 1
    tok = solver_tuning.set_current(SolverTuning(heur_lp_feasibility_pump="off"))
    try:
        with ledger.scope() as led:
            assert S._lp_pump_first_point(*args, **kw) is None
        assert "lp_feasibility_pump" not in led.per
    finally:
        solver_tuning.reset_current(tok)
    assert ran == [1]
