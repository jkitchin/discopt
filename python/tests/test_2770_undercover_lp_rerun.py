"""#2770: undercover out of time is ``time_limit``, and LP-only undercover cut short
by its pre-start cap is rerun in the heuristics-first second pass
(``DISCOPT_HEUR_FIRST_UC_LP_RERUN``).

Measured on sjup2 at ``time_limit=30``: the covering MIP takes 3.4-3.8 s, and when it
ran past undercover's cap the heuristic reported ``declined`` (the Rust MILP engine
reports a time stop as ``ITERATION_LIMIT``), so the second pass never reran it. On
nd_netgen-2000-3-4-b-a-ns_7 LP-only undercover stops at its ~5.1 s cap and finds the
point with 8.2 s; its scheduled slot skipped the LP reference it had tried, so no run
gave it more (``performance-plan.md`` section 192.14)."""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt.heuristics import HeuristicResult
from discopt.solvers import MILPResult, SolveStatus


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")


def _bilinear_chain():
    m = dm.Model("uc_chain")
    xs = [m.continuous(f"x{i}", lb=0, ub=2) for i in range(1, 5)]
    m.subject_to(xs[0] * xs[1] + xs[1] * xs[2] + xs[2] * xs[3] <= 3)
    m.subject_to(xs[0] * xs[3] >= 0.5)
    m.minimize(-(xs[0] + xs[1] + xs[2] + xs[3]))
    return m


def _budget_stop(monkeypatch):
    """The covering MIP stops on its budget with no cover, as the Rust engine reports it."""
    import discopt.solvers.milp_simplex as ms

    calls = []

    def stop(c, **kw):
        calls.append(kw.get("time_limit"))
        return MILPResult(status=SolveStatus.ITERATION_LIMIT, x=None, objective=None)

    monkeypatch.setattr(ms, "solve_milp", stop)
    return calls


def test_a_cover_mip_out_of_time_raises_cover_time_limit(monkeypatch):
    from discopt._relax import undercover as uc

    calls = _budget_stop(monkeypatch)
    with pytest.raises(uc.CoverTimeLimit, match="time limit"):
        uc.compute_cover(uc.cover_requirements(_bilinear_chain()), 4, time_limit=0.5)
    assert calls == [0.5]


def test_undercover_out_of_time_in_its_cover_is_time_limit_not_declined(monkeypatch):
    calls = _budget_stop(monkeypatch)
    r = H.undercover(_bilinear_chain(), time_limit=5.0, lp_reference="only")
    assert calls, "the covering MIP was not reached"
    assert r.status == "time_limit", (r.status, r.reason)
    assert "covering MIP" in r.reason


def test_a_cover_mip_with_no_cover_and_no_budget_stop_still_declines(monkeypatch):
    import discopt.solvers.milp_simplex as ms

    monkeypatch.setattr(
        ms,
        "solve_milp",
        lambda c, **kw: MILPResult(status=SolveStatus.INFEASIBLE, x=None, objective=None),
    )
    r = H.undercover(_bilinear_chain(), time_limit=5.0, lp_reference="only")
    assert r.status == "declined" and "found no cover" in r.reason


def _mixed():
    m = dm.Model("mixed")
    x = m.continuous("x", lb=-2, ub=2)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * x + y >= 1.5)
    m.minimize((x - 0.3) ** 2 + y)
    return m


@pytest.mark.parametrize("flag", ["1", "0"])
def test_lp_only_undercover_stopped_on_time_is_rerun_with_the_lp_reference(monkeypatch, flag):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_UC_LP_RERUN", flag)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_PRESTART_RERUN", raising=False)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_EXTEND", raising=False)
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LINEAR_ROWS", raising=False)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "1")
    monkeypatch.setenv("DISCOPT_HEUR_START_WORKER", "0")
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (H._clipped_midpoint(m), "x"))
    real = time.perf_counter
    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: real() + clock[0])
    calls: list = []

    def undercover(model, *, start=None, time_limit=None, deterministic=False, **k):
        mode = k.get("lp_reference")
        calls.append(("undercover", mode, round(float(time_limit), 3)))
        if mode == "only":
            clock[0] += float(time_limit)  # its cover MIP uses the whole cap
            return HeuristicResult("undercover", "time_limit", reason="time limit reached")
        if mode is None:  # the default reference order: the LP optimum first
            return HeuristicResult(
                "undercover", "found", x_flat=np.array([1.0, 1.0]), objective=1.49
            )
        return HeuristicResult("undercover", "declined", reason="fake")

    def decline_for(name):
        def f(model, *, start=None, time_limit=None, deterministic=False, **k):
            calls.append((name, None, round(float(time_limit), 3)))
            return HeuristicResult(name, "declined", reason="fake")

        return f

    def locks(model, *, start=None, time_limit=None, deterministic=False, **k):
        calls.append(("locks", None, round(float(time_limit), 3)))
        clock[0] += float(time_limit)  # runs to its cap, as on sjup2
        return HeuristicResult("locks", "time_limit", reason="time limit reached")

    for name, _ in S._HEUR_FIRST_SCHEDULE:
        monkeypatch.setattr(H, name, decline_for(name))
    monkeypatch.setattr(H, "undercover", undercover)
    monkeypatch.setattr(H, "locks", locks)
    out = S._heur_first_point(_mixed(), 30.0)
    ucs = [c for c in calls if c[0] == "undercover"]
    # locks takes 0.4 of the 9 s phase; LP-only undercover what is left.
    assert calls[0] == ("locks", None, pytest.approx(3.6, abs=0.05))
    assert ucs[0][1] == "only" and ucs[0][2] == pytest.approx(5.4, abs=0.05)
    # The scheduled slot skips the LP reference it already tried.
    assert all(c[1] == "off" for c in ucs[1:] if c[1] is not None)
    if flag == "0":
        assert out is None
        assert [c for c in ucs if c[1] is None] == []
        return
    rerun = [c for c in ucs if c[1] is None]
    assert len(rerun) == 1, calls
    # Twice its 5.4 s pre-start cap, capped by the 9 s extension; it runs first there.
    assert rerun[0][2] == pytest.approx(9.0, abs=0.05)
    second = calls[calls.index(ucs[0]) + 1 :]
    assert second[0] == rerun[0], second  # the first pass had no time left
    assert out is not None and out[2] == "undercover"


def test_flag_default_on(monkeypatch):
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_UC_LP_RERUN", raising=False)
    assert S._heur_first_uc_lp_rerun_enabled() is True
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_UC_LP_RERUN", "0")
    assert S._heur_first_uc_lp_rerun_enabled() is False
    monkeypatch.setenv(
        "DISCOPT_HEUR_FIRST_UC_LP_RERUN", "O"
    )  # a typo for 0 is refused, not read as ON
    with pytest.raises(ValueError):
        S._heur_first_uc_lp_rerun_enabled()


# ------------------------------------------------- DISCOPT_UNDERCOVER_FAST_COVER


def _rows_of_cover_mip(monkeypatch):
    import discopt.solvers.milp_simplex as ms

    shapes = []
    real = ms.solve_milp

    def spy(c, **kw):
        shapes.append(kw["A_ub"].shape)
        return real(c, **kw)

    monkeypatch.setattr(ms, "solve_milp", spy)
    return shapes


@pytest.mark.parametrize("flag", ["1", "0"])
def test_fast_cover_builds_one_row_per_bilinear_clause(monkeypatch, flag):
    from discopt._relax import undercover as uc

    monkeypatch.setenv("DISCOPT_UNDERCOVER_FAST_COVER", flag)
    shapes = _rows_of_cover_mip(monkeypatch)
    cl = uc.cover_requirements(_bilinear_chain())
    cov = uc.compute_cover(cl, 4)
    assert uc.cover_is_valid(cl, set(cov.columns)) and len(cov.columns) == 2
    n_choice = sum(1 for c in cl if len(c) > 1)
    assert n_choice == 4 and len(shapes) == 1
    if flag == "1":
        assert shapes[0] == (4, 4)  # one row per clause, one y per column, no z
    else:
        assert shapes[0] == (4 * 2 + 4, 4 + 4 * 2)  # z <= y per set, sum z >= 1


def test_fast_cover_reuses_a_cover_per_model_and_off_does_not(monkeypatch):
    from discopt._relax import undercover as uc

    m = _bilinear_chain()
    cl = uc.cover_requirements(m)
    cost = np.ones(4)
    for flag, expect in (("0", [False, False]), ("1", [False, True])):
        monkeypatch.setenv("DISCOPT_UNDERCOVER_FAST_COVER", flag)
        uc._COVER_CACHE.clear()
        shapes = _rows_of_cover_mip(monkeypatch)
        got = [
            uc.cached_cover(m, cl, 4, free_cost=cost, substitute=False, time_limit=None)
            for _ in range(2)
        ]
        assert [r for _, r in got] == expect
        assert len(shapes) == expect.count(False)
        assert got[0][0].columns == got[1][0].columns


def test_fast_cover_a_cached_entry_that_is_no_cover_raises(monkeypatch):
    from discopt._relax import undercover as uc

    monkeypatch.setenv("DISCOPT_UNDERCOVER_FAST_COVER", "1")
    m = _bilinear_chain()
    cl = uc.cover_requirements(m)
    cost = np.ones(4)
    uc._COVER_CACHE.clear()
    cov, _ = uc.cached_cover(m, cl, 4, free_cost=cost, substitute=False, time_limit=None)
    key = next(iter(uc._COVER_CACHE[m]))
    uc._COVER_CACHE[m][key] = uc.Cover(frozenset(), cov.candidates, cov.status, cl)
    with pytest.raises(RuntimeError, match="does not cover"):
        uc.cached_cover(m, cl, 4, free_cost=cost, substitute=False, time_limit=None)


def test_fast_cover_flag_default_on(monkeypatch):
    from discopt._relax import undercover as uc

    monkeypatch.delenv("DISCOPT_UNDERCOVER_FAST_COVER", raising=False)
    assert uc.undercover_fast_cover_enabled() is True
    monkeypatch.setenv("DISCOPT_UNDERCOVER_FAST_COVER", "0")
    assert uc.undercover_fast_cover_enabled() is False
    monkeypatch.setenv(
        "DISCOPT_UNDERCOVER_FAST_COVER", "O"
    )  # a typo for 0 is refused, not read as ON
    with pytest.raises(ValueError):
        uc.undercover_fast_cover_enabled()
