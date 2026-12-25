"""#2470: the HiGHS primal phase on the in-house LP/NLP-BB master.

``DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE`` (default ON): once the in-house tree has run
a share of the budget without closing the gap, the HiGHS lazy master runs with the
same separator from inside the tree's check-in, and its incumbent is offered to the
running tree. The phase is a heuristic: its points are verified by the route's
separator and its bound is never reported. Both halves of that are pinned here.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest

pytest.importorskip("highspy")


def _model():
    m = dm.Model("issue_2470_phase")
    xs = [m.continuous(f"x{i}", lb=0.0, ub=5.0) for i in range(4)]
    ys = [m.binary(f"y{i}") for i in range(4)]
    for xi, yi in zip(xs, ys):
        m.subject_to(xi <= 5.0 * yi)
    m.subject_to(sum(xs) >= 6.0)
    m.subject_to(sum(ys) <= 3)
    m.minimize(sum((xi - 2.5) ** 2 for xi in xs) + sum(2.0 * yi for yi in ys))
    return m


def _solve(monkeypatch, flag: str, *, fake_bound: float | None = None):
    import discopt.solvers.milp_highs as mh
    import discopt.solvers.oa as oa
    from discopt.solvers.oa import solve_lp_nlp_bb

    monkeypatch.setenv("DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE", flag)
    # Fire at the first check-in, so the test does not depend on machine speed.
    monkeypatch.setattr(oa, "_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE", 0.0)
    phase_calls = [0]
    real = mh.solve_milp_with_lazy_cuts

    def _spy(**kw):
        phase_calls[0] += 1
        res = real(**kw)
        if fake_bound is not None:
            # A HiGHS bound far above the optimum: if it were ever merged, the
            # route would report it.
            import dataclasses

            res = dataclasses.replace(res, bound=fake_bound)
        return res

    monkeypatch.setattr(mh, "solve_milp_with_lazy_cuts", _spy)
    res = solve_lp_nlp_bb(
        _model(),
        time_limit=60.0,
        milp_solver="simplex",
        termination_hook=lambda ctx: False,
    )
    stats = res.mip_nlp_trace["summary"]["callback_stats"]
    return res, stats, phase_calls[0]


@pytest.fixture
def lazy_tree(monkeypatch):
    """These models' nonlinear part fits the #2895 term block, and the route then goes
    straight to plain MILP rounds. The tests using this are about the lazy tree."""
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")


@pytest.mark.usefixtures("lazy_tree")
def test_the_phase_runs_and_the_route_still_certifies(monkeypatch):
    ref, _, calls_off = _solve(monkeypatch, "0")
    assert calls_off == 0
    res, stats, calls = _solve(monkeypatch, "1")
    phase = stats["highs_primal_phase"]
    assert calls == 1 and phase["ran"], phase
    assert phase["trigger_s"] >= 0.0 and phase["status"]
    assert res.status == "optimal" and ref.status == "optimal"
    assert res.objective == pytest.approx(ref.objective, rel=1e-6)
    assert res.bound <= res.objective + 1e-6


def test_the_phase_bound_is_never_reported(monkeypatch):
    """The phase's HiGHS bound is dropped where the phase returns.

    Pinned at the source: ``_merge_master_runs`` caps a merged bound at the second
    tree's incumbent, so an end-to-end check cannot tell a dropped bound from a
    clipped one.
    """
    import dataclasses

    import discopt.solvers.milp_highs as mh
    import numpy as np
    from discopt.solvers import MILPResult, SolveStatus
    from discopt.solvers.oa import _run_highs_primal_phase

    seen: dict = {}

    def _fake(**kw):
        seen.update(kw)
        rows = kw["lazy_callback"](np.array([1.0, 0.0]))
        assert rows
        return MILPResult(
            status=SolveStatus.TIME_LIMIT, x=None, objective=None, bound=1e9, node_count=3
        )

    monkeypatch.setattr(mh, "solve_milp_with_lazy_cuts", _fake)
    row = (np.array([1.0, 1.0]), 1.0)
    stats, rows, res = _run_highs_primal_phase(
        {
            "c": np.ones(2),
            "A_ub": None,
            "b_ub": None,
            "A_eq": None,
            "b_eq": None,
            "bounds": [(0, 1), (0, 1)],
            "integrality": np.array([1, 1]),
            "gap_tolerance": 1e-4,
            "mip_start": None,
        },
        lambda x: [row],
        budget=5.0,
        highs_kwargs={"node_lp_rounds": 2},
    )
    assert res.bound is None and dataclasses.replace(res, bound=1.0).node_count == 3
    assert rows == [row] and stats["rows"] == 1 and stats["ran"]
    assert seen["node_lp_rounds"] == 2 and seen["time_limit"] == 5.0
    # The phase must stop without the #1634 cross-solve once its budget is spent.
    assert seen["terminate_callback"]({"elapsed": 0.0}) in (False, "abandon")


def test_the_phase_is_on_by_default_with_an_opt_out(monkeypatch):
    import discopt.solvers.oa as oa

    monkeypatch.delenv("DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE", raising=False)
    assert oa._lp_nlp_bb_highs_primal_phase_enabled() is True
    monkeypatch.setenv("DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE", "0")
    assert oa._lp_nlp_bb_highs_primal_phase_enabled() is False


def test_the_phase_is_off_under_deterministic(monkeypatch):
    """Its trigger and budget are wall-clock; ``deterministic`` keeps the #2432 phase."""
    monkeypatch.setenv("DISCOPT_DETERMINISTIC", "1")
    _, stats, calls = _solve(monkeypatch, "1")
    assert calls == 0
    assert stats["highs_primal_phase"]["enabled"] is False


def _fo7_with_an_empty_phase(monkeypatch, master_primal: str):
    """``fo7`` with a HiGHS phase that proposes no point (#2881).

    A real layout master, because the tree must reach the check-in with no incumbent:
    on a toy model it finds one before that. The hook ends the solve at the first
    check-in after the phase, so nothing here waits for a wall clock.
    """
    from pathlib import Path

    import discopt.solvers.milp_highs as mh
    import discopt.solvers.oa as oa
    from discopt.modeling.core import from_nl
    from discopt.solvers import MILPResult, SolveStatus

    monkeypatch.setenv("DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE", "1")
    monkeypatch.setenv("DISCOPT_LP_NLP_BB_MASTER_PRIMAL", master_primal)
    monkeypatch.setattr(oa, "_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE", 0.0)
    calls = {"highs": 0, "fallback": 0}

    def _empty(**kw):
        calls["highs"] += 1
        return MILPResult(
            status=SolveStatus.TIME_LIMIT, x=None, objective=None, bound=None, node_count=0
        )

    real = oa._run_master_point_primal

    def _spy(*a, **kw):
        assert kw["has_incumbent"]() is False
        calls["fallback"] += 1
        return real(*a, **kw)

    monkeypatch.setattr(mh, "solve_milp_with_lazy_cuts", _empty)
    monkeypatch.setattr(oa, "_run_master_point_primal", _spy)
    path = str(Path(__file__).parent / "data" / "issue_2432" / "fo7.nl")
    res = oa.solve_lp_nlp_bb(
        from_nl(path),
        time_limit=120.0,
        milp_solver="simplex",
        termination_hook=lambda ctx: calls["highs"] > 0,
    )
    assert calls["highs"] == 1
    return path, res, res.mip_nlp_trace["summary"]["callback_stats"], calls


@pytest.mark.usefixtures("lazy_tree")
def test_an_empty_phase_falls_back_to_the_master_point_phase(monkeypatch):
    """HiGHS finds no point, so the #2432 phase looks for one in the same check-in
    and offers it to the running tree."""
    import numpy as np
    from discopt.modeling.core import from_nl
    from discopt.validation.feasibility import verify_point

    path, res, stats, calls = _fo7_with_an_empty_phase(monkeypatch, "1")
    assert calls["fallback"] == 1
    master = stats["master_primal"]
    assert master["triggered"] and master["found"] and master["separator_calls"] >= 1, master
    assert stats["highs_primal_phase"]["incumbent_after"] is None
    assert stats["highs_primal_phase"]["offer_pending"] is True
    assert res.x is not None
    chk = from_nl(path)
    x = np.concatenate([np.asarray(res.x[v.name], dtype=float).ravel() for v in chk._variables])
    assert verify_point(chk, x).ok
    assert res.bound is None or res.bound <= 20.72982507 + 1e-6


@pytest.mark.usefixtures("lazy_tree")
def test_the_fallback_honours_the_master_primal_opt_out(monkeypatch):
    _, res, stats, calls = _fo7_with_an_empty_phase(monkeypatch, "0")
    assert calls["fallback"] == 0
    assert stats["master_primal"]["triggered"] is False
    assert res.x is None


@pytest.mark.usefixtures("lazy_tree")
def test_no_fallback_when_the_phase_finds_a_point(monkeypatch):
    import discopt.solvers.oa as oa

    def _never(*a, **kw):
        raise AssertionError("the fallback ran although HiGHS found an incumbent")

    monkeypatch.setattr(oa, "_run_master_point_primal", _never)
    _, stats, calls = _solve(monkeypatch, "1")
    assert calls == 1
    assert stats["highs_primal_phase"]["incumbent_after"] is not None
    assert stats["master_primal"]["triggered"] is False
