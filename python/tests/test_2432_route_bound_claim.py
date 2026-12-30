"""#2432 -- the LP/NLP-BB route keeps its proven dual bound through the route merge.

``SolveResult`` raises ``bound_valid`` on its own only for a certified gap, so every
uncertified LP/NLP-BB exit carried a proven master bound with ``bound_valid=False``
while its own trace said ``bound_validity="global"``. The #1059 route merge
(``solver._merge_route_and_fallback``, #2271 rule) installs a side's bound only when
that side claims it, so a hand-over to the NLP-BB fallback discarded the master's
bound for the fallback's weaker one: ``fo9`` at 30 s had route bound 6.672 and
reported -1.9e-12.

``DISCOPT_LP_NLP_BB_CLAIM_BOUND`` (default ON, ``=0`` opts out) makes the route claim
the bound exactly when its trace calls it ``global``. The same change stops a
*heuristic* no-good cut (an assignment excluded because its fixed NLP failed, not
because it was proven infeasible) from leaving the bound labelled ``global`` and certifying a gap.

Every test asserts the path it is about actually ran (CLAUDE.md §6).
"""

from pathlib import Path

import discopt.modeling as dm
import pytest
from discopt import Model
from discopt.modeling.core import SolveResult

DATA = Path(__file__).parent / "data" / "issue_2432"
FLAG = "DISCOPT_LP_NLP_BB_CLAIM_BOUND"
FO7_OPT = 20.7298250700


def _convex_layout_like(n: int = 6) -> Model:
    """A convex MINLP whose continuous relaxation is fractional."""
    m = Model("convex_2432_claim")
    x = [m.continuous(f"x{i}", lb=0.0, ub=5.0) for i in range(n)]
    b = [m.binary(f"b{i}") for i in range(n)]
    for i in range(n):
        m.subject_to(x[i] <= 5.0 * b[i])
    m.subject_to(sum(b) <= 3)
    m.subject_to(sum(x) >= 6.0)
    obj = 0
    for i in range(n):
        obj = obj + dm.exp(0.4 * x[i]) + (x[i] - float(i) * 0.5) ** 2 - 6.0 * b[i]
    m.minimize(obj)
    return m


class _StopAtFirstBound:
    """A termination hook that stops the master at its first finite dual bound."""

    def __init__(self):
        self.calls = 0
        self.stopped_at = None

    def __call__(self, ctx):
        self.calls += 1
        lb = ctx.get("current_dual_bound")
        if lb is not None and abs(float(lb)) < 1e20:
            self.stopped_at = float(lb)
            return True
        return False


def _route_stopped_early(monkeypatch, flag: str, in_tree: str):
    from discopt.solvers import milp_simplex
    from discopt.solvers.oa import solve_lp_nlp_bb

    solve_milp = milp_simplex.solve_milp
    rounds = []

    def small_budget(**kw):
        # The engine's search with the convex terms (#2895) certifies this model in one
        # round, before a hook is asked. A small node budget leaves its gap open.
        rounds.append(kw.get("convex_terms") is not None)
        return solve_milp(**{**kw, "max_nodes": 1} if in_tree == "1" else kw)

    monkeypatch.setenv(FLAG, flag)
    monkeypatch.setenv("DISCOPT_OA_IN_TREE_TERMS", in_tree)
    hook = _StopAtFirstBound()
    with monkeypatch.context() as patch:
        patch.setattr(milp_simplex, "solve_milp", small_budget)
        res = solve_lp_nlp_bb(_convex_layout_like(), time_limit=60.0, termination_hook=hook)
    assert hook.calls >= 1, "the hook never ran: the master never checked in"
    assert rounds and set(rounds) == {in_tree == "1"}, "the other path ran"
    return res, hook


@pytest.mark.smoke
def test_flag_defaults_on_and_reads_per_call_with_an_opt_out(monkeypatch):
    from discopt.solvers.oa import _lp_nlp_bb_claim_bound_enabled

    monkeypatch.delenv(FLAG, raising=False)
    assert _lp_nlp_bb_claim_bound_enabled() is True
    monkeypatch.setenv(FLAG, "0")
    assert _lp_nlp_bb_claim_bound_enabled() is False
    monkeypatch.setenv(FLAG, "1")
    assert _lp_nlp_bb_claim_bound_enabled() is True


@pytest.mark.smoke
@pytest.mark.parametrize("in_tree", ["0", "1"], ids=["rounds", "in_tree_terms"])
def test_uncertified_route_exit_claims_its_proven_bound(monkeypatch, in_tree):
    on, hook = _route_stopped_early(monkeypatch, "1", in_tree)
    assert hook.stopped_at is not None
    assert on.gap_certified is False, "the probe must leave the gap open"
    assert on.bound is not None
    assert on.mip_nlp_trace["bound_validity"] == "global"
    assert on.bound_valid is True and on.bound_source == "bnb_tree"

    assert on.bound == hook.stopped_at <= on.objective

    off, _ = _route_stopped_early(monkeypatch, "0", in_tree)
    assert off.gap_certified is False and off.bound is not None
    assert off.mip_nlp_trace["bound_validity"] == "global"
    assert off.bound_valid is False and off.bound_source is None
    # Bound-neutral: the flag changes the claim, never the search.
    assert on.bound == off.bound and on.node_count == off.node_count


def _result(status, objective, bound, bound_valid):
    return SolveResult(
        status=status,
        objective=objective,
        bound=bound,
        gap=None,
        x=None,
        gap_certified=False,
        bound_valid=bound_valid,
        bound_source="bnb_tree" if bound_valid else None,
    )


@pytest.mark.smoke
def test_merge_keeps_a_claimed_route_bound():
    from discopt.solver import _merge_route_and_fallback

    # The fo9 shape: neither side has a point, both bounds claimed.
    route = _result("time_limit", None, 6.672, True)
    fallback = _result("time_limit", None, 0.0, True)
    merged = _merge_route_and_fallback(route, fallback, False)
    assert merged.bound == pytest.approx(6.672) and merged.bound_valid is True

    # The fallback wins the incumbent; the route's bound must still survive.
    fallback = _result("time_limit", 30.0, 0.0, True)
    merged = _merge_route_and_fallback(route, fallback, False)
    assert merged.objective == 30.0
    assert merged.bound == pytest.approx(6.672) and merged.bound_valid is True

    # Unclaimed (the flag-off shape): the route bound is discarded, as before. (The
    # merge installs a bound on the winner in place, so each case gets fresh results.)
    unclaimed = _result("time_limit", None, 6.672, False)
    fallback = _result("time_limit", 30.0, 0.0, True)
    merged = _merge_route_and_fallback(unclaimed, fallback, False)
    assert merged.bound == pytest.approx(0.0)

    # A claimed route bound above the incumbent it is reported against is never
    # installed (the merge's crossing guard).
    crossing = _result("time_limit", None, 31.0, True)
    fallback = _result("time_limit", 30.0, 0.0, True)
    merged = _merge_route_and_fallback(crossing, fallback, False)
    assert merged.bound is None or merged.bound <= 30.0


@pytest.mark.smoke
def test_heuristic_nogood_cut_does_not_leave_the_bound_global(monkeypatch):
    """A no-good cut on an unproven failure makes the master bound a heuristic one.

    The fixed NLP of the first assignment the separator sees is made to fail the
    way #1141 measured (no point, no infeasibility proof). With
    ``add_no_good_cuts=True`` that assignment is then excluded without a proof, so
    the master bounds a restricted problem: the bound may not be labelled
    ``global``, may not certify a gap, and may not be claimed.
    """
    import discopt.solvers.oa as oa

    monkeypatch.setenv(FLAG, "1")
    real = oa._solve_fixed_nlp_subproblem_attempt
    calls = [0]

    def failing_first(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            return oa._NLPAttempt(x=None, objective=None, multipliers=None)
        return real(*args, **kwargs)

    monkeypatch.setattr(oa, "_solve_fixed_nlp_subproblem_attempt", failing_first)
    res = oa.solve_lp_nlp_bb(_convex_layout_like(), time_limit=60.0, add_no_good_cuts=True)
    stats = res.mip_nlp_trace["summary"]["callback_stats"]
    assert calls[0] >= 1
    assert stats["heuristic_nogood_cuts"] > 0
    assert res.mip_nlp_trace["bound_validity"] != "global"
    assert res.gap_certified is False
    assert res.status != "optimal"
    assert res.bound_valid is False


@pytest.mark.slow
@pytest.mark.correctness
def test_fo7_route_bound_survives_the_merge(monkeypatch):
    """The fallback proves nothing in the time left: the merged bound is the route's, and
    sound."""
    import discopt.solver as S
    from discopt.modeling.core import from_nl

    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("DISCOPT_LP_NLP_BB_MASTER_PRIMAL", "0")
    # The merge is the Python #1059 route's; since #2968 a model with no Python-only
    # option goes to the Rust crate, so the Python routes are named.
    monkeypatch.setattr(S, "_crate_declines", lambda options: "a test of the Python routes")
    # Since #2470, DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD (default ON) keeps fo7's route on
    # its in-house master for the whole budget: no hand-over, so no merge. The merge is
    # what this test is about, so take the opt-out that still reaches it. The default
    # arm (route keeps its budget, bound sound) is
    # test_2432_single_tree_trend.py::test_fo7_route_keeps_its_budget_and_stays_sound.
    monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "0")
    # Since #2895 the route ends a slow tree with plain MILP rounds, which certify fo7
    # in 27 s, so there is no hand-over either.
    monkeypatch.setenv("DISCOPT_LP_NLP_BB_PLAIN_FINISH", "0")
    real = S._merge_route_and_fallback
    seen = []

    def spy(route, fallback, is_max):
        seen.append(route)
        return real(route, fallback, is_max)

    monkeypatch.setattr(S, "_merge_route_and_fallback", spy)
    res = from_nl(str(DATA / "fo7.nl")).solve(time_limit=40.0)
    assert seen, "the route merge never ran"
    route = seen[-1]
    assert route.bound is not None and route.bound_valid is True
    assert res.bound is not None and res.bound_valid is True
    assert res.bound >= route.bound - 1e-9
    assert res.bound <= FO7_OPT + 1e-6


@pytest.mark.smoke
def test_finished_master_without_a_proven_bound_is_not_optimal():
    from discopt.solvers import SolveStatus
    from discopt.solvers.oa import _lp_nlp_bb_exit_status

    kw = dict(
        converged_early=False,
        callback_terminated=False,
        master_status=SolveStatus.OPTIMAL,
        has_incumbent=True,
        gap=0.0,
        gap_tolerance=1e-4,
        hook_stopped_before_wall=False,
        infeasibility_proven=False,
        wall_reached=False,
    )
    assert _lp_nlp_bb_exit_status(master_bound_valid=True, **kw)[0] == "optimal"
    assert _lp_nlp_bb_exit_status(master_bound_valid=False, **kw)[0] == "feasible"
    kw.update(converged_early=True, master_status=SolveStatus.TIME_LIMIT)
    assert _lp_nlp_bb_exit_status(master_bound_valid=False, **kw)[0] == "feasible"
