"""#2470: the convex-MINLP route's hand-over to the fallback, on the single-tree method.

Three defects, one policy and one falsified change, each pinned here:

* The #1066 guard's "no finite dual bound" verdict fired on routes whose master
  reported a finite bound at every check-in but had no incumbent (``fo9``: 24
  bounds, 0 incumbents; ``tls4``: 38 and 0). The verdict now says which it was.
* The hook is shown the bound of the *current* tree, which falls back to the
  root on a restart (``fo9``: 6.67 at 5.2 s, 2.62 at 17.7 s). Showing the best
  bound across trees instead was tried and falsified (``rsyn0830m`` lost its
  certificate: the guard read the restarted tree's catch-up as a flat bound), so
  that is pinned here as the contract.
* A route that ran to the wall with no incumbent reported ``iteration_limit``:
  the in-house master reports every unfinished stop that way.
* ``DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD``: on the in-house master the route keeps
  the budget until its bound stalls over a growing frontier. The fallback it used
  to hand over to improved the bound on none of the issue's 84 hand-overs.
* The route was handed the caller's whole ``time_limit`` after setup had already
  spent part of it, so it overran the wall (``squfl030-100persp``: 43.6 s on a
  30 s limit). That one is pinned in ``test_time_limit_contract``-style below.
"""

from __future__ import annotations

import pytest
from discopt.solver import _route_progress_guard_options, _RouteProgressGuard
from discopt.solvers import SolveStatus
from discopt.solvers.oa import _lp_nlp_bb_exit_status

# These look inside the convex route that the Rust crate stands in for (#2914).
pytestmark = pytest.mark.usefixtures("python_routes")


def _ctx(t, dual, primal=None, backend="simplex", open_nodes=None, nodes=None):
    gap = None
    if dual is not None and primal is not None:
        gap = abs(primal - dual) / max(1.0, abs(primal))
    return {
        "elapsed": t,
        "relative_gap": gap,
        "current_dual_bound": dual,
        "current_primal_bound": primal,
        "milp_backend": backend,
        "open_nodes": open_nodes,
        "nodes": nodes,
    }


def _route_guard(limit=30.0):
    """The guard exactly as the convex-MINLP route installs it on ``lp_nlp_bb``."""
    _, guard = _route_progress_guard_options(None, method_key="lp_nlp_bb", time_limit=limit)
    assert guard is not None
    return guard


def _first_stop(guard, contexts):
    """Feed ``contexts`` in order; the elapsed time of the first stop, or None."""
    fed = 0
    for ctx in contexts:
        fed += 1
        if guard(ctx):
            return ctx["elapsed"]
    assert fed == len(contexts) and fed > 0  # CLAUDE.md §6: the replay ran
    return None


# ``fo9``-shaped: a finite, climbing master bound at every check-in, never a point.
_NO_INCUMBENT = [(0.5 * k, 2.6 + 0.1 * k, None) for k in range(1, 60)]


class TestNoIncumbentVerdict:
    def test_the_verdict_names_the_missing_incumbent_not_a_missing_bound(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "0")
        guard = _route_guard()
        stop = _first_stop(guard, [_ctx(*row) for row in _NO_INCUMBENT])
        assert stop == pytest.approx(guard.checkpoint, abs=0.5)
        assert guard.dual_observations > 2
        assert guard.history == []
        assert "no incumbent" in guard.reason
        assert "finite dual-bound observation" not in guard.reason

    def test_no_bound_at_all_keeps_the_old_verdict(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "0")
        guard = _route_guard()
        _first_stop(guard, [_ctx(0.5 * k, None) for k in range(1, 60)])
        assert guard.dual_observations == 0
        assert "0 finite dual-bound observation(s)" in guard.reason


# A route closing its gap slowly with a bound that keeps moving, run to the wall.
_MOVING = [(0.5 * k, 100.0 + 0.5 * k, 200.0) for k in range(1, 60)]
# The same route whose bound stopped moving at 8 s.
_STALLED = [(0.5 * k, 100.0 + 0.5 * min(k, 16), 200.0) for k in range(1, 60)]


class TestSimplexHold:
    def test_off_hands_a_moving_bound_over_at_the_reserve(self, monkeypatch):
        """The baseline the flag changes: the #2013 reserve fires at 80% of the limit."""
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "0")
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_FALLBACK_RESERVE", "1")
        guard = _route_guard()
        assert _first_stop(guard, [_ctx(*r) for r in _MOVING]) == pytest.approx(24.0)
        assert "reserve" in guard.reason

    def test_on_the_inhouse_master_a_moving_bound_keeps_the_budget(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        guard = _route_guard()
        assert _first_stop(guard, [_ctx(*r) for r in _MOVING]) is None
        assert guard.master == "simplex"
        assert guard.call_count == len(_MOVING)

    def test_no_incumbent_keeps_the_budget(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        guard = _route_guard()
        assert _first_stop(guard, [_ctx(*r) for r in _NO_INCUMBENT]) is None

    def test_a_stalled_bound_is_still_handed_over(self, monkeypatch):
        """cvxnonsep_nsig30/psig30: the bound stalls and the fallback certifies.
        Keeping this budget too (the measured "all" variant) lost both."""
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        guard = _route_guard()
        assert _first_stop(guard, [_ctx(*r) for r in _STALLED]) is not None
        assert "dual bound moved" in guard.reason

    @staticmethod
    def _stalled_with_frontier(open_at, backend="simplex"):
        """``_STALLED`` with an open/processed node count from ``open_at(k)``."""
        return [
            _ctx(t, d, p, backend=backend, open_nodes=open_at(k)[0], nodes=open_at(k)[1])
            for k, (t, d, p) in enumerate(_STALLED, start=1)
        ]

    def test_a_flat_bound_over_a_growing_frontier_is_handed_over(self, monkeypatch):
        """cvxnonsep_nsig30: open nodes 258 -> 638 across the window, bound flat."""
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        guard = _route_guard()
        rows = self._stalled_with_frontier(lambda k: (20 * k, 50 * k))
        assert _first_stop(guard, rows) is not None
        assert "dual bound moved" in guard.reason

    def test_a_flat_bound_over_a_shrinking_frontier_keeps_the_budget(self, monkeypatch):
        """rsyn0830m: open nodes 380 -> 127 across the window; it certified 0.9 s
        after the old verdict handed it over."""
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        guard = _route_guard()
        rows = self._stalled_with_frontier(lambda k: (max(0, 600 - 10 * k), 50 * k))
        assert _first_stop(guard, rows) is None
        assert len(guard.frontier) == len(rows)

    def test_a_flat_bound_with_no_new_nodes_keeps_the_budget(self, monkeypatch):
        """squfl010-080: 61 nodes for 7 s while the master separated at its root."""
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        guard = _route_guard()
        rows = self._stalled_with_frontier(lambda k: (0, 61))
        assert _first_stop(guard, rows) is None

    def test_the_frontier_rule_is_off_with_the_flag(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "0")
        guard = _route_guard()
        rows = self._stalled_with_frontier(lambda k: (max(0, 600 - 10 * k), 50 * k))
        assert _first_stop(guard, rows) is not None

    def test_the_frontier_rule_never_applies_to_the_highs_master(self, monkeypatch):
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        guard = _route_guard()
        rows = self._stalled_with_frontier(lambda k: (max(0, 600 - 10 * k), 50 * k), "highs")
        assert _first_stop(guard, rows) is not None

    def test_the_highs_master_keeps_its_reserve(self, monkeypatch):
        """The reserve exists for the HiGHS master's #1634 cross-check (#2013):
        run to the wall, portfol_robust100_09 lost its bound."""
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_FALLBACK_RESERVE", "1")
        guard = _route_guard()
        rows = [_ctx(*r, backend="highs") for r in _MOVING]
        assert _first_stop(guard, rows) == pytest.approx(24.0)
        assert guard.master == "highs"

    def test_the_oa_route_is_untouched(self, monkeypatch):
        """OA's hook context has no master; the flag never reads one there."""
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", "1")
        monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_DECISION_POINT", "0")
        guard = _RouteProgressGuard(30.0)
        assert guard.simplex_hold is False
        rows = [{k: v for k, v in _ctx(*r).items() if k != "milp_backend"} for r in _STALLED]
        assert _first_stop(guard, rows) is not None

    def test_the_default_is_on(self, monkeypatch):
        monkeypatch.delenv("DISCOPT_CONVEX_ROUTE_SIMPLEX_HOLD", raising=False)
        assert _route_guard().simplex_hold is True


def _exit(**over):
    kw = dict(
        converged_early=False,
        callback_terminated=False,
        master_status=SolveStatus.ITERATION_LIMIT,
        has_incumbent=False,
        master_bound_valid=True,
        gap=None,
        gap_tolerance=1e-4,
        hook_stopped_before_wall=False,
        infeasibility_proven=True,
        wall_reached=False,
    )
    kw.update(over)
    return _lp_nlp_bb_exit_status(**kw)


def test_a_master_that_ran_to_the_wall_with_no_point_is_a_time_limit():
    assert _exit(wall_reached=True) == ("time_limit", "time_limit")
    # Before the wall the in-house master's status still means what it says.
    assert _exit(wall_reached=False)[0] == "iteration_limit"
    # With a point it is feasible either way.
    assert _exit(wall_reached=True, has_incumbent=True, gap=0.5)[0] == "feasible"


def _toy_convex_minlp():
    import discopt.modeling as dm

    m = dm.Model("issue_2470_hook")
    xs = [m.continuous(f"x{i}", lb=0.0, ub=5.0) for i in range(3)]
    ys = [m.binary(f"y{i}") for i in range(3)]
    for xi, yi in zip(xs, ys):
        m.subject_to(xi <= 5.0 * yi)
    m.subject_to(sum(xs) >= 4.0)
    m.minimize(sum((xi - 2.0) ** 2 for xi in xs) + sum(3.0 * yi for yi in ys))
    return m


@pytest.fixture
def lazy_tree(monkeypatch):
    """These models' nonlinear part fits the #2895 term block, and the route then goes
    straight to plain MILP rounds. The tests using this are about the lazy tree."""
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")


@pytest.mark.usefixtures("lazy_tree")
def test_the_hook_is_shown_the_current_trees_bound(monkeypatch):
    """A restarted tree reports its own root bound, and the hook sees it.

    The guard judges whether the search is still moving; a restarted tree's
    climb back is that movement. Hiding it behind the running best handed
    ``rsyn0830m`` over at 16.8 s, a second before the tree certified (3/3 runs).
    """
    import discopt.solvers.milp_simplex as ms
    from discopt.solvers.milp_simplex import MILPResult
    from discopt.solvers.oa import solve_lp_nlp_bb

    monkeypatch.setenv("DISCOPT_LP_NLP_BB_MASTER_PRIMAL", "0")
    tree_bounds = [5.0, 7.0, 3.0, 6.0]  # a restart after the second check-in

    def _fake_master(**kw):
        for i, b in enumerate(tree_bounds):
            kw["terminate_callback"]({"dual_bound": b, "restarts": i, "lazy_cuts": 0, "nodes": 0})
        return MILPResult(
            status=SolveStatus.ITERATION_LIMIT, x=None, objective=None, bound=7.0, node_count=4
        )

    monkeypatch.setattr(ms, "solve_milp_with_lazy_cuts", _fake_master)
    seen: list[dict] = []
    solve_lp_nlp_bb(
        _toy_convex_minlp(),
        time_limit=30.0,
        milp_solver="simplex",
        termination_hook=lambda ctx: bool(seen.append(dict(ctx))),
    )
    assert len(seen) == len(tree_bounds), "the fake master's check-ins never reached the hook"
    assert [c["current_dual_bound"] for c in seen] == tree_bounds
    assert {c["milp_backend"] for c in seen} == {"simplex"}


def test_the_route_is_handed_what_is_left_of_the_limit_not_the_limit(monkeypatch):
    """The route ran past the caller's wall by the setup it was not charged for.

    ``squfl030-100persp`` at ``time_limit=30`` reached the route at 13 s (cone
    rewrite and convexity certificate), was handed all 30 s, and returned at 43.6 s.
    Here the pre-route setup is made 1 s slower and the route's budget is read off
    the ``solve_mip_nlp`` call.
    """
    import time

    import discopt.solver as solver_mod
    import discopt.solvers.mip_nlp as mip_nlp_mod

    delay = 1.0
    real_box = solver_mod._model_with_tightened_box

    def _slow_box(*args, **kwargs):
        time.sleep(delay)
        return real_box(*args, **kwargs)

    handed: list[float] = []
    real_solve = mip_nlp_mod.solve_mip_nlp

    def _spy(*args, **kwargs):
        handed.append(float(kwargs["time_limit"]))
        return real_solve(*args, **kwargs)

    monkeypatch.setattr(solver_mod, "_model_with_tightened_box", _slow_box)
    monkeypatch.setattr(mip_nlp_mod, "solve_mip_nlp", _spy)
    limit = 20.0
    t0 = time.perf_counter()
    res = _toy_convex_minlp().solve(time_limit=limit)
    assert handed, "the model never reached the convex route; this test asserts nothing"
    assert "lp_nlp_bb" in (res.algorithm_route or "")
    assert handed[0] <= limit - delay + 1e-6, handed
    assert time.perf_counter() - t0 < limit + 5.0
    assert res.objective == pytest.approx(9.0, abs=1e-4)
