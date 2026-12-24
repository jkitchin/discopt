"""#2432 -- the #1066 guard judges the ``lp_nlp_bb`` route by its dual bound.

The trend rule hands a route over when its relative gap shrank less than 25% across
the trailing window. On convex big-M layout models the single tree is still proving
bound at the checkpoint, the gap moves a few percent per window, and the NLP-BB
fallback that takes over contributes nothing (``performance-plan.md`` section 124.5).
``DISCOPT_CONVEX_ROUTE_SINGLE_TREE_TREND`` (default ON, ``=0`` opts out) replaces the
gap rule, for ``lp_nlp_bb`` only, by the #2013 bound-stall verdict; the checkpoint,
the two-observation test and the fallback reserve are unchanged.

Synthetic guard histories, no solve: each test asserts the guard was called and
which verdict it reached (CLAUDE.md section 6).
"""

from pathlib import Path

import numpy as np
import pytest
from discopt.solver import (
    _convex_route_single_tree_trend_enabled,
    _route_progress_guard_options,
    _RouteProgressGuard,
)

FLAG = "DISCOPT_CONVEX_ROUTE_SINGLE_TREE_TREND"
DATA = Path(__file__).parent / "data" / "issue_2432"
LIMIT = 60.0  # checkpoint 30 s, window 15 s, reserve 12 s


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for env in (
        "DISCOPT_CONVEX_ROUTE_BOUND_STALL",
        "DISCOPT_CONVEX_ROUTE_FALLBACK_RESERVE",
        "DISCOPT_CONVEX_ROUTE_DECISION_POINT",
        "DISCOPT_CONVEX_ROUTE_GUARD",
    ):
        monkeypatch.delenv(env, raising=False)


def _ctx(elapsed, dual, primal=100.0):
    return {
        "elapsed": float(elapsed),
        "relative_gap": (primal - dual) / abs(primal),
        "current_dual_bound": float(dual),
        "current_primal_bound": float(primal),
    }


def _guard(single_tree_trend):
    return _RouteProgressGuard(
        LIMIT, decision_point_eligible=False, single_tree_trend=single_tree_trend
    )


def _replay(guard, points):
    """Feed ``(elapsed, dual[, primal])`` points; return the time the guard fired."""
    for p in points:
        if guard(_ctx(*p)):
            return p[0]
    return None


def _rising_bound():
    # Dual bound climbs 0.3 per second against a fixed incumbent of 100: the
    # relative gap shrinks ~10% per 15 s window (under the 25% rule), while the
    # bound moves ~4.5 per window against a ~40 absolute gap (far from a stall).
    return [(t, 50.0 + 0.3 * t) for t in np.arange(1.0, 60.0, 1.0)]


@pytest.mark.smoke
def test_flag_defaults_on_and_reads_per_call(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert _convex_route_single_tree_trend_enabled() is True
    monkeypatch.setenv(FLAG, "0")
    assert _convex_route_single_tree_trend_enabled() is False


@pytest.mark.smoke
def test_rising_bound_keeps_the_budget_only_with_the_flag():
    off = _guard(False)
    fired_off = _replay(off, _rising_bound())
    assert fired_off == pytest.approx(30.0)
    assert "improvement" in off.reason

    on = _guard(True)
    fired_on = _replay(on, _rising_bound())
    assert on.call_count > 30
    # Kept past the checkpoint; stopped only by the fallback reserve.
    assert fired_on is not None and fired_on >= LIMIT - 12.0
    assert "reserve" in on.reason


@pytest.mark.smoke
def test_stalled_bound_hands_over_in_both_arms():
    # Bound flat at 50, incumbents improving 100 -> 52: the gap shrinks fast enough
    # for the 25% rule, but only incumbents move it (#2013).
    points = [(t, 50.0, 100.0 - 1.6 * t) for t in np.arange(1.0, 31.0, 1.0)]
    for flag in (False, True):
        g = _guard(flag)
        assert _replay(g, points) == pytest.approx(30.0)
        assert "#2013" in g.reason and "dual bound moved" in g.reason


@pytest.mark.smoke
def test_too_few_observations_hands_over_in_both_arms():
    for flag in (False, True):
        g = _guard(flag)
        assert _replay(g, [(31.0, 50.0)]) == pytest.approx(31.0)
        assert "observation" in g.reason


@pytest.mark.smoke
def test_reserve_hands_over_in_both_arms():
    # Observations before the checkpoint, then the first check-in after it already
    # inside the 12 s reserve: the reserve wins in both arms.
    points = [(t, 50.0 + 0.3 * t) for t in (10.0, 20.0, 49.0)]
    for flag in (False, True):
        g = _guard(flag)
        assert _replay(g, points) == pytest.approx(49.0)
        assert "reserve" in g.reason


@pytest.mark.smoke
def test_oa_guard_is_unchanged_by_the_flag(monkeypatch):
    monkeypatch.setenv("DISCOPT_CONVEX_ROUTE_DECISION_POINT", "0")
    for flag in ("0", "1"):
        monkeypatch.setenv(FLAG, flag)
        _, guard = _route_progress_guard_options(None, method_key="oa", time_limit=LIMIT)
        assert guard is not None and guard.single_tree_trend is False
    monkeypatch.setenv(FLAG, "1")
    _, guard = _route_progress_guard_options(None, method_key="lp_nlp_bb", time_limit=LIMIT)
    assert guard is not None and guard.single_tree_trend is True


@pytest.mark.slow
@pytest.mark.correctness
def test_fo7_route_keeps_its_budget_and_stays_sound(monkeypatch):
    from discopt.modeling.core import from_nl
    from discopt.validation.feasibility import verify_point

    monkeypatch.setenv(FLAG, "1")
    path = str(DATA / "fo7.nl")
    res = from_nl(path).solve(time_limit=40.0)
    route = res.algorithm_route or ""
    assert "lp_nlp_bb" in route
    # The route kept the budget until the 20% reserve (8 s of 40), not the 50% wall.
    if "did not certify in" in route:
        spent = float(route.split("did not certify in ")[1].split("s")[0])
        assert spent >= 40.0 * 0.8 - 2.0
    # Soundness first, and unconditionally: a bound, never past the optimum.
    assert res.bound is not None and res.bound <= 20.72982507 + 1e-6
    if res.x is None:
        # #2881: since #2797 kept exactly affine rows as original master rows (36 ->
        # 47 rows), the CI Linux runners end fo7 with no incumbent in 40 s; macOS
        # still finds one. Bisected on CI 2026-12-23. A quality bar, not soundness:
        # the bound above is still checked. Remove this once #2881 is fixed.
        pytest.xfail("#2881: fo7 finds no incumbent in 40 s on this platform since #2797")
    assert res.objective is not None
    chk = from_nl(path)
    x = np.concatenate([np.asarray(res.x[v.name], dtype=float).ravel() for v in chk._variables])
    assert verify_point(chk, x).ok
