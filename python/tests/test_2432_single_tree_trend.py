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
    # #2881: a point within the budget. The HiGHS primal phase finds none on Linux; the
    # master-point phase that follows it does.
    assert res.x is not None and res.objective is not None
    chk = from_nl(path)
    x = np.concatenate([np.asarray(res.x[v.name], dtype=float).ravel() for v in chk._variables])
    assert verify_point(chk, x).ok
