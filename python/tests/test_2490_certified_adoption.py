"""#2490: a verified point within a certified gap is not a contradiction.

``_adopt_verified_incumbent`` used to refuse, with an ERROR, any verified point
strictly better than a certified optimum. A certificate holds the optimum to within
its gap tolerance, not exactly: on a convex MIQCP certified at -0.999999997963 (bound
below it) the heuristics-first point at -0.999999998362, 4e-10 better, was discarded
with "one of the two is unsound". A sound certificate rules out a point past the
proved bound; that is what is refused now, certified or not.
"""

from __future__ import annotations

import logging

import discopt.modeling as dm
import pytest
from discopt.modeling.core import SolveResult, _adopt_verified_incumbent


def _model(maximize: bool = False):
    m = dm.Model("adopt2490")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    (m.maximize if maximize else m.minimize)(x)
    return m


def _certified(obj: float, bound, *, bound_valid: bool = True) -> SolveResult:
    return SolveResult(
        status="optimal",
        objective=obj,
        bound=bound,
        gap=0.0,
        gap_certified=True,
        bound_valid=bound_valid,
        x={"x": obj},
        wall_time=0.0,
        node_count=1,
        python_time=0.0,
    )


def _adopt(m, r, obj):
    return _adopt_verified_incumbent(
        m, r, obj, {"x": obj}, None, what="test: DISCARDING", issue="#2490", adopted_log="adopted"
    )


@pytest.mark.parametrize("maximize", [False, True])
def test_point_within_the_certified_gap_is_adopted(caplog, maximize):
    s = -1.0 if maximize else 1.0
    m = _model(maximize)
    # Minimize form: certified incumbent -0.999999997963, bound -0.9999999985,
    # candidate -0.999999998362 (between the two).
    r = _certified(s * -0.999999997963, s * -0.9999999985)
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        assert _adopt(m, r, s * -0.999999998362) is True
    assert "DISCARDING" not in caplog.text
    assert r.objective == pytest.approx(s * -0.999999998362, abs=0.0)
    assert r.status == "optimal" and r.gap_certified
    assert r.gap is not None and r.gap >= 0.0


@pytest.mark.parametrize("maximize", [False, True])
def test_point_past_the_bound_is_refused(caplog, maximize):
    s = -1.0 if maximize else 1.0
    m = _model(maximize)
    r = _certified(s * -1.0, s * -1.0)
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        assert _adopt(m, r, s * -1.5) is False
    assert "crosses the dual bound" in caplog.text
    assert r.objective == s * -1.0


def test_certificate_without_a_bound_still_refuses(caplog):
    m = _model()
    r = _certified(-1.0, None, bound_valid=False)
    # ``SolveResult`` itself withdraws a certificate that has no bound; the branch
    # guards a result whose flag was set afterwards.
    r.gap_certified = True
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        assert _adopt(m, r, -1.0 - 1e-10) is False
    assert "CERTIFIED optimum" in caplog.text
    assert r.objective == -1.0


def test_worse_point_is_ignored_silently(caplog):
    m = _model()
    r = _certified(-1.0, -1.0)
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        assert _adopt(m, r, -0.5) is False
    assert caplog.text == ""


def test_a_claim_is_judged_at_the_point(caplog):
    """A point claimed within the gap but evaluating past the bound is refused."""
    m = _model()
    r = _certified(-1.0, -1.0000001)
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        ok = _adopt_verified_incumbent(
            m,
            r,
            -1.00000005,
            {"x": -1.5},
            None,
            what="test: DISCARDING",
            issue="#2490",
            adopted_log="adopted",
        )
    assert ok is False
    assert "crosses the dual bound" in caplog.text
    assert r.objective == -1.0 and r.gap_certified
