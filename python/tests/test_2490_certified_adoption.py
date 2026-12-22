"""#2490: a verified point within a certified gap is not a contradiction.

``_adopt_verified_incumbent`` used to refuse, with an ERROR, any verified point
strictly better than a certified optimum. A certificate holds the optimum to within
its gap tolerance, not exactly: on a convex MIQCP certified at -0.999999997963 (bound
below it) the heuristics-first point at -0.999999998362, 4e-10 better, was discarded
with "one of the two is unsound". A sound certificate rules out a point past the
proved bound.

A point past the bound used to be logged and discarded, with the certificate kept.
Now a point feasible to float noise withdraws the certificate and is reported; one
that crosses only through the verifier's row tolerance leaves the proof alone.
"""

from __future__ import annotations

import logging

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import SolveResult, _adopt_verified_incumbent, _judge_contradiction
from discopt.validation import feasibility as F
from discopt.validation.feasibility import verify_point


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
def test_point_past_the_bound_withdraws_the_certificate(caplog, maximize):
    s = -1.0 if maximize else 1.0
    m = _model(maximize)
    r = _certified(s * -1.0, s * -1.0)
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        assert _adopt(m, r, s * -1.5) is True
    assert "crosses the dual bound" in caplog.text
    assert r.objective == s * -1.5 and r.x["x"] == s * -1.5
    _assert_withdrawn(r, "refuted")


def _assert_withdrawn(r, verdict):
    assert r.status == "feasible" and not r.gap_certified
    assert r.bound is None and not r.bound_valid and r.gap is None
    assert r.solver_stats[f"certificate/{verdict}_by_point"] == 1.0
    assert r.solver_stats["certificate/judge_seconds"] > 0.0


def _tolerance_model():
    """``x >= 1`` written as ``1e-3 x >= 1e-3``: 0.99991 passes the row tolerance."""
    m = dm.Model("tol")
    x = m.continuous("x", lb=0.0, ub=2.0)
    m.subject_to(1e-3 * x >= 1e-3)
    m.minimize(x)
    return m


def test_a_crossing_bought_by_the_row_tolerance_keeps_the_certificate(caplog):
    m, r = _tolerance_model(), _certified(1.0, 1.0)
    assert verify_point(m, np.array([0.99991])).ok
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        assert _adopt(m, r, 0.99991) is False
    assert "only within the feasibility tolerance" in caplog.text
    assert r.objective == 1.0 and r.bound == 1.0 and r.gap_certified and r.status == "optimal"
    assert r.solver_stats["certificate/judge_seconds"] > 0.0


def test_a_wrong_bound_is_refuted_at_the_repaired_point():
    """The same tolerance point against a wrong bound: reported moved onto its row."""
    m, r = _tolerance_model(), _certified(1.5, 1.5)
    assert _adopt(m, r, 0.99991) is True
    assert r.objective == pytest.approx(1.0, abs=1e-12)
    _assert_withdrawn(r, "refuted")


@pytest.mark.parametrize("how", ["declines", "raises"])
def test_a_contradiction_that_cannot_be_judged_withdraws_the_certificate(monkeypatch, how):
    def repair(*a, **k):
        if how == "raises":
            raise RuntimeError("no repair")
        return F.RepairResult(None, 1.0, 1.0, 0, "declined")

    monkeypatch.setattr(F, "repair_point", repair)
    m, r = _tolerance_model(), _certified(1.0, 1.0)
    assert _adopt(m, r, 0.99991) is True
    assert r.objective == 0.99991
    _assert_withdrawn(r, "unresolved")


def _infeasible():
    return SolveResult(status="infeasible", gap_certified=True)


def test_a_feasible_point_refutes_infeasible():
    r = _infeasible()
    assert _adopt(_tolerance_model(), r, 1.25) is True
    assert r.objective == 1.25
    _assert_withdrawn(r, "refuted")


def test_a_tolerance_feasible_point_does_not_refute_infeasible():
    """#2538: ``x >= 1`` and ``x <= 1 - 5e-7`` is infeasible, and its proof is right."""
    m = _tolerance_model()
    m.subject_to(m._variables[0] <= 1.0 - 5e-7)
    m.subject_to(m._variables[0] >= 1.0)
    pt = 1.0 - 2.5e-7
    assert verify_point(m, np.array([pt])).ok
    r = _infeasible()
    assert _adopt(m, r, pt) is False
    assert r.status == "infeasible" and r.gap_certified and r.x is None


@pytest.mark.parametrize("ref,adopted", [(1.0, False), (1.5, True)])
def test_a_point_is_judged_on_its_disjunct(ref, adopted):
    """The tolerance is judged on logic rows too, not only on algebraic ones."""
    m = dm.Model("dis")
    x = m.continuous("x", lb=0.0, ub=4.0)
    m.either_or([[1e-3 * x >= 1e-3, x <= 2.0], [x >= 3.0]], name="d")
    m.minimize(x)
    assert verify_point(m, np.array([0.99991])).ok
    r = _certified(ref, ref)
    assert _adopt(m, r, 0.99991) is adopted
    assert r.gap_certified is not adopted
    assert r.objective == pytest.approx(1.0, abs=1e-12)


def test_certificate_without_a_bound(caplog):
    m = _model()
    r = _certified(-1.0, None, bound_valid=False)
    # ``SolveResult`` itself withdraws a certificate that has no bound; the branch
    # guards a result whose flag was set afterwards.
    r.gap_certified = True
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        assert _adopt(m, r, -1.0 - 1e-10) is False
        assert caplog.text == "" and r.objective == -1.0 and r.gap_certified
        assert _adopt(m, r, -1.5) is True
    assert "CERTIFIED optimum" in caplog.text
    assert r.objective == -1.5
    _assert_withdrawn(r, "refuted")


def test_worse_point_is_ignored_silently(caplog):
    m = _model()
    r = _certified(-1.0, -1.0)
    with caplog.at_level(logging.ERROR, logger="discopt.solver"):
        assert _adopt(m, r, -0.5) is False
    assert caplog.text == ""


def test_a_claim_is_judged_at_the_point(caplog):
    """A point claimed within the gap but evaluating past the bound contradicts it."""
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
    assert ok is True
    assert "crosses the dual bound" in caplog.text
    assert r.objective == -1.5
    _assert_withdrawn(r, "refuted")


def test_a_real_certificate_survives_a_tolerance_feasible_seed(caplog):
    """End to end: the seed is 9e-5 past a correct bound, bought by a 9e-8 violation."""
    m = dm.Model("seeded")
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.subject_to(1e-3 * x >= 1e-3)
    m.subject_to(x * x + y * y <= 4)
    m.minimize(x + y * y)
    seed = {x: 1.0 - 9e-5, y: 0.0}
    assert verify_point(m, np.array(list(seed.values()))).ok
    with caplog.at_level(logging.WARNING, logger="discopt.solver"):
        r = m.solve(time_limit=20, initial_solution=seed)
    assert "only within the feasibility tolerance" in caplog.text
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("ref,verdict", [(0.0, "tolerance"), (1.0, "refuted")])
def test_a_crossing_within_evaluation_noise_is_not_a_refutation(ref, verdict):
    """#2798's shape: 1e10-sized terms cancel, so the row is only known to ~1e-4."""
    p, q, k = 1e4 + 1 / 3, 1e4 + 1 / 7, 1e6
    m = dm.Model("cancel")
    u = m.continuous("u", lb=p, ub=p)
    w = m.continuous("w", lb=q, ub=q)
    t = m.continuous("t", lb=-100.0, ub=100.0)
    m.subject_to(k * u - k * w - (k * p - k * q) <= t)
    m.minimize(t)
    x = {"u": p, "w": q, "t": -2e-5}
    got = _judge_contradiction(m, x, lambda v: ref - v > 1e-5, infeasible=False)
    assert got[0] == verdict
