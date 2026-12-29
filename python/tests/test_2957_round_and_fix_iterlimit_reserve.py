"""#2957: ``round_and_fix`` keeps a verified ITERATION_LIMIT iterate in reserve.

The fix-and-solve round accepts only ``_PUMP_ACCEPT_STATUSES`` (OPTIMAL,
TIME_LIMIT). An ITERATION_LIMIT iterate that satisfied the fixing, the bounds and
every row was thrown away, and when the repair then failed too the helper
returned ``None`` (reported by sergey-gusev94). Such an iterate is now kept in
reserve, after ``verify_point``, and returned only when no round produces a
candidate. It is never a round's candidate, so the #1435 repair still runs and
wins when it finds a point: that is the lb=0 case below.

The stub-backend tests pin the gate without depending on where an NLP stops; the
pounce tests are the issue's reproducer.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import primal_heuristics as ph
from discopt.solvers import NLPResult, SolveStatus
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.unit

_X_RELAX = np.array([0.4, 0.0])  # (b, x): the relaxation optimum, objective 0


def _model(x_lb: float = -1.0) -> dm.Model:
    """The issue's model. Rounding b = 0.4 gives (0, 0), which violates the row."""
    m = dm.Model("rf_2957")
    b = m.binary("b")
    x = m.continuous("x", lb=x_lb, ub=1.0)
    m.subject_to(x * x + b >= 0.25)
    m.minimize((x + 2.5 * b - 1) ** 2 + (b - 0.4) ** 2)
    return m


def _stub(point, status=SolveStatus.ITERATION_LIMIT):
    calls = []

    def backend(evaluator, x0, options=None):
        calls.append(np.array(x0, dtype=float))
        return NLPResult(status=status, x=np.array(point, dtype=float), objective=0.0)

    return backend, calls


def _no_repair(monkeypatch):
    repairs = []

    def repair(evaluator, x0, deadline=None):
        repairs.append(np.array(x0, dtype=float))
        return None

    monkeypatch.setattr(ph, "_repair_to_feasible", repair)
    return repairs


def test_verified_iteration_limit_iterate_is_returned(monkeypatch):
    repairs = _no_repair(monkeypatch)
    backend, calls = _stub([0.0, 0.99592419])
    m = _model()
    stats: dict = {}
    out = ph.round_and_fix(m, _X_RELAX, max_rounds=1, backend=backend, stats=stats)
    assert len(calls) == 1 and len(repairs) == 1, "the repair still runs first"
    assert out is not None
    np.testing.assert_allclose(out, [0.0, 0.99592419])
    assert verify_point(m, out).ok
    assert stats.get("reserve") == 1


@pytest.mark.parametrize(
    "point, why",
    [
        ([0.0, 0.1], "violates x*x + b >= 0.25"),
        ([1.0, 0.9], "breaks the fixing b = 0"),
        ([0.0, 1.5], "outside x <= 1"),
        ([0.0, np.nan], "non-finite coordinate"),
        ([0.3, 0.9], "fractional binary"),
    ],
)
def test_unverified_iteration_limit_iterate_is_rejected(monkeypatch, point, why):
    _no_repair(monkeypatch)
    backend, calls = _stub(point)
    out = ph.round_and_fix(_model(), _X_RELAX, max_rounds=1, backend=backend)
    assert len(calls) == 1
    assert out is None, why


def _honouring(statuses, xs, returned):
    """A backend that keeps the round's pinned binary (perturbation rounds pick it
    with the pump's seeded rng) and sets x from ``xs``."""
    it = iter(zip(statuses, xs))

    def backend(evaluator, x0, options=None):
        status, xv = next(it)
        x = np.array([x0[0], xv], dtype=float)
        returned.append((status, x.copy()))
        return NLPResult(status=status, x=x, objective=0.0)

    return backend


def _obj(p) -> float:
    return float((p[1] + 2.5 * p[0] - 1) ** 2 + (p[0] - 0.4) ** 2)


def test_reserve_never_displaces_a_round_candidate(monkeypatch):
    """A later round's accepted point is returned, not an earlier reserve."""
    _no_repair(monkeypatch)
    returned: list = []
    backend = _honouring([SolveStatus.ITERATION_LIMIT, SolveStatus.OPTIMAL], [0.9, 0.99], returned)
    m = _model()
    out = ph.round_and_fix(m, _X_RELAX, max_rounds=2, backend=backend)
    assert len(returned) == 2
    assert verify_point(m, returned[0][1]).ok, "premise: the reserve is feasible"
    np.testing.assert_array_equal(out, returned[1][1])


def test_reserve_keeps_the_best_objective(monkeypatch):
    _no_repair(monkeypatch)
    returned: list = []
    backend = _honouring([SolveStatus.ITERATION_LIMIT] * 3, [0.6, 0.95, 0.7], returned)
    m = _model()
    out = ph.round_and_fix(m, _X_RELAX, max_rounds=3, backend=backend)
    assert len(returned) == 3
    pts = [x for _, x in returned]
    assert all(verify_point(m, x).ok for x in pts), "premise: every iterate is feasible"
    best = min(pts, key=_obj)
    np.testing.assert_array_equal(out, best)


# ── the issue's reproducer, on the real backend ──────────────────────────────


def _pounce():
    pytest.importorskip("pounce")
    from discopt.solvers.nlp_backend import get_nlp_solver

    return get_nlp_solver("pounce")


def test_issue_reproducer_returns_a_verified_point():
    solve = _pounce()
    seen = []

    def trace(evaluator, x0, options=None):
        out = solve(evaluator, x0, options=options)
        seen.append(out.status)
        return out

    m = _model(-1.0)
    out = ph.round_and_fix(m, _X_RELAX, max_rounds=1, ipopt_options={"max_iter": 10}, backend=trace)
    assert seen == [SolveStatus.ITERATION_LIMIT], "premise: the solve hits the cap"
    assert out is not None
    res = verify_point(m, out, with_objective=True)
    assert res.ok, res.reason
    assert out[0] == 0.0
    assert res.objective == pytest.approx(0.16, abs=1e-3)


def test_lb_zero_variant_keeps_the_better_repaired_point():
    """Widening the status filter would return the iterate (0.160604); the
    repair finds ~0.1600000001 and must still be the answer."""
    solve = _pounce()
    seen = []

    def trace(evaluator, x0, options=None):
        out = solve(evaluator, x0, options=options)
        seen.append(out.status)
        return out

    m = _model(0.0)
    out = ph.round_and_fix(m, _X_RELAX, max_rounds=1, ipopt_options={"max_iter": 10}, backend=trace)
    assert seen == [SolveStatus.ITERATION_LIMIT], "premise: the solve hits the cap"
    assert out is not None
    res = verify_point(m, out, with_objective=True)
    assert res.ok, res.reason
    assert res.objective == pytest.approx(0.16, abs=1e-6)
    assert res.objective < 0.1605
