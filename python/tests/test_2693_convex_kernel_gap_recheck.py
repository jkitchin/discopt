"""#2693: the convex kernel certified suboptimal points at and near zero objectives.

Its Python re-check skipped a zero incumbent, divided by ``max(1, |obj|)`` and
never saw ``abs_gap_tolerance``; the early return also bypassed #1536's check of
the published pair.
"""

import pytest
from discopt import Model

D = 2**-15


def _model(scale, shift, maximize):
    m = Model()
    t = m.continuous("t", lb=0, ub=2)
    b = m.binary("b")
    m.subject_to(t - D * (1 - b) <= 1 + D / 4)
    m.subject_to(t + 4 * D * (1 - b) <= 1 + 4 * D)
    m.subject_to(t**2 <= 2)
    obj = scale * (t - shift)
    if maximize:
        m.maximize(obj)
    else:
        m.minimize(-obj)
    return m


CASES = [
    (256, 1.0, {"abs_gap_tolerance": 1e-6}, 0.001953125),
    (1, 1 + 2**-17, {"abs_gap_tolerance": 1e-6}, 0.0),
    (256, 1.0, {"abs_gap_tolerance": 1e-6, "gap_tolerance": 1e-9}, 0.001953125),
    (65536, 1.0, {"abs_gap_tolerance": 1e-6}, 0.5),
    (256, 1.0, {}, 0.001953125),
]


@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("scale,shift,opts,best", CASES)
def test_certified_pair_closes_the_requested_gap(scale, shift, opts, best, maximize, monkeypatch):
    # #2730: an explicit abs_gap_tolerance no longer diverts the #1059 route to the
    # kernel; the route is switched off so these cases still exercise the kernel.
    if "abs_gap_tolerance" in opts:
        monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = _model(scale, shift, maximize).solve(**opts)
    sign = 1.0 if maximize else -1.0
    if r.gap_certified:
        atol = opts.get("abs_gap_tolerance", 1e-6)
        rtol = opts.get("gap_tolerance", 1e-4)
        diff = abs(r.objective - r.bound)
        assert diff <= atol or diff / max(abs(r.objective), abs(r.bound), 1e-10) <= rtol
        assert sign * r.objective == pytest.approx(best, abs=max(atol, 1e-9) * 2)
    # The bound must cover the true optimum in either case.
    assert sign * r.bound >= best - 1e-9


def test_absolute_termination_is_kept_on_the_kernel(monkeypatch):
    # #2730: pin the kernel (an explicit abs_gap_tolerance no longer diverts the
    # #1059 route to it).
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = _model(256, 1.0, True).solve(abs_gap_tolerance=1e-6, gap_tolerance=1e-9)
    assert r.gap_certified
    assert r.algorithm_route.startswith("convex-kernel")
    assert r.gap == 0.0
