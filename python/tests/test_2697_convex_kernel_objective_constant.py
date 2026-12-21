"""#2697: the convex kernel lost the objective's constant to cancellation.

The constant was recovered as ``f(x) - grad.x`` at sampled points near 1e19..1e20
(an unbounded ``s``); the ``+0.25`` cancelled, and the kernel certified 1.0 with
bound 1.000000000002 on a maximum of 1.25.
"""

import pytest
from discopt import Model
from discopt.solvers._convex_kernel import build_convex_spec


def _model(sense, s_ub, const=0.25):
    m = Model()
    t = m.continuous("t", lb=0, ub=2)
    b = m.binary("b")
    s = m.continuous("s", lb=0) if s_ub is None else m.continuous("s", lb=0, ub=s_ub)
    m.subject_to(t <= b)
    m.subject_to(t**2 <= 2)
    e = t - s + const
    if sense == "max":
        m.maximize(e)
    else:
        m.minimize(-e)
    return m


@pytest.mark.parametrize("sense", ["max", "min"])
@pytest.mark.parametrize("s_ub", [None, 10.0, 9e19])
def test_kernel_keeps_the_constant(sense, s_ub, monkeypatch):
    # #2730: an explicit abs_gap_tolerance no longer diverts the #1059 route to the
    # kernel; the route is switched off so these cases still exercise the kernel.
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = _model(sense, s_ub).solve(abs_gap_tolerance=1e-6)
    want = 1.25 if sense == "max" else -1.25
    assert r.objective == pytest.approx(want, abs=1e-6)
    if sense == "max":
        assert r.bound >= 1.25 - 1e-9
    else:
        assert r.bound <= -1.25 + 1e-9


@pytest.mark.parametrize("sense", ["max", "min"])
def test_spec_constant_is_exact(sense):
    spec = build_convex_spec(_model(sense, None))
    assert spec is not None
    want = 0.25 if sense == "max" else -0.25
    assert abs(spec["obj_const"]) == pytest.approx(abs(want), abs=0.0)
