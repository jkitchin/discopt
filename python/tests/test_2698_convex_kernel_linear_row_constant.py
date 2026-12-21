"""#2698: the convex kernel lost a linear row's constant to cancellation.

``g(xa) - J @ xa`` at a sample with ``s ~ 4e18`` rounded ``t + s - 0.25`` and
``t + s`` to the same double, so ``t + s <= 0.25`` reached Rust as ``t + s <= 0``
and the kernel certified 1 on a maximum of 1.25.
"""

import numpy as np
import pytest
from discopt import Model
from discopt.solvers._convex_kernel import build_convex_spec


def _model(sense, s_ub, form="le"):
    m = Model()
    t = m.continuous("t", lb=0, ub=2)
    b = m.binary("b")
    s = m.continuous("s", lb=0) if s_ub is None else m.continuous("s", lb=0, ub=s_ub)
    m.subject_to(t <= b)
    m.subject_to(t**2 <= 2)
    if form == "le":
        m.subject_to(t + s <= 0.25)
    elif form == "ge":
        m.subject_to(0.25 >= t + s)
    else:
        m.subject_to(t + s == 0.25)
    if sense == "max":
        m.maximize(t + b)
    else:
        m.minimize(-(t + b))
    return m


@pytest.mark.parametrize("s_ub", [None, 1e18])
@pytest.mark.parametrize("form", ["le", "ge", "eq"])
def test_builder_preserves_the_row_constant(s_ub, form):
    spec = build_convex_spec(_model("max", s_ub, form))
    assert spec is not None
    rhs = np.concatenate([np.asarray(spec["le_rhs"]), np.asarray(spec["eq_rhs"])])
    assert np.any(np.isclose(np.abs(rhs), 0.25, rtol=0, atol=1e-15)), rhs


@pytest.mark.parametrize("sense", ["max", "min"])
@pytest.mark.parametrize("s_ub", [None, 1e18, 1.0])
def test_solve_reaches_the_optimum(sense, s_ub, monkeypatch):
    # #2730: an explicit abs_gap_tolerance no longer diverts the #1059 route to the
    # kernel; the route is switched off so these cases still exercise the kernel.
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = _model(sense, s_ub).solve(abs_gap_tolerance=1e-6)
    want = 1.25 if sense == "max" else -1.25
    if sense == "max":
        assert r.bound >= 1.25 - 1e-9
    else:
        assert r.bound <= -1.25 + 1e-9
    if r.gap_certified:
        assert r.objective == pytest.approx(want, abs=1e-6)
