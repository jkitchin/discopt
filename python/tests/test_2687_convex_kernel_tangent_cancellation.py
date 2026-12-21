"""#2687: the convex kernel's OA tangent lost its right-hand side to cancellation.

At ``x̄ = (3, 2**27)`` the tangent of ``x**2 + 2**27*y <= 9`` was formed as
``rhs - g(x̄) + ∇g(x̄)·x̄`` with both large terms near 2**54; the exact 18 rounded
to 16 and the cut ``6x + By <= 16`` removed the optimum ``(3, 0)``.
"""

import pytest
from discopt import Model

B = 2**27


def _model():
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    y = m.continuous("y", lb=0, ub=B)
    m.subject_to(x**2 + B * y <= 9)
    m.maximize(x + y)
    return m


@pytest.mark.parametrize("kw", [{"abs_gap_tolerance": 1e-6}, {}])
def test_kernel_does_not_cut_off_the_optimum(kw, monkeypatch):
    # #2730: an explicit abs_gap_tolerance no longer diverts the #1059 route to the
    # kernel; the route is switched off so these cases still exercise the kernel.
    if "abs_gap_tolerance" in kw:
        monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = _model().solve(threads=1, **kw)
    assert r.bound >= 3.0 - 1e-9, (r.algorithm_route, r.bound)
    if r.gap_certified:
        assert r.objective == pytest.approx(3.0, abs=1e-6)


def test_the_kernel_route_is_the_one_exercised(monkeypatch):
    # #2730: an explicit abs_gap_tolerance no longer diverts the #1059 route to the
    # kernel; switch the route off to pin the kernel.
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    r = _model().solve(threads=1, abs_gap_tolerance=1e-6)
    assert r.algorithm_route.startswith("convex-kernel")
