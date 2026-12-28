"""#2589: GPs whose variables are positive because the rows say so, not the bounds.

``classify_gp`` needs every declared lower bound to be strictly positive. Many
geometric programs state positivity through their rows instead (prob07:
``x0 >= 1.2 * x3`` with ``x3 >= 100`` and ``x0 >= 0``; an epigraph objective
variable that is free). ``implied_positive_gp`` proves those bounds with FBBT and
hands the GP route a copy that carries them.

A second, older defect sat in front of it: ``Model.solve`` recentres a variable
with a one-sided ``lb >= 100`` to ``z + c`` before ``solve_model`` runs, which
turns ``x**a`` into ``(z + c)**a``. Then even a model with declared positive bounds
was no longer a GP: ``solver="gp"`` raised and the auto route fell through to
spatial B&B. Recentring now leaves a model the GP route takes in its own
coordinates.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.convexity.posynomial import is_posynomial, lower_bound_override
from discopt.gp import classify_gp, implied_positive_gp
from discopt.modeling import _recentre

FLAG = "DISCOPT_GP_IMPLIED_POSITIVITY"


def _implied_gp(*, prove_y: bool = True):
    """A GP whose positivity only the rows give: ``x, y >= 0`` and ``t`` free.

    ``1.2 a <= x`` with ``a >= 100`` gives ``x >= 120``; ``5 <= y`` gives
    ``y >= 5`` (both monomial <= monomial, as prob07 writes them); the objective
    row gives ``t`` a positive bound. The objective is
    increasing in every variable, so the optimum is at ``a = 100, x = 120, y = 5``.
    With ``prove_y=False`` the ``y`` row is ``200 / (x y) <= 1``, which needs
    ``y > 0`` but from which FBBT proves nothing (``x`` is unbounded above and the
    quotient's denominator range contains 0).
    """
    m = dm.Model("gp_implied")
    a = m.continuous("a", lb=100.0)
    x = m.continuous("x", lb=0.0)
    y = m.continuous("y", lb=0.0, ub=1e3)
    t = m.continuous("t", lb=-1e9, ub=1e9)
    m.minimize(t)
    m.subject_to(3.0 * x**0.65 + 2.0 * y**0.4 + a**0.5 <= t)
    m.subject_to(1.2 * a <= x)
    if prove_y:
        m.subject_to(5.0 <= y)
    else:
        m.subject_to(200.0 / (x * y) <= 1.0)
    return m


OPT = 3.0 * 120.0**0.65 + 2.0 * 5.0**0.4 + 10.0


def _lbs(m):
    return [float(np.ravel(v.lb)[0]) for v in m._variables]


def test_model_is_not_a_gp_on_declared_bounds():
    assert classify_gp(_implied_gp()) is None


def test_implied_copy_is_a_gp_with_proved_positive_bounds(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    m = _implied_gp()
    declared = _lbs(m)
    gp_model = implied_positive_gp(m)
    assert gp_model is not None and gp_model is not m
    assert classify_gp(gp_model) is not None
    new = _lbs(gp_model)
    # positive everywhere, never below the declared bound, and at most half the
    # FBBT bound where raised (x: 120 proved -> 60; y: 5 proved -> 2.5)
    assert all(b > 0.0 for b in new)
    assert all(n >= d for n, d in zip(new, declared))
    assert new[0] == 100.0  # a was already positive: untouched
    assert new[1] == pytest.approx(60.0)
    assert new[2] == pytest.approx(2.5)
    # the caller's model is not touched
    assert _lbs(m) == declared


@pytest.mark.usefixtures("python_routes")
def test_auto_solve_routes_to_gp_and_certifies_the_optimum(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    m = _implied_gp()
    declared = _lbs(m)
    r = m.solve(time_limit=60)
    assert r.algorithm_route.startswith("gp: ")
    assert "[#2589 implied positivity]" in r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(OPT, rel=1e-6)
    assert r._model is m
    assert float(r.value(m._variables[1])) == pytest.approx(120.0, rel=1e-5)
    assert float(r.value(m._variables[2])) == pytest.approx(5.0, rel=1e-5)
    assert _lbs(m) == declared


def test_explicit_gp_solver_accepts_implied_positivity(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    r = _implied_gp().solve(solver="gp")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(OPT, rel=1e-6)


def test_unproved_positivity_is_not_routed(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    m = _implied_gp(prove_y=False)
    assert implied_positive_gp(m) is None
    with pytest.raises(ValueError, match="not a geometric program"):
        _implied_gp(prove_y=False).solve(solver="gp")


def test_flag_off_restores_the_declared_bound_rule(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    assert implied_positive_gp(_implied_gp()) is None
    with pytest.raises(ValueError, match="not a geometric program"):
        _implied_gp().solve(solver="gp")


def test_discrete_model_is_not_routed(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    m = _implied_gp()
    n = m.integer("n", lb=1, ub=3)
    m.subject_to(n <= 2)
    assert implied_positive_gp(m) is None


def test_lower_bound_override_is_scoped():
    m = dm.Model("ovr")
    x = m.continuous("x", lb=0.0, ub=10.0)
    expr = 2.0 * x**0.5
    assert not is_posynomial(expr, m)
    with lower_bound_override(np.ones(1)):
        assert is_posynomial(expr, m)
    assert not is_posynomial(expr, m)


def _declared_gp_with_large_offset():
    m = dm.Model("gp150")
    x = m.continuous("x", lb=150.0)  # one-sided lb >= 100: recentring would move it
    y = m.continuous("y", lb=1.0, ub=50.0)
    m.minimize(x * y + 1e4 / y)
    m.subject_to(1000.0 / (x * y) <= 1.0)
    return m


# min x*y + 1e4/y s.t. x*y >= 1000, x >= 150, 1 <= y <= 50. The objective grows
# with x, so x = 150 unless the row binds. For y >= 20/3 the row is slack and the
# objective is 150 y + 1e4/y, minimised at y = sqrt(1e4/150) ~ 8.16 (inside the
# box): 2 sqrt(1.5e6). For y < 20/3 the row binds, x y = 1000, and the objective
# 1000 + 1e4/y is above 2500.
OPT150 = 2.0 * math.sqrt(150.0 * 1e4)


@pytest.mark.usefixtures("python_routes")
def test_declared_gp_with_offset_is_not_recentred_away_from_the_gp_route():
    assert classify_gp(_declared_gp_with_large_offset()) is not None
    r = _declared_gp_with_large_offset().solve(solver="gp")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(OPT150, rel=1e-6)
    r = _declared_gp_with_large_offset().solve(time_limit=60)
    assert r.algorithm_route.startswith("gp: ")
    assert r.objective == pytest.approx(OPT150, rel=1e-6)


@pytest.mark.requires_rust_solver
@pytest.mark.parametrize("build, best", [("implied", OPT), ("offset", OPT150)])
def test_the_default_route_certifies_both(monkeypatch, build, best):
    """Whichever route of the crate takes them: positivity only the rows give, and a variable
    that recentring would move."""
    monkeypatch.delenv(FLAG, raising=False)
    m = _implied_gp() if build == "implied" else _declared_gp_with_large_offset()
    declared = _lbs(m)
    r = m.solve(time_limit=60)
    assert "discopt-solver" in r.algorithm_route, r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(best, rel=1e-6)
    assert r.bound <= best * (1 + 1e-9) and r.bound == pytest.approx(best, rel=1e-4)
    assert _lbs(m) == declared


def test_recentre_keep_coordinates_hook():
    m = _declared_gp_with_large_offset()
    assert _recentre.recentre(m, keep_coordinates=lambda: True) is None
    assert _recentre.recentre(m, keep_coordinates=lambda: False) is not None
    # asked only when something would move
    asked = []
    m2 = dm.Model("nothing_to_move")
    z = m2.continuous("z", lb=1.0, ub=2.0)
    m2.minimize(z)
    assert _recentre.recentre(m2, keep_coordinates=lambda: asked.append(1) or True) is None
    assert asked == []


# --- The GP routes' bound is the log solve's bound, not the point's value --------
#
# ``solve_gp`` reported ``bound = objective``: the value at the interior-point
# solution, which sits above the minimum by the solve's tolerance. On prob07 that
# bound (154990.234083) crossed a verified feasible point (154990.229402), and the
# solve discarded the better point. ``solve_gp_minlp`` used a node's point value
# as its pruning bound, at a merely ``feasible`` (unconverged) point too.


def _stub_log_solve(monkeypatch, **fields):
    """Make every log-space solve report ``fields`` over its real result."""
    import dataclasses

    import discopt.gp as gp

    real_build = gp._build_log_model

    def build(*args, **kwargs):
        log_model = real_build(*args, **kwargs)
        real_solve = log_model.solve

        def solve(**kw):
            return dataclasses.replace(real_solve(**kw), **fields)

        log_model.solve = solve
        return log_model

    monkeypatch.setattr(gp, "_build_log_model", build)


def test_gp_bound_is_valid_and_below_the_point():
    r = _declared_gp_with_large_offset().solve(solver="gp")
    assert r.gap_certified
    assert r.bound <= OPT150 <= r.objective + 1e-9 * OPT150
    m = _implied_gp()
    r = m.solve(solver="gp")
    assert r.gap_certified and r.bound <= OPT <= r.objective + 1e-9 * OPT


def test_gp_log_solve_without_a_bound_is_not_certified(monkeypatch):
    from discopt.gp import solve_gp

    _stub_log_solve(monkeypatch, bound=None, gap=None, gap_certified=False)
    r = solve_gp(_declared_gp_with_large_offset())
    assert r is not None
    assert r.objective == pytest.approx(OPT150, rel=1e-6)
    assert r.bound is None and not r.gap_certified and r.status == "feasible"


def test_gp_minlp_does_not_prune_on_an_unconverged_node(monkeypatch):
    from discopt.gp import solve_gp_minlp

    # every node relaxation stops at ``feasible``: no node has a bound
    _stub_log_solve(monkeypatch, status="feasible", gap_certified=False)
    m = dm.Model("gpminlp")
    n = m.integer("n", lb=1, ub=5)
    m.minimize(n + 2.25 / n)
    r = solve_gp_minlp(m)
    assert r is not None
    assert not r.gap_certified
    assert r.bound is None or r.bound <= 3.125 + 1e-9


def test_gp_zero_gap_tolerance_is_kept(monkeypatch):
    """An explicit ``gap_tolerance=0`` is not replaced by the 1e-4 default (#2627
    review): a log solve whose own bound sits below its point then certifies only
    if the x-space gap is exactly zero."""
    from discopt.gp import solve_gp

    m = _declared_gp_with_large_offset()
    r = solve_gp(m, gap_tolerance=0.0)
    assert r is not None
    # Measured: the log solve itself withholds its certificate at gap 0 (its KKT
    # residuals are ~1e-9), so no bound reaches this route and it under-claims.
    assert r.gap_certified == (r.gap == 0.0)
    assert not r.gap_certified or r.status == "optimal"
    if not r.gap_certified:
        assert r.status != "optimal"
