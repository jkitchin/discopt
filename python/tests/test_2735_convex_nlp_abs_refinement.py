"""#2735: the convex-NLP certificate refines its bound to the caller's abs request.

``min exp(x) - x - 1`` on ``[-2, 4]`` has its minimum 0 at ``x = 0``. The first
tangent bound is ``-1.25e-9``, which closes the default 1e-6 absolute gap, so the
certificate returned it without trying the Newton / multiplier refinements, and
``abs_gap_tolerance=1e-10`` then lost certification at the final check. The
refinement tests now use the caller's tolerance. When every refinement still
falls short, a bound that closes at the default is kept for reporting and the
solve says ``feasible``, never ``optimal``.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt import solver as solver_mod

pytestmark = pytest.mark.requires_pounce


def _solve(**kw):
    m = dm.Model()
    x = m.continuous("x", lb=-2, ub=4)
    m.minimize(dm.exp(x) - x - 1)
    return m.solve(threads=1, time_limit=20, gap_tolerance=1e-4, **kw)


def _route(r):
    assert (r.algorithm_route or "").startswith("convex-nlp"), r.algorithm_route


@pytest.mark.parametrize("atol", [None, 1e-3, 1e-6, 1e-10, 0.0])
@pytest.mark.usefixtures("python_routes")
def test_requested_abs_gap_is_reached(atol):
    r = _solve(**({} if atol is None else {"abs_gap_tolerance": atol}))
    _route(r)
    assert r.status == "optimal", (r.status, r.objective, r.bound)
    assert r.gap_certified
    assert r.bound <= r.objective
    assert r.objective == pytest.approx(0.0, abs=1e-12)
    if atol is not None and atol < 1e-6:
        assert r.objective - r.bound <= atol + 1e-15


@pytest.mark.usefixtures("python_routes")
def test_failed_refinement_keeps_the_bound_without_certifying(monkeypatch):
    # Disable every refinement: only the first tangent bound (-1.25e-9) exists.
    monkeypatch.setattr(solver_mod, "_newton_support_points", lambda *a, **k: [])
    monkeypatch.setattr(solver_mod, "_repaired_multipliers", lambda *a, **k: None)
    monkeypatch.setattr(solver_mod, "_active_row_multipliers", lambda *a, **k: None)
    monkeypatch.setattr(solver_mod, "_localized_tangent_bound", lambda *a, **k: -float("inf"))
    r = _solve(abs_gap_tolerance=1e-10)
    _route(r)
    assert r.status == "feasible", r.status
    assert not r.gap_certified
    assert r.bound is not None and r.bound <= r.objective
    assert r.objective - r.bound > 1e-10
    # The default request is still certified by the same unrefined bound.
    r_default = _solve()
    assert r_default.status == "optimal" and r_default.gap_certified


def test_open_bound_is_never_a_certificate():
    cert = solver_mod._ConvexNLPCertificate(0.0, 0.0, bound=-1.0, gap_closed=False)
    assert cert.bound == -1.0 and not cert.gap_closed
    assert solver_mod._ConvexNLPCertificate(0.0, 0.0).gap_closed


def test_context_is_scoped_to_the_call():
    assert solver_mod._certificate_abs_gap_tol() == solver_mod._DEFAULT_ABS_GAP_TOL
    _solve(abs_gap_tolerance=1e-10)
    assert solver_mod._CERT_ABS_GAP_TOL.get() is None
