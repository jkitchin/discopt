"""#2647: a refused candidate must not override a proven-infeasible master.

``solve_oa`` returns its best *refused* candidate (unverified) when the loop ends
with no verified incumbent, as a warm start for the caller. It did so whatever the
termination reason was, including ``master_infeasible``, which is a proof of
infeasibility: the master is a relaxation carrying only valid rows, so its
infeasibility already excludes every refused point. ECP refuses each master point
(they violate the nonlinear row), so on an infeasible convex MIQCP the resurrected
point replaced the ``infeasible`` verdict, the exit gate refused it again, and
``Model.solve``'s false-primal guard turned the result into ``status="error"``.

Oracle (by hand): every point of ``{0,1}^2`` gives ``(x-0.5)^2 + (y-0.5)^2 = 0.5``,
so ``<= 0.4`` is infeasible by 0.1 everywhere.
"""

import discopt.modeling as dm
import pytest

pytestmark = pytest.mark.smoke


def _model(rhs: float) -> dm.Model:
    m = dm.Model("issue2647")
    x = m.integer("x", lb=0, ub=1)
    y = m.integer("y", lb=0, ub=1)
    m.minimize(x + y)
    m.subject_to((x - 0.5) ** 2 + (y - 0.5) ** 2 <= rhs)
    return m


@pytest.mark.parametrize("method", ["ecp", "oa", "goa", "lp_nlp_bb"])
def test_infeasible_convex_miqcp_reports_infeasible(method):
    r = _model(0.4).solve(time_limit=20, solver="mip-nlp", mip_nlp_method=method)
    assert r.status == "infeasible", (method, r.status, r.error)
    assert r.objective is None
    assert r.x is None
    assert r.error is None


def test_ecp_refused_candidates_were_present():
    """The ECP case exercises the refused-candidate path, so the test above is not
    passing vacuously: the route refused candidates and still ended infeasible."""
    r = _model(0.4).solve(time_limit=20, solver="mip-nlp", mip_nlp_method="ecp")
    trace = r.mip_nlp_trace
    assert trace["termination_reason"] == "master_infeasible"
    assert trace["summary"]["rejected_incumbent_count"] > 0
    assert r.status == "infeasible"


def test_feasible_control_unchanged():
    """Same structure with ``rhs=0.6``: every integer point is feasible, optimum 0."""
    r = _model(0.6).solve(time_limit=20, solver="mip-nlp", mip_nlp_method="ecp")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.0, abs=1e-6)
