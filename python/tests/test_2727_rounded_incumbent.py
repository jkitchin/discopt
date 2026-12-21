"""#2727: a tolerance-integral incumbent is judged and reported at its rounded point.

The convex kernel accepted an LP vertex with ``b = 2^-17`` (inside ``int_tol``) as
an incumbent, valued at the fractional vertex (``256 * 2^-17``) while the point it
claims, ``b = 0``, is worth 0. It certified 0.00195 for a maximum of
``2^-10 + 2^-27``.
"""

import numpy as np
import pytest
from discopt import Model
from discopt.validation.feasibility import verify_point

E = 2.0**-17
TRUTH = 2.0**-10 + 2.0**-27


def _model():
    m = Model()
    x = m.continuous("x", lb=0, ub=1)
    b = m.binary("b")
    m.subject_to(b - x <= E)
    m.subject_to(x**2 <= 2)
    m.maximize(256 * b - (256 + 2.0**-10) * x)
    return m


@pytest.mark.smoke
def test_convex_kernel_reports_the_rounded_point_and_its_value(monkeypatch):
    # Pin the convex kernel: with the #1059 route off it takes this model.
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    m = _model()
    r = m.solve(threads=1, time_limit=30, gap_tolerance=1e-4, abs_gap_tolerance=1e-6)
    assert "convex-kernel" in (r.algorithm_route or "")
    assert r.status == "optimal"
    xb = float(r.x["b"])
    assert xb == round(xb), f"reported binary {xb} is fractional"
    z = np.array([float(r.x["x"]), xb])
    vr = verify_point(m, z, with_objective=True)
    assert vr.ok
    assert r.objective == pytest.approx(vr.objective, abs=1e-12)
    assert r.objective == pytest.approx(TRUTH, abs=1e-9)
    assert r.bound >= TRUTH - 1e-9


def test_claimed_incumbent_snaps_and_revalues():
    """The Python boundary alone: a fractional structural point is reported snapped."""
    from discopt.solvers._convex_kernel import _claimed_incumbent

    m = _model()
    obj, x_dict, struct = _claimed_incumbent(m, np.array([0.0, E]))
    assert float(x_dict["b"]) == 0.0
    assert struct[1] == 0.0
    assert obj == pytest.approx(0.0, abs=1e-15)
