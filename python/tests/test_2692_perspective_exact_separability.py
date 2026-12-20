"""#2692: the perspective separability gate must be exact.

A Hessian row with a nonzero off-diagonal entry below the old absolute cutoff
(1e-12) was read as separable; the whole square was lifted, the residual was
indefinite, and the OA master certified 0.51 on a problem whose optimum is 0.5.
"""

import discopt.modeling as dm
import pytest
from discopt._relax.perspective import find_candidates, perspective_objective_terms


def _coupled(cross: float):
    m = dm.Model()
    x = m.continuous("x", lb=0.0, ub=5.0)
    z = m.continuous("z", lb=0.0, ub=5.0)
    y = m.binary("y")
    m.subject_to(x - 5.0 * y <= 0)
    m.minimize(x * x + cross * x * z + 0.5 * z * z)
    return m


@pytest.mark.parametrize("cross", [2.0**-40, 1e-13, 1e-12, 1.0000001e-12, 1e-6])
def test_any_nonzero_coupling_blocks_the_lift(cross):
    m = _coupled(cross)
    assert not [c for c in find_candidates(m) if c.flat == 0]
    assert all(t[0] != 0 for t in perspective_objective_terms(m))


def test_separable_square_is_still_lifted():
    assert any(c.flat == 0 for c in find_candidates(_coupled(0.0)))


def test_exact_cancellation_is_still_lifted():
    m = dm.Model()
    x = m.continuous("x", lb=0.0, ub=5.0)
    z = m.continuous("z", lb=0.0, ub=5.0)
    y = m.binary("y")
    m.subject_to(x - 5.0 * y <= 0)
    m.minimize(x * x + 0.25 * x * z - 0.25 * x * z + 0.5 * z * z)
    assert any(c.flat == 0 for c in find_candidates(m))


def _issue_model(scale_x: int, qxx: float, qxt: float):
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=2**scale_x)
    t = m.continuous("t", lb=0, ub=2**22)
    y = m.binary("y")
    m.subject_to(x - 2**scale_x * y <= 0)
    m.subject_to(x - 2**scale_x * y >= 0)
    m.subject_to(t + 2**22 * y >= 2**22)
    m.minimize(qxx * x * x + qxt * x * t + 2.0**-45 * t * t - 0.49 * y)
    return m


@pytest.mark.parametrize("scale_x,qxx,qxt", [(18, 2.0**-36, 2.0**-40), (16, 2.0**-32, 2.0**-38)])
def test_mip_nlp_certifies_the_true_optimum(scale_x, qxx, qxt):
    r = _issue_model(scale_x, qxx, qxt).solve(solver="mip-nlp", threads=1)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.5, abs=1e-6)
    assert r.bound <= 0.5 + 1e-6
