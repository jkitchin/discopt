"""#2773: an exactly computed residual is not cancellation noise.

``verify_point`` forgives ``CANCELLATION_RTOL * term_scale`` of a row's residual as
floating-point noise. On a row whose body is rational the residual can be computed
exactly, and then there is no noise to forgive: ``64 j + 63 x b >= 65536 + 2^-15`` at
``j = 1024, b = 0`` misses by exactly ``2^-15``, under ``1e-9 * 65536``, and two
solve routes certified an objective one below the true optimum. The verifier now
re-judges such a row exactly; the routes that relied on the old verdict then need
an exact proof that the rounded integer assignment is infeasible to close the
search (the spatial kernel's undecided boxes, the LP/NLP-BB master's no-good).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from discopt import Model
from discopt.validation.exact import (
    BoxProver,
    assignment_proven_infeasible,
    exact_interval,
    exact_row_residual,
)
from discopt.validation.feasibility import verify_point


def _first():
    m = Model()
    j = m.integer("j", lb=0, ub=1026)
    b = m.binary("b")
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(64 * j + 63 * x * b >= 65536 + 2**-15)
    m.minimize(j + 2 * b)
    return m


def _second():
    m = Model()
    x = m.continuous("x", lb=1 / 512, ub=1 / 256)
    b = m.binary("b")
    m.subject_to(x**2 <= 8192 * (1 - b))
    m.maximize(b - x)
    return m


def test_verifier_rejects_exact_residual_inside_noise_allowance():
    m = _first()
    bad = verify_point(m, np.array([1024.0, 0.0, 0.0]))
    assert not bad.ok and "row 0" in bad.reason
    assert verify_point(m, np.array([1025.0, 0.0, 0.0])).ok
    m = _second()
    bad = verify_point(m, np.array([1 / 512, 1.0]))
    assert not bad.ok and "row 0" in bad.reason
    assert verify_point(m, np.array([1 / 512, 0.0])).ok


def test_unevaluated_row_keeps_float_verdict():
    """``sign`` has no rule in :mod:`exact`, so the noise allowance stands. A row with
    an enclosed function (``exp``) has no exact value but is still judged."""
    import discopt.modeling as dm

    def model(term):
        m = Model()
        j = m.integer("j", lb=0, ub=1026)
        m.subject_to(64 * j + term(j) >= 65536 + 2**-15)
        m.minimize(j)
        return m

    x = np.array([1024.0])
    m = model(lambda j: dm.sign(j) - 1)
    assert exact_interval(m, m._constraints[0].body, x, x) is None
    assert verify_point(m, x).ok
    m = model(lambda j: dm.exp(0 * j) - 1)
    assert exact_row_residual(m, m._constraints[0].body, x) is None
    assert exact_interval(m, m._constraints[0].body, x, x) is not None
    assert not verify_point(m, x).ok


def test_exact_residual_and_interval():
    m = _first()
    body = m._constraints[0].body
    r = exact_row_residual(m, body, np.array([1024.0, 0.0, 0.5]))
    # The body is normalised to ``body >= 0`` or ``body <= 0``; either way the
    # residual is exactly 2^-15 in magnitude.
    assert abs(r) == Fraction(1, 2**15)
    lo, hi = exact_interval(m, body, np.array([1024.0, 0.0, 0.0]), np.array([1024.0, 1.0, 1.0]))
    assert hi - lo == 63


def test_assignment_proof():
    m = _first()
    lb, ub, is_int = np.array([0, 0, 0.0]), np.array([1026, 1, 1.0]), np.array([1, 1, 0], bool)
    # j = 1024, b = 0: the row is empty for every x.
    assert assignment_proven_infeasible(m, [1024.0 + 2**-21, 0.0, 0.3], lb, ub, is_int)
    # j = 1024, b = 1: x >= 2^-15 / 63 satisfies it, so no proof.
    assert not assignment_proven_infeasible(m, [1024.0, 1.0, 0.0], lb, ub, is_int)
    assert not assignment_proven_infeasible(m, [1025.0, 0.0, 0.0], lb, ub, is_int)
    m = _second()
    lb, ub, is_int = np.array([1 / 512, 0.0]), np.array([1 / 256, 1.0]), np.array([0, 1], bool)
    assert assignment_proven_infeasible(m, [1 / 512, 1.0], lb, ub, is_int)
    assert not assignment_proven_infeasible(m, [1 / 512, 0.0], lb, ub, is_int)
    prover = BoxProver(_first())
    assert prover(np.array([1024.0, 0.0, 0.0]), np.array([1024.0, 0.0, 1.0]))
    assert not prover(np.array([1024.0, 1.0, 0.0]), np.array([1024.0, 1.0, 1.0]))
    assert (prover.calls, prover.proved) == (2, 1)


@pytest.mark.requires_pounce
@pytest.mark.usefixtures("python_routes")
def test_native_spatial_certifies_true_minimum():
    r = _first().solve(threads=1, time_limit=120)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(1025.0, abs=1e-9)
    assert r.bound <= 1025.0 + 1e-9
    assert float(r.x["j"]) == pytest.approx(1025.0)


@pytest.mark.requires_pounce
@pytest.mark.usefixtures("no_presolve_apply")
@pytest.mark.usefixtures("python_routes")
def test_lp_nlp_bb_certifies_true_maximum():
    r = _second().solve(threads=1, time_limit=120)
    assert "lp_nlp_bb" in r.algorithm_route, r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-1 / 512, abs=1e-12)
    assert r.bound >= -1 / 512 - 1e-9
    assert float(r.x["b"]) == pytest.approx(0.0, abs=1e-9)


def _decimal():
    m = Model()
    x = m.integer("x", lb=0, ub=5)
    y = m.integer("y", lb=0, ub=5)
    m.subject_to(0.1 * x + 0.2 * y <= 0.3)
    m.maximize(x + y)
    return m


@pytest.mark.parametrize("pt", [(1.0, 1.0), (3.0, 0.0)])
def test_decimal_row_is_not_proved_empty(pt):
    """Review of #2779: ``Fraction(0.1) + Fraction(0.2) > Fraction(0.3)``, so a
    zero-tolerance proof dropped ``(1, 1)`` and ``(3, 0)``, which the verifier
    accepts. A proof must miss by more than the verifier's allowance."""
    m = _decimal()
    x = np.array(pt)
    lb, ub, is_int = np.zeros(2), np.full(2, 5.0), np.array([True, True])
    assert verify_point(m, x, with_objective=True).ok
    assert not assignment_proven_infeasible(m, x, lb, ub, is_int)
    assert not BoxProver(m)(x, x)
    # A point that really misses is still proved: (2, 1) misses by 0.1.
    assert assignment_proven_infeasible(m, np.array([2.0, 1.0]), lb, ub, is_int)
    assert not verify_point(m, np.array([2.0, 1.0])).ok


def test_rounding_margin_covers_large_decimal_row():
    """``0.1 * 3e6 <= 3e5`` misses exactly by ~1.7e-11, past the verifier's 1e-12
    floor, but the float row evaluates to 0: the miss is rounding, not position."""
    m = Model()
    x = m.integer("x", lb=0, ub=4e6)
    m.subject_to(0.1 * x <= 3e5)
    m.minimize(-x)
    body = m._constraints[0].body
    miss = abs(exact_row_residual(m, body, np.array([3e6])))
    assert 1e-12 < miss < 1e-10
    assert verify_point(m, np.array([3e6])).ok
    assert not assignment_proven_infeasible(m, [3e6], [0.0], [4e6], [True])


@pytest.mark.requires_pounce
@pytest.mark.usefixtures("python_routes")
def test_decimal_row_optimum_native_spatial():
    """The optimum ``j = 3, b = 0`` sits on ``0.3 j >= 0.9``, exactly infeasible by
    representation error and accepted by the verifier."""
    m = Model()
    j = m.integer("j", lb=0, ub=10)
    b = m.binary("b")
    x = m.continuous("x", lb=0, ub=1)
    m.subject_to(0.3 * j + 0.3 * x * b >= 0.9)
    m.minimize(j + 5 * b - 0.01 * x)
    r = m.solve(threads=1, time_limit=120)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(2.99, abs=1e-9)
    assert float(r.x["j"]) == pytest.approx(3.0)


@pytest.mark.requires_pounce
@pytest.mark.usefixtures("python_routes")
def test_decimal_row_optimum_lp_nlp_bb():
    m = Model()
    x = m.integer("x", lb=0, ub=5)
    y = m.integer("y", lb=0, ub=5)
    z = m.continuous("z", lb=0, ub=1)
    m.subject_to(0.1 * x + 0.2 * y + 0.1 * z**2 <= 0.3)
    m.maximize(x + 2 * y + z)
    r = m.solve(threads=1, time_limit=120)
    assert "lp_nlp_bb" in r.algorithm_route, r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(3.0, abs=1e-6)
