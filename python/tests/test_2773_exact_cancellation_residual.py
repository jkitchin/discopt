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


def test_non_rational_row_keeps_float_verdict():
    """A transcendental body is not evaluated exactly, so the noise allowance stands."""
    import discopt.modeling as dm

    m = Model()
    j = m.integer("j", lb=0, ub=1026)
    m.subject_to(64 * j + dm.exp(0 * j) - 1 >= 65536 + 2**-15)
    m.minimize(j)
    assert exact_row_residual(m, m._constraints[0].body, np.array([1024.0])) is None
    assert verify_point(m, np.array([1024.0])).ok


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
def test_native_spatial_certifies_true_minimum():
    r = _first().solve(threads=1, time_limit=120)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(1025.0, abs=1e-9)
    assert r.bound <= 1025.0 + 1e-9
    assert float(r.x["j"]) == pytest.approx(1025.0)


@pytest.mark.requires_pounce
def test_lp_nlp_bb_certifies_true_maximum():
    r = _second().solve(threads=1, time_limit=120)
    assert "lp_nlp_bb" in r.algorithm_route, r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-1 / 512, abs=1e-12)
    assert r.bound >= -1 / 512 - 1e-9
    assert float(r.x["b"]) == pytest.approx(0.0, abs=1e-9)
