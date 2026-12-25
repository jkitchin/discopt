"""#2894: convexity recognition refuses a high-degree product without expanding it.

MINLPLib ``johnall`` has 190 rows, each a product estimated at 16.8 M terms. The quadratic
extraction expanded each up to its 2**20-term budget only to find a cubic term, and the
entropy-block rule converted every prefix of the product to a rational function before
testing for the log it needs. Together they took the whole 30 s solve.
"""

from __future__ import annotations

import random

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import quadratic_form as QF
from discopt._relax import term_classifier as TC
from discopt._relax.convexity import termwise as TW
from discopt._relax.convexity.lattice import Curvature
from discopt._relax.milp_relaxation import _expr_to_polynomial


def _long_product(m, n=24):
    x = m.continuous("x", shape=(n,), lb=0.0, ub=1.0)
    e = 1.0 - 0.5 * x[0]
    for i in range(1, n):
        e = e * (1.0 - 0.5 * x[i])
    return e


def _random_expr(r, leaves, depth):
    k = r.random()
    if depth == 0 or k < 0.15:
        return r.choice(leaves)

    def sub():
        return _random_expr(r, leaves, depth - 1)

    if k < 0.45:
        return sub() + r.choice([0.1, -2.5, 1e-9, 7.0]) * sub()
    if k < 0.6:
        return sub() - sub()
    if k < 0.85:
        return sub() * sub()
    if k < 0.9:
        return -sub()
    if k < 0.95:
        return sub() / r.choice([3.0, 0.1])
    return sub() ** r.choice([2, 3])


def test_the_proof_never_contradicts_the_expansion():
    r = random.Random(2894)
    m = dm.Model("r")
    x = m.continuous("x", shape=(4,))
    leaves = [x[i] for i in range(4)]
    fired = quadratic = 0
    for _ in range(1500):
        e = _random_expr(r, leaves, r.choice([2, 3, 4]))
        poly = _expr_to_polynomial(TC.distribute_products(e), m)
        # None: the walker declines the shape, which extracts nothing either.
        is_quadratic = poly is not None and all(len(mono) <= 2 for _c, mono in poly[1])
        proved = QF._proves_degree_above_two(e, m)
        assert not (proved and is_quadratic), str(e)
        fired += proved
        quadratic += is_quadratic
    assert fired > 200 and quadratic > 200


def test_a_cancelled_cubic_is_not_proved():
    m = dm.Model("c")
    x, y = m.continuous("x"), m.continuous("y")
    assert QF._proves_degree_above_two(x * x * y, m)
    assert not QF._proves_degree_above_two(x * x * y - y * x * x + x * y, m)


def test_non_polynomials_are_undecided():
    m = dm.Model("n")
    x = m.continuous("x", lb=1.0, ub=2.0)
    for e in (dm.log(x) * x * x * x, x**0.5, 1.0 / x, x ** (-1)):
        assert not QF._proves_degree_above_two(e, m)


def test_a_long_product_is_refused_without_expanding_it(monkeypatch):
    m = dm.Model("p")
    e = _long_product(m)
    assert TC.estimate_distributed_terms(TC.fold_affine_constants(e)) > 2**20

    def refuse(*a, **k):
        raise AssertionError("the product was expanded")

    monkeypatch.setattr(TC, "_distribute_folded", refuse)
    assert QF.extract_quadratic_support(e, m) is None


def test_a_large_quadratic_row_is_still_extracted(monkeypatch):
    monkeypatch.setattr(QF, "_DEGREE_PROOF_MIN_TERMS", 0)
    m = dm.Model("q")
    x = m.continuous("x", shape=(3,))
    support, Q, c, d = QF.extract_quadratic_support(
        (x[0] + 2.0 * x[1] - 1.0) * (x[1] - x[2]) + 3.0, m
    )
    p = np.array([0.3, -1.2, 2.5])
    want = (p[0] + 2 * p[1] - 1) * (p[1] - p[2]) + 3
    assert support == (0, 1, 2)
    assert p @ Q @ p + c @ p + d == pytest.approx(want, abs=1e-12)


def test_the_entropy_rule_asks_for_a_log_before_expanding(monkeypatch):
    m = dm.Model("e")
    e = _long_product(m)
    p = m.continuous("p", lb=0.1, ub=1.0)
    q = m.continuous("q", lb=0.1, ub=1.0)
    entropy = p * dm.log(p / q)

    def box():
        return TW.proof_box(m, {})

    assert TW.entropy_block_curvature(entropy, m, box) == Curvature.CONVEX

    def refuse(*a, **k):
        raise AssertionError("expanded a factor of a product with no log")

    monkeypatch.setattr(TW, "to_rational", refuse)
    assert TW.entropy_block_curvature(e, m, box) is None
