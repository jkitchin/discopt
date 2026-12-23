"""#2838: the rounding slack of a tangent on a dense quadratic with open sides.

Charging the slope error over the implied box (#2803) put the running error bound of a
473-term row at 1.7e-9, over the 1e-9 it may be used up to, so every cut paid for an
interval enclosure (135 ms) and 25 smallinvDAX instances stopped certifying.
"""

from __future__ import annotations

from fractions import Fraction as F

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt._relax import tangent_rounding as T
from discopt._tape_nlp_evaluator import make_evaluator


def _portfolio(n=30, reach=500.0):
    """``x' Q x <= t`` with ``x`` open above and closed only by a row, as in smallinvDAX."""
    rng = np.random.default_rng(3)
    a = rng.normal(size=(n, n))
    q = (a @ a.T) / n**2
    m = Model()
    x = m.continuous("x", shape=(n,), lb=0)
    t = m.continuous("t", lb=0)
    m.minimize(t)
    m.subject_to(sum(q[i, j] * x[i] * x[j] for i in range(n) for j in range(i, n)) - t <= 0)
    m.subject_to(sum(x[i] for i in range(n)) <= reach)
    m.subject_to(t <= reach)
    return m


def test_a_dense_quadratic_on_open_sides_needs_no_enclosure(monkeypatch):
    m = _portfolio()
    ev = make_evaluator(m)
    enclosed = []
    real = T.TangentErrors._enclosed

    def counted(self, *a):
        enclosed.append(real(self, *a))
        return enclosed[-1]

    monkeypatch.setattr(T.TangentErrors, "_enclosed", counted)
    rng = np.random.default_rng(0)
    over = 0
    for _ in range(20):
        p = rng.uniform(0, 12, 31)
        errors = T.TangentErrors(ev, p)
        # #2803 is kept: the distance reaches the bound the rows imply.
        assert errors._dist.max() >= 480
        f = float(ev.evaluate_constraints(p)[0])
        g = np.asarray(ev.evaluate_jacobian(p))[0]
        limit = T._NEGLIGIBLE_SHIFT * np.abs(g).max()
        over += errors._state.running(0).bound(p, errors._dist) > limit
        assert 0 < errors.slack(0, f, g) <= limit
    assert over == 20, "the running bound sufficed, so this instance tests nothing"
    assert not enclosed


def _bodies(x):
    return [
        sum((0.1 * (i + 1) + 0.07 * j) * x[i] * x[j] for i in range(4) for j in range(4)),
        (x[0] - 0.3 * x[1]) ** 2 * 1e4 - 1e4 * x[0] * x[0] + (x[2] + 0.1) ** 4 / 7.0,
        -(x[0] * x[1] * 0.1 - (x[2] - x[3] * 0.7) ** 3) + 1e3 * x[3] - 0.1,
        x[1] * (x[0] * (x[1] + 0.1) - x[2]) - x[1] * x[1] * x[0] + 0.3,
    ]


@pytest.mark.parametrize("which", range(4))
def test_the_monomial_bound_covers_the_exact_error(which):
    """Against rational arithmetic, for the evaluator's values and for perturbed ones."""
    m = Model()
    x = m.continuous("x", shape=(5,), lb=-1e4, ub=1e4)
    m.subject_to(_bodies(x)[which] <= 0)
    m.minimize(x[4])
    ev = make_evaluator(m)
    run = T._RunningError.compile(m._constraints[0].body, m)
    poly = T._Monomials.compile(run)
    assert poly is not None
    rng = np.random.default_rng(which)
    dist = np.array([463.0, 1.0, 2e4, 30.0, 7.0])
    measured = 0
    for k in range(200):
        p = rng.uniform(-1, 1, 5) * 10.0 ** rng.integers(-3, 4, 5)
        f = float(ev.evaluate_constraints(p)[0])
        g = np.array(ev.evaluate_jacobian(p))[0]
        if k % 2:  # a wrong value, or a slope on a column the body does not have
            f += 1e-7 * rng.normal()
            g[rng.integers(5)] += 1e-9 * rng.normal()
        before = g.copy()
        true = run.exact_error(p, dist, f, g)
        got = poly.error(p, dist, f, g)
        assert np.array_equal(g, before)
        assert true is not None and got is not None and F(true) <= F(got)
        measured += true > 0
    assert measured >= 150, measured


def test_the_monomial_bound_is_signed_with_a_maximized_objective():
    m = Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=10)
    m.maximize(-0.3 * x[0] * x[0] - 0.1 * x[0] * x[1] - 0.7 * x[1] * x[1] + x[0])
    ev = make_evaluator(m)
    p = np.array([1.3, 2.7])
    errors = T.TangentErrors(ev, p)
    f, g = float(ev.evaluate_objective(p)), np.asarray(ev.evaluate_gradient(p))
    assert errors._state.sources[2]  # the evaluator minimizes the negated objective
    poly = errors._state.monomials(None)
    assert poly.error(p, errors._dist, -f, -g) < 1e-12 < poly.error(p, errors._dist, f, g)


def test_the_monomial_form_declines_what_it_does_not_cover(monkeypatch):
    m = Model()
    x = m.continuous("x", shape=(3,), lb=0.1, ub=10)

    def compiled(body):
        return T._Monomials.compile(T._RunningError.compile(body, m))

    assert compiled(x[0] * x[1] + x[2] ** 4) is not None
    assert compiled(dm.exp(x[0])) is None
    assert compiled(x[0] / x[1]) is None
    assert compiled(x[0] ** 5) is None
    assert compiled(x[0] ** 0.5) is None
    assert compiled(1e-80 * x[0] * x[1]) is None
    shared = x[0] * x[1] + 0.5
    poly = compiled(shared * shared - shared)
    assert poly.error(np.array([2.0, 3.0, 1.0]), np.ones(3), 35.75, np.array([36.0, 24, 0])) < 1e-12
    for bad in (np.nan, np.inf, 1e-70, 1e70):
        assert poly.error(np.array([bad, 1.0, 1.0]), np.ones(3), 0.0, np.zeros(3)) is None
    monkeypatch.setattr(T, "_EXPAND_MAX_WORK", 10)
    assert compiled((x[0] + x[1] + x[2]) * (x[0] + x[1] + x[2] + 1)) is None


def test_the_opt_out_restores_the_enclosure_and_garbage_is_refused(monkeypatch):
    ev = make_evaluator(_portfolio())
    p = np.random.default_rng(0).uniform(0, 12, 31)
    f = float(ev.evaluate_constraints(p)[0])
    g = np.asarray(ev.evaluate_jacobian(p))[0]

    def slack(raw):
        monkeypatch.setenv("DISCOPT_TANGENT_MONOMIAL_SLACK", raw)
        errors = T.TangentErrors(ev, p)
        return errors.slack(0, f, g), errors

    off, errors = slack("0")
    assert off == errors._enclosed(errors._state.expression(0), False, f, g)
    assert off != slack("1")[0] == slack("")[0] == slack(" ON ")[0]
    monkeypatch.delenv("DISCOPT_TANGENT_MONOMIAL_SLACK")
    assert T.monomial_slack_enabled()
    with pytest.raises(ValueError, match="DISCOPT_TANGENT_MONOMIAL_SLACK='maybe'"):
        slack("maybe")


def test_an_exact_slope_is_charged_nothing_however_far_the_column_reaches():
    """``s`` enters as ``1*s`` alone, so its slope cannot round. Charging it a flat few
    ulps over ``s <= 1e6`` cost ``test_1561``'s witness its certificate."""
    m = Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=4)
    s = m.continuous("s", lb=0, ub=1e6)
    m.subject_to(x[0] ** 2 + x[1] ** 2 + s <= 32.0 - 8e-6)
    m.subject_to(0.1 * x[0] * 3 + 0.1 * s + x[1] ** 2 <= 9.0)
    m.minimize(s)
    ev = make_evaluator(m)
    state = T._row_errors(ev)
    p = np.array([3.9999995, 3.7, 0.3])
    f, jac = ev.evaluate_constraints(p), np.asarray(ev.evaluate_jacobian(p))
    near, far = np.array([4.0, 4.0, 1.0]), np.array([4.0, 4.0, 1e6])
    exact = state.monomials(0)
    assert exact.error(p, near, f[0], jac[0]) == exact.error(p, far, f[0], jac[0]) < 1e-13
    # ``0.1*x*3`` has a coefficient that is itself rounded, ``0.1*s`` has not; the slope of
    # ``x**2`` is two products and their sum.
    slope_ops = dict(zip(state.monomials(1)._cols.tolist(), state.monomials(1)._slope_ops.tolist()))
    assert slope_ops == {0: 1, 1: 2, 2: 0}
