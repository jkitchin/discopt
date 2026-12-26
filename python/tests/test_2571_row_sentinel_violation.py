"""#2571: a one-sided row whose value passes the +-1e20 sentinel read as violated.

``_infer_constraint_bounds`` gives a ``<=`` row the bounds ``(-1e20, 0)`` and a
``>=`` row ``(0, 1e20)``. Row-violation checks computed ``max(cl - g, 0)`` with no
test for the sentinel, so ``y - x**4 <= 0`` at ``x = 5e5`` (``g = -6.25e22``)
showed a violation of 6.2e22. The false-primal guard then withheld the feasible
optimum on every route (``status="error"``), and the B&B incumbent gate and the
NLP constant-row screen refused the region, so the search returned worse points.

Every model here has a closed-form optimum, which is the oracle.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.primal_heuristics import passes_false_primal_screen, row_violations
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.validation.feasibility import verify_point


def _model_b() -> dm.Model:
    # x**4 >= 2.56e22 > 10 >= y on the whole box: the row never binds. The optimum
    # is -10 at (5e5, 10), where the row value is -6.25e22, past the sentinel. The box
    # was [2e5, 1e6]: same route, nodes and answer, but five times the NLP work, which
    # went past the fast lane's 15 s on a slow runner.
    m = dm.Model("b2571")
    x = m.continuous("x", lb=4e5, ub=6e5)
    y = m.continuous("y", lb=0, ub=10)
    m.subject_to(y - x**4 <= 0)
    m.minimize(1e-6 * (x - 5e5) ** 2 - y)
    return m


def test_row_bound_excess_ignores_open_sides():
    from discopt._relax._numeric import row_bound_excess

    g = np.array([-6.25e22, 6.25e22, -6.25e22, 3.0, -2.0, 0.5])
    cl = np.array([-1e20, 0.0, -np.inf, -1e20, 0.0, 0.0])
    cu = np.array([0.0, 1e20, 0.0, 1.0, 1e20, 0.0])
    got = row_bound_excess(g, cl, cu)
    np.testing.assert_array_equal(got, [0.0, 0.0, 0.0, 2.0, 2.0, 0.5])
    # A non-finite row value on a bounded side still does not pass.
    assert np.isnan(row_bound_excess(np.array([np.nan]), np.array([-1e20]), np.array([0.0])))[0]


def test_row_violations_and_false_primal_screen_accept_point_past_sentinel():
    m = _model_b()
    ev = make_evaluator(m)
    x = np.array([5e5, 10.0])
    assert float(ev.evaluate_constraints(x)[0]) < -1e20  # the case under test
    assert verify_point(m, x).ok
    np.testing.assert_array_equal(row_violations(ev, x), [0.0])
    assert passes_false_primal_screen(ev, x)
    # A genuinely violated point is still refused: y = 10 > x**4 needs x < 1.78.
    m2 = dm.Model("b2571_viol")
    x2 = m2.continuous("x", lb=0, ub=1e6)
    y2 = m2.continuous("y", lb=0, ub=10)
    m2.subject_to(y2 - x2**4 <= 0)
    m2.minimize(-y2)
    ev2 = make_evaluator(m2)
    assert float(row_violations(ev2, np.array([1.0, 10.0]))[0]) == pytest.approx(9.0)
    assert not passes_false_primal_screen(ev2, np.array([1.0, 10.0]))


@pytest.mark.parametrize(
    "kw",
    [{}, {"nlp_bb": True}, {"lp_spatial": True}],
    ids=["default", "nlp_bb", "lp_spatial"],
)
def test_feasible_optimum_past_sentinel_is_returned(kw):
    # The default gap allows 1e-3 here, and which point ends the search differs by machine.
    r = _model_b().solve(time_limit=60, gap_tolerance=1e-6, **kw)
    assert r.error is None, r.error
    assert r.status in ("optimal", "feasible")
    assert r.objective == pytest.approx(-10.0, abs=1e-5)
    if r.bound is not None:
        assert r.bound <= r.objective + 1e-6
        assert r.bound <= -10.0 + 1e-5


def test_integer_ge_row_past_sentinel():
    # max x + cos(x) s.t. x**4 >= 16, x integer in [1, 9e5]: the row is slack for
    # x >= 2 and passes 1e20 above x ~ 1e5. Since |cos| <= 1 the maximum is among
    # the top few integers; enumerate them for the oracle (x = 9e5, 899999.05).
    m = dm.Model("c2571")
    x = m.integer("x", lb=1, ub=900000)
    m.subject_to(x**4 >= 16)
    m.maximize(x + dm.cos(x))
    r = m.solve(time_limit=60)
    assert r.error is None, r.error
    top = np.arange(899990.0, 900001.0)
    best = float(np.max(top + np.cos(top)))
    assert r.objective == pytest.approx(best, abs=1e-6)
    if r.bound is not None:
        assert r.bound >= r.objective - 1e-6


def test_le_row_reaching_sentinel_at_box_edge():
    # min x + sin(x) s.t. -exp(-0.01 x) <= 0, x integer in [-5000, 5000]: the row
    # is always slack and reaches -1e20 at x ~ -4605. Since |sin| <= 1 the minimum
    # is among the bottom few integers; enumerate them for the oracle.
    m = dm.Model("d2571")
    x = m.integer("x", lb=-5000, ub=5000)
    m.subject_to(-dm.exp(-0.01 * x) <= 0)
    m.minimize(x + dm.sin(x))
    r = m.solve(time_limit=60)
    assert r.error is None, r.error
    bottom = np.arange(-5000.0, -4989.0)
    best = float(np.min(bottom + np.sin(bottom)))
    assert r.objective == pytest.approx(best, abs=1e-6)
    if r.bound is not None:
        assert r.bound <= r.objective + 1e-6
