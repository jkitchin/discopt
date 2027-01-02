"""Curvature and solves where the argument of a function may leave the function's domain.

``asin``, ``acos``, ``atanh`` and ``acosh`` were given a curvature by the sign of their argument
alone. A model that is convex by such a term is solved once, from the middle of its box:
``min asin(x)`` over ``2 <= x <= 3`` came back as ``feasible`` with the objective NaN, and the
Rust solver, which says that there is no point, was not asked.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.convexity import Curvature, classify_expr

INSIDE = [
    (dm.asin, 0.25, 1.0, Curvature.CONVEX),
    (dm.asin, -1.0, 0.0, Curvature.CONCAVE),
    (dm.acos, 0.0, 1.0, Curvature.CONCAVE),
    (dm.atanh, 0.0, 0.5, Curvature.CONVEX),
    (dm.acosh, 1.0, 9.0, Curvature.CONCAVE),
]
PAST_AN_END = [
    (dm.asin, np.arcsin, 2.0, 3.0),
    (dm.asin, np.arcsin, 0.5, 1.5),
    (dm.acos, np.arccos, 2.0, 3.0),
    (dm.acos, np.arccos, -3.0, -0.5),
    (dm.atanh, np.arctanh, 2.0, 3.0),
    (dm.acosh, np.arccosh, 0.2, 0.8),
    (dm.acosh, np.arccosh, 0.5, 9.0),
    (lambda x: dm.asin(2 * x - 1), lambda v: np.arcsin(2 * v - 1), 0.5, 1.5),
]


def _model(f, lb, ub):
    m = dm.Model("domain")
    return m, f(m.continuous("x", lb=lb, ub=ub))


@pytest.mark.unit
@pytest.mark.parametrize("f, lb, ub, curvature", INSIDE)
def test_a_box_in_the_domain_has_the_curvature(f, lb, ub, curvature):
    m, expr = _model(f, lb, ub)
    assert classify_expr(expr, m) == curvature


@pytest.mark.unit
@pytest.mark.parametrize("f, _, lb, ub", PAST_AN_END)
def test_a_box_past_the_domain_has_none(f, _, lb, ub):
    """As ``log`` and ``sqrt`` have it."""
    m, expr = _model(f, lb, ub)
    assert classify_expr(expr, m) == Curvature.UNKNOWN


@pytest.mark.parametrize("sense", [1, -1])
@pytest.mark.parametrize("f, of, lb, ub", PAST_AN_END)
def test_the_solve_knows_where_the_function_ends(f, of, lb, ub, sense):
    m, expr = _model(f, lb, ub)
    m.minimize(expr) if sense > 0 else m.maximize(expr)
    r = m.solve(time_limit=20)
    with np.errstate(invalid="ignore"):
        values = of(np.linspace(lb, ub, 1701))  # with the ends of the domains among them
    values = sense * values[np.isfinite(values)]
    if values.size:
        assert r.status == "optimal"
        assert sense * r.objective == pytest.approx(values.min(), abs=1e-5)
    else:
        assert r.status == "infeasible", (r.status, r.objective)
