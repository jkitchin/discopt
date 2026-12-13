"""Regression tests for #2550.

``solver="mip-nlp"`` on an integer-free convex model runs ONE local NLP. Since
#1501 that solve was certified when it exited ``OPTIMAL`` on a smooth convex
model, with ``bound = objective``. The NLP's stopping test runs on its own scaled
problem, so on a flat convex objective it stops on a small gradient far from the
minimizer: ``min -log(x+1) + 1e-9 x`` on ``x >= 0`` was certified ``optimal`` at
``-18.512`` against a true minimum of ``-19.723`` (closed form, at
``x = 1e9 - 1``), on every OA method.

The certificate now rests on the default route's unscaled KKT check and its
rigorous tangent bound, the same gate the single-NLP path applies since
#849/#1596.
"""

from __future__ import annotations

import math
import warnings

import discopt.modeling as dm
import pytest
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.smoke


def _flat(coef):
    def build():
        m = dm.Model("flat")
        x = m.continuous("x", lb=0)  # no upper bound declared
        m.minimize(-dm.log(x + 1) + coef * x)
        # Convex; the only stationary point is x = 1/coef - 1.
        return m, math.log(coef) + 1 - coef, [1 / coef - 1]

    build.__name__ = f"flat_{coef:g}"
    return build


def _row_bounded():
    m = dm.Model("rowbox")
    x = m.continuous("x", lb=0)
    y = m.continuous("y", lb=0)
    m.subject_to(x <= 1e12)
    m.minimize(-dm.log(x + 1) + y)
    return m, -math.log(1e12 + 1), [1e12, 0.0]


def _flat_max():
    m = dm.Model("flatmax")
    x = m.continuous("x", lb=0)
    y = m.continuous("y", lb=0)
    m.maximize(dm.log(x + 1) - 1e-9 * x - y)
    return m, -(math.log(1e-9) + 1 - 1e-9), [1e9 - 1, 0.0]


_METHODS = [
    ("oa", "default"),
    ("ecp", "default"),
    ("goa", "default"),
    ("lp_nlp_bb", "default"),
    ("oa", "shot"),
]


def _solve(m, method, profile):
    opts = {"mip_nlp_profile": profile} if profile == "shot" else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.solve(time_limit=30, solver="mip-nlp", mip_nlp_method=method, mip_nlp_options=opts)


@pytest.mark.parametrize("method, profile", _METHODS)
@pytest.mark.parametrize(
    "build",
    [_flat(1e-9), _flat(1e-12), _row_bounded, _flat_max],
    ids=lambda f: f.__name__,
)
def test_flat_convex_nlp_bound_never_crosses_the_optimum(build, method, profile):
    m, true_opt, x_star = build()
    # The oracle point is feasible and attains the closed-form value.
    v = verify_point(build()[0], x_star, with_objective=True)
    assert v.ok and v.objective == pytest.approx(true_opt, rel=1e-9), v

    r = _solve(m, method, profile)
    info = (r.status, r.objective, r.bound, r.gap_certified)
    maximize = m._objective.sense.value == "maximize"
    sign = -1.0 if maximize else 1.0
    assert r.status != "infeasible", info
    if r.bound is not None:
        # The dual bound never crosses a feasible point's value.
        assert sign * r.bound <= sign * true_opt + 1e-6, info
    if r.gap_certified or r.status == "optimal":
        assert r.objective == pytest.approx(true_opt, abs=1e-4), info
        assert sign * r.bound <= sign * r.objective, info


def test_converged_convex_nlp_still_certified():
    """The gate only refuses what its bound cannot close: a well-converged smooth
    convex NLP keeps its certificate, with a bound at or below the objective."""
    m = dm.Model("ok")
    x = m.continuous("x", lb=-5, ub=5)
    y = m.continuous("y", lb=-5, ub=5)
    m.subject_to(x + y >= 1)
    m.minimize((x - 2) ** 2 + (y + 1) ** 2 + dm.exp(0.1 * x))
    r = _solve(m, "oa", "default")
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    assert r.bound <= r.objective
    assert r.gap is not None and r.gap <= 1e-4
