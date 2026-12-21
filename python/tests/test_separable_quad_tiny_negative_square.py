"""SeparableQuadraticUpperBoundRule: a square coefficient in ``[-1e-12, 0)``.

The rule accepts a row as convex when every square coefficient is ``>= -1e-12`` and
then dropped any ``|a| <= 1e-12`` as if it were zero. That is a relaxation only for
``a >= 0``. On ``-4e-13*x**2 + y <= 1`` over ``x in [-1e6, 2e6]`` the dropped term is
worth ``-1.6``: x's minimum contribution was read as 0, the rule implied ``y <= 1``
where ``y = 2.6`` is feasible, and a native-kernel solve seeded with the feasible
point at 1.41 certified 1.41 as the optimum (true optimum 2.58). Found through
``test_1537_sumover_convexity``'s sign-flipped witness once the #2421 probe hook
handed the kernel that seed.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt._relax import nonlinear_bound_tightening as nbt

pytestmark = pytest.mark.smoke


def _model():
    m = dm.Model("tiny_negative_square")
    x = m.continuous("x", lb=-1e6, ub=2e6)
    y = m.continuous("y", lb=-10, ub=10)
    z = m.continuous("z", lb=0, ub=10)
    m.subject_to(4e-13 * x**2 - z <= 1)
    m.subject_to(-4e-13 * x**2 + y <= 1)
    m.maximize(y - 1e-8 * x)
    return m


def test_min_of_a_tiny_concave_square_counts_the_square():
    assert nbt._min_univariate_quadratic(-4e-13, 0.0, -1e6, 2e6) == pytest.approx(-1.6)
    # a >= 0 tiny: dropping it is still the (valid) relaxation. Since #2740 the
    # minimum is widened downward by its own rounding error (an ulp or so here).
    low = nbt._min_univariate_quadratic(4e-13, 1.0, -1e6, 2e6)
    assert low <= -1e6
    assert low == pytest.approx(-1e6, rel=1e-14)


@pytest.mark.parametrize("b, lb, ub", [(0.0, 0.0, np.inf), (1.0, 0.0, np.inf), (0.0, -np.inf, 0.0)])
def test_min_of_a_tiny_concave_square_on_an_open_box_is_minus_infinity(b, lb, ub):
    # Before the guard: 0.0, 0.0 and nan (``0 * inf``), where the minimum is -inf.
    assert nbt._min_univariate_quadratic(-4e-13, b, lb, ub) == -np.inf


def test_tighten_with_a_tiny_concave_square_keeps_the_feasible_points():
    # -4e-13 x^2 + 0 x <= -1 holds at |x| >= ~1.58e6, so x = 2e6 must survive; the
    # dropped form read it as 0 <= -1 and declared the row infeasible.
    got = nbt._tighten_univariate_quadratic_interval(-4e-13, 0.0, -1.0, -1e6, 2e6)
    assert got == (-1e6, 2e6)
    # With b: b*x <= rhs + |a| * max(x^2): 1*x <= 0.5 + 1.6.
    lo, hi = nbt._tighten_univariate_quadratic_interval(-4e-13, 1.0, 0.5, -1e6, 2e6)
    assert lo == -1e6 and hi >= 2.1 - 1e-9


def test_rule_does_not_cut_the_feasible_y():
    lb = np.array([-1e6, -10.0, 0.0])
    ub = np.array([2e6, 10.0, 10.0])
    rule = nbt.SeparableQuadraticUpperBoundRule()
    lo, hi, _ = nbt.tighten_nonlinear_bounds(_model(), lb, ub, rules=(rule,))
    assert hi[1] >= 2.6, hi  # (x, y) = (2e6, 2.6) is feasible


def test_seeded_with_a_suboptimal_point_the_solve_certifies_the_optimum(monkeypatch):
    pt = np.array([-999999.9969103, 1.4, 6.57097028])  # feasible, objective 1.41

    def seed(model, lb, ub, sign, off, n_orig, *a, **k):
        ok, obj = S._native_kernel_verify_point(model, pt[:n_orig], source=k.get("source"))
        assert ok
        return sign * float(obj) - off, pt[:n_orig].copy()

    monkeypatch.setattr(S, "_native_kernel_seed", seed)
    monkeypatch.setenv("DISCOPT_KERNEL_PROBE_HOOK", "0")
    r = _model().solve(time_limit=30)
    assert r.objective == pytest.approx(2.58, abs=1e-4), (r.status, r.objective)
    assert r.bound >= 2.58 - 1e-4
