"""Tests for convexity detection (Phase E1)."""

import discopt.modeling as dm
import pytest
from discopt._relax.convexity import (
    Curvature,
    classify_constraint,
    classify_expr,
    classify_model,
)
from discopt.modeling.core import Constant, Model
from test_minlptests import MINLPTESTS_CVX_BY_ID


class TestLeafExpressions:
    """Leaf nodes are always AFFINE."""

    def test_constant(self):
        assert classify_expr(Constant(5.0)) == Curvature.AFFINE

    def test_variable(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        assert classify_expr(x, m) == Curvature.AFFINE

    def test_parameter(self):
        m = Model("test")
        p = dm.Parameter("p", 3.0, m)
        assert classify_expr(p, m) == Curvature.AFFINE

    def test_index_expression(self):
        m = Model("test")
        x = m.continuous("x", shape=(3,), lb=0, ub=10)
        assert classify_expr(x[0], m) == Curvature.AFFINE


class TestLinearExpressions:
    """Linear expressions are AFFINE."""

    def test_sum(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=0, ub=10)
        assert classify_expr(x + y, m) == Curvature.AFFINE

    def test_difference(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=0, ub=10)
        assert classify_expr(x - y, m) == Curvature.AFFINE

    def test_scalar_multiply(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        assert classify_expr(3.0 * x, m) == Curvature.AFFINE

    def test_negation(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        assert classify_expr(-x, m) == Curvature.AFFINE

    def test_div_by_constant(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        assert classify_expr(x / 2.0, m) == Curvature.AFFINE

    def test_linear_combination(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=0, ub=10)
        expr = 2.0 * x + 3.0 * y - 1.0
        assert classify_expr(expr, m) == Curvature.AFFINE


class TestConvexExpressions:
    """Known convex expressions."""

    def test_x_squared(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(x**2, m) == Curvature.CONVEX

    def test_exp(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(dm.exp(x), m) == Curvature.CONVEX

    def test_exp_of_affine(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(dm.exp(2.0 * x + 1.0), m) == Curvature.CONVEX

    def test_exp_affine_times_reciprocal_power(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=1, ub=10)
        expr = dm.exp(2.0 * x) * (y ** (-4.0))
        assert classify_expr(expr, m) == Curvature.CONVEX

    def test_exp_affine_times_positive_power_not_classified_convex(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=1, ub=10)
        expr = dm.exp(2.0 * x) * (y**2.0)
        assert classify_expr(expr, m) != Curvature.CONVEX

    def test_exp_affine_times_power_without_positive_base_not_classified_convex(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-1, ub=10)
        expr = dm.exp(2.0 * x) * (y ** (-4.0))
        assert classify_expr(expr, m) != Curvature.CONVEX

    def test_exp_affine_times_nonaffine_reciprocal_not_classified_convex(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-2, ub=2)
        expr = dm.exp(2.0 * x) * ((y**2 + 1.0) ** (-1.0))
        assert classify_expr(expr, m) != Curvature.CONVEX

    def test_exp_of_convex(self):
        """exp(convex) = convex because exp is convex & nondecreasing."""
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(dm.exp(x**2), m) == Curvature.CONVEX

    def test_sum_of_convex(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-5, ub=5)
        expr = x**2 + y**2
        assert classify_expr(expr, m) == Curvature.CONVEX

    def test_positive_scale_of_convex(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(3.0 * (x**2), m) == Curvature.CONVEX

    def test_abs_of_affine(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(dm.abs(x), m) == Curvature.CONVEX

    def test_cosh_of_affine(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        from discopt.modeling.core import FunctionCall

        assert classify_expr(FunctionCall("cosh", x), m) == Curvature.CONVEX

    def test_even_power(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(x**4, m) == Curvature.CONVEX

    def test_odd_power_nonneg(self):
        """x^3 on [0, inf) is convex."""
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        assert classify_expr(x**3, m) == Curvature.CONVEX

    def test_fractional_power_gt1_nonneg(self):
        """x^1.5 on [0, inf) is convex."""
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        assert classify_expr(x**1.5, m) == Curvature.CONVEX

    def test_convex_plus_affine(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        expr = x**2 + 3.0 * x + 1.0
        assert classify_expr(expr, m) == Curvature.CONVEX


class TestConcaveExpressions:
    """Known concave expressions."""

    def test_log(self):
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        assert classify_expr(dm.log(x), m) == Curvature.CONCAVE

    def test_log_of_affine(self):
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        assert classify_expr(dm.log(2.0 * x + 1.0), m) == Curvature.CONCAVE

    def test_sqrt(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        assert classify_expr(dm.sqrt(x), m) == Curvature.CONCAVE

    def test_negative_convex_is_concave(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(-1.0 * (x**2), m) == Curvature.CONCAVE

    def test_neg_of_convex(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(-(x**2), m) == Curvature.CONCAVE

    def test_sum_of_concave(self):
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        assert classify_expr(dm.log(x) + dm.log(y), m) == Curvature.CONCAVE

    def test_fractional_power_01(self):
        """x^0.5 on [0, inf) is concave."""
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        assert classify_expr(x**0.5, m) == Curvature.CONCAVE

    def test_concave_plus_affine(self):
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        expr = dm.log(x) + 3.0 * x - 2.0
        assert classify_expr(expr, m) == Curvature.CONCAVE


class TestUnknownExpressions:
    """Non-convex/non-concave expressions."""

    def test_bilinear(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=0, ub=10)
        assert classify_expr(x * y, m) == Curvature.UNKNOWN

    def test_sin(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(dm.sin(x), m) == Curvature.UNKNOWN

    def test_cos(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(dm.cos(x), m) == Curvature.UNKNOWN

    def test_convex_minus_convex(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-5, ub=5)
        assert classify_expr(x**2 - y**2, m) == Curvature.UNKNOWN

    def test_exp_of_concave(self):
        """exp(concave) is neither convex nor concave."""
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        assert classify_expr(dm.exp(dm.log(x)), m) == Curvature.UNKNOWN

    def test_log_of_convex(self):
        """log(convex) is neither convex nor concave."""
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        assert classify_expr(dm.log(1 + x**2), m) == Curvature.UNKNOWN

    def test_log_of_exponential(self):
        """log(exp(x)) is x."""
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        assert classify_expr(dm.log(dm.exp(x)), m) == Curvature.CONVEX

    def test_odd_power_mixed_sign(self):
        """x^3 on [-5, 5] is neither convex nor concave."""
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(x**3, m) == Curvature.UNKNOWN

    def test_x_div_y(self):
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=1, ub=10)
        assert classify_expr(x / y, m) == Curvature.UNKNOWN

    @pytest.mark.parametrize(
        "expr_fn",
        [
            pytest.param(
                lambda m: (lambda x: x * (x - 1.0))(m.continuous("x", lb=0.0, ub=2.0)),
                id="product-affine-self-shift",
            ),
            pytest.param(
                lambda m: (lambda x: (x**2 - 1.0) ** 2)(m.continuous("x", lb=-2.0, ub=2.0)),
                id="quartic-double-well",
            ),
            pytest.param(
                lambda m: (lambda x: (x - 1.0) ** 3)(m.continuous("x", lb=0.0, ub=2.0)),
                id="shifted-cubic-inflection",
            ),
            pytest.param(
                lambda m: dm.sigmoid(m.continuous("x", lb=-3.0, ub=3.0)),
                id="sigmoid-mixed-curvature",
            ),
            pytest.param(
                lambda m: (
                    (m.continuous("x", lb=-2.0, ub=2.0) ** 2) / m.continuous("y", lb=0.0, ub=2.0)
                ),
                id="quadratic-over-zero-crossing-denominator",
            ),
            pytest.param(
                lambda m: (lambda x, y: y * dm.exp(x / y))(
                    m.continuous("x", lb=-2.0, ub=2.0),
                    m.continuous("y", lb=0.0, ub=2.0),
                ),
                id="exp-perspective-zero-crossing-denominator",
            ),
            pytest.param(
                lambda m: m.continuous("x", lb=-2.0, ub=-0.5) ** -3,
                id="negative-base-negative-odd-power",
            ),
            pytest.param(
                lambda m: dm.log(m.continuous("x", lb=-1.0, ub=2.0)),
                id="log-zero-crossing-domain",
            ),
            pytest.param(
                lambda m: dm.sqrt(m.continuous("x", lb=-1.0, ub=2.0)),
                id="sqrt-negative-crossing-domain",
            ),
        ],
    )
    def test_false_positive_regressions_stay_unknown(self, expr_fn):
        """Classifier hardening lives here, even when MIP-NLP consumes it."""
        m = Model("test")
        assert classify_expr(expr_fn(m), m) == Curvature.UNKNOWN


class TestConstraintConvexity:
    """Constraint-level convexity checks."""

    def test_convex_leq(self):
        """x^2 <= 10 is convex."""
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        c = x**2 <= 10
        assert classify_constraint(c, m) is True

    def test_concave_geq(self):
        """log(x) >= 0 is convex (concave body, >= sense)."""
        m = Model("test")
        x = m.continuous("x", lb=0.1, ub=10)
        c = dm.log(x) >= 0
        assert classify_constraint(c, m) is True

    def test_affine_eq(self):
        """2x + 3y == 10 is convex."""
        m = Model("test")
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=0, ub=10)
        c = 2 * x + 3 * y == 10
        assert classify_constraint(c, m) is True

    def test_nonconvex_leq(self):
        """sin(x) <= 0 is not convex."""
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        c = dm.sin(x) <= 0
        assert classify_constraint(c, m) is False

    def test_convex_geq_is_nonconvex(self):
        """x^2 >= 1 is non-convex (convex body, >= sense)."""
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        c = x**2 >= 1
        assert classify_constraint(c, m) is False

    def test_nonlinear_eq(self):
        """x^2 == 1 is non-convex."""
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        c = x**2 == 1
        assert classify_constraint(c, m) is False


class TestModelConvexity:
    """Model-level convexity detection."""

    def test_convex_qp(self):
        """min x^2 + y^2 s.t. x + y <= 10."""
        m = Model("convex_qp")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-5, ub=5)
        m.minimize(x**2 + y**2)
        m.subject_to(x + y <= 10)
        is_cvx, mask = classify_model(m)
        assert is_cvx is True
        assert all(mask)

    def test_convex_with_log_objective(self):
        """max log(x) + log(y) s.t. x + y <= 10."""
        m = Model("convex_log")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        m.maximize(dm.log(x) + dm.log(y))
        m.subject_to(x + y <= 10)
        is_cvx, mask = classify_model(m)
        assert is_cvx is True

    def test_nonconvex_bilinear(self):
        """min x*y is nonconvex."""
        m = Model("bilinear")
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=0, ub=10)
        m.minimize(x * y)
        is_cvx, mask = classify_model(m)
        assert is_cvx is False

    def test_mixed_convex_constraints(self):
        """Some constraints convex, some not."""
        m = Model("mixed")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        m.minimize(x + y)
        m.subject_to(x + y <= 10)  # convex
        m.subject_to(x * y <= 5)  # non-convex
        m.subject_to(dm.log(x) >= 0.1)  # convex (concave >= rhs)
        is_cvx, mask = classify_model(m)
        assert is_cvx is False
        assert mask == [True, False, True]

    def test_lp_is_convex(self):
        """Linear programs are convex."""
        m = Model("lp")
        x = m.continuous("x", lb=0, ub=10)
        y = m.continuous("y", lb=0, ub=10)
        m.minimize(x + 2 * y)
        m.subject_to(x + y <= 10)
        m.subject_to(x - y >= -5)
        is_cvx, mask = classify_model(m)
        assert is_cvx is True
        assert all(mask)

    def test_no_objective(self):
        """Feasibility problem with convex constraints."""
        m = Model("feasibility")
        x = m.continuous("x", lb=-5, ub=5)
        m.subject_to(x**2 <= 25)
        is_cvx, mask = classify_model(m)
        assert is_cvx is True

    def test_maximize_convex_is_nonconvex(self):
        """max x^2 is nonconvex (maximizing a convex function)."""
        m = Model("max_convex")
        x = m.continuous("x", lb=-5, ub=5)
        m.maximize(x**2)
        is_cvx, _mask = classify_model(m)
        assert is_cvx is False


class TestCaching:
    """Verify that caching works correctly."""

    def test_shared_subexpression(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        # x^2 appears twice in x^2 + x^2
        sq = x**2
        expr = sq + sq
        cache: dict = {}
        result = classify_expr(expr, m, cache)
        assert result == Curvature.CONVEX
        # x^2 should be cached
        assert id(sq) in cache


class TestSumOverExpression:
    """Test SumOverExpression handling."""

    def test_sum_of_convex_terms(self):
        m = Model("test")
        x = m.continuous("x", shape=(3,), lb=-5, ub=5)
        terms = [x[i] ** 2 for i in range(3)]
        from discopt.modeling.core import SumOverExpression

        expr = SumOverExpression(terms)
        assert classify_expr(expr, m) == Curvature.CONVEX

    def test_sum_of_mixed_terms(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=0.1, ub=10)
        from discopt.modeling.core import SumOverExpression

        expr = SumOverExpression([x**2, dm.log(y)])
        assert classify_expr(expr, m) == Curvature.UNKNOWN


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_x_power_1(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(x**1, m) == Curvature.AFFINE

    def test_x_power_0(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        assert classify_expr(x**0, m) == Curvature.AFFINE

    def test_negative_scale_flips(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        # -x^2 should be concave
        assert classify_expr(-1 * (x**2), m) == Curvature.CONCAVE

    def test_div_by_negative_constant(self):
        m = Model("test")
        x = m.continuous("x", lb=-5, ub=5)
        # x^2 / (-2) should be concave
        assert classify_expr((x**2) / (-2.0), m) == Curvature.CONCAVE


class TestSpecialConvexPatterns:
    """Regression tests for convex patterns beyond basic DCP composition.

    Mirrors the test class on bernalde's fork (branch
    ``fix/amp-false-infeasible-minlptests``) so the upstream detector is
    held to the same coverage bar as the AMP-branch pattern matcher.
    """

    def test_bilinear_upper_bound_is_not_treated_as_quadratic_over_linear(self):
        m = Model("bilinear_upper_bound")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        m.minimize(x + y)
        m.subject_to(x * y <= 5)

        is_convex, mask = classify_model(m)

        assert is_convex is False
        assert mask == [False]

    def test_psd_quadratic_form_with_cross_term_is_convex(self):
        instance = MINLPTESTS_CVX_BY_ID["nlp_cvx_108_010"]
        m = instance.build_fn()
        assert classify_constraint(m._constraints[0], m) is True

    def test_norm_constraint_is_convex(self):
        instance = MINLPTESTS_CVX_BY_ID["nlp_cvx_203_010"]
        m = instance.build_fn()
        assert classify_constraint(m._constraints[0], m) is True

    def test_quadratic_over_linear_is_convex(self):
        instance = MINLPTESTS_CVX_BY_ID["nlp_cvx_204_010"]
        m = instance.build_fn()
        assert classify_constraint(m._constraints[0], m) is True

    def test_exp_perspective_is_convex(self):
        instance = MINLPTESTS_CVX_BY_ID["nlp_cvx_205_010"]
        m = instance.build_fn()
        assert classify_constraint(m._constraints[0], m) is True
        assert classify_constraint(m._constraints[1], m) is True

    def test_weighted_geometric_mean_constraints_are_convex(self):
        instance = MINLPTESTS_CVX_BY_ID["nlp_cvx_206_010"]
        m = instance.build_fn()
        assert classify_constraint(m._constraints[0], m) is True
        assert classify_constraint(m._constraints[1], m) is True

    @pytest.mark.parametrize(
        "problem_id",
        [
            "nlp_cvx_108_010",
            "nlp_cvx_108_011",
            "nlp_cvx_108_012",
            "nlp_cvx_108_013",
            "nlp_cvx_203_010",
            "nlp_cvx_204_010",
            "nlp_cvx_205_010",
            "nlp_cvx_206_010",
        ],
    )
    def test_translated_convex_cases_are_classified_convex(self, problem_id):
        instance = MINLPTESTS_CVX_BY_ID[problem_id]
        m = instance.build_fn()
        is_convex, mask = classify_model(m)
        assert is_convex is True
        assert all(mask)


class TestSignomialMonomial:
    """Signomial-monomial sign-pattern recogniser (issue #40, Tier 1).

    A monomial ``c·∏ xᵢ^aᵢ`` on the positive orthant is classified by its
    exponent sign pattern (Boyd & Vandenberghe §3.1.5). These exercise the
    branches directly; the MINLPLib ``cvxnonsep_*`` instances are the
    integration coverage in ``test_convexity_minlplib_suspect.py``.
    """

    def test_all_negative_exponents_is_convex(self):
        # x^-0.5 * y^-0.3 on x,y>0 — all exponents <= 0 → convex.
        m = Model("t")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        assert classify_expr(x**-0.5 * y**-0.3, m) == Curvature.CONVEX

    def test_nonneg_exponents_sum_below_one_is_concave(self):
        # x^0.3 * y^0.4 (sum 0.7 <= 1) on x,y>=0 — generalized geo mean → concave.
        m = Model("t")
        x = m.continuous("x", lb=0.0, ub=10)
        y = m.continuous("y", lb=0.0, ub=10)
        assert classify_expr(x**0.3 * y**0.4, m) == Curvature.CONCAVE

    def test_geometric_mean_sum_one_is_concave(self):
        # x^0.5 * y^0.5 (sum == 1) — classic geometric mean → concave (regression).
        m = Model("t")
        x = m.continuous("x", lb=0.0, ub=10)
        y = m.continuous("y", lb=0.0, ub=10)
        assert classify_expr(x**0.5 * y**0.5, m) == Curvature.CONCAVE

    def test_mixed_one_large_rest_nonpos_is_convex(self):
        # x^2 * y^-1 = x^2 / y on x,y>0 — one exp >= 1, rest <= 0, sum 1 → convex.
        m = Model("t")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        assert classify_expr(x**2 * y**-1, m) == Curvature.CONVEX

    def test_negative_leading_constant_flips_curvature(self):
        # -(x^-0.5 * y^-0.3): convex monomial negated → concave.
        m = Model("t")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        assert classify_expr(-1.0 * (x**-0.5 * y**-0.3), m) == Curvature.CONCAVE

    def test_bilinear_stays_unknown(self):
        # x*y (exps 1,1; sum 2) is neither convex nor concave — soundness guard.
        m = Model("t")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        assert classify_expr(x * y, m) == Curvature.UNKNOWN

    def test_mixed_sign_nonconforming_stays_unknown(self):
        # x^0.5 * y^-0.3: not all one sign, no single exp >= 1 — UNKNOWN (sound).
        m = Model("t")
        x = m.continuous("x", lb=0.1, ub=10)
        y = m.continuous("y", lb=0.1, ub=10)
        assert classify_expr(x**0.5 * y**-0.3, m) == Curvature.UNKNOWN

    def test_convex_monomial_requires_strict_positivity(self):
        # All-negative exponents but a base may be zero (lb=0): NOT provably
        # convex (x^-0.5 blows up at 0), recogniser must abstain.
        m = Model("t")
        x = m.continuous("x", lb=0.0, ub=10)
        y = m.continuous("y", lb=0.0, ub=10)
        assert classify_expr(x**-0.5 * y**-0.3, m) != Curvature.CONVEX
