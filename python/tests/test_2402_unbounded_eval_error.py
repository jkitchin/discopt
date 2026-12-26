"""#2402: the #1551 guard must fail closed on an unbounded enclosure.

``_objective_evaluation_error`` measures the objective's float64 evaluation error
at the incumbent as the width of an outward-rounded interval enclosure. When that
enclosure was unbounded it returned ``None`` ("not applicable"), and
``_withhold_unresolved_objective_certificate`` kept the certificate. An unbounded
enclosure at a point means an atom's argument could not be shown to lie in its
domain there, so the objective is not resolved to any tolerance: the guard now
withdraws the certificate. An unbounded enclosure that comes from an atom the
evaluator has NO RULE for (an opaque ``dm.custom`` callable, a variable exponent)
says nothing about the point and still keeps the certificate, as before. The
only such atoms reachable from the modeling API are ``dm.custom`` callables
(arbitrary user code, which no interval evaluator can enclose rigorously) and a
variable exponent over a base that may be ``<= 0``; ``b**y`` with ``b > 0`` now
has a rule in the guard's measurement.

Measured on ``main`` at 595e5fc (the issue's first reproducer): ``optimal``,
``gap_certified=True``, ``bound = -15.75`` while the feasible point
``(2.75, 1.0)`` has exact objective ``-16.1875``. The incumbent's ``y`` is
``1.0000000000004823``, past its upper bound, so ``xlogx(1 - y)`` has a negative
argument and its enclosure is ``[-inf, inf]``.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.modeling.core import SolveResult
from discopt.solver import (
    _objective_evaluation_error,
    _withhold_unresolved_objective_certificate,
)

A = float(2**54)
#: Exact objective of the first reproducer at the feasible point (2.75, 1.0).
EXACT_AT_FEASIBLE = 2.75**2 - 5 * 2.75 + 0.0 - 10.0  # -16.1875, exact in binary


def _xlogx_model() -> dm.Model:
    m = dm.Model("cancel_1551_fail_open")
    x = m.continuous("x", lb=2.75, ub=3.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.subject_to(y >= 1.0)
    m.minimize(((A + x**2) - A) - 5.0 * x + dm.xlogx(1.0 - y) - 10.0 * y)
    return m


def _certified(obj: float, bound: float, x: dict) -> SolveResult:
    return SolveResult(
        status="optimal", objective=obj, bound=bound, gap=0.0, x=x, gap_certified=True
    )


def test_issue_reproducer_publishes_no_false_certificate():
    """The issue's first reproducer, end to end."""
    r = _xlogx_model().solve(time_limit=10.0)
    assert r.x is not None
    # The certified bound -15.75 sat 0.4375 above a feasible point.
    assert not (r.gap_certified and r.bound is not None and r.bound > EXACT_AT_FEASIBLE)
    stats = r.solver_stats or {}
    if r.gap_certified:
        # A certificate may survive only on a finite, measured error.
        assert math.isfinite(stats["certificate/objective_eval_error"])
    assert "certificate/objective_eval_error_skipped" not in stats


def test_point_past_a_domain_edge_is_measured_unbounded():
    m = _xlogx_model()
    err, reason = _objective_evaluation_error(
        m, {"x": np.array(2.75), "y": np.array(1.0000000000004823)}
    )
    assert err == math.inf and "unbounded" in reason


def test_unbounded_enclosure_withdraws_the_certificate():
    m = _xlogx_model()
    r = _certified(-15.75, -15.75, {"x": np.array(2.75), "y": np.array(1.0000000000004823)})
    r.root_bound, r.root_gap = -15.75, 0.0
    _withhold_unresolved_objective_certificate(r, m, 1e-4, 1e-6)
    assert not r.gap_certified and r.status == "feasible"
    assert r.bound is None and not r.bound_valid
    assert r.root_bound is None and r.root_gap is None
    stats = r.solver_stats
    assert stats["certificate/objective_unresolved"] == 1.0
    assert stats["certificate/objective_eval_error"] == math.inf
    assert "unbounded" in stats["certificate/objective_eval_error_unbounded"]
    assert "certificate/objective_eval_error_skipped" not in stats


def test_cancellation_inside_a_log_argument_withdraws():
    """The issue's second reproducer: cancellation alone (no out-of-bounds point)
    leaves the sign of ``log``'s argument undecided at a feasible point."""
    m = dm.Model("cancel_ratlog")
    x = m.continuous("x", lb=2.75, ub=3.0)
    y = m.continuous("y", lb=2.75, ub=3.0)
    q = 1 + x
    m.minimize(-dm.log(1 + ((A + x * y) / q - A / q)) - x - y)
    pt = {"x": np.array(3.0), "y": np.array(3.0)}
    err, _ = _objective_evaluation_error(m, pt)
    assert err == math.inf
    r = _certified(-7.09861228867, -7.09861228867, pt)
    _withhold_unresolved_objective_certificate(r, m, 1e-4, 1e-6)
    assert not r.gap_certified and r.bound is None


def test_cancellation_reproducer_publishes_no_false_certificate():
    """The issue's second reproducer, end to end. It certifies only once exact
    rational simplification proves the log term convex (#2390, merged): on that
    base without this fix it returned ``optimal``, ``bound = -7.0986`` while the
    feasible point ``(3, 3)`` has exact objective ``-6 - log(13/4) = -7.1787``."""
    m = dm.Model("cancel_ratlog")
    x = m.continuous("x", lb=2.75, ub=3.0)
    y = m.continuous("y", lb=2.75, ub=3.0)
    q = 1 + x
    m.minimize(-dm.log(1 + ((A + x * y) / q - A / q)) - x - y)
    r = m.solve(time_limit=10.0)
    exact_at_feasible = -6.0 - math.log(13.0 / 4.0)
    assert not (r.gap_certified and r.bound is not None and r.bound > exact_at_feasible)
    assert "certificate/objective_eval_error_skipped" not in (r.solver_stats or {})


def test_non_finite_point_value_withdraws():
    """A non-finite coordinate is a point the error cannot be bounded at, not a
    model the check does not apply to."""
    m = _xlogx_model()
    pt = {"x": np.array(np.nan), "y": np.array(1.0)}
    err, reason = _objective_evaluation_error(m, pt)
    assert err == math.inf and "not finite" in reason
    r = _certified(-15.75, -15.75, pt)
    _withhold_unresolved_objective_certificate(r, m, 1e-4, 1e-6)
    assert not r.gap_certified and r.bound is None


def test_wrong_shape_is_still_not_applicable():
    m = _xlogx_model()
    err, reason = _objective_evaluation_error(m, {"x": np.zeros(2), "y": np.array(1.0)})
    assert err is None and "'x'" in reason


def test_closed_domain_edge_keeps_its_certificate():
    """Positive control: ``xlogx`` AT its closed edge 0 is enclosed finitely, so a
    well-scaled model whose incumbent sits exactly on the edge stays certified."""
    m = dm.Model("edge")
    x = m.continuous("x", lb=2.75, ub=3.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.minimize(x**2 - 5.0 * x + dm.xlogx(1.0 - y) - 10.0 * y)
    pt = {"x": np.array(2.75), "y": np.array(1.0)}
    err, reason = _objective_evaluation_error(m, pt)
    assert reason == "" and err is not None and err < 1e-12
    r = _certified(EXACT_AT_FEASIBLE, EXACT_AT_FEASIBLE, pt)
    _withhold_unresolved_objective_certificate(r, m, 1e-4, 1e-6)
    assert r.gap_certified and r.bound == EXACT_AT_FEASIBLE


def test_no_rule_atom_is_not_applicable_and_keeps_the_certificate():
    """An atom the evaluator has no rule for says nothing about the point: the
    check does not apply, and says so (the #1551 behaviour, kept)."""
    pytest.importorskip("jax")  # dm.custom
    m = dm.Model("customcall")
    x = m.continuous("x", lb=-2.0, ub=3.0)
    m.minimize(dm.custom(lambda v: v * v, name="sq")(x))
    pt = {"x": np.array(0.0)}
    err, reason = _objective_evaluation_error(m, pt)
    assert err is None and "no rule" in reason
    r = _certified(0.0, 0.0, pt)
    _withhold_unresolved_objective_certificate(r, m, 1e-4, 1e-6)
    assert r.gap_certified and r.bound == 0.0
    assert "no rule" in r.solver_stats["certificate/objective_eval_error_skipped"]


def test_variable_exponent_is_measured():
    """``b**y`` has a rule in the guard's measurement (``exp(y log b)``, b > 0),
    so ``log10(10**y)`` is measured, not skipped."""
    m = dm.Model("pow")
    y = m.continuous("y", lb=-8.0, ub=-1.0)
    m.minimize(dm.log10(10.0**y))
    err, reason = _objective_evaluation_error(m, {"y": np.array(-4.0)})
    assert reason == "" and err is not None and err < 1e-12


def test_variable_exponent_with_a_base_not_positive_has_no_rule():
    m = dm.Model("pow0")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    y = m.continuous("y", lb=1.0, ub=3.0)
    m.minimize(x**y)
    err, reason = _objective_evaluation_error(m, {"x": np.array(-1.0), "y": np.array(2.0)})
    assert err is None and "base not > 0" in reason


def test_variable_exponent_enclosure_contains_the_exact_power():
    """Sampled against a 60-digit ``decimal`` reference (the full sweep,
    20000 checks, is in the PR; this is its fast slice)."""
    from decimal import Decimal, localcontext

    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval_traced

    rng = np.random.default_rng(2402)
    m = dm.Model("t")
    b = m.continuous("b", lb=1e-300, ub=1e300)
    e = m.continuous("e", lb=-1e6, ub=1e6)
    checks = 0
    with localcontext() as ctx:
        ctx.prec = 60
        for t in range(200):
            bl = float(10 ** rng.uniform(-30, 30))
            bh = bl if t % 2 else bl * float(10 ** rng.uniform(0, 3))
            el = float(rng.uniform(-8, 8))
            eh = el if t % 2 else el + float(rng.uniform(0, 4))
            box = {b: Interval(np.array(bl), np.array(bh)), e: Interval(np.array(el), np.array(eh))}
            enc, no_rule, domain = evaluate_interval_traced(b**e, m, box)
            assert no_rule == [] and domain == []
            for _ in range(3):
                bv = bl if bl == bh else float(rng.uniform(bl, bh))
                ev = el if el == eh else float(rng.uniform(el, eh))
                exact = Decimal(bv) ** Decimal(ev)
                assert Decimal(float(enc.lo)) <= exact <= Decimal(float(enc.hi))
                checks += 1
    assert checks == 600


def test_solve_path_variable_exponent_flag(monkeypatch):
    """Default ON (graduated); ``DISCOPT_INTERVAL_VARIABLE_EXPONENT=0`` restores
    ``[-inf, inf]`` on the solve path, but not in the guard's measurement."""
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval

    m = dm.Model("t")
    y = m.continuous("y", lb=-8.0, ub=-1.0)
    m.minimize(dm.log10(10.0**y))
    box = {y: Interval.point(np.array(-4.0))}
    monkeypatch.delenv("DISCOPT_INTERVAL_VARIABLE_EXPONENT", raising=False)
    assert np.isfinite(float(evaluate_interval(10.0**y, m, box).hi))
    monkeypatch.setenv("DISCOPT_INTERVAL_VARIABLE_EXPONENT", "0")
    assert not np.isfinite(float(evaluate_interval(10.0**y, m, box).hi))
    err, reason = _objective_evaluation_error(m, {"y": np.array(-4.0)})
    assert reason == "" and err is not None and err < 1e-12


def test_trace_separates_no_rule_from_domain():
    pytest.importorskip("jax")  # dm.custom
    from discopt._relax.convexity.interval import Interval
    from discopt._relax.convexity.interval_eval import evaluate_interval_traced

    m = dm.Model("t")
    y = m.continuous("y", lb=-8.0, ub=-1.0)
    box = {y: Interval.point(np.array(-4.0))}
    enc, no_rule, domain = evaluate_interval_traced(dm.log(y), m, box)  # log(-4)
    assert not np.isfinite(float(enc.lo)) and no_rule == [] and domain == ["FunctionCall 'log'"]
    sq = dm.custom(lambda v: v * v, name="sq")(y)
    enc, no_rule, domain = evaluate_interval_traced(sq, m, box)
    assert not np.isfinite(float(enc.lo)) and no_rule == ["CustomCall"] and domain == []
    # log of an operand a no-rule atom left unbounded: log is not blamed.
    enc, no_rule, domain = evaluate_interval_traced(dm.log(sq), m, box)
    assert no_rule == ["CustomCall"] and domain == []


def _custom_plus(extra):
    m = dm.Model("mixed")
    x = m.continuous("x", lb=-2.0, ub=3.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.minimize(dm.custom(lambda v: v * v, name="sq")(x) + extra(y))
    return m


def test_domain_failure_beside_a_no_rule_atom_withdraws():
    """Review on #2404: a no-rule atom elsewhere in the objective no longer hides
    an argument outside its domain. ``xlogx(1 - y)`` at ``y`` past its bound is
    undefined whatever the ``custom`` term is."""
    pytest.importorskip("jax")  # dm.custom
    m = _custom_plus(lambda y: dm.xlogx(1.0 - y))
    pt = {"x": np.array(0.0), "y": np.array(1.0000000000004823)}
    err, reason = _objective_evaluation_error(m, pt)
    assert err == math.inf and "unbounded" in reason
    r = _certified(0.0, 0.0, pt)
    _withhold_unresolved_objective_certificate(r, m, 1e-4, 1e-6)
    assert not r.gap_certified and r.bound is None


def test_no_rule_atom_with_everything_else_in_domain_keeps_the_certificate():
    pytest.importorskip("jax")  # dm.custom
    m = _custom_plus(lambda y: dm.xlogx(1.0 - y))
    pt = {"x": np.array(0.0), "y": np.array(1.0)}  # xlogx at its closed edge 0
    err, reason = _objective_evaluation_error(m, pt)
    assert err is None and "no rule" in reason


def test_operand_unbounded_by_a_no_rule_atom_is_not_a_domain_failure():
    pytest.importorskip("jax")  # dm.custom
    m = dm.Model("logcustom")
    x = m.continuous("x", lb=1.0, ub=3.0)
    m.minimize(dm.log(dm.custom(lambda v: v * v, name="sq")(x)))
    err, reason = _objective_evaluation_error(m, {"x": np.array(2.0)})
    assert err is None and "no rule" in reason


def test_an_argument_on_the_edge_keeps_the_error_of_its_rounding():
    """An argument is held to the domain only where its exact value lies in it, and the
    rounding inside the domain still counts."""
    m = dm.Model("edge")
    x = m.continuous("x", lb=0.0, ub=4.0)
    big = m.continuous("big", lb=0.0, ub=1e17)

    def error(objective, **at):
        m.minimize(objective)
        point = {"x": np.array(at.get("x", 0.0)), "big": np.array(at.get("big", 0.0))}
        return _objective_evaluation_error(m, point)

    err, reason = error(dm.sqrt((x - 1) + 1))
    assert reason == "" and 0.0 < err < 1e-7
    # The argument is exactly 0, and its float value can be off by 8.
    err, _ = error(dm.sqrt((A + x) - A), x=0.0)
    assert 1.0 < err < math.inf
    # Exactly -2**-55: past the edge by less than the rounding of the argument.
    err, reason = error(dm.sqrt((x + 0.1) - (0.1 + 2.0**-55 + big)), x=0.0, big=2.0**-55)
    assert err == math.inf and "unbounded" in reason
    # On an edge without a value there is nothing to hold.
    err, _ = error(dm.log((x - 1) + 1))
    assert err == math.inf


@pytest.mark.parametrize("p", [1.1, 1.5, 3, 7])
def test_a_p_norm_at_a_point_is_enclosed_by_its_rounding(p):
    """It was enclosed by ``[||x||_inf, ||x||_1]``, an error of 2 at ``(-2, -1, -1)``, and
    a certified maximum of ``norm(x, 3)`` was withdrawn."""
    from fractions import Fraction

    m = dm.Model("norm")
    x = m.continuous("x", shape=(3,), lb=-4.0, ub=4.0)
    m.maximize(dm.norm(x, p))
    err, reason = _objective_evaluation_error(m, {"x": np.array([-2.0, -1.0, 0.0])})
    assert reason == "" and err < 1e-13
    if p == 3:
        from discopt._relax.convexity.interval import Interval
        from discopt._relax.convexity.interval_eval import evaluate_interval

        lo, hi = np.array([-2.0, 0.5, -1.0]), np.array([1.0, 1.0, 3.0])
        enc = evaluate_interval(dm.norm(x, 3), m, {x: Interval(lo, hi)})
        # The ends of |x| are (0, 0.5, 0) and (2, 1, 3).
        assert Fraction(float(enc.lo)) ** 3 <= Fraction(1, 8)
        assert 36 <= Fraction(float(enc.hi)) ** 3 < Fraction(36) + Fraction(1, 10**12)
