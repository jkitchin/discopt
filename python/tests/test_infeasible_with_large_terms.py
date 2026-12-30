"""``infeasible`` is a proof, also where every point of the model has terms of 1e11 and more.

HiGHS's MIP holds a row to an absolute 1e-6, which is less than the rounding of such a term:
it refuses every point it finds and answers ``kInfeasible``. The Rust engine's bound
propagation compared a slack of 1e21 with ``1e20``, its sign for "no bound".
"""

from fractions import Fraction

import discopt.modeling as dm
import pytest

OPEN = 1e20


def _build(rows, box, cost, integers):
    """``rows``: ``(factors, sense, right-hand side)``."""
    m = dm.Model("large")
    xs = [
        m.integer(f"x{j}", lb=int(lo), ub=int(hi))
        if j in integers
        else m.continuous(f"x{j}", lb=lo, ub=hi)
        for j, (lo, hi) in enumerate(box)
    ]
    for factors, sense, rhs in rows:
        body = sum(a * x for a, x in zip(factors, xs) if a)
        m.subject_to(body == rhs if sense == "==" else body <= rhs)
    m.minimize(sum(a * x for a, x in zip(cost, xs)))
    return m


def _holds(rows, box, point) -> bool:
    """Whether ``point`` is in the model, in exact arithmetic."""
    ok = all(Fraction(lo) <= v <= Fraction(hi) for v, (lo, hi) in zip(point, box))
    for factors, sense, rhs in rows:
        body = sum(Fraction(a) * v for a, v in zip(factors, point))
        ok &= body == Fraction(rhs) if sense == "==" else body <= Fraction(rhs)
    return ok


# A column fixed at 1e6 with a factor of 333333: the terms are large at every point.
FIXED = {
    "rows": [
        ([-6.666, -1234567.89, 3.0, 0.0], "<=", -1e6),
        ([3.0, -5.0, -0.7313176184212269, -333333.3333333333], "==", -4.867),
    ],
    "box": [(0, 1), (-1e6, OPEN), (-OPEN, 1e6), (1e6, 1e6)],
    "cost": [6.214, 2.4915583521812454, -6.364, -5.012],
}
# ``x5 = 6.4e10 z0``: large where ``z0 = 1``, and small at points with a fraction for ``z0``.
SWITCHED = {
    "rows": [
        ([-64315161031.19089, 0.0, 0.0, 0.0, 0.0, 1.0], "==", 0.1),
        ([-300.0, 0.0, 0.0, -1.0, 0.0, -0.001], "<=", -1.0),
        ([1.0, 0.0, -5.0, 1.0, 0.6035131801135591, -0.001], "<=", 8.505),
    ],
    "box": [(0, 1), (0, 1), (0, 2), (0.0, 0.5), (0.0, OPEN), (-OPEN, OPEN)],
    "cost": [-7.875, 4.379, 4.0, 1.23456789, -3.0, -3.0],
}


def _point_fixed():
    x3, x1 = Fraction(10**6), Fraction(1)
    (_, (row, _, rhs)) = FIXED["rows"]
    x2 = (Fraction(rhs) - Fraction(row[1]) * x1 - Fraction(row[3]) * x3) / Fraction(row[2])
    return [Fraction(0), x1, x2, x3]


def _point_switched():
    x5 = Fraction(0.1) + Fraction(64315161031.19089)
    return [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), x5]


@pytest.mark.requires_highs
@pytest.mark.parametrize("engine", ["highs", "auto"])
@pytest.mark.parametrize(
    "data, point, integers",
    [(FIXED, _point_fixed(), {0}), (SWITCHED, _point_switched(), {0, 1, 2})],
    ids=["fixed column", "switched column"],
)
def test_a_model_with_a_point_is_not_infeasible(monkeypatch, engine, data, point, integers):
    assert _holds(data["rows"], data["box"], point)
    monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    r = _build(**data, integers=integers).solve(time_limit=30)
    assert r.status != "infeasible", r.algorithm_route


@pytest.mark.requires_highs
def test_the_label_is_withdrawn_for_its_large_terms(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
    r = _build(**FIXED, integers={0}).solve(time_limit=30)
    assert r.solver_stats["milp/infeasible_label_declined_large_term"] == 1.0


@pytest.mark.requires_highs
@pytest.mark.parametrize("free_column", [False, True])
def test_an_infeasible_model_keeps_its_proof(monkeypatch, free_column):
    """An even sum is not 41, also beside a column that reaches 1e20."""
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
    reach = (-OPEN, OPEN) if free_column else (-5.0, 5.0)
    rows = [
        ([6.0, 10.0, 14.0, 0.0], "==", 41.0),
        ([1.0, 1.0, 0.0, 1.0], "<=", 3.0),
    ]
    m = _build(rows, [(0, 9), (0, 9), (0, 9), reach], [1.0, 1.0, 1.0, 0.0], {0, 1, 2})
    r = m.solve(time_limit=30)
    assert (r.status, r.gap_certified) == ("infeasible", True), r.algorithm_route


@pytest.mark.requires_highs
def test_a_column_free_only_by_its_declaration_has_no_large_terms(monkeypatch):
    """A row holds ``x3 = z0 + z1`` in [0, 18], so the label needs no second engine."""
    from discopt.solvers import lp_milp_highs

    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
    monkeypatch.setattr(lp_milp_highs, "_in_house_infeasible", lambda sf, time_limit: False)
    rows = [
        ([6.0, 10.0, 14.0, 0.0], "==", 41.0),
        ([1.0, 1.0, 0.0, -1.0], "==", 0.0),
    ]
    box = [(0, 9), (0, 9), (0, 9), (-OPEN, OPEN)]
    r = _build(rows, box, [1.0, 1.0, 1.0, 0.0], {0, 1, 2}).solve(time_limit=30)
    assert (r.status, r.gap_certified) == ("infeasible", True), r.algorithm_route


@pytest.mark.parametrize("engine", ["rust", "auto"])
def test_a_slack_past_the_sentinel_is_no_contradiction(monkeypatch, engine):
    """``1e8 x1 <= 1 + 2.5 z0`` at ``x1 = -1e13``: the slack of the row is 1e21."""
    monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    rows = [
        ([0.0, -0.325, -33333.333333333336], "==", -1.1),
        ([-2.546247921608561, 1e8, 0.0], "<=", 1.0),
    ]
    box = [(0, 1), (-OPEN, OPEN), (1e8, 1e8)]
    x1 = (Fraction(-1.1) + Fraction(33333.333333333336) * 10**8) / Fraction(-0.325)
    assert _holds(rows, box, [Fraction(0), x1, Fraction(10**8)])
    r = _build(rows, box, [1.0, -7.754, 1.5686117051879718], {0}).solve(time_limit=30)
    assert r.status != "infeasible", r.algorithm_route
