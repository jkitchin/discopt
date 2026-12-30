"""A row that holds only because of a rounding, where no column has room to make up for it (#2927).

``3 x >= 1e6`` with ``x <= fl(1e6 / 3)`` has no point: ``3 fl(1e6 / 3)`` is ``1e6 - 6e-11``. In
floating point the product rounds to ``1e6``, and ``Model.solve`` certified an optimum there.
"""

from __future__ import annotations

import random
from decimal import Decimal
from fractions import Fraction

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation import feasibility
from discopt.validation.feasibility import verify_point


def _old_routes(monkeypatch):
    """The Python routes, which the crate's classes used to yield to."""
    from discopt import solver

    monkeypatch.setattr(solver, "_crate_declines", lambda options: "the Python tree")


def _model(coefs, ubs, rhs, kind="linear", equality=False):
    """``sum c x (- a term that is 0 at 0) >= rhs`` over ``0 <= x <= ubs``, least cost."""
    m = dm.Model("corner")
    x = [m.continuous(f"x{i}", lb=0, ub=u) for i, u in enumerate(ubs)]
    row, cost = sum(c * v for c, v in zip(coefs, x)), sum(x)
    if kind == "square":
        y = m.continuous("y", lb=0, ub=2)
        row, cost = row - y**2, cost + y
    elif kind == "exp":
        y = m.continuous("y", lb=0, ub=2)
        row, cost = row - y, cost + dm.exp(y)
    elif kind == "integer":
        z = m.integer("z", lb=0, ub=2)
        row, cost = row - z, cost + z**2
    m.subject_to(row == rhs if equality else row >= rhs)
    m.minimize(cost)
    return m, np.array([*ubs] + [0.0] * (kind != "linear"))


KINDS = ("linear", "square", "exp", "integer")
#: One corner each, missed by a rounding: coefficients, upper bounds, right-hand side.
MISSED = [
    ([3.0], [1e6 / 3], 1e6),  # the product rounds to the right-hand side
    ([29.0], [1e6 / 29], 1e6),  # the product rounds below it
    ([5.0, 9.0], [1600000.0, 2e6 / 9], 1e7),
]
#: One corner each that the numbers as written meet: a decimal is off by a rounding of itself.
MET = [
    ([0.4], [600000.0], 240000.0),
    ([5.0], [8183760.8], 40918804.0),
    ([1.1, 0.7], [123456.7, 98765.43], 204938.171),
]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("coefs, ubs, rhs", MISSED)
def test_a_corner_that_misses_its_row_by_a_rounding_is_refused(coefs, ubs, rhs, kind):
    miss = Fraction(rhs) - sum(Fraction(c) * Fraction(u) for c, u in zip(coefs, ubs))
    assert miss > Fraction(feasibility.SMALL_ROW_ABS_FLOOR)
    m, x = _model(coefs, ubs, rhs, kind)
    assert not verify_point(m, x).ok
    # Neither a hair inside its bounds, as an interior-point method leaves it, nor outside.
    for by in (-3.4e-6, -1e-9, 1e-9):
        assert not verify_point(m, x + by * (np.arange(x.size) == 0)).ok


@pytest.mark.parametrize("equality", [False, True])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("coefs, ubs, rhs", MET)
def test_a_corner_that_meets_its_row_as_written_is_accepted(coefs, ubs, rhs, kind, equality):
    m, x = _model(coefs, ubs, rhs, kind, equality)
    assert verify_point(m, x).ok
    assert verify_point(m, x - 1e-9 * (np.arange(x.size) == 0)).ok


def test_a_column_with_room_or_fixed_makes_up_for_the_rounding():
    m, x = _model([3.0], [1e6 / 3 + 1.0], 1e6)
    assert verify_point(m, np.array([1e6 / 3])).ok
    fixed = dm.Model("fixed")
    v = fixed.continuous("v", lb=1e6 / 3, ub=1e6 / 3)
    fixed.subject_to(3 * v >= 1e6)
    fixed.minimize(v)
    assert verify_point(fixed, np.array([1e6 / 3])).ok


def test_the_way_an_equality_must_move_is_that_of_its_exact_residual():
    """``29 fl(1e6 / 29)`` is below ``1e6``: with room above the column there is a point next to
    it, with room below there is none."""
    at = 1e6 / 29
    for lb, ub, ok in ((at, at + 1, True), (0.0, at, False)):
        m = dm.Model("way")
        v = m.continuous("v", lb=lb, ub=ub)
        m.subject_to(29 * v == 1e6)
        m.minimize(v)
        assert verify_point(m, np.array([at])).ok is ok


def test_random_corners_against_exact_arithmetic():
    rng, seen = random.Random(2927), {True: 0, False: 0}
    while min(seen.values()) < 60:
        n, total, parts = rng.randint(1, 3), rng.choice([1e5, 1e6, 3e6, 1e7]), rng.randint(3, 97)
        share = [rng.randint(1, parts - 1) for _ in range(n)]
        coefs = [float(rng.randint(1, 9)) for _ in range(n)]
        ubs = [p * total / parts / c for p, c in zip(share, coefs)]
        rhs = float(round(sum(share) * total / parts))
        miss = float(Fraction(rhs) - sum(Fraction(c) * Fraction(u) for c, u in zip(coefs, ubs)))
        if sum(share) % parts or 0 < miss < 2e-12:
            continue
        m, x = _model(coefs, ubs, rhs, rng.choice(KINDS))
        holds = miss <= 0
        seen[holds] += 1
        assert verify_point(m, x).ok is holds, (coefs, ubs, rhs, miss)


def test_random_corners_as_written():
    rng, seen = random.Random(2928), 0
    while seen < 60:
        n, big = rng.randint(1, 3), rng.choice([1e5, 1e6, 1e7])
        ubs = [Decimal(str(round(rng.uniform(big / 10, big), rng.randint(0, 3)))) for _ in range(n)]
        coefs = [Decimal(str(round(rng.uniform(0.1, 9), rng.randint(0, 2)))) for _ in range(n)]
        rhs = float(sum(c * u for c, u in zip(coefs, ubs)))
        coefs, ubs = [float(c) for c in coefs], [float(u) for u in ubs]
        if Fraction(rhs) - sum(Fraction(c) * Fraction(u) for c, u in zip(coefs, ubs)) <= 2e-12:
            continue
        seen += 1
        m, x = _model(coefs, ubs, rhs, rng.choice(KINDS), rng.random() < 0.3)
        assert verify_point(m, x).ok, (coefs, ubs, rhs)


def test_the_tolerance_of_the_bounds_is_for_a_miss_that_a_computation_sees():
    """Nowhere in its bounds does ``x`` meet either row. At the bound the first is 2e-6 short,
    and a tolerance says what to make of that; the second is short by a rounding."""
    ub = 1e6 / 3
    for more, ok in [(2e-6, True), (0.0, False)]:
        m, _ = _model([3.0], [ub], 1e6 + more)
        assert not verify_point(m, np.array([ub])).ok
        assert verify_point(m, np.array([ub + 7e-7])).ok is ok


def test_no_jacobian_where_every_column_has_room(monkeypatch):
    m = dm.Model("room")
    x = m.continuous("x", shape=(3,), lb=0, ub=10)
    m.subject_to(dm.sum(x) <= 6)
    m.minimize(dm.sum(x**2))

    def none(*_):
        raise AssertionError("a Jacobian was taken")

    monkeypatch.setattr(feasibility, "screen_jacobian", none)
    assert verify_point(m, np.array([1.0, 2.0, 3.0])).ok


def test_one_jacobian_for_a_point(monkeypatch):
    """A row that leans on its noise term took a second one where every column has room."""
    m = dm.Model("leaning")
    x = m.continuous("x", shape=(2,), lb=-2e6, ub=2e6)
    m.subject_to(x[0] - x[1] <= 0)
    m.minimize(x[0])
    taken, jacobian, judged = [], feasibility.screen_jacobian, []
    judge = feasibility._rejudge_exactly
    monkeypatch.setattr(feasibility, "screen_jacobian", lambda *a: taken.append(1) or jacobian(*a))
    monkeypatch.setattr(
        feasibility, "_rejudge_exactly", lambda *a: judged.append(a[3].size) or judge(*a)
    )
    monkeypatch.setattr(feasibility, "ENTRY_COST", 0)
    point = np.array([1e6 + 5e-4, 1e6])  # 1e-3 is the noise of terms of 1e6
    layout = feasibility.column_layout(m)
    assert feasibility._every_column_has_room(point, layout)
    assert not verify_point(m, point).ok
    assert judged == [1] and len(taken) == 1


def test_an_equality_whose_sign_is_not_known_has_the_smaller_cap():
    """``(1 + v)^4 - 1 - 4 v - 6 v^2 - 4 v^3`` is ``v^4``: past twice the precision of a
    double for ``v = 2^-32``. It must fall, and ``x`` cannot."""
    from discopt._tape_nlp_evaluator import make_evaluator

    v = 2.0**-32
    m = dm.Model("sign")
    x = m.continuous("x", lb=1 + v, ub=2)
    m.subject_to(x * x * x * x - (1 + 4 * v) - 6 * v**2 - 4 * v**3 == 0)
    m.minimize(x)
    point, sense = np.array([1 + v]), np.array([3], dtype=np.int8)
    row_map = [e for e in make_evaluator(m).constraint_row_map() if e[1] > e[0]]

    def held(falls, rises):
        caps = np.array([falls]), np.array([rises])
        layout = feasibility.column_layout(m)
        zero = np.zeros(1)
        rows = np.array([0])
        return feasibility._rows_that_hold(
            m, point, row_map, rows, sense, zero, caps, zero, layout
        )[0].item()

    assert held(1e-9, 1e-9)
    assert not held(0.0, 1e-9) and not held(1e-9, 0.0)


@pytest.mark.parametrize("refused_inside", [False, True])
def test_a_withheld_point_is_reported_whoever_refused_it(refused_inside):
    """``error`` is for a way back that lost the point (#772); one that the inner solve had
    refused as well is ``unknown``. Both say that a point was withheld."""
    from discopt.modeling.core import SolveResult, _withhold_mapped_point

    r = SolveResult(status="optimal", objective=1.0, bound=1.0, x={"x": np.ones(1)})
    if refused_inside:
        r.solver_stats = {"certificate/incumbent_unverified": 1.0}
    _withhold_mapped_point(r, "lost on the way back")
    assert r.incumbent_verification_failed
    assert r.x is None and r.objective is None and not r.gap_certified and r.bound == 1.0
    assert (r.status, r.error) == (
        ("unknown", None) if refused_inside else ("error", "lost on the way back")
    )


@pytest.mark.parametrize("old_routes", [False, True])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("coefs, ubs, rhs", MISSED)
def test_no_route_certifies_a_corner_that_misses_its_row(
    coefs, ubs, rhs, kind, old_routes, monkeypatch
):
    if old_routes:
        _old_routes(monkeypatch)
    m, _ = _model(coefs, ubs, rhs, kind)
    r = m.solve(time_limit=30)
    assert r.status in ("feasible", "unknown", "infeasible"), r.status
    assert not r.gap_certified or r.status == "infeasible"


@pytest.mark.parametrize("old_routes", [False, True])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("coefs, ubs, rhs", MET)
def test_a_corner_met_as_written_is_still_certified(coefs, ubs, rhs, kind, old_routes, monkeypatch):
    if old_routes:
        _old_routes(monkeypatch)
    m, x = _model(coefs, ubs, rhs, kind)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(sum(ubs) + (kind == "exp"), rel=1e-9)


def _many_rows(form, n=150, tenth=False):
    """``n`` rows of five of ``n`` integers that hold with equality at the point returned."""
    rng = np.random.default_rng(2927)
    at = np.array([rng.choice(n, 5, replace=False) for _ in range(n)])
    A = np.zeros((n, n))
    np.put_along_axis(A, at, rng.integers(100, 999, (n, 5)) / (10.0 if tenth else 1.0), axis=1)
    point = rng.integers(1, 200, n).astype(float)
    rhs = np.array([float(sum(Decimal(str(a)) * int(v) for a, v in zip(r, point))) for r in A])
    m = dm.Model("many")
    x = m.integer("x", shape=(n,), lb=0, ub=200)
    m.minimize(-dm.sum(x[j] for j in range(n)))
    if form == "array":
        m.subject_to(A @ x <= rhs)
    elif form == "builder":
        m.add_linear_constraints(A, x, "<=", rhs)
    else:
        for i in range(n):
            m.subject_to(dm.sum(float(A[i, j]) * x[int(j)] for j in at[i]) <= float(rhs[i]))
    return m, point


@pytest.fixture
def one_at_a_time(monkeypatch):
    """The rows that are walked on their own, one entry each."""
    from discopt.validation import exact

    walked, walk = [], exact.exact_interval

    def spy(model, body, lo, hi, row=0, shift=None):
        walked.append(row)
        return walk(model, body, lo, hi, row, shift)

    monkeypatch.setattr(exact, "exact_interval", spy)
    return walked


@pytest.mark.parametrize("tenth", [False, True])
@pytest.mark.parametrize("form", ["rows", "array", "builder"])
def test_many_tight_rows_of_integers_are_judged_in_one_pass(form, tenth, one_at_a_time):
    """A walk of its own for each took 0.4 ms a row, and for ``A @ x`` the time of all of
    them: 1.5 s at 200 rows."""
    m, point = _many_rows(form, tenth=tenth)
    seen, one_pass = [], feasibility._rows_that_hold

    def spy(*args):
        seen.append(one_pass(*args))
        return seen[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(feasibility, "_rows_that_hold", spy)
        assert verify_point(m, point).ok
    assert len(seen) == 1 and seen[0][0].sum() == 150
    assert one_at_a_time == []


@pytest.mark.parametrize("form", ["rows", "array"])
def test_a_row_that_misses_among_many_is_found(form, one_at_a_time):
    m, point = _many_rows(form)
    big = 2.0**53
    u, v, w = (m.integer(name, lb=0, ub=1) for name in "uvw")
    m.subject_to(big * u + v - big * w <= 0)  # 0 in floating point at (1, 1, 1), and 1
    ok = verify_point(m, np.concatenate([point, [1.0, 0.0, 1.0]]))
    assert ok.ok, ok.reason
    assert one_at_a_time == []
    missed = verify_point(m, np.concatenate([point, [1.0, 1.0, 1.0]]))
    assert not missed.ok and missed.reason.startswith("row 150 violated by 1.000e+00")
    assert len(one_at_a_time) == 1


def test_one_pass_passes_no_row_that_the_exact_judge_refuses(monkeypatch):
    rng = random.Random(2927)

    def number():
        return rng.choice(
            [
                float(rng.randint(-99, 99)),
                round(rng.uniform(-9, 9), 1),
                rng.randint(1, 9) * 1e6,
                round(rng.uniform(0, 1e6), 2),
                rng.uniform(-50, 50),
            ]
        )

    one_pass, judge = feasibility._rows_that_hold, feasibility._rejudge_exactly
    counts = {"rows": 0, "passed": 0, "refused": 0}

    def both(model, x, row_map, rows, sense, signed, caps, noise, layout):
        held, over, most = one_pass(model, x, row_map, rows, sense, signed, caps, noise, layout)
        failed = np.ones(rows.max() + 1, dtype=bool)
        viol, allowed = np.full(failed.size, np.nan), np.full(failed.size, np.nan)
        g = np.asarray(ev.evaluate_constraints(x))
        judge(model, x, ev, rows, caps, g[rows], noise, failed, viol, allowed)
        assert not failed[rows[held]].any()
        size = np.maximum(1.0, noise / feasibility.CANCELLATION_RTOL)
        off = np.abs(over - viol[rows])
        assert np.all((off <= 1e-29 * size + 1e-15 * viol[rows])[held])
        assert np.all((most <= allowed[rows] * (1 + 1e-12))[held])
        counts["rows"] += rows.size
        counts["passed"] += int(held.sum())
        counts["refused"] += int(failed[rows].sum())
        return held, over, most

    from discopt._tape_nlp_evaluator import make_evaluator

    monkeypatch.setattr(feasibility, "_rows_that_hold", both)
    monkeypatch.setattr(feasibility, "ENTRY_COST", 10**9)
    for _ in range(120):
        m, n = dm.Model("random"), rng.randint(2, 5)
        z = m.integer("z", shape=(n,), lb=0, ub=500)
        zs, xs, x = [float(rng.randint(0, 200)) for _ in range(n)], [], []
        for j in range(n):
            v = abs(number())
            lb, ub = rng.choice([(v, v + 5), (v - 5, v), (v, v), (v - 1, v + 1)])
            x.append(m.continuous(f"x{j}", lb=lb, ub=ub))
            xs.append(v)
        for _ in range(rng.randint(1, 5)):
            body, value = 0, Fraction(0)
            for _ in range(rng.randint(1, 5)):
                c, i, j = number(), rng.randrange(n), rng.randrange(n)
                p, q, k = Fraction(xs[i]), Fraction(xs[j]), int(zs[j])
                term, at = rng.choice(
                    [
                        (c * x[i], Fraction(c) * p),
                        (c * x[i] * z[j], Fraction(c) * p * k),
                        (c * z[j] ** 2, Fraction(c) * k * k),
                        (c * abs(x[i] - x[j]), Fraction(c) * abs(p - q)),
                        (x[i] / (z[j] + 3.0), p / (k + 3)),
                    ]
                )
                body, value = body + term, value + at
            rhs = float(value)
            rhs = rng.choice([rhs, rhs, round(rhs, 1), float(np.nextafter(rhs, -np.inf))])
            m.subject_to(rng.choice([body <= rhs, body >= rhs, body == rhs]))
        A = np.array([[number() for _ in range(n)] for _ in range(3)])
        m.subject_to(A @ z <= A @ np.array(zs))
        m.minimize(x[0])
        ev = make_evaluator(m)
        feasibility.check_constraints(m, np.array(zs + xs), ev)
    assert counts["passed"] > 300 and counts["refused"] > 5, counts
