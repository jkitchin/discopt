"""``cut_callback`` in the Rust crate's searches (#2610).

A cut is the caller's word that every feasible point keeps it. With cuts that do, the answer is
that of the enumeration and the tree is smaller; one that leaves out a point the solve has
verified ends it with ``CutValidationError``. The gate itself is pinned in Rust
(``cuts_tests.rs``); this is the way from Python and back.

How many cuts the look after the search proves is a matter of time, and with one that stays
unproven a result certifies nothing. A test of a certificate therefore says ``trust_cuts=True``.
"""

from __future__ import annotations

import functools
import itertools
import logging
import warnings

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt.callbacks import CutResult, CutValidationError, NodeCutContext
from discopt.modeling.core import objective_sense_sign
from discopt.solver import FeasibilityCallbackError

pytestmark = pytest.mark.requires_rust_solver


@pytest.fixture(autouse=True)
def _the_crate(monkeypatch):
    # A lane of CI names a route of its own.
    for name in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND", "DISCOPT_LP_BACKEND"):
        monkeypatch.delenv(name, raising=False)


def _knapsack_data(n: int = 14, rows: int = 5, seed: int = 3):
    """The rows, what each of them holds at most, and the objective of :func:`_knapsack`."""
    rng = np.random.default_rng(seed)
    size = rng.integers(5, 40, (rows, n))
    return size, [int(row.sum() * 0.45) for row in size], rng.integers(5, 40, n)


def _knapsack(n: int = 14, rows: int = 5, seed: int = 3):
    """0/1 points under ``rows`` rows, best first, with their values."""
    size, most, worth = _knapsack_data(n, rows, seed)
    m = dm.Model()
    x = m.binary("x", n)
    for row, b in zip(size, most):
        m.subject_to(dm.sum([int(w) * x[j] for j, w in enumerate(row)]) <= b)
    m.maximize(dm.sum([int(c) * x[j] for j, c in enumerate(worth)]))
    points = np.array(list(itertools.product((0, 1), repeat=n)), dtype=float)
    points = points[np.all(points @ size.T <= most, axis=1)]
    values = points @ worth
    order = np.argsort(-values, kind="stable")
    return m, points[order], values[order]


def _convex(seed: int = 3):
    """:func:`_knapsack` with a convex penalty, which leaves its relaxation fractional."""
    _, points, values = _knapsack(12, 4, seed)
    size, most, worth = _knapsack_data(12, 4, seed)
    m = dm.Model()
    x = m.binary("x", 12)
    for row, b in zip(size, most):
        m.subject_to(dm.sum([int(w) * x[j] for j, w in enumerate(row)]) <= b)
    pairs = [(x[j] + x[j + 4] - x[j + 8]) for j in range(4)]
    m.minimize(
        dm.sum([p * p for p in pairs])
        + dm.sum([dm.exp(p) for p in pairs])
        - dm.sum([int(c) * x[j] for j, c in enumerate(worth)])
    )
    pairs = points[:, :4] + points[:, 4:8] - points[:, 8:]
    values = (pairs**2 + np.exp(pairs)).sum(1) - values
    order = np.argsort(values, kind="stable")
    return m, points[order], values[order]


def _separates(points: np.ndarray, x: np.ndarray):
    """``(a, b)`` with ``a p <= b`` for all ``points`` and ``a x > b``, or ``None``: the way from
    the point of their hull that a few steps find near ``x``."""
    near = points[0]
    for _ in range(200):
        a = x - near
        at = points @ a
        if a @ x > at.max() + 1e-3:
            return a, float(at.max())
        way = points[at.argmax()] - near
        near = near + np.clip(a @ way / max(way @ way, 1e-12), 0.0, 1.0) * way
    return None


#: The most that ``x + y`` can be where ``x y (x + y) <= 2`` in ``[0, 3]``.
MOST = 3.0 + ((35.0 / 3.0) ** 0.5 - 3.0) / 2.0


def _ring(sense: str = "max"):
    """``x y (x + y) <= 2`` for the neighbours in a ring, whose relaxation lets ``x + y`` run
    past :data:`MOST`."""
    m = dm.Model()
    x = m.continuous("x", 9, lb=0, ub=3)
    for i in range(9):
        a, b = x[i], x[(i + 1) % 9]
        m.subject_to(a * b * (a + b) <= 2)
    goal = dm.sum([(1 + 0.1 * i) * x[i] for i in range(9)])
    if sense == "max":
        m.maximize(goal)
    else:
        m.minimize(-goal)
    return m, x


def _facet(x, i, rhs=MOST):
    return CutResult(terms=[(x[i], 1.0), (x[(i + 1) % 9], 1.0)], sense="<=", rhs=rhs)


ENGINES = {"linear": _knapsack, "convex": functools.partial(_convex, 2)}
OPTIONS = pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])


@pytest.mark.smoke
@OPTIONS
@pytest.mark.parametrize("which", ENGINES)
def test_valid_cuts_keep_the_optimum_and_shrink_the_tree(which, options):
    m, points, values = ENGINES[which]()
    seen: list[NodeCutContext] = []
    rows = []

    def cut(ctx, model):
        assert model is m
        seen.append(ctx)
        found = _separates(points, ctx.x_relaxation)
        if found is None:
            return []
        rows.append(found)
        x = m._variables[0]
        return [CutResult([(x[j], a) for j, a in enumerate(found[0])], "<=", found[1])]

    r = m.solve(time_limit=60, cut_callback=cut, trust_cuts=True, **options)
    assert "discopt-solver" in r.algorithm_route
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(values[0], abs=1e-6)
    assert rows
    quiet = m.solve(time_limit=60, cut_callback=lambda ctx, model: [], **options)
    assert quiet.objective == pytest.approx(values[0], abs=1e-6)
    assert r.node_count < quiet.node_count
    stats = r.solver_stats
    assert 0 < stats["cut_validation/cuts"] <= len(rows)
    assert stats["cut_validation/witness_checks"] > 0
    # The look after the search has a time limit, so a slow machine proves fewer of them; what it
    # proves with enough time is pinned in Rust.
    looked_at = [stats.get(f"cut_validation/{of}", 0) for of in ("proven", "unproven")]
    assert 0 < sum(looked_at) <= stats["cut_validation/cuts"]
    # What it is told is in the sense of the model, and true.
    sign = objective_sense_sign(m)
    root = min(ctx.node_id for ctx in seen)
    for ctx in seen:
        assert ctx.node_lb.shape == ctx.node_ub.shape == ctx.x_relaxation.shape == points[0].shape
        assert np.all(ctx.node_lb >= 0) and np.all(ctx.node_ub <= 1)
        assert np.all(ctx.node_lb <= ctx.x_relaxation) and np.all(ctx.x_relaxation <= ctx.node_ub)
        assert ctx.best_bound is None or sign * ctx.best_bound <= sign * values[0] + 1e-6
        assert ctx.incumbent_obj is None or sign * ctx.incumbent_obj >= sign * values[0] - 1e-6
        if ctx.node_id == root:  # to be minimised, whatever the sense
            assert ctx.node_bound <= sign * values[0] + 1e-6


@pytest.mark.smoke
@OPTIONS
@pytest.mark.parametrize("sense", ["max", "min"])
def test_a_cut_raises_the_bound_of_a_nonconvex_model(sense, options):
    """The cut is a row of the relaxation: the Python tree gave it to the local solver alone,
    where it moves no bound."""
    m, x = _ring(sense)
    plain = m.solve(time_limit=60, **options)
    boxes = set()

    def nothing(ctx, model):
        boxes.add((ctx.node_lb.tobytes(), ctx.node_ub.tobytes()))
        return None

    same = m.solve(time_limit=60, cut_callback=nothing, **options)
    # One who has nothing to say changes nothing.
    assert len(boxes) > 5
    assert (same.objective, same.bound, same.node_count) == (
        plain.objective,
        plain.bound,
        plain.node_count,
    )
    cuts = lambda ctx, model: [_facet(x, i) for i in range(9)]  # noqa: E731
    r = m.solve(time_limit=60, cut_callback=cuts, trust_cuts=True, **options)
    assert plain.status == r.status == "optimal"
    assert r.objective == pytest.approx(plain.objective, abs=1e-5)
    sign = objective_sense_sign(m)
    assert sign * r.root_bound > sign * plain.root_bound + 1.0
    assert r.node_count < plain.node_count
    assert r.solver_stats["cut_validation/cuts"] == 9
    assert "cut_validation/unvalidated" not in r.solver_stats


@pytest.mark.smoke
@OPTIONS
@pytest.mark.parametrize("after", [0, 5])
def test_a_cut_that_excludes_a_solution_ends_the_solve(after, options):
    m, x = _ring()
    asked = []

    def wrong(ctx, model):
        asked.append(ctx.node_id)
        if len(asked) <= after:
            return []
        return CutResult(terms=[(x[i], 1.0) for i in range(9)], sense="<=", rhs=6.0)

    with pytest.raises(CutValidationError, match="verified FEASIBLE") as caught:
        m.solve(time_limit=60, cut_callback=wrong, **options)
    assert "rhs=6.0" in str(caught.value) and "'<='" in str(caught.value)
    assert len(asked) == after + 1


def _all_but(x, point):
    """The cut that leaves out the 0/1 point ``point`` alone."""
    terms = [(x[j], 1.0 - 2.0 * v) for j, v in enumerate(point)]
    return CutResult(terms, ">=", 1.0 - float(np.sum(point)))


def _slipped(kind: str):
    """A model with ``x`` in ``{0, 1, 2}**5``, a cut that its best point breaks, and that point's
    value. The search ends at a worse point and has met none that breaks the cut."""
    m = dm.Model()
    x = m.integer("x", 5, lb=0, ub=2)
    points = np.array(list(itertools.product(range(3), repeat=5)), dtype=float)
    if kind == "cubic":
        rows, most = [[11, -6, 12, 3, 6], [12, 14, 6, 2, 12]], [25, 36]
        c, cut = [-13, 12, 4, -3, -13], ([3, 1, 2, -2, -1], -4)
        terms = [(-2, 1, 0, 4), (9, 2, 0, 4), (-9, 3, 0, 2), (-9, 1, 2, 0), (-3, 0, 2, 4)]
        goal = dm.sum([q * x[i] * x[j] * x[k] for q, i, j, k in terms])
        values = sum(q * points[:, i] * points[:, j] * points[:, k] for q, i, j, k in terms)
        m.subject_to(x[0] * x[0] + x[2] * x[0] <= 4)
        points_kept = points[:, 0] ** 2 + points[:, 2] * points[:, 0] <= 4
    else:
        rows, most = [[8, 14, 11, 4, 6], [12, -2, -3, 10, 7]], [34, 23]
        c, cut = [-4, -13, 10, 3, 10], ([2, -3, 0, -2, -2], -4)
        goal, values, points_kept = 0, 0, np.ones(len(points), bool)
        for i, j in [(1, 0), (0, 1), (1, 0)]:
            goal = goal + dm.exp(0.7 * x[i] - x[j]) + 2 * (x[i] - x[j]) ** 2
            a, b = points[:, i], points[:, j]
            values = values + np.exp(0.7 * a - b) + 2 * (a - b) ** 2
    for row, b in zip(rows, most):
        m.subject_to(dm.sum([w * x[j] for j, w in enumerate(row)]) <= b)
        points_kept &= points @ row <= b
    m.minimize(goal + dm.sum([w * x[j] for j, w in enumerate(c)]))
    values = (values + points @ c)[points_kept]
    left = values[points[points_kept] @ cut[0] <= cut[1]]
    assert left.min() > values.min() + 1
    row = [(x[j], float(a)) for j, a in enumerate(cut[0])]
    return m, CutResult(row, "<=", float(cut[1])), values.min()


@pytest.mark.smoke
@OPTIONS
@pytest.mark.parametrize("kind", ["cubic", "convex"])
def test_a_wrong_cut_is_looked_for_where_no_solution_met_it(kind, options):
    m, wrong, _ = _slipped(kind)
    asked = []

    def cut(ctx, model):
        asked.append(ctx)
        return [wrong]

    with pytest.raises(CutValidationError, match="'<='"):
        m.solve(time_limit=60, cut_callback=cut, **options)
    assert asked


def test_a_cut_is_right_for_who_keeps_no_better_point():
    """The same cut, where the point that it leaves out is one that the caller refuses. The look at
    the cuts asks as well, about points of the model and with their values."""
    m, points, values = _knapsack(seed=2)
    x = m._variables[0]
    asked, seen = [], []

    def cut(ctx, model):
        asked.append(ctx)
        return [_all_but(x, points[0])]

    def keeps(ctx, model, solution):
        seen.append((np.rint(solution["x"]), ctx.incumbent_obj))
        return not np.array_equal(seen[-1][0], points[0])

    r = m.solve(time_limit=60, cut_callback=cut, incumbent_callback=keeps)
    assert asked and r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(values[1], abs=1e-6)
    known = {tuple(p): v for p, v in zip(points, values)}
    assert seen and all(tuple(p) in known for p, _ in seen)
    best = [v for _, v in seen if v is not None]
    assert best and all(np.isclose(values, v).any() for v in best)
    assert r.solver_stats["cut_validation/proven"] == 1
    assert "cut_validation/unproven" not in r.solver_stats


@pytest.mark.parametrize("power", [2, 4])
def test_a_cut_that_holds_is_not_refused_for_the_tolerance_of_a_point(power):
    """``(x - y)**power <= 0`` passes with ``x`` and ``y`` 1e-4 apart, and ``x <= y`` holds."""
    checks = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        q, c = rng.integers(-9, 10, (4, 4)) / 4, rng.integers(-9, 10, 4) / 4
        m = dm.Model()
        x = m.continuous("x", 4, lb=-2, ub=2)
        m.subject_to((x[0] - x[1]) ** power <= 0)
        m.subject_to(dm.sum([x[j] ** 2 for j in range(4)]) <= 5)
        goal = dm.sum([float(q[i, j]) * x[i] * x[j] for i in range(4) for j in range(i)])
        m.minimize(goal + dm.sum([float(c[j]) * x[j] for j in range(4)]))

        def both(ctx, model):
            pairs = [(x[0], 1.0), (x[1], -1.0)]
            return [CutResult(pairs, sense, 0.0) for sense in ("<=", ">=")]

        r = m.solve(time_limit=60, cut_callback=both)
        checks += (r.solver_stats or {}).get("cut_validation/witness_checks", 0)
    assert checks > 0


def test_every_sense_is_read_as_written():
    m, x = _ring()
    m2, y = _ring()
    two = m.solve(
        cut_callback=lambda ctx, model: [
            CutResult(terms=[(x[i], -2.0), (x[(i + 1) % 9], -2.0)], sense=">=", rhs=-2 * MOST)
            for i in range(9)
        ]
    )
    one = m2.solve(cut_callback=lambda ctx, model: [_facet(y, i) for i in range(9)])
    assert (two.objective, two.node_count) == (one.objective, one.node_count)
    with pytest.raises(CutValidationError, match="'=='"):
        m.solve(cut_callback=lambda ctx, model: [CutResult([(x[0], 1.0)], "==", 1.5)])


def test_a_callback_that_raises_is_logged_and_the_search_goes_on(caplog):
    m, x = _ring()

    def broken(ctx, model):
        raise RuntimeError("no cut today")

    with caplog.at_level(logging.WARNING, logger="discopt"):
        r = m.solve(time_limit=60, cut_callback=broken)
    assert "Cut callback raised RuntimeError: no cut today" in caplog.text
    assert r.status == "optimal" and "discopt-solver" in r.algorithm_route


@pytest.mark.parametrize(
    "cut, says",
    [
        (lambda x: CutResult([(x[0], float("nan"))], "<=", 1.0), "not finite"),
        (lambda x: CutResult([(dm.Model().continuous("z"), 1.0)], "<=", 1.0), "not found"),
        (lambda x: "x <= 1", "terms"),
    ],
)
def test_what_is_no_cut_is_an_error(cut, says):
    m, x = _ring()
    with pytest.raises((ValueError, AttributeError), match=says) as caught:
        m.solve(cut_callback=lambda ctx, model: [cut(x)])
    assert not isinstance(caught.value, CutValidationError)


def test_with_the_other_callbacks():
    """Cuts that hold for what the others leave: a refused point is no witness against one."""
    m, points, values = _knapsack(n=12, rows=4)
    x = m._variables[0]

    def keeps(p):
        return round(float(np.rint(p) @ np.arange(1, 13))) % 5 == 3

    kept = points[[keeps(p) for p in points]]
    truth = next(v for p, v in zip(points, values) if keeps(p))
    assert truth != values[0]
    nodes, screened = [], []

    def cut(ctx, model):
        found = _separates(kept, ctx.x_relaxation)
        if found is None:
            return []
        return [CutResult([(x[j], a) for j, a in enumerate(found[0])], "<=", found[1])]

    def screen(ctx, model, solution):
        screened.append(keeps(solution["x"]))
        return screened[-1]

    def lazy(ctx, model):
        # Not more than four at once, which no row of the model says.
        if ctx.x_relaxation.sum() <= 4 + 1e-6:
            return []
        return [CutResult(terms=[(x[j], 1.0) for j in range(12)], sense="<=", rhs=4.0)]

    r = m.solve(time_limit=60, cut_callback=cut, incumbent_callback=screen, trust_cuts=True)
    assert r.status == "optimal" and "discopt-solver" in r.algorithm_route
    assert r.objective == pytest.approx(truth, abs=1e-6)
    assert r.solver_stats["cut_validation/witness_checks"] > 0

    few = next(v for p, v in zip(points, values) if p.sum() <= 4)
    assert few != values[0]
    kept = points[points.sum(1) <= 4]
    r = m.solve(
        time_limit=60,
        cut_callback=cut,
        lazy_constraints=lazy,
        node_callback=lambda ctx, model: nodes.append(ctx.node_count),
        trust_cuts=True,
    )
    assert "discopt-solver" in r.algorithm_route and nodes
    assert r.status == "optimal" and r.objective == pytest.approx(few, abs=1e-6)

    def raises(ctx, model, solution):
        raise RuntimeError("no")

    with pytest.raises(FeasibilityCallbackError):
        m.solve(time_limit=60, cut_callback=cut, incumbent_callback=raises)


def test_declared_logic_is_cut_in_the_columns_of_the_model():
    """The search is of the model with the columns of the lowering, which nobody has written."""
    n = 12
    rng = np.random.default_rng(0)
    m = dm.Model()
    x = m.continuous("x", n, lb=0, ub=10)
    for i in range(n):
        a, b, c = (round(float(v), 1) for v in rng.uniform(1, 4, 3))
        m.either_or(
            [
                [x[i] <= a],
                [x[i] >= 7, x[i] + x[(i + 1) % n] <= 8 + b],
                [x[i] >= 5, x[i] <= 6, x[(i + 2) % n] <= c],
            ]
        )
    m.subject_to(dm.sum(x) <= 3.3 * n)
    m.maximize(dm.sum([(1 + 0.13 * i) * x[i] for i in range(n)]))
    plain = m.solve(time_limit=60)
    seen = []

    def cut(ctx, model):
        assert model is m and ctx.x_relaxation.shape == ctx.node_lb.shape == (n,)
        seen.append(ctx.x_relaxation)
        return [CutResult([(x[i], 1.0) for i in range(n)], "<=", 3.3 * n)]

    r = m.solve(time_limit=60, cut_callback=cut, trust_cuts=True)
    assert seen and "discopt-solver" in r.algorithm_route
    assert plain.status == r.status == "optimal"
    assert r.objective == pytest.approx(plain.objective, abs=1e-5)


def test_a_callback_may_solve_a_model_of_its_own():
    """The most violated cover of a row is a small knapsack. Its solve neither waits for the one
    that asked nor asks the callback of that one."""
    m, _, values = _knapsack()
    x = m._variables[0]
    size, most, _ = _knapsack_data()
    inner = []

    def cut(ctx, model):
        assert model is m and ctx.x_relaxation.shape == (14,)
        cuts = []
        for row, b in zip(size, most):
            k = dm.Model()
            y = k.binary("y", 14)
            k.subject_to(dm.sum([int(w) * y[j] for j, w in enumerate(row)]) >= b + 1)
            k.minimize(dm.sum([(1.0 - float(v)) * y[j] for j, v in enumerate(ctx.x_relaxation)]))
            r = k.solve(time_limit=10)
            assert r.status == "optimal"
            inner.append(r.objective)
            if r.objective < 1 - 1e-6:
                cover = np.flatnonzero(r.x["y"] > 0.5)
                cuts.append(CutResult([(x[int(j)], 1.0) for j in cover], "<=", len(cover) - 1.0))
        return cuts

    r = m.solve(time_limit=60, cut_callback=cut, trust_cuts=True)
    assert r.status == "optimal" and r.objective == pytest.approx(values[0], abs=1e-6)
    assert "discopt-solver" in r.algorithm_route
    assert min(inner) < 1 - 1e-6 and r.solver_stats["cut_validation/cuts"] > 0


def _equalities(shift: int):
    """Two equalities over 0/1 variables that a search has to look for a point of. ``shift`` of 1
    leaves none: all coefficients are even."""
    rng = np.random.default_rng(0)
    a = 2 * rng.integers(150, 1500, (2, 16))
    point = rng.integers(0, 2, 16)
    m = dm.Model()
    x = m.binary("x", 16)
    for row in a:
        m.subject_to(dm.sum([int(w) * x[j] for j, w in enumerate(row)]) == int(row @ point) + shift)
    m.maximize(dm.sum([(1 + j % 7) * x[j] for j in range(16)]))
    return m, x


def test_a_cut_that_leaves_nothing_is_checked_before_infeasible_is_said():
    """No point is known when the cut comes, and none is found with it."""
    m, x = _equalities(0)
    asked = []

    def wrong(ctx, model):
        asked.append(ctx)
        return [CutResult([(x[j], 1.0) for j in range(16)], ">=", 17.0)]

    with pytest.raises(CutValidationError, match="'>='"):
        m.solve(time_limit=60, cut_callback=wrong)
    assert len(asked) == 1

    m, x = _equalities(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r = m.solve(time_limit=60, cut_callback=wrong)
    assert r.status == "infeasible" and r.gap_certified


@pytest.fixture(params=["proven", "unproven"])
def looked(request, monkeypatch):
    """What the look at the cuts ends with. How far it gets is a matter of time, so its tally is
    made up."""
    real, seen = S._report_cuts, []

    def report(result, cuts):
        seen.append(cuts["rows"])
        ends = {"proved": 0, "unproved": 0}
        ends["proved" if request.param == "proven" else "unproved"] = cuts["rows"]
        real(result, {**cuts, **ends})

    monkeypatch.setattr(S, "_report_cuts", report)
    yield request.param
    assert any(seen)


def _facets(options):
    """:func:`_ring` with cuts that hold, solved with ``options``, and the warnings."""
    m, x = _ring()
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        r = m.solve(
            time_limit=60,
            cut_callback=lambda ctx, model: [_facet(x, i) for i in range(9)],
            **options,
        )
    return r, [str(w.message) for w in heard if "cut_callback" in str(w.message)]


@pytest.mark.smoke
@OPTIONS
def test_an_optimum_that_rests_on_unproven_cuts_is_not_certified(looked, options):
    r, said = _facets(options)
    trusted, quiet = _facets({"trust_cuts": True, **options})
    assert trusted.status == "optimal" and trusted.gap_certified and trusted.bound_valid
    assert trusted.root_bound is not None and quiet == []
    # The solve is the same one, whatever is said of it.
    assert (r.objective, r.bound, r.gap) == (trusted.objective, trusted.bound, trusted.gap)
    assert np.array_equal(r.x["x"], trusted.x["x"])
    if looked == "proven":
        assert r.status == "optimal" and r.gap_certified and r.bound_valid
        assert r.root_bound == trusted.root_bound and said == []
        assert "certificate/unproven_cuts" not in r.solver_stats
        return
    assert (r.status, r.gap_certified, r.bound_valid) == ("feasible", False, False)
    assert r.root_bound is r.root_gap is r.bound_source is None
    assert r.solver_stats["certificate/unproven_cuts"] == 9
    assert r.solver_stats["cut_validation/unproven"] == 9
    assert len(said) == 1 and "9 cuts of cut_callback are not proved valid" in said[0]
    assert "'feasible' and not 'optimal'" in said[0] and "trust_cuts=True" in said[0]


@OPTIONS
def test_a_bound_that_rests_on_unproven_cuts_says_so(looked, options):
    """A search that ends early has a bound, and it stood without a word on the cuts. That
    ``bound_valid`` goes is pinned on the Python tree (``test_1278_cut_callback.py``)."""
    r, said = _facets({"max_nodes": 3, **options})
    trusted, quiet = _facets({"max_nodes": 3, "trust_cuts": True, **options})
    assert trusted.status == r.status == "node_limit"
    assert trusted.bound == r.bound is not None
    assert trusted.root_bound is not None and quiet == []
    assert not r.gap_certified
    if looked == "proven":
        assert r.root_bound == trusted.root_bound and said == []
        return
    assert r.root_bound is None and not r.bound_valid
    assert len(said) == 1 and "so the bound is not certified" in said[0]


def test_infeasible_that_rests_on_unproven_cuts_is_unknown(looked):
    m, x = _equalities(1)

    def wrong(ctx, model):
        return [CutResult([(x[j], 1.0) for j in range(16)], ">=", 17.0)]

    trusted = m.solve(time_limit=60, cut_callback=wrong, trust_cuts=True)
    assert trusted.status == "infeasible" and trusted.gap_certified
    if looked == "proven":
        r = m.solve(time_limit=60, cut_callback=wrong)
        assert r.status == "infeasible" and r.gap_certified
        return
    with pytest.warns(UserWarning, match="'unknown' and not 'infeasible'"):
        r = m.solve(time_limit=60, cut_callback=wrong)
    assert (r.status, r.gap_certified, r.bound, r.x) == ("unknown", False, None, None)
    assert r.infeasibility_certificate is None


def test_the_cuts_count_where_another_engine_goes_on(looked, monkeypatch):
    """The other engine takes over the bound of the search that had the cuts, and gets none."""
    taken = []

    def left_open(result):
        taken.append(result.status)
        return True

    monkeypatch.setattr(S, "_crate_left_open", left_open)
    m, x = _ring()

    def cut(ctx, model):
        return [] if taken else [_facet(x, i) for i in range(9)]

    r = m.solve(time_limit=20, max_nodes=30, cut_callback=cut)
    assert set(taken) == {"optimal"} and "discopt-solver" not in r.algorithm_route
    assert r.bound is not None and r.bound_valid is (looked == "proven")
    assert ("certificate/unproven_cuts" in r.solver_stats) is (looked == "unproven")


def test_a_solve_in_a_callback_answers_for_its_own_cuts(looked):
    """Neither word nor doubt goes from one to the other."""
    inner = []

    def outer(trust_inner):
        def cut(ctx, model):
            if not inner:
                m, x = _ring()
                cuts = [_facet(x, i) for i in range(9)]
                r = m.solve(
                    time_limit=60,
                    solver="rust",
                    cut_callback=lambda ctx, model: cuts,
                    trust_cuts=trust_inner,
                )
                inner.append(r.status)
            return [] if trust_inner is False else [_facet(y, i) for i in range(9)]

        inner.clear()
        return cut

    sure = "optimal" if looked == "proven" else "feasible"
    m, y = _ring()
    r = m.solve(time_limit=60, cut_callback=outer(False))
    assert (r.status, inner) == ("optimal", [sure])
    m, y = _ring()
    r = m.solve(time_limit=60, cut_callback=outer(True))
    assert (r.status, inner) == (sure, ["optimal"])


def test_a_direct_call_of_the_solver_judges_too(looked):
    m, x = _ring()

    def cut(ctx, model):
        return [_facet(x, i) for i in range(9)]

    r = S.solve_model(m, time_limit=60, solver="rust", cut_callback=cut)
    assert (r.status == "optimal", r.gap_certified) == ((looked == "proven"),) * 2
    r = S.solve_model(m, time_limit=60, solver="rust", cut_callback=cut, trust_cuts=True)
    assert r.status == "optimal" and r.gap_certified


@pytest.mark.smoke
@pytest.mark.parametrize("which", [*ENGINES, "ring"])
def test_a_deterministic_solve_proves_the_same_cuts_on_every_machine(which):
    """The look after the search ends on its work then and not on the clock, so whether a result
    is certified can be asserted without ``trust_cuts``."""

    def solve():
        if which == "ring":
            m, x = _ring()
            cut = lambda ctx, model: [_facet(x, i) for i in range(9)]  # noqa: E731
        else:
            m, points, _ = ENGINES[which]()

            def cut(ctx, model):
                found = _separates(points, ctx.x_relaxation)
                x = m._variables[0]
                return found and [
                    CutResult([(x[j], a) for j, a in enumerate(found[0])], "<=", found[1])
                ]

        return m.solve(time_limit=600, deterministic=True, cut_callback=cut)

    first, second = solve(), solve()
    assert "discopt-solver" in first.algorithm_route
    assert first.status == "optimal" and first.gap_certified and first.bound_valid
    assert first.solver_stats["cut_validation/proven"] > 0
    tally = [f"cut_validation/{k}" for k in ("cuts", "proven", "unproven", "witness_checks")]
    for r in (first, second):
        r.tally = [r.solver_stats.get(k, 0) for k in tally]
    assert first.tally == second.tally
    assert (first.node_count, first.objective, first.bound) == (
        second.node_count,
        second.objective,
        second.bound,
    )


def test_trust_is_a_yes_or_a_no():
    m, x = _ring()
    with pytest.raises(TypeError, match="trust_cuts must be True or False"):
        m.solve(cut_callback=lambda ctx, model: [], trust_cuts="no")


def test_a_solve_without_a_node_says_so():
    m = dm.Model()
    x = m.integer("x", 2, lb=0, ub=3)
    m.maximize(x[0] + x[1])
    calls = []
    with pytest.warns(UserWarning, match="cut_callback not called"):
        r = m.solve(cut_callback=lambda ctx, model: calls.append(ctx) or [])
    assert r.objective == pytest.approx(6.0) and not calls


GOALS = {
    "lp": lambda x: x[0] + x[1],
    "qp": lambda x: x[0] ** 2 + x[1] ** 2,
    "nlp": lambda x: dm.exp(x[0]) + x[1] ** 2,
    "gp": lambda x: x[0] * x[1] ** 0.5 + 1 / x[0],
}


@pytest.mark.parametrize("hook", ["cut_callback", "node_callback"])
@pytest.mark.parametrize(
    "goal, options",
    [
        ("lp", {}),
        ("qp", {}),
        ("nlp", {}),
        ("gp", {}),
        ("nlp", {"solver": "rust"}),
        ("nlp", {"skip_convex_check": True}),
    ],
)
def test_a_model_without_a_tree_says_so_once(goal, options, hook):
    m = dm.Model()
    x = m.continuous("x", 2, lb=0.5, ub=5)
    if goal != "gp":
        m.subject_to(x[0] + x[1] >= 4)
    m.minimize(GOALS[goal](x))
    calls = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.solve(**{hook: lambda ctx, model: calls.append(ctx)}, **options)
    said = [str(w.message) for w in caught if f"{hook} not called" in str(w.message)]
    assert len(said) == (0 if calls else 1), (len(calls), said)
    assert hook == "node_callback" or not calls


def test_nothing_is_said_where_it_was_called():
    m, x = _ring()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m.solve(cut_callback=lambda ctx, model: [])
