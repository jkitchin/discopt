"""Every way of solving a model keeps ``time_limit``.

The slow test runs the methods on models that none of them finishes. The others hold what
made some of them late, one each: 17 of 195 runs were over the contract of
``test_time_limit_contract.py`` at 1 s, by up to 40 s (``docs/dev/performance-plan.md``
section 278).
"""

from __future__ import annotations

import fractions
import gc
import math
import time
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _setup_clock
from discopt import solver as sv
from discopt._relax import problem_classifier as pc
from discopt.gdp.algorithms.enumerate import Enumerate
from discopt.solvers import QPResult, SolveStatus
from test_time_limit_contract import _SLACK_FRAC, _SLACK_S


def _dense_exp(n=1000):
    """500 ``exp`` of 1000 variables each: their second derivatives alone take 40 s."""
    r = np.random.default_rng(0)
    m = dm.Model("dense_exp")
    x = m.continuous("x", shape=n, lb=-5, ub=5)
    waves = dm.exp(np.round(r.normal(size=(n // 2, n)), 2) @ x / n)
    m.minimize(dm.sum(waves) + dm.sum((x - 1) ** 2))
    m.subject_to(np.round(r.normal(size=(n // 4, n)), 2) @ x <= 1.0)
    return m


def _dense_quadratic(n, convex=False):
    r = np.random.default_rng(0)
    m = dm.Model("dense_quadratic")
    x = m.continuous("x", shape=n, lb=0, ub=1)
    q = np.round(r.normal(size=(n, n)), 2)
    q = q.T @ q / n + np.eye(n) if convex else (q + q.T) / 2
    m.minimize(x @ q @ x + np.round(r.normal(size=n), 2) @ x)
    m.subject_to(np.round(r.uniform(0, 1, (3, n)), 2) @ x <= 0.3 * n)
    return m


def _dense_qcqp(n=600):
    """Two matrices: their Hessian took 4.7 s at every point."""
    r = np.random.default_rng(0)
    m = dm.Model("dense_qcqp")
    x = m.continuous("x", shape=n, lb=-1, ub=1)
    p, q = (np.round(r.normal(size=(n, n)), 2) for _ in range(2))
    m.minimize(x @ (p.T @ p / n + np.eye(n)) @ x + np.round(r.normal(size=n), 2) @ x)
    m.subject_to(x @ (q.T @ q / n) @ x + np.round(r.normal(size=n), 2) @ x <= 0.5)
    return m


def _least_squares(rows=100, n=200):
    """The Rust command alone multiplied these squares out for 20 s."""
    r = np.random.default_rng(0)
    m = dm.Model("least_squares")
    x = m.continuous("x", shape=n, lb=-3, ub=3)
    left = np.round(r.normal(size=(rows, n)), 2) @ x - np.round(r.normal(size=rows), 2)
    m.minimize(dm.sum(left**2) + dm.sum(dm.sin(x)))
    return m


def _knapsacks(n=3000, rows=300):
    r = np.random.default_rng(0)
    m = dm.Model("knapsacks")
    x = m.binary("x", shape=n)
    w = r.integers(100, 1000, (rows, n)).astype(float)
    m.maximize((w.mean(0) + r.integers(0, 50, n)) @ x)
    m.subject_to(w @ x <= 0.5 * w.sum(1))
    return m


def _dense_lp(rows=1200, n=2500):
    r = np.random.default_rng(0)
    m = dm.Model("dense_lp")
    x = m.continuous("x", shape=n, lb=0, ub=100)
    m.maximize(np.round(r.uniform(1, 2, n), 3) @ x)
    m.subject_to(np.round(r.uniform(0, 1, (rows, n)), 3) @ x <= 1.0 * n)
    return m


def _waves(n=40, switches=0):
    m = dm.Model("waves")
    x = m.continuous("x", shape=n, lb=-2, ub=2)
    waves = [dm.sin(3 * x[i]) * x[(i + 1) % n] - x[i] * x[(i + 3) % n] for i in range(n)]
    goal = dm.sum(waves) + 0.1 * dm.sum(x**4)
    if switches:
        y = m.binary("y", shape=switches)
        goal = goal + dm.sum([(-1) ** i * 0.5 * y[i] * x[i % n] for i in range(switches)])
        m.subject_to(dm.sum(y) >= switches // 3)
    m.minimize(goal)
    m.subject_to(dm.sum([dm.exp(0.3 * x[i]) for i in range(n)]) <= 1.2 * n)
    return m


def _signomial(n=80, rows=60):
    r = np.random.default_rng(0)
    m = dm.Model("signomial")
    x = m.continuous("x", shape=n, lb=0.5, ub=10)

    def terms(count):
        out = []
        for _ in range(count):
            term = float(r.uniform(0.5, 3)) * (1 if r.random() < 0.5 else -1)
            for j in r.choice(n, 3, replace=False):
                term = term * x[int(j)] ** float(np.round(r.uniform(-1.5, 2), 1))
            out.append(term)
        return dm.sum(out)

    m.minimize(terms(4 * n))
    for _ in range(rows):
        m.subject_to(terms(8) <= 5)
    return m


def _tanks():
    """The convexity of its rows takes AMP 6 to 13 s."""
    return dm.from_nl(str(Path(__file__).parent / "data" / "minlplib_nl" / "casctanks.nl"))


_GOA = dict(solver="mip-nlp", mip_nlp_method="goa")


def _convex_400():
    return _dense_quadratic(400, convex=True)


def _convex_2500():
    return _dense_quadratic(2500, convex=True)


_METHODS = [
    ("default", {}, _dense_exp),
    ("default", {}, _knapsacks),
    ("default", {}, _dense_lp),
    ("default", {}, lambda: _dense_quadratic(200)),
    ("default", {}, lambda: _dense_quadratic(1000)),
    ("default", {}, lambda: _dense_quadratic(1500, convex=True)),
    ("default", {}, _dense_qcqp),
    ("default", {}, _least_squares),
    ("bb", dict(solver="bb"), _dense_exp),
    ("bb", dict(solver="bb"), lambda: _dense_quadratic(200)),
    ("rust", dict(solver="rust"), lambda: _dense_quadratic(200)),
    ("amp", dict(solver="amp"), lambda: _dense_quadratic(200)),
    ("amp", dict(solver="amp"), lambda: _dense_quadratic(1000)),
    ("amp", dict(solver="amp"), _tanks),
    ("mip-nlp", dict(solver="mip-nlp"), lambda: _waves(40, 20)),
    *(
        (method, dict(solver="mip-nlp", mip_nlp_method=method), _convex_400)
        for method in ("oa", "goa", "fp", "ecp", "lp_nlp_bb")
    ),
    ("goa", _GOA, _convex_2500),
    ("sgo", dict(solver="sgo"), _signomial),
    ("direct", dict(solver="direct"), _waves),
    ("direct", dict(solver="direct"), lambda: _dense_quadratic(1000)),
    ("surrogate", dict(solver="surrogate"), lambda: _waves(40, 20)),
    ("pounce", dict(solver="pounce"), _dense_exp),
    ("lp-spatial", dict(lp_spatial=True), _waves),
    ("nlp-bb", dict(nlp_bb=True), lambda: _waves(40, 20)),
    ("no presolve", dict(presolve=False), lambda: _dense_quadratic(200)),
    ("native milp", dict(milp_backend="native"), _knapsacks),
]


@pytest.mark.slow
@pytest.mark.parametrize(
    "options, build",
    [pytest.param(o, b, id=f"{n}-{i}") for i, (n, o, b) in enumerate(_METHODS)],
)
@pytest.mark.parametrize("limit", [1.0, 5.0])
def test_every_method_keeps_its_time_limit(options, build, limit):
    m = build()
    gc.collect()  # the model of the test before this one: 0.5 s
    begun = time.perf_counter()
    r = m.solve(time_limit=limit, **options)
    took = time.perf_counter() - begun
    allowed = limit * (1.0 + _SLACK_FRAC) + _SLACK_S
    assert took <= allowed, f"{took:.2f} s: {r.status}, {r.algorithm_route}"
    # Python frees the data of the solve after the clock is read: up to 0.5 s, more under load.
    assert took - 1.0 <= r.wall_time <= took + 0.05
    assert r.status in ("time_limit", "feasible", "optimal"), r.algorithm_route


@pytest.mark.slow
def test_a_front_keeps_its_total_time_limit():
    from discopt.mo import weighted_sum

    m = _waves(40)
    x = m._variables[0]
    begun = time.perf_counter()
    front = weighted_sum(m, [m._objective.expression, dm.sum(x)], n_weights=5, total_time_limit=2.0)
    assert time.perf_counter() - begun <= 2.0 * (1.0 + _SLACK_FRAC) + _SLACK_S
    assert front is not None


def test_a_part_of_a_front_gets_what_is_left_of_the_total():
    """Each solve had its own ``time_limit``, an hour by default, and the total was read
    between them."""
    from types import SimpleNamespace

    from discopt.mo.utils import _TimeBudget

    given = []

    def solve(certified):
        def run(**kwargs):
            given.append(kwargs.get("time_limit"))
            return SimpleNamespace(gap_certified=certified)

        return SimpleNamespace(solve=run)

    budget = _TimeBudget(100.0)
    budget.solve(solve(True), {})
    budget.solve(solve(True), {}, share=4)
    budget.solve(solve(True), {"time_limit": 3.0})
    assert 99.0 < given[0] <= 100.0 and 24.0 < given[1] <= 25.0 and given[2] == 3.0
    assert not budget.truncated
    spent = _TimeBudget(0.0)
    assert spent.expired() and spent.truncated


# ---------------------------------------------------------------- set-up of dense models


def _refused_after(monkeypatch, squares, left):
    """The seconds after which a build of ``squares`` is refused, or ``None`` if it is not."""
    import pounce
    from discopt import _tape_build_cost

    monkeypatch.setattr(_tape_build_cost, "_seconds_per_square", lambda _pounce: 5e-8)
    begun = time.perf_counter()
    with _setup_clock.setup_clock(begun + left):
        try:
            _tape_build_cost.stop_if_too_slow(pounce, squares)
        except _setup_clock.SetupExpired:
            return time.perf_counter() - begun
    return None


def test_a_derivative_build_that_cannot_end_in_time_is_not_started(monkeypatch):
    """Nothing can interrupt it: ``min sum(exp(A @ x))`` of 1000 variables returned after
    40 s from ``time_limit=1``, whatever its ``solver=``."""
    from discopt import _tape_build_cost

    dense = 500 * 1000.0**2  # 25 s at the rate above
    assert _refused_after(monkeypatch, dense, left=5.0) is not None
    assert _refused_after(monkeypatch, dense, left=60.0) is None
    # What takes a moment always runs, so that a small model may find its point.
    assert _refused_after(monkeypatch, 1e6, left=0.0) is None
    _tape_build_cost.stop_if_too_slow(None, dense)  # no limit, no question


def test_the_dense_model_is_refused_at_once(monkeypatch):
    """The limit leaves time for all that comes before the derivatives: 0.5 s, and over 1 s,
    the limit this had, on CI's coverage lane."""
    import pounce
    from discopt import _tape_build_cost

    build, sizes, rates = pounce.build_nl_problem, [], []
    measure = _tape_build_cost._seconds_per_square

    def small_only(n, *args, **kwargs):
        sizes.append(n)
        if n >= 1000:  # 40 s
            raise RuntimeError("the build of the dense model has started")
        return build(n, *args, **kwargs)

    def at_least(module):
        rates.append(measure(module))
        return max(rates[-1], 6e-8)  # a fast machine would have the time

    monkeypatch.setattr(pounce, "build_nl_problem", small_only)
    monkeypatch.setattr(_tape_build_cost, "_seconds_per_square", at_least)
    begun = time.perf_counter()
    r = _dense_exp().solve(time_limit=10)
    assert time.perf_counter() - begun < 10  # and it does not wait for the limit
    assert max(sizes) == 200 and max(rates) > 0  # the machine's speed was measured
    assert r.status == "time_limit" and "derivative set-up" in r.algorithm_route


@pytest.mark.parametrize("power", ["square", "product"])
def test_dense_affine_forms_keep_their_trees(monkeypatch, power):
    """POUNCE tapes a square of a dense form 12 times faster while it holds the trees. The
    problem is the same."""
    import pounce
    from discopt import _tape_build_cost
    from discopt import _tape_nlp_evaluator as te

    r = np.random.default_rng(0)
    m = dm.Model("least_squares")
    x = m.continuous("x", shape=300, lb=-1, ub=1)
    left = np.round(r.normal(size=(20, 300)), 2) @ x
    m.minimize(dm.sum((left - 1) ** 2) if power == "square" else dm.sum(left * left[::-1]))

    kept = []
    real = pounce.build_nl_problem

    def build(*args, **kwargs):
        kept.append(kwargs.get("keep_expressions", True))
        return real(*args, **kwargs)

    monkeypatch.setattr(pounce, "build_nl_problem", build)
    assert te.TapeNLPEvaluator(m)._squares > _tape_build_cost.KEEP_TREES
    values = []
    for trees in (0.0, math.inf):
        monkeypatch.setattr(te, "KEEP_TREES", trees)
        ev = te.TapeNLPEvaluator(m)
        point = np.linspace(-1, 1, 300)
        values.append((ev.evaluate_objective(point), ev.evaluate_hessian_values(point, 1.0, [])))
    assert kept[0] is True
    if te.pounce_takes_keep_expressions():
        assert kept[1:] == [True, False]
    assert values[0][0] == values[1][0] and np.array_equal(values[0][1], values[1][1])


def test_the_entries_of_a_matrix_count_as_set_up():
    """``x @ Q @ x`` is a handful of nodes, so the clock took it for a small model, which it
    never stops: a convex QP in 2,500 variables returned 12 s after a limit of 2 s."""

    def check(n):
        m = _dense_quadratic(n)
        with _setup_clock.setup_clock(time.perf_counter() - 1.0):
            m._check_ownership(finite=True)

    check(40)
    with pytest.raises(_setup_clock.SetupExpired):
        check(120)


# ---------------------------------------------------------------- the engine's share


def test_the_qp_engine_gets_the_time_that_is_left(monkeypatch):
    """The convex QP route gave it no limit at all."""
    m = _dense_quadratic(20, convex=True)
    given = []

    def engine(**kwargs):
        given.append(kwargs["time_limit"])
        return QPResult(status=SolveStatus.TIME_LIMIT)

    r = sv._solve_qp_matrix(m, time.perf_counter() - 3.0, 10.0, engine, "test")
    assert 6.0 < given[0] <= 7.0 and r.status == "time_limit"
    # Nothing left: it is not called.
    r = sv._solve_qp_matrix(m, time.perf_counter() - 11.0, 10.0, engine, "test")
    assert len(given) == 1 and r.status == "time_limit" and r.x is None


@pytest.mark.parametrize(
    "options",
    [{}, {"solver": "mip-nlp", "mip_nlp_options": {"mip_nlp_profile": "shot"}}],
    ids=["default", "shot"],
)
def test_a_convex_qp_is_solved_under_the_limit(monkeypatch, options, python_routes):
    from discopt.solvers import qp_pounce

    given, real = [], qp_pounce.solve_qp

    def solve_qp(*args, **kwargs):
        given.append(kwargs.get("time_limit"))
        return real(*args, **kwargs)

    monkeypatch.setattr(qp_pounce, "solve_qp", solve_qp)
    r = _dense_quadratic(20, convex=True).solve(time_limit=30, **options)
    assert r.status == "optimal"
    assert given and all(t is not None and 0.0 < t <= 30.0 for t in given), given


# ---------------------------------------------------------------- reading the matrices


def _array_rows(seed, integer=False):
    """Rows of the shapes ``A @ x``, ``sum(y, axis)`` and differences of slices."""
    r = np.random.default_rng(seed)
    n = int(r.integers(2, 8))
    m = dm.Model("array_rows")
    x = m.continuous("x", shape=(n,), lb=-3, ub=5)
    y = m.integer("y", shape=(2, 3), lb=0, ub=4)
    z = m.binary("z")
    for _ in range(int(r.integers(1, 5))):
        k = int(r.integers(1, 5))
        a, b = r.normal(size=(k, n)) * (r.random((k, n)) < 0.6), r.normal(size=k)
        body = [
            a @ x,
            a @ x + z * b,
            3 * (a @ x) - 2.0,
            dm.sum(y, axis=0) * r.normal(size=3),
            x[: n - 1] - x[1:] * 0.3 + z,
            dm.sum(r.normal(size=n) * x) + y[1, 2] / 3,
        ][int(r.integers(6))]
        rhs = float(r.normal())
        m.subject_to([body <= rhs, body >= rhs, body == rhs][int(r.integers(3))])
    goal = dm.sum(r.normal(size=n) * x) + 0.1 * z + dm.sum(y) + 0.7
    (m.minimize if seed % 2 else m.maximize)(goal)
    return m


@pytest.mark.parametrize("for_qp", [False, True])
def test_the_sparse_walk_reads_the_rows_of_the_tape(for_qp):
    """It is asked first now (0.1 s against 2 s for 300 dense rows of 3,000 columns), so it
    has to give the same problem."""
    rows = 0
    for seed in range(40):
        m = _array_rows(seed)
        walk = pc._extract_lp_data_vectorized(m, for_qp=for_qp)
        tape = pc._extract_lp_data_tape(m, for_qp=for_qp)
        assert walk is not None and tape is not None
        for name in ("c", "b_eq", "x_l", "x_u", "row_sense"):
            assert np.array_equal(np.asarray(getattr(walk, name)), np.asarray(getattr(tape, name)))
        assert np.array_equal(pc.dense_A(walk.A_eq), pc.dense_A(tape.A_eq))
        assert walk.obj_const == tape.obj_const
        rows += walk.b_eq.shape[0]
    assert rows > 100


def test_a_quadratic_goal_with_array_rows_needs_no_derivatives(monkeypatch):
    """The arena reads ``A @ x <= b`` as one scalar row and declines it, which sent the whole
    QP to the tape, and past its node budget to JAX."""
    m = _dense_quadratic(30)
    expected = pc._extract_qp_data_autodiff(m)

    def declined(*args, **kwargs):
        raise AssertionError("the slow reading ran")

    monkeypatch.setattr(pc, "_extract_qp_data_autodiff", declined)
    data = pc.extract_qp_data(m)
    assert np.allclose(pc.dense_Q(data.Q), pc.dense_Q(expected.Q), rtol=1e-14, atol=1e-14)
    assert np.array_equal(pc.dense_A(data.A_eq), pc.dense_A(expected.A_eq))
    assert np.array_equal(data.b_eq, expected.b_eq) and np.array_equal(data.x_u, expected.x_u)


def test_the_reading_of_a_dense_objective_ends_with_the_time(monkeypatch):
    """1.7 s for 2,500 columns, in one call into Rust."""
    from discopt._repr_cache import readonly_model_repr

    arena = readonly_model_repr(_dense_quadratic(200))
    whole = arena.objective_quadratic_form()
    assert arena.objective_quadratic_form(time_limit_s=60.0) == whole
    with pytest.raises(TimeoutError):
        arena.objective_quadratic_form(time_limit_s=0.0)

    m = _dense_quadratic(200)
    past = time.perf_counter() - 1.0
    # A small model is read whatever the clock says.
    with _setup_clock.setup_clock(past):
        assert pc._objective_quadratic_form(m, arena) == whole
    monkeypatch.setattr(pc, "_QUICK_READ_S", 0.0)
    m = _dense_quadratic(200)
    with pytest.raises(_setup_clock.SetupExpired), _setup_clock.setup_clock(past):
        pc._objective_quadratic_form(m, arena)
    assert pc._objective_quadratic_form(m, arena) == whole  # the expiry was not kept


@pytest.mark.parametrize("method", ["oa", "goa", "fp", "ecp", "lp_nlp_bb"])
def test_a_mip_nlp_method_reads_the_class_of_the_model_under_its_limit(monkeypatch, method):
    from discopt.solvers.mip_nlp import solve_mip_nlp

    monkeypatch.setattr(pc, "_QUICK_READ_S", 0.0)
    r = solve_mip_nlp(_dense_quadratic(200, convex=True), method=method, time_limit=0.0)
    assert r.status == "time_limit" and r.x is None and r.bound is None
    assert r.mip_nlp_trace["method"] == method and not r.gap_certified


def test_a_model_without_a_bound_is_read_again_for_a_moment_only(monkeypatch):
    """The warning names a cause, which differs for a linear model."""
    from discopt.modeling import core

    monkeypatch.setattr(pc, "_QUICK_READ_S", 0.0)
    m = _dense_quadratic(200)
    assert not core._is_linear_model(m)
    x = m._variables[0]
    m.minimize(dm.sum(x))
    assert core._is_linear_model(m)


@pytest.mark.parametrize("solver", ["amp", "goa"])
def test_the_convexity_of_the_rows_has_the_deadline_of_the_solve(monkeypatch, solver):
    """6 to 13 s for the rows of casctanks, whatever the limit."""
    from discopt._relax import convexity
    from discopt.solvers import amp

    given, real = [], convexity.classify_oa_cut_convexity

    def classify(model, *args, deadline=None, **kwargs):
        given.append((deadline, time.perf_counter(), _setup_clock.remaining()))
        return real(model, *args, deadline=deadline, **kwargs)

    monkeypatch.setattr(convexity, "classify_oa_cut_convexity", classify)
    monkeypatch.setattr(amp, "classify_oa_cut_convexity", classify, raising=False)
    options = {"solver": "amp"} if solver == "amp" else _GOA
    begun = time.perf_counter()
    _waves(4).solve(time_limit=3.0, **options)
    deadline, asked, left = given[0]
    assert begun < deadline <= asked + 3.0  # the solve began before it asked
    assert solver == "amp" or 0.0 < left <= 3.0


@pytest.mark.parametrize("solver", ["amp", "nlp_bb"])
def test_the_class_of_the_whole_model_has_the_deadline_of_the_solve(monkeypatch, solver):
    """Half of the 1.6 s that AMP took at 0.1 s for a dense quadratic of 1,000 variables."""
    from discopt._relax import convexity

    given, real = [], convexity.classify_model

    def classify(model, *args, deadline=None, **kwargs):
        given.append((deadline, time.perf_counter()))
        return real(model, *args, deadline=deadline, **kwargs)

    monkeypatch.setattr(convexity, "classify_model", classify)
    if solver == "amp":
        _waves(4).solve(solver="amp", time_limit=3.0)
    else:  # the model that is classified is the one that the disjunctions were lowered to
        _choices_of_a_gdp(3).solve(nlp_bb=True, time_limit=3.0)
    assert given and all(d is not None and d <= asked + 3.0 for d, asked in given)


def test_a_kept_proof_is_for_the_matrix_as_it_was():
    """The proof that ``x @ Q @ x`` is convex is kept on the matrix, not past a change of it."""
    from discopt._relax.convexity.rules import Curvature, classify_expr

    m = dm.Model("m")
    x = m.continuous("x", shape=2, lb=-1, ub=1)
    form = x @ np.array([[2.0, 0.0], [0.0, 1.0]]) @ x
    assert [classify_expr(form, m) for _ in range(2)] == [Curvature.CONVEX] * 2
    form.left.right.value[1, 1] = -1.0
    assert classify_expr(form, m) == Curvature.UNKNOWN
    form.left.right.value[0, 0] = -2.0
    assert classify_expr(form, m) == Curvature.CONCAVE


# ---------------------------------------------------------------- walks that found nothing


def test_no_binary_no_scan_for_products_of_binaries(monkeypatch):
    """30 s for a dense quadratic in 2,500 continuous variables."""
    from discopt._relax import binary_multilinear_reform as reform

    scans, real = [], reform._witness_scan
    monkeypatch.setattr(reform, "_witness_scan", lambda *args: scans.append(1) or real(*args))
    m = dm.Model("m")
    x = m.continuous("x", shape=3, lb=0, ub=1)
    y = m.integer("y", lb=2, ub=9)
    m.minimize(x[0] * x[1] * x[2] * y)
    assert not reform.has_binary_multilinear_work(m) and not scans

    m = dm.Model("m")
    b = m.integer("b", shape=3, lb=0, ub=1)  # binary by its box
    m.minimize(b[0] * b[1] * b[2])
    assert reform.has_binary_multilinear_work(m) and scans


def test_an_exact_proof_past_its_budget_does_not_start(monkeypatch):
    """The first pivot of a dense matrix is over it; turning the entries into fractions took
    8 s for 2,500 rows."""
    from discopt._relax.convexity import eigenvalue

    dense = np.ones((40, 40)) + 40.0 * np.eye(40)
    assert eigenvalue.exact_psd(dense) is True
    monkeypatch.setattr(fractions, "Fraction", None)  # converts nothing
    assert eigenvalue.exact_psd(dense, budget=100) is None
    dense[3, 3] = -1.0
    assert eigenvalue.exact_psd(dense, budget=100) is False


def test_a_shared_node_is_classified_once_and_the_answer_is_kept(monkeypatch):
    from discopt._relax import term_classifier as tc

    monkeypatch.setenv("DISCOPT_NATIVE_TERM_CLASSIFIER", "0")
    m = dm.Model("m")
    x = m.continuous("x", shape=2, lb=1, ub=2)
    wave = dm.sin(x[0] * x[1])
    m.minimize(dm.sum([wave * float(k) for k in range(1, 6)]))
    first = tc.classify_nonlinear_terms(m)
    assert sum(node is wave for node in first.general_nl) == 1
    assert tc.classify_nonlinear_terms(m) is first
    m.subject_to(x[0] * x[1] <= 3)
    again = tc.classify_nonlinear_terms(m)
    assert again is not first and tc.classify_nonlinear_terms(m) is again


def test_the_classification_stops_at_its_deadline():
    from discopt._relax import term_classifier as tc
    from discopt._relax.presolve_deadline import WalkDeadlineReached

    with pytest.raises(WalkDeadlineReached):
        tc.classify_nonlinear_terms(_waves(200), abort_deadline=time.perf_counter() - 1.0)


# ---------------------------------------------------------------- the relaxation


def _built(m):
    from discopt._relax.uniform_relax import build_uniform_relaxation

    return build_uniform_relaxation(m)


@pytest.mark.parametrize(
    "a, b, indefinite",
    [
        ([1.0, 2.0], [3.0, -1.0], True),
        ([1.0, 2.0], [2.0, 4.0], False),  # parallel: a square
        ([1.0, 2.0], [-1.0, -2.0], False),
        ([1.0, 0.0], [0.0, 1.0], True),
        ([1e-9, 0.0], [0.0, 1e-9], False),  # within the proof's tolerance
    ],
)
def test_products_of_affine_forms_without_curvature(monkeypatch, a, b, indefinite):
    """Skipping the proof of a curvature that is not there: 9 of the 11.5 s of a build."""
    from discopt._relax import uniform_relax as ur

    seen, real = [], ur._Builder._indefinite_affine_product

    def judged(self, node):
        seen.append(real(self, node))
        return seen[-1]

    monkeypatch.setattr(ur._Builder, "_indefinite_affine_product", judged)
    m = dm.Model("m")
    x = m.continuous("x", shape=2, lb=-1, ub=2)
    y = m.continuous("y", lb=-50, ub=50)
    left = a[0] * x[0] + a[1] * x[1] + 1.0
    right = b[0] * x[0] + b[1] * x[1] - 3.0
    m.subject_to(dm.exp(left * right / 10.0) <= y)
    m.minimize(y)
    _built(m)
    assert set(seen) <= {indefinite}
    hess = np.outer(a, b) + np.outer(b, a)
    low, high = np.linalg.eigvalsh(hess)
    assert indefinite is bool(low < -1e-8 and high > 1e-8)


# ---------------------------------------------------------------- AMP


def _partitioned_milp(monkeypatch, results, **options):
    """``_solve_milp_with_oa_recovery`` with relaxations that end as ``results`` say; the
    result, and whether each relaxation had a partition."""
    from discopt._relax import milp_relaxation as mr
    from discopt._relax.discretization import initialize_partitions
    from discopt.solvers import amp

    left, had = list(results), []

    class Relaxation:
        def solve(self, **kwargs):
            return left.pop(0)

    def build(model, terms, partition, *args, **kwargs):
        had.append(bool(partition.partitions))
        return Relaxation(), {}

    monkeypatch.setattr(mr, "build_milp_relaxation", build)
    out = amp._solve_milp_with_oa_recovery(
        model=None,
        terms=None,
        disc_state=initialize_partitions([0], lb=[0.0], ub=[1.0], n_init=2),
        incumbent=None,
        oa_cuts=None,
        time_limit=10.0,
        gap_tolerance=1e-4,
        convhull_formulation="disaggregated",
        convhull_ebd=False,
        convhull_ebd_encoding="gray",
        **options,
    )
    return out[0], had


def test_amp_falls_back_to_the_relaxation_without_its_partition(monkeypatch):
    """A partitioned MILP that ends without a bound left AMP without one at all."""
    from discopt._relax.milp_relaxation import MilpRelaxationResult as Result

    late, plain = Result(status="time_limit"), Result(status="optimal", bound=-3.0)
    out, had = _partitioned_milp(monkeypatch, [late, plain], need_bound=True)
    assert out is plain and had == [True, False]
    # A bound that is there, or that nobody needs, is not looked for.
    out, had = _partitioned_milp(monkeypatch, [late], need_bound=False)
    assert out is late and had == [True]
    out, had = _partitioned_milp(monkeypatch, [plain], need_bound=True)
    assert out is plain and had == [True]
    # Past the deadline nothing is solved.
    out, had = _partitioned_milp(
        monkeypatch, [], need_bound=True, deadline=time.perf_counter() - 1.0
    )
    assert out.status == "time_limit" and out.bound is None


def test_amp_keeps_a_feasible_start_when_its_time_ends_in_the_set_up(monkeypatch):
    from discopt._relax import term_classifier as tc
    from discopt._relax.presolve_deadline import WalkDeadlineReached

    def late(model, abort_deadline=None):
        assert abort_deadline is not None
        raise WalkDeadlineReached("late")

    m = _dense_quadratic(20)
    x = m._variables[0]
    monkeypatch.setattr(tc, "classify_nonlinear_terms", late)
    r = m.solve(solver="amp", time_limit=20, initial_solution={x: np.zeros(20)})
    assert r.status == "feasible" and r.objective == 0.0 and not r.gap_certified
    assert m.solve(solver="amp", time_limit=20).status == "time_limit"


@pytest.mark.parametrize(
    "left, right, partitioned, gridded",
    [
        ([0], [1], 9, [0, 1]),
        ([0], [1, 2, 3], 9, [0, 1, 2, 3]),
        ([1, 2, 3], [0], 9, [0, 1, 2, 3]),
        ([0], range(9), 9, [0]),  # 512 cells for the second factor, and 144 allowed
        (range(1, 9), range(9), 9, range(1, 8)),  # neither fits: as many columns as do
        ([8], [0, 1], 2, [0, 1]),  # only the longer one can be refined
        ([0, 8], [1, 2], 3, [1, 2]),  # a part of the second factor adds little
    ],
)
def test_a_product_is_gridded_over_a_factor_only_if_all_of_it_fits(
    left, right, partitioned, gridded
):
    """A dense quadratic had 28,800 cells over some columns of each long factor, and AMP no
    bound. Only the shortest factor is too little: twice the time for two variables."""
    from types import SimpleNamespace

    from discopt._relax.uniform_relax import _linform_product_axes

    box = SimpleNamespace(n_orig=9, col_lb=[0.0] * 9, col_ub=[1.0] * 9, integrality=[False] * 9)
    parts = {v: [0.0, 0.5, 1.0] for v in range(partitioned)}
    axes = _linform_product_axes(box, dict.fromkeys(left, 1.0), dict.fromkeys(right, 2.0), parts)
    assert sorted(v for v, _ in axes) == list(gridded)
    assert all(intervals == [(0.0, 0.5), (0.5, 1.0)] for _, intervals in axes)


# ---------------------------------------------------------------- the partition's cover


def test_the_cover_is_greedy_or_everything_once_the_time_is_over(monkeypatch):
    from discopt._relax import deadline, partition_selection
    from discopt.solvers import lp_backend

    given, real = [], lp_backend.get_milp_solver()

    def solver(*args, **kwargs):
        def run(**problem):
            given.append(problem["time_limit"])
            return real(**problem)

        return run

    monkeypatch.setattr(lp_backend, "get_milp_solver", solver)
    path = [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert partition_selection._solve_vertex_cover_milp([0, 1, 2, 3, 4], path) == [1, 3]
    with deadline.deadline_scope(5.0):
        partition_selection._solve_vertex_cover_milp([0, 1, 2, 3, 4], path)
    assert given[0] == 30.0 and 0.0 < given[1] <= 5.0
    with deadline.deadline_scope(0.0):
        cover = partition_selection._solve_vertex_cover_milp([0, 1, 2, 3, 4], path)
    assert cover == [0, 1, 2, 3, 4] and len(given) == 2


@pytest.mark.parametrize("weighted", [False, True])
def test_the_greedy_cover_takes_the_variable_with_the_most_terms(weighted):
    """It counted every term for every variable at every step: 3 s for 40,000 terms."""
    from discopt._relax.partition_selection import _greedy_vertex_cover

    def by_definition(candidates, terms, weights):
        open_, picked = [set(t) for t in terms], []
        while True:
            score = {
                v: sum(v in t for t in open_)
                * (1.0 if weights is None else max(abs(weights.get(v, 0.0)), 1e-6))
                for v in candidates
            }
            best = max(candidates, key=lambda v: score[v])
            if score[best] <= 0.0:
                return picked
            picked.append(best)
            open_ = [t for t in open_ if best not in t]

    r = np.random.default_rng(0)
    for _ in range(60):
        n = int(r.integers(2, 12))
        candidates = [int(v) for v in r.permutation(n)]
        terms = [
            tuple(int(v) for v in r.integers(0, n + 2, int(r.integers(1, 4))))
            for _ in range(int(r.integers(1, 30)))
        ]
        weights = {v: float(r.choice([0.0, 0.5, 1.0, -2.0])) for v in range(n)}
        weights = weights if weighted else None
        assert _greedy_vertex_cover(candidates, terms, weights) == by_definition(
            candidates, terms, weights
        )


# ---------------------------------------------------------------- direct search


def test_the_polish_without_derivatives_ends_with_the_solve():
    """SciPy's Powell has no time limit, and 1,000 variables are 200,000 evaluations."""
    from discopt.solvers import direct

    seen = []

    def oracle(x):
        seen.append(x)
        return float(np.sum((x - 0.3) ** 2)), 0.0

    def polish(left):
        seen.clear()
        search = direct._DirectSearch(np.zeros(3), np.ones(3), integer_mask=np.zeros(3, dtype=bool))
        direct._refine_derivative_free(
            search, oracle, np.full(3, 0.9), 2000, time.perf_counter() + left
        )
        assert search.stats.local_failures == 0
        return search.best_feasible_value

    assert polish(60.0) < 1e-8 and seen
    assert polish(-1.0) is None and not seen


# ---------------------------------------------------------------- signomials


def test_the_root_of_the_signomial_search_ends_with_the_time(monkeypatch):
    """Eight local solves, and two for each bound of each variable, before the first look at
    the clock. A bound needs none of them."""
    import scipy.optimize
    from discopt._relax.convexity import signomial_global as sg

    m = dm.Model("m")
    x = m.continuous("x", shape=2, lb=1, ub=4)
    m.minimize(x[0] ** 2 * x[1] - 5 * x[0] * x[1] ** 0.5 + 3 / x[1])
    m.subject_to(x[0] * x[1] - 0.5 * x[0] ** 2 <= 3)
    full = sg.solve_signomial_global(m, time_limit=60.0)
    assert full.status == "optimal"

    evaluations, real = [], scipy.optimize.minimize

    def minimize(fun, *args, **kwargs):
        def counted(u, *more):
            value = fun(u, *more)
            evaluations.append(1)
            return value

        return real(counted, *args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "minimize", minimize)
    late = sg.solve_signomial_global(m, time_limit=-1.0)
    assert late.status == "time_limit" and late.objective is None and not late.gap_certified
    found = sg.classify_signomial_global(m)
    goal, rows = sg._pack(found.terms), [sg._pack(t) for t in found.constraint_terms]
    box = found.u_lb, found.u_ub
    bound, _ = sg._constrained_node_bound(goal, rows, *box, tighten=True, late=lambda: True)
    assert math.isfinite(bound) and bound <= full.objective + 1e-6
    tight = sg._obbt_tighten(goal, rows, *box, math.inf, rounds=8, late=lambda: True)
    assert np.array_equal(tight, box)
    assert not evaluations
    sg.solve_signomial_global(m, time_limit=60.0)
    assert evaluations  # the count counts


# ---------------------------------------------------------------- generalized disjunctions


def _choices_of_a_gdp(n):
    """``2**n`` configurations, and every other one is refuted by the logic."""
    m = dm.Model("choices")
    x = m.continuous("x", lb=0, ub=10)
    d = [m.either_or([[x >= k / n], [x <= 10 - k / n]], name=f"d{k}") for k in range(n)]
    m.logical(d[0].indicators[0].implies(d[1].indicators[1]))
    m.minimize((x - 4.5) ** 2)
    return m


class _Ticks:
    """A clock that a reading moves by one."""

    def __init__(self):
        self.now = 0

    def __call__(self):
        self.now += 1
        return float(self.now)


def test_the_count_of_the_configurations_ends_with_the_time():
    """14.95 s at a limit of 1 s, then the refusal. Not counted, they are not too many."""
    clock, options = _Ticks(), {"max_configurations": 300_000}
    run = Enumerate(_choices_of_a_gdp(30), time_limit=1000, clock=clock, **options)
    assert run.n_configurations is None and 1000 < clock.now < 1100
    r = run.run()
    assert (r.status, r.bound, r.gap_certified) == ("time_limit", None, False)
    assert r.solver_stats["n_configurations"] is None
    with pytest.raises(ValueError, match="more than max_configurations=100 "):
        _choices_of_a_gdp(30).solve(
            gdp_method="enumerate", time_limit=30, gdp_options={"max_configurations": 100}
        )


@pytest.mark.parametrize("solved", [0, 1])
def test_a_walk_over_the_configurations_that_ends_early_proves_nothing(solved):
    """Read as "there are no more", it would certify the best of the ones solved."""
    now = [0.0]
    run = Enumerate(_choices_of_a_gdp(3), time_limit=60, clock=lambda: now[0])
    assert run.n_configurations == 6
    for _ in range(solved):
        assert run.iterate()
    now[0] = 61.0
    assert not run.iterate()
    run.stop_reason = run.stop_detail
    r = run.result()
    assert r.status == ("feasible" if solved else "time_limit")
    assert r.bound is None and not r.gap_certified


def test_the_choices_of_an_or_are_made_one_at_a_time():
    """An OR of 40 disjuncts has ``2**40 - 1`` of them."""
    m = dm.Model("or")
    x = m.continuous("x", lb=0, ub=10)
    m.either_or([[x >= k / 40] for k in range(40)], name="d", semantics="or")
    m.minimize(x)
    clock = _Ticks()
    assert Enumerate(m, time_limit=1000, clock=clock).run().status == "time_limit"
    assert 1000 < clock.now < 1100


# ---------------------------------------------------------------- wide rows


@pytest.mark.parametrize("options", [dict(solver="amp"), _GOA, dict(presolve=False)])
def test_a_matrix_row_of_a_thousand_columns_is_no_deep_expression(options):
    """``A @ x`` was written out as a chain of 1,200 additions: ``RecursionError``."""
    r = np.random.default_rng(0)
    m = dm.Model("wide")
    x, y = m.continuous("x", shape=1200, lb=0, ub=1), m.continuous("y", shape=2, lb=0, ub=1)
    m.minimize(y @ np.array([[1.0, -2.0], [-2.0, 1.0]]) @ y)
    m.subject_to(np.round(r.uniform(0, 1, (3, 1200)), 2) @ x - dm.sum(y) <= -1.5)
    out = m.solve(time_limit=8.0, **options)
    assert out.objective == pytest.approx(-2.0, abs=1e-4)


def test_an_element_of_a_matrix_product_keeps_the_order_of_its_terms():
    from discopt._relax.scalarize import scalar_elements

    m = dm.Model("m")
    x = m.continuous("x", shape=1000)
    (row,) = scalar_elements(np.arange(1.0, 1001.0).reshape(1, 1000) @ x)
    terms, stack, deepest = [], [(row, 0)], 0
    while stack:
        node, depth = stack.pop()
        deepest = max(deepest, depth)
        if node.op == "+":
            stack += [(node.right, depth + 1), (node.left, depth + 1)]
        else:
            terms.append(float(node.left.value))
    assert terms == list(range(1, 1001)) and deepest == 10


# ------------------------------------------------- products with integer factors


def test_a_shared_subexpression_is_looked_at_once(monkeypatch):
    """The search for ``integer * variable`` walked a shared subexpression again at every
    reference: 15.8 million visits, 5 s, for the model of a surrogate's next point."""
    import discopt._relax.integer_product_reform as ipr

    m = dm.Model("shared")
    k, x = m.integer("k", lb=0, ub=5), m.continuous("x", lb=0, ub=1)
    e = k * x
    for _ in range(16):
        e = dm.exp(e) + e
    m.minimize(e)
    calls = []
    factors = ipr._collect_mul_factors
    monkeypatch.setattr(ipr, "_collect_mul_factors", lambda p: calls.append(0) or factors(p))
    assert ipr._participation(m, frozenset()) == {(k._index, 0): 2**16}
    assert ipr.has_integer_product_work(m) and not ipr.has_integer_multilinear_work(m)
    assert len(calls) < 1000


def test_the_search_for_integer_products_has_the_clock_inside_a_body():
    from discopt._relax.integer_product_reform import has_nonconvex_integer_bilinear

    m = dm.Model("long")
    k, x = m.integer("k", lb=0, ub=5), m.continuous("x", shape=6000, lb=0, ub=1)
    m.minimize(dm.sum([dm.exp(x[i]) for i in range(6000)]) + k * x[0])
    asked = []
    assert has_nonconvex_integer_bilinear(m, lambda: bool(asked.append(0)))
    in_all = len(asked)
    asked.clear()
    assert not has_nonconvex_integer_bilinear(m, lambda: asked.append(0) or len(asked) == in_all)
    assert in_all > 2


def test_a_rewrite_that_is_too_large_stops_when_that_is_certain(monkeypatch):
    """It was finished first and then discarded: 23 s on the two variables of st_e36."""
    from discopt._relax.integer_product_reform import _Expander, reformulate_integer_bilinear

    m = dm.Model("large")
    k, x = m.integer("k", shape=40, lb=0, ub=100), m.continuous("x", shape=40, lb=0, ub=1)
    m.minimize(dm.sum([k[i] * x[j] for i in range(40) for j in range(40)]))
    made = []
    product = _Expander.bigm_product
    monkeypatch.setattr(_Expander, "bigm_product", lambda *a: made.append(0) or product(*a))
    assert reformulate_integer_bilinear(m) is m
    assert 900 < len(made) < 1100  # of 11,200


def test_a_reformulation_that_cannot_be_read_in_time_is_not_shown_linear():
    from discopt.solver import _shown_linear

    m = dm.Model("linear")
    x = m.continuous("x", shape=3, lb=0, ub=1)
    m.minimize(dm.sum(x))
    assert not _shown_linear(m, time.perf_counter() - 1.0)
    assert _shown_linear(m, time.perf_counter() + 60.0)
