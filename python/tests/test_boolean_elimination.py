"""Exact Boolean polynomial minimization by variable elimination.

The route (``discopt/_boolean_elimination.py``, ``DISCOPT_BOOLEAN_ELIMINATION``) either
returns an exact, verified optimum or declines. These tests check the elimination
kernel against brute-force enumeration, the model capture against an independent
evaluation of the model at every vertex, the senses of the objective-variable row,
the declines, and the solve entry point with the flag on and off.
"""

from __future__ import annotations

import itertools
import random
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _boolean_elimination as be


def _value(terms, y):
    return sum(c for m, c in terms.items() if all(y[i] for i in m))


def _brute(terms, n):
    return min(_value(terms, y) for y in itertools.product((0, 1), repeat=n))


def _random_terms(rng, n, count, degree, scale=9):
    terms: dict = {}
    for _ in range(count):
        m = frozenset(rng.sample(range(n), rng.randint(1, min(degree, n))))
        terms[m] = terms.get(m, 0) + rng.randint(-scale, scale)
    return {m: c for m, c in terms.items() if c}


def _symmetrize(terms):
    """``p(y) + p(1 - y)``, which is invariant under complementing every bit."""
    out: dict = {}
    for m, c in terms.items():
        items = sorted(m)
        for mask in range(1 << len(items)):
            sub = frozenset(items[i] for i in range(len(items)) if mask >> i & 1)
            out[sub] = out.get(sub, 0) + (c if len(sub) % 2 == 0 else -c)
        out[m] = out.get(m, 0) + c
    return {m: c for m, c in out.items() if m and c}


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_kernel_matches_brute_force_on_random_polynomials():
    rng = random.Random(20261218)
    checked = 0
    for _ in range(300):
        n = rng.randint(1, 10)
        terms = _random_terms(rng, n, rng.randint(0, 25), 4)
        result = be.minimize(terms, n)
        assert result.value == _brute(terms, n)
        assert _value(terms, result.y) == result.value
        checked += 1
    assert checked == 300


@pytest.mark.unit
def test_every_elimination_order_gives_the_same_minimum():
    rng = random.Random(7)
    for _ in range(60):
        n = rng.randint(2, 8)
        terms = _random_terms(rng, n, 15, 3)
        want = _brute(terms, n)
        for _ in range(4):
            order = list(range(n))
            rng.shuffle(order)
            assert be.minimize(terms, n, order=order).value == want


@pytest.mark.unit
def test_flip_symmetry_is_detected_exactly():
    rng = random.Random(3)
    for _ in range(40):
        n = rng.randint(2, 7)
        terms = _random_terms(rng, n, 10, 4)
        sym = _symmetrize(terms)
        if sym:
            assert be._flip_symmetric(sym)
    # x0 alone is not symmetric; x0*x1 - x0/2 - x1/2 (times 2) is.
    assert not be._flip_symmetric({frozenset({0}): 1})
    assert be._flip_symmetric({frozenset({0, 1}): 2, frozenset({0}): -1, frozenset({1}): -1})


@pytest.mark.unit
def test_wide_graph_declines_before_building_tables():
    n = 40
    complete = {frozenset({i, j}): 1 for i in range(n) for j in range(i + 1, n)}
    with pytest.raises(be.Decline, match="width"):
        be.minimize(complete, n)


@pytest.mark.unit
def test_huge_coefficients_decline_instead_of_overflowing():
    with pytest.raises(be.Decline, match="int64"):
        be.minimize({frozenset({0}): 1 << 62, frozenset({1}): 1}, 2)


@pytest.mark.unit
def test_chain_of_layers_gets_a_narrow_order():
    # A long ladder: two rails coupled rung by rung. Min-fill or the layered order
    # must find width 2 or 3; the kernel must agree with brute force on a short one.
    rng = random.Random(11)
    n_rungs = 200
    terms = {}
    for r in range(n_rungs):
        a, b = 2 * r, 2 * r + 1
        terms[frozenset({a, b})] = rng.randint(-5, 5) or 1
        if r + 1 < n_rungs:
            terms[frozenset({a, a + 2})] = rng.randint(-5, 5) or 1
            terms[frozenset({b, b + 2})] = rng.randint(-5, 5) or 1
    result = be.minimize(terms, 2 * n_rungs)
    assert result.width <= 3
    assert _value(terms, result.y) == result.value


# ---------------------------------------------------------------------------
# Model capture and the route
# ---------------------------------------------------------------------------


def _enumerate_model(model, xs, f):
    """Minimum (or maximum) of ``f(values)`` over every 0/1 assignment of ``xs``."""
    vals = [f(y) for y in itertools.product((0, 1), repeat=len(xs))]
    return vals


@pytest.mark.unit
@pytest.mark.parametrize("sense", ["min", "max"])
def test_route_solves_a_polynomial_objective_exactly(sense):
    rng = random.Random(5 if sense == "min" else 6)
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(6)]
    coeffs = [
        (rng.choice([-3, -1.5, 2, 0.25, 4]), rng.sample(range(6), rng.randint(1, 3)))
        for _ in range(10)
    ]
    expr = 0
    for c, idx in coeffs:
        term = c
        for i in idx:
            term = term * x[i]
        expr = expr + term
    (m.minimize if sense == "min" else m.maximize)(expr + 1.25)

    def f(y):
        return 1.25 + sum(c * np.prod([y[i] for i in idx]) for c, idx in coeffs)

    vals = _enumerate_model(m, x, f)
    want = min(vals) if sense == "min" else max(vals)
    r = be.solve(m, time_limit=30)
    assert r is not None and r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(want, abs=1e-12)
    if sense == "min":
        assert r.bound <= want
    else:
        assert r.bound >= want


@pytest.mark.unit
@pytest.mark.parametrize(
    "sense_name, expect_solve",
    [
        ("min_ge", True),  # min t, t >= p(x): binds
        ("min_eq", True),  # min t, t == p(x)
        ("min_le", False),  # min t, t <= p(x): t unbounded below, must decline
        ("max_le", True),  # max t, t <= p(x): binds
        ("max_ge", False),
    ],
)
def test_objective_variable_row_senses(sense_name, expect_solve):
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(4)]
    t = m.continuous("t", lb=-np.inf, ub=np.inf)
    p = 3 * x[0] * x[1] - 2 * x[1] * x[2] * x[3] + x[2] - 4 * x[0] * x[3] + 0.5
    if sense_name == "min_ge":
        m.subject_to(t >= p)
        m.minimize(t)
    elif sense_name == "min_eq":
        m.subject_to(t == p)
        m.minimize(t)
    elif sense_name == "min_le":
        m.subject_to(t <= p)
        m.minimize(t)
    elif sense_name == "max_le":
        m.subject_to(t <= p)
        m.maximize(t)
    else:
        m.subject_to(t >= p)
        m.maximize(t)

    def f(y):
        return 3 * y[0] * y[1] - 2 * y[1] * y[2] * y[3] + y[2] - 4 * y[0] * y[3] + 0.5

    vals = [f(y) for y in itertools.product((0, 1), repeat=4)]
    r = be.solve(m, time_limit=30)
    if not expect_solve:
        assert r is None
        return
    assert r is not None and r.status == "optimal"
    want = min(vals) if sense_name.startswith("min") else max(vals)
    assert r.objective == pytest.approx(want, abs=1e-12)
    assert float(np.asarray(r.x["t"])) == pytest.approx(want, abs=1e-12)


@pytest.mark.unit
def test_bounded_continuous_multilinear_variable_takes_a_vertex():
    m = dm.Model()
    b = m.binary("b")
    z = m.continuous("z", lb=-2.0, ub=3.0)
    w = m.continuous("w", lb=0.5, ub=1.5)
    # multilinear in z and w; optimum at a vertex of the box
    m.minimize(z * w - 4 * b * z + b * w + 2 * b)
    best = min(
        zz * ww - 4 * bb * zz + bb * ww + 2 * bb
        for bb in (0, 1)
        for zz in (-2.0, 3.0)
        for ww in (0.5, 1.5)
    )
    r = be.solve(m, time_limit=30)
    assert r is not None
    assert r.objective == pytest.approx(best, abs=1e-12)


@pytest.mark.unit
def test_declines_out_of_scope_models():
    # a constraint beyond the objective row
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(3)]
    m.subject_to(x[0] + x[1] <= 1)
    m.minimize(x[0] * x[1] - x[2])
    assert be.solve(m, time_limit=10) is None
    # a squared continuous variable is not multilinear
    m = dm.Model()
    z = m.continuous("z", lb=-1.0, ub=1.0)
    b = m.binary("b")
    m.minimize(z * z + b)
    assert be.solve(m, time_limit=10) is None
    # a general integer variable
    m = dm.Model()
    k = m.integer("k", lb=0, ub=5)
    b = m.binary("b")
    m.minimize(k * b)
    assert be.solve(m, time_limit=10) is None
    # an unbounded continuous variable read by the objective
    m = dm.Model()
    z = m.continuous("z", lb=0.0, ub=np.inf)
    b = m.binary("b")
    m.minimize(z * b)
    assert be.solve(m, time_limit=10) is None
    # a transcendental function
    m = dm.Model()
    b = m.binary("b")
    m.minimize(dm.exp(b))
    assert be.solve(m, time_limit=10) is None


@pytest.mark.unit
def test_flip_symmetric_model_and_unread_variables():
    m = dm.Model()
    x = [m.binary(f"x{i}") for i in range(5)]
    spare = m.binary("spare")  # read nowhere: any value is optimal
    free = m.continuous("free", lb=-np.inf, ub=np.inf)  # likewise
    # sum of (2x_i - 1)(2x_j - 1) on a cycle: invariant under complementing all
    s = [2 * xi - 1 for xi in x]
    m.minimize(s[0] * s[1] + s[1] * s[2] + s[2] * s[3] + s[3] * s[4] + s[4] * s[0])
    r = be.solve(m, time_limit=10)
    assert r is not None and r.status == "optimal"
    # odd cycle: one frustrated edge, minimum -5 + 2 = -3
    assert r.objective == pytest.approx(-3.0)
    assert float(np.asarray(r.x["spare"])) in (0.0, 1.0)
    assert np.isfinite(float(np.asarray(r.x["free"])))
    del spare, free


@pytest.mark.usefixtures("python_routes")
@pytest.mark.smoke
def test_solve_entry_point_respects_the_flag(monkeypatch):
    def build():
        m = dm.Model()
        x = [m.binary(f"x{i}") for i in range(8)]
        expr = 0
        for i in range(8):
            expr = expr + (2 * x[i] - 1) * (2 * x[(i + 1) % 8] - 1) * (i % 3 - 1)
        m.minimize(expr + x[0] * x[3] * x[5])
        return m

    monkeypatch.setenv("DISCOPT_BOOLEAN_ELIMINATION", "1")
    r_on = build().solve(time_limit=60)
    assert r_on.status == "optimal" and r_on.gap_certified
    assert "boolean-elimination" in (r_on.algorithm_route or "")
    monkeypatch.delenv("DISCOPT_BOOLEAN_ELIMINATION")
    r_default = build().solve(time_limit=60)
    assert "boolean-elimination" in (r_default.algorithm_route or "")  # default ON
    monkeypatch.setenv("DISCOPT_BOOLEAN_ELIMINATION", "0")
    r_off = build().solve(time_limit=60)
    assert "boolean-elimination" not in (r_off.algorithm_route or "")
    assert r_off.objective == pytest.approx(r_on.objective, abs=1e-6)


def test_many_rows_decline_before_the_carrier_search():
    """More than one row can never be captured; the decline must not scan rows."""
    m = dm.Model("rows")
    x = [m.binary(f"x{i}") for i in range(4)]
    for i in range(3):
        m.subject_to(x[i] + x[i + 1] <= 1)
    m.minimize(-x[0] * x[1] - x[2])
    with pytest.raises(be.Decline, match="constraints beyond the objective row"):
        be.capture(m)


def test_capture_honours_its_deadline():
    """An expansion past its deadline declines instead of running on."""
    m = dm.Model("deadline")
    x = [m.binary(f"x{i}") for i in range(12)]
    expr = 0
    for i in range(12):
        expr = expr + (x[i] - x[(i + 5) % 12]) * (x[(i + 1) % 12] + x[(i + 7) % 12])
    m.minimize(expr * expr)
    with pytest.raises(be.Decline, match="deadline"):
        be.capture(m, deadline=time.perf_counter() - 1.0)
    be.capture(m)  # the same model is captured without a deadline


@pytest.mark.parametrize(
    "option",
    [{"milp_solver": "highs"}, {"nlp_bb": True}, {"highs_options": {"presolve": "off"}}],
    ids=["milp_solver", "nlp_bb", "highs_options"],
)
def test_route_steps_aside_for_an_engine_the_caller_named(option, monkeypatch):
    """An explicit engine choice is honoured, not replaced by the exact route."""
    pytest.importorskip("highspy")
    monkeypatch.delenv("DISCOPT_BOOLEAN_ELIMINATION", raising=False)
    m = dm.Model("named")
    x = [m.binary(f"x{i}") for i in range(4)]
    m.minimize(x[0] * x[1] - x[2] * x[3] + x[1] * x[2])
    r = m.solve(time_limit=30, **option)
    assert "boolean-elimination" not in (r.algorithm_route or "")
    assert r.objective == pytest.approx(-1.0, abs=1e-6)
