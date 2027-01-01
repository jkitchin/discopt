"""Convex models that had their optimum and no bound of it, on both ways to the Rust solver.

A tangent with a rounded slope is none over a variable without a side, so the points no worse
than the best one get a box first (``level_box``, ``crates/discopt-core/src/bnb/convex_solve.rs``).
``c * t * log(t)`` had no bound over any box: it was read as ``c * t`` times ``log(t)``.
``docs/dev/performance-plan.md``, section 284.
"""

import math
import warnings

import discopt.modeling as dm
import pytest

LN2 = math.log(2.0)
INF = float("inf")
ROUTES = pytest.mark.parametrize("options", [{}, {"solver": "rust"}], ids=["default", "rust"])


def _certified(model, want, options):
    with warnings.catch_warnings():
        # ``0 * inf`` in the check of the multipliers, where a bound is infinite.
        warnings.simplefilter("error", RuntimeWarning)
        r = model.solve(time_limit=20, **options)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    assert r.objective == pytest.approx(want, abs=1e-5)
    assert want - 2e-4 * max(1.0, abs(want)) <= r.bound <= want + 1e-7


#: ``f(u) + v**2`` over open ``u`` and ``v``, with its least value.
OPEN = {
    "log": (lambda u: 0.5 * u - dm.log(u + 3), -0.5 - LN2),
    "sqrt": (lambda u: 0.25 * u - dm.sqrt(u + 3), -1.75),
    "power": (lambda u: (u + 3) ** 1.5 - 3 * u, 5.0),
    "entropy": (lambda u: u * dm.log(u), -math.exp(-1)),
    "acosh": (lambda u: 2 * u - dm.acosh(u + 1), math.sqrt(5) - 2 - math.asinh(0.5)),
}


@ROUTES
@pytest.mark.parametrize("name", OPEN)
def test_a_rounded_slope_over_open_variables(name, options):
    f, want = OPEN[name]
    m = dm.Model(name)
    x, y = m.continuous("x", lb=-INF, ub=INF), m.continuous("y", lb=-INF, ub=INF)
    m.minimize(f(2 * x - 0.6) + (0.3 * x - y) ** 2)
    _certified(m, want, options)


@ROUTES
@pytest.mark.parametrize("row", [False, True], ids=["objective", "row"])
def test_the_log_of_exponentials_over_open_variables(row, options):
    m = dm.Model("lse")
    x, y = m.continuous("x", lb=-INF, ub=INF), m.continuous("y", lb=-INF, ub=INF)
    if row:
        # ``u = v = 1 + ln 2``; the row is read as ``exp(-u) + exp(-v) <= 1 / e``.
        u, v = 0.3 * x + 0.1 * y, x - y
        m.minimize(u**2 + v**2)
        m.subject_to(dm.log(dm.exp(-u) + dm.exp(-v)) <= -1)
        want = 2 * (1 + LN2) ** 2
    else:
        u, v = 2 * x - 0.6, 0.3 * x - y
        m.minimize(dm.log(dm.exp(u) + dm.exp(v)) + u**2 + v**2)
        want = LN2 - 0.125
    _certified(m, want, options)


#: Ways to write ``c * t * log(d * t)``, with ``c / d``: the least value is ``-c / (d * e)``.
SPELLED = {
    "c*t*log": (lambda t: 1.2 * t * dm.log(t), 1.2),
    "t*c*log": (lambda t: t * 1.2 * dm.log(t), 1.2),
    "t/c*log": (lambda t: t / 3 * dm.log(t), 1 / 3),
    "-t*-log": (lambda t: -t * -dm.log(t), 1.0),
    "log*c*t": (lambda t: dm.log(t) * (0.7 * t), 0.7),
    "c*t*log(d*t)": (lambda t: 3 * t * dm.log(2 * t), 1.5),
    "t*log(t/d)": (lambda t: t * dm.log(t / 3), 3.0),
    "log10": (lambda t: 2 * t * dm.log10(t), 2 / math.log(10)),
}


@ROUTES
@pytest.mark.parametrize("affine", [False, True], ids=["variable", "affine"])
@pytest.mark.parametrize("name", SPELLED)
def test_an_entropy_with_a_factor(name, affine, options):
    f, scale = SPELLED[name]
    m = dm.Model("entropy")
    x, y = m.continuous("x", lb=0, ub=5), m.continuous("y", lb=0, ub=5)
    # ``y`` is as large as it can be where ``t`` can still take any value.
    m.minimize(f(x + 0.3 * y if affine else x) - 1e-3 * y)
    _certified(m, -scale / math.e - (5e-3 if not affine else 1e-3 * _most(scale, name)), options)


def _most(scale, name):
    """The largest ``y`` with ``x + 0.3 y`` at the least point, ``1 / (d e)``."""
    d = {"c*t*log(d*t)": 2.0, "t*log(t/d)": 1 / 3}.get(name, 1.0)
    return 1 / (d * math.e) / 0.3


@ROUTES
def test_a_relative_entropy_down_to_0(options):
    """``2 x log(x / (x + y))`` where ``x`` and ``x + y`` can be 0."""
    m = dm.Model("mixing")
    x, y = m.continuous("x", lb=0, ub=5), m.continuous("y", lb=0, ub=5)
    s = x + y
    m.minimize(2 * x * dm.log(x / s) + 2 * y * dm.log(y / s))
    _certified(m, -20 * LN2, options)


@ROUTES
def test_a_divisor_next_to_0_is_no_crash(options):
    """The root box of ``x`` was ``[0, 5e-324]``, and ``1 / 5e-324`` an ``OverflowError``; the
    Rust solver refused a column past 1e20."""
    m = dm.Model("next to 0")
    x = m.continuous("x", lb=0, ub=5e-324)
    y = m.continuous("y", lb=-1, ub=1)
    m.minimize(y**3 + x * y)
    m.subject_to(1 / x + y <= 7)
    r = m.solve(time_limit=2, **options)
    assert r.status != "optimal" and r.x is None


def test_a_term_past_the_lp_infinity_goes_to_the_route_that_can():
    """``1 / (k (1 + x**2))`` is past 1e20 in every box, so the Rust tree has no envelope of it
    at any node. The default route leaves it to one that has; ``solver="rust"`` has no other. It
    raised a ``ValueError``, then gave its point without a proof, and has bounds in exact
    arithmetic now."""

    def model():
        k = 2.0**-70
        m = dm.Model("past")
        x = m.continuous("x", lb=-3.0, ub=3.0)
        m.minimize(k * ((x - 1.0) ** 2 / (k * (1.0 + x**2))) + 0.5 * x)
        return m

    r = model().solve(time_limit=20)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(0.1, abs=1e-3)
    assert not r.algorithm_route.startswith("rust"), r.algorithm_route
    r = model().solve(time_limit=20, max_nodes=50, solver="rust")
    assert r.objective == pytest.approx(0.1, abs=1e-6)
    assert r.bound is None or r.bound <= 0.1


@ROUTES
def test_rows_without_a_point_over_an_open_variable(options):
    """Propagation moves one end of ``x`` past 1e20: a refusal, for ``solver="rust"``."""
    m = dm.Model("no point")
    x = m.continuous("x", lb=-INF, ub=INF)
    m.minimize((x - 2) ** 2)
    m.subject_to(dm.sqrt((0.5 * x + 1) ** 2 + 0.3 * x + 1) <= 0.2)
    assert m.solve(time_limit=20, **options).status == "infeasible"


#: The argument of a function that ends, the side of the box, and the point of the domain
#: nearest to (0.5, 1). Over two open variables the start has no value and a tree takes over.
EDGES = {
    "one variable": (lambda x, y: 0.5 * x - 1, INF, (2.0, 1.0)),
    "two variables": (lambda x, y: x + 0.5 * y - 2, 9.0, (1.3, 1.4)),
}


@pytest.mark.parametrize("function", ["entropy", "power"])
@pytest.mark.parametrize("name", EDGES)
def test_an_optimum_where_a_function_ends_takes_one_local_solve(name, function, caplog):
    """Steps of an interior point method have to go around the points where ``log`` has no
    value. Without the end of its domain as a bound or a row the solve took 3,000 iterations."""
    u, side, (at_x, at_y) = EDGES[name]
    m = dm.Model("edge")
    x, y = m.continuous("x", lb=-side, ub=side), m.continuous("y", lb=-side, ub=side)
    m.minimize((x - 0.5) ** 2 + (y - 1) ** 2)
    m.subject_to((u(x, y) * dm.log(u(x, y)) if function == "entropy" else u(x, y) ** 1.5) <= 5)
    with caplog.at_level("WARNING", logger="discopt"):
        r = m.solve(time_limit=20)
    assert r.status == "optimal" and r.gap_certified
    assert r.algorithm_route.startswith("rust-convex"), r.algorithm_route
    assert r.objective == pytest.approx((at_x - 0.5) ** 2 + (at_y - 1) ** 2, abs=1e-6)
    assert float(r.x["x"]) == pytest.approx(at_x, abs=1e-4)
    # The multiplier found is that of the end of the domain, which is no row of the model.
    assert r.constraint_duals is None and r.bound_duals_lower is None
    assert "end of a function's domain" in caplog.text


@pytest.mark.parametrize("scale", [1.0, 40.0])
def test_a_rewritten_row_keeps_its_multiplier(scale):
    """``sqrt(E) <= 3`` is proved as ``E <= 9``, without the multiplier of the row until now."""
    m = dm.Model("ball")
    x, y = m.continuous("x", lb=-INF, ub=INF), m.continuous("y", lb=-INF, ub=INF)
    m.minimize(scale * (x + 2 * y))
    m.subject_to(dm.sqrt((x - y) ** 2 + (2 * y) ** 2 + 5) <= 3)
    r = m.solve(time_limit=20)
    # ``p = x - y``, ``q = 2 y``: least ``p + 1.5 q`` on a circle of radius 2.
    want = -2 * math.sqrt(1 + 1.5**2) * scale
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(want, rel=1e-5)
    assert r.algorithm_route.startswith("rust-convex"), r.algorithm_route
    assert float(r.constraint_duals["c0"]) > 0.1
