"""Solves whose dual bound stood still, so that they never ended (#2942, #2943).

#2942: a function whose argument leaves its domain somewhere in the box. Boxes of ``x0`` and
``x1`` cannot follow the line ``x0 + x1 + 4 = 0``, so some box always reaches past the edge of
``log(x0 + x1 + 4)``, and there the relaxation had nothing to say.

#2943: products of affine forms, ``(z0 - 10) * (z1 - 10)``. ``lp_spatial`` found no variable to
branch on and gave the node up; AMP had no piecewise relaxation for them.

Every reference optimum below is by enumeration, or by a grid refined around its best point,
and not from a solver.
"""

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.convexity import classify_oa_cut_convexity
from discopt._relax.discretization import DiscretizationState
from discopt._relax.milp_relaxation import build_milp_relaxation
from discopt._relax.partition_selection import widen_partition_vars
from discopt._relax.term_classifier import classify_nonlinear_terms

LIMIT = 40.0


def _certified(r, optimum):
    tol = 1e-3 * (1.0 + abs(optimum))
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    assert r.objective == pytest.approx(optimum, abs=tol)
    assert optimum - tol <= r.bound <= optimum + 1e-5 * (1.0 + abs(optimum))


# ---- #2942 -------------------------------------------------------------------------------


#: Regressions of the route removal, measured on the branch against main 92bcae157. On main
#: ``lp_spatial=True`` and ``solver="bb"`` ran the native Rust kernel, which certified this in
#: one node; the Python tree it left them ends 'feasible' after 9 nodes, bound -6.52.
_PYTHON_TREE_STALLS = pytest.mark.xfail(
    strict=True, reason="the Python spatial tree stalls here; main ran the native kernel"
)
#: On main the crate's 'feasible' answer went on to the native kernel, which certified it.
_CRATE_LEAVES_OPEN = pytest.mark.xfail(
    strict=True,
    reason="the Rust convex route's one local solve leaves it 'feasible'; main went on",
)


def _log_row():
    m = dm.Model("log_row")
    x = m.continuous("x", shape=2, lb=-3, ub=3)
    m.subject_to(dm.log(x[0] + x[1] + 4) >= 1.5)
    m.minimize(x[0] + 2 * x[1])
    return m


@pytest.mark.parametrize(
    "route",
    [
        {},
        pytest.param({"lp_spatial": True}, marks=_PYTHON_TREE_STALLS),
        pytest.param({"solver": "bb"}, marks=_PYTHON_TREE_STALLS),
        {"solver": "amp"},
    ],
    ids=["default", "lp_spatial", "bb", "amp"],
)
def test_a_log_row_past_its_domain_certifies_on_every_route(route):
    _certified(_log_row().solve(time_limit=LIMIT, **route), 3 + 2 * (np.exp(1.5) - 7))


# name -> (lower bound of x, constant of u = x0 + x1 + c, the row's body, its least value)
_EDGE = {
    "u log u": (-3, 4, lambda x0, x1, u, f: u * f.log(u), 3),
    "u log u - x**2": (-3, 4, lambda x0, x1, u, f: u * f.log(u) - x1**2, 1),
    "sqrt(u) x": (-3, 4, lambda x0, x1, u, f: f.sqrt(u) * x0, 1),
    "u**1.5 x": (-3, 4, lambda x0, x1, u, f: u**1.5 * x0, 1),
    "u log(u) x": (-1, 2, lambda x0, x1, u, f: u * f.log(u) * (x0 + 2), 3),
}


def _edge_optimum(name):
    """The least ``x0 + 2 x1``: for each ``x0`` of a grid the least ``x1`` the row allows, by
    bisection between a step where it fails and the next, and the grid again around the best."""
    lb, c, body, least = _EDGE[name]

    def holds(x0, x1):
        with np.errstate(all="ignore"):
            return body(x0, x1, x0 + x1 + c, np) >= least

    lo, hi, best = float(lb), 3.0, np.inf
    x1 = np.linspace(lb, 3, 1201)
    for _ in range(6):
        x0 = np.linspace(lo, hi, 1201)
        ok = holds(x0[:, None], x1[None, :])
        first = ok.argmax(axis=1)
        a, b = x1[np.maximum(first - 1, 0)], x1[first]
        for _ in range(60):
            mid = 0.5 * (a + b)
            at = holds(x0, mid)
            a, b = np.where(at, a, mid), np.where(at, mid, b)
        value = np.where(ok.any(axis=1), x0 + 2 * b, np.inf)
        i = int(np.argmin(value))
        best = min(best, float(value[i]))
        step = (hi - lo) / 1200
        lo, hi = max(lb, x0[i] - 2 * step), min(3.0, x0[i] + 2 * step)
    return best


@pytest.mark.requires_rust_solver
@pytest.mark.parametrize("route", [{}, {"lp_spatial": True}], ids=["default", "lp_spatial"])
@pytest.mark.parametrize("name", sorted(_EDGE))
def test_a_form_past_the_edge_of_a_domain_certifies(name, route, request):
    """Nonconvex rows, which the default route gives to the spatial search."""
    if not route and name in ("sqrt(u) x", "u**1.5 x"):
        request.applymarker(_CRATE_LEAVES_OPEN)
    lb, c, body, least = _EDGE[name]
    m = dm.Model("edge")
    x = m.continuous("x", shape=2, lb=lb, ub=3)
    m.subject_to(body(x[0], x[1], x[0] + x[1] + c, dm) >= least)
    m.minimize(x[0] + 2 * x[1])
    _certified(m.solve(time_limit=LIMIT, **route), _edge_optimum(name))


@pytest.mark.requires_rust_solver
@pytest.mark.parametrize("form", ["x", "x0 + x1", "x0 x1"])
def test_a_pole_that_two_rows_keep_out_certifies(form):
    """``-0.2 <= 1 / u <= 0.7`` leaves ``u >= 1 / 0.7`` of ``u >= -1.8``."""
    m = dm.Model("pole")
    x = m.continuous("x", shape=2, lb=0.1, ub=3)
    if form == "x":
        z = m.continuous("z", lb=-1.8, ub=4)
        u, cost, optimum = z, z + x[0], 1 / 0.7 + 0.1
    elif form == "x0 + x1":
        u, cost, optimum = x[0] + x[1] - 2, x[0] + 2 * x[1], 3 + 2 * (2 + 1 / 0.7 - 3)
    else:
        product = 1 + 1 / 0.7
        u, cost, optimum = x[0] * x[1] - 1, x[0] + 2 * x[1], 3 + 2 * product / 3
        optimum = min(optimum, 2 * np.sqrt(2 * product))
    m.subject_to(1 / u <= 0.7)
    m.subject_to(1 / u >= -0.2)
    m.minimize(cost)
    _certified(m.solve(time_limit=LIMIT), optimum)


def _amp_model(name):
    m = dm.Model("amp")
    x = m.continuous("x", shape=2, lb=-3, ub=3)
    y = m.integer("y", lb=0, ub=3)
    u = x[0] + x[1] + 4
    if name == "log and integer":
        m.subject_to(-dm.log(u) + 1.5 - 0.3 * y <= 0)
        m.minimize(x[0] + 2 * x[1] + y)
    elif name == "sqrt":
        m.subject_to(dm.sqrt(u) >= 1.5)
        m.minimize(x[0] + 2 * x[1])
    elif name == "objective":
        m.minimize(-dm.log(u) + x[0] + 0.5 * x[1])
    elif name == "sum of logs":
        m.subject_to(dm.log(u) + dm.log(x[0] - x[1] + 3) >= 1.5)
        m.minimize(x[0] + 2 * x[1])
    else:
        m = dm.Model("amp")
        x = m.continuous("x", shape=2, lb=0, ub=3)
        m.minimize(1 / (x[0] + x[1]) + x[0] + 2 * x[1])
    return m


def _line(total):
    """The least ``x0 + 2 x1`` with ``x0 + x1 = total`` on ``[-3, 3]``."""
    x0 = min(3.0, total + 3.0)
    return x0 + 2 * (total - x0)


_AMP = {
    "log and integer": lambda: min(_line(np.exp(1.5 - 0.3 * y) - 4) + y for y in range(4)),
    "sqrt": lambda: _line(1.5**2 - 4),
    # x0 = -3, and x1 = 1 where the slope -1/u + 1/2 is 0.
    "objective": lambda: -np.log(2) - 3 + 0.5,
    # x1 = -3 and (x0 + 1) (x0 + 6) = e^1.5.
    "sum of logs": lambda: (-7 + np.sqrt(49 - 4 * (6 - np.exp(1.5)))) / 2 - 6,
    # x1 = 0 and x0 = 1.
    "reciprocal": lambda: 2.0,
}


@pytest.mark.parametrize("name", sorted(_AMP))
def test_amp_certifies_what_is_convex_where_it_has_a_value(name):
    """AMP had the tangents and its MILP did not: it left out every one of them."""
    _certified(_amp_model(name).solve(time_limit=LIMIT, solver="amp"), _AMP[name]())


def _milp(model, **kw):
    milp, _ = build_milp_relaxation(
        model, classify_nonlinear_terms(model), DiscretizationState(), **kw
    )
    return milp


def test_the_tangents_given_to_the_relaxation_are_rows_of_it():
    m = _log_row()
    cut = (np.array([-1.0, -1.0]), 0.5)
    before, after = _milp(m), _milp(m, oa_cuts=[cut])
    assert after._A_ub.shape[0] == before._A_ub.shape[0] + 1
    row = np.asarray(after._A_ub.tocsr()[-1].todense()).ravel()
    assert row[:2].tolist() == [-1.0, -1.0] and not row[2:].any()
    assert after._b_ub[-1] == 0.5
    # x0 + x1 >= -0.5, so that x0 + 2 x1 is least at (2.5, -3) or later.
    assert before.solve().bound == pytest.approx(-7.0, abs=1e-6)
    assert after.solve().bound == pytest.approx(-3.5, abs=1e-6)


def test_a_tangent_of_the_objective_bounds_its_value():
    """One entry more than there are variables is the coefficient of the objective's value."""
    m = dm.Model("tangent")
    x = m.continuous("x", shape=2, lb=0, ub=3)
    m.minimize((x[0] - 1) ** 2 + (x[1] - 2) ** 2 + 5)
    # The tangent at (0, 0): 10 - 2 x0 - 4 x1 <= z.
    after = _milp(m, oa_cuts=[(np.array([-2.0, -4.0, -1.0]), -10.0)])
    r = after.solve()
    assert r.bound == pytest.approx(5.0, abs=1e-6)  # that of the relaxation itself stays
    fixed = _milp(
        m,
        oa_cuts=[(np.array([-2.0, -4.0, -1.0]), -10.0)],
        bound_override=(np.zeros(2), np.array([0.5, 0.5])),
    )
    assert fixed.solve().bound >= 7.0 - 1e-6


@pytest.mark.parametrize(
    "row, on_box, on_domain",
    [
        (lambda x: dm.log(x[0] + x[1] + 4) >= 1.5, False, True),
        (lambda x: dm.log(x[0] + x[1] + 4) <= 1.5, False, False),
        (lambda x: dm.sqrt(x[0] + x[1] + 4) >= 1.5, False, True),
        (lambda x: (x[0] + x[1] + 4) ** 1.5 <= 2, False, True),
        (lambda x: (x[0] + x[1] + 4) ** -0.5 <= 2, False, True),
        # {4 - x0**2 - x1**2 > 0} is convex, and {x0**2 + x1**2 - 4 > 0} is not.
        (lambda x: dm.log(4 - x[0] ** 2 - x[1] ** 2) >= 0, False, True),
        (lambda x: dm.log(x[0] ** 2 + x[1] ** 2 - 4) >= 0, False, False),
        # A pole is no edge: 1 / u <= 0.7 holds on both sides of it.
        (lambda x: 1 / (x[0] + x[1] + 4) <= 0.7, False, False),
        (lambda x: 1 / (x[0] + x[1] + 6) <= 0.7, False, True),
        (lambda x: (x[0] + x[1] + 4) ** -2 <= 0.7, False, False),
        (lambda x: (x[0] + x[1] + 6) ** -2 <= 0.7, False, True),
    ],
)
def test_convexity_where_a_function_has_a_value(row, on_box, on_domain):
    m = dm.Model("verdict")
    x = m.continuous("x", shape=2, lb=-3, ub=3)
    m.subject_to(row(x))
    m.minimize(x[0])
    assert classify_oa_cut_convexity(m).constraint_mask == [on_box]
    assert classify_oa_cut_convexity(m, on_domain=True).constraint_mask == [on_domain]


# ---- #2943 -------------------------------------------------------------------------------


def _shifted(name, offset):
    """An integer model in ``x = z - offset``, and its optimum over the 49 points."""
    m = dm.Model("shifted")
    z = m.integer("z", shape=2, lb=offset - 3, ub=offset + 3)
    row, cost = {
        "product": (lambda a, b: a * a + b * b, lambda a, b: a * b + a),
        "power": (lambda a, b: a**2 + b**2, lambda a, b: a * b + a),
        "scaled": (lambda a, b: 2 * a * a + b * b, lambda a, b: (2 * a) * (3 * b) + a),
        "sums": (lambda a, b: a * a + b * b, lambda a, b: (a + b) * (a - 2 * b) + a),
        "quotient": (lambda a, b: a * a + b * b, lambda a, b: a / (b + 5) + a * b),
        "cube": (lambda a, b: a * a + b * b, lambda a, b: a * b * b + a),
    }[name]
    m.subject_to(row(z[0] - offset, z[1] - offset) <= 10)
    m.minimize(cost(z[0] - offset, z[1] - offset))
    points = itertools.product(range(-3, 4), repeat=2)
    return m, min(cost(a, b) for a, b in points if row(a, b) <= 10)


@pytest.mark.parametrize("offset", [0, 10, 1000, -1000000])
@pytest.mark.parametrize("name", ["product", "power", "scaled", "sums", "quotient", "cube"])
def test_lp_spatial_splits_until_the_node_is_settled(name, offset):
    m, optimum = _shifted(name, offset)
    r = m.solve(time_limit=LIMIT, lp_spatial=True)
    _certified(r, optimum)
    assert r.termination in ("exhausted", "gap")
    assert r.algorithm_route.startswith("lp-spatial")


def test_lp_spatial_says_which_limit_stopped_it():
    m, _ = _shifted("product", 10)
    r = m.solve(time_limit=LIMIT, lp_spatial=True, max_nodes=1)
    assert (r.status, r.termination, r.gap_certified) == ("node_limit", "node_limit", False)


@pytest.mark.parametrize("name, offset", [("product", 10), ("product", 1000), ("sums", 10)])
def test_amp_refines_a_product_of_affine_forms(name, offset):
    m, optimum = _shifted(name, offset)
    _certified(m.solve(time_limit=LIMIT, solver="amp"), optimum)


def _cells(m, points):
    state = DiscretizationState()
    state.partitions = {j: np.asarray(p, dtype=float) for j, p in points.items()}
    milp, _ = build_milp_relaxation(m, classify_nonlinear_terms(m), state)
    return milp


@pytest.mark.parametrize("integer", [False, True])
def test_the_piecewise_rows_keep_every_point(integer):
    """With ``x`` fixed at a point, the least value the relaxation has is no larger than the
    true one, and never less than without the partition (CLAUDE.md section 5)."""
    rng = np.random.default_rng(2943)
    checked = tighter = 0
    for _ in range(6):
        c = rng.integers(-3, 4, 6).astype(float)
        c[c == 0] = 1.0
        lb, ub = np.array([7.0, -2.0]), np.array([12.0, 4.0])

        def model(lo, hi, c=c):
            m = dm.Model("cells")
            make = m.integer if integer else m.continuous
            x = [make(f"x{j}", lb=lo[j], ub=hi[j]) for j in range(2)]
            m.minimize(
                (x[0] - 10) * (c[0] * x[1] + c[1])
                + (c[2] * x[0] + x[1]) * (x[0] + c[3] * x[1] - 1)
                + c[4] * x[1] * (x[0] - 6) ** 2
                + c[5] * (x[1] + 3) ** 1.5
            )
            return m

        def value(x, c=c):
            return (
                (x[0] - 10) * (c[0] * x[1] + c[1])
                + (c[2] * x[0] + x[1]) * (x[0] + c[3] * x[1] - 1)
                + c[4] * x[1] * (x[0] - 6) ** 2
                + c[5] * (x[1] + 3) ** 1.5
            )

        grid = {0: [7, 8.5, 10, 12], 1: [-2, 0, 1.5, 4]}
        milp = _cells(model(lb, ub), grid)
        assert milp._partition_refinable_atoms > 0
        whole = _milp(model(lb, ub))
        for _ in range(8):
            x = lb + (ub - lb) * rng.random(2)
            x = np.round(x) if integer else np.where(rng.random(2) < 0.3, np.round(x), x)
            bounds = []
            for relaxation in (whole, milp):
                relaxation._bounds[0], relaxation._bounds[1] = (x[0], x[0]), (x[1], x[1])
                r = relaxation.solve()
                assert r.status == "optimal", (c, x, r.status)
                bounds.append(r.bound)
            tol = 1e-6 * (1 + abs(value(x)))
            assert bounds[1] <= value(x) + tol
            assert bounds[1] >= bounds[0] - tol
            tighter += bounds[1] > bounds[0] + 1e-3 * (value(x) - bounds[0]) + tol
            checked += 1
    assert checked == 48 and tighter >= 24, tighter


def test_widening_takes_the_smaller_choice_when_there_are_many():
    # Every variable of every atom while they are few.
    assert widen_partition_vars([0], [((0, 1), (2,))]) == [1, 2]
    many = [((k, k + 100), (k + 200,)) for k in range(20)]
    assert widen_partition_vars([], many) == [k + 200 for k in range(20)]
