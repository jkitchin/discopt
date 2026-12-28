"""Round nineteen of the adversarial review.

* **Hull rows over array elements.** The division-free hull forms (the homogenized
  perspective and the cone) read scalar variables only, so ``x[0] * x[1] <= 1`` fell back
  to the eps-perspective, whose ``v / (y + 1e-8)`` gives relaxation coefficients near
  1e17, while ``a * b <= 1`` did not. ``dm.if_else`` always takes the hull: a two-variable
  model written with an array hit a 10 s limit and its scalar twin took 0.7 s.
* **The lifted row's link.** ``v = y t`` left ``t`` free when its disjunct was off.
* **Per-node bound tightening past ``time_limit``.** Each node's sweep had a 3 s slice
  that ignored the time left.
* **Masked arrays.** ``np.asarray`` drops the mask, so an entry marked missing became the
  number stored under it.
* **pandas on the left.** ``series * x`` returned a Series of expressions.
"""

from __future__ import annotations

import time
import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._point_eval import compile_point_fn
from discopt._relax import gdp_reformulate as G
from discopt._relax.gdp_reformulate import _is_linear, _polynomial_monomials, reformulate_gdp

# ------------------------------------------------------------------ hull, array elements


def _xs(m, kind):
    """Two variables on [-2, 3], spelled five ways."""
    if kind == "scalar":
        return m.continuous("a", lb=-2, ub=3), m.continuous("b", lb=-2, ub=3)
    if kind == "vector":
        x = m.continuous("x", shape=(3,), lb=-2, ub=3)
        return x[0], x[-1]
    if kind == "matrix":
        x = m.continuous("x", shape=(2, 2), lb=-2, ub=3)
        return x[0, 1], x[1, 0]
    if kind == "chain":
        x = m.continuous("x", shape=(2, 2), lb=-2, ub=3)
        return x[0][1], x[1][0]
    # A scalar variable whose NAME reads like an element of the other one.
    x = m.continuous("x", shape=(2,), lb=-2, ub=3)
    return x[0], m.continuous("x[0]", lb=-2, ub=3)


ARRAYS = ["vector", "matrix", "chain", "clash"]
ROWS = {
    "bilinear": lambda x, y: x * y <= 1,
    "square_minus": lambda x, y: x**2 - y**2 <= -1,
    "ball": lambda x, y: (x - 1) ** 2 + (y + 0.5) ** 2 <= 1,
    "parabola": lambda x, y: (x - 1) ** 2 + y <= 0,
}


def _lowered(kind, row):
    m = dm.Model("h")
    x, y = _xs(m, kind)
    m.either_or([[ROWS[row](x, y)], [x >= 2.5, y >= 2.5]], name="d")
    m.minimize(x + x * y)
    return m, reformulate_gdp(m, method="hull")


@pytest.mark.smoke
@pytest.mark.parametrize("row", list(ROWS))
@pytest.mark.parametrize("kind", ARRAYS)
def test_an_array_element_row_is_lowered_like_a_scalar_one(kind, row):
    _, scalar = _lowered("scalar", row)
    _, low = _lowered(kind, row)
    (want,) = [c for c in scalar._constraints if not _is_linear(c.body)]
    (got,) = [c for c in low._constraints if not _is_linear(c.body)]
    assert "/" not in str(want.body)
    assert "/" not in str(got.body), str(got.body)[:200]


@pytest.mark.smoke
@pytest.mark.parametrize("row", list(ROWS))
@pytest.mark.parametrize("kind", ARRAYS)
def test_the_lowered_element_row_is_exact_at_both_faces(kind, row):
    """Active (y=1): the row's own feasible set, on the right elements. Off (y=0): 0."""
    m, low = _lowered(kind, row)
    (con,) = [c for c in low._constraints if not _is_linear(c.body)]
    f = compile_point_fn(con.body, low)
    offset, slots = 0, {}
    for v in low._variables:
        slots[v.name] = (offset, v.shape)
        offset += int(np.prod(v.shape)) if v.shape else 1
    copies = [n for n in slots if n.startswith("_hull_d_v_") and n.endswith("_0")]
    selector = next(n for n in slots if n.startswith(G.GDP_AUX_PREFIX) and n.endswith("_0"))
    src = {}  # the declared element -> its slot in the copy
    for v in m._variables:
        copy = f"_hull_d_v_{v.name}_0"
        assert copy in copies
        src[v.name] = slots[copy]
    picks = {
        "vector": [("x", 0), ("x", 2)],
        "matrix": [("x", 1), ("x", 2)],
        "chain": [("x", 1), ("x", 2)],
        "clash": [("x", 0), ("x[0]", 0)],
    }[kind]
    at = [src[name][0] + flat for name, flat in picks]
    rng = np.random.default_rng(0)
    point = np.zeros(offset)
    assert abs(float(f(point))) <= 1e-12  # the disjunct is off
    point[slots[selector][0]] = 1.0
    checked = 0
    for a, b in rng.uniform(-2, 3, size=(400, 2)):
        point[at[0]], point[at[1]] = a, b
        # An element the row does not read must not matter.
        for name, (base, shape) in src.items():
            for i in range(base, base + (int(np.prod(shape)) if shape else 1)):
                if i not in at:
                    point[i] = rng.uniform(-2, 3)
        g = _value(row, a, b)
        if abs(g) > 1e-4:
            assert (float(f(point)) <= 0) == (g <= 0), (a, b, g)
            checked += 1
    assert checked > 350


def _value(row, a, b):
    return {
        "bilinear": a * b - 1,
        "square_minus": a**2 - b**2 + 1,
        "ball": (a - 1) ** 2 + (b + 0.5) ** 2 - 1,
        "parabola": (a - 1) ** 2 + b,
    }[row]


@pytest.mark.smoke
def test_monomials_of_elements():
    m = dm.Model("mono")
    a = m.continuous("a", shape=(2, 3), lb=0, ub=1)
    clash = m.continuous("a[1]", lb=0, ub=1)
    mono = _polynomial_monomials(2 * a[0, 1] * a[1, 0] + a[-1, -1] ** 2 - a[0][1] * a[1][0])
    e = G._element_atom
    assert mono == {(e("a", 1), e("a", 3)): 1.0, (e("a", 5), e("a", 5)): 1.0}
    assert _polynomial_monomials(a[0, 1] - clash) == {(e("a", 1),): 1.0, ("a[1]",): -1.0}
    for bad in (a[0], a[:, 0], a, a[0] * a[1]):
        assert _polynomial_monomials(bad) is None


@pytest.mark.parametrize("kind", ["scalar", "vector", "matrix"])
def test_if_else_over_array_elements_certifies_quickly(kind):
    """300+ nodes and a time limit before for the arrays; 3 nodes now."""
    m = dm.Model("ie")
    x, y = _xs(m, kind)
    m.subject_to(dm.if_else(x * y <= 1, x, y) <= -1)
    m.minimize(y**2 + x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve(time_limit=60, max_nodes=60)
    assert r.status == "optimal", (r.status, r.node_count)
    assert r.objective == pytest.approx(-2.0, abs=1e-5)


def test_a_nested_convex_row_over_array_elements_lowers():
    """``(v / (y + eps))[0]`` in the parent's pass was refused; the scalar twin solved."""
    m = dm.Model("nested")
    x = m.continuous("x", shape=(2,), lb=-2, ub=3)
    inner = m.disjunction([[dm.exp(x[0]) + x[1] <= 2], [x[0] >= 2, x[1] >= 1]], name="i")
    m.either_or([[x[0] >= -1.5, inner], [x[0] + x[1] >= 4]], name="o")
    m.minimize(-x[0] + 2 * x[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hull = m.solve(gdp_method="hull", time_limit=60)
        big_m = m.solve(gdp_method="big-m", time_limit=60)
    assert hull.status == big_m.status == "optimal"
    # exp(3) > 2 rules out the first inner row at x0 = 3, so x1 = 1 there; the first
    # row alone gives x1 = -2, x0 = log 4.
    assert hull.objective == pytest.approx(-4 - np.log(4), abs=1e-4)
    assert big_m.objective == pytest.approx(-4 - np.log(4), abs=1e-4)


@pytest.mark.smoke
def test_the_lifted_copy_is_pinned_when_its_disjunct_is_off():
    """``t = v + r (1 - y)``: linear, and one value of ``t`` at ``y = 0``."""
    m = dm.Model("lift")
    x = m.continuous("x", lb=-2, ub=3)
    z = m.continuous("z", lb=1, ub=3)
    m.either_or([[dm.exp(0.4 * x * z) <= 1.1], [x >= 2]], name="d")
    m.minimize(x + z)
    low = reformulate_gdp(m, method="hull")
    links = {c.name: c for c in low._constraints if (c.name or "").startswith("_hull_ratio0_")}
    assert len(links) == 2 and all(_is_linear(c.body) for c in links.values())
    n = sum(int(np.prod(v.shape)) if v.shape else 1 for v in low._variables)
    slot = {v.name: low._flat_var_offset(v) for v in low._variables}
    for name, home in (("x", 0.0), ("z", 1.0)):
        link = next(c for k, c in links.items() if k.endswith(f"_{name}"))
        f = compile_point_fn(link.body, low)
        point = np.zeros(n)
        t = next(s for k, s in slot.items() if "_t0_" in k and k.endswith(f"_{name}"))
        point[t] = home
        assert float(f(point)) == 0.0  # off: t = the box point nearest 0 ...
        point[t] = home + 0.5
        assert abs(float(f(point))) > 0.4  # ... and nothing else
        point[slot["_gdp_aux_hull_d_0_0"]] = 1.0
        point[slot[f"_hull_d_v_{name}_0"]] = home + 0.5
        assert abs(float(f(point))) < 1e-12  # on: t = v


# ----------------------------------------------------------------------------- deadline


@pytest.mark.usefixtures("python_routes")
def test_per_node_bound_tightening_never_gets_a_deadline_past_the_time_limit(monkeypatch):
    """Every sweep's deadline is inside the solve's; a 12 s limit used to return after 15 s.

    The slice of a node is made longer than the solve, so that every sweep tells, not only
    one near the end."""
    import discopt._relax.obbt as obbt
    import discopt.solver as solver

    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")  # the tree whose nodes run it
    monkeypatch.setattr(solver, "_PER_NODE_OBBT_PER_NODE_S", 1e4)
    limit = 60.0
    seen = []
    real = obbt.obbt_tighten_root

    def spy(*args, **kw):
        if kw.get("deadline") is not None and kw.get("time_limit_per_lp") == 0.3:  # per node
            seen.append(kw["deadline"])
            kw["deadline"] = time.perf_counter()  # the deadline is under test, not the sweep
        return real(*args, **kw)

    monkeypatch.setattr(obbt, "obbt_tighten_root", spy)
    m = dm.Model("late")
    x = m.continuous("x", shape=(2,), lb=0.1, ub=3)
    y = m.continuous("y", shape=(2,), lb=-50, ub=50)
    m.subject_to(y[0] == x[0] * x[1] ** 3 - dm.sin(5 * x[0]))
    m.subject_to(y[1] == dm.exp(x[0]) * x[1] - x[0] ** 2)
    m.subject_to(x[0] * x[1] >= 0.5)
    m.minimize(y[0] - y[1])
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.solve(time_limit=limit)
    assert seen, "no node ran the sweep, so nothing was tested"
    # 0.5 s: the solve's own clock starts a little after ``t0``.
    assert max(seen) <= t0 + limit + 0.5


# ------------------------------------------------------------------------ masked arrays

MASKED = np.ma.array([1.0, 2.0], mask=[0, 1])
CLEAR = np.ma.array([1.0, 2.0], mask=[0, 0])


def _set_ub(m, x, a):
    x.ub = a


def _set_param(m, x, a):
    m.parameter("p", value=np.ones(2)).value = a


USES = {
    "x * a": lambda m, x, a: x * a,
    "a * x": lambda m, x, a: a * x,
    "a - x": lambda m, x, a: a - x,
    "x <= a": lambda m, x, a: x <= a,
    "a @ x": lambda m, x, a: a @ x,
    "x @ a": lambda m, x, a: x @ a,
    "maximum": lambda m, x, a: dm.maximum(x, a),
    "variable bound": lambda m, x, a: m.continuous("y", shape=2, lb=a, ub=9),
    "integer bound": lambda m, x, a: m.integer("y", shape=2, lb=0, ub=a),
    "bound setter": _set_ub,
    "parameter": lambda m, x, a: m.parameter("p", value=a),
    "parameter setter": _set_param,
    "fix": lambda m, x, a: x.fix(a),
    "fix where": lambda m, x, a: x.fix(1.0, where=a.astype(bool)),
    "index": lambda m, x, a: x[(a - 1).astype(int)],
    "bulk b": lambda m, x, a: m.add_linear_constraints(np.eye(2), x, "<=", a),
    "bulk A": lambda m, x, a: m.add_linear_constraints(a.reshape(1, 2), x, "<=", [1.0]),
    "linear c": lambda m, x, a: m.add_linear_objective(a, x),
    "quadratic c": lambda m, x, a: m.add_quadratic_objective(np.eye(2), a, x),
    "quadratic Q": lambda m, x, a: m.add_quadratic_objective(np.ma.outer(a, a), [1.0, 1.0], x),
    "warm start": lambda m, x, a: m.solve(initial_solution={x: a}),
}


@pytest.mark.smoke
@pytest.mark.parametrize("use", list(USES))
def test_a_masked_entry_is_refused_and_an_unmasked_array_is_not(use):
    def model():
        m = dm.Model("ma")
        x = m.continuous("x", shape=(2,), lb=0, ub=5)
        m.minimize(dm.sum(x))
        return m, x

    m, x = model()
    with pytest.raises(ValueError, match="masked"):
        USES[use](m, x, MASKED)
    m, x = model()
    USES[use](m, x, CLEAR)


# --------------------------------------------------------------------- pandas operands


@pytest.mark.smoke
def test_an_expression_asks_pandas_to_defer():
    """pandas compares this with its own (Series 3000, DataFrame 4000, Index 2000)."""
    x = dm.Model("p").continuous("x", shape=(2,), lb=0, ub=1)
    assert x.__pandas_priority__ > 4000
    assert (x + 1).__pandas_priority__ > 4000


@pytest.mark.smoke
def test_a_series_on_the_left():
    pd = pytest.importorskip("pandas")
    s = pd.Series([1.0, 2.0])
    m = dm.Model("p")
    x = m.continuous("x", shape=(2,), lb=0, ub=9)
    m.subject_to(s * x <= 2)
    m.subject_to(s >= x - 5)
    m.maximize(dm.sum(x))
    assert m.solve().objective == pytest.approx(3.0, abs=1e-6)


@pytest.mark.smoke
def test_the_truth_value_error_says_what_to_do_about_a_left_operand():
    x = dm.Model("p").continuous("x", shape=(2,), lb=0, ub=1)
    with pytest.raises(TypeError, match=r"to_numpy\(\)"):
        CLEAR >= x  # noqa: B015
