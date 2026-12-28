"""Zero-size variables, non-finite data, and constants the MILP classifier misread.

* A ``shape=(0,)`` variable folded ``min``/``max`` over nothing into ``[inf, -inf]``.
  The per-node presolve read that as "node infeasible", so the tree closed on its
  first incumbent and certified it. Exports shifted every later column by one.
* ``x <= inf`` crashed MILPs, and ``add_linear_constraints`` with an infinite entry
  returned a point violating the other rows. NaN data used the whole time limit.
* The term classifier cached "is this subtree constant" by ``id()`` past the life of
  the node, and did not fold ``x / p`` for a parameter, so linear MILPs were refused.
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import term_classifier

INF = float("inf")
NAN = float("nan")


def _empty(m):
    return m.continuous("e", shape=(0,), lb=0, ub=1)


# --------------------------------------------------------------- zero-size variables


@pytest.mark.parametrize("empty", [False, True])
def test_an_empty_variable_does_not_close_the_tree_on_its_first_point(empty):
    # Optimum -6 at a=-2, b=1, c=3 on the second branch. With ``e`` declared the
    # solve returned ``optimal`` with objective and bound -3.
    m = dm.Model()
    if empty:
        _empty(m)
    a, b = m.integer("a", lb=-2, ub=2), m.integer("b", lb=-1, ub=2)
    c = m.integer("c", lb=0, ub=3)
    m.minimize(dm.if_else(a >= -0.75, 2 * b - 1, -2 * c + 1 - b))
    m.subject_to(dm.maximum(dm.atan(c / ((-2 * c) ** 2 + 0.5)), (0.5 * b) ** 3) <= 0.158)
    r = m.solve(time_limit=60)
    assert r.objective == pytest.approx(-6.0, abs=1e-5)
    assert r.bound <= -6.0 + 1e-5


@pytest.mark.parametrize("kind", ["continuous", "integer"])
@pytest.mark.parametrize("form", ["linear", "quadratic", "nonlinear", "rows", "axis"])
def test_empty_variables_leave_the_answer_alone(kind, form):
    m = dm.Model()
    e = _empty(m)
    m.binary("f", shape=(0, 3))
    x = getattr(m, kind)("x", lb=0, ub=3)
    y = getattr(m, kind)("y", lb=0, ub=3)
    m.subject_to(x + y <= 3)
    want = -6.0
    if form == "quadratic":
        m.minimize(x * x - 4 * x)
        want = -4.0
    elif form == "nonlinear":
        m.minimize(-dm.exp(x) + y * y)
        want = -np.exp(3.0)
    else:
        m.minimize(-x - 2 * y)
    if form == "rows":
        m.subject_to(e <= np.zeros(0))
        m.subject_to(dm.sum(e) + x >= 0)
    if form == "axis":
        w = m.continuous("w", shape=(0, 2), lb=0, ub=1)
        m.subject_to(dm.sum(w, axis=0) <= x)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(want, abs=1e-4)
    assert r.x["e"].shape == (0,)


def test_empty_variables_in_a_geometric_program_and_its_disjunctions():
    m = dm.Model()
    _empty(m)
    x = m.continuous("x", lb=0.5, ub=4)
    m.minimize(x + 1 / x)
    assert m.solve(time_limit=30).objective == pytest.approx(2.0, abs=1e-5)
    for method in ("big-m", "hull", "mbigm"):
        m = dm.Model()
        e = _empty(m)
        x = m.continuous("x", lb=0, ub=4)
        m.either_or([[x <= 1, dm.sum(e) <= 1], [x >= 3]])
        m.minimize((x - 2.4) ** 2)
        r = m.solve(time_limit=30, gdp_method=method)
        assert r.objective == pytest.approx(0.36, abs=1e-5), method


@pytest.mark.parametrize("writer", ["to_mps", "to_lp", "to_nl"])
def test_exports_do_not_count_a_column_for_an_empty_variable(writer):
    text = []
    for empty in (False, True):
        m = dm.Model("t")
        if empty:
            _empty(m)
        x = m.continuous("x", lb=0, ub=4)
        y = m.integer("y", shape=(2,), lb=0, ub=5)
        m.minimize(-x - 2 * y[0] - 3 * y[1])
        m.subject_to(x + 2 * y[0] + y[1] <= 7)
        text.append(getattr(m, writer)())
    # MPS wrote x's coefficients under y_0; LP raised IndexError.
    assert text[0] == text[1]


def test_gams_export_declares_no_empty_set():
    m = dm.Model("t")
    _empty(m)
    m.minimize(m.continuous("x", lb=0, ub=4))
    assert "/  /" not in m.to_gams()


def test_block_hulls_with_empty_blocks_anywhere():
    from discopt._relax.model_utils import block_hulls

    lb, ub = np.array([1.0, 2.0, 3.0]), np.array([4.0, 6.0, 5.0])
    lo, hi = block_hulls(lb, ub, np.array([0, 2, 0, 1, 0]))
    assert lo.tolist() == [-INF, 1.0, -INF, 3.0, -INF]
    assert hi.tolist() == [INF, 6.0, INF, 5.0, INF]


# ------------------------------------------------------------------- non-finite data


def _box(kind="integer"):
    m = dm.Model()
    x = getattr(m, kind)("x", shape=2, lb=0, ub=2)
    m.minimize(-dm.sum(x))
    return m, x


@pytest.mark.parametrize("kind", ["integer", "continuous"])
def test_a_row_with_an_infinite_side_is_free_or_impossible(kind):
    for row in (
        lambda x: x[0] + x[1] <= INF,
        lambda x: x[0] + x[1] >= -INF,
        lambda x: x <= np.array([INF, 2.0]),
    ):
        m, x = _box(kind)
        m.subject_to(row(x))
        r = m.solve(time_limit=30)
        assert (r.status, r.gap_certified) == ("optimal", True)
        assert r.objective == pytest.approx(-4.0)
    for row in (lambda x: x[0] >= INF, lambda x: x[0] <= -INF, lambda x: x[0] == INF):
        m, x = _box(kind)
        m.subject_to(row(x))
        assert m.solve(time_limit=30).status == "infeasible"


def test_an_infinite_side_in_a_nonlinear_model():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=2)
    m.minimize(-dm.exp(x) * x)
    m.subject_to(dm.sin(x) <= INF)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(-2 * np.exp(2.0))


@pytest.mark.parametrize("kind", ["integer", "continuous"])
def test_bulk_rows_with_an_infinite_entry_keep_the_other_rows(kind):
    m, x = _box(kind)
    m.add_linear_constraints(np.eye(2), x, "<=", np.array([1.0, INF]))
    r = m.solve(time_limit=30)
    assert r.status == "optimal"
    assert r.x["x"] == pytest.approx([1.0, 2.0])  # was [2, 2]
    m, x = _box(kind)
    m.add_linear_constraints(np.eye(2), x, "<=", np.array([1.0, -INF]))
    assert m.solve(time_limit=30).status == "infeasible"


def test_nan_and_infinite_data_are_refused_by_name():
    m, x = _box()
    with pytest.raises(ValueError, match="(?i)nan"):
        m.subject_to(x[0] <= NAN)
    with pytest.raises(ValueError):
        m.add_linear_constraints(np.eye(2) * INF, x, "<=", np.ones(2))
    with pytest.raises(ValueError):
        m.add_linear_constraints(np.eye(2), x, "<=", np.array([NAN, 1.0]))
    with pytest.raises(ValueError):
        m.add_linear_objective(np.array([1.0, INF]), x)
    with pytest.raises(ValueError):
        m.add_quadratic_objective(np.array([[1.0, NAN], [NAN, 1.0]]), np.zeros(2), x)
    for value in (INF, NAN):
        m, x = _box()
        p = m.parameter("limit", value=value)
        m.subject_to(x[0] <= p)
        with pytest.raises(ValueError, match="limit"):
            m.solve(time_limit=10)
    for body in (lambda x: x[0] - INF, lambda x: INF * x[0]):
        m, x = _box()
        m.subject_to(body(x) <= 0, name="bad_row")
        with pytest.raises(ValueError, match="bad_row"):
            m.solve(time_limit=10)


# ------------------------------------------------------- constants in linear MILPs


def test_the_classifier_does_not_reuse_answers_of_freed_nodes():
    refused = checked = 0
    for seed in range(60):
        r = np.random.default_rng(seed)
        m = dm.Model()
        x = m.continuous("x", shape=4, lb=0, ub=1)
        p, q = m.parameter("p", value=2.0), m.parameter("q", value=3.0)
        m.minimize(x[0])
        for _ in range(30):
            e = 0 * x[0]
            for _ in range(int(r.integers(1, 4))):
                i, j = (int(k) for k in r.integers(0, 4, 2))
                c = float(r.integers(1, 5))
                e = (
                    e
                    + [
                        (p * q) * (x[i] + c * x[j]),
                        p * x[i],
                        (p + q) * (x[i] / c - x[j]),
                        (p * (c * q)) * x[j],
                        (x[i] / c) * (p / q),
                    ][int(r.integers(5))]
                )
            m.subject_to(e <= 1)
        refused += bool(term_classifier._classify_nonlinear_terms_python(m).general_nl)
        checked += 1
    assert (checked, refused) == (60, 0)


@pytest.mark.parametrize("engine", ["auto", "rust"])
@pytest.mark.parametrize("form", ["divide", "power", "root"])
def test_a_parameter_as_divisor_or_exponent_stays_linear(monkeypatch, engine, form):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    m = dm.Model()
    x = m.integer("x", lb=0, ub=5)
    y = m.continuous("y", lb=0, ub=5)
    p, q = m.parameter("p", value=2.0), m.parameter("q", value=4.0)
    g = {
        "divide": lambda: x / p + q * (x + y),
        "power": lambda: p**q / 16 * (x + y),
        "root": lambda: (x + y) / (p - 1) ** 0.5,
    }[form]()
    m.minimize(-g)
    m.subject_to(g <= 3)
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(-3.0, abs=1e-6)
    assert r.gap_certified


@pytest.mark.usefixtures("python_routes")
def test_analytic_separation_gradients_on_a_model_with_an_array(monkeypatch):
    # The probe point had one entry per variable instead of one per column, so ``s``,
    # declared after the arrays, was read past its end: ``IndexError`` out of ``solve``.
    from discopt._relax import uniform_relax

    calls = []
    original = uniform_relax._Builder._compiled_analytic

    def spy(self, node):
        calls.append(original(self, node))
        return calls[-1]

    monkeypatch.setattr(uniform_relax._Builder, "_compiled_analytic", spy)
    monkeypatch.setenv("DISCOPT_ANALYTIC_SEPGRAD", "1")
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    m = dm.Model()
    x = m.continuous("x", shape=4, lb=-1, ub=2)
    s = m.continuous("s", lb=0.1, ub=5)
    m.minimize(dm.exp(x[0] * x[1]) + dm.log(s) * x[2] - x[3])
    m.subject_to(x[0] ** 2 / s + x[1] ** 2 <= 2)
    r = m.solve(time_limit=30)
    assert calls and all(c is not None for c in calls)
    assert r.status == "optimal"
    assert len(uniform_relax._Builder._analytic_probe_point([x, s])) == 5
