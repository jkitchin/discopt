"""``Model.solve(solver="rust")``: the whole model solved by crates/discopt-solver (#2610).

Every maturin build has that solver unless its feature is left out (pyproject.toml); then the
option must say so, and the other tests are skipped (an error in CI, see conftest.py).
"""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _rust
from discopt.solver import _rust_result

built = pytest.mark.requires_rust_solver


def _nonconvex():
    m = dm.Model("nonconvex")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=4.0)
    n = m.integer("n", lb=0, ub=3)
    m.subject_to(x[0] * x[1] >= 2.0 + n)
    m.minimize(x[0] + 2.0 * x[1] - 0.5 * n)
    return m


@pytest.mark.skipif(hasattr(_rust, "solve_model_py"), reason="built with the solver")
def test_without_the_feature_the_option_says_how_to_get_it():
    with pytest.raises(ImportError, match="--features solver"):
        _nonconvex().solve(solver="rust")


@built
def test_agrees_with_the_default_solver():
    ours = _nonconvex().solve(solver="rust", time_limit=60)
    other = _nonconvex().solve(time_limit=60)
    assert ours.status == other.status == "optimal"
    assert ours.gap_certified
    assert ours.algorithm_route.startswith("rust:")
    assert ours.objective == pytest.approx(other.objective, rel=2e-4)
    assert ours.bound <= ours.objective
    assert np.shape(ours.x["x"]) == (2,)


@built
def test_a_linear_and_an_infeasible_model():
    m = dm.Model("knapsack")
    x = m.binary("x", shape=(4,))
    m.subject_to(3 * x[0] + 4 * x[1] + 5 * x[2] + 6 * x[3] <= 10)
    m.maximize(4 * x[0] + 5 * x[1] + 6 * x[2] + 8 * x[3])
    r = m.solve(solver="rust")
    assert (r.status, r.objective) == ("optimal", pytest.approx(13.0))
    assert r.bound >= r.objective

    m = dm.Model("empty")
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.subject_to(y * y >= 2.0)
    m.minimize(y)
    r = m.solve(solver="rust")
    assert r.status == "infeasible" and r.x is None


@built
def test_a_disjunction_is_lowered():
    m = dm.Model("either")
    x = m.continuous("x", lb=0.0, ub=10.0)
    m.either_or([[x <= 1.0], [x >= 6.0]])
    m.minimize((x - 4.5) ** 2)
    r = m.solve(solver="rust")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(2.25, abs=1e-3)


@built
def test_a_default_bound_is_no_bound(tmp_path):
    """A variable without bounds has 9.999e19 in Python and infinity in a ``.nl`` file. The Rust
    solver took the first for a side of the box, and did not look for a true one: this is
    MINLPLib's ex8_5_3 with its cubic in nested form, which had no bound after 40 nodes."""
    m = dm.Model("nested_cubic")
    x0, x1, z, a, b = (m.continuous(name) for name in ("x0", "x1", "z", "a", "b"))
    mixing = dm.log(x0) * x0 + dm.log(x1) * x1
    departure = dm.log(z - b) + dm.log(b / z + 1) * a / b
    m.minimize(z + 5.04643 * x0 + 0.366877 * x1 + mixing - departure - 1)
    m.subject_to(z * (z * (z - 1) + a - b - b**2) - a * b == 0)
    m.subject_to(a == 1.04633 * x0**2 + 1.159644 * x0 * x1 + 0.379615 * x1**2)
    m.subject_to(b == 0.0771517 * x0 + 0.0765784 * x1)
    m.subject_to(x0 + x1 == 1)
    assert m._variables[2].ub == 9.999e19
    r = m.solve(solver="rust", max_nodes=200)
    assert -0.0055 < r.bound <= -0.004 <= r.objective + 2e-4
    assert r.node_count <= 200

    # The same model with one spelling and with the other.
    wells = dm.Model("wells")
    x = wells.continuous("x", 2)
    wells.minimize((x[0] ** 2 - 1) ** 2 + (x[0] * x[1] - 2) ** 2 + 0.1 * x[1] ** 2)
    file = tmp_path / "wells.nl"
    wells.to_nl(str(file))
    again = dm.from_nl(str(file))
    assert np.isinf(np.concatenate([np.ravel(v.ub) for v in again._variables])).all()
    default, infinite = (one.solve(solver="rust") for one in (wells, again))
    assert default.status == infinite.status == "optimal"
    assert (default.node_count, default.bound) == (infinite.node_count, infinite.bound)


@built
@pytest.mark.parametrize("options", [{}, {"solver": "rust"}])
@pytest.mark.parametrize("switch", ["1", "0"])
def test_no_wrong_proof_without_bounds(options, switch, monkeypatch):
    """The first model was certified at -19.922: see ``test_a_far_bound_does_not_move_the_optimum``
    for the cause, which the default bound of 9.999e19 brought out. Read as none, it left a second
    wrong proof: the point of a convex model without an end was "optimal", because no other one was
    found that is better. With the switch off, 9.999e19 is a side of both models."""
    monkeypatch.setenv("DISCOPT_OPEN_DEFAULT_BOUNDS", switch)
    m = dm.Model("linear")
    b, x = m.binary("b"), m.continuous("x", lb=0)
    y, z = m.continuous("y", ub=5), m.continuous("z")
    m.subject_to(0.5 * b + 1.8 * x <= 5.32)
    m.subject_to(0.12 * b + 2.8 * y - 2.96 * z >= 0.95)
    m.subject_to(1.31 * x - 2.25 * z <= -2.4)
    m.minimize(-1.7 * y - 0.21 * x - 2.45 * z)
    r = m.solve(**options)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-19.963177927927926, abs=1e-6)
    assert r.bound == pytest.approx(r.objective, abs=1e-6)

    m = dm.Model("endless")
    b, x = m.binary("b"), m.continuous("x")
    y, z = m.continuous("y", ub=5), m.continuous("z")
    m.minimize(dm.exp(0.3 * z) + 0.96 * z - 2.5 * y)
    r = m.solve(time_limit=20, **options)
    assert r.status != "optimal" and not r.gap_certified and r.bound is None
    assert r.wall_time < 10


@built
@pytest.mark.parametrize("options", [{}, {"solver": "rust"}])
@pytest.mark.parametrize("far", [1e6, 1e12, 1e17, 1e19, 9e19])
def test_a_far_bound_does_not_move_the_optimum(options, far):
    """The model above with sides someone wrote. From 1e17 on it was certified at -19.922: the
    presolve rounded a product of 1e19 when it summed up a row and not when the bound moved, took
    the row for redundant and fixed ``b``."""
    m = dm.Model("far")
    b, x = m.binary("b"), m.continuous("x", lb=0, ub=far)
    y, z = m.continuous("y", lb=-far, ub=5), m.continuous("z", lb=-far, ub=far)
    m.subject_to(0.5 * b + 1.8 * x <= 5.32)
    m.subject_to(0.12 * b + 2.8 * y - 2.96 * z >= 0.95)
    m.subject_to(1.31 * x - 2.25 * z <= -2.4)
    m.minimize(-1.7 * y - 0.21 * x - 2.45 * z)
    r = m.solve(**options)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-19.963177927927926, abs=1e-6)


@built
@pytest.mark.parametrize("options", [{}, {"solver": "rust"}])
def test_no_least_value_at_a_scaled_marker(options):
    """The slack of a row with ``1e-6 x`` ended at ``1e-6 * 1e20``: the marker of an open side,
    scaled, is an ordinary number, and -1e14 was the certified least ``x`` of this model."""
    m = dm.Model("quartic")
    x, y = m.continuous("x"), m.continuous("y")
    m.subject_to(0.2 * x**4 >= 1)
    m.minimize(x + y**2)
    r = m.solve(time_limit=20, **options)
    assert r.status != "optimal" and not r.gap_certified and r.bound is None


@built
@pytest.mark.parametrize("options", [{}, {"solver": "rust"}])
def test_convex_models_without_bounds_are_settled_at_the_root(options):
    """No tangent holds over a column without sides unless its slope is exact, so these ran to
    the limit. The points as good as the first one have a box, and in it there are tangents."""
    m = dm.Model("one")
    b, x = m.binary("b"), m.continuous("x")
    m.minimize(0.3 * (x - b) ** 2 - 0.52 * x)
    n = dm.Model("three")
    c, y = n.binary("c", shape=(3,)), n.continuous("y", shape=(3,))
    n.subject_to(dm.sum(c) == 1)
    n.minimize(dm.sum((y - c) ** 2) + 0.1 * dm.sum(y))
    for model, value in ((m, -0.52 - 0.52**2 / 1.2), (n, 0.1 - 3 * 0.05**2)):
        r = model.solve(time_limit=20, **options)
        assert r.status == "optimal" and r.gap_certified
        assert r.objective == pytest.approx(value, abs=1e-5)
        assert r.node_count <= 10


@built
@pytest.mark.parametrize("switch", ["DISCOPT_LEVEL_BOX", "DISCOPT_OPEN_DEFAULT_BOUNDS"])
def test_the_older_way_without_bounds_is_a_switch_away(switch, monkeypatch):
    """Both change what is proved, so both can be turned off, and what is claimed stays true."""

    def solved():
        m = dm.Model("one")
        b, x = m.binary("b"), m.continuous("x")
        m.minimize(0.3 * (x - b) ** 2 - 0.52 * x)
        return m.solve(solver="rust", max_nodes=50, time_limit=20)

    value = -0.52 - 0.52**2 / 1.2
    now = solved()
    assert now.gap_certified and now.node_count == 1
    monkeypatch.setenv(switch, "0")
    before = solved()
    assert before.node_count > 1
    for r in (now, before):
        assert r.objective == pytest.approx(value, abs=1e-6)
        assert r.bound is None or r.bound <= value + 1e-6


@built
def test_rows_still_bound_a_variable_from_its_default_bound():
    """``1.93 y^2 <= 5.1 - 1.77 y`` says nothing term by term where ``y`` has no lower side. From
    -9.999e19 it gives -1e10, then -1e5, and so on until no point is left. With that side dropped
    for good the search did not see it, and raised over the size of its own numbers."""
    m = dm.Model("crossed")
    x, y = m.continuous("x"), m.continuous("y")
    m.subject_to(0.3 * (y - x) ** 2 + dm.exp(0.3 * x) - 1.35 * x + 2.3 <= 0)
    m.subject_to(1.93 * y**2 + 1.77 * y <= 5.1)
    m.minimize(1.57 * y + 0.21 * x**2 - 2.41 * x)
    for options in ({}, {"solver": "rust"}):
        r = m.solve(time_limit=30, **options)
        assert r.status == "infeasible", options


@built
def test_a_python_function_is_refused():
    """The documented error; it was a ``TypeError`` about an "expression type"."""
    m = dm.Model()
    x = m.continuous("x", 2, lb=0, ub=1)
    square = dm.external(lambda v: float(v @ v), jac=lambda v: 2 * v, shape=(), name="square")
    m.minimize(square(x) - x[0])
    with pytest.raises(ValueError, match="square.* is a Python function"):
        m.solve(solver="rust")


@built
def test_a_cut_callback_is_refused():
    with pytest.raises(ValueError, match="solver='rust'"):
        _nonconvex().solve(solver="rust", cut_callback=lambda *a: [])


@built
def test_options_of_the_default_search_are_named():
    with pytest.warns(UserWarning, match="ignores strategy, cuts:"):
        _nonconvex().solve(solver="rust", strategy="depth_first", cuts="none")


# How the crate's answer is read. These need no solver.

GOOD = [2.0, 1.0, 0.0]  # objective 4


def _answer(status, x=None, bound=None):
    raw = dict(status=status, method="spatial", x=x, objective=4.0, bound=bound)
    raw.update(nodes=1, local_calls=0, rejected_points=0)
    return raw


def _read(status, x=None, bound=None, model=None):
    return _rust_result(model or _nonconvex(), _answer(status, x, bound), wall_time=0.1)


@pytest.mark.parametrize(
    "status, with_point, without",
    [
        ("optimal", "optimal", "unknown"),
        ("time_limit", "time_limit", "time_limit"),
        ("node_limit", "node_limit", "node_limit"),
        ("interrupted", "feasible", "unknown"),
        ("unresolved", "feasible", "unknown"),
        ("feasible", "feasible", "unknown"),
        ("unbounded", "unbounded", "unknown"),
        ("infeasible_or_unbounded", "feasible", "unknown"),
    ],
)
def test_statuses(status, with_point, without):
    bound = None if "unbounded" in status else 3.0
    r = _read(status, GOOD, bound)
    assert (r.status, r.termination) == (with_point, status)
    assert r.gap_certified == (status == "optimal")
    if status == "unbounded":
        assert r.bound is None and r.gap is None
    else:
        assert r.objective == pytest.approx(4.0)
    r = _read(status, None, bound)
    assert (r.status, r.x, r.gap_certified) == (without, None, False)


@pytest.mark.parametrize("status", ["optimal", "time_limit", "unbounded"])
def test_a_point_that_fails_the_declared_model_is_not_returned(status):
    r = _read(status, [0.5, 1.0, 0.0], 3.0)
    assert r.status == ("time_limit" if status == "time_limit" else "unknown")
    assert r.x is None and r.objective is None and r.bound is None and r.gap is None
    assert not r.gap_certified
    assert r.solver_stats["certificate/incumbent_unverified"] == 1.0


def test_the_bound_never_passes_the_objective():
    r = _read("optimal", GOOD, 4.0 + 1e-9)
    assert (r.status, r.bound) == ("optimal", r.objective)
    with pytest.raises(RuntimeError, match="lies past the objective"):
        _read("optimal", GOOD, 4.5)

    m = dm.Model("most")
    x = m.continuous("x", lb=0.0, ub=4.0)
    m.maximize(1.0 * x)
    r = _read("optimal", [4.0], 4.0 - 1e-9, m)
    assert (r.status, r.bound) == ("optimal", r.objective)
    with pytest.raises(RuntimeError, match="lies past the objective"):
        _read("optimal", [4.0], 3.5, m)
