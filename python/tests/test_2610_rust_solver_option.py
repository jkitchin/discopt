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
def test_a_python_function_is_refused():
    """The documented error; it was a ``TypeError`` about an "expression type"."""
    m = dm.Model()
    x = m.continuous("x", 2, lb=0, ub=1)
    square = dm.external(lambda v: float(v @ v), jac=lambda v: 2 * v, shape=(), name="square")
    m.minimize(square(x) - x[0])
    with pytest.raises(ValueError, match="square.* is a Python function"):
        m.solve(solver="rust")


@built
def test_callbacks_are_refused():
    with pytest.raises(ValueError, match="solver='rust'"):
        _nonconvex().solve(solver="rust", node_callback=lambda *a: None)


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
