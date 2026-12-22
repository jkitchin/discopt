"""Points where a model divides by 0 behind a ``max``, and ``f(x) ** 0`` in a MILP."""

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import Model
from discopt.validation.domains import hidden_domain_rows

HIDERS = {
    "max": lambda e: dm.maximum(e, 0.3),
    "min": lambda e: dm.minimum(e, 0.3),
    "sign": lambda e: dm.sign(e),
}


def _solve(m):
    return m.solve(time_limit=30)


@pytest.mark.parametrize("hide", HIDERS)
@pytest.mark.parametrize(
    "f, lo, best",
    [
        (lambda x: 1 / x, 0, 1.0),
        (lambda x: x / x, 0, 1.0),
        (lambda x: x**-1, 0, 1.0),
        (lambda x: x**-2, 0, 1.0),
        (lambda x: x**-0.5, -3, 1.0),
        (lambda x: 1 / (2 * x + 2), -1, 0.0),
        (dm.log, 0, 1.0),
        (dm.log1p, -1, 0.0),
        (dm.atanh, -1, 0.0),
        (lambda x: dm.atanh(0.5 * x), -2, -1.0),
        (lambda x: dm.log(0.1 * x + 0.2), -2, -1.0),
        (lambda x: 1 / (x / 4 - 0.25), 1, 2.0),
    ],
)
def test_integer_optimum_is_where_the_model_is_defined(hide, f, lo, best):
    """Each certified ``lo``, where the function divides by 0 or is infinite."""
    m = Model()
    x = m.integer("x", lb=lo, ub=3)
    m.subject_to(HIDERS[hide](f(x)) <= 1e4)
    m.minimize(x)
    r = _solve(m)
    assert r.status == "optimal" and r.objective == pytest.approx(best, abs=1e-6)


def test_integer_denominator_whose_range_ends_at_zero_from_below():
    m = Model()
    x = m.integer("x", lb=-3, ub=0)
    m.subject_to(dm.maximum(1 / x, 0.3) <= 5)
    m.maximize(x)
    r = _solve(m)
    assert r.status == "optimal" and r.objective == pytest.approx(-1.0, abs=1e-6)


def test_each_element_of_an_integer_vector_denominator():
    m = Model()
    x = m.integer("x", shape=(2,), lb=0, ub=3)
    m.subject_to(dm.maximum(1 / x, 0.3) <= 5)
    m.minimize(x[0] + 2 * x[1])
    r = _solve(m)
    assert r.status == "optimal" and r.objective == pytest.approx(3.0, abs=1e-6)


@pytest.mark.parametrize("var", ["integer", "continuous"])
def test_a_pole_inside_the_box_is_never_the_answer(var):
    """``x != 0`` is no row there, so the point itself has to be refused."""
    m = Model()
    x = getattr(m, var)("x", lb=-3, ub=3)
    m.subject_to(dm.maximum(1 / x, -9) <= 1e4)
    m.minimize(x**2)
    r = _solve(m)
    assert r.x is None or float(r.x["x"]) != 0.0


@pytest.mark.parametrize("arg", [lambda x: x * x, lambda x: np.pi * x, lambda x: x**2 + x])
def test_an_integer_argument_at_an_infinite_end_is_never_the_answer(arg):
    """No row is known for these, so the point is refused."""
    m = Model()
    x = m.integer("x", lb=0, ub=3)
    m.subject_to(dm.maximum(dm.log(arg(x)), 0.3) <= 9)
    m.minimize(x)
    r = _solve(m)
    assert r.x is None or float(r.x["x"]) >= 0.5


def test_pole_rows_only_where_they_are_exact():
    m = Model()
    x, y = m.continuous("x", lb=0, ub=3), m.integer("y", lb=-3, ub=3)
    z, w = m.integer("z", lb=1, ub=3), m.integer("w", lb=0, ub=3)
    m.minimize(dm.maximum(1 / x, 0) + dm.maximum(1 / y, 0) + dm.maximum(1 / z, 0))
    assert hidden_domain_rows(m) == []
    m.subject_to(1 / w <= 5)  # nothing hides this one
    assert hidden_domain_rows(m) == []
    m.subject_to(dm.maximum(1 / w, 0) <= 5)
    assert len(hidden_domain_rows(m)) == 1


@pytest.mark.parametrize(
    "f, lo, best",
    [
        (dm.exp, 0, 1.0),
        (lambda x: x**3, 0, 1.0),
        (lambda x: 2 * dm.exp(x) ** 0 - 1, 0, 1.0),
        (lambda x: 1 / x, 0, 1.0),
        (dm.log, -2, 1.0),
    ],
)
@pytest.mark.parametrize("where", ["row", "objective"])
def test_zero_power_in_an_all_integer_model(f, lo, best, where):
    """``RuntimeError: the Rust MILP engine declined a model routed as a pure MILP``."""
    m = Model()
    x = m.integer("x", lb=lo, ub=3)
    one = f(x) ** 0
    if where == "row":
        m.subject_to(one + x >= 2)
        m.minimize(x)
    else:
        m.subject_to(x >= 1)
        m.minimize(x + one - 1)
    r = _solve(m)
    assert r.status == "optimal" and r.objective == pytest.approx(best, abs=1e-6)


def test_zero_power_of_a_vector_and_as_a_factor():
    m = Model()
    x = m.integer("x", shape=(3,), lb=0, ub=4)
    m.subject_to(dm.exp(x) ** 0 + x >= 2)
    m.subject_to(dm.sum(x * dm.exp(x) ** 0) >= 5)
    m.minimize(np.array([1.0, 2.0, 3.0]) @ x)
    r = _solve(m)
    assert r.status == "optimal" and r.objective == pytest.approx(8.0, abs=1e-6)


def test_zero_power_beside_a_real_nonlinearity_is_not_a_milp():
    from discopt.solver import _milp_is_exactly_linear

    m = Model()
    x = m.integer("x", lb=0, ub=4)
    m.subject_to(dm.exp(x) ** 0 + dm.exp(x) <= 9)
    m.maximize(x)
    assert not _milp_is_exactly_linear(m)
    r = _solve(m)
    assert r.status == "optimal" and r.objective == pytest.approx(2.0, abs=1e-6)
