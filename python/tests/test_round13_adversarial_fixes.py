"""Defects found by adversarial testing of the whole package, one section per layer."""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.export.nl import _NLWriter, _rust_nl_text, nl_column_order
from discopt.ro import EllipsoidalUncertaintySet, RobustCounterpart


# ---------------------------------------------------------------- .nl export
@pytest.mark.parametrize("kinds", itertools.product("cbi", repeat=3))
def test_the_two_nl_writers_order_nonlinear_binaries_and_integers_alike(kinds):
    m = dm.Model("order")
    make = {
        "c": lambda n: m.continuous(n, lb=-1, ub=2),
        "b": m.binary,
        "i": lambda n: m.integer(n, lb=-3, ub=4),
    }
    x = [make[k](f"x{j}") for j, k in enumerate(kinds)]
    free = m.integer("free", lb=0, ub=3)
    flag = m.binary("flag")
    m.minimize(x[0] * x[1] * x[2] + free + flag)
    m.subject_to(x[1] * x[2] + free - flag <= 3)
    m.subject_to(x[0] * x[1] >= -5)
    text = _rust_nl_text(m)
    assert text is not None and text == _NLWriter(m).write()
    assert sorted(nl_column_order(m).tolist()) == list(range(5))


# ------------------------------------------------------- robust optimisation
def _ellipsoid(Sigma, k=2):
    m = dm.Model("set")
    return EllipsoidalUncertaintySet(m.parameter("p", np.ones(k)), rho=1.0, Sigma=Sigma)


def test_a_singular_covariance_has_no_risk_in_its_null_space():
    rng = np.random.default_rng(0)
    for _ in range(200):
        k = int(rng.integers(2, 9))
        V = rng.integers(-4, 5, (k, int(rng.integers(1, k)))).astype(float)
        safe = np.linalg.svd(V.T)[2][-1]  # V' safe = 0, so safe' Sigma safe = 0
        L = _ellipsoid(V @ V.T, k).Sigma_sqrt
        assert np.allclose(L @ L.T, V @ V.T, atol=1e-12 * max(1.0, np.abs(V @ V.T).max()))
        assert np.linalg.norm(L.T @ safe) < 1e-10


def test_a_robust_row_that_is_tight_without_risk_keeps_its_only_points():
    m = dm.Model("tight")
    x = m.integer("x", shape=(2,), lb=[-2, -3], ub=[-1, 0])
    p = m.parameter("p", np.array([-1.0, -1.0]))
    m.maximize(-3 * x[0] - 3 * x[1])
    m.subject_to(p[0] * x[0] + p[1] * x[1] >= 4)
    # Its risk at (-2, -2) is 0. It was computed as 4e-8, which left no point.

    unc = EllipsoidalUncertaintySet(p, rho=1.0, Sigma=[[2.0, -2.0], [-2.0, 2.0]])
    RobustCounterpart(m, unc).formulate()
    r = m.solve(time_limit=30)
    assert r.status == "optimal" and r.objective == pytest.approx(12.0)
    assert np.allclose(r.x["x"], [-2, -2])


@pytest.mark.parametrize(
    "Sigma, why",
    [
        ([[1.0, 0.9], [0.0, 1.0]], "symmetric"),
        ([[1.0, 2.0], [2.0, 1.0]], "semi-definite"),
        ([[-1.0, 0.0], [0.0, 1.0]], "semi-definite"),
        ([[0.0, 1.0], [1.0, 1.0]], "symmetric|semi-definite"),
        ([[1.0, np.nan], [np.nan, 1.0]], "finite"),
    ],
)
def test_a_matrix_that_is_no_covariance_is_refused(Sigma, why):
    with pytest.raises(ValueError, match=why):
        _ellipsoid(Sigma)


# ---------------------------------------------------------------------- MILP
@pytest.mark.parametrize(
    "a, rhs, feasible",
    [
        ((1, -3, 4), -3.1, False),
        ((4, -6, 8), 5, False),
        ((4, -6, 8), 6, True),
        ((0.5, 0.75, 1.25), 0.125, False),
    ],
)
def test_a_row_no_integers_can_meet_needs_no_search(a, rhs, feasible):
    m = dm.Model("gcd")
    x = [m.integer(f"x{j}", lb=-1000, ub=1000) for j in range(3)]
    m.subject_to(sum(c * v for c, v in zip(a, x)) == rhs)
    m.minimize(0 * x[0])
    r = m.solve(time_limit=20)
    assert r.status == ("optimal" if feasible else "infeasible")
    if not feasible:
        assert r.node_count == 0


# ----------------------------------------------------------------------- IIS
@pytest.mark.parametrize("objective", [lambda x: x * x, lambda x: dm.exp(x)])
def test_an_iis_does_not_depend_on_the_objective(objective):
    m = dm.Model("iis")
    x = m.integer("x", lb=0, ub=5)
    y = m.continuous("y", lb=0, ub=5)
    m.subject_to(x + y >= 8)
    m.subject_to(x - y >= 3)
    m.subject_to(x <= 4)
    m.minimize(objective(x))
    with_, without = (m.compute_iis(include_integrality=i) for i in (True, False))
    assert [str(c) for c in with_.constraints] == [str(c) for c in without.constraints]
    assert len(with_.constraints) == 2
