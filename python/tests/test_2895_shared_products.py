"""#2895 -- one auxiliary column per distinct integer product, not one per occurrence.

The integer-bilinear lift is exact at integral points however many copies of
``v = e * x`` it mints, but not in the LP, which can take the objective's copy low and a
constraint's copy high. ``lop97icx`` had 420 columns for 68 products: LP value 2547
against 3847.6 with one column each.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.integer_product_reform import reformulate_integer_bilinear
from discopt._relax.problem_classifier import dense_A, extract_lp_data
from scipy.optimize import linprog

pytestmark = pytest.mark.smoke

FLAG = "DISCOPT_INTEGER_PRODUCT_SHARED"
N, X_UB = 3, 4


def _line_plan(seed: int):
    """Lines of integer frequency ``x`` with an optional extra coach ``y``: pay for
    ``x*y`` in the objective, carry passengers with it in two capacity rows."""
    rng = np.random.default_rng(seed)
    cost, extra = rng.integers(8, 20, N), rng.integers(3, 9, N)
    use = np.array([[1, 1, 0], [0, 1, 1]])
    demand = rng.integers(7, 14, 2)
    m = dm.Model(f"lines{seed}")
    x = [m.integer(f"x{i}", lb=0, ub=X_UB) for i in range(N)]
    y = [m.integer(f"y{i}", lb=0, ub=1) for i in range(N)]
    for r in range(2):
        m.subject_to(sum((3 + y[i]) * x[i] for i in range(N) if use[r, i]) >= int(demand[r]))
    m.minimize(sum(int(cost[i]) * x[i] + int(extra[i]) * (y[i] * x[i]) for i in range(N)))
    best = min(
        float(cost @ np.array(xs) + extra @ (np.array(xs) * np.array(ys)))
        for xs in itertools.product(range(X_UB + 1), repeat=N)
        for ys in itertools.product((0, 1), repeat=N)
        if np.all(use @ ((3 + np.array(ys)) * np.array(xs)) >= demand)
    )
    return m, best


def _lift(seed: int, flag: str, monkeypatch):
    monkeypatch.setenv(FLAG, flag)
    model, best = _line_plan(seed)
    lifted = reformulate_integer_bilinear(model)
    assert lifted is not model
    products = sum(v.name.startswith("_ipx_v") for v in lifted._variables)
    d = extract_lp_data(lifted)
    res = linprog(
        d.c, A_eq=dense_A(d.A_eq), b_eq=d.b_eq, bounds=list(zip(d.x_l, d.x_u, strict=True))
    )
    assert res.status == 0
    return products, res.fun + d.obj_const, best


@pytest.mark.parametrize("seed", range(4))
def test_one_column_per_product_and_a_valid_tighter_lp(seed, monkeypatch):
    n_old, lp_old, best = _lift(seed, "0", monkeypatch)
    n_new, lp_new, _ = _lift(seed, "1", monkeypatch)
    # x1*y1 is in both capacity rows and the objective.
    assert (n_old, n_new) == (7, 3)
    assert lp_old < lp_new - 1e-3
    assert lp_new <= best + 1e-6


@pytest.mark.parametrize("flag", ["0", "1"])
@pytest.mark.parametrize("seed", range(4))
def test_the_lift_keeps_the_enumerated_optimum(seed, flag, monkeypatch):
    monkeypatch.setenv(FLAG, flag)
    model, best = _line_plan(seed)
    r = model.solve(time_limit=30)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(best, abs=1e-6)


def test_sharing_does_not_change_which_lifts_the_blowup_guard_accepts(monkeypatch):
    """The guard counts occurrences, as it did when each had its own column."""
    monkeypatch.setenv(FLAG, "1")
    m = dm.Model("many")
    x, y = m.integer("x", lb=0, ub=1023), m.integer("y", lb=0, ub=1023)
    m.subject_to(x + y >= 2)
    m.minimize(sum((k + 1) * (x * y) for k in range(120)))  # 1,200 bit products
    assert reformulate_integer_bilinear(m) is m
