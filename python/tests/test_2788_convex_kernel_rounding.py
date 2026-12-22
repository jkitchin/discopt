"""The convex kernel on a row whose terms are near 1e8-1e10 and cancel (#2788's class).

#2797 fixed the outer-approximation tangents, the root cuts and the MILP presolve. The
kernel rewrites its cuts from slacks to variables in ``substitute_slacks``, which has the
same rounding, and it still certified 1 where the optimum is 2. Each model plants a point
that is feasible in exact arithmetic, so no reference solver is involved.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

import numpy as np
import pytest
from discopt import Model
from discopt import modeling as dm
from discopt.validation.feasibility import verify_point


def _planted(seed: int, quadratic: bool):
    """A random member of the class: ``sum a x + d t + sum a y + d z <= r`` with a planted
    point that leaves a slack of ``1e-5 d`` to ``0.1 d``."""
    rng = random.Random(seed)
    scale = 10 ** rng.uniform(1, 4.3)
    k = rng.choice((3, 10, 30, 100))
    d = 10 ** rng.uniform(-3, 0)
    width = 10 ** rng.uniform(-3, -0.5)
    nb = rng.choice((1, 1, 3))
    m = Model()
    rep = rng.choice(("rep", "rand")) == "rep"
    a = [scale if rep else rng.uniform(0.3, 1) * scale for _ in range(k)]
    lo = [scale if rep else rng.uniform(0.3, 1) * scale for _ in range(k)]
    x = [m.continuous(f"x{i}", lb=lo[i], ub=lo[i] * (1 + width)) for i in range(k)]
    t = [m.continuous(f"t{i}", lb=1, ub=2) for i in range(k - 1)]
    y = [m.continuous(f"y{i}", lb=-lo[i], ub=-lo[i] * (1 - width)) for i in range(k)]
    z = [m.binary(f"z{i}") for i in range(nb)]
    w = m.continuous("w", lb=-2, ub=1)
    parts = [
        [a[i] * x[i] for i in range(k)],
        [d * v for v in t],
        [a[i] * y[i] for i in range(k)],
        [d * v for v in z],
    ]
    rng.shuffle(parts)
    exact = Fraction(d) * (k - 1 + nb)
    rhs = math.nextafter(float(exact) + d * 10 ** rng.uniform(-5, -1), math.inf)
    assert exact < Fraction(rhs)
    m.subject_to(dm.sum([p for part in parts for p in part]) <= rhs)
    if quadratic:
        m.subject_to(w**2 <= 2)
    m.maximize(dm.sum(z) + w)
    witness = np.array(lo + [1.0] * (k - 1) + [-v for v in lo] + [1.0] * nb + [1.0])
    return m, witness, nb + 1.0


def _assert_bound_admits(model, witness, value, **solve):
    assert verify_point(model, witness).ok, "the planted point must be feasible"
    r = model.solve(threads=1, **solve)
    assert r.status != "infeasible", r.algorithm_route
    if r.bound is not None and r.bound_valid:
        assert r.bound >= value - 1e-6, (r.bound, r.algorithm_route)
    assert not (r.gap_certified and r.objective < value - 1e-4), (r.objective, r.algorithm_route)
    return r


@pytest.mark.parametrize("kernel", ["1", "0"])
@pytest.mark.parametrize("seed", [324, 487, 500, 837, 1263])
def test_convex_kernel_and_nlp_bb_keep_the_optimum(monkeypatch, seed, kernel):
    monkeypatch.setenv("DISCOPT_CONVEX_MINLP_ROUTE", "0")
    monkeypatch.setenv("DISCOPT_CONVEX_KERNEL", kernel)
    m, witness, value = _planted(seed, quadratic=True)
    _assert_bound_admits(m, witness, value, time_limit=5)
