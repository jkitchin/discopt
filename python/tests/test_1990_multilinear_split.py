"""#1990: products of three or more variables reach the native kernel as bilinear
chains (``_relax/multilinear_split.py``, ``DISCOPT_KERNEL_MULTILINEAR_SPLIT``).

The kernel's spec builder declines a relaxation with trilinear or multilinear
terms. On ex1252a (``aux * x0 * x3 * x18`` per line after the factorable lift) that
left the solve on the Python tree, ~280 nodes in 600 s; split, the kernel certifies
it in 2,048 nodes (``docs/dev/performance-plan.md`` §97).
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.model_utils import flat_variable_bounds

pytestmark = pytest.mark.usefixtures("python_routes")

_FLAG = "DISCOPT_KERNEL_MULTILINEAR_SPLIT"


def _model():
    m = dm.Model("ml")
    a = m.integer("a", lb=0, ub=3)
    b = m.integer("b", lb=1, ub=3)
    y = m.binary("y")
    f = m.continuous("f", lb=0.5, ub=4)
    g = m.continuous("g", lb=-2, ub=1)
    m.subject_to(a <= 3 * y)
    m.subject_to(a + b >= 2)
    m.subject_to(f + g >= 1)
    m.minimize(2.0 * f * a * b * y + a * b * g + 0.5 * f)
    return m


def _box(m):
    lb, ub = flat_variable_bounds(m)
    return np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)


@pytest.mark.parametrize("flag", ["0", "1"])
def test_solve_matches_and_routes(monkeypatch, flag):
    monkeypatch.setenv(_FLAG, flag)
    r = _model().solve(time_limit=60)
    assert r.status == "optimal"
    # min over the box: a*b*g with g = -2 and a*b = 9 needs y = 1, f >= 3 -> f = 3
    # 2*3*9 - 18 + 1.5 = 37.5; a = 0 (b >= 2) gives 0.25 with f = 0.5, g = 0.5.
    assert r.objective == pytest.approx(0.25, abs=1e-5)
    assert math.isfinite(r.bound) and r.bound <= r.objective + 1e-6
    assert set(r.x) == {"a", "b", "y", "f", "g"}
    split = (r.solver_stats or {}).get("tree/multilinear_split_cols")
    if flag == "1":
        assert r.algorithm_route.startswith("native-spatial")
        assert split == 5.0
    else:
        assert split is None


@pytest.mark.slow
@pytest.mark.correctness
def test_ex1252a_certifies_by_default(monkeypatch):
    """#1990's Done criterion: ex1252a certifies at 120 s on the default path.

    Before: the Python tree, bound 19,389 (incumbent 131,124) at 120 s. After: the
    kernel on the split, with the integral-point primal step, about 20 s here.
    """
    import os

    for flag in (_FLAG, "DISCOPT_NATIVE_NLP_PRIMAL", "DISCOPT_HOOK_INTEGRAL_POINTS"):
        monkeypatch.delenv(flag, raising=False)
    path = os.path.join(os.path.dirname(__file__), "data", "minlplib", "ex1252a.nl")
    r = dm.from_nl(path).solve(time_limit=120)
    opt = 128893.741
    assert r.status == "optimal", (r.status, r.objective, r.bound)
    assert r.objective == pytest.approx(opt, rel=1e-4)
    assert r.bound <= opt * (1 + 1e-6)
    assert r.algorithm_route.startswith("native-spatial")
