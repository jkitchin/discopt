"""#2469: the direct enclosure of a product of variables equals the general path's.

``_Builder._var_product_bounds`` skips reconstructing ``x_i * x_j * ...`` and walking
it with ``evaluate_interval``. That is only allowed because it computes the same
floats; these builds compare it, on every product it answers, with the walk it
replaces, over boxes with infinities, zeros, subnormal products and mixed signs.
"""

from __future__ import annotations

import math
import struct

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import uniform_relax as U
from discopt._relax.convexity.interval_eval import evaluate_interval

_INF = math.inf
# (lb, ub) per variable: each class of endpoint the product rounding treats apart.
_BOXES = [
    (-2.0, 3.0),
    (0.0, 5.0),
    (-_INF, 4.0),
    (1e-200, 1e-150),
    (-1e-170, 1e-160),
    (0.0, _INF),
    (-_INF, _INF),
    (-7.5, -0.25),
    (0.0, 0.0),
    (3.0, 3.0),
]


def _bits(x: float) -> int:
    return struct.unpack("<q", struct.pack("<d", x))[0]


def _general(ctx, node) -> tuple[float, float]:
    enc = evaluate_interval(ctx._expr(node), ctx.model, ctx._ivbox)
    lo = float(np.asarray(enc.lo).reshape(()))
    hi = float(np.asarray(enc.hi).reshape(()))
    return (lo if math.isfinite(lo) else -_INF, hi if math.isfinite(hi) else _INF)


@pytest.fixture
def spy(monkeypatch):
    seen = {"checked": 0, "declined": 0}
    orig = U._Builder._var_product_bounds

    def wrapped(self, node):
        got = orig(self, node)
        if got is None:
            seen["declined"] += 1
            return None
        exp = _general(self, node)
        assert (_bits(got[0]), _bits(got[1])) == (_bits(exp[0]), _bits(exp[1])), (got, exp)
        seen["checked"] += 1
        return got

    monkeypatch.setattr(U._Builder, "_var_product_bounds", wrapped)
    return seen


def _model(scalar: bool):
    m = dm.Model("prod_bounds")
    if scalar:
        xs = [m.continuous(f"x{i}", lb=lo, ub=hi) for i, (lo, hi) in enumerate(_BOXES)]
    else:
        lb = np.array([b[0] for b in _BOXES])
        ub = np.array([b[1] for b in _BOXES])
        x = m.continuous("x", shape=(len(_BOXES),), lb=lb, ub=ub)
        xs = [x[i] for i in range(len(_BOXES))]
    n = len(xs)
    terms = []
    for i in range(n):
        for j in range(i + 1, n):
            terms.append(xs[i] * xs[j])
    for i in range(n - 2):
        terms.append(xs[i] * xs[i + 1] * xs[i + 2])
    terms.append(xs[0] ** 2 * xs[1])  # an exponent != 1: declined, general path
    m.minimize(dm.sum(terms))
    for k, t in enumerate(terms[:20]):
        m.subject_to(t <= 10.0 + k)
    return m


@pytest.mark.parametrize("scalar", [True, False])
@pytest.mark.parametrize("kernel", [True, False])
def test_var_product_bounds_bit_identical(spy, scalar, kernel):
    U.build_uniform_relaxation(
        _model(scalar), skip_separable_floor=kernel, skip_convex_lift=kernel
    )
    n = len(_BOXES)
    # Every pairwise and every chained triple product is answered directly.
    assert spy["checked"] >= n * (n - 1) // 2 + (n - 2)
    assert spy["declined"] >= 1
