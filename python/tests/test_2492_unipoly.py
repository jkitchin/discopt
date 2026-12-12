"""#2492: exact FBBT through a row that is a polynomial in one variable.

``DISCOPT_FBBT_UNIPOLY`` (Rust ``presolve/univariate_poly.rs``). The row below is one
of MINLPLib gams02's head-loss curves: ``y = P(x)`` with ``P`` a cubic. FBBT encloses
``P`` as the sum of its monomials' ranges and moves neither ``x`` nor ``y``; the exact
preimage of ``y >= 0`` is ``x >= 7012.91`` and the exact image is ``y <= 62.07``.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt.modeling.core import Model
from discopt.tightening import fbbt_box

X_LO, X_HI, Y_HI = 6324.0, 15810.0, 87.6581


def _p(x):
    t = 0.001 * x
    return 0.0931081 * x - 7.21509 * t**2 + 0.1917443 * t**3 - 364.247


def _model() -> Model:
    m = Model("unipoly")
    x = m.continuous("x", lb=X_LO, ub=X_HI)
    y = m.continuous("y", lb=0.0, ub=Y_HI)
    t = 0.001 * x
    m.subject_to(y == 0.0931081 * x - 7.21509 * t**2 + 0.1917443 * t**3 - 364.247)
    m.minimize(x)
    return m


def _root() -> float:
    lo, hi = X_LO, X_HI
    assert _p(lo) < 0.0 < _p(hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _p(mid) < 0.0 else (lo, mid)
    return lo


def test_flag_is_default_on_with_an_opt_out(monkeypatch):
    # Graduated on its section 5 panel (performance-plan section 153).
    monkeypatch.delenv("DISCOPT_FBBT_UNIPOLY", raising=False)
    assert fbbt_box(_model(), max_iter=50).lb[0] > _root() - 0.05
    monkeypatch.setenv("DISCOPT_FBBT_UNIPOLY", "0")
    assert fbbt_box(_model(), max_iter=50).lb[0] < 6400.0


@pytest.mark.parametrize("flag", ["0", "1"])
def test_fbbt_box_shaves_x_and_y_only_under_the_flag(monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_FBBT_UNIPOLY", flag)
    bt = fbbt_box(_model(), max_iter=50)
    root = _root()
    ymax = float(np.max(_p(np.linspace(X_LO, X_HI, 200_001))))
    if flag == "0":
        assert bt.lb[0] < 6400.0 and bt.ub[1] > 87.0
        return
    # Tight, and never past the exact preimage / image.
    assert root - 0.05 < bt.lb[0] <= root
    assert ymax <= bt.ub[1] < ymax + 1.0
    # Feasible-point sampling: no point satisfying the row is cut.
    xs = np.linspace(X_LO, X_HI, 200_001)
    ys = _p(xs)
    keep = (ys >= 0.0) & (ys <= Y_HI)
    assert keep.sum() > 1000
    assert np.all(xs[keep] >= bt.lb[0]) and np.all(xs[keep] <= bt.ub[0])
    assert np.all(ys[keep] >= bt.lb[1]) and np.all(ys[keep] <= bt.ub[1])


@pytest.mark.parametrize("flag", ["0", "1"])
def test_solve_agrees_with_and_without_the_flag(monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_FBBT_UNIPOLY", flag)
    r = _model().solve(time_limit=60)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(_root(), rel=1e-6)
