"""#2535: ``oa_rounding`` starts each completion from the projection LP's point.

The rounding MILP prices only the integer columns' distance to the reference and the
cut slacks, so a continuous column in no priced row is left at whatever vertex the
engine returns. On routingdelay_bigm two free columns came back at 1575.6 and 507
(24.3 and 3.6 at the reference) and every completion stopped at its iteration limit.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt import Model
from discopt._relax import primal_heuristics as P


def _model() -> Model:
    """``w`` is free and appears only in ``w - x >= 0``: any ``w >= x`` is optimal for
    a MILP that does not price it."""
    m = Model("oa_project")
    x = m.continuous("x", lb=0.0, ub=10.0)
    w = m.continuous("w", lb=-1e20, ub=1e20)
    z = m.integer("z", lb=0, ub=5)
    m.subject_to(w - x >= 0.0)
    m.subject_to(x + z <= 6.0)
    m.subject_to(x * x >= z)
    m.minimize((x - 2.0) ** 2 + 0.01 * w * w + z)
    return m


def _box(m):
    lb, ub = (np.asarray(v, dtype=np.float64) for v in P._get_variable_bounds(m))
    return lb, ub


@pytest.mark.smoke
@pytest.mark.parametrize("engine", ["rust", "highs"])
def test_projection_moves_free_columns_to_the_reference_and_keeps_the_integers(engine):
    if engine == "highs":
        pytest.importorskip("highspy")
    m = _model()
    im = np.asarray(P._get_integer_mask(m), dtype=bool)
    lb, ub = _box(m)
    ref = np.array([2.0, 2.5, 3.4])
    xm = np.array([2.0, 1575.6, 3.0])  # an optimal MILP vertex with w far away
    y = P._oa_project_start(m, xm, ref, im, None, [], (lb, ub), engine, None)
    assert y is not None
    np.testing.assert_array_equal(y[im], xm[im])
    assert abs(y[1] - 2.5) < 1e-6, y  # w at the reference, still >= x
    assert y[1] - y[0] >= -1e-9 and y[0] + y[2] <= 6.0 + 1e-9


@pytest.mark.smoke
def test_oa_rounding_completes_from_the_projected_start(monkeypatch):
    starts: list = []
    real = P.subnlp

    def spy(model, x, **k):
        starts.append(np.array(x, dtype=np.float64, copy=True))
        return real(model, x, **k)

    projected: list = []
    real_proj = P._oa_project_start

    def proj_spy(*a, **k):
        y = real_proj(*a, **k)
        projected.append(None if y is None else y.copy())
        return y

    monkeypatch.setattr(P, "subnlp", spy)
    monkeypatch.setattr(P, "_oa_project_start", proj_spy)
    m = _model()
    out = P.oa_rounding(m, np.array([2.0, 2.5, 3.4]), deadline=None)
    assert projected and starts, "no completion ran"
    assert projected[0] is not None
    np.testing.assert_allclose(starts[0], projected[0])
    assert out is not None


@pytest.mark.smoke
def test_the_opt_out_starts_from_the_milp_point(monkeypatch):
    monkeypatch.setenv("DISCOPT_OA_PROJECT_START", "0")
    called: list = []
    monkeypatch.setattr(P, "_oa_project_start", lambda *a, **k: called.append(1))
    P.oa_rounding(_model(), np.array([2.0, 2.5, 3.4]), deadline=None)
    assert not called
