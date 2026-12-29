"""#2736: an explicit ``abs_gap_tolerance`` keeps the native ReLU separator.

The callback guard sent the built-in ideal-ReLU ``cut_callback`` to the Python
spatial tree whenever ``abs_gap_tolerance`` was explicit and numerically below
``gap_tolerance`` -- an absolute gap (objective units) compared with a relative
one (dimensionless). Explicit ``1e-6``, the Rust engine's own default, moved a
1-node native solve to a 71-node spatial one. Both native engines take the
absolute tolerance, so the comparison is gone.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_2157_relu_native_cuts import _build, _enumerated_min, _net

ATOLS = [None, 0.0, 1e-8, 1e-6, 1e-5, 1e-3]


def _check(r, nn, net, atol):
    assert r.status == "optimal", r.status
    assert r.gap_certified and r.bound_valid
    assert "native-relu-cuts" in (r.algorithm_route or ""), r.algorithm_route
    assert nn.cut_callback.n_calls > 0
    # Independent checks: the point is in the box, the network reproduces the
    # objective, the grid oracle bounds it, and the requested gap holds.
    inputs = np.asarray(r.x["p_input"], dtype=float).reshape(1, -1)
    assert np.all(np.abs(inputs) <= 1.0 + 1e-9)
    assert abs(float(net.forward(inputs)[0, 0]) - float(r.objective)) <= 1e-6
    assert float(r.objective) <= _enumerated_min(net) + 1e-6
    gap = float(r.objective) - float(r.bound)
    assert gap >= -1e-9
    rel = gap / max(abs(float(r.objective)), abs(float(r.bound)), 1e-10)
    assert rel <= 1e-4 or gap <= (1e-6 if atol is None else atol) + 1e-12


@pytest.mark.parametrize("atol", ATOLS, ids=[str(a) for a in ATOLS])
def test_rust_engine_keeps_native_cuts(atol, monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", "rust")
    net = _net([2, 8, 8, 1], 1)
    m, nn = _build(net, True)
    kw = {} if atol is None else {"abs_gap_tolerance": atol}
    r = m.solve(threads=1, time_limit=60, gap_tolerance=1e-4, cut_callback=nn.cut_callback, **kw)
    _check(r, nn, net, atol)
    assert "Rust MILP engine" in r.algorithm_route


@pytest.mark.requires_highs
@pytest.mark.parametrize("atol", [0.0, 1e-8, 1e-6, 1e-3], ids=["0", "1e-8", "1e-6", "1e-3"])
def test_highs_root_separation_keeps_native_cuts(atol, monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")  # the HiGHS route is the opt-in (#2868)
    net = _net([2, 8, 8, 1], 1)
    m, nn = _build(net, True)
    r = m.solve(
        threads=1,
        time_limit=60,
        gap_tolerance=1e-4,
        cut_callback=nn.cut_callback,
        abs_gap_tolerance=atol,
    )
    _check(r, nn, net, atol)
    assert "HiGHS" in r.algorithm_route


def test_wrapped_callback_still_takes_the_ordinary_route():
    net = _net([3, 8, 8, 1], 0)  # a smaller one is settled before it needs a cut
    m, nn = _build(net, True)

    def cb(ctx, model):
        return nn.cut_callback(ctx, model)

    r = m.solve(time_limit=120, cut_callback=cb, abs_gap_tolerance=1e-8, trust_cuts=True)
    assert r.status == "optimal"
    assert "native-relu-cuts" not in (r.algorithm_route or "")
    assert nn.cut_callback.n_calls > 0
