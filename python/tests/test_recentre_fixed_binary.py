"""A recentred model keeps a fixed binary's box.

``recentre`` rebuilt every unshifted binary with ``Model.binary``'s [0, 1]. On a
presolved model (SCIP's transformed ``carton9`` written as ``.nl``, binaries fixed at
[1, 1]) the inner model was then a relaxation: its optimum set the fixed binary to 0,
the mapped point failed the original model, and the false-primal guard withheld it,
so the solve reported ``status="error"`` with no incumbent.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
from discopt.modeling._recentre import recentre
from discopt.modeling.core import VarType


def _model():
    m = dm.Model("fixed_binary")
    a = m.continuous("a", lb=1e6, ub=1e6 + 3)  # moved by the pass
    y = m.binary("y")
    y.lb = np.asarray(1.0)
    m.minimize((a - 1e6) + 5 * y)
    return m


def test_fixed_binary_keeps_its_box():
    m = _model()
    rc = recentre(m)
    assert rc is not None and "a" in rc.shifts
    inner = {v.name: v for v in rc.model._variables}["y"]
    assert inner.var_type is VarType.BINARY
    assert float(inner.lb) == 1.0 and float(inner.ub) == 1.0


def test_fixed_binary_solve_returns_its_point(monkeypatch):
    monkeypatch.setenv("DISCOPT_RECENTRE", "1")
    r = _model().solve(time_limit=30)  # backstop
    assert r.status == "optimal", r.status
    assert abs(float(r.x["y"]) - 1.0) <= 1e-9
    assert abs(r.objective - 5.0) <= 1e-6
