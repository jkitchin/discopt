"""#2383: an interrupt while ``_solve_owns_model`` reads the entry state must
release the ownership claim.

Before #2383 the model was added to ``_SOLVE_OWNED_MODELS`` and only then were
its bounds read, outside the ``try``. A ``KeyboardInterrupt`` there left the
model owned for the rest of the context, so every later solve took itself for a
nested one, snapshotted nothing, and FBBT's tightening of ``x <= p`` leaked into
the declared ``x.ub`` -- the #1610 wrong-``optimal`` on a re-solve at a new
parameter value.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.modeling.core as core
import numpy as np
import pytest
from discopt.solver import solve_model


class _InterruptAfterClaim:
    """Wraps the owned-models ContextVar: the first ``set`` succeeds, then the
    next ``np.asarray`` (the entry's read of the bounds) raises."""

    def __init__(self, real, monkeypatch):
        self.real = real
        self.mp = monkeypatch
        self.fired = 0

    def get(self, *a):
        return self.real.get(*a)

    def reset(self, t):
        return self.real.reset(t)

    def set(self, v):
        token = self.real.set(v)
        self.mp.setattr(core, "_SOLVE_OWNED_MODELS", self.real)
        real_asarray = np.asarray

        def interrupted(*a, **k):
            self.mp.setattr(np, "asarray", real_asarray)
            self.fired += 1
            raise KeyboardInterrupt

        self.mp.setattr(np, "asarray", interrupted)
        return token


def _model():
    m = dm.Model("r2383")
    x = m.continuous("x", lb=0, ub=20)
    p = m.parameter("p", 8.0)
    m.maximize(x / (4 + x))
    m.subject_to(x <= p)
    return m, x, p


@pytest.mark.parametrize("entry", ["Model.solve", "solve_model"])
def test_interrupted_entry_releases_ownership(entry, monkeypatch):
    m, x, p = _model()
    run = (lambda: m.solve()) if entry == "Model.solve" else (lambda: solve_model(m))
    real_var = core._SOLVE_OWNED_MODELS
    wrapper = _InterruptAfterClaim(real_var, monkeypatch)
    monkeypatch.setattr(core, "_SOLVE_OWNED_MODELS", wrapper)
    with pytest.raises(KeyboardInterrupt):
        run()
    assert wrapper.fired == 1, "the simulated interrupt never fired"
    assert core._SOLVE_OWNED_MODELS is real_var
    assert id(m) not in real_var.get(), "model left marked as owned"
    assert id(m) not in core._SOLVE_ENTRY_BOXES.get()

    r = run()
    assert r.status == "optimal"
    assert r.value(x) == pytest.approx(8.0, abs=1e-5)
    assert float(x.ub) == 20.0, "FBBT tightening leaked into the declared bound"

    p.value = 10.0
    r = run()
    assert r.status == "optimal"
    assert r.value(x) == pytest.approx(10.0, abs=1e-5)
