"""verify_point on a 32-bit ``intp`` platform (wasm32 / Pyodide).

The vectorized ``verify_point`` passed int64 per-variable sizes to ``np.repeat``,
which casts its counts to ``intp`` under the "safe" rule. On wasm32 ``intp`` is
int32, so the cast raised ``TypeError: Cannot cast array data from dtype('int64')
to dtype('int32')`` and every certificate in the browser page was downgraded to
"feasible, uncertified" (release/v0.16.0 browser-page CI). A 64-bit host cannot
reproduce the cast failure directly, so these tests give ``feasibility`` a numpy
whose ``intp`` is int32 and whose ``np.repeat`` applies the same "safe" rule.
"""

import types

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation import feasibility


class _Numpy32(types.ModuleType):
    """numpy as ``feasibility`` would see it on wasm32: ``intp`` is int32, and
    ``np.repeat`` refuses counts that do not cast safely to it."""

    def __init__(self, calls):
        super().__init__("numpy_wasm32")
        self.intp = np.int32
        self._calls = calls

    def __getattr__(self, name):
        return getattr(np, name)

    def repeat(self, a, repeats, axis=None):
        r = np.asarray(repeats)
        if r.dtype.kind in "iu" and not np.can_cast(r.dtype, np.int32, "safe"):
            raise TypeError(
                f"Cannot cast array data from dtype('{r.dtype}') to dtype('int32') "
                "according to the rule 'safe'"
            )
        self._calls.append(r.dtype)
        return np.repeat(a, repeats, axis=axis)


@pytest.fixture
def wasm32_repeat(monkeypatch):
    calls = []
    monkeypatch.setattr(feasibility, "np", _Numpy32(calls))
    return calls


def _model():
    m = dm.Model()
    x = m.continuous("x", shape=(3,), lb=0, ub=4)
    y = m.integer("y", lb=0, ub=5)
    b = m.binary("b")
    m.minimize(dm.sum(x) + y + b)
    m.subject_to(x[0] + y >= 1)
    return m


def test_verify_point_accepts_on_32bit_intp(wasm32_repeat):
    m = _model()
    r = feasibility.verify_point(m, np.array([0.5, 1.0, 2.0, 1.0, 0.0]))
    assert r.ok, r.reason
    assert wasm32_repeat, "the vectorized path (np.repeat) was not reached"


def test_verify_point_rejects_fractional_integer_on_32bit_intp(wasm32_repeat):
    m = _model()
    r = feasibility.verify_point(m, np.array([0.5, 1.0, 2.0, 1.5, 0.0]))
    assert not r.ok
    assert wasm32_repeat, "the vectorized path (np.repeat) was not reached"
