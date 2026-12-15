"""#2580: the native kernel's repair acceptance must match publication's.

The incumbent pricer (``_native_kernel_incumbent_value``) and the certified-exit
repair (``_native_kernel_noise_repair``) discarded a repaired point whenever
``repair_point`` left ``excess_after > 0.0``. The publication repair (#1537 E)
adopts any repaired point that ``verify_point`` accepts. Reported on a cstr nt=5
hull instance: one priced point repaired from 9.6e-7 to 2.5e-17, the pricer kept
the unrepaired objective 3.0088484579, the tree fathomed against it and exited
``optimal``, and publication then adopted the same repaired point at
3.00887206613 and withdrew the certificate.

``repair_point`` is wrapped here so a successful repair reports a sub-ULP
residual, the state the reporter traced; the point it returns is the real one.
"""

from __future__ import annotations

import dataclasses

import discopt.modeling as dm
import discopt.solver as SV
import discopt.validation.feasibility as FE
import numpy as np
import pytest
from discopt.validation.feasibility import verify_point

SUB_ULP = 2.531444007312758e-17  # the excess_after in the #2580 trace


def _hyperbola():
    m = dm.Model("hyperbola")
    x = m.continuous("x", lb=0.5, ub=4.0)
    y = m.continuous("y", lb=0.5, ub=4.0)
    m.subject_to(x * y == 2.0)
    m.minimize(x + y)
    return m


@pytest.fixture
def sub_ulp_repair(monkeypatch):
    real = FE.repair_point
    calls = {"n": 0}

    def wrapped(*args, **kwargs):
        rep = real(*args, **kwargs)
        if rep.x is None:
            return rep
        calls["n"] += 1
        return dataclasses.replace(rep, excess_after=SUB_ULP)

    monkeypatch.setattr(FE, "repair_point", wrapped)
    return calls


@pytest.mark.unit
def test_pricer_prices_a_repair_left_at_sub_ulp_excess(sub_ulp_repair):
    m = _hyperbola()
    x0 = np.array([1.4, 2.0 / 1.4 - 4e-7])  # inside verify_point's allowance
    assert verify_point(m, x0).ok
    price = SV._native_kernel_incumbent_value(m, None, 1.0, 0.0, 2)
    v = price(x0, float(x0.sum()))
    assert sub_ulp_repair["n"] == 1  # the probe fired
    assert isinstance(v, float)
    rep = price.repaired[x0.tobytes()]
    assert verify_point(m, rep).ok
    # priced at the repaired point, the value publication will report
    assert v == pytest.approx(float(rep.sum()), abs=0, rel=1e-15)
    assert v > float(x0.sum())


@pytest.mark.unit
def test_noise_repair_keeps_a_repair_left_at_sub_ulp_excess(sub_ulp_repair):
    m = _hyperbola()
    x0 = np.array([np.sqrt(2.0), np.sqrt(2.0) - 4e-7])
    opt = 2.0 * np.sqrt(2.0)
    out = SV._native_kernel_noise_repair(m, x0, None, opt - 1e-9, 1e-6, None)
    assert sub_ulp_repair["n"] == 1
    assert out is not None
    x_rep, obj = out
    assert verify_point(m, x_rep).ok and obj == pytest.approx(opt, abs=1e-6)
    # the gap test still decides: a bound the repaired objective does not close
    assert SV._native_kernel_noise_repair(m, x0, None, opt - 1e-3, 1e-6, None) is None


@pytest.mark.unit
def test_pricer_still_rejects_a_repaired_point_that_fails_verification(monkeypatch):
    # Dropping the strict-zero gate must not admit an unverified point: a "repair"
    # that moves the point off its row is refused and the point priced as it is.
    m = _hyperbola()
    x0 = np.array([1.4, 2.0 / 1.4 - 4e-7])
    real = FE.repair_point
    calls = {"n": 0}

    def bad(*args, **kwargs):
        rep = real(*args, **kwargs)
        calls["n"] += 1
        return dataclasses.replace(rep, x=np.array([1.4, 2.0]), excess_after=0.0)

    monkeypatch.setattr(FE, "repair_point", bad)
    price = SV._native_kernel_incumbent_value(m, None, 1.0, 0.0, 2)
    v = price(x0, float(x0.sum()))
    assert calls["n"] == 1
    assert v == pytest.approx(float(x0.sum()), abs=0, rel=1e-15)
    assert x0.tobytes() not in price.repaired
