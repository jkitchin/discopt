"""GDP plan Phase 0: ``build_spatial_kernel_spec`` names the check behind a decline.

A hull lowering's eps-perspective quotient ``x / (y + eps)`` gives an ``exp`` atom a
root interval near ``U / eps``, which ``_uni_root_ok`` refuses (rightly). Before this
change a caller could see only ``None``: every decline returned bare, the sub-box
retry ran on a fresh reason list and threw the first attempt's reasons away, and the
non-algebraic-row decline (a model still holding indicator rows) said nothing. The
``reasons`` list is diagnostics only; these tests also pin that it changes no spec.
"""

from __future__ import annotations

import discopt._relax.spatial_producer as sp
import discopt._relax.uniform_relax as ur
import discopt.modeling as dm
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    # The sub-box retry is default ON; pin it so the retry test exercises it.
    monkeypatch.setenv("DISCOPT_KERNEL_SUBBOX_PROBE", "1")


def _quotient_model() -> dm.Model:
    """``exp(x / y)`` with ``y`` down to 1e-8: the hull's perspective shape in small."""
    m = dm.Model("quotient")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.continuous("y", lb=1e-8, ub=1.0)
    m.subject_to(dm.exp(x / y) <= 5.0)
    m.minimize(-x + y)
    return m


def _admitted_model() -> dm.Model:
    m = dm.Model("admitted")
    x = m.continuous("x", lb=0.5, ub=3.0)
    y = m.continuous("y", lb=-2.0, ub=2.0)
    m.subject_to(x * y + dm.exp(x) <= 8.0)
    m.minimize(x**2 - y)
    return m


def test_root_interval_decline_names_atom_and_interval():
    reasons: list[str] = []
    assert sp.build_spatial_kernel_spec(_quotient_model(), reasons=reasons) is None
    assert reasons, "a decline must say why"
    (msg,) = [r for r in reasons if "univariate root interval" in r]
    assert "exp" in msg
    # t = x / y over [0, 10] x [1e-8, 1]: the hull's U / eps blow-up, named.
    assert "t=[0, 1e+09]" in msg


def test_subbox_retry_keeps_both_attempts_reasons(monkeypatch):
    """Force a probe-dependent decline on the default probe so the sub-box retry
    runs, then let the retry decline at the root-interval check. Both must be
    reported; the retry used to run with a fresh list and drop the first."""
    real_build = ur.build_uniform_relaxation
    calls = {"n": 0}

    class _NoRows:
        class model:  # noqa: N801 - a stand-in for the relaxation's ``.model``
            _A_ub = None

    def fake_build(model, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:  # the default probe box's structure build
            return _NoRows()
        return real_build(model, *a, **k)

    monkeypatch.setattr(ur, "build_uniform_relaxation", fake_build)
    reasons: list[str] = []
    assert sp.build_spatial_kernel_spec(_quotient_model(), reasons=reasons) is None
    assert calls["n"] >= 3, "the sub-box retry did not run"
    assert reasons[0] == "default probe: probe build: no usable objective bound"
    assert any(r.startswith("sub-box probe: univariate root interval: exp") for r in reasons[1:]), (
        reasons
    )


def test_non_algebraic_row_decline_names_row_type():
    m = dm.Model("indicator")
    x = m.continuous("x", lb=0.0, ub=4.0)
    z = m.binary("z")
    m.if_then(z, [x <= 1.0])
    m.minimize(-x - z)
    reasons: list[str] = []
    assert sp.build_spatial_kernel_spec(m, reasons=reasons) is None
    assert reasons == ["non-algebraic constraint rows: _IndicatorConstraint"]


def test_reasons_change_no_spec():
    """Diagnostics only: the same spec with and without a reasons list, and an
    admitted model leaves the list empty."""
    reasons: list[str] = []
    with_r = sp.build_spatial_kernel_spec(_admitted_model(), reasons=reasons)
    without = sp.build_spatial_kernel_spec(_admitted_model())
    assert with_r is not None and without is not None
    assert reasons == []
    assert with_r.keys() == without.keys()
    for k, v in with_r.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, without[k], equal_nan=v.dtype.kind == "f"), k
        else:
            assert v == without[k], k
    assert sp.build_spatial_kernel_spec(_quotient_model()) is None
