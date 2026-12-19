"""#2665: a solve must not reset the warnings registry.

Entering ``warnings.catch_warnings`` bumps CPython's filter version, and the next
``warnings.warn`` then clears every ``__warningregistry__`` and
``warnings.onceregistry``. ``reformulate_gdp`` (called by every solve, through the
convex kernel's spec build) entered one unconditionally, so a solve warning such as
"Badly scaled model" printed at every solve even under a ``"once"`` filter.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import pytest
from discopt._relax import gdp_reformulate as gdp
from discopt._relax.gdp_reformulate import reformulate_gdp


def _badly_scaled() -> dm.Model:
    m = dm.Model("badly_scaled")
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    m.subject_to(1e-6 * x + 1e6 * y >= 1, name="row")  # coefficient ratio 1e12
    m.minimize(x + y)
    return m


def _disjunctive() -> dm.Model:
    m = dm.Model("disj")
    x = m.continuous("x", lb=0, ub=10)
    m.either_or([[x <= 2], [x >= 8]], name="d")
    m.minimize((x - 5) ** 2)
    return m


@pytest.mark.parametrize("mode", ["once", "default"])
def test_repeated_solves_show_a_solve_warning_once(mode):
    with warnings.catch_warnings(record=True) as log:
        warnings.resetwarnings()
        warnings.simplefilter(mode)
        for _ in range(3):
            _badly_scaled().solve()
    shown = [w for w in log if "Badly scaled model" in str(w.message)]
    # The probe fired: the warning is emitted at all (else "once" would pass vacuously).
    assert len(shown) >= 1
    assert len(shown) == 1, [str(w.message)[:60] for w in shown]


class _Spy:
    """Counts ``warnings.catch_warnings`` constructions, delegating to the real one."""

    def __init__(self, real):
        self.real = real
        self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        return self.real(*a, **k)


@pytest.fixture
def spy(monkeypatch):
    s = _Spy(warnings.catch_warnings)
    monkeypatch.setattr(gdp.warnings, "catch_warnings", s)
    return s


def test_no_gdp_model_does_not_touch_filters(spy):
    m = _badly_scaled()
    assert reformulate_gdp(m, method="big-m") is m
    assert reformulate_gdp(m, method="hull") is m
    assert spy.calls == 0


def test_no_gdp_model_still_validates_method():
    with pytest.raises(ValueError, match="Unknown GDP reformulation method"):
        reformulate_gdp(_badly_scaled(), method="nope")


@pytest.mark.parametrize("method", ["big-m", "hull"])
def test_gdp_model_default_flags_does_not_touch_filters(spy, monkeypatch, method):
    monkeypatch.delenv("DISCOPT_HULL_LIFT_NONCONVEX", raising=False)
    monkeypatch.delenv("DISCOPT_HULL_HOMOGENIZE_CONVEX", raising=False)
    m = _disjunctive()
    out = reformulate_gdp(m, method=method)
    assert out is not m  # it was lowered
    assert spy.calls == 0


def test_lift_flag_still_buffers(spy, monkeypatch):
    # Control for the spy: with the optional lift on, a discarded first pass is
    # possible and its warnings are still held back.
    monkeypatch.setenv("DISCOPT_HULL_LIFT_NONCONVEX", "1")
    out = reformulate_gdp(_disjunctive(), method="hull")
    assert out is not None
    assert spy.calls >= 1


def test_reemitted_warning_deduplicates_under_default_filter():
    held = warnings.WarningMessage(
        UserWarning("held #2665"), UserWarning, "gdp_probe_2665.py", 7, source=None
    )
    with warnings.catch_warnings(record=True) as log:
        warnings.resetwarnings()
        warnings.simplefilter("default")
        gdp._reemit([held])
        gdp._reemit([held])
    assert [str(w.message) for w in log] == ["held #2665"]
