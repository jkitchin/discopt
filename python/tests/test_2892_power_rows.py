"""#2892: a row over a power and its own column no longer keeps a model off the native
kernel (``DISCOPT_KERNEL_POWER_ROWS``, default ON)."""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.uniform_relax import build_uniform_relaxation

ROWS_FLAG = "DISCOPT_KERNEL_POWER_ROWS"


def _power_model(term):
    """``term(x)`` in a row with ``x`` alone, beside a bilinear term."""
    m = dm.Model("power_rows")
    x = m.continuous("x", lb=1, ub=4)
    y = m.continuous("y", lb=1, ub=4)
    m.subject_to(term(x) - 0.5 * x <= 6)
    m.minimize(-x * y + 1.5 * y - x)
    return m


TERMS = {
    "square": lambda x: x**2,
    "cube": lambda x: x**3,
    "real": lambda x: x**1.852,
    "reciprocal": lambda x: x**-1 + x,
    "negative_even": lambda x: x**-2 + x,
    "affine_square": lambda x: (0.5 * x + 1) ** 2,
}


@pytest.mark.parametrize("name", list(TERMS))
def test_a_row_over_a_power_and_its_own_column_is_admitted(monkeypatch, name):
    monkeypatch.setenv(ROWS_FLAG, "0")
    assert build_spatial_kernel_spec(_power_model(TERMS[name])) is None
    monkeypatch.delenv(ROWS_FLAG)
    assert build_spatial_kernel_spec(_power_model(TERMS[name])) is not None


@pytest.mark.parametrize("name", list(TERMS))
@pytest.mark.usefixtures("python_routes")
def test_the_kernel_certifies_the_optimum(monkeypatch, name):
    monkeypatch.delenv(ROWS_FLAG, raising=False)
    monkeypatch.setenv("DISCOPT_PRESOLVE_APPLY", "0")
    got = _power_model(TERMS[name]).solve(time_limit=30)
    assert got.algorithm_route.startswith("native-spatial"), got.algorithm_route
    assert got.gap_certified, (got.status, got.bound, got.objective)
    # The optimum by a fine scan: the objective is linear in y, so y is at a bound.
    x = np.linspace(1, 4, 300_001)
    x = x[TERMS[name](x) - 0.5 * x <= 6]
    ref = min(float(np.min(-x * y + 1.5 * y - x)) for y in (1.0, 4.0))
    assert got.objective == pytest.approx(ref, abs=1e-4, rel=1e-4)
    assert got.bound <= ref + 1e-6 * (1 + abs(ref))


def test_the_record_is_the_terms_own_four_rows():
    m = _power_model(TERMS["square"])
    rel = build_uniform_relaxation(m, skip_convex_lift=True, keep_row_shape=True)
    assert rel.atom_emit_rows
    for rows in rel.atom_emit_rows.values():
        assert not rows or list(rows) == list(range(rows[0], rows[0] + 4))


@pytest.mark.parametrize("power", [2**31, 2**32 + 2, 1e19])
@pytest.mark.parametrize("in_row", [True, False])
def test_a_power_the_kernel_cannot_hold_is_declined(power, in_row):
    """The kernel's exponent is an ``i32``: the row made ``x**1e19`` reach the spec,
    where it overflowed, and ``x**(2**32 + 2)`` was cut to ``x**2``."""
    m = dm.Model("huge")
    x = m.continuous("x", lb=-1.0, ub=-0.5)
    if in_row:
        m.subject_to(x**power >= 0.5)
        m.minimize(x)
    else:
        m.minimize(x**power)
    reasons: list = []
    assert build_spatial_kernel_spec(m, reasons=reasons) is None
    assert any("32-bit exponent" in r for r in reasons), reasons
