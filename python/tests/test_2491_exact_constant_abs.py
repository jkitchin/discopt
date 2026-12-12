"""#2491: ``DISCOPT_EXACT_CONSTANT_ABS``. A body whose only cancelling monomial is the
constant, with a negligible absolute float error, is kept as written instead of being
fully expanded by the #2090 rewrite. Every other #2090 trigger still rewrites.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt.modeling._exact_polynomial import canonicalize_expression

M = 2.0**53


def _pball_row(m):
    """The p_ball row shape: ``(sum_k (c_k - x_k / s)**2 - 1) * s + a*y - a`` with ``a``
    the float that cancels the constant ``0.0001 * (sum c_k**2 - 1)``."""
    x0 = m.continuous("x0", lb=-10, ub=10)
    x1 = m.continuous("x1", lb=-10, ub=10)
    y = m.continuous("y", lb=0, ub=1)
    s = 0.0001 + 0.9999 * y
    a = 0.0001 * (4.13264**2 + 9.89321**2 - 1.0)
    return ((4.13264 - x0 / s) ** 2 + (9.89321 - x1 / s) ** 2 - 1) * s + a * y - a


@pytest.mark.unit
def test_constant_only_cancellation_is_rewritten_with_the_opt_out(monkeypatch):
    monkeypatch.setenv("DISCOPT_EXACT_CONSTANT_ABS", "0")
    m = dm.Model()
    body = _pball_row(m)
    assert canonicalize_expression(body) is not body


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, "1"])
def test_constant_only_cancellation_is_kept_by_default(value, monkeypatch):
    if value is None:
        monkeypatch.delenv("DISCOPT_EXACT_CONSTANT_ABS", raising=False)
    else:
        monkeypatch.setenv("DISCOPT_EXACT_CONSTANT_ABS", value)
    m = dm.Model()
    body = _pball_row(m)
    assert canonicalize_expression(body) is body


@pytest.mark.unit
def test_variable_cancellation_still_rewritten_with_the_flag(monkeypatch):
    """The #2090 reproducer: the cancelling monomial is ``x``, never left as written."""
    monkeypatch.setenv("DISCOPT_EXACT_CONSTANT_ABS", "1")
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    body = ((M * x + x) - M * x) - x + x + y
    assert canonicalize_expression(body) is not body


@pytest.mark.unit
def test_large_constant_cancellation_still_rewritten_with_the_flag(monkeypatch):
    """Constant contributions ``M, 1, -M`` as separate terms: exact total 1, a float
    collector may read 0 or 2, an error of about 1, which is not negligible."""
    monkeypatch.setenv("DISCOPT_EXACT_CONSTANT_ABS", "1")
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    body = ((x + M) + 1.0) - M
    assert canonicalize_expression(body) is not body


@pytest.mark.unit
def test_tiny_scaled_row_still_rewritten_with_the_flag(monkeypatch):
    """A row whose coefficients are ~1e-20: a constant error far below 1e-12 is still
    large next to them (equilibration would magnify it), so the row is rewritten."""
    monkeypatch.setenv("DISCOPT_EXACT_CONSTANT_ABS", "1")
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    c = 0.1 + 0.2  # 0.30000000000000004
    body = 1e-20 * x + (0.1 + (0.2 + 1e-20 * x)) - c - 1e-20 * x
    assert canonicalize_expression(body) is not body
