"""#2421: the kernel producer admits real-exponent powers ``(a*x + b)**p``.

The producer builds the relaxation twice, on a sign-matched probe box and on the real
box, and declines when a row it does not claim differs between them. A power whose
envelope is not registered as a kernel term, or whose emitter writes a different
number of rows on the two boxes (a vertical tangent at ``t = 0`` for ``0 < p < 1``),
made every such model decline. Now every power of one affine original is registered
as an ``AffinePow`` term carrying its real exponent (``term_pexp``), and both
producer builds hold a placeholder where ``_emit_1d`` drops a tangent on one box
only (``DISCOPT_KERNEL_REAL_POW``, default ON; ``=0`` restores the #2142 producer).

Each model here was declined before the change (measured on the parent commit) and
is now admitted; the kernel's whole solve must agree with the Python tree.

Also under the flag: ``|t|`` of one affine column is an ``AffineAbs`` term (kind 5;
the kernel regenerates the secant, ``w >= +-t`` stay fixed rows; MINLPLib ``water``
was declined for exactly this row), and a power of an auxiliary column
(``(x*y)**-0.5``) is a ``UniTerm`` (``DISCOPT_KERNEL_LINFORM_UNI``).
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec

pytestmark = pytest.mark.smoke


def _frac_half():
    m = dm.Model("pow_half")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(x * y - 2 * x**0.5 - y)
    m.subject_to(x + y <= 5)
    return m


def _frac_three_halves():
    m = dm.Model("pow_three_halves")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(x * y - x**1.5 + y)
    m.subject_to(x + y >= 1)
    return m


def _neg_square():
    m = dm.Model("pow_neg_two")
    x = m.continuous("x", lb=0.5, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(x * y + x**-2 - y)
    return m


def _pow_of_product():
    """``(x*y)**-0.5``: the power's base is the bilinear aux; the log-space band
    fires (non-integer exponent of a positive product). Not a posynomial (``-0.3x``),
    so it stays off the GP route."""
    m = dm.Model("pow_of_product")
    x = m.continuous("x", lb=1.0, ub=4.0)
    y = m.continuous("y", lb=1.0, ub=4.0)
    m.minimize((x * y) ** -0.5 - 0.3 * x + 0.2 * y)
    return m


def _abs_kink():
    """``min x*y + 3|x - 1| - y`` on ``x in [-2, 3]``, ``y in [0, 2]``. It factors as
    ``(1 - x)(3 - y)`` for ``x <= 1`` and ``(x - 1)(y + 3)`` for ``x >= 1``: both
    ``>= 0``, so the optimum is ``0`` at ``x = 1``."""
    m = dm.Model("abs_kink")
    x = m.continuous("x", lb=-2.0, ub=3.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.minimize(x * y + 3 * dm.abs(x - 1) - y)
    return m


def _abs_smooth():
    """``min 0.5|x - 1| + (x - 2)**2 + x*y`` on ``x in [-2, 3]``, ``y in [0, 2]``: ``x*y``
    is minimized at ``y = 0`` for ``x >= 0``; on ``x >= 1`` the rest is minimized at
    ``x = 1.75`` (value 0.4375), on ``x <= 1`` at ``x = 1`` (value 1)."""
    m = dm.Model("abs_smooth")
    x = m.continuous("x", lb=-2.0, ub=3.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.minimize(0.5 * dm.abs(x - 1) + (x - 2) ** 2 + x * y)
    return m


CASES = [(_frac_half, 0.5), (_frac_three_halves, 1.5), (_neg_square, -2.0), (_pow_of_product, -0.5)]


def _box(m):
    lb = np.concatenate([np.ravel(v.lb) for v in m._variables]).astype(np.float64)
    ub = np.concatenate([np.ravel(v.ub) for v in m._variables]).astype(np.float64)
    return lb, ub


@pytest.fixture(autouse=True)
def _flag_on(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_REAL_POW", "1")
    # #2469: DISCOPT_HEUR_FIRST (default ON) seeds the solve before this test's
    # mechanism runs; pin it off so the test keeps exercising the unseeded path.
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")


@pytest.mark.parametrize("build,p", CASES)
def test_producer_admits_real_power(build, p):
    m = build()
    spec = build_spatial_kernel_spec(m, bounds=_box(m))
    assert spec is not None
    if build is _pow_of_product:
        # A power of an aux column is a ``UniTerm`` (``DISCOPT_KERNEL_LINFORM_UNI``):
        # ``uni_meta`` holds 4 floats per atom, the exponent among them.
        assert p in spec["uni_meta"].tolist()
    else:
        assert p in spec["term_pexp"][spec["term_kind"] == 4].tolist()


def test_pole_in_box_still_declines(monkeypatch):
    """A negative power whose base straddles 0 has a pole in the box: no envelope.

    The objective puts cost on that pole column, which ``DISCOPT_KERNEL_POLE_COST``
    (default ON, ``performance-plan.md`` section 123.8) admits; its opt-out restores
    the decline pinned here."""
    monkeypatch.setenv("DISCOPT_KERNEL_POLE_COST", "0")
    m = dm.Model("pole")
    x = m.continuous("x", lb=-1.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(x * y + (x + 2) ** -1 + (x - 0.5) ** -2)
    assert build_spatial_kernel_spec(m, bounds=_box(m)) is None


@pytest.mark.parametrize("build", [b for b, _ in CASES] + [_abs_kink])
def test_opt_out_restores_the_2142_producer(build, monkeypatch):
    """``=0``: only a negative integer power is recorded, without row padding. All
    three models decline, as each did on the parent commit (measured)."""
    monkeypatch.setenv("DISCOPT_KERNEL_REAL_POW", "0")
    m = build()
    assert build_spatial_kernel_spec(m, bounds=_box(m)) is None


def _ex1221():
    from pathlib import Path

    from discopt.modeling.core import from_nl

    return from_nl(str(Path(__file__).parent / "data" / "minlplib_nl" / "ex1221.nl"))


def test_default_is_on(monkeypatch):
    from discopt._relax.spatial_producer import _real_pow_enabled

    monkeypatch.delenv("DISCOPT_KERNEL_REAL_POW", raising=False)
    assert _real_pow_enabled()
