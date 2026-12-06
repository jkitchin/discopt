"""``DISCOPT_KERNEL_POLE_AUX`` (default ON): the native kernel accepts lifted columns at a pole.

A lifted column whose operand box holds a pole (``1/t`` with ``0`` in the box of
``t``) has no finite bound on the real box, and the kernel producer used to decline
the model. With the flag, such a column is admitted when a term the kernel
regenerates per node box owns it: the build holds the atom's 4 envelope slots
(``_Builder.hold_pole_slots``) and records it as a ``UniTerm``, the kernel emits no
row for it while a node's operand box still holds the pole, and the column's bound
is the ``1e20`` sentinel, which ``assemble_lp_rows`` reads as open (``open_box``)
so no McCormick row is built over it. ``performance-plan.md`` section 123.7.

The model is ``min (y - 1/(x + y))**2 - x*y + x`` on ``[0, 3] x [0, 2]``: the
denominator ``x + y`` reaches the pole at the origin. Its optimum is ``0``
(``x = 0, y = 1``).
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.uniform_relax import build_uniform_relaxation

BOX = (np.array([0.0, 0.0]), np.array([3.0, 2.0]))


def _pole():
    m = dm.Model("pole_aux")
    x = m.continuous("x", lb=0.0, ub=3.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.minimize((y - 1 / (x + y)) ** 2 - x * y + x)
    return m


def test_flag_admits_the_pole_model(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_POLE_AUX", "0")
    assert build_spatial_kernel_spec(_pole(), bounds=BOX) is None
    monkeypatch.setenv("DISCOPT_KERNEL_POLE_AUX", "1")
    spec = build_spatial_kernel_spec(_pole(), bounds=BOX)
    assert spec is not None
    # At least one lifted column is open at the real box: the sentinel.
    hi = np.asarray(spec["global_hi"], dtype=np.float64)
    assert (hi[int(spec["n_orig"]) :] >= 1e20).any()


def _rows(box, keep):
    rel = build_uniform_relaxation(
        _pole(),
        box=box,
        skip_separable_floor=True,
        skip_convex_lift=True,
        keep_tangent_shape=True,
        keep_pole_shape=keep,
    )
    return rel


def test_held_slots_keep_the_row_shape():
    away = (np.array([0.5, 0.5]), np.array([3.0, 2.0]))
    ref = _rows(away, keep=True)
    held = _rows(BOX, keep=True)
    assert held.model._A_ub.shape == ref.model._A_ub.shape
    # The held atom is recorded for the kernel, with 4 empty rows.
    empty = set(held.tangent_placeholder_rows)
    recorded = [rows for *_, rows in held.linform_uni_kernel_specs]
    assert any(len(r) == 4 and set(r) <= empty for r in recorded)
    # Without the hold the pole atom drops its rows and the shape differs.
    loose = _rows(BOX, keep=False)
    assert loose.model._A_ub.shape[0] < ref.model._A_ub.shape[0]


def test_kernel_certifies_with_the_flag(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_POLE_AUX", "1")
    r = _pole().solve(time_limit=30)
    assert r.algorithm_route.startswith("native-spatial")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.0, abs=1e-6)
    assert r.bound <= r.objective + 1e-9
    assert r.bound >= -1e-4


def test_flag_off_keeps_the_python_tree(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_POLE_AUX", "0")
    r = _pole().solve(time_limit=2)
    assert not r.algorithm_route.startswith("native-spatial")
    assert r.bound is None or r.bound <= 1e-9


def test_default_is_on(monkeypatch):
    from discopt._relax.spatial_producer import _pole_aux_enabled

    monkeypatch.delenv("DISCOPT_KERNEL_POLE_AUX", raising=False)
    assert _pole_aux_enabled()
