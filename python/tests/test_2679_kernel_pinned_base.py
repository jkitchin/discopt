"""#2679: ``DISCOPT_KERNEL_PINNED_BASE`` -- the native kernel's spec producer accepts the
4 empty slots ``_emit_1d`` holds for a 1-D atom whose base columns are all pinned.

A model equality (``y == 1``) pins its column in the producer's probe build too, so a
ratio factor ``(0.5 y + 0.5)**-1`` takes ``_emit_1d``'s fixed-base branch: 4 held,
empty slots and no ``AffinePow`` term (the term is registered only for an atom whose
rows the probe box emitted). The #2423 claim covers monomials only, so these slots
declined the model ("probe-build tangent placeholder outside the claimed rows").
GDPlib cstr under the eps-perspective hull is the real case: its first-reactor
selector is fixed to 1, and each of its eps rows divides by ``(1 - eps) y + eps``.

The slots are empty on every box inside the real box, so they are box-independent
fixed rows. Pinned here: the flag's default, the decline without it, the admission
with it, the kernel's bound on the admitted spec against the known optimum, and
the incumbent it reports.
"""

from __future__ import annotations

import discopt._relax.spatial_producer as sp
import discopt.modeling as dm

FLAG = "DISCOPT_KERNEL_PINNED_BASE"
OPT = 1.0  # x = 1, z = 0: x (1 + z) >= 1 with x + z = 1/u + u - 1 >= 1 at u = 1 + z


def _model() -> dm.Model:
    m = dm.Model("pinned_ratio")
    x = m.continuous("x", lb=0.5, ub=4)
    y = m.continuous("y", lb=0.5, ub=2)
    z = m.continuous("z", lb=-1, ub=1)
    m.subject_to(y == 1)
    m.subject_to(x * z + x / (0.5 * y + 0.5) >= 1)
    m.minimize(x + z)
    return m


def test_flag_default(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert sp._pinned_base_enabled() is True
    monkeypatch.setenv(FLAG, "0")
    assert sp._pinned_base_enabled() is False


def test_flag_off_declines_on_the_held_slots(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    reasons: list[str] = []
    assert sp.build_spatial_kernel_spec(_model(), reasons=reasons) is None
    assert any("tangent placeholder outside the claimed rows" in r for r in reasons), reasons


def test_flag_on_admits_and_the_kernel_bound_is_valid(monkeypatch):
    from discopt import _rust

    monkeypatch.setenv(FLAG, "1")
    reasons: list[str] = []
    spec = sp.build_spatial_kernel_spec(_model(), reasons=reasons)
    assert spec is not None, reasons
    for k in [k for k in spec if k.startswith("meta_")]:
        spec.pop(k)
    out = _rust.solve_spatial_tree_py(**spec, max_nodes=500, time_limit_s=30.0)
    # The probe fired: the kernel searched this spec and certified it.
    assert out["status"] == "optimal", out["status"]
    assert out["bound"] <= OPT + 1e-9, out["bound"]
    assert out["bound"] >= OPT - 1e-4, out["bound"]
    assert out["incumbent"] >= OPT - 1e-6, out["incumbent"]
