"""Parity phase 4: root MILP cuts for the native spatial kernel.

``DISCOPT_KERNEL_ROOT_MILP_CUTS`` (default OFF) separates c-MIR, cover and GMI cuts on
the kernel's real-box root relaxation and appends them to the spec's fixed rows
(``_relax/kernel_root_cuts.py``; performance-plan section 152).

The CLAUDE.md section 5 checks for a bound-changing change:

- a differential bound test on fixed boxes: the bound with cuts is at least the LP
  bound and at most the true box optimum (brute force);
- feasible-point sampling: no cut removes a feasible point, with the lifted column
  at its true value;
- the flag OFF leaves the spec unchanged.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.kernel_root_cuts import separate_kernel_root_cuts
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.uniform_relax import build_uniform_relaxation

FLAG = "DISCOPT_KERNEL_ROOT_MILP_CUTS"


def _toy():
    """A small integer model with a knapsack row and an integer x continuous product.

    Columns: y (0), z[0..2] (1-3), x (4); the relaxation lifts ``x * y`` to column 5.
    """
    m = dm.Model("parity4_toy")
    y = m.integer("y", lb=0, ub=4)
    z = m.binary("z", shape=(3,))
    x = m.continuous("x", lb=0, ub=5)
    m.subject_to(4 * z[0] + 5 * z[1] + 7 * z[2] + 3 * y <= 13.5)
    m.subject_to(2 * x + 3 * y <= 11.5)
    m.subject_to(x * y >= 1.5 * z[0])
    m.minimize(-(3 * z[0] + 4 * z[1] + 6 * z[2] + 2 * y) - x * y + 0.5 * x)
    return m


def _x_interval(y, z0):
    """The feasible x interval of the toy for fixed integers, or None."""
    xhi = min(5.0, (11.5 - 3 * y) / 2.0)
    if y == 0:
        xlo = 0.0 if z0 == 0 else None
    else:
        xlo = 1.5 * z0 / y
    if xlo is None or xlo > xhi:
        return None
    return xlo, xhi


def _feasible_integers(lb, ub):
    for y in range(int(lb[0]), int(ub[0]) + 1):
        for z in itertools.product(*(range(int(lb[k]), int(ub[k]) + 1) for k in (1, 2, 3))):
            if 4 * z[0] + 5 * z[1] + 7 * z[2] + 3 * y > 13.5:
                continue
            iv = _x_interval(y, z[0])
            if iv is None:
                continue
            xlo, xhi = max(iv[0], lb[4]), min(iv[1], ub[4])
            if xlo <= xhi:
                yield y, z, xlo, xhi


def _obj(y, z, x):
    return -(3 * z[0] + 4 * z[1] + 6 * z[2] + 2 * y) - x * y + 0.5 * x


def _box_optimum(lb, ub):
    best = np.inf
    for y, z, xlo, xhi in _feasible_integers(lb, ub):
        # The objective is linear in x for fixed integers: an endpoint is optimal.
        best = min(best, _obj(y, z, xlo), _obj(y, z, xhi))
    return best


def _cuts_at(lb, ub):
    m = _toy()
    rel = build_uniform_relaxation(
        m, box=(lb, ub), skip_separable_floor=True, skip_convex_lift=True
    )
    milp = rel.model
    assert rel.bilinear_map == {(0, 4): 5}, rel.bilinear_map
    bnds = np.asarray(milp._bounds, dtype=np.float64)
    is_int = np.zeros(bnds.shape[0], dtype=bool)
    is_int[:4] = True
    cuts, info = separate_kernel_root_cuts(
        milp._A_ub, milp._b_ub, milp._c, bnds[:, 0], bnds[:, 1], is_int
    )
    return cuts, info, float(getattr(rel, "obj_offset", 0.0))


ROOT_LB = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
ROOT_UB = np.array([4.0, 1.0, 1.0, 1.0, 5.0])
BOXES = [
    (ROOT_LB, ROOT_UB),
    (np.array([1.0, 0, 0, 0, 0]), np.array([3.0, 1, 1, 1, 5])),
    (np.array([0.0, 1, 0, 0, 0]), np.array([4.0, 1, 1, 1, 5])),
    (np.array([0.0, 0, 0, 0, 1.0]), np.array([2.0, 1, 1, 0, 4.0])),
]


def test_root_cuts_raise_the_toy_root_bound():
    """Regression: the toy's root LP is fractional and the separators raise it."""
    cuts, info, _ = _cuts_at(ROOT_LB, ROOT_UB)
    assert cuts, info
    assert info["bound"] > info["bound0"] + 0.5, info


@pytest.mark.parametrize("box", range(len(BOXES)))
def test_differential_bound_on_fixed_boxes(box):
    lb, ub = BOXES[box]
    cuts, info, off = _cuts_at(lb, ub)
    truth = _box_optimum(lb, ub)
    assert np.isfinite(truth)
    assert info["bound"] >= info["bound0"] - 1e-9
    # The relaxation's objective is the model's minus its constant offset.
    assert info["bound"] + off <= truth + 1e-6, (info, off, truth)


@pytest.mark.parametrize("box", range(len(BOXES)))
def test_no_cut_removes_a_feasible_point(box):
    lb, ub = BOXES[box]
    cuts, _info, _ = _cuts_at(lb, ub)
    rng = np.random.default_rng(152 + box)
    checked = 0
    for y, z, xlo, xhi in _feasible_integers(lb, ub):
        for x in [xlo, xhi, *rng.uniform(xlo, xhi, size=8)]:
            p = np.array([y, *z, x, x * y], dtype=np.float64)
            for a, r in cuts:
                assert a @ p <= r + 1e-7 * (1.0 + abs(r)), (y, z, x, a, r)
                checked += 1
    if cuts:
        assert checked > 0


def test_flag_off_leaves_the_spec_unchanged(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    off = build_spatial_kernel_spec(_toy())
    assert off is not None
    assert "meta_root_milp_cuts" not in off
    monkeypatch.delenv(FLAG)
    default = build_spatial_kernel_spec(_toy())
    assert len(default["fixed_rhs"]) == len(off["fixed_rhs"])
    assert np.array_equal(default["fixed_coeffs"], off["fixed_coeffs"])


def test_flag_on_appends_cuts_to_the_spec(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    off = build_spatial_kernel_spec(_toy())
    monkeypatch.setenv(FLAG, "1")
    on = build_spatial_kernel_spec(_toy())
    assert on is not None and off is not None
    k = int(on["meta_root_milp_cuts"])
    assert k > 0
    assert len(on["fixed_rhs"]) == len(off["fixed_rhs"]) + k
    assert on["n_cols"] == off["n_cols"]


@pytest.mark.parametrize("flag", ["0", "1"])
def test_toy_solves_to_its_optimum_either_way(monkeypatch, flag):
    monkeypatch.setenv(FLAG, flag)
    r = _toy().solve(time_limit=60)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(_box_optimum(ROOT_LB, ROOT_UB), abs=1e-5)
