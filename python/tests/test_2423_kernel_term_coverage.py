"""#2423: native-kernel term-coverage gaps, each behind its own default-OFF flag.

* ``DISCOPT_KERNEL_MODEL_ROWS_FIXED`` -- a lifted model constraint with exactly a
  product's support (st_e09's ``4*x0*x1 + 2*x0 + 2*x1 <= 3``) is a fixed row, not
  a fifth McCormick row of ``x0*x1``.
* ``DISCOPT_KERNEL_SQRT_ZERO`` -- ``sqrt`` whose argument reaches 0 on the root
  box: the vertical tangent's slot is vacuous on both engines.
* ``DISCOPT_KERNEL_RATIO_MAP`` / ``DISCOPT_KERNEL_PRODUCT_CHAIN`` -- the ratio and
  trilinear maps are metadata; the per-term rules decide (log-space band omitted).
* ``DISCOPT_KERNEL_PINNED_MONOMIAL`` -- a monomial of a column the build pins
  (``x == 1``) has no envelope row in either build.

Each test checks the flag-OFF decline is unchanged, the flag-ON spec is produced,
and the kernel's solve agrees with the Python tree's certified optimum.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt._relax.uniform_relax import build_uniform_relaxation

FLAGS = (
    "DISCOPT_KERNEL_MODEL_ROWS_FIXED",
    "DISCOPT_KERNEL_SQRT_ZERO",
    "DISCOPT_KERNEL_RATIO_MAP",
    "DISCOPT_KERNEL_PRODUCT_CHAIN",
    "DISCOPT_KERNEL_PINNED_MONOMIAL",
)


def _st_e09_like():
    m = dm.Model("blf_model_row")
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    m.minimize(-2 * x * y)
    m.subject_to(4 * x * y + 2 * x + 2 * y <= 3)
    return m


def _sqrt_at_zero():
    m = dm.Model("sqrt_zero")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.minimize(-dm.sqrt(x) + x * y - 0.5 * y)
    m.subject_to(x + y <= 5)
    return m


def _ratio():
    m = dm.Model("ratio")
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=1, ub=3)
    z = m.continuous("z", lb=0, ub=1)
    m.minimize(-x / y + z * x)
    m.subject_to(x + z >= 0.5)
    return m


def _trilinear():
    m = dm.Model("trilinear")
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=1)
    z = m.continuous("z", lb=1, ub=3)
    m.minimize(-x * y * z + x)
    m.subject_to(x + y + z <= 4)
    return m


def _pinned_monomial():
    m = dm.Model("pinned_monomial")
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=2)
    z = m.continuous("z", lb=0, ub=2)
    m.minimize(z * y - x**2 * y - z)
    m.subject_to(x == 1)
    m.subject_to(y + z <= 3)
    return m


CASES = [
    ("DISCOPT_KERNEL_MODEL_ROWS_FIXED", _st_e09_like),
    ("DISCOPT_KERNEL_SQRT_ZERO", _sqrt_at_zero),
    ("DISCOPT_KERNEL_RATIO_MAP", _ratio),
    ("DISCOPT_KERNEL_PRODUCT_CHAIN", _trilinear),
    ("DISCOPT_KERNEL_PINNED_MONOMIAL", _pinned_monomial),
]


@pytest.fixture
def flags_off(monkeypatch):
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    return monkeypatch


def _solve(m):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.solve(time_limit=60)


@pytest.mark.parametrize("flag,factory", CASES, ids=[c[0] for c in CASES])
def test_default_off_declines(flags_off, flag, factory):
    from discopt.solver_tuning import _env_flag

    assert not _env_flag(flag, default=False)
    assert build_spatial_kernel_spec(factory()) is None


@pytest.mark.parametrize("flag,factory", CASES, ids=[c[0] for c in CASES])
def test_flag_admits_only_its_own_case(flags_off, flag, factory):
    """Each flag alone admits its model: the gaps are independent."""
    flags_off.setenv(flag, "1")
    assert build_spatial_kernel_spec(factory()) is not None


@pytest.mark.parametrize("flag,factory", CASES, ids=[c[0] for c in CASES])
def test_kernel_matches_python_tree(flags_off, flag, factory):
    """Flag ON solves on the kernel and certifies the flag-OFF optimum; the bound
    never crosses it (minimize). The spec tests above pin what the flag changes;
    the solver's presolve can already route a model (the ratio one) to the kernel
    with the flag off."""
    ref = _solve(factory())
    assert ref.gap_certified, (ref.status, ref.algorithm_route)
    flags_off.setenv(flag, "1")
    got = _solve(factory())
    assert got.algorithm_route.startswith("native-spatial"), got.algorithm_route
    assert got.gap_certified, (got.status, got.bound, got.objective)
    assert got.objective == pytest.approx(ref.objective, abs=1e-5, rel=1e-5)
    assert got.bound <= ref.objective + 1e-6 * (1 + abs(ref.objective))


def test_model_rows_are_the_constraint_rows_only():
    """``model_rows`` lists the constraint body row, never an envelope row of the
    product inside it."""
    m = _st_e09_like()
    rel = build_uniform_relaxation(m, box=(np.array([1.0, 1.0]), np.array([7.0, 8.0])))
    (w, *_rest) = rel.bilinear_linform_specs[0]
    A = rel.model._A_ub.toarray() if hasattr(rel.model._A_ub, "toarray") else rel.model._A_ub
    b = np.asarray(rel.model._b_ub).ravel()
    assert len(rel.model_rows) == 1
    (r,) = rel.model_rows
    assert A[r, int(w)] == pytest.approx(4.0)
    assert A[r, 0] == pytest.approx(2.0) and A[r, 1] == pytest.approx(2.0)
    assert b[r] == pytest.approx(3.0)
    envelope = [k for k in range(A.shape[0]) if k != r and A[k, int(w)] != 0.0]
    assert len(envelope) == 4


def test_tangent_placeholder_only_when_asked():
    """``keep_tangent_shape`` holds the dropped vertical tangent's slot; without it
    the build is unchanged (one row fewer)."""
    m = dm.Model("s")
    x = m.continuous("x", lb=0, ub=4)
    m.minimize(-dm.sqrt(x))
    box = (np.array([0.0]), np.array([4.0]))
    plain = build_uniform_relaxation(m, box=box, keep_row_shape=True)
    held = build_uniform_relaxation(m, box=box, keep_row_shape=True, keep_tangent_shape=True)
    assert plain.shape_placeholder_rows == []
    assert len(held.shape_placeholder_rows) == 1
    assert held.model._A_ub.shape[0] == plain.model._A_ub.shape[0] + 1


def test_skip_logspace_band_only_loosens():
    """The band is added beside the McCormick fold: omitting it removes rows and
    columns and never adds any."""
    m = _trilinear()
    box = (np.array([0.5, 0.5, 1.0]), np.array([2.0, 1.0, 3.0]))
    full = build_uniform_relaxation(m, box=box)
    lean = build_uniform_relaxation(m, box=box, skip_logspace_band=True)
    assert lean.model._A_ub.shape[0] < full.model._A_ub.shape[0]
    assert np.asarray(lean.model._c).size < np.asarray(full.model._c).size
