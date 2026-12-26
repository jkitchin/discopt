"""#2423: the native kernel covers the term shapes the issue's instances declined on.

Each model is a minimal synthetic of one #2423 class; with default flags the
producer must build a kernel spec for it, the solve must run on the kernel, and its
certified optimum must equal the Python tree's (``DISCOPT_NATIVE_SPATIAL_KERNEL=0``)
with the bound never past it (minimize).

* ``st_e09_like`` -- a lifted model constraint with exactly a product's support
  (``4*x*y + 2*x + 2*y <= 3``) next to that product's envelope (st_e09, st_e40).
* ``ratio`` -- a quotient of originals (``ratio_map``; gear*, parallel).
* ``trilinear`` -- ``x*y*z`` (``trilinear_map``; transswitch0009p).
* ``aux_square`` -- the square of a form over an AUX column (gear's
  ``(c - w)**2`` of the ratio's column).
* ``linform_sqrt`` -- ``sqrt`` of a sum of squared forms whose argument reaches 0
  (tspn's leg lengths).

These shapes were first covered on the #2423 branch by seven default-OFF flags;
PR #2428 covers the same five by default and the flags were retired as duplicates
(the measurement is recorded on #2423).
"""

from __future__ import annotations

import os
import warnings

import discopt.modeling as dm
import pytest
from discopt._relax.spatial_producer import build_spatial_kernel_spec


def _st_e09_like():
    m = dm.Model("blf_model_row")
    x = m.continuous("x", lb=0, ub=1)
    y = m.continuous("y", lb=0, ub=1)
    m.minimize(-2 * x * y)
    m.subject_to(4 * x * y + 2 * x + 2 * y <= 3)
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


def _aux_square():
    m = dm.Model("aux_square")
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=2)
    m.minimize((1.5 - x * y) ** 2 + 0.1 * x)
    m.subject_to(x + y >= 1)
    return m


def _linform_sqrt():
    m = dm.Model("linform_sqrt")
    x0 = m.continuous("x0", lb=0, ub=3)
    x1 = m.continuous("x1", lb=0, ub=3)
    # The argument reaches 0 on the box (at x0 = x1 = 1), which is the shape under
    # test; the product coefficient keeps the OPTIMUM off that kink, at (2, 2). With
    # 0.2 the optimum sat on it and every local NLP solve paid for the
    # nondifferentiable point: 20 s on both routes, over the fast-lane budget.
    m.minimize(dm.sqrt((x0 - x1) ** 2 + (x0 + x1 - 2) ** 2) - x0 * x1)
    m.subject_to(x0 + x1 <= 4)
    return m


CASES = [_st_e09_like, _ratio, _trilinear, _aux_square, _linform_sqrt]


@pytest.fixture
def default_flags(monkeypatch):
    for k in [k for k in os.environ if k.startswith("DISCOPT_KERNEL_")]:
        monkeypatch.delenv(k)
    monkeypatch.delenv("DISCOPT_NATIVE_SPATIAL_KERNEL", raising=False)
    return monkeypatch


def _solve(m):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.solve(time_limit=60)


@pytest.mark.parametrize("factory", CASES, ids=[f.__name__.lstrip("_") for f in CASES])
def test_default_producer_admits(default_flags, factory):
    assert build_spatial_kernel_spec(factory()) is not None


@pytest.mark.parametrize("factory", CASES, ids=[f.__name__.lstrip("_") for f in CASES])
@pytest.mark.usefixtures("other_routes")
def test_kernel_matches_python_tree(default_flags, factory):
    got = _solve(factory())
    assert got.algorithm_route.startswith("native-spatial"), got.algorithm_route
    assert got.gap_certified, (got.status, got.bound, got.objective)
    default_flags.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    ref = _solve(factory())
    assert not ref.algorithm_route.startswith("native-spatial"), ref.algorithm_route
    assert ref.gap_certified, (ref.status, ref.algorithm_route)
    assert got.objective == pytest.approx(ref.objective, abs=1e-5, rel=1e-5)
    assert got.bound <= ref.objective + 1e-6 * (1 + abs(ref.objective))


# ---------------------------------------------------------------------------
# The three classes PR #2428 still declined, each behind its own flag (graduated
# default ON; ``=0`` restores the decline).
# ---------------------------------------------------------------------------


def _sqrt_at_zero():
    """``sqrt`` whose argument's box reaches 0: the vertical tangent there is a held
    slot (kriging_peaks-full*, kall_ellipsoids_tc02b)."""
    m = dm.Model("sqrt_zero")
    x = m.continuous("x", lb=0, ub=4)
    y = m.continuous("y", lb=0, ub=4)
    m.minimize(-dm.sqrt(x) + x * y - 0.5 * y)
    m.subject_to(x + y <= 5)
    return m


def _pinned_monomial():
    """A monomial of an original pinned by an equality: its 4 rows are held slots on
    both boxes (orth_d3m6)."""
    m = dm.Model("pinned_monomial")
    x = m.continuous("x", lb=0, ub=2)
    y = m.continuous("y", lb=0, ub=2)
    z = m.continuous("z", lb=0, ub=2)
    m.minimize(z * y - x**2 * y - z)
    m.subject_to(x == 1)
    m.subject_to(y + z <= 3)
    return m


def _square_rows():
    """A model constraint on a multi-column square alone, lifted to rows over the
    square's aux next to its 4 envelope rows (hs62)."""
    m = dm.Model("square_rows")
    x0 = m.continuous("x0", lb=0, ub=2)
    x1 = m.continuous("x1", lb=0, ub=2)
    x2 = m.continuous("x2", lb=0, ub=2)
    m.minimize(-x0 * x1 + x2)
    m.subject_to((x0 + x1 - x2 - 1) ** 2 <= 0.25)
    return m


FLAGGED = [
    (_sqrt_at_zero, "DISCOPT_KERNEL_SQRT_ZERO"),
    (_pinned_monomial, "DISCOPT_KERNEL_PINNED_MONOMIAL"),
    (_square_rows, "DISCOPT_KERNEL_SQUARE_ROWS"),
]
FLAGGED_IDS = [f.__name__.lstrip("_") for f, _ in FLAGGED]


@pytest.mark.parametrize(("factory", "flag"), FLAGGED, ids=FLAGGED_IDS)
def test_default_admits_and_opt_out_declines(default_flags, factory, flag):
    assert build_spatial_kernel_spec(factory()) is not None
    default_flags.setenv(flag, "0")
    assert build_spatial_kernel_spec(factory()) is None


@pytest.mark.parametrize(("factory", "flag"), FLAGGED, ids=FLAGGED_IDS)
@pytest.mark.usefixtures("other_routes")
def test_flagged_kernel_matches_python_tree(default_flags, factory, flag):
    # The fixtures' terms are the subject (a pinned base, a square row): the
    # presolve-apply route would substitute them away before the kernel sees them.
    default_flags.setenv("DISCOPT_PRESOLVE_APPLY", "0")
    got = _solve(factory())
    assert got.algorithm_route.startswith("native-spatial"), got.algorithm_route
    assert got.gap_certified, (got.status, got.bound, got.objective)
    default_flags.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    ref = _solve(factory())
    assert not ref.algorithm_route.startswith("native-spatial"), ref.algorithm_route
    assert ref.gap_certified, (ref.status, ref.algorithm_route)
    assert got.objective == pytest.approx(ref.objective, abs=1e-5, rel=1e-5)
    assert got.bound <= ref.objective + 1e-6 * (1 + abs(ref.objective))


def test_build_records_held_and_square_slots():
    """The records the two row-ownership flags read: a pinned base's 4 held slots
    (``fixed_base_slots``) and a multi-column square's 4 emitted rows
    (``square_emit_rows``), each 4 consecutive rows of the build."""
    from discopt._relax.uniform_relax import build_uniform_relaxation

    # The shape-keeping options the producer builds with (they hold the slots).
    kw = dict(skip_convex_lift=True, keep_row_shape=True, keep_tangent_shape=True)
    rel = build_uniform_relaxation(_pinned_monomial(), **kw)
    assert rel.fixed_base_slots, "pinned x**2 must record its held slots"
    for slots in rel.fixed_base_slots.values():
        assert list(slots) == list(range(slots[0], slots[0] + 4))
    rel = build_uniform_relaxation(_square_rows(), **kw)
    assert {int(w) for w, _, _ in rel.linform_square_specs} == set(rel.square_emit_rows)
    for rows in rel.square_emit_rows.values():
        assert list(rows) == list(range(rows[0], rows[0] + 4))
