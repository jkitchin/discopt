"""#2421: the native-kernel admission flags of ``performance-plan.md`` 123.8.

Each flag (default ON since its section-5 panel) admits one class of model the kernel
producer declined on a probe/real-box mismatch. Every test pins all of them off, then
turns on only the flag under test, so each admission is attributed to exactly the
flags it needs.

The flags, and the class each admits:

* ``DISCOPT_KERNEL_RATIO``: a registered quotient of originals (``ratio_map``).
* ``DISCOPT_KERNEL_XLOGX``: the entropy atom ``t ln t`` as a kernel ``UniTerm``.
* ``DISCOPT_KERNEL_POLE_COST``: objective cost on a lifted column open at a pole.
* ``DISCOPT_KERNEL_BLF_ROWS``: a product whose support also carries a model row.
* ``DISCOPT_KERNEL_BLF_HOLD``: a McCormick row over an open factor bound.
* ``DISCOPT_KERNEL_EXP_RANGE``: an ``exp`` base past ``t = 40``.
* ``DISCOPT_KERNEL_CURV_HOLD``: an atom with no single curvature on the root box.
* ``DISCOPT_VAR_POWER_ODD_HULL``: the two-piece hull for ``x**n`` (odd) in a product.
* ``DISCOPT_KERNEL_ABS_FORM``: ``|t|`` of an affine form over several columns.
* ``DISCOPT_KERNEL_NORM_OA``: a Euclidean norm the default build lifts to an OA aux.
"""

from __future__ import annotations

from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.clamp_slabs import clamped_box, relaxation_floor
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt.modeling.core import from_nl

FLAGS = (
    "DISCOPT_KERNEL_RATIO",
    "DISCOPT_KERNEL_XLOGX",
    "DISCOPT_KERNEL_POLE_COST",
    "DISCOPT_KERNEL_BLF_ROWS",
    "DISCOPT_KERNEL_BLF_HOLD",
    "DISCOPT_KERNEL_EXP_RANGE",
    "DISCOPT_KERNEL_CURV_HOLD",
    "DISCOPT_VAR_POWER_ODD_HULL",
    "DISCOPT_KERNEL_ABS_FORM",
    "DISCOPT_KERNEL_NORM_OA",
)

DATA = Path(__file__).parent / "data"
CORPUS = DATA / "minlplib_nl"


@pytest.fixture
def flags_off(monkeypatch):
    for f in FLAGS:
        monkeypatch.setenv(f, "0")
    monkeypatch.delenv("DISCOPT_KERNEL_POLE_AUX", raising=False)
    return monkeypatch


def _box(m):
    lb = np.concatenate([np.asarray(v.lb, dtype=float).ravel() for v in m._variables])
    ub = np.concatenate([np.asarray(v.ub, dtype=float).ravel() for v in m._variables])
    if np.isinf(lb).any() or np.isinf(ub).any():
        return clamped_box(lb, ub)
    return lb, ub


def _admitted(make, box=None) -> bool:
    m = make()
    return build_spatial_kernel_spec(m, bounds=_box(m) if box is None else box) is not None


def _xlogx():
    m = dm.Model("xlogx")
    x = m.continuous("x", lb=0.05, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    m.minimize(x * dm.log(x) + (x - y) ** 2 - x * y + 0.3 * y)
    return m


def _pole_cost():
    # ``-x/(x + y)`` puts cost on the product of ``x`` and ``(x + y)**-1``, open
    # upward at the origin, in the direction the objective descends. The true
    # problem is bounded: the optimum is -1.5 at (1, 1).
    m = dm.Model("pole_cost")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.minimize(-x / (x + y) - y)
    return m


def _blf_rows():
    # ``x*y + y - 4.9 x == 0`` lifts to a row over exactly the product's support.
    m = dm.Model("blf_rows")
    x = m.continuous("x", lb=1.0, ub=3.0)
    y = m.continuous("y", lb=0.5, ub=2.0)
    m.subject_to(x * y + y - 4.9 * x == 0)
    m.minimize((x - 2) ** 2 + x * y)
    return m


def _abs_form():
    # ``|x - y + 0.5|``: a two-column base. The optimum is -5.1 at (2, 3).
    m = dm.Model("abs_form")
    x = m.continuous("x", lb=-1.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=3.0)
    m.minimize(dm.abs(x - y + 0.5) - x * y + 0.2 * x)
    return m


def _norm():
    # ``sqrt(0.25 (x + z)**2 + 0.0625 y**2)``: a Euclidean norm of two forms.
    m = dm.Model("norm")
    x = m.continuous("x", lb=0.5, ub=3.0)
    y = m.continuous("y", lb=-1.0, ub=2.0)
    z = m.continuous("z", lb=0.0, ub=2.0)
    m.minimize(dm.sqrt(0.25 * (x + z) ** 2 + 0.0625 * y**2) - x * y + z)
    return m


def _norm_half():
    # The same norm written ``(...)**0.5`` (ex8_6_2's pairwise distances).
    m = dm.Model("norm_half")
    x = m.continuous("x", lb=0.5, ub=3.0)
    y = m.continuous("y", lb=-1.0, ub=2.0)
    z = m.continuous("z", lb=0.0, ub=2.0)
    m.minimize((0.25 * (x + z) ** 2 + 0.0625 * y**2) ** 0.5 - x * y + z)
    return m


def _odd_product():
    # ``x**3 * y`` with ``x`` straddling 0 reaches ``_relax_var_power``; the true
    # minimum is -9.75 at (-2, 2).
    m = dm.Model("odd_product")
    x = m.continuous("x", lb=-2.0, ub=1.5)
    y = m.continuous("y", lb=0.5, ub=2.0)
    m.minimize(x**3 * y + (x - 0.5) ** 2)
    return m


_ADMIT_CASES = list(
    zip(
        [
            "xlogx",
            "pole_cost",
            "blf_rows",
            "abs_form",
            "ratio",
            "blf_hold",
            "exp_range",
            "curv",
            "norm_oa",
            "norm_oa_pow_half",
        ],
        [
            (_xlogx, ("DISCOPT_KERNEL_XLOGX",)),
            (_pole_cost, ("DISCOPT_KERNEL_POLE_COST",)),
            (_blf_rows, ("DISCOPT_KERNEL_BLF_ROWS",)),
            (_abs_form, ("DISCOPT_KERNEL_ABS_FORM",)),
            (lambda: from_nl(str(CORPUS / "wallfix.nl")), ("DISCOPT_KERNEL_RATIO",)),
            (lambda: from_nl(str(CORPUS / "heatexch_gen1.nl")), ("DISCOPT_KERNEL_BLF_HOLD",)),
            (
                lambda: from_nl(str(CORPUS / "contvar.nl")),
                ("DISCOPT_KERNEL_EXP_RANGE", "DISCOPT_KERNEL_RATIO"),
            ),
            (
                lambda: from_nl(str(DATA / "issue_2421" / "mhw4d.nl")),
                ("DISCOPT_KERNEL_CURV_HOLD",),
            ),
            (_norm, ("DISCOPT_KERNEL_NORM_OA",)),
            (_norm_half, ("DISCOPT_KERNEL_NORM_OA",)),
        ],
    )
)


def _admit_arms():
    """One spec build per test (contvar's build alone is ~2 s, ~6 s on CI): the
    all-off decline, the all-on admission, and each named flag dropped in turn."""
    for name, (make, flags) in _ADMIT_CASES:
        yield pytest.param(make, (), False, id=f"{name}-all_off")
        yield pytest.param(make, flags, True, id=f"{name}-on")
        if len(flags) > 1:
            for f in flags:
                rest = tuple(g for g in flags if g != f)
                yield pytest.param(make, rest, False, id=f"{name}-without_{f}")


@pytest.mark.parametrize("make,on,admits", list(_admit_arms()))
def test_each_flag_admits_its_class(flags_off, make, on, admits):
    """Declined with every flag off, admitted with the named flags on, and (for a
    class that needs several) declined with any one of them off again. A
    single-flag class's "without" arm is its all-off arm."""
    for f in on:
        flags_off.setenv(f, "1")
    assert _admitted(make) is admits, (on, admits)


def test_var_power_odd_hull_tightens_soundly(flags_off):
    box = (np.array([-2.0, 0.5]), np.array([1.5, 2.0]))
    off = relaxation_floor(_odd_product(), *box)
    flags_off.setenv("DISCOPT_VAR_POWER_ODD_HULL", "1")
    on = relaxation_floor(_odd_product(), *box)
    assert off is not None and on is not None
    # Measured: -16.0 off, -10.5625 on; the true minimum is -9.75.
    assert on > off + 1.0
    assert on <= -9.75 + 1e-9


@pytest.mark.parametrize(
    "make,flags,opt",
    [
        (_xlogx, ("DISCOPT_KERNEL_XLOGX",), None),
        (_abs_form, ("DISCOPT_KERNEL_ABS_FORM",), -5.1),
        # ex8_5_3 needs all three: a ratio of originals, ``x log x``, and cost on a
        # pole column. MINLPLib optimum -0.00413543.
        (
            lambda: from_nl(str(CORPUS / "ex8_5_3.nl")),
            ("DISCOPT_KERNEL_POLE_COST", "DISCOPT_KERNEL_RATIO", "DISCOPT_KERNEL_XLOGX"),
            -0.0041354299,
        ),
    ],
    ids=["xlogx", "abs_form", "ex8_5_3"],
)
def test_kernel_route_certifies_soundly(flags_off, make, flags, opt):
    for f in flags:
        flags_off.setenv(f, "1")
    r = make().solve(time_limit=20)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal"
    assert r.bound <= r.objective + 1e-9
    if opt is not None:
        assert r.objective == pytest.approx(opt, abs=1e-6)
        assert r.bound <= opt + 1e-6


def test_norm_spec_packs_the_forms_of_the_lift(flags_off):
    """``sqrt(0.25 (x0 + x2)**2 + 0.0625 x1**2)``: two forms, scaled by ``sqrt(c_i)``."""
    from discopt._relax.spatial_producer import _pack_norms

    m = _norm()
    flags_off.setenv("DISCOPT_KERNEL_NORM_OA", "1")
    spec = build_spatial_kernel_spec(m, bounds=_box(m))
    assert spec is not None and "norm_spec" in spec
    packed = spec["norm_spec"]
    assert packed[0] == 1.0 and packed[2] == 2.0
    # Round trip on a hand-built term.
    assert list(_pack_norms([(5, [({0: 0.5, 2: 0.5}, 0.0), ({1: 0.25}, 0.1)])])) == [
        1.0, 5.0, 2.0, 2.0, 0.0, 2.0, 0.5, 0.5, 0.0, 1.0, 1.0, 0.25, 0.1,
    ]  # fmt: skip
    flags_off.setenv("DISCOPT_KERNEL_NORM_OA", "0")
    assert build_spatial_kernel_spec(m, bounds=_box(m)) is None


def test_norm_oa_certifies_nvs05(flags_off):
    """nvs05: uncertified at 30 s on the Python tree (bound 5.4546); the kernel with
    its norm rows certifies the MINLPLib optimum 5.47093411."""
    for f in FLAGS:
        flags_off.delenv(f, raising=False)
    flags_off.setenv("DISCOPT_KERNEL_NORM_OA", "1")
    # #2441 item 7: GINS and ALNS run by default; on nvs05 ALNS makes one 2 s call that
    # finds nothing (359 nodes and the optimum either way, measured), which took this
    # test over the fast lane's 15 s budget. The claim here is the norm rows'.
    flags_off.setenv("DISCOPT_HEUR_GINS", "0")
    flags_off.setenv("DISCOPT_HEUR_ALNS", "0")
    # Likewise #2469's heuristics-first phase (CI: 17.1 s with it, against 15 s).
    flags_off.setenv("DISCOPT_HEUR_FIRST", "0")
    r = from_nl(str(CORPUS / "nvs05.nl")).solve(time_limit=30)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal"
    assert r.objective == pytest.approx(5.470934108, abs=1e-5)
    assert r.bound <= 5.470934108 + 1e-6


def test_a_column_wholly_past_the_sentinel_declines(monkeypatch):
    """#2192's reproducer: ``1/(k (1 + x**2))`` with ``k = 2**-1000`` is >= 1e300 on
    every box, so the kernel reads it as open at every node and no envelope over it
    ever forms. ``DISCOPT_KERNEL_BLF_HOLD`` admitted it and the kernel spun to
    100,000 nodes at bound -1.5; it must decline, and the solve certify 0.1."""
    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    k = 2.0**-1000
    m = dm.Model("tiny_denominator")
    x = m.continuous("x", lb=-3.0, ub=3.0)
    m.minimize(k * ((x - 1.0) ** 2 / (k * (1.0 + x**2))) + 0.5 * x)
    assert build_spatial_kernel_spec(m, bounds=_box(m)) is None
    r = m.solve(time_limit=30)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(0.1, abs=1e-3)
    assert r.bound <= 0.1 + 1e-4


def test_defaults_are_on(monkeypatch):
    from discopt._relax import spatial_producer as sp
    from discopt._relax import uniform_relax as ur

    for f in FLAGS:
        monkeypatch.delenv(f, raising=False)
    readers = (
        sp._ratio_enabled,
        sp._xlogx_enabled,
        sp._pole_cost_enabled,
        sp._blf_rows_enabled,
        sp._blf_hold_enabled,
        sp._exp_range_enabled,
        sp._curv_hold_enabled,
        ur._var_power_odd_hull_enabled,
        sp._abs_form_enabled,
        sp._norm_oa_enabled,
    )
    assert len(readers) == len(FLAGS)
    assert all(r() for r in readers)
    for f in FLAGS:
        monkeypatch.setenv(f, "0")
    assert not any(r() for r in readers)
