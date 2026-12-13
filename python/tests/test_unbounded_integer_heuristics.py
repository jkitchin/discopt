"""Integer columns with an infinite bound must not crash or hang a heuristic.

Each site below converted a bound with ``int()`` or split ``[lo, hi]`` at its midpoint,
and both break on an infinite bound:

- ``integer_local_search`` resampled with ``rng.integers(int(lb), int(ub) + 1)`` and
  raised ``OverflowError`` (MINLPLib ``ball_mk4_15``, whose 30 integers have no upper
  bound).
- ``nl_dive`` (Rust) split at ``floor((lo + hi) / 2)``. On ``(-inf, inf)`` that is NaN:
  the column read as fixed and the leaf carried NaN bounds, which ``Variable.ub``
  rejected. On ``[0, inf)`` it is ``inf``: the low child equalled its parent, and under
  ``deterministic=True`` (no deadline) the dive never returned.
- ``integer_box_search``, AMP's ``_integer_rounding_candidates`` and
  ``_build_fixed_integer_bounds``, and the warm-start ``_repair_discrete`` raised
  ``OverflowError`` from ``int(np.ceil(+-inf))``.

A bounded column must behave exactly as before; ``test_resample_range_bounded_is_unchanged``
and the Rust unit tests in ``nl_dive.rs`` check that.
"""

from __future__ import annotations

import math

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H

pytestmark = pytest.mark.smoke

INF = float("inf")


def _free_int() -> dm.Model:
    m = dm.Model()
    i = m.integer("i", lb=-INF, ub=INF)
    j = m.integer("j", lb=-INF, ub=INF)
    x = m.continuous("x", lb=-10, ub=10)
    m.minimize((i - 2.3) ** 2 + (j + 1.7) ** 2 + x**2)
    m.subject_to(i * j + x >= -3.0)
    return m


def _half_int() -> dm.Model:
    m = dm.Model()
    i = m.integer("i", lb=0, ub=INF)
    j = m.integer("j", lb=-INF, ub=5)
    m.minimize((i - 3.4) ** 2 + (j - 1.2) ** 2)
    m.subject_to(i * j >= 2.0)
    return m


MODELS = {"free": _free_int, "half": _half_int}


def _assert_point_ok(model: dm.Model, r) -> None:
    assert r.status in ("found", "not_found"), (r.status, r.reason)
    if r.status == "found":
        vals = {v.name: float(np.asarray(val)) for v, val in r.x.items()}
        assert all(math.isfinite(a) for a in vals.values()), vals
        for name in ("i", "j"):
            assert abs(vals[name] - round(vals[name])) <= 1e-6, vals
        i, j = vals["i"], vals["j"]
        # every model here has a product row ``i*j (+x) >= rhs``: check the point
        if "x" in vals:
            assert i * j + vals["x"] >= -3.0 - 1e-6, vals
        else:
            assert i * j >= 2.0 - 1e-6 and i >= 0 and j <= 5, vals


@pytest.mark.parametrize("name", sorted(MODELS))
def test_integer_local_search_unbounded_integers(name):
    model = MODELS[name]()
    r = H.integer_local_search(model, time_limit=5.0, deterministic=True)
    _assert_point_ok(model, r)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_nl_dive_unbounded_integers_finds_a_point(name):
    model = MODELS[name]()
    r = H.nl_dive(model, time_limit=5.0, deterministic=True)
    _assert_point_ok(model, r)
    assert r.status == "found", r.reason


_HANG_PROBE = """
import discopt.modeling as dm
from discopt import heuristics as H
m = dm.Model()
i = m.integer("i", lb=0, ub=float("inf"))
j = m.integer("j", lb=-float("inf"), ub=5)
m.minimize((i - 3.4) ** 2 + (j - 1.2) ** 2)
m.subject_to(i * j >= 2.0)
print(H.nl_dive(m, time_limit=5.0, deterministic=True).status)
"""


def test_nl_dive_half_unbounded_returns_under_deterministic():
    # Under ``deterministic=True`` the dive has no deadline, and on a ``[0, inf)``
    # column it used to loop forever inside Rust while holding the GIL, where no
    # in-process timeout (signal or thread) can stop it. Run it in a child process.
    import subprocess
    import sys

    p = subprocess.run(
        [sys.executable, "-c", _HANG_PROBE], capture_output=True, text=True, timeout=120
    )
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.strip().splitlines()[-1] == "found", p.stdout


def test_resample_range_bounded_is_unchanged():
    from discopt._relax.primal_heuristics import _resample_range

    checked = 0
    for lo, hi in [(0.0, 1.0), (-3.0, 7.0), (2.0, 2.0), (-100.0, 100.0)]:
        for x in (lo, hi, 0.5 * (lo + hi)):
            assert _resample_range(lo, hi, x) == (int(lo), int(hi))
            checked += 1
    assert checked == 12


@pytest.mark.parametrize(
    "lo, hi, x",
    [
        (-INF, INF, 0.0),
        (-INF, INF, 37.0),
        (0.0, INF, 3.0),
        (-INF, 5.0, 2.0),
        (-100.0, INF, -100.0),
        (-INF, -50.0, 80.0),
        (0.0, INF, INF),
        (-1e300, 1e300, 4.0),
    ],
)
def test_resample_range_unbounded_is_finite_and_drawable(lo, hi, x):
    from discopt._relax.primal_heuristics import _resample_range

    lo_i, hi_i = _resample_range(lo, hi, x)
    assert lo_i <= hi_i
    assert lo <= lo_i and hi_i <= hi
    if math.isfinite(x):
        # the window contains the current value when the box does
        xr = round(x)
        if lo <= xr <= hi:
            assert lo_i <= xr <= hi_i
    v = int(np.random.default_rng(0).integers(lo_i, hi_i + 1))
    assert lo_i <= v <= hi_i


def test_integer_box_search_unbounded_integers():
    from discopt._relax.primal_heuristics import integer_box_search

    for build in MODELS.values():
        model = build()
        n = sum(int(v.size) for v in model._variables)
        x0 = np.full(n, 3.0)
        out = integer_box_search(model, x0, radius=1, time_budget=5.0)
        if out is not None:
            x = np.asarray(out[0], dtype=np.float64)
            assert np.all(np.isfinite(x))


def test_amp_integer_rounding_unbounded_integers():
    from discopt.solvers.amp import _build_fixed_integer_bounds, _integer_rounding_candidates

    model = _free_int()
    x = np.array([2.4, -1.6, 0.3])
    cands = _integer_rounding_candidates(x, model)
    assert cands
    for c in cands:
        assert np.all(np.isfinite(c))
        assert c[0] == round(c[0]) and c[1] == round(c[1])
    assert any(c[0] == 2.0 and c[1] == -2.0 for c in cands)

    lb = np.array([-INF, -INF, -10.0])
    ub = np.array([INF, INF, 10.0])
    nlp_lb, nlp_ub = _build_fixed_integer_bounds(x, model, lb, ub)
    assert list(nlp_lb[:2]) == [2.0, -2.0] and list(nlp_ub[:2]) == [2.0, -2.0]


def test_warm_start_repair_skips_unbounded_integers():
    from discopt.warm_start import _repair_discrete

    model = _half_int()
    x = np.array([1.0, 1.0])
    # Must not raise; an unbounded integer is outside what this repair enumerates.
    _repair_discrete(model, x, [0, 1], None)
