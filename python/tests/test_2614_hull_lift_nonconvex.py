"""#2614: ``DISCOPT_HULL_LIFT_NONCONVEX`` -- the eps-free lifted perspective for a
nonconvex non-polynomial disjunct row.

Such a row (``exp(0.3 x0 x1) <= 4.38``) is not a polynomial, so the homogenized
perspective does not take it, and it kept the eps-perspective, whose reciprocal
``1 / ((1 - eps) y + eps)`` is fixed at ``1e8`` (its square ``1e16``) when the disjunct
is off. On the #1858 battery seed 114 (with ``DISCOPT_HULL_HOMOGENIZE_CONVEX=1``) the
kernel's node LPs over such boxes were infeasible but uncertifiable, and the tree
stalled at -0.76 against the optimum 1.194 (~150k nodes at 120 s); lifted, it
certifies in 16 nodes. Pinned here:

* default ON (graduated after its section 5 panels); ``=0`` keeps the eps-perspective;
* flag ON: the row is ``y g(t)`` with ``v - y t = 0`` (no division), counted;
* a row the detector proves convex keeps the eps-perspective (the retired
  ``DISCOPT_HULL_LIFTED_PERSPECTIVE`` lost GDPlib eight_process lifting convex rows);
* a row with no finite enclosure on its disjunct's box keeps it too, counted;
* the differential battery, agreement with big-M, and seed 114.
"""

from __future__ import annotations

import math
import warnings

import discopt.modeling as dm
import pytest
from discopt._relax import gdp_reformulate as G
from discopt._relax.gdp_reformulate import _is_linear, reformulate_gdp
from gdp_differential import Shape, run_shape

FLAG = "DISCOPT_HULL_LIFT_NONCONVEX"


def _exp_model():
    """Disjunct 1: ``exp(0.6 x z) <= 1.5 + y`` (nonconvex: exp of a bilinear)."""
    m = dm.Model("lift_exp")
    x = m.continuous("x", lb=-2, ub=2)
    z = m.continuous("z", lb=-2, ub=2)
    y = m.continuous("y", lb=-1, ub=1)
    m.either_or([[dm.exp(0.6 * x * z) - y <= 1.5], [x >= 1.5, z <= -1]], name="d")
    m.minimize(-x - z + 0.2 * y)
    return m


def _exp_ok(v, t):
    return math.exp(0.6 * v["x"] * v["z"]) - v["y"] <= 1.5 + t or (
        v["x"] >= 1.5 - t and v["z"] <= -1 + t
    )


def _convex_model():
    """``exp(x) + z <= 2``: proven convex, keeps the eps-perspective."""
    m = dm.Model("lift_convex")
    x = m.continuous("x", lb=-2, ub=2)
    z = m.continuous("z", lb=-2, ub=2)
    m.either_or([[dm.exp(x) + z <= 2], [x >= 1.5]], name="d")
    m.minimize(-x - z)
    return m


def _unbounded_model():
    """``log(x + 1) <= 0.5`` on ``x in [-1, 1]``: concave in a ``<=`` row, so not
    proven convex, and ``log`` has no finite enclosure at ``x = -1``."""
    m = dm.Model("lift_unbounded")
    x = m.continuous("x", lb=-1, ub=1)
    z = m.continuous("z", lb=-1, ub=1)
    m.either_or([[dm.log(x + 1) + z <= 0.5], [x >= 0.8]], name="d")
    m.minimize(-x - z)
    return m


def _nonlinear_rows(low):
    return [c for c in low._constraints if not _is_linear(c.body)]


def test_flag_is_default_on(monkeypatch):
    from discopt.solver_tuning import SolverTuning

    monkeypatch.delenv(FLAG, raising=False)
    assert SolverTuning().hull_lift_nonconvex is True
    monkeypatch.setenv(FLAG, "0")
    assert SolverTuning().hull_lift_nonconvex is False


def test_flag_off_keeps_the_eps_perspective(monkeypatch):
    monkeypatch.setenv(FLAG, "0")
    (row,) = _nonlinear_rows(reformulate_gdp(_exp_model(), "hull"))
    assert "/" in str(row.body)


def test_flag_on_lifts_a_nonconvex_exp_row(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    before = dict(G._HULL_LIFT_STATS)
    low = reformulate_gdp(_exp_model(), "hull")
    rows = _nonlinear_rows(low)
    assert all("/" not in str(r.body) for r in rows), [str(r.body) for r in rows]
    ratio = [c for c in low._constraints if c.name and c.name.startswith("_hull_ratio0_")]
    assert len(ratio) == 3  # one per variable of the row (x, z, y)
    assert G._HULL_LIFT_STATS["lifted"] == before["lifted"] + 1


def test_a_convex_row_keeps_the_eps_perspective(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    before = dict(G._HULL_LIFT_STATS)
    (row,) = _nonlinear_rows(reformulate_gdp(_convex_model(), "hull"))
    assert "/" in str(row.body)
    assert G._HULL_LIFT_STATS == before


def test_an_unbounded_enclosure_keeps_the_eps_perspective(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    before = dict(G._HULL_LIFT_STATS)
    m = _unbounded_model()
    n_vars = len(m._variables)
    low = reformulate_gdp(m, "hull")
    (row,) = _nonlinear_rows(low)
    assert "/" in str(row.body)
    assert G._HULL_LIFT_STATS["declined_unbounded"] == before["declined_unbounded"] + 1
    assert G._HULL_LIFT_STATS["lifted"] == before["lifted"]
    # A declined lift registers no ratio column.
    assert not [v for v in low._variables if "_t0_" in v.name]
    assert len(m._variables) == n_vars


def test_differential_battery(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    rep = run_shape(Shape("lift_exp", _exp_model, _exp_ok, n_samples=60), "hull")
    assert rep.refused is None, rep.refused
    assert rep.feasible_checked > 0 and rep.infeasible_checked > 0, rep
    rep.assert_sound()


def test_default_lift_makes_exp_eq_decidable(monkeypatch):
    """The #2142 ``exp_eq`` shape is a strict xfail under the eps-perspective: the off
    disjunct evaluates ``exp(v / eps)``, which overflows at every probed point, so the
    battery cannot decide it. Under the default lift there is no ``v / eps`` and the
    battery decides every point, soundly."""
    import test_2142_hull_lifted_perspective_retired as R

    monkeypatch.delenv(FLAG, raising=False)
    (shape,) = [s for s in R.SHAPES if s.name == "exp_eq"]
    rep = run_shape(shape, "hull")
    assert rep.refused is None, rep.refused
    assert rep.feasible_checked > 0 and rep.infeasible_checked > 0, rep
    rep.assert_sound()


def test_solve_agrees_with_big_m(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _exp_model().solve(gdp_method="hull", time_limit=60)
        ref = _exp_model().solve(gdp_method="big-m", time_limit=60)
    assert r.status == "optimal" and ref.status == "optimal", (r.status, ref.status)
    assert r.objective == pytest.approx(ref.objective, abs=1e-5)


@pytest.mark.slow
def test_seed114_certifies_with_both_hull_flags(monkeypatch):
    """Stalled at -0.76 (~150k nodes at 120 s) with only the homogenize flag; 16 nodes
    with both. ``max_nodes`` is the quality bar, the time limit a backstop."""
    import test_1858_disjunct_rhs as T

    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("DISCOPT_HULL_HOMOGENIZE_CONVEX", "1")
    before = G._HULL_LIFT_STATS["lifted"]
    m = T._battery_model(114, raw=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve(gdp_method="hull", time_limit=120, max_nodes=300)
        ref = T._battery_model(114, raw=False).solve(gdp_method="big-m", time_limit=120)
    assert G._HULL_LIFT_STATS["lifted"] > before
    assert r.status == "optimal", (r.status, r.bound, r.node_count)
    assert ref.status == "optimal"
    assert r.objective == pytest.approx(ref.objective, abs=1e-5)
    assert r.bound <= ref.objective + 1e-6
