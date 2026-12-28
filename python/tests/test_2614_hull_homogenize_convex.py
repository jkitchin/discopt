"""#2614: ``DISCOPT_HULL_HOMOGENIZE_CONVEX`` -- the homogenized perspective for convex
polynomial disjunct rows when the hull lowering is not certified convex.

A convex polynomial row the cone does not take (``x0^2 + x2^2 - 1.43 x1 <= 1.04``:
``x1`` has no square) kept the eps-perspective ``yhat g(v / yhat)``. On the #1858
seed-41 model its ``v / yhat`` reached ``2e8`` and the square ``4e16``, the kernel's
node LPs built on those McCormick rows were undecided, and the search spent 40 of its
94 s on refused exact Farkas checks (743 nodes with the tangent cuts off). Pinned here:

* flag OFF (`=0`, the opt-out since it went default ON): such a row keeps the
  eps-perspective;
* flag ON, lowering not certified convex: the row is homogenized (no division);
* flag ON, lowering certified convex: unchanged, and the solve stays on the convex
  route;
* the emitted row, evaluated as built: exactly 0 at ``y = 0``, exact at ``y = 1``
  (feasible points kept, points violating the row by 1e-3 cut), and containing every
  perspective point at fractional ``y`` (a relaxation of the hull);
* the differential battery (no feasible point cut, no infeasible point admitted);
* solves agree with big-M, and seed 41 certifies.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._point_eval import compile_point_fn
from discopt._relax import gdp_reformulate as G
from discopt._relax.gdp_reformulate import _collect_variables, _is_linear, reformulate_gdp
from gdp_differential import Shape, run_shape

FLAG = "DISCOPT_HULL_HOMOGENIZE_CONVEX"

# (row builder over (x, y, z), g(x, y, z) <= 0 for the row, convex lowering?)
ROWS = {
    # The detector does not certify this row's eps-perspective: the kernel route.
    "parabola": (
        lambda x, y, z: (x - 1) ** 2 + y <= 1,
        lambda x, y, z: (x - 1) ** 2 + y - 1,
        False,
    ),
    "ge_sense": (
        lambda x, y, z: -(x**2 + (y - 0.5) ** 2) + 3 * z >= -2,
        lambda x, y, z: x**2 + (y - 0.5) ** 2 - 3 * z - 2,
        False,
    ),
    # Its eps-perspective IS certified convex: the convex route, left alone.
    "two_linear": (
        lambda x, y, z: 2 * x**2 - 1.5 * y + 0.5 * z <= -1,
        lambda x, y, z: 2 * x**2 - 1.5 * y + 0.5 * z + 1,
        True,
    ),
}
KERNEL = [n for n, (_, _, convex) in ROWS.items() if not convex]


def _model(name):
    build = ROWS[name][0]
    m = dm.Model(name)
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-2, ub=4)
    z = m.continuous("z", lb=-1, ub=2)
    m.either_or([[build(x, y, z)], [x >= 2.5]], name="d")
    m.minimize(x + y + z)
    return m


def _nonlinear_rows(low):
    return [c for c in low._constraints if not _is_linear(c.body)]


def test_flag_is_default_on(monkeypatch):
    """Graduated with the lift and reverted with it on review of #2633 (alone it lost
    #1858 seed 114); graduated alone on its 2026-12-19 panel, where seed 114 no longer
    regresses. ``=0`` opts out."""
    from discopt.solver_tuning import SolverTuning

    monkeypatch.delenv(FLAG, raising=False)
    assert SolverTuning().hull_homogenize_convex is True
    monkeypatch.setenv(FLAG, "0")
    assert SolverTuning().hull_homogenize_convex is False


@pytest.mark.parametrize(
    "seed",
    [52, pytest.param(114, marks=[pytest.mark.slow, pytest.mark.correctness])],  # 114: ~27 s
)
def test_default_hull_certifies_battery_seed(monkeypatch, seed):
    """The default path (no flag set). Seed 52: with ``=0`` the hull search hits the
    node budget (1,170 nodes and a 60 s time limit on the panel, bound -2.5705 against
    the optimum -2.53219); by default it certifies in 7 nodes. Seed 114 is the
    certification the flag once lost (29 nodes either way on the panel)."""
    import test_1858_disjunct_rhs as T

    monkeypatch.delenv(FLAG, raising=False)
    m = T._battery_model(seed, raw=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve(gdp_method="hull", max_nodes=60, deterministic=True, time_limit=120)
    assert r.status == "optimal", (r.status, r.node_count, r.bound)


@pytest.mark.parametrize("name", list(ROWS))
def test_flag_off_keeps_the_eps_perspective(monkeypatch, name):
    monkeypatch.setenv(FLAG, "0")
    (row,) = _nonlinear_rows(reformulate_gdp(_model(name), "hull"))
    assert "/" in str(row.body)


@pytest.mark.parametrize("name", KERNEL)
def test_flag_on_homogenizes_a_lowering_that_is_not_convex(monkeypatch, name):
    monkeypatch.setenv(FLAG, "1")
    before = dict(G._HULL_CONVEX_STATS)
    (row,) = _nonlinear_rows(reformulate_gdp(_model(name), "hull"))
    assert "/" not in str(row.body) and "sqrt" not in str(row.body), row.body
    assert G._HULL_CONVEX_STATS["homogenize"] == before["homogenize"] + 1
    assert G._HULL_CONVEX_STATS["convex_rows"] == before["convex_rows"] + 1


@pytest.mark.usefixtures("other_routes")
def test_flag_on_keeps_a_convex_lowering_and_its_route(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    before = dict(G._HULL_CONVEX_STATS)
    (row,) = _nonlinear_rows(reformulate_gdp(_model("two_linear"), "hull"))
    assert "/" in str(row.body)
    assert G._HULL_CONVEX_STATS["kept_convex"] == before["kept_convex"] + 1
    assert G._HULL_CONVEX_STATS["convex_rows"] == before["convex_rows"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _model("two_linear").solve(gdp_method="hull", time_limit=60)
    assert r.status == "optimal"
    assert "nlp-bb" in (r.algorithm_route or ""), r.algorithm_route


@pytest.mark.parametrize("name", KERNEL)
def test_the_row_is_exact_at_integer_points_and_relaxes_the_hull(monkeypatch, name):
    monkeypatch.setenv(FLAG, "1")
    g = ROWS[name][1]
    low = reformulate_gdp(_model(name), "hull")
    (row,) = _nonlinear_rows(low)
    names = set(_collect_variables(row.body))
    (sel,) = [n for n in names if n.startswith("_gdp_aux_")]
    copy = {}
    for v in ("x", "y", "z"):
        hits = [n for n in names if n.endswith(f"_v_{v}_0")]
        if hits:
            (copy[v],) = hits
    assert copy, names
    fn = compile_point_fn(row.body, low)
    index = {v.name: low._flat_var_offset(v) for v in low._variables}
    n_flat = sum(v.size for v in low._variables)
    sign = 1.0 if row.sense == "<=" else -1.0  # rhs is 0: value <= 0 means satisfied

    def value(p, s):
        w = np.zeros(n_flat)
        for v, n in copy.items():
            w[index[n]] = p[v]
        w[index[sel]] = s
        return sign * float(fn(w).reshape(()))

    rng = np.random.default_rng(2614)
    checks = 0
    assert value({"x": 0.0, "y": 0.0, "z": 0.0}, 0.0) == 0.0  # off: exactly 0 (#1043)
    checks += 1
    for _ in range(600):
        p = {"x": rng.uniform(-3, 3), "y": rng.uniform(-2, 4), "z": rng.uniform(-1, 2)}
        gv = g(p["x"], p["y"], p["z"])
        if gv <= 0:
            assert value(p, 1.0) <= 1e-9, p
            s = rng.uniform(0.01, 0.99)
            assert value({k: s * v for k, v in p.items()}, s) <= 1e-9, (p, s)
            checks += 2
        elif gv >= 1e-3:
            assert value(p, 1.0) > 0.0, p
            checks += 1
    assert checks > 400, checks


@pytest.mark.parametrize("name", KERNEL)
def test_differential_battery(monkeypatch, name):
    monkeypatch.setenv(FLAG, "1")
    g = ROWS[name][1]
    shape = Shape(
        f"homog_{name}",
        lambda: _model(name),
        lambda v, t: g(v["x"], v["y"], v["z"]) <= t or v["x"] >= 2.5 - t,
        n_samples=60,
    )
    rep = run_shape(shape, "hull")
    assert rep.refused is None, rep.refused
    assert rep.feasible_checked > 0 and rep.infeasible_checked > 0, rep
    rep.assert_sound()


@pytest.mark.parametrize("name", KERNEL)
def test_solves_agree_with_big_m(monkeypatch, name):
    monkeypatch.setenv(FLAG, "1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _model(name).solve(gdp_method="hull", time_limit=60)
        ref = _model(name).solve(gdp_method="big-m", time_limit=60)
    assert r.status == "optimal" and ref.status == "optimal", (r.status, ref.status)
    assert r.objective == pytest.approx(ref.objective, abs=1e-5)


def test_seed41_hull_certifies(monkeypatch):
    """The #2614 model: 743 nodes / 95 s with the tangent cuts off and the flag off,
    25 nodes / 6 s with it on; 7 nodes and 1 node with the tangent cuts on."""
    import test_1858_disjunct_rhs as T

    monkeypatch.setenv(FLAG, "1")
    before = G._HULL_CONVEX_STATS["convex_rows"]
    m = T._battery_model(41, raw=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.solve(gdp_method="hull", time_limit=120, max_nodes=200)
    assert G._HULL_CONVEX_STATS["convex_rows"] > before
    assert r.status == "optimal", r.status
    assert r.objective == pytest.approx(T.SEED41_OPT, abs=1e-5)
    assert r.bound <= r.objective + 1e-9


def test_a_discarded_pass_leaves_no_warnings_or_counts(monkeypatch):
    """#2633 review: when the homogenized second pass replaces the first, the first
    pass's warnings were emitted too and its rows counted in ``_HULL_*_STATS``. Each
    pass here warns once; exactly one warning must surface, and the counters must move
    as they do for the returned pass alone."""
    monkeypatch.setenv(FLAG, "1")
    real = G._reformulate_gdp_body
    calls = [0]

    def body(*a, **k):
        calls[0] += 1
        warnings.warn(f"probe pass {calls[0]}", UserWarning, stacklevel=2)
        return real(*a, **k)

    # The returned pass alone, for the expected counts.
    token = G._HOMOGENIZE_CONVEX.set(True)
    try:
        exact0 = dict(G._HULL_EXACT_STATS)
        real(_model("parabola"), "hull")
        single = {k: G._HULL_EXACT_STATS[k] - exact0[k] for k in exact0}
    finally:
        G._HOMOGENIZE_CONVEX.reset(token)

    monkeypatch.setattr(G, "_reformulate_gdp_body", body)
    exact0 = dict(G._HULL_EXACT_STATS)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        G.reformulate_gdp(_model("parabola"), "hull")
    assert calls[0] == 2, "the second pass did not run, so this test checks nothing"
    probes = [str(x.message) for x in w if str(x.message).startswith("probe")]
    assert probes == ["probe pass 2"], probes
    assert {k: G._HULL_EXACT_STATS[k] - exact0[k] for k in exact0} == single
