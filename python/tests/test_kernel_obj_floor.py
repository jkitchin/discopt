"""The native kernel's separable objective floor (#1869 (c), ported from the Python
tree's ``separable_poly_bound``) and the open-factor admission it makes useful.

Without the floor, a kernel node over an open box has an ``Unbounded`` LP and no
bound of its own, and the open child of every split stays open: on ``ex4_1_5``
(``2x^2 - 1.05x^4 + x^6/6 - xy + y^2`` over ``x >= -5, y <= 5``) the kernel ran 1.4M
nodes in 27 s with no bound, where the Python tree certifies it in ~150 nodes.
"""

from __future__ import annotations

from pathlib import Path

import discopt.modeling as dm
import numpy as np
from discopt._relax.spatial_producer import _obj_floor_kw, solve_with_native_kernel

DATA = Path(__file__).parent / "data" / "minlplib_nl"


def _ex4_1_5_like(open_box: bool = True) -> dm.Model:
    m = dm.Model("ex4_1_5_like")
    x = m.continuous("x", lb=-5.0, ub=np.inf if open_box else 5.0)
    y = m.continuous("y", lb=-np.inf if open_box else -5.0, ub=5.0)
    m.minimize(2 * x**2 - 1.05 * x**4 + x**6 / 6 - x * y + y**2)
    return m


def test_floor_layout_and_gates(monkeypatch):
    m = _ex4_1_5_like()
    lo, hi = np.array([-5.0, -np.inf]), np.array([np.inf, 5.0])
    kw = _obj_floor_kw(m, 1.0, 0.25, lo, hi)
    flat = kw["obj_floor"]
    # [d, off, n_terms, (col, len, coeffs...)*]; the -xy cross term is split by
    # AM-GM into -x^2/2 and -y^2/2.
    assert flat[0] == 0.0 and flat[1] == 0.25 and flat[2] == 2.0
    assert flat[3] == 0.0 and flat[4] == 7.0
    np.testing.assert_allclose(flat[5:12], [0, 0, 1.5, 0, -1.05, 0, 1 / 6], rtol=1e-6)
    assert list(flat[12:]) == [1.0, 3.0, 0.0, 0.0, 0.5]
    # A finite box gets no floor (the LP bound binds there); the sentinel counts as open.
    assert _obj_floor_kw(m, 1.0, 0.0, np.array([-5.0, -5.0]), np.array([5.0, 5.0])) == {}
    assert "obj_floor" in _obj_floor_kw(m, 1.0, 0.0, np.array([-5.0, -1e20]), hi)
    monkeypatch.setenv("DISCOPT_SEPARABLE_POLY_BOUND", "0")
    assert _obj_floor_kw(m, 1.0, 0.0, lo, hi) == {}


def _spec_digest(model) -> str:
    """sha256 over the kernel spec's arrays, in key order (``meta_*`` excluded)."""
    import hashlib

    from discopt._relax.spatial_producer import build_spatial_kernel_spec

    spec = build_spatial_kernel_spec(model, open_factors=True)
    h = hashlib.sha256()
    for k in sorted(spec):
        if k.startswith("meta_"):
            continue
        h.update(k.encode())
        h.update(np.ascontiguousarray(np.asarray(spec[k], dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def _diagnose(res) -> str:
    keys = ("status", "node_count", "n_obj_floor_tighter", "n_obj_floor_prunes")
    got = {k: res.get(k) for k in keys}
    got["n_undecided"] = res.get("n_undecided")
    got["bound"] = res.get("bound")
    got["spec_digest"] = _spec_digest(_ex4_1_5_like())
    return repr(got)


def test_kernel_floor_closes_the_open_box(monkeypatch):
    """Fails without the floor: the same node budget ends with no bound."""
    monkeypatch.setenv("DISCOPT_KERNEL_OPEN_FACTORS", "1")
    m = _ex4_1_5_like()
    res = solve_with_native_kernel(m, open_factors=True, max_nodes=20_000)
    assert res is not None, "open-factor admission declined the model"
    # Measured locally 328 nodes on every run (RAYON 1/4, CPU load, 41 hash seeds,
    # 1e-13 coefficient perturbations: 328-351). One CI run ended `node_limit` and
    # its re-run passed on the same build, so on failure report what the kernel saw:
    # the spec digest says whether its INPUT differed from the local one
    # (d5f2f6f6580826b1 on Linux x86-64, Python 3.12, numpy 2.5).
    assert res["status"] == "optimal", _diagnose(res)
    # No incumbent is seeded here, so the floor works by raising node bounds (328
    # nodes, 145 raised, measured); in a full solve it also fathoms nodes.
    assert res["n_obj_floor_tighter"] > 0
    # Certificate: the bound is below the known optimum 0, the incumbent at it.
    off = float(res["meta_obj_offset"])
    assert res["bound"] + off <= 1e-9
    assert abs(res["incumbent"] + off) <= 1e-5

    monkeypatch.setenv("DISCOPT_SEPARABLE_POLY_BOUND", "0")
    res = solve_with_native_kernel(_ex4_1_5_like(), open_factors=True, max_nodes=20_000)
    assert res is not None
    assert res["status"] != "optimal"
    assert res["bound"] == -np.inf
    assert res["n_obj_floor_tighter"] == 0


def test_open_factor_route_certifies_ex4_1_5(monkeypatch):
    monkeypatch.setenv("DISCOPT_KERNEL_OPEN_FACTORS", "1")
    from discopt.modeling.core import from_nl

    m = from_nl(str(DATA / "ex4_1_5.nl"))
    r = m.solve(time_limit=60)  # backstop; measured 0.6 s
    assert r.status == "optimal"
    assert "native-spatial" in (r.algorithm_route or "")
    assert abs(r.objective) <= 1e-6
    assert r.bound <= 1e-9


def _ex4_1_5_with_fixable_column() -> dm.Model:
    """The open-box model plus a column the kernel presolve fixes and compacts away
    (``z == 2`` through a linear equality), so the floor's columns are renumbered."""
    m = _ex4_1_5_like()
    z = m.continuous("z", lb=0.0, ub=10.0)
    m.subject_to(z == 2.0)
    return m


def test_presolve_carries_the_floor(monkeypatch):
    """The kernel presolve declined any spec key it did not know, so a spec carrying
    ``obj_floor`` ran unpresolved: on knp5-40 (free-linear route, flag OFF) the root
    bound fell from -14.47 to -20 and the 30 s bound from 13.34 to 17.21 (max). The
    floor's columns are now frozen and renumbered by compaction."""
    from discopt._relax.spatial_presolve import _floor_col_slots, presolve_spec
    from discopt._relax.spatial_producer import build_spatial_kernel_spec

    monkeypatch.setenv("DISCOPT_KERNEL_OPEN_FACTORS", "1")
    spec = build_spatial_kernel_spec(_ex4_1_5_with_fixable_column(), open_factors=True)
    assert spec is not None and "obj_floor" in spec
    spec = {k: v for k, v in spec.items() if not k.startswith("meta_")}
    out = presolve_spec(spec)
    assert out is not None, "the presolve declined a spec with an objective floor"
    reduced, _expand, info = out
    flat = np.asarray(reduced["obj_floor"])
    cols = [int(flat[q]) for q in _floor_col_slots(flat)]
    assert cols and all(0 <= c < int(reduced["n_orig"]) for c in cols)
    assert info["n_cols_after"] <= info["n_cols_before"]
    # The same columns as before, in the reduced index space.
    before = np.asarray(spec["obj_floor"])
    np.testing.assert_array_equal(
        np.delete(flat, _floor_col_slots(flat)), np.delete(before, _floor_col_slots(before))
    )


def test_floor_col_slots_rejects_a_bad_layout():
    import pytest
    from discopt._relax.spatial_presolve import _floor_col_slots

    assert _floor_col_slots(np.array([0.0, 0.0, 2.0, 0, 1, 3.0, 1, 2, 1.0, 1.0])) == [3, 6]
    with pytest.raises(ValueError):
        _floor_col_slots(np.array([0.0, 0.0, 1.0, 0, 3, 1.0]))
