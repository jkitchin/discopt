"""``DISCOPT_KERNEL_TRILINEAR``: trilinear products reach the native spatial kernel.

The producer used to decline any model whose relaxation records a trilinear term
(``rel.trilinear_map``). The cold build lowers ``x*y*z`` by recursive McCormick
(``uniform_relax._fold_product``): ``t = x*y`` into an intermediate aux, then
``w = t*z``, each an ``_emit_mccormick`` call that records a
``bilinear_linform_specs`` entry. So both products are ``BlfTerm``s the kernel
already regenerates per box; the Rust row fixtures are
``mccormick_patch::trilinear_chain_*``. Under the flag the trilinear term is
admitted when its output is a claimed ``BlfTerm`` output. Default ON; ``=0``
restores the decline.
"""

from __future__ import annotations

import discopt._relax.spatial_producer as sp
import discopt._relax.uniform_relax as ur
import discopt.modeling as dm
import numpy as np
import pytest
import scipy.optimize as sopt
import scipy.sparse as sps

FLAG = "DISCOPT_KERNEL_TRILINEAR"

# max x*y*z s.t. x + 2y + z <= 4 (AM-GM: x = z = 4/3, y = 2/3).
TRI_OPT = -32.0 / 27.0


def _tri():
    m = dm.Model("trilinear_small")
    x = m.continuous("x", lb=0, ub=3)
    y = m.continuous("y", lb=0.25, ub=2)
    z = m.continuous("z", lb=0, ub=3)
    m.subject_to(x + 2 * y + z <= 4)
    m.minimize(-x * y * z)
    return m


def test_flag_admits_and_opts_out(monkeypatch):
    m = _tri()
    rel = ur.build_uniform_relaxation(m)
    assert list(rel.trilinear_map) == [(0, 1, 2)]
    monkeypatch.delenv(FLAG, raising=False)
    assert sp._trilinear_enabled() is True  # graduated: default ON
    monkeypatch.setenv(FLAG, "0")
    assert sp._trilinear_enabled() is False
    assert sp.build_spatial_kernel_spec(m) is None
    monkeypatch.setenv(FLAG, "1")
    assert sp._trilinear_enabled() is True
    spec = sp.build_spatial_kernel_spec(m)
    assert spec is not None
    # The trilinear output and the intermediate x*y are both BlfTerm outputs.
    w = rel.trilinear_map[(0, 1, 2)]
    assert w in set(spec["blf_w"].tolist())
    assert len(spec["blf_w"]) == 2


def test_trilinear_output_outside_a_blf_term_declines(monkeypatch):
    """A trilinear term whose output is not a claimed ``BlfTerm`` output is a lowering
    the kernel does not reproduce: decline."""
    monkeypatch.setenv(FLAG, "1")
    orig = ur.build_uniform_relaxation

    def fake(*a, **k):
        rel = orig(*a, **k)
        rel.trilinear_map[(0, 1, 2)] = 0  # an original column: no BlfTerm writes it
        return rel

    monkeypatch.setattr(ur, "build_uniform_relaxation", fake)
    assert sp.build_spatial_kernel_spec(_tri()) is None


def test_kernel_root_lp_is_the_cold_build_lp(monkeypatch):
    """Root LP of the kernel (propagation and OBBT off) = the cold build's LP."""
    from discopt import _rust
    from discopt.solver_tuning import current

    monkeypatch.setenv(FLAG, "1")
    m = _tri()
    spec = sp.build_spatial_kernel_spec(m)
    assert spec is not None
    for k in [k for k in spec if k.startswith("meta_")]:
        spec.pop(k)
    res = _rust.solve_spatial_tree_py(
        **spec, max_nodes=1, run_propagation=False, run_obbt=False, time_limit_s=30.0
    )
    rel = ur.build_uniform_relaxation(
        m,
        rlt_lineq=bool(current().rlt_lineq),
        rlt_ineq=bool(current().rlt_ineq),
        skip_separable_floor=True,
        skip_convex_lift=True,
    )
    lp = rel.model
    bnds = np.asarray(lp._bounds, dtype=float)
    r = sopt.linprog(
        np.asarray(lp._c, dtype=float).ravel(),
        A_ub=sps.csr_matrix(lp._A_ub),
        b_ub=np.asarray(lp._b_ub, dtype=float).ravel(),
        bounds=list(zip(bnds[:, 0], bnds[:, 1])),
        method="highs",
    )
    assert r.status == 0
    assert rel.obj_offset == 0.0
    # The root relaxation is not tight (the test would be vacuous at the optimum).
    assert r.fun < TRI_OPT - 0.1
    assert res["root_bound"] == pytest.approx(r.fun, abs=1e-7)


def test_kernel_certifies_the_small_model(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    res = sp.solve_with_native_kernel(_tri(), max_nodes=20000, time_limit_s=60.0)
    assert res is not None and res["status"] == "optimal"
    assert res["incumbent"] == pytest.approx(TRI_OPT, abs=1e-5)
    assert res["bound"] <= TRI_OPT + 1e-6
    assert res["bound"] == pytest.approx(TRI_OPT, abs=1e-4)


def test_solve_routes_to_the_kernel_and_agrees(monkeypatch):
    """End to end: the Python tree (flag off) and the kernel (flag on) certify the
    same optimum."""
    out = {}
    for arm in ("0", "1"):
        monkeypatch.setenv(FLAG, arm)
        r = _tri().solve(time_limit=60)
        assert r.status == "optimal", (arm, r.status)
        assert r.objective == pytest.approx(TRI_OPT, abs=1e-5)
        out[arm] = r
    assert not out["0"].algorithm_route.startswith("native-spatial")
    assert out["1"].algorithm_route.startswith("native-spatial")
