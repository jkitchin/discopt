"""The LP dive's Rust-simplex engine (#2676).

``lp_dive`` found the gastrans582 points only with ``highspy`` installed: it declined
outright without it. ``DISCOPT_LP_DIVE_ENGINE=rust`` now solves its node, OBBT and
refutation LPs on discopt's own simplex. It is an opt-in, not the default (measured;
see ``discopt._lp_dive.lp_engine``), so the default still declines without ``highspy``.

The Rust engine's LPs must be the LPs the HiGHS engine solves: same optimum on the same
box (node LP, both relaxation builds), same OBBT bounds. The point the dive returns is
verified on the declared model either way.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import scipy.sparse as sp
from discopt import Model
from discopt import _lp_dive as LD


def _model() -> Model:
    """``x * x == y`` with ``y`` integer in ``[3, 10]``, ``x <= 2.5``, a binary ``z``
    (the ``test_2491_lp_dive`` model): feasible integers 3..6."""
    m = Model("lp_dive_small")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    z = m.binary("z")
    m.subject_to(x * x == y)
    m.subject_to(x + z <= 3.0)
    m.minimize((x - 2.2) ** 2 + z)
    return m


_NO_HIGHS = r"""
import sys
class _NoHighs:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "highspy":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None
sys.meta_path.insert(0, _NoHighs())
import json
from discopt import Model, heuristics
m = Model("lp_dive_small")
x = m.continuous("x", lb=0.0, ub=2.5)
y = m.integer("y", lb=3, ub=10)
z = m.binary("z")
m.subject_to(x * x == y)
m.subject_to(x + z <= 3.0)
m.minimize((x - 2.2) ** 2 + z)
r = heuristics.lp_dive(m, time_limit=30.0, threads=2)
print("RESULT " + json.dumps({"status": r.status, "reason": r.reason,
                              "engine": r.stats.get("lp_engine"),
                              "x": None if r.x_flat is None else list(map(float, r.x_flat))}))
"""


def _run_without_highs(engine: str | None) -> dict:
    env = dict(os.environ)
    env.pop("DISCOPT_LP_DIVE_ENGINE", None)
    if engine is not None:
        env["DISCOPT_LP_DIVE_ENGINE"] = engine
    p = subprocess.run(
        [sys.executable, "-c", _NO_HIGHS],
        capture_output=True,
        text=True,
        cwd="/",
        env=env,
        timeout=240,
    )
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and len(lines) == 1, p.stderr[-3000:]
    return json.loads(lines[0][len("RESULT ") :])


@pytest.mark.smoke
def test_rust_engine_runs_the_dive_without_highspy():
    """Before #2676 the dive declined here ("highspy is not installed")."""
    res = _run_without_highs("rust")
    assert res["status"] == "found", res
    assert res["engine"] == "rust", res
    xv, yv, zv = res["x"]
    assert abs(xv * xv - yv) <= 1e-6 and 3 <= round(yv) <= 6 and xv + zv <= 3.0 + 1e-9


@pytest.mark.smoke
def test_default_still_declines_without_highspy_and_names_the_opt_in():
    res = _run_without_highs(None)
    assert res["status"] == "declined", res
    assert "DISCOPT_LP_DIVE_ENGINE=rust" in (res["reason"] or ""), res


def test_engine_selector(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_DIVE_ENGINE", raising=False)
    assert LD.lp_engine() == "highs"
    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", " Rust ")
    assert LD.lp_engine() == "rust" and LD.lp_engine_arg() == LD.RUST
    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", "glpk")
    with pytest.raises(ValueError, match="DISCOPT_LP_DIVE_ENGINE"):
        LD.lp_engine()


def test_rust_lp_states_ranged_lower_only_and_empty_rows():
    """``row_lo <= A x <= row_hi`` with a ranged row, a ``>=``-only row and box
    bounds: the optimum of ``min -x0 - x1`` and of ``min x0 + x1``."""
    A = sp.csc_matrix(np.array([[1.0, 1.0], [1.0, -1.0]]))
    lp = LD._RustLp(A, [1.0, -np.inf], [3.0, 0.5], [-1.0, -1.0], [0.0, 0.0], [5.0, 5.0])
    st, x, obj, basis = lp.solve(None, 10.0)
    assert st == "optimal" and abs(obj + 3.0) <= 1e-9 and abs(x.sum() - 3.0) <= 1e-9
    assert basis is not None and basis[1].size == 2
    st, x, obj, _ = lp.solve(basis, 10.0, c=np.array([1.0, 1.0]))
    assert st == "optimal" and abs(obj - 1.0) <= 1e-9  # the ranged row's lower side
    lo_only = LD._RustLp(A, [2.0, -np.inf], [np.inf, np.inf], [1.0, 1.0], [0.0, 0.0], [5, 5])
    st, _, obj, _ = lo_only.solve(None, 10.0)
    assert st == "optimal" and abs(obj - 2.0) <= 1e-9
    empty = LD._RustLp(A, [3.0, -np.inf], [1.0, 0.5], [0.0, 0.0], [0.0, 0.0], [5.0, 5.0])
    assert empty.solve(None, 10.0)[0] == "infeasible"
    infeasible = LD._RustLp(A, [11.0, -np.inf], [12.0, 0.5], [0.0, 0.0], [0.0, 0.0], [5, 5])
    assert infeasible.solve(None, 10.0)[0] == "infeasible"


def _engines(m: Model, kernel: bool):
    hs = pytest.importorskip("highspy")
    from discopt._repr_cache import readonly_model_repr
    from discopt.heuristics import _box

    lb, ub = (np.asarray(v, float) for v in _box(m))
    fl, fu = readonly_model_repr(m).propagate_box(lb, ub, 10_000)
    fl, fu = np.asarray(fl, float), np.asarray(fu, float)
    if kernel:
        out = []
        for arg in (hs, LD.RUST):
            e = LD.make_node_lp(m, arg, fl, fu, {})
            assert type(e) is LD._KernelNodeLP
            out.append(e)
        return out, fl, fu
    return [LD._NodeLP(m, hs), LD._NodeLP(m, LD.RUST)], fl, fu


@pytest.mark.requires_highs
@pytest.mark.parametrize("kernel", [True, False], ids=["kernel", "python"])
def test_rust_node_lp_reaches_the_highs_optimum_on_the_same_box(kernel):
    m = _model()
    (h_eng, r_eng), fl, fu = _engines(m, kernel)
    assert h_eng.lp_engine == "highs" and r_eng.lp_engine == "rust" and r_eng.highspy is None
    if kernel:
        lo, hi = h_eng.propagate(h_eng.lo0.copy(), h_eng.hi0.copy(), None)
    else:
        lo, hi = fl, fu
    compared = 0
    for cut in (None, 2.0, 1.9):
        blo, bhi = lo.copy(), hi.copy()
        if cut is not None:
            bhi[0] = cut  # a sub-box: the envelopes are regenerated
        lp, ncol = h_eng.lp(blo, bhi)
        cost = np.asarray(lp.col_cost_, dtype=float)
        sh, xh, _ = h_eng.solve(blo, bhi, None, time.perf_counter() + 30)
        sr, xr, br = r_eng.solve(blo, bhi, None, time.perf_counter() + 30)
        assert sh == sr == "optimal"
        n = xh.size
        assert abs(cost[:n] @ xh - cost[:n] @ xr) <= 1e-7 * (1 + abs(cost[:n] @ xh))
        # Warm from its own basis: the same optimum again.
        sr2, xr2, _ = r_eng.solve(blo, bhi, br, time.perf_counter() + 30)
        assert sr2 == "optimal" and abs(cost[:n] @ xr2 - cost[:n] @ xr) <= 1e-9
        compared += 1
    assert compared == 3
    # A box the LP refutes is infeasible on both engines.
    blo, bhi = lo.copy(), hi.copy()
    blo[0] = bhi[0] = 0.5  # x = 0.5 gives x*x = 0.25 < 3 <= y
    if kernel:
        assert h_eng.solve(blo, bhi, None, time.perf_counter() + 30)[0] == "infeasible"
        assert r_eng.solve(blo, bhi, None, time.perf_counter() + 30)[0] == "infeasible"


@pytest.mark.requires_highs
def test_rust_obbt_round_gives_the_highs_bounds():
    m = _model()
    (h_eng, r_eng), _, _ = _engines(m, kernel=True)
    lo, hi = h_eng.propagate(h_eng.lo0.copy(), h_eng.hi0.copy(), None)
    n0 = sum(int(np.size(v.lb)) for v in m._variables)
    cols = np.arange(n0)
    cols = cols[hi[:n0] - lo[:n0] > 1e-6]
    out = []
    for eng in (h_eng, r_eng):
        st: dict = {}
        nl, nu = LD.obbt_round(eng, lo, hi, cols, time.perf_counter() + 30, 2, st)
        assert st["obbt_lps"] >= 1 and st["obbt_unsolved"] == 0
        out.append((nl, nu))
    pad = 4 * LD._OBBT_MARGIN * (1 + np.abs(lo) + np.abs(hi))
    assert np.all(np.abs(out[0][0] - out[1][0]) <= pad)
    assert np.all(np.abs(out[0][1] - out[1][1]) <= pad)
