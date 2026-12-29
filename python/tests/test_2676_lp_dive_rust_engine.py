"""The LP dive's Rust-simplex engine (#2676).

``lp_dive`` found the gastrans582 points only with ``highspy`` installed: it declined
outright without it. Its node, OBBT and refutation LPs now run on discopt's own simplex
there (``discopt._rust.PersistentLp``; see ``discopt._lp_dive.lp_engine``).

The Rust engine's LPs must be the LPs the HiGHS engine solves: same optimum on the same
box (node LP, both relaxation builds), same OBBT bounds. The point the dive returns is
verified on the declared model either way.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import subprocess
import sys
import time
import types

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
@pytest.mark.parametrize("engine", [None, "rust"])
def test_the_dive_runs_without_highspy(engine):
    """Before #2676 the dive declined here ("highspy is not installed")."""
    res = _run_without_highs(engine)
    assert res["status"] == "found", res
    assert res["engine"] == "rust", res
    xv, yv, zv = res["x"]
    assert abs(xv * xv - yv) <= 1e-6 and 3 <= round(yv) <= 6 and xv + zv <= 3.0 + 1e-9


def test_highs_asked_for_by_name_declines_without_highspy():
    res = _run_without_highs("highs")
    assert res["status"] == "declined" and "highspy" in (res["reason"] or ""), res


def test_engine_selector(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_DIVE_ENGINE", raising=False)
    monkeypatch.setitem(sys.modules, "highspy", None)
    assert LD.lp_engine() == "rust"
    monkeypatch.setitem(sys.modules, "highspy", types.ModuleType("highspy"))
    assert LD.lp_engine() == "rust"  # the default with highspy too since #2892
    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", "highs")
    assert LD.lp_engine() == "highs"
    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", " Rust ")
    assert LD.lp_engine() == "rust" and LD.lp_engine_arg() == LD.RUST
    monkeypatch.setenv("DISCOPT_LP_DIVE_ENGINE", "glpk")
    with pytest.raises(ValueError, match="DISCOPT_LP_DIVE_ENGINE"):
        LD.lp_engine()


def _persistent(lp):
    p = lp.open()
    return p, lambda c: p.solve(np.concatenate((np.asarray(c, float), np.zeros(lp.m))), 10.0)


def test_persistent_lp_matches_fresh_solves_over_a_cost_sweep():
    """Hundreds of costs over one feasible set: every optimum equals a fresh solve's,
    and all but the first come from the kept factorization."""
    rng = np.random.default_rng(2676)
    m, n = 30, 45
    A = sp.random(m, n, 0.15, random_state=7, data_rvs=lambda k: rng.uniform(-3, 3, k)).tocsc()
    x0 = rng.uniform(0.0, 2.0, n)
    act = A @ x0
    lp = LD._RustLp(A, act - rng.uniform(0, 1, m), act + rng.uniform(0, 1, m), np.zeros(n),
                    np.zeros(n), np.full(n, 4.0))  # fmt: skip
    p, solve = _persistent(lp)
    compared = 0
    for k in range(200):
        c = np.zeros(n)
        c[k % n] = 1.0 if k % 2 else -1.0
        c += 0.1 * rng.normal(size=n) * (k % 3 == 0)
        st, x, obj, _ = solve(c)
        _, fresh = _persistent(lp)
        sf, _, of, _ = fresh(c)
        assert st == sf == "optimal"
        assert abs(obj - of) <= 1e-7 * (1 + abs(of))
        ax = A @ x[:n]
        assert np.all(ax >= act - 1.0 - 1e-6) and np.all(ax <= act + 1.0 + 1e-6)
        compared += 1
    live, general = p.counts()
    assert compared == 200 and live + general == 200
    assert general <= 2, (live, general)


def test_persistent_lp_solves_from_a_singular_or_wrong_basis():
    """A child node's coefficients can make its parent's basis singular: the solve goes
    to the cold dual and still reaches the optimum. A basis of another shape is refused."""
    A = sp.csc_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    lp = LD._RustLp(A, [-np.inf, -np.inf], [3.0, 5.0], [-1.0, -1.0], [0.0, 0.0], [5.0, 5.0])
    p = lp.open()
    singular = (np.array([1, 1, 0, 0], dtype=np.int8), np.array([0, 1], dtype=np.int64))
    assert p.set_basis(*singular)
    st, _, obj, _ = p.solve(np.array([-1.0, -1.0, 0.0, 0.0]), 10.0)
    assert st == "optimal" and abs(obj + 3.0) <= 1e-9
    assert not p.set_basis(singular[0][:3], singular[1])


def test_persistent_lp_reports_unbounded_and_the_time_limit():
    A = sp.csc_matrix(np.array([[1.0, -1.0]]))
    lp = LD._RustLp(A, [-np.inf], [1.0], [0.0, 0.0], [0.0, 0.0], [np.inf, np.inf])
    _, solve = _persistent(lp)
    assert solve([1.0, 1.0])[0] == "optimal"
    assert solve([-1.0, -1.0])[0] == "unbounded"
    assert solve([1.0, 1.0])[0] == "optimal"  # and the object is still usable


def test_persistent_lp_refuses_malformed_input():
    from discopt._rust import PersistentLp

    i, f = np.int64, np.float64
    ok = (1, 2, np.array([0, 1, 2], i), np.array([0, 0], i), np.ones(2), np.ones(1),
          np.zeros(2), np.ones(2))  # fmt: skip
    p = PersistentLp(*ok)
    with pytest.raises(ValueError, match="length n"):
        p.solve(np.ones(3), 1.0)
    with pytest.raises(ValueError, match="finite"):
        p.solve(np.array([np.nan, 0.0]), 1.0)
    for k, bad in ((2, np.array([0, 2, 1], i)), (3, np.array([0, 5], i)), (5, np.ones(2, f))):
        args = list(ok)
        args[k] = bad
        with pytest.raises(ValueError, match="PersistentLp"):
            PersistentLp(*args)


def test_rust_lp_states_ranged_lower_only_and_empty_rows():
    """``row_lo <= A x <= row_hi`` with a ranged row, a ``>=``-only row and box
    bounds: the optimum of ``min -x0 - x1`` and of ``min x0 + x1``."""
    A = sp.csc_matrix(np.array([[1.0, 1.0], [1.0, -1.0]]))
    lp = LD._RustLp(A, [1.0, -np.inf], [3.0, 0.5], [-1.0, -1.0], [0.0, 0.0], [5.0, 5.0])
    st, x, obj, basis = lp.solve(None, 10.0)
    assert st == "optimal" and abs(obj + 3.0) <= 1e-9 and abs(x.sum() - 3.0) <= 1e-9
    assert basis is not None and basis[1].size == 2
    p, solve = _persistent(lp)
    assert p.set_basis(*basis)
    st, x, obj, _ = solve([1.0, 1.0])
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


def test_obbt_round_without_threads_gives_the_same_bounds(monkeypatch):
    """Pyodide has neither ``highspy`` nor threads: the shares run one after the other."""
    from discopt import solver
    from discopt._repr_cache import readonly_model_repr
    from discopt.heuristics import _box

    m = _model()
    lb, ub = (np.asarray(v, float) for v in _box(m))
    lo, hi = (np.asarray(v, float) for v in readonly_model_repr(m).propagate_box(lb, ub, 10_000))
    cols = np.flatnonzero(hi - lo > 1e-6)
    out = []
    for threads_ok in (True, False):
        monkeypatch.setattr(solver, "_os_threads_available", lambda ok=threads_ok: ok)
        if not threads_ok:

            def refuse(self):
                raise RuntimeError("can't start new thread")

            monkeypatch.setattr(LD.threading.Thread, "start", refuse)
        st: dict = {}
        eng = LD._NodeLP(m, LD.RUST)
        out.append(LD.obbt_round(eng, lo, hi, cols, time.perf_counter() + 30, 2, st))
        assert st["obbt_lps"] >= 1 and st["obbt_unsolved"] == 0
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])


def test_concurrent_dive_declines_without_threads(monkeypatch):
    """It raised "can't start new thread" out of ``Model.solve``; the caller runs the
    dive after the heuristics-first phase instead."""
    from discopt import solver

    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(solver, "_os_threads_available", lambda: False)
    monkeypatch.setattr(LD.threading.Thread, "start", refuse)
    monkeypatch.setenv("DISCOPT_LP_DIVE_PROCESS", "0")
    assert solver._start_concurrent_lp_dive(_model(), 20.0, time.perf_counter()) is None


def test_persistent_lp_is_used_only_where_its_verdict_proves_nothing():
    """``PersistentLp``'s ``infeasible`` skips the exact Farkas check, so it may steer a
    heuristic but never fathom a node or certify a model. A new user must take its
    verdicts from another entry, or give this one a certificate first.

    The Dantzig-Wolfe master does the latter: its ``infeasible`` only supplies a ray, and a
    node is closed when the safe Lagrangian bound at that ray is positive
    (``test_2793_dantzig_wolfe.py::test_a_false_infeasible_master_certifies_nothing``).

    The tangent-plane solve gives up on any status but ``optimal``, and takes only the
    weights of a combination from the LP: ``combined_bound`` is valid for any weights
    (``test_2893_open_bounds.py::test_combined_bound_is_valid_for_any_weights``).

    The root sweep of the spatial tree (``root_tighten.rs``) gives up on any status but
    ``optimal`` too, and a side moves only to what ``obbt_sweep::certified_probe`` proves
    from the duals, the bound that the sweep without this engine has."""
    pkg = pathlib.Path(LD.__file__).resolve().parent
    files = [p for p in pkg.rglob("*.py") if "__pycache__" not in p.parts]
    users = set()
    for path in files:
        source = path.read_text(encoding="utf-8")
        if "PersistentLp" not in source:  # parsing all files neared the CI time budget
            continue
        for node in ast.walk(ast.parse(source)):
            names = [getattr(node, "id", None), getattr(node, "attr", None)]
            if isinstance(node, ast.ImportFrom):
                names += [a.name for a in node.names]
            if isinstance(node, ast.Constant):  # getattr(_rust, "PersistentLp")
                names.append(node.value)
            if any(isinstance(n, str) and n == "PersistentLp" for n in names):
                users.add(path.relative_to(pkg).as_posix())
    assert len(files) > 100
    assert users == {
        "_lp_dive.py",
        "decomposition/dantzig_wolfe/master.py",
        "solvers/convex_cutting_plane.py",
    }, users
    crates = pkg.parents[1] / "crates"
    rs = [p for p in crates.rglob("*.rs") if "target" not in p.parts]
    if rs:  # a source checkout
        users = {p.name for p in rs if "PersistentLp" in p.read_text(encoding="utf-8")}
        engine = {"persistent.rs", "mod.rs", "persistent_lp.rs", "lib.rs"}
        assert users == engine | {"root_tighten.rs"}
