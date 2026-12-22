"""#2494: a lazy master overrules a separator's Accept for a point that breaks a row
already in the relaxation, and tells the caller.

A separator that returns each row once (the OA separator's contract: it returns the
rows it ADDS) accepts a point that breaks only rows it returned before. The Rust
driver holds every such row (``milp_driver.rs``, ``lazy_folded``) and overrules that
Accept. Two holes are pinned here:

* A node-separator row shares the dedup set with the lazy separator. When it came
  first, the lazy separator's copy of the same row was dropped as a duplicate, so the
  row reached the LP but was not held, and the overrule never saw it. Measured on the
  instance below through the binding, 40 seeds: 3 false certificates (seed 1
  certified -378 against a true optimum of -331) with node rows not held, 0 with.
* The ``lazy_constraints`` route recorded every Accept as its incumbent
  (``incumbent_obj``, the repair gate), including the ones the driver overrules.
  It is now told (``overruled_callback``) and forgets them.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sp

N = 16
PAIRS = [(i, k) for i in range(N) for k in range(i + 1, N) if (i * 7 + k * 3) % 5 == 0]
#: The options of the Rust regression test (`lazy_folded_rows_2494`), under which the
#: node separator and the lazy separator interleave.
_HOOK_OPTS = dict(
    cut_rounds=3,
    cut_select=True,
    node_cuts=True,
    max_pool_cuts=500,
    sb_max_cands=8,
    sb_node_budget=1024,
)


def _knap(seed: int):
    """Two random knapsack rows over 16 binaries (the Rust test's `Knap2::random`)."""
    mask = (1 << 64) - 1
    st = (seed * 6364136223846793005 + 1442695040888963407) & mask

    def nxt() -> float:
        nonlocal st
        st = (st * 6364136223846793005 + 1442695040888963407) & mask
        return float((st >> 33) % 89) + 5.0

    w = [nxt() for _ in range(N)]
    a0 = [nxt() for _ in range(N)]
    a1 = [nxt() for _ in range(N)]
    cap = [np.floor(sum(a0) * 0.5) + 0.5, np.floor(sum(a1) * 0.6) + 0.5]
    return np.array(w), np.array([a0, a1]), np.array(cap)


def _brute(w, A, cap) -> float:
    X = np.array(list(itertools.product([0.0, 1.0], repeat=N)))
    ok = (X @ A.T <= cap + 1e-9).all(axis=1)
    for i, k in PAIRS:
        ok &= ~((X[:, i] > 0) & (X[:, k] > 0))
    return float((X[ok] @ (-w)).min())


def _row(i: int, k: int):
    r = np.zeros(N)
    r[i] = r[k] = 1.0
    return r, 1.0


class _Hooks:
    """Hidden pair conflicts: the lazy separator returns each violated pair's row
    once; the node separator returns every violated pair row at a fractional point."""

    def __init__(self) -> None:
        self.returned: set[tuple[int, int]] = set()
        self.overruled: list[np.ndarray] = []

    def lazy(self, x):
        out = []
        for p in PAIRS:
            if x[p[0]] + x[p[1]] > 1.5 and p not in self.returned:
                self.returned.add(p)
                out.append(_row(*p))
        return out

    def node(self, x):
        return [_row(*p) for p in PAIRS if x[p[0]] + x[p[1]] > 1.0 + 1e-6]

    def on_overruled(self, x):
        x = np.asarray(x)
        # Only a point that breaks a row the lazy separator returned can be
        # overruled -- and only such a point can be accepted wrongly.
        assert any(x[i] + x[k] > 1.5 and (i, k) in self.returned for i, k in PAIRS)
        self.overruled.append(x.copy())


def test_binding_holds_node_rows_against_lazy_accepts():
    from discopt._rust import solve_milp_lazy_csc_py

    overruled = 0
    checks = 0
    for seed in range(40):
        w, A, cap = _knap(seed)
        C = sp.csc_matrix(np.hstack([A, np.eye(2)]))
        c = np.concatenate([-w, [0.0, 0.0]])
        lb = np.zeros(N + 2)
        ub = np.concatenate([np.ones(N), [1e20, 1e20]])
        h = _Hooks()
        out = solve_milp_lazy_csc_py(
            c,
            2,
            N + 2,
            C.indptr.astype(np.int64),
            C.indices.astype(np.int64),
            C.data,
            cap,
            lb,
            ub,
            np.arange(N, dtype=np.int64),
            N,
            h.lazy,
            gap_tol=1e-9,
            node_callback=h.node,
            node_hook_rounds=4,
            node_hook_cut_cap=1000,
            lazy_overruled_callback=h.on_overruled,
            **_HOOK_OPTS,
        )
        status, x, obj = out[0], np.asarray(out[1])[:N], out[2]
        assert status == "optimal", f"seed {seed}: {status}"
        assert abs(obj - _brute(w, A, cap)) < 1e-6, f"seed {seed}: {obj}"
        assert all(x[i] + x[k] < 1.5 for i, k in PAIRS), f"seed {seed}: pair broken"
        overruled += len(h.overruled)
        checks += 1
    assert checks == 40
    assert overruled > 0, "no Accept was overruled: the test proves nothing"


def test_lazy_cuts_reports_overrules(monkeypatch):
    import discopt._rust as rust
    from discopt.solvers.milp_simplex import solve_milp_with_lazy_cuts

    real = rust.solve_milp_lazy_csc_py

    def with_hook_opts(*args, **kwargs):
        kwargs.update(_HOOK_OPTS)
        return real(*args, **kwargs)

    monkeypatch.setattr(rust, "solve_milp_lazy_csc_py", with_hook_opts)
    overruled = 0
    for seed in range(20):
        w, A, cap = _knap(seed)
        h = _Hooks()
        r = solve_milp_with_lazy_cuts(
            -w,
            A,
            cap,
            bounds=[(0, 1)] * N,
            integrality=np.ones(N),
            gap_tolerance=1e-9,
            lazy_callback=h.lazy,
            node_callback=h.node,
            node_hook_rounds=4,
            node_hook_cut_cap=1000,
            overruled_callback=h.on_overruled,
        )
        assert r.callback_stats["lazy_overruled"] == len(h.overruled), f"seed {seed}"
        assert abs(r.objective - _brute(w, A, cap)) < 1e-6, f"seed {seed}"
        overruled += len(h.overruled)
    assert overruled > 0, "no Accept was overruled: the test proves nothing"


def test_lazy_constraints_route_forgets_overruled_accepts(monkeypatch):
    """The route's incumbent record must not keep a point the tree overruled."""
    import discopt.modeling as dm
    import discopt.solvers.milp_simplex as ms
    from discopt.callbacks import CutResult
    from discopt.solvers import MILPResult, SolveStatus

    m = dm.Model()
    x = m.binary("x", shape=(2,))
    m.maximize(x[0] + x[1])
    seen_incumbents: list = []
    returned = {"done": False}

    def user_cb(ctx, model):
        seen_incumbents.append(ctx.incumbent_obj)
        xv = ctx.x_relaxation
        if xv[0] + xv[1] > 1.5 and not returned["done"]:
            returned["done"] = True  # returns its row once, like an OA separator
            return [CutResult(terms=[(x[0], 1.0), (x[1], 1.0)], sense="<=", rhs=1.0)]
        return []

    calls = {"overruled": 0}

    def fake(c, A_ub, b_ub, A_eq, b_eq, bounds, integrality, **kw):
        lazy, overruled = kw["lazy_callback"], kw["overruled_callback"]
        both, one = np.array([1.0, 1.0]), np.array([1.0, 0.0])
        assert lazy(both)  # vetoed: the row is returned
        assert not lazy(both)  # accepted: the row was returned before ...
        overruled(both)  # ... so the driver overrules it
        calls["overruled"] += 1
        assert not lazy(one)
        return MILPResult(
            status=SolveStatus.OPTIMAL,
            x=one,
            objective=float(c @ one),
            bound=float(c @ one),
            node_count=1,
            wall_time=0.0,
            callback_stats={},
        )

    monkeypatch.setattr(ms, "solve_milp_with_lazy_cuts", fake)
    res = m.solve(lazy_constraints=user_cb, time_limit=10)
    assert calls["overruled"] == 1
    assert res.solver_stats["milp_lazy/overruled"] == 1.0
    # The third call comes after the overrule: the overruled value 2 is forgotten.
    assert seen_incumbents[:3] == [None, None, None], seen_incumbents
    assert res.objective == pytest.approx(1.0)


#: Seeds on which the real ``lazy_constraints`` route overrules an Accept (measured at
#: the PR head: 21 -> 4 overrules, 35 -> 5; 0 on the other 38 of seeds 0..39). With the
#: route's restore disabled, seed 35 shows ``incumbent_obj`` -324 against the true -297
#: and fails. Seed 21's overruled points never beat the incumbent, and since #2669 such
#: points are no longer separated (0 overrules), so it was replaced by 157: re-measured
#: over seeds 0..199, 18 overrule (35 -> 5, 157 -> 4), and with the restore disabled
#: 35, 53, 157, 175 and 186 all fail. Re-measured 2026-12-21 (#2674) after the
#: feasibility jump's objective sign was fixed: its earlier incumbent leaves 35 and 157
#: with 0 overrules. Over seeds 0..199, 9 overrule, and with the restore disabled
#: (``overruled_callback`` replaced by a no-op) 18, 32, 34 and 134 fail; 18 -> 2 and
#: 32 -> 2 overrules. 18 and 32 were identical over 3 repetitions both with and without
#: ``DISCOPT_MILP_ROOT_SEPA_CAP``, which moves 96 and 184.
_ROUTE_SEEDS = (18, 32)


@pytest.mark.parametrize("seed", _ROUTE_SEEDS)
def test_lazy_constraints_route_end_to_end(seed):
    """A real ``Model.solve(lazy_constraints=...)`` with a callback that returns each
    row once: every overruled Accept is forgotten, so the incumbent the callback is
    shown never beats the true optimum, and the solve certifies the true optimum."""
    import discopt.modeling as dm
    from discopt.callbacks import CutResult

    w, A, cap = _knap(seed)
    want = _brute(w, A, cap)
    m = dm.Model()
    x = m.binary("x", shape=(N,))
    m.minimize(-sum(float(w[j]) * x[j] for j in range(N)))
    for r in range(2):
        m.subject_to(sum(float(A[r, j]) * x[j] for j in range(N)) <= float(cap[r]))
    returned: set[tuple[int, int]] = set()
    shown: list[float] = []

    def cb(ctx, model):
        if ctx.incumbent_obj is not None:
            shown.append(float(ctx.incumbent_obj))
        xv = ctx.x_relaxation
        out = []
        for i, k in PAIRS:
            if xv[i] + xv[k] > 1.5 and (i, k) not in returned:
                returned.add((i, k))
                out.append(CutResult(terms=[(x[i], 1.0), (x[k], 1.0)], sense="<=", rhs=1.0))
        return out

    res = m.solve(lazy_constraints=cb, time_limit=60)
    assert res.solver_stats["milp_lazy/overruled"] > 0, "no overrule: the test proves nothing"
    assert res.objective == pytest.approx(want, abs=1e-6)
    assert shown, "the callback never saw an incumbent"
    assert min(shown) >= want - 1e-6, (min(shown), want)
