"""#2431: the native kernel's root probe and capped trial share ONE slice of the budget.

On an integer model with no verified seed, the #2421 route gave the seed half of what
was left and then the capped trial half of what was left after the seed, so the Python
tree the trial hands off to got about a quarter of the budget (hand-off at a median
25.3 s of 30 on 49 MINLPLib instances). The root probe and the trial now share one
half, fixed when the route starts; the seed keeps its own cap, and a seed that
outlasts the slice leaves no trial to run.

The seed also ran past its own cap: each ``subnlp`` candidate's node-FBBT refutation
was bounded only by the solve's deadline, not by ``subnlp``'s ``time_budget``
(autocorr_bern35-18: 2228 LP range solves, 13 s, and the seed ran 16.6 s against a
12 s cap). The seed now asks ``subnlp`` to bound that pass too (``bound_refutation``);
every other caller keeps the solve's deadline.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

# The six unit tests are smoke. The two solve tests sleep 4-4.5 s each, so they run
# in the fast lane only.


def _ex1221():
    from discopt.modeling.core import from_nl

    return from_nl(str(Path(__file__).parent / "data" / "minlplib_nl" / "ex1221.nl"))


def _route_kernel_without_seed(monkeypatch, seed_s):
    """Seed stub that spends ``seed_s`` and finds nothing; a kernel wrapper that
    records the trial's grant and strips the trial's incumbent so the Python tree
    takes over."""
    import discopt.solver as S
    from discopt import _rust

    seen: dict = {"grants": []}

    def seed(*a, **k):
        t0 = time.perf_counter()
        time.sleep(seed_s)
        seen["seed_start"], seen["seed_end"] = t0, time.perf_counter()
        return None, None

    orig = _rust.solve_spatial_tree_py

    def kernel(**kw):
        if kw.get("max_nodes", 0) > 1:
            seen["grants"].append((time.perf_counter(), float(kw["time_limit_s"])))
            res = orig(**kw)
            res.update(status="time_limit", incumbent=None, incumbent_x=[])
            return res
        return orig(**kw)

    monkeypatch.setattr(S, "_native_kernel_seed", seed)
    # The probe hook would supply the seed the stub withholds; this is the no-seed path.
    monkeypatch.setenv("DISCOPT_KERNEL_PROBE_HOOK", "0")
    # So would the early primal pass (#2471), which seeds the kernel before setup.
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "0")  # #2469's phase seeds the kernel too
    monkeypatch.setattr(_rust, "solve_spatial_tree_py", kernel)
    return seen


def test_seed_and_trial_share_one_half_of_the_budget(monkeypatch):
    """A seed that takes 4 s of a 20 s budget leaves the trial what is left of ONE
    half, not half of what is left after it (the parent commit granted ~7.5 s, so
    seed plus trial took ~11.5 s of a 10 s half)."""
    import discopt.solver as S

    budget = 20.0
    seen = _route_kernel_without_seed(monkeypatch, seed_s=4.0)
    before = dict(S.KERNEL_SEED_GATE_STATS)
    r = _ex1221().solve(time_limit=budget)
    assert len(seen["grants"]) == 1, seen["grants"]
    _, grant = seen["grants"][0]
    seed_s = seen["seed_end"] - seen["seed_start"]
    assert seed_s >= 3.9  # the stub really spent the seed time
    # Seed and trial together fit in one half of the budget.
    assert seed_s + grant <= S._KERNEL_SEED_BUDGET_FRAC * budget + 0.05, (seed_s, grant)
    assert S.KERNEL_SEED_GATE_STATS["declined"] == before.get("declined", 0) + 1
    assert not r.algorithm_route.startswith("native-spatial")
    assert r.status == "optimal"
    assert r.objective == pytest.approx(7.66718007, rel=1e-6)


def test_seed_that_spends_the_slice_skips_the_trial(monkeypatch):
    """A seed that outlasts the shared slice (here 4.5 s of an 8 s budget, whose
    half is at most 4 s) runs no kernel trial at all: the Python tree gets the rest
    of the budget. The parent commit still granted a trial (~1.7 s)."""
    import discopt.solver as S

    seen = _route_kernel_without_seed(monkeypatch, seed_s=4.5)
    before = dict(S.KERNEL_SEED_GATE_STATS)
    r = _ex1221().solve(time_limit=8.0)
    assert seen["seed_end"] - seen["seed_start"] >= 4.4
    assert seen["grants"] == []
    assert S.KERNEL_SEED_GATE_STATS["trial_skipped"] == before.get("trial_skipped", 0) + 1
    assert S.KERNEL_SEED_GATE_STATS["declined"] == before.get("declined", 0) + 1
    assert r.status == "optimal"
    assert r.objective == pytest.approx(7.66718007, rel=1e-6)


@pytest.mark.smoke
def test_subnlp_budget_bounds_its_fbbt_refutation_on_request(monkeypatch):
    """With ``bound_refutation`` (the kernel seed's calls), ``subnlp``'s
    ``time_budget`` reaches the node-FBBT pass as a deadline; without it the pass
    keeps the solve's deadline, as before."""
    import discopt.solver as S
    from discopt._relax.primal_heuristics import subnlp

    calls: list = []
    orig = S._tighten_node_bounds_with_status

    def spy(*a, **k):
        calls.append(k.get("deadline"))
        return orig(*a, **k)

    monkeypatch.setattr(S, "_tighten_node_bounds_with_status", spy)
    m = _ex1221()
    n = sum(int(v.size) for v in m._variables)
    subnlp(m, np.full(n, 0.5), time_budget=2.0)
    assert calls == [None], "the default call must keep the solve's deadline"
    t0 = time.perf_counter()
    subnlp(m, np.full(n, 0.5), time_budget=2.0, bound_refutation=True)
    assert len(calls) == 2, "subnlp ran no FBBT refutation; the test proves nothing"
    assert calls[1] is not None
    assert t0 < calls[1] <= t0 + 2.0 + 0.5


@pytest.mark.smoke
def test_nonlinear_pass_takes_the_earlier_deadline(monkeypatch):
    """The node pass uses the earlier of the solve's deadline and the caller's."""
    import discopt._relax.nonlinear_bound_tightening as NBT
    import discopt.solver as S

    got: list = []

    def fake(model, lb, ub, deadline=None):
        got.append(deadline)
        return lb, ub, NBT.NonlinearBoundTighteningStats(0, ())

    monkeypatch.setattr(NBT, "tighten_nonlinear_bounds", fake)
    m = _ex1221()
    lb = np.zeros(5)
    ub = np.ones(5)
    m._solve_deadline = 100.0
    S._apply_nonlinear_tightening_with_status(m, lb, ub, 50.0)
    S._apply_nonlinear_tightening_with_status(m, lb, ub, 150.0)
    S._apply_nonlinear_tightening_with_status(m, lb, ub)
    m._solve_deadline = None
    S._apply_nonlinear_tightening_with_status(m, lb, ub, 50.0)
    assert got == [50.0, 100.0, 100.0, 50.0]


def _rows_model(with_rows: bool):
    import discopt.modeling as dm

    m = dm.Model("rows")
    x = m.continuous("x", lb=-2.0, ub=5.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    z = m.continuous("z", lb=-1e30, ub=3.0)
    m.minimize(x * y + z)
    m.subject_to(x * y <= 6.0)  # nonlinear: never a row
    if with_rows:
        m.subject_to(x + y <= 3.0)
        m.subject_to(x - z == 1.0)
    return m


@pytest.mark.smoke
def test_linear_rows_range_runs_on_the_rust_simplex(monkeypatch):
    """``poles._LinearRows`` solves its LPs on discopt's Rust simplex, not on
    ``scipy.optimize.linprog`` (6.9 ms vs 1.5 ms per LP on the native seed's), and
    both ``range`` and the weak-duality ``safe_range`` agree with scipy's answer."""
    import scipy.optimize as so
    from discopt._relax.poles import _LinearRows

    rows = _LinearRows(_rows_model(with_rows=True))
    assert rows.has_rows
    cases = [({0: 1.0}, 0.0), ({0: 1.0, 1: -2.0}, 0.5), ({2: 1.0}, 0.0), ({0: 1.0, 2: 1.0}, -1.0)]
    ref = []
    for terms, const in cases:  # scipy's answer, before it is forbidden
        c = np.zeros(rows.n)
        for i, a in terms.items():
            c[i] = a
        bnds = [
            (None if lo <= -1e20 else lo, None if hi >= 1e20 else hi)
            for lo, hi in zip(rows.lb, rows.ub)
        ]
        ends = []
        for sgn in (1.0, -1.0):
            r = so.linprog(
                sgn * c,
                A_ub=rows.A_ub,
                b_ub=rows.b_ub,
                A_eq=rows.A_eq,
                b_eq=rows.b_eq,
                bounds=bnds,
                method="highs",
            )
            ends.append(sgn * r.fun + const if r.status == 0 else -sgn * np.inf)
        ref.append(tuple(ends))

    def forbidden(*a, **k):
        raise AssertionError("scipy linprog called")

    monkeypatch.setattr(so, "linprog", forbidden)
    n_cmp = 0
    for (terms, const), (lo_ref, hi_ref) in zip(cases, ref):
        lo, hi = rows.range(terms, const)
        slo, shi = rows.safe_range(terms, const)
        for got, want in ((lo, lo_ref), (hi, hi_ref)):
            if np.isfinite(want):
                assert got == pytest.approx(want, abs=1e-8)
            else:
                assert got == want
            n_cmp += 1
        # the proved range encloses the LP's, within its stated outward margin
        assert slo <= lo + 1e-12 and shi >= hi - 1e-12
        assert slo == pytest.approx(lo, abs=1e-6) or not np.isfinite(lo)
        assert shi == pytest.approx(hi, abs=1e-6) or not np.isfinite(hi)
    assert n_cmp == 8


@pytest.mark.smoke
def test_linear_rows_without_rows_solves_no_lp(monkeypatch):
    """With no linear rows the LP is the box: ``range`` and ``safe_range`` return its
    interval without solving one (the native seed's 2228 row-less LPs, #2431)."""
    from discopt._relax.poles import _LinearRows

    rows = _LinearRows(_rows_model(with_rows=False))
    assert not rows.has_rows

    def forbidden(*a, **k):
        raise AssertionError("an LP was solved")

    monkeypatch.setattr(rows, "_lp", forbidden)
    assert rows.range({0: 1.0, 1: -2.0}, 0.5) == (-2.0 - 8.0 + 0.5, 5.0 + 0.5)
    assert rows.range({2: 1.0}, 0.0) == (-np.inf, 3.0)
    slo, shi = rows.safe_range({0: 1.0, 1: -2.0}, 0.5)
    assert -9.5 - 1e-6 < slo <= -9.5 and 5.5 <= shi < 5.5 + 1e-6
    assert rows.safe_range({2: -1.0}, 0.0) == (-3.0 - 1e-9 * 4.0, np.inf)


@pytest.mark.smoke
@pytest.mark.parametrize("with_rows", [True, False])
def test_linear_rows_unrepresentable_box_is_no_claim(monkeypatch, with_rows):
    """A column bound past the LP layer's 1e20 sentinel (wallfix's node boxes reach
    lower bounds of 2e20-1.5e54) is no claim, as it was when scipy's HiGHS read the
    column as empty, and no LP is solved: the Rust simplex exits ``ERROR`` there at
    18 ms a call, which halved wallfix's node rate."""
    from discopt._relax.poles import _LinearRows

    rows = _LinearRows(_rows_model(with_rows=with_rows))

    def forbidden(*a, **k):
        raise AssertionError("an LP was solved")

    monkeypatch.setattr(rows, "_lp", forbidden)
    rows.lb = rows.lb.copy()
    rows.lb[0] = 2.0e20
    assert rows.range({1: 1.0}, 0.0) == (-np.inf, np.inf)
    assert rows.safe_range({1: 1.0}, 0.0) == (-np.inf, np.inf)
    rows.lb[0], rows.ub[0] = -5.0, -3.0e20
    assert rows.range({1: 1.0}, 0.0) == (-np.inf, np.inf)
    assert rows.safe_range({1: 1.0}, 0.0) == (-np.inf, np.inf)
