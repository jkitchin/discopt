"""``compute_iis(total_time_limit=...)``: an overall budget with an anytime result.

The competition this was built for (MIPcc27) kills a run at its limit and
discards its output, and HiGHS's own ``time_limit`` was measured overrunning
7-10x on presolve-free re-solves. So the matrix engine enforces the budget with
a wall-clock interrupt on every HiGHS run and, when the budget runs out, returns
the subsystem it has -- still proven infeasible, ``complete=False`` -- or raises
``TimeoutError`` if nothing could be confirmed. Never an unconfirmed claim.
"""

import time

import discopt.modeling as dm
import numpy as np
import pytest
from _highs_oracle import milp_verdict
from discopt import _iis_backend as _bk
from discopt.infeasibility import compute_iis


@pytest.fixture(autouse=True)
def _pin_highs_engine(monkeypatch):
    """These tests' budgets and probe counts were tuned on the HiGHS IIS engine.
    Since highs-parity P6.4 (2026-11-07) the default engine is the in-house
    one, so these HiGHS-path tests pin ``DISCOPT_IIS_ENGINE=highs`` (a test that sets it still
    overrides)."""
    monkeypatch.setenv("DISCOPT_IIS_ENGINE", "highs")


highspy = pytest.importorskip("highspy")


def _redundant_rows_model(n_red=60):
    m = dm.Model("many")
    x = m.continuous("x", shape=(n_red + 2,), lb=0, ub=10)
    m.subject_to(x[0] >= 5, name="big")
    for k in range(1, n_red + 1):
        m.subject_to(x[k] + x[k + 1] <= 15, name=f"rh{k}")
    m.subject_to(x[0] <= 2, name="small")
    m.minimize(0 * x[0])
    return m


def _two_sided_rows_model(n_red=30):
    """Like ``_redundant_rows_model`` but the noise rows are pairs
    ``-3 <= x_k - x_{k+1} <= 3``: not redundant over the boxes, and no column is
    monotone, so the first structural sweep removes nothing and the filter
    drops the rows (later sweeps then drop the bounds of the columns it
    orphans)."""
    m = dm.Model("pairs")
    x = m.continuous("x", shape=(n_red + 2,), lb=0, ub=10)
    m.subject_to(x[0] >= 5, name="big")
    for k in range(1, n_red + 1):
        m.subject_to(x[k] - x[k + 1] <= 3, name=f"up{k}")
        m.subject_to(x[k] - x[k + 1] >= -3, name=f"dn{k}")
    m.subject_to(x[0] <= 2, name="small")
    m.minimize(0 * x[0])
    return m


def _independently_infeasible(model, iis):
    """Decide the returned subsystem independently: both HiGHS presolve settings must
    say infeasible, and no verified point may exist (``_highs_oracle``, #2332)."""
    from discopt.decomposition._linear import extract_linear

    lin = extract_linear(model)
    keep = {id(c) for c in iis.constraints}
    rows = [r for r, src in enumerate(lin.row_source) if id(model._constraints[src]) in keep]
    n = lin.n
    lb = np.concatenate(
        [np.broadcast_to(np.asarray(v.lb, float), v.shape).ravel() for v in model._variables]
    )
    ub = np.concatenate(
        [np.broadcast_to(np.asarray(v.ub, float), v.shape).ravel() for v in model._variables]
    )
    flat = {}
    off = 0
    for v in model._variables:
        flat[id(v)] = off
        off += v.size
    inf = highspy.kHighsInf
    clb, cub = np.full(n, -inf), np.full(n, inf)
    for v, side, idx in iis.bound_elements:
        j = flat[id(v)] + (int(np.ravel_multi_index(idx, v.shape)) if idx else 0)
        if side == "lower":
            clb[j] = lb[j]
        else:
            cub[j] = ub[j]
    A = lin.A.tocsr()[rows]
    lo = np.array([lin.b[r] if lin.sense[r] in (">=", "==") else -inf for r in rows])
    hi = np.array([lin.b[r] if lin.sense[r] in ("<=", "==") else inf for r in rows])
    return milp_verdict(A, lo, hi, clb, cub, ()) == "infeasible"


@pytest.mark.smoke
@pytest.mark.parametrize("sweep", ["0", "1"])
@pytest.mark.parametrize("confirm", ["each", "final"])
def test_budget_returns_a_confirmed_anytime_subsystem(monkeypatch, confirm, sweep):
    # The structural sweep deletes ``_redundant_rows_model``'s rows with no
    # probe, so the sweep-off arm uses it and the sweep-on arm uses a model the
    # sweep cannot reduce: both exercise the budgeted filter.
    monkeypatch.setenv("DISCOPT_IIS_SWEEP", sweep)
    from discopt import _iis_milp

    real_run = highspy.Highs.run

    def slow_run(self):
        # Inside HiGHS's run, so the engine's own solve timing sees it (its
        # confirmation reserve is sized from those timings).
        time.sleep(0.15)
        return real_run(self)

    monkeypatch.setattr(highspy.Highs, "run", slow_run)
    real_milp_iis = _iis_milp.milp_iis
    monkeypatch.setattr(
        _iis_milp, "milp_iis", lambda m, **kw: real_milp_iis(m, confirm=confirm, **kw)
    )
    m = _redundant_rows_model() if sweep == "0" else _two_sided_rows_model()
    n_rows = len(m._constraints)
    # ~0.15 s per solve: room for the base probe, a checkpoint confirmation,
    # some filtering and the final two-solve confirmation -- but not the ~20+
    # solves the full filter needs.
    budget = 2.5
    t0 = time.perf_counter()
    iis = compute_iis(m, include_integrality=True, total_time_limit=budget)
    elapsed = time.perf_counter() - t0
    assert not iis.complete and not iis.proven_irreducible
    assert elapsed < budget + 2.0, elapsed  # CI-safe slack; overshoot is ~0.3 s locally
    names = {c.name for c in iis.constraints}
    assert {"big", "small"} <= names  # the conflict is never dropped
    assert len(names) < n_rows  # and the filter did make progress
    assert _independently_infeasible(m, iis)


@pytest.mark.smoke
def test_default_path_honours_the_budget(monkeypatch):
    from discopt.modeling.core import Model

    real = Model.solve

    def slow(self, *a, **k):
        time.sleep(0.1)
        return real(self, *a, **k)

    compute_iis(_redundant_rows_model(2))  # warm imports/JIT before timing
    monkeypatch.setattr(Model, "solve", slow)
    m = _redundant_rows_model(40)
    t0 = time.perf_counter()
    iis = compute_iis(m, total_time_limit=1.0)
    # Overshoot is bounded by one probe (the default path has no interrupt);
    # generous slack because CI runs ~3x slower than a dev machine.
    assert time.perf_counter() - t0 < 1.0 + 3.0
    assert not iis.complete and not iis.proven_irreducible
    names = {c.name for c in iis.constraints}
    assert {"big", "small"} <= names and len(names) < 42


@pytest.mark.smoke
def test_no_time_to_prove_infeasibility_raises():
    with pytest.raises(TimeoutError):
        compute_iis(_redundant_rows_model(), include_integrality=True, total_time_limit=1e-4)


def _market_split(m_rows=4, n=36, seed=7):
    """Cornuejols-Dawande market split: LP-feasible, notoriously hard for B&B."""
    rng = np.random.default_rng(seed)
    A = rng.integers(0, 100, size=(m_rows, n))
    rhs = A.sum(axis=1) // 2
    mod = dm.Model("ms")
    x = mod.binary("x", shape=(n,))
    for i in range(m_rows):
        mod.subject_to(sum(float(A[i, j]) * x[j] for j in range(n)) == float(rhs[i]))
    mod.minimize(0 * x[0])
    return mod


@pytest.mark.smoke
def test_wall_guard_stops_highs_when_its_own_limit_is_ignored(monkeypatch):
    """With HiGHS's time_limit disabled only the interrupt callback can stop a run."""
    from discopt import _iis_milp

    # Everything before the first HiGHS run comes out of the same budget, and a slow CI
    # worker spent all of it there: no run was ever started, so none was interrupted. Import
    # and build first, and skip the clause-core pre-check, which this test is not about.
    _iis_milp.milp_iis(_redundant_rows_model(2))
    model = _market_split()

    real_set = highspy.Highs.setOptionValue

    def no_time_limit(self, name, value):
        if name == "time_limit":
            return real_set(self, name, highspy.kHighsInf)
        return real_set(self, name, value)

    monkeypatch.setattr(highspy.Highs, "setOptionValue", no_time_limit)
    statuses = []
    real_solve = _iis_milp._Engine._solve

    def record(self, presolve, stop_at=None):
        st = real_solve(self, presolve, stop_at)
        statuses.append(st)
        return st

    monkeypatch.setattr(_iis_milp._Engine, "_solve", record)
    budget = 2.0
    t0 = time.perf_counter()
    with pytest.raises((TimeoutError, ValueError)):
        _iis_milp.milp_iis(model, time_limit=600, total_time_limit=budget, sat_candidate=False)
    elapsed = time.perf_counter() - t0
    assert _bk.INTERRUPTED in statuses, statuses  # the guard fired
    assert elapsed < budget + 2.0, elapsed


@pytest.mark.smoke
def test_lp_solves_still_run_after_the_engine_accumulates_runtime():
    """HiGHS's run clock is cumulative over a Highs object's lifetime and LP solves
    compare it with ``time_limit``: once the engine had run longer than one probe's
    budget, every LP solve (LP probes, exact-integer repairs) returned "Time limit
    reached" after 0 iterations -- 2,337 false "artifacts" on smallset, and
    spurious inconclusive LP probes before that. Every solve must still run."""
    import scipy.sparse as sp
    from discopt._iis_milp import _Engine
    from discopt.decomposition._linear import extract_linear

    m = _market_split()
    lin = extract_linear(m)
    lo = np.where([s in (">=", "==") for s in lin.sense], lin.b, -1e20)
    hi = np.where([s in ("<=", "==") for s in lin.sense], lin.b, 1e20)
    n = lin.n
    eng = _Engine(
        sp.csr_matrix(lin.A),
        lo,
        hi,
        np.zeros(n),
        np.ones(n),
        np.ones(n, dtype=bool),
        {i: np.array([i]) for i in range(lin.m)},
        0.5,
        engine="highs",  # pins HiGHS run-time/interrupt behaviour (the default is rust)
    )
    cons = set(range(lin.m))
    bounds = {(j, s) for j in range(n) for s in ("lower", "upper")}
    while eng.backend.h.getRunTime() < 1.5:  # accumulate > 3x the 0.5 s per-solve budget
        eng._configure(cons, bounds, set(range(n)))
        eng._solve("choose")
    eng._configure(cons, bounds, set())  # the LP relaxation: feasible, trivial
    st = eng._solve("off")
    assert st == _bk.OPTIMAL, (st, eng.backend.h.getRunTime())


@pytest.mark.smoke
def test_runs_after_an_interrupt_are_not_left_interrupted():
    """HiGHS keeps a raised user interrupt across runs: after the guard stopped one
    solve, the next one (even a trivial LP) returned "Interrupted" after 0
    iterations. Every later solve, including an all-fixed repair-style LP, must run."""
    import scipy.sparse as sp
    from discopt._iis_milp import _Engine
    from discopt.decomposition._linear import extract_linear

    m = _market_split()
    lin = extract_linear(m)
    lo = np.where([s in (">=", "==") for s in lin.sense], lin.b, -1e20)
    hi = np.where([s in ("<=", "==") for s in lin.sense], lin.b, 1e20)
    n = lin.n
    eng = _Engine(
        sp.csr_matrix(lin.A),
        lo,
        hi,
        np.zeros(n),
        np.ones(n),
        np.ones(n, dtype=bool),
        {i: np.array([i]) for i in range(lin.m)},
        0.3,
        engine="highs",  # pins the HiGHS guard interrupt (the default engine is rust)
    )
    cons = set(range(lin.m))
    bounds = {(j, s) for j in range(n) for s in ("lower", "upper")}
    real_set = highspy.Highs.setOptionValue
    MS = _bk  # backend statuses (highs-parity P3.2)
    # Force a guard interrupt: HiGHS gets no usable time_limit of its own.
    eng.backend.h.setOptionValue = lambda name, value: real_set(
        eng.backend.h, name, highspy.kHighsInf if name == "time_limit" else value
    )
    eng._configure(cons, bounds, set(range(n)))
    assert eng._solve("choose") == MS.INTERRUPTED
    del eng.backend.h.setOptionValue
    # A trivial LP with every column fixed (what the exact-integer repair solves).
    eng._configure(set(), bounds, set())
    eng.backend.h.changeColsBounds(n, np.arange(n, dtype=np.int32), np.zeros(n), np.zeros(n))
    assert eng._solve("off") == MS.OPTIMAL
    # And an ordinary LP relaxation.
    eng._configure(cons, bounds, set())
    assert eng._solve("off") == MS.OPTIMAL
