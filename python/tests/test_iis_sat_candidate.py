"""The CDCL core candidate for the MILP IIS engine (``_iis_milp._binary_core``) on clause models.

On a pure-binary clause model the engine starts from a small unsatisfiable row set
found by discopt's own CDCL solver (``discopt._rust.PySatSolver``) instead of
discovering it with thousands of MILP probes. Measured on MIPcc27's smallset:
bf2670-001 went from 399 elements / 1,913 s to 145 / 6.4 s (87 conflicts).

The candidate is only a proposal. These tests pin that: results stay
independently infeasible and certified; a model the generator does not apply to
is computed exactly as without it; and a wrong candidate is rejected by the
HiGHS base proof, after which the full model is used.
"""

import discopt.modeling as dm
import numpy as np
import pytest

highspy = pytest.importorskip("highspy")
from _highs_oracle import milp_verdict  # noqa: E402
from discopt._iis_milp import milp_iis  # noqa: E402


@pytest.fixture(autouse=True)
def _pin_highs_engine(monkeypatch):
    """These tests' budgets and probe counts were tuned on the HiGHS IIS engine.
    Since highs-parity P6.4 (2026-11-07) the default engine is the in-house
    one, so these HiGHS-path tests pin ``DISCOPT_IIS_ENGINE=highs`` (a test that sets it still
    overrides)."""
    monkeypatch.setenv("DISCOPT_IIS_ENGINE", "highs")


def _clause_model(rng, n, m, k=3):
    """Random k-clause model over binaries: clause -> sum of literals >= 1."""
    mod = dm.Model("cnf")
    x = [mod.binary(f"x{j}") for j in range(n)]
    cls = []
    for _ in range(m):
        # distinct variables: a repeated one would give a 2 or 0 coefficient,
        # which is (correctly) not a +-1 clause row
        lits = [(int(j), bool(rng.integers(2))) for j in rng.choice(n, size=k, replace=False)]
        cls.append(lits)
        # positive literal x_j, negative (1 - x_j): sum >= 1  <=>  +-x terms >= 1 - #neg
        expr = sum((-x[j] if neg else x[j]) for j, neg in lits)
        mod.subject_to(expr >= 1 - sum(neg for _, neg in lits))
    mod.minimize(0 * x[0])
    return mod, cls


def _infeasible_with_highs(n, cls, rows, ints):
    """Independent check: the kept clause rows with the kept integralities, decided by
    both HiGHS presolve settings or a verified point (``_highs_oracle``, #2332)."""
    inf = highspy.kHighsInf
    held = set(ints)
    lb = np.array([0.0 if j in held else -inf for j in range(n)])
    ub = np.array([1.0 if j in held else inf for j in range(n)])
    rows = list(rows)
    A = np.zeros((len(rows), n))
    lo = np.zeros(len(rows))
    for k, r in enumerate(rows):
        for j, neg in cls[r]:
            A[k, j] += -1.0 if neg else 1.0
        lo[k] = 1 - sum(neg for _, neg in cls[r])
    return milp_verdict(A, lo, np.full(len(rows), inf), lb, ub, sorted(held)) == "infeasible"


def _is_unsat(n, cls):
    return not any(
        all(any(((bits >> j) & 1) != neg for j, neg in c) for c in cls) for bits in range(1 << n)
    )


@pytest.mark.smoke
def test_clause_candidate_results_are_infeasible_and_certified():
    rng = np.random.default_rng(1)
    used = checked = 0
    for _ in range(80):
        n, m = 8, int(rng.integers(30, 50))
        mod, cls = _clause_model(rng, n, m)
        if not _is_unsat(n, cls):
            continue
        res = milp_iis(mod, time_limit=10)
        used += res.sat_rows is not None
        assert res.proven_irreducible and res.complete
        assert _infeasible_with_highs(n, cls, res.constraints, res.integrality)
        size = len(res.constraints) + len(res.bounds) + len(res.integrality)
        assert len(res.certificates) == size  # fully certified
        checked += 1
    print(f"[sat-candidate] models={checked} candidate_used={used}")
    assert checked >= 10 and used >= 10, (checked, used)


@pytest.mark.smoke
def test_non_clause_model_is_computed_exactly_as_without_the_candidate():
    m = dm.Model("p")
    x = m.integer("x", lb=0, ub=5)
    y = m.integer("y", lb=0, ub=5)
    # Infeasible by its bounds alone. (3x = 1 would be a lattice certificate,
    # which the lattice candidate rightly takes.)
    m.subject_to(2 * x + 2 * y >= 21, name="half")
    m.subject_to(y <= 3, name="red_herring")
    m.minimize(0 * x)
    a = milp_iis(m)
    b = milp_iis(m, sat_candidate=False)
    assert a.sat_rows is None and a.parity_rows is None and a.n_lattice == 0
    assert (a.constraints, a.bounds, a.integrality, a.n_solves) == (
        b.constraints,
        b.bounds,
        b.integrality,
        b.n_solves,
    )


@pytest.mark.smoke
def test_a_wrong_candidate_is_rejected_by_the_highs_base_proof(monkeypatch):
    from discopt import _iis_milp

    rng = np.random.default_rng(5)
    while True:
        mod, cls = _clause_model(rng, 8, 40)
        if _is_unsat(8, cls):
            break
    # Propose a single row: certainly satisfiable, so HiGHS must refute it.
    monkeypatch.setattr(_iis_milp, "_binary_core", lambda *a, **k: ({0}, 0))
    res = milp_iis(mod, time_limit=10)
    assert res.sat_rows is None  # candidate discarded
    assert res.proven_irreducible
    assert _infeasible_with_highs(8, cls, res.constraints, res.integrality)


@pytest.mark.smoke
def test_sat_solver_binding_cores():
    from discopt._rust import PySatSolver

    s = PySatSolver(3)
    s.add_clause([1, 2])
    s.add_clause([-1, 3])
    s.add_clause([-2, 3])
    assert s.solve([]) is True
    x = s.model()
    assert (x[0] or x[1]) and (not x[0] or x[2]) and (not x[1] or x[2])
    assert s.solve([-3]) is False
    assert s.core() == [-3]
    with pytest.raises(ValueError):
        s.add_clause([4])


def _pigeonhole_model(p, h):
    """PHP(p, h) as a clause model: every pigeon in a hole, no hole shared."""
    mod = dm.Model("php")
    x = mod.binary("x", shape=(p, h))
    for i in range(p):
        mod.subject_to(sum(x[i, j] for j in range(h)) >= 1)
    for j in range(h):
        for a in range(p):
            for b in range(a + 1, p):
                mod.subject_to(-x[a, j] - x[b, j] >= -1)  # not both: clause form
    mod.minimize(0 * x[0, 0])
    return mod


def _spy_stage(monkeypatch, stall=0.0):
    """Record the clause-core stage's own clock: when its share started, the
    ``stop_at`` it was handed, when it returned and what. ``_lift_implied_binaries``
    is the stage's first call, made right after the share is set; ``stall`` sleeps
    there, inside the share, as a pause of the process would (a full GC pass of a
    long-lived xdist worker's heap, measured at 1.1 s locally on a 6M-object heap,
    against a 0.54 s share).

    The tests read the stage's clock directly instead of inferring it from
    ``sat_conflicts > 0``. That proxy failed on CI (PR #2615, shard 0:
    ``assert 0 > 0``): the stage DID run and was cut off by its share, but inside
    the encoding, before the solver existed, so it spent no conflicts. Encoding
    takes 5-13 ms against the 0.54 s share here, idle and at 2x CPU
    oversubscription, so only a pause of the process explains it."""
    import time

    import discopt._iis_milp as im

    rec: dict = {}
    real_lift, real_core = im._lift_implied_binaries, im._binary_core

    def lift(*args, **kwargs):
        rec["t_share"] = time.perf_counter()
        if stall:
            time.sleep(stall)
        return real_lift(*args, **kwargs)

    def core(*args):
        rec["stop_at"] = args[-1]
        out = real_core(*args)
        rec["t_exit"] = time.perf_counter()
        rec["out"] = out
        return out

    monkeypatch.setattr(im, "_lift_implied_binaries", lift)
    monkeypatch.setattr(im, "_binary_core", core)
    return rec


def _assert_stage_ran_inside_its_share(rec, res, share):
    """The stage was entered with a share that starts at the stage and is no
    longer than ``share``; it left the engine no smaller candidate (on PHP its
    first core, when it finds one in the share, is every row); and it either worked
    (conflicts) or returned because its own share had run out."""
    assert {"t_share", "stop_at", "t_exit", "out"} <= rec.keys(), "the stage never ran"
    left = rec["stop_at"] - rec["t_share"]
    # #2318 anchored the share at milp_iis's start: ``left`` was then negative.
    assert 0.5 * share < left <= share + 1e-9, (left, share)
    _, conflicts = rec["out"]
    assert res.sat_rows is None  # PHP: no smaller candidate in the share
    assert res.sat_conflicts == conflicts  # the result reports the stage's count
    assert conflicts > 0 or rec["t_exit"] >= rec["stop_at"], (conflicts, rec)


#: Overall budget of the two budget tests. Their checkpoint 0 (the presolve-free
#: proof of the full PHP(10,9) set) gets ``_BASE_CONFIRM_FRACTION`` of it. Measured
#: locally: 0.25-0.32 s idle, 0.67-0.74 s at 2x CPU oversubscription. At 3 s
#: (0.675 s) it ran out in 2 of 4 loaded runs, and with nothing confirmed the run
#: ends in TimeoutError: the failure of the share test on main in 5 of the last 60
#: failed CI runs. At 6 s it gets 1.35 s.
_BUDGET = 6.0


@pytest.mark.smoke
@pytest.mark.parametrize("stalled", [False, True], ids=["plain", "stalled"])
def test_candidate_stage_respects_the_time_budget(monkeypatch, stalled):
    """Pigeonhole is hard for CDCL: PHP(10,9) ran > 280 s inside the 200k-conflict
    budget, and on smallset's hole9/hole10 the candidate stage overran a 60 s
    total_time_limit until the process was killed. The stage is now sliced and
    bounded by a conflict budget and a share of the time budget; the engine then
    proceeds without it. ``stalled`` pauses the process inside the stage past its
    whole share (the CI failure in :func:`_spy_stage`): the stage must give up with
    no candidate and the run must still answer in budget."""
    import time

    import discopt._iis_milp as im

    share = im._SAT_STAGE_FRACTION * _BUDGET  # the filter's budget is a little less
    rec = _spy_stage(monkeypatch, stall=share + 0.2 if stalled else 0.0)
    t0 = time.perf_counter()
    res = milp_iis(_pigeonhole_model(10, 9), time_limit=10, total_time_limit=_BUDGET)
    elapsed = time.perf_counter() - t0
    assert elapsed < _BUDGET + 4.0, elapsed  # CI-safe slack; ~budget locally
    _assert_stage_ran_inside_its_share(rec, res, share)
    if stalled:
        assert res.sat_conflicts == 0  # cut off in the encoding, deterministically


def test_candidate_stage_share_starts_when_the_stage_starts(monkeypatch):
    """#2318: the stage's share (``_SAT_STAGE_FRACTION`` of ``total_time_limit``) was
    counted from the start of ``milp_iis``, so model extraction, first-call imports
    and the step before it (then ``_parity_core``, now arming the lattice test) were
    charged to it. When they outlasted the share the stage started past its own
    deadline, did no work and reported ``sat_conflicts == 0`` (CI, PR #2311's
    Rust-engine lane). Slow the step just before the stage past the
    whole share: the stage must still get its whole share, and the overall budget
    must still hold."""
    import time

    import discopt._iis_milp as im

    share = im._SAT_STAGE_FRACTION * _BUDGET
    real_arm = im._Engine.arm_lattice
    slept = []

    def slow_arm(self, *args, **kwargs):
        time.sleep(share + 0.2)
        slept.append(True)
        return real_arm(self, *args, **kwargs)

    monkeypatch.setattr(im._Engine, "arm_lattice", slow_arm)
    rec = _spy_stage(monkeypatch)
    t0 = time.perf_counter()
    res = milp_iis(_pigeonhole_model(10, 9), time_limit=10, total_time_limit=_BUDGET)
    elapsed = time.perf_counter() - t0
    assert slept, "the patched step never ran: the probe measured nothing"
    _assert_stage_ran_inside_its_share(rec, res, share)
    assert elapsed < _BUDGET + 4.0, elapsed


def test_candidate_is_a_complete_result_wherever_the_clock_cuts(monkeypatch):
    """#2318: the clock may choose only between results the stage produces
    COMPLETE -- no candidate, the first core, or the fully refined core. It used
    to keep a partly refined core when the share ran out mid-refinement (#912
    role 2: the candidate, and the IIS the filter starts from, a function of
    machine speed). A fake clock that ticks once per solver call puts the cut at
    every solver call of a real refinement in turn."""
    from types import SimpleNamespace

    import discopt._iis_milp as im
    from discopt import _rust as rust

    # The stage's own inputs, captured from a real call on an UNSAT clause model
    # whose core refinement takes several solver calls.
    rng = np.random.default_rng(7)
    captured: list[tuple] = []
    real_core = im._binary_core

    def capture(*a):
        captured.append(a[:-1])
        return real_core(*a)

    monkeypatch.setattr(im, "_binary_core", capture)
    for _ in range(80):
        mod, cls = _clause_model(rng, 8, 45)
        if _is_unsat(8, cls):
            milp_iis(mod, time_limit=10)
            break
    monkeypatch.undo()
    assert captured, "no UNSAT model drawn: the probe measured nothing"
    args = captured[0]

    clock = {"now": 0}
    calls = {"n": 0}
    real_solver = rust.PySatSolver

    class Ticking:
        def __init__(self, n):
            self._s = real_solver(n)

        def solve(self, assumptions, conflict_limit=None):
            verdict = self._s.solve(assumptions, conflict_limit)
            calls["n"] += 1
            clock["now"] += 1
            return verdict

        def __getattr__(self, name):
            return getattr(self._s, name)

    monkeypatch.setattr(im, "time", SimpleNamespace(perf_counter=lambda: clock["now"]))
    monkeypatch.setattr(rust, "PySatSolver", Ticking)

    full, _ = im._binary_core(*args, None)
    n_calls = calls["n"]
    assert full is not None and n_calls >= 4, (full, n_calls)  # several refinement calls

    outcomes = set()
    for stop in range(1, n_calls + 1):
        clock["now"] = 0
        cand, _ = im._binary_core(*args, stop)
        outcomes.add(None if cand is None else frozenset(cand))
    complete = outcomes - {None}
    # At most two complete results: the first core and the fully refined one,
    # which it contains. Before the fix, every cut mid-refinement kept a
    # different partial set here.
    assert len(complete) <= 2, sorted(map(sorted, complete))
    assert frozenset(full) in complete
    first = max(complete, key=len)
    assert frozenset(full) <= first
    assert len(outcomes) >= 2, outcomes  # the sweep did cut somewhere
