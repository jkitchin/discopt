"""#2432 -- a first incumbent for the in-house LP/NLP-BB master from plain-MILP points.

The in-house lazy master runs the driver's batched search (the HiGHS-design search
is refused under a lazy hook). On convex big-M layout models that search never
reached an integral node, so the separator, the only place a fixed NLP is solved,
was never called: ``fo7`` ran 13,379 master nodes in 15 s with 0 lazy calls.
``DISCOPT_LP_NLP_BB_MASTER_PRIMAL`` (default ON, ``=0`` opts out) interrupts a tree
that has run 1,000 nodes with no incumbent, solves a private copy of the master as a
plain MILP, hands its point to the route's own separator, repeats with a private
no-good until a verified incumbent exists, and restarts the tree from it.

Every test asserts the phase actually ran (its round / separator counters), so a
phase that silently did nothing cannot read as a pass (CLAUDE.md §6).
"""

from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import Model
from discopt.solvers import MILPResult, SolveStatus
from discopt.solvers.oa import (
    _lp_nlp_bb_master_primal_enabled,
    _MasterMILPData,
    _merge_master_runs,
    _run_master_point_primal,
)

DATA = Path(__file__).parent / "data" / "issue_2432"
FLAG = "DISCOPT_LP_NLP_BB_MASTER_PRIMAL"


@pytest.fixture(autouse=True)
def _without_the_2470_phase(monkeypatch):
    """The #2470 HiGHS primal phase (default ON) replaces this phase's trigger while armed
    (as its fallback it is tested in ``test_2470_highs_primal_phase.py``, #2881);
    these tests pin this phase alone, as it runs without ``highspy`` or under
    ``deterministic``."""
    monkeypatch.setenv("DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE", "0")


def _master(c, a_ub=None, b_ub=None, bounds=None, integrality=None) -> _MasterMILPData:
    n = len(c)
    return _MasterMILPData(
        c=np.asarray(c, dtype=np.float64),
        A_ub=None if a_ub is None else sp.csr_matrix(np.asarray(a_ub, dtype=np.float64)),
        b_ub=None if b_ub is None else np.asarray(b_ub, dtype=np.float64),
        A_eq=None,
        b_eq=None,
        bounds=bounds or [(0.0, 1.0)] * n,
        integrality=np.ones(n) if integrality is None else np.asarray(integrality),
        use_objective_epigraph=False,
        slack_index=None,
    )


class _Separator:
    """Stands in for the route's lazy separator: rejects the listed assignments."""

    def __init__(self, rejected, rows_for=None):
        self.rejected = {tuple(r) for r in rejected}
        self.rows_for = rows_for or {}
        self.seen: list[tuple[int, ...]] = []
        self.incumbent = None

    def __call__(self, x):
        key = tuple(int(v) for v in np.round(x))
        self.seen.append(key)
        if key in self.rejected:
            return list(self.rows_for.get(key, []))
        self.incumbent = key
        return []


@pytest.mark.smoke
def test_flag_defaults_on_with_an_opt_out(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert _lp_nlp_bb_master_primal_enabled() is True
    monkeypatch.setenv(FLAG, "1")
    assert _lp_nlp_bb_master_primal_enabled() is True
    monkeypatch.setenv(FLAG, "0")
    assert _lp_nlp_bb_master_primal_enabled() is False
    # Review of #2444: every opt-out spelling the sibling #2432 flags accept.
    for off in ("off", "OFF", "no", "FALSE", " false ", ""):
        monkeypatch.setenv(FLAG, off)
        assert _lp_nlp_bb_master_primal_enabled() is False, off


@pytest.mark.smoke
def test_private_nogood_moves_the_master_off_a_rejected_assignment():
    # min -x0 - x1 over binaries: the master's optimum (1, 1) is rejected with no
    # row (a fixed NLP that failed), so only the no-good can move the next round.
    sep = _Separator(rejected=[(1, 1)])
    master = _master([-1.0, -1.0])
    stats = _run_master_point_primal(
        master, sep, has_incumbent=lambda: sep.incumbent is not None, deadline=1e18
    )
    assert sep.seen[0] == (1, 1), "the first round must propose the master optimum"
    assert stats["separator_calls"] == 2 == len(sep.seen)
    assert stats["nogood_rows"] == 1
    assert stats["found"] is True
    assert sep.incumbent in {(0, 1), (1, 0)}
    # Private: the master handed to the tree is untouched.
    assert master.A_ub is None and master.b_ub is None


@pytest.mark.smoke
def test_separator_rows_reach_the_next_round():
    # General integers in [0, 3] (no single-row no-good): the separator's own row
    # x0 <= 1 is all that moves the master off (3, 3).
    row = (np.array([1.0, 0.0]), 1.0)
    sep = _Separator(rejected=[(3, 3)], rows_for={(3, 3): [row]})
    master = _master([-1.0, -1.0], bounds=[(0.0, 3.0), (0.0, 3.0)])
    stats = _run_master_point_primal(
        master, sep, has_incumbent=lambda: sep.incumbent is not None, deadline=1e18
    )
    assert stats["separator_rows"] == 1
    assert stats["nogood_rows"] == 0
    assert sep.incumbent == (1, 3)


@pytest.mark.smoke
def test_known_rows_are_in_the_private_copy_from_the_first_round():
    # #2881: x0 <= 1 came from an earlier phase, so (3, 3) is never proposed again.
    sep = _Separator(rejected=[(3, 3)])
    master = _master([-1.0, -1.0], bounds=[(0.0, 3.0), (0.0, 3.0)])
    stats = _run_master_point_primal(
        master,
        sep,
        has_incumbent=lambda: sep.incumbent is not None,
        deadline=1e18,
        known_rows=[(np.array([1.0, 0.0]), 1.0)],
    )
    assert stats["known_rows"] == 1 and stats["separator_rows"] == 0
    assert sep.seen == [(1, 3)]
    assert stats["found"] is True
    assert master.A_ub is None and master.b_ub is None


@pytest.mark.smoke
def test_general_integers_without_rows_stop_instead_of_looping():
    sep = _Separator(rejected=[(3, 3)])
    master = _master([-1.0, -1.0], bounds=[(0.0, 3.0), (0.0, 3.0)])
    stats = _run_master_point_primal(
        master, sep, has_incumbent=lambda: sep.incumbent is not None, deadline=1e18
    )
    assert stats["separator_calls"] == 1 and stats["rounds"] == 1
    assert stats["found"] is False


@pytest.mark.smoke
def test_infeasible_master_ends_the_phase():
    sep = _Separator(rejected=[])
    # x0 + x1 >= 3 over binaries: no point.
    master = _master([1.0, 1.0], a_ub=[[-1.0, -1.0]], b_ub=[-3.0])
    stats = _run_master_point_primal(
        master, sep, has_incumbent=lambda: sep.incumbent is not None, deadline=1e18
    )
    assert stats["rounds"] == 1 and stats["separator_calls"] == 0
    assert stats["found"] is False


class _NoPointMILP:
    """Stands in for ``solve_milp``: every round ends with ``status`` and no point."""

    def __init__(self, status):
        self.status = status
        self.node_caps: list[int] = []
        self.sol_caps: list[int] = []

    def __call__(self, **kwargs):
        from types import SimpleNamespace

        self.node_caps.append(int(kwargs["max_nodes"]))
        self.sol_caps.append(int(kwargs.get("max_improving_sols", 0)))
        return SimpleNamespace(x=None, status=self.status)


@pytest.mark.smoke
def test_failed_milp_round_stops_the_phase_and_is_counted_apart(monkeypatch):
    # Review of #2444: an ERROR round is a broken solve, not a hard instance, so it
    # must not read as ``milp_without_point`` and double the node budget.
    from discopt.solvers import milp_simplex

    fake = _NoPointMILP(SolveStatus.ERROR)
    monkeypatch.setattr(milp_simplex, "solve_milp", fake)
    sep = _Separator(rejected=[])
    stats = _run_master_point_primal(
        _master([-1.0, -1.0]), sep, has_incumbent=lambda: False, deadline=1e18
    )
    assert len(fake.node_caps) == 1 == stats["rounds"]
    assert stats["milp_failed"] == 1 and stats["milp_failed_status"] == "error"
    assert stats["milp_without_point"] == 0 and stats["separator_calls"] == 0


@pytest.mark.smoke
def test_budget_stopped_round_is_followed_by_a_first_point_round(monkeypatch):
    # #2487: a round that spends its node budget with no point leaves the private
    # master unchanged, so the #2432 schedule (rerun under a doubled budget) repeated
    # the whole search prefix: on ``fo9`` 1k, 2k and 4k nodes came back empty and the
    # 8k round hit the deadline, while the first point needed 4,661 nodes. The next
    # round asks for the first improving point instead, and an empty first-point
    # round ends the phase: it stops only at a point or at the deadline.
    import discopt.solvers.oa as oa
    from discopt.solvers import milp_simplex

    fake = _NoPointMILP(SolveStatus.ITERATION_LIMIT)
    monkeypatch.setattr(milp_simplex, "solve_milp", fake)
    monkeypatch.setattr(oa, "_MASTER_PRIMAL_MAX_ROUNDS", 3)
    stats = _run_master_point_primal(
        _master([-1.0, -1.0]),
        _Separator(rejected=[]),
        has_incumbent=lambda: False,
        deadline=1e18,
    )
    assert fake.node_caps == [oa._MASTER_PRIMAL_ROUND_NODES, oa._MASTER_PRIMAL_FIRST_POINT_NODES]
    assert fake.sol_caps == [0, 1]
    assert stats["rounds"] == 2 and stats["first_point_rounds"] == 1
    assert stats["milp_without_point"] == 2 and stats["milp_failed"] == 0


class _PointAfterEmptyRound:
    """``solve_milp`` whose first round comes back empty and whose later rounds solve
    the master for real (so the private no-goods move them)."""

    def __init__(self, real):
        self.real = real
        self.calls: list[tuple[int, int]] = []

    def __call__(self, **kwargs):
        from types import SimpleNamespace

        self.calls.append((int(kwargs["max_nodes"]), int(kwargs.get("max_improving_sols", 0))))
        if len(self.calls) == 1:
            return SimpleNamespace(x=None, status=SolveStatus.ITERATION_LIMIT)
        return self.real(**kwargs)


@pytest.mark.smoke
def test_first_point_rounds_continue_after_a_rejected_point(monkeypatch):
    # Once a node budget has come back empty, every later round of the phase is a
    # first-point round: here the first point (1, 1) is rejected, its no-good moves
    # the next first-point round, and that one is accepted.
    import discopt.solvers.oa as oa
    from discopt.solvers import milp_simplex

    fake = _PointAfterEmptyRound(milp_simplex.solve_milp)
    monkeypatch.setattr(milp_simplex, "solve_milp", fake)
    sep = _Separator(rejected=[(1, 1)])
    stats = _run_master_point_primal(
        _master([-1.0, -1.0]), sep, has_incumbent=lambda: sep.incumbent is not None, deadline=1e18
    )
    first = (oa._MASTER_PRIMAL_FIRST_POINT_NODES, 1)
    assert fake.calls == [(oa._MASTER_PRIMAL_ROUND_NODES, 0), first, first]
    assert stats["first_point_rounds"] == 2 and stats["separator_calls"] == 2
    assert stats["found"] is True and sep.incumbent in {(0, 1), (1, 0)}


def _convex_layout_like(n: int = 6) -> Model:
    """A convex MINLP whose continuous relaxation is fractional."""
    m = Model("convex_2432")
    x = [m.continuous(f"x{i}", lb=0.0, ub=5.0) for i in range(n)]
    b = [m.binary(f"b{i}") for i in range(n)]
    for i in range(n):
        m.subject_to(x[i] <= 5.0 * b[i])
    m.subject_to(sum(b) <= 3)
    m.subject_to(sum(x) >= 6.0)
    obj = 0
    for i in range(n):
        obj = obj + dm.exp(0.4 * x[i]) + (x[i] - float(i) * 0.5) ** 2 - 6.0 * b[i]
    m.minimize(obj)
    return m


def _route(model, monkeypatch, flag: str, time_limit: float = 60.0):
    monkeypatch.setenv(FLAG, flag)
    return model.solve(
        solver="mip-nlp", mip_nlp_method="lp_nlp_bb", milp_solver="simplex", time_limit=time_limit
    )


def _primal_stats(result) -> dict:
    return dict(result.mip_nlp_trace["summary"]["callback_stats"]["master_primal"])


@pytest.mark.smoke
def test_tree_that_finds_its_own_point_is_unchanged(monkeypatch):
    # The tree reaches an incumbent long before the trigger, so the armed phase
    # never runs and the search is the flag-off search (CLAUDE.md §5 regime 1).
    on = _route(_convex_layout_like(), monkeypatch, "1")
    off = _route(_convex_layout_like(), monkeypatch, "0")
    assert _primal_stats(off) == {"enabled": False, "triggered": False}
    st = _primal_stats(on)
    assert st["enabled"] is True and st["triggered"] is False
    assert on.status == off.status == "optimal"
    assert on.node_count == off.node_count
    assert on.objective == off.objective


@pytest.fixture
def lazy_tree(monkeypatch):
    """These models' nonlinear part fits the #2895 term block, and the route then goes
    straight to plain MILP rounds. The tests using this are about the lazy tree."""
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")


@pytest.mark.smoke
@pytest.mark.usefixtures("lazy_tree")
def test_trigger_interrupts_runs_the_phase_and_restarts(monkeypatch):
    # #2481: the driver's pre-root heuristics now run under a lazy separator and solve
    # this small model before the mechanism under test is reached; pin them off.
    monkeypatch.setenv("DISCOPT_MILP_LAZY_HEUR", "0")
    import discopt.solvers.oa as oa

    off = _route(_convex_layout_like(), monkeypatch, "0")
    # Fire at the first check-in, so the interrupt, the phase and the restarted
    # tree all run on a model small enough for the smoke lane.
    monkeypatch.setattr(oa, "_MASTER_PRIMAL_TRIGGER_NODES", 0)
    on = _route(_convex_layout_like(), monkeypatch, "1")
    st = _primal_stats(on)
    assert st["triggered"] is True and st["separator_calls"] >= 1
    assert st["found"] is True
    assert on.node_count >= st["first_tree_nodes"]
    # The restarted tree certifies the same optimum.
    assert on.status == off.status == "optimal"
    assert on.objective == pytest.approx(off.objective, rel=1e-6, abs=1e-6)


@pytest.mark.smoke
@pytest.mark.usefixtures("lazy_tree")
def test_tree_after_the_phase_folds_vetoes_instead_of_restarting(monkeypatch):
    # #2487: as after #2470's HiGHS phase, the tree started after this phase keeps
    # its frontier on a veto (``restart_allowed`` -> False) rather than re-rooting.
    # Measured at 60 s: ``o8_ar4_1`` restarted twice after the phase and ended at
    # bound 113.4; folding instead, 127.6-128.2 (base, one restart: 130.6-131.3).
    monkeypatch.setenv("DISCOPT_MILP_LAZY_HEUR", "0")
    import discopt.solvers.milp_simplex as ms
    import discopt.solvers.oa as oa

    real = ms.solve_milp_with_lazy_cuts
    allowed: list[object] = []

    def spy(**kwargs):
        hook = kwargs.get("restart_allowed")
        allowed.append(None if hook is None else bool(hook()))
        return real(**kwargs)

    monkeypatch.setattr(ms, "solve_milp_with_lazy_cuts", spy)
    monkeypatch.setattr(oa, "_MASTER_PRIMAL_TRIGGER_NODES", 0)
    on = _route(_convex_layout_like(), monkeypatch, "1")
    assert _primal_stats(on)["triggered"] is True
    # First tree: restarts allowed (#2721's late-restart gate, default ON without the
    # HiGHS phase, opens the call with restarts allowed); the tree after the phase: none.
    assert allowed == [True, False]
    assert on.status == "optimal"


@pytest.mark.smoke
def test_late_trigger_does_not_fire(monkeypatch):
    # A tree that reaches the node threshold only after the trigger window (here the
    # window is empty) is left alone: interrupting it would leave the restarted tree
    # no budget (tls6: 1,019 nodes in 14.3 s of 15, then a 1-node restart).
    import discopt.solvers.oa as oa

    monkeypatch.setattr(oa, "_MASTER_PRIMAL_TRIGGER_NODES", 0)
    monkeypatch.setattr(oa, "_MASTER_PRIMAL_TRIGGER_LATEST_SHARE", 0.0)
    off = _route(_convex_layout_like(), monkeypatch, "0")
    on = _route(_convex_layout_like(), monkeypatch, "1")
    st = _primal_stats(on)
    assert st["enabled"] is True and st["triggered"] is False
    assert on.node_count == off.node_count and on.objective == off.objective


@pytest.mark.smoke
def test_merge_keeps_the_larger_valid_bound():
    # A restarted tree cut short reports a weaker bound than the interrupted one;
    # both are valid for the same relaxation, so the first tree's must survive.
    first = MILPResult(status=SolveStatus.ITERATION_LIMIT, bound=7.5, node_count=1019)
    second = MILPResult(status=SolveStatus.ITERATION_LIMIT, bound=-1e30, node_count=1)
    merged = _merge_master_runs(first, second)
    assert merged.bound == 7.5 and merged.node_count == 1020
    assert _merge_master_runs(second, first).bound == 7.5
    none_second = MILPResult(status=SolveStatus.ITERATION_LIMIT, bound=None, node_count=0)
    assert _merge_master_runs(first, none_second).bound == 7.5


@pytest.mark.slow
@pytest.mark.correctness
def test_fo7_gets_a_verified_point_from_the_route(monkeypatch):
    """The #2432 regression: the route ended with no point on ``fo7``.

    Without the phase the in-house master ran ~13k nodes in 15 s and never called
    its separator; with it the tree is interrupted at 1,000 nodes and the phase
    supplies the point. ``fo7``'s optimum is 20.7298250700 (MINLPLib).
    """
    from discopt.modeling.core import from_nl
    from discopt.solvers.oa import solve_lp_nlp_bb
    from discopt.validation.feasibility import verify_point

    monkeypatch.setenv(FLAG, "1")
    # The #2895 plain rounds would take the master before this phase's trigger.
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")
    monkeypatch.setenv("DISCOPT_LP_NLP_BB_PLAIN_FINISH", "0")
    path = str(DATA / "fo7.nl")
    res = solve_lp_nlp_bb(from_nl(path), time_limit=40.0)
    stats = _primal_stats(res)
    assert stats["triggered"] is True and stats["separator_calls"] >= 1
    assert stats["found"] is True
    assert res.objective is not None and res.x is not None
    check = from_nl(path)
    x = np.concatenate([np.asarray(res.x[v.name], dtype=float).ravel() for v in check._variables])
    assert verify_point(check, x).ok
    assert res.objective >= 20.7298250700 - 1e-4 * 20.73
    if res.bound is not None:
        assert res.bound <= 20.7298250700 + 1e-4 * 20.73
