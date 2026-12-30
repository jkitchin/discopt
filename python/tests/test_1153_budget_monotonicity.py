"""#1153: a bigger ``time_limit`` must not buy a worse answer.

The defect
----------

On ``nvs19`` a 30 s budget reached ``-1098.2`` over 38 403 nodes and a 60 s
budget reached ``-1001.2`` over 7 619: **doubling the budget made the answer
worse and explored 5x fewer nodes**. No false certificate was involved — the
reported incumbents were feasible and the status was not ``optimal`` — so this
is a completeness miss plus a *monotonicity* defect, and the monotonicity half
is the general one. A user who doubles ``time_limit`` and gets a worse answer
has no way to reason about the solver.

The mechanism is #1116's role split read one step further. Role 1 (*"when do we
stop?"*) is the caller's ``time_limit``, and reading a clock for it is correct by
definition. Role 2 (*"how much work does this stage do?"*) is a sub-budget carved
as a fraction of it. Carving role 2 out of role 1 is not itself wrong — a stage
must not outlive the solve — but it becomes wrong when the carve never
**saturates**: a root stage whose grant keeps growing with the caller's budget
goes on separating cuts, every subsequent node LP carries them, the per-node cost
therefore rises with ``time_limit``, and the tree the remaining budget can cover
shrinks. That is the coupling #1116 predicted and #1153 measured the harm of.

What this file pins
-------------------

``test_carve_saturates`` / ``test_carve_is_inert_when_flag_off``
    The unit contract of :func:`discopt.solver_tuning.saturate_role2`.

``test_no_unsaturated_role2_carve``
    The **ratchet**, in the idiom of ``test_912_wall_budget_inventory``: a
    sub-budget computed by multiplying or dividing a role-1 budget is either
    provably bounded above by a constant, or recorded in :data:`KNOWN` with the
    reason it is not a role-2 carve. A new uncapped carve fails here.

    **The coverage limit, stated rather than implied.** "A role-1 budget" means a
    name in :data:`_ROLE1_NAMES`, a 13-name whitelist. A carve off a role-1 value
    held under some *other* name — ``_budget_left * 0.42`` — is invisible to this
    scan, and no amount of AST work fixes that without whole-package dataflow.
    The ratchet is a tripwire on the spellings this codebase actually uses, not a
    proof of absence.

``test_incumbent_quality_is_monotone_in_time_limit``
    The behavioural gate: over a panel of instances and an increasing ladder of
    budgets, the incumbent never gets worse. This is the property #1153's
    "definition of done" names as *the* gate — an implementation that solves
    ``nvs19`` without restoring it has fixed an instance, not the class.

Every probe here reports an executed-assertion count and fails when it is zero
(CLAUDE.md §6): a scanner that matches nothing, or a panel where no instance
produced two comparable incumbents, reads as a pass otherwise.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
from discopt import solver_tuning
from discopt.modeling.core import ObjectiveSense, from_nl
from discopt.solver_tuning import (
    ROLE2_SATURATION_S,
    ROOT_PUMP_IMPROVER_SHARE,
    SolverTuning,
    saturate_role2,
)

_PKG = Path(__file__).resolve().parents[1] / "discopt"
_DATA = Path(__file__).resolve().parent / "data" / "minlplib_nl"


# --------------------------------------------------------------------------- #
# The carve helper                                                            #
# --------------------------------------------------------------------------- #


def _with_saturation(on: bool):
    return solver_tuning.enter_scope(SolverTuning(budget_saturation=on))


@pytest.mark.unit
def test_carve_saturates():
    """With the flag on, a carve stops at the value it takes at the reference."""
    token = _with_saturation(True)
    try:
        # Below the reference budget the carve is untouched...
        assert saturate_role2(0.25 * 60.0, 0.25) == pytest.approx(15.0)
        # ...at it, it is exactly the ceiling...
        assert saturate_role2(0.25 * ROLE2_SATURATION_S, 0.25) == pytest.approx(
            0.25 * ROLE2_SATURATION_S
        )
        # ...and beyond it, it does not grow.
        assert saturate_role2(0.25 * 10_000.0, 0.25) == pytest.approx(0.25 * ROLE2_SATURATION_S)
        assert saturate_role2(0.1 * 10_000.0, 0.1) == pytest.approx(0.1 * ROLE2_SATURATION_S)
    finally:
        solver_tuning.reset_current(token)


@pytest.mark.unit
def test_carve_is_inert_when_flag_off():
    """Flag off must be the legacy path, byte for byte."""
    token = _with_saturation(False)
    try:
        for seconds in (0.5, 15.0, 2_500.0):
            assert saturate_role2(seconds, 0.25) == pytest.approx(seconds)
    finally:
        solver_tuning.reset_current(token)


# --------------------------------------------------------------------------- #
# The root pump's share once a point is held (#2566)                          #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
@pytest.mark.parametrize(
    "left, held, tuning, granted",
    [
        # A point is held: a quarter of what is left...
        (100.0, True, {}, ROOT_PUMP_IMPROVER_SHARE * 100.0),
        # ...but never less than the NLP estimate the entry gate admitted it on...
        (5.0, True, {}, 2.0),
        # ...and never past the solve's own deadline.
        (1.5, True, {}, 1.5),
        # No point held: the stage is a finder and keeps the whole budget.
        (100.0, False, {}, 100.0),
        (100.0, True, {"root_pump_improver_share": False}, 100.0),
        # No share of a wall clock may decide the work of a deterministic solve.
        (100.0, True, {"deterministic": True}, 100.0),
    ],
)
def test_root_pump_stage_grant(monkeypatch, left, held, tuning, granted):
    """The stage's grant, on a frozen clock: no machine speed enters."""
    import discopt.solver as S

    monkeypatch.setattr(S.time, "perf_counter", lambda: 1000.0)
    token = solver_tuning.enter_scope(SolverTuning(**tuning))
    try:
        deadline = S._finder_stage_deadline(1000.0 + left, held, min_grant=2.0)
    finally:
        solver_tuning.reset_current(token)
    assert deadline - 1000.0 == pytest.approx(granted)


class _AtThePump(BaseException):
    """Ends the solve at the root pump's first call (no handler swallows it)."""


@pytest.mark.skipif(not _DATA.is_dir(), reason="MINLPLib corpus not vendored")
@pytest.mark.parametrize("on", [True, False], ids=["default", "opt_out"])
@pytest.mark.usefixtures("other_routes")
def test_root_pump_is_capped_in_a_solve_that_already_holds_a_point(monkeypatch, on):
    """#2566 end to end: the heuristics-first point, which is kept off the tree, still
    counts as held, so the root pump gets the capped deadline.

    ``wallfix`` reaches the stage in a fraction of a second holding such a point and
    with no incumbent in the tree (measured), which is the case the tree alone cannot
    see. The solve is stopped at the pump: the assertion is on the deadline the pump is
    handed, not on what a wall-clock budget let the solve reach.
    """
    import discopt._relax.primal_heuristics as ph
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_ROOT_PUMP_IMPROVER_SHARE", "1" if on else "0")
    monkeypatch.setattr(S, "_root_pump_skip_enabled", lambda: False)
    stages: list[tuple[float, bool, float]] = []
    pumps: list[float] = []
    real_stage = S._finder_stage_deadline

    def stage(outer, held=False, **kw):
        got = real_stage(outer, held, **kw)
        stages.append((outer, held, got))
        return got

    def pump(*args, **kw):
        pumps.append(kw["deadline"])
        raise _AtThePump

    monkeypatch.setattr(S, "_finder_stage_deadline", stage)
    monkeypatch.setattr(ph, "round_and_fix", pump)
    with pytest.raises(_AtThePump):
        from_nl(str(_DATA / "wallfix.nl")).solve(time_limit=100.0, gap_tolerance=1e-4)

    assert len(stages) == 1 and len(pumps) == 1
    outer, held, got = stages[0]
    assert held, "the solve held a heuristics-first point and the stage did not know"
    assert pumps[0] == got, "the pump ran on another deadline than the stage's"
    if on:
        # The share is of what was left at the stage, so well over half is withheld.
        assert outer - got > 50.0
    else:
        assert got == outer


# --------------------------------------------------------------------------- #
# The static ratchet                                                          #
# --------------------------------------------------------------------------- #

#: Names that carry a role-1 (caller-owned) wall budget.
_ROLE1_NAMES = frozenset(
    {
        "time_limit",
        "total_time_limit",
        "time_budget",
        "remaining",
        "_remaining",
        "_remaining_tl",
        "_outer_budget",
        "_node_remaining",
        "_root_remaining",
        "_probe_remaining",
        "_ms_remaining",
        "_hg_remaining",
        "outer_deadline",
    }
)

#: Calls that RETURN a role-1 remaining budget. A carve off one of these is a
#: role-1 carve even though no whitelisted Name appears — ``0.5 *
#: _remaining_budget()`` is a ``Call``, not a ``Name``, and the allowlist alone
#: never sees it.
_ROLE1_CALLS = frozenset({"_remaining_budget", "_fb_left", "_remaining", "_remaining_budget_s"})

#: Clock reads. ``deadline - time.perf_counter()`` is a role-1 remaining budget
#: spelled as a subtraction, which is how the helper this PR itself deleted
#: (``_heur_stage_deadline``) carved ``share * (_deadline - _now)`` straight past
#: the first version of this scan.
_CLOCK_FUNCS = frozenset({"perf_counter", "monotonic", "_now"})

#: Calls that saturate their argument (#1153).
_SATURATING = frozenset({"saturate_role2", "_role2_saturate"})

#: Calls that return their argument unchanged (or a no-clock value); a carve
#: wrapped in one of these is bounded exactly when the carve inside it is.
#:
#: ``_role2_slice`` joined the family with #1187. It is the ``time_limit``-valued
#: sibling of the other three — a nested ``solve_model``'s budget parameter has no
#: ``None``/``math.inf`` spelling, so its no-clock value is the caller's own
#: ``time_limit``. That makes it *more* bounded than ``_role2_horizon``, which is
#: already listed and whose no-clock value is ``math.inf``; either way the
#: ``deterministic`` regime is not what #1153's saturation rule is about, and the
#: carve to judge is the one inside the wrapper.
_PASSTHROUGH = frozenset({"_role2_budget", "_role2_deadline", "_role2_horizon", "_role2_slice"})


def _is_clock_read(node: ast.AST) -> bool:
    """``time.perf_counter()`` / ``time.monotonic()`` / the ``_now()`` seam."""
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr in _CLOCK_FUNCS
    return isinstance(f, ast.Name) and f.id in _CLOCK_FUNCS


def _carries_role1(node: ast.AST) -> bool:
    """Does this expression carry a role-1 (caller-owned) remaining budget?

    Three spellings, all of which occur in this package and only the first of
    which a name allowlist can see:

    * a whitelisted **name** — ``time_limit``, ``remaining``, …;
    * a **call** that returns one — ``_remaining_budget()``;
    * a **subtraction** of a clock read from a deadline — ``_deadline - _now``,
      ``deadline - time.perf_counter()``.

    The third is not hypothetical: the helper this PR deleted
    (``_heur_stage_deadline``) carved ``share * (_deadline - _now)``, an
    unsaturated role-2 carve, and the first version of this scan reported it
    clean. The ratchet must see the defect its own PR introduced.
    """
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and n.id in _ROLE1_NAMES:
            return True
        if isinstance(n, ast.Call):
            f = n.func
            name = (
                f.id
                if isinstance(f, ast.Name)
                else (f.attr if isinstance(f, ast.Attribute) else "")
            )
            if name in _ROLE1_CALLS:
                return True
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub):
            if _is_clock_read(n.right) or (
                isinstance(n.right, ast.Name) and "deadline" in n.right.id.lower()
            ):
                return True
            if isinstance(n.left, ast.Name) and "deadline" in n.left.id.lower():
                return True
    return False


def _bounded(node: ast.AST) -> bool:
    """Is this expression bounded above by a constant?

    ``min`` needs one bounded argument, ``max`` needs all of them, an ALL-CAPS
    name is a module constant, and arithmetic is bounded when both sides are.
    Everything else — a call whose value this cannot see, an attribute, a plain
    lower-case name — is treated as unbounded, so the ratchet errs toward
    *reporting* a site rather than toward silence.
    """
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.Name):
        return node.id.lstrip("_").isupper()
    if isinstance(node, ast.Call):
        func = node.func
        name = (
            func.id
            if isinstance(func, ast.Name)
            else (func.attr if isinstance(func, ast.Attribute) else "")
        )
        if name in _SATURATING:
            return True
        if name in _PASSTHROUGH:
            return bool(node.args) and _bounded(node.args[0])
        if name == "min":
            return any(_bounded(a) for a in node.args)
        if name == "max":
            return bool(node.args) and all(_bounded(a) for a in node.args)
        if name in ("float", "abs"):
            return all(_bounded(a) for a in node.args)
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div, ast.Add, ast.Sub)):
        return _bounded(node.left) and _bounded(node.right)
    if isinstance(node, ast.IfExp):
        return _bounded(node.body) and _bounded(node.orelse)
    return False


def _scan() -> dict[tuple[str, str], int]:
    """Every carve of a role-1 budget that is NOT bounded above by a constant,
    **counted per key**.

    A set keyed on ``(path, first source line)`` is not enough, and the gap is the
    one this ratchet exists to close. Several recorded lines are generic prefixes
    of a widened multi-line expression — ``deadline=min(``, ``_route_budget =
    max(``, ``float(time_limit)`` — so a NEW unbounded carve whose widened
    expression happens to start with the same text is absorbed by the existing
    entry and reported clean, while ``test_recorded_carves_still_exist`` also
    stays green because the recorded line is still there. Verified by injecting
    such a carve into ``solve_model``: the set-based scan reported nothing.

    Counting closes it: a second site landing on a recorded line takes the count
    from 1 to 2 and fails against the pinned count in :data:`KNOWN`.
    """
    found: dict[tuple[str, str], int] = {}
    for root, dirs, files in os.walk(_PKG):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = Path(root) / f
            src = path.read_text().splitlines()
            # Deliberately unguarded: a file that will not parse must fail loudly
            # rather than be skipped into an "all clear" (CLAUDE.md §7).
            tree = ast.parse("\n".join(src), filename=str(path))
            parents: dict[ast.AST, ast.AST] = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    parents[child] = node
            seen: set[int] = set()
            for node in ast.walk(tree):
                if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Mult, ast.Div)):
                    continue
                if not _carries_role1(node):
                    continue
                # Widen to the whole value expression: ``0.25 * time_limit`` is
                # bounded when it sits inside ``min(..., 30.0)``, and judging the
                # product alone would report every capped site in the package.
                top: ast.AST = node
                while (
                    top in parents
                    and isinstance(parents[top], ast.expr)
                    and not isinstance(parents[top], (ast.Compare, ast.BoolOp))
                ):
                    top = parents[top]
                if top.lineno in seen:
                    continue
                seen.add(top.lineno)
                if _bounded(top):
                    continue
                key = (str(path.relative_to(_PKG)), src[top.lineno - 1].strip())
                found[key] = found.get(key, 0) + 1
    return found


# (module-relative path, source line, count, why it is not an unsaturated role-2
# carve). The COUNT is load-bearing: see ``_scan``. Every entry is 1 today; a new
# carve colliding with one of the generic recorded prefixes would make it 2 and
# fail, which a set-keyed ratchet missed entirely.
#
# ``split``   the value is a division of the caller's own role-1 budget between
#             two consumers, not a work allowance — growing with ``time_limit``
#             is the whole point.
# ``derived`` the multiplicand is itself already bounded (by a constant, by a
#             caller, or by a cap on the very next line), so the product is too;
#             the scanner cannot see across that boundary.
# ``counted`` the wall figure is a secondary bound; a deterministic count is the
#             real one.
KNOWN: tuple[tuple[str, str, int, str], ...] = (
    (
        "_boolean_elimination.py",
        "deadline = t0 + budget_fraction * float(time_limit)",
        1,
        "split",  # exact Boolean route: the solve's limit split between it and the fallback
    ),
    (
        "_lp_dive.py",
        "return max(1, int((deadline - time.perf_counter()) * 1000.0))",
        1,
        "derived",  # #2491: ms conversion of lp_dive's deadline (_LP_DIVE_FRAC of the rest)
    ),
    (
        "_lp_dive.py",
        "budget = time.perf_counter() + 0.25 * max(0.0, deadline - time.perf_counter())",
        1,
        # #2595: the OBBT presolve's stop, a quarter of the OBBT round's deadline,
        # itself inside the dive's (saturated concurrent window, or _LP_DIVE_FRAC);
        # past it the round probes the unreduced LP, same column extremes.
        "derived",
    ),
    (
        "_lp_dive.py",
        "obbt_deadline = t + 0.5 * max(deadline - t, 0.0)",
        1,
        # #2595: half of the refuter's deadline (its share of the dive's own
        # deadline, above) for the assignment's OBBT round, the rest for branching.
        "derived",
    ),
    (
        "_relax/primal_heuristics.py",
        "_t_entry + float(time_budget) * (0.25 if _phase_split else 1.0)",
        1,
        "split",  # #2491 subnlp: its caller's slice split between refutation and NLP
    ),
    (
        "_relax/primal_heuristics.py",
        "budget = (float(deadline) - _now()) / rounds_left",
        1,
        "split",  # #2491 oa_rounding: its own deadline shared by its remaining rounds
    ),
    (
        "solver.py",
        "ext_until = (t0 if solve_t0 is None else float(solve_t0)) + _HEUR_FIRST_EXT_END * float(",
        1,
        "split",  # #2491 second pass ends by 0.7 of the solve's limit; its length is capped (ext)
    ),
    (
        "_early_primal.py",
        "bp_deadline = now + 0.5 * max(0.0, deadline - now)",
        1,
        "derived",  # #2493: ``deadline`` is the early pass's, already min(5 s, 10% of the limit)
    ),
    (
        "_relax/primal_heuristics.py",
        "budget = (float(deadline) - _now()) / (len(starts) - k)",
        1,
        "split",  # #2469 linear_rounding: its own deadline shared by its two sub-NLP starts
    ),
    (
        "solver.py",
        "start_deadline = min(deadline, now + _HEUR_FIRST_START_FRAC * (deadline - now))",
        1,
        # #2492: the heuristics-first shared start after a first-scheduled LP pump;
        # ``deadline`` is ``t0 + budget`` with ``budget`` capped at ``_HEUR_FIRST_CAP_S``
        "derived",
    ),
    (
        "_relax/root_reduce.py",
        "obbt_budget = remaining * float(obbt_stage_frac)",
        1,
        "derived",  # ``remaining`` descends from the (saturated) root-fixpoint grant
    ),
    (
        "modeling/core.py",
        "_fb_reserve = 0.35 * _remaining_tl",
        1,
        "split",  # the #844 fallback's share of the caller's budget
    ),
    (
        "modeling/core.py",
        "_kept_back = (_time.perf_counter() - _t_solve0 - _prework_s) + min(",
        1,
        # #2723: the time kept back for the work after the search, min(4 measured
        # per-variable passes, 5% of the limit) -- it stops growing at the measurement.
        "split",
    ),
    (
        "modeling/core.py",
        "_kept = min(_EPILOGUE_RESERVE_PASSES * _declared_pass_s, 0.05 * float(time_limit))",
        1,
        # #2610: the same reserve, taken off the limit of a class the Rust crate solves.
        "split",
    ),
    (
        "modeling/core.py",
        "_repair_reserve = min(",
        1,
        # #2921: the time kept back for the repair of the point, min(20 us a nonzero of
        # the Jacobian, 5% of the limit) -- it stops growing at the size of the model.
        "split",
    ),
    (
        "solver.py",
        "deadline = min(deadline, now + _KERNEL_SEED_BUDGET_FRAC * (float(outer_deadline) - now))",
        1,
        "derived",  # #2421: ``deadline`` is already ``now + _NATIVE_SEED_HEURISTIC_S`` (12 s)
    ),
    (
        "solver.py",
        "and time.perf_counter() - t_run > 0.5 * (t_start + float(time_limit) - t_run)",
        1,
        # #2892: a test on a run that has ended, not a grant: did it use at least half of
        # the time it had, so that its result is reported instead of a tree on the rest.
        "split",
    ),
    (
        "solver.py",
        "< _KERNEL_SUBLEVEL_SEARCH_MIN_LEFT * float(time_limit)",
        1,
        # #2610: a start condition, not a grant: under half the limit left, the open-box
        # seed search is skipped and the Python tree keeps the time.
        "split",
    ),
    (
        "solver.py",
        "_bound_reserve = min(float(rr_reserve_s), 0.5 * remaining)",
        1,
        "derived",  # ``rr_reserve_s`` <= ``_ROOT_FALLBACK_RESERVE_S`` (3 s)
    ),
    (
        "solver.py",
        "per_solve_limit = max(0.05, time_limit / (2 * len(candidate_var_indices) + 1))",
        1,
        "split",  # divides the helper's own budget across its candidate variables
    ),
    (
        "solver.py",
        "_route_budget = max(",
        1,
        "split",  # the auto-routed sub-solver's own role-1 budget
    ),
    (
        "solver.py",
        "deadline=min(",
        1,
        "derived",  # an absolute deadline; the duration inside ceilings at 15 s
    ),
    (
        "solver.py",
        "self.budget = (_ROUND_TIME_FRAC if frac is None else float(frac)) * float(time_limit)",
        1,
        "counted",  # ``_ROUND_ATTEMPT_CAP`` (64) is the real bound
    ),
    (
        "solvers/amp.py",
        "iter_budget = remaining / horizon",
        1,
        "derived",  # capped at 60 s by the ``return min(...)`` on the next line
    ),
    (
        "solver.py",
        "return min(",
        1,
        # ``_finder_stage_deadline``: the stage cap itself (#1153, #2566). A share of the
        # caller's remaining budget, and therefore a carve — but one that is
        # min'd against the role-1 deadline, so it can only ever REDUCE a stage's
        # clock, never grant work that grows with ``time_limit``. Recorded rather
        # than hidden: an earlier revision passed this scan only because the
        # variable was named ``outer_deadline`` instead of a whitelisted name,
        # which is the ratchet going blind to its own author.
        "split",
    ),
    (
        "solvers/oa.py",
        "budget = remaining * _MASTER_NO_INCUMBENT_BUDGET_FRAC",
        1,
        "split",  # the OA master's share of the caller's budget
    ),
    (
        "solvers/oa.py",
        "<= _MASTER_PRIMAL_TRIGGER_LATEST_SHARE * float(time_limit)",
        1,
        # #2432: the LP/NLP-BB master-point primal phase may start only inside the
        # first quarter of the caller's budget, so the restarted tree keeps the rest.
        # A division of the role-1 budget between the first tree and the phase.
        "split",
    ),
    (
        "solvers/oa.py",
        "budget = _HIGHS_PRIMAL_PHASE_SHARE * max(",
        1,
        # #2470: the LP/NLP-BB HiGHS primal phase's share of what is left at its
        # trigger, against the in-house tree's. A division of the role-1 budget
        # between two engines on one master, like the #2432 phase's share; a
        # constant ceiling would starve it on long runs, where its incumbents
        # matter most. Off under ``deterministic``.
        "split",
    ),
    (
        "solvers/oa.py",
        "if time.perf_counter() - t_start >= _HIGHS_PRIMAL_PHASE_TRIGGER_SHARE * float(",
        1,
        # #2470: the same phase starts once the in-house tree has had a fifth of the
        # caller's budget. A division of the role-1 budget, like the #2432 trigger's
        # latest start above.
        "split",
    ),
    (
        "solvers/oa.py",
        "<= _PLAIN_FINISH_TRIGGER_LATEST_SHARE * float(time_limit)",
        1,
        # #2895: the lazy tree hands its master to the plain MILP rounds only inside the
        # first half of the caller's budget, like the #2432 trigger above. A gate on
        # when, not a grant of work. Off under ``deterministic``.
        "split",
    ),
    (
        "solvers/oa.py",
        "nlp_reserve = _PLAIN_FINISH_NLP_RESERVE_SHARE * max(deadline - time.perf_counter(), 0.0)",
        1,
        # #2895: what a plain MILP round leaves for the fixed NLPs of its own points. A
        # division of the role-1 budget inside one phase: it grows no preprocessing.
        "split",
    ),
    (
        "solvers/oa.py",
        "share = _MASTER_PRIMAL_FALLBACK_SHARE * max(1.0 - elapsed / float(time_limit), 0.0)",
        1,
        # #2881: the #2432 phase as the #2470 phase's fallback, its share of what is
        # left against the in-house tree's. A division of the role-1 budget between two
        # engines on one master, like the two phases above: it runs only while there is
        # no incumbent and stops at the first one, and its private rows never reach the
        # tree, so a larger grant does not slow the tree's nodes. Off under
        # ``deterministic``.
        "split",
    ),
    (
        "solvers/oa.py",
        "deadline=time.perf_counter() + share * float(time_limit),",
        1,
        "split",  # #2881: the same share, turned into the phase's deadline
    ),
    (
        "solvers/oa.py",
        "deadline=min(",
        1,
        # #2432: the same phase's stop, ``min(wall, now + 0.4 * time_limit)``: the
        # phase's share of the caller's budget against the restarted tree's, like the
        # OA master's share above. Recorded as a #912 residual too (the node budget
        # per round doubles, so the share, not the round count, bounds the work).
        "split",
    ),
    (
        "solvers/_root_presolve.py",
        "return max(1, int(1000.0 * (deadline - time.perf_counter())))",
        1,
        # #1929 ``fbbt_budget_ms``: ALL of the time left before the caller's
        # deadline, in the Rust FBBT binding's milliseconds. The ``1000.0 *`` is a
        # unit conversion, not a fraction; the "split" is the whole role-1 budget.
        "split",
    ),
)

_KNOWN_COUNT = {(p, s): n for p, s, n, _ in KNOWN}
_KNOWN_KEYS = set(_KNOWN_COUNT)


@pytest.mark.unit
def test_no_unsaturated_role2_carve():
    """A role-2 sub-budget must saturate, or be recorded as not being one."""
    found = _scan()
    assert found, "the scanner matched nothing — it has stopped working (CLAUDE.md §6)"
    new = sorted(
        (path, line) for (path, line), n in found.items() if n > _KNOWN_COUNT.get((path, line), 0)
    )
    assert not new, (
        "unsaturated role-2 wall carve(s) — #1153.\n"
        "A sub-budget carved as a fraction of the caller's ``time_limit`` must\n"
        "stop growing at some point, or a bigger budget buys more preprocessing\n"
        "instead of more search and the answer gets WORSE (nvs19: 30 s ->\n"
        "-1098.2 over 38403 nodes, 60 s -> -1001.2 over 7619). Wrap it in\n"
        "``solver_tuning.saturate_role2(seconds, frac)``, give it a constant\n"
        "``min(...)`` ceiling, or record it in KNOWN with a category.\n"
        "(A line already in KNOWN is reported when a SECOND site lands on the same\n"
        "text — bump its recorded count only if the new site is genuinely exempt.)\n\n"
        + "\n".join(f"  {p}: {s}" for p, s in new)
    )


@pytest.mark.unit
def test_recorded_carves_still_exist():
    """The ratchet must not rot into stale bookkeeping."""
    stale = sorted(_KNOWN_KEYS - set(_scan()))
    assert not stale, "KNOWN lists carve(s) that no longer exist — remove them:\n" + "\n".join(
        f"  {p}: {s}" for p, s in stale
    )


@pytest.mark.unit
def test_the_saturated_sites_stay_saturated():
    """The carves #1153 saturated must keep their wrapper.

    Dropping one is invisible to the ratchet above: the line text would change,
    the author would re-record it in KNOWN, and both tests would pass while the
    coupling came back. So the count is pinned here.
    """
    sites = []
    for path in sorted(_PKG.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            # AST, not a line grep: prose mentioning ``saturate_role2(`` inside a
            # docstring is not a call site, and this file's own doctrine is that
            # an instrument must measure what it claims to.
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = (
                f.id
                if isinstance(f, ast.Name)
                else (f.attr if isinstance(f, ast.Attribute) else "")
            )
            if name in _SATURATING:
                sites.append(f"{path.relative_to(_PKG)}:{node.lineno}")
    # A FLOOR, not an equality. Equality fails in both directions — including the
    # one this file's own ratchet tells an author to take, "wrap the new carve in
    # saturate_role2" — and the message would then explain only the other case.
    # Removing a wrapper is the regression; adding one is the fix.
    assert len(sites) >= 6, (
        f"the #1153 saturation count DROPPED to {len(sites)} call sites (floor 6). "
        "A carve went back to tracking the caller's budget; adding sites is fine "
        "and does not fail here.\n" + "\n".join(f"  {s}" for s in sites)
    )


# --------------------------------------------------------------------------- #
# The behavioural gate                                                        #
# --------------------------------------------------------------------------- #

#: ``tspn10``: its root pump took the budget the search needed (#1153, #2566).
#: ``heatexch_gen2``, the other instance of that kind, is in the panel of the crate route only.
#: On the older routes its points are found by chance: undercover starts from a relaxation that
#: the clock stops, and the best point came from one stopped early (#2928).
#: :func:`test_heatexch_gen2_keeps_a_good_point_with_a_long_budget` holds them to less.
_PANEL = ("tspn10", "tspn12")

#: A ladder for the general property, over the budgets where #1153's harm lives.
_LADDER = (5.0, 10.0, 20.0)


def _solve(path: Path, tl: float):
    """``(objective, better_is_lower)`` — the sense read from the model, never assumed."""
    model = from_nl(str(path))
    result = model.solve(time_limit=tl, gap_tolerance=1e-4)
    sense = getattr(getattr(model, "_objective", None), "sense", None)
    return result.objective, sense is None or sense is ObjectiveSense.MINIMIZE


def _worse(a: float | None, b: float | None, minimize: bool) -> bool:
    """Did quality fall going from ``a`` to ``b``, in this model's own sense?

    Hardcoding ``b > a`` reads a MAXIMIZE instance exactly backwards — real
    regressions pass and improvements fail — and nothing else in the panel would
    catch it, because every instance in the seed list happens to minimize today.
    """
    if a is None:
        return False
    if b is None:
        return True
    tol = 1e-6 * max(1.0, abs(a))
    return (b > a + tol) if minimize else (b < a - tol)


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.skipif(not _DATA.is_dir(), reason="MINLPLib corpus not vendored")
@pytest.mark.usefixtures("other_routes")
def test_incumbent_quality_is_monotone_in_time_limit():
    """More budget must never yield a worse incumbent (#1153's gate), on the routes that
    have the root pump. :func:`test_quality_is_monotone_on_the_crate_route` is the default's.

    A statement about wall-clock budgets, so it is measured on them. The mechanism it
    guards is checked without a clock by ``test_root_pump_stage_grant`` and
    ``test_root_pump_is_capped_in_a_solve_that_already_holds_a_point``. A ``share``
    arm and a node-count test ran beside this one while #1153's
    ``DISCOPT_HEUR_ENTRY_SHARE`` existed; #2566 retired that flag, and the node count
    under a 5 s and a 10 s wall answered for the machine as much as for the code.
    """
    _assert_monotone(_PANEL, _LADDER)


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.requires_rust_solver
@pytest.mark.skipif(not _DATA.is_dir(), reason="MINLPLib corpus not vendored")
@pytest.mark.parametrize(
    "name, ladder",
    [(name, (2.5, 5.0, 10.0)) for name in _PANEL] + [("heatexch_gen2", (3.5, 7.0, 14.0))],
)
def test_quality_is_monotone_on_the_crate_route(name, ladder):
    """The same on the Rust crate, the default since #2610.

    ``heatexch_gen2`` got worse with time in 4 of 5 repeats while the clock said when the
    crate looks for a better point (#2928): a longer solve now begins with what a shorter
    one does."""
    _assert_monotone((name,), ladder)


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.skipif(not _DATA.is_dir(), reason="MINLPLib corpus not vendored")
@pytest.mark.parametrize(
    "route", [pytest.param("default", marks=pytest.mark.requires_rust_solver), "older"]
)
def test_heatexch_gen2_keeps_a_good_point_with_a_long_budget(route, request):
    """What holds of #1153 on its own instance on every route.

    A search without its share of the time has no point here, or 1032993. All 22 runs with
    20 s, on both routes, ended at 837121 or lower."""
    if route == "older":
        request.getfixturevalue("other_routes")
    objective, minimize = _solve(_DATA / "heatexch_gen2.nl", 20.0)
    assert minimize
    assert objective is not None and objective <= 900_000.0


@pytest.mark.parametrize("lucky", [False, True])
def test_only_a_repeated_loss_of_quality_counts(lucky, monkeypatch):
    """A longer solve that is worse each time fails the gate, one lucky short solve does not."""
    solves: list[float] = []

    def solve(path, tl):
        solves.append(tl)
        better = tl < 2.0 and (not lucky or solves.count(tl) == 1)
        return (1.0 if better else 2.0), True

    monkeypatch.setitem(globals(), "_solve", solve)
    monkeypatch.setitem(globals(), "_DATA", Path(__file__).parent)
    monkeypatch.setattr(Path, "exists", lambda self: True)
    if lucky:
        _assert_monotone(("any",), (1.0, 2.0))
        assert solves == [1.0, 2.0] * 2
    else:
        with pytest.raises(AssertionError, match="quality fell"):
            _assert_monotone(("any",), (1.0, 2.0))
        assert solves == [1.0, 2.0] * _REPEATS


#: How often a longer solve must be worse than the shorter one beside it. The first local
#: solve of ``heatexch_gen2`` takes 2.6 s on an idle machine and is cut at 3 s of the clock,
#: so on busy cores it ends elsewhere, and the search after it is another one. With 8 solves
#: at a time on 4 cores, 6 of 96 pairs had the better point at the shorter limit by chance.
_REPEATS = 3


def _assert_monotone(names: tuple[str, ...], ladder: tuple[float, ...]) -> None:
    comparisons = 0
    violations: list[str] = []
    for name in names:
        path = _DATA / f"{name}.nl"
        if not path.exists():
            continue
        rung = [(tl, *_solve(path, tl)) for tl in ladder]
        for (tl_a, obj_a, minimize), (tl_b, obj_b, _) in zip(rung, rung[1:]):
            if obj_a is None:
                continue  # nothing to be monotone about yet
            comparisons += 1
            pairs = [(obj_a, obj_b)]
            while _worse(*pairs[-1], minimize) and len(pairs) < _REPEATS:
                pairs.append((_solve(path, tl_a)[0], _solve(path, tl_b)[0]))
            if _worse(*pairs[-1], minimize):
                violations.append(f"{name}: {tl_a}s and {tl_b}s -> {pairs}")

    assert comparisons > 0, (
        "no instance produced an incumbent at two budgets — this test measured "
        "nothing (CLAUDE.md §6)"
    )
    assert not violations, (
        f"incumbent quality fell as the budget grew, over {comparisons} comparison(s):\n"
        + "\n".join(f"  {v}" for v in violations)
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
