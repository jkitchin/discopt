"""
Multi-start primal heuristics for MINLP.

Finds good feasible solutions by launching NLP solves from diverse starting
points. Includes a feasibility pump that rounds fractional integer variables
and re-solves the resulting NLP.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import itertools
import logging
import math
import os
import time
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeVar, cast

import numpy as np

from discopt._heuristic_ledger import attributed
from discopt._relax._numeric import EFFECTIVE_INF, row_bound_excess
from discopt._tape_nlp_evaluator import make_evaluator as cached_evaluator
from discopt._work_budget import EVAL, NLP_SOLVE, WorkBudget
from discopt.constants import DEFAULT_VARIABLE_BOUND

if TYPE_CHECKING:  # pragma: no cover - typing only
    # #75: annotation only. ``cached_evaluator`` above is now the backend
    # dispatcher, which keeps the jax import inside its fallback -- importing
    # ``_relax.nlp_evaluator`` here put JAX on every solve regardless of backend.
    from discopt._relax.nlp_evaluator import NLPEvaluator
from discopt.modeling.core import Model, VarType

# #843: the QUBO/Ising local-search primal moved to ``discopt.qubo_primal`` when
# it graduated default-ON — the seed's gate AND search must be JAX-free (they run
# on every solve now), and this module's import pulls the JAX evaluator stack.
# Re-exported here because callers/docs reference ``primal_heuristics.is_qubo`` /
# ``qubo_local_search``; ``solve_model`` imports the JAX-free module directly.
from discopt.qubo_primal import is_qubo, qubo_local_search  # noqa: F401
from discopt.solvers import NLPResult, SolveStatus, pounce_incumbent_options
from discopt.solvers._nlp_feasible_stop import (
    completion_options,
    first_point_budget,
    subnlp_lbfgs,
)
from discopt.solvers._nlp_hard_stop import stop_at_solve_deadline
from discopt.solvers._nlp_stall_stop import stop_when_stalled
from discopt.validation.feasibility import (
    SMALL_ROW_ABS_FLOOR,
    evaluator_box,
    feasible_distance_cap,
    improving_gradient_norms,
    jacobian_row_gradient_norms,
    recentred_rows_hold,
    screen_jacobian,
    verify_point,
)

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])


def _stops_at_solve_deadline(fn: _F) -> _F:
    """Arm the NLP hard stop at the live solve's deadline for one heuristic call (#2143).

    Every NLP the heuristic poses (through its ``backend`` or its own) then ends at
    ``solve_model``'s deadline instead of running past it on a ``max_wall_time``
    POUNCE overran (:mod:`discopt.solvers._nlp_hard_stop` has the measurements, and
    says when that deadline is earlier than the user's ``time_limit``).
    Only work past the solve's deadline is truncated, so a solve whose deadline
    never binds is unchanged. Outside ``solve_model`` it is a no-op.

    The same NLPs are ended when their rows stay violated without progress
    (:mod:`discopt.solvers._nlp_stall_stop`).
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with stop_at_solve_deadline(), stop_when_stalled():
            return fn(*args, **kwargs)

    return cast(_F, wrapper)


def _diving_key(args: tuple, kwargs: dict) -> str:
    """Ledger key of a :func:`diving` call: ``fractional_diving`` or ``objective_diving``."""
    return f"{kwargs.get('mode', 'fractional')}_diving"


def _now() -> float:
    """The single point where this module reads the wall clock (#950).

    Every deadline in these heuristics — the caller's absolute ``deadline`` and
    each heuristic's own per-call slice — is stamped and polled through this
    function, and every :class:`WorkBudget` built here is handed it as its
    ``clock``. In production it is :func:`time.perf_counter` and nothing else;
    the indirection is a *seam*, so a test of deadline-edge behaviour can pin
    the schedule it means to test instead of racing the machine.

    Why it is needed: a heuristic that stamps ``deadline = perf_counter() +
    slice`` and then polls it decides how much of the search runs from wall
    time, so a stall *outside* the process — an xdist worker descheduled on a
    loaded CI runner — changes what the code under test does. That is exactly
    how ``test_deadline_expiring_mid_round_truncates`` failed as
    ``assert 0 >= 2``: a 300 ms stall inside local branching's 250 ms slice
    retired the whole budget before the first sub-NLP, which is *correct*
    production behaviour (#912: never start a solve past the deadline) and
    indistinguishable from broken truncation logic. Tests monkeypatch this
    symbol; production code must never pass a clock of its own. A caller's
    absolute ``deadline`` argument is measured against this clock, so a test
    that replaces it must supply any ``deadline`` in the same time base (or,
    like the test above, none at all).
    """
    return time.perf_counter()


# Iteration cap for the *sub-NLP* solves inside the primal heuristics (issue #268).
# These solves only need an approximately feasible point (the heuristic then checks
# integrality + constraints and lets B&B certify); they do NOT need a tight optimum.
# Left uncapped, a single pump/local-search projection can grind to the backend's
# full iteration limit (one ex1263 solve hit ~1225 IPM iterations) and burn the
# wall-clock budget that the branch-and-bound search needs. A generous cap bounds
# the pathological cases while leaving normal projections (well under it) untouched;
# the caller can still override via ``ipopt_options``/``nlp_options``. Sound: a
# capped, unconverged point simply fails the feasibility check and yields no
# incumbent — it can never inject a wrong one (inject_incumbent re-verifies).
_HEURISTIC_NLP_MAX_ITER = 300


def _heuristic_nlp_options(caller_options: Optional[dict] = None) -> dict:
    """Base NLP options for a sub-solve in this module (#945).

    Every NLP solve here exists to produce a candidate **incumbent**, so every one
    of them takes :func:`discopt.solvers.pounce_incumbent_options`: the returned
    point has to lie inside the box the model declared, or the incumbent it becomes
    is not a solution of the model the user wrote. Ipopt's default
    ``bound_relax_factor`` relaxes every bound — including the slack bounds standing
    in for inequality rows — by ``1e-8*(1 + |bound|)``, and a squared row takes the
    square root of that: ``(x-3)^2 <= 0`` admits every ``x`` within 1e-4 of 3.
    Measured on the MindtPy constraint-qualification fixture, whose exact optimum is
    3.0, ``round_and_fix`` returned ``x = 2.9999`` and the default ``m.solve()``
    path certified it ``optimal`` with ``gap = 0.0``; with this seed the same run
    returns 2.999999998 (``scratchpad/issue945/heuristic_incumbent_box.py``).

    :func:`discopt.solvers.pounce_option_defaults` is deliberately **not** seeded
    here. The two halves are separable and only this one is wanted: its
    ``constr_viol_tol = 1e-8`` costs a 31%-worse incumbent and a looser bound on
    nvs05, entirely on its own (see the measurement in ``nlp_pounce.solve_nlp``).

    Routed through one helper rather than spelled at each call site so a seventh
    heuristic cannot silently keep Ipopt's default — the #940 lesson, one level up.
    Caller options are merged *after* the seed, so an explicit request still wins.
    """
    opts = pounce_incumbent_options()
    if caller_options:
        opts.update(caller_options)
    opts.setdefault("print_level", 0)
    opts.setdefault("max_iter", _HEURISTIC_NLP_MAX_ITER)
    return opts


# Wall-clock floor/cap for a single heuristic sub-NLP launched against a caller
# deadline (#966). ``solver.py`` already clamps the root relaxation exactly this
# way (``max(_DEADLINE_NODE_FLOOR_S, min(3.0, deadline - now))``); these give the
# primal heuristics the same contract, and ``continuous_multistart`` below has
# used the ``min(3.0, remaining)`` form since F4.
#
# WHY A CAP AND NOT JUST A POLL: the deadline polls in this module gate whether a
# solve *starts*, never how long it runs, so polling alone bounds the *number* of
# overshooting solves to one and says nothing about that one's duration. Measured
# on a 20 s budget, bchoco07/bchoco08/heatexch_gen3 ran 2.4–4.7 s past the
# deadline in every arm of the #966 panel (all three coupled flags ON and OFF
# alike, within ~0.5 s of each other — i.e. a default-configuration defect, not a
# flag effect), and a post-deadline stack sampler put 100 % of its 73 samples
# inside one ``nlp_pounce.solve_nlp`` call: 91.8 % reached from
# ``round_and_fix``, 8.2 % from ``integer_local_search``. An ITERATION cap
# (``_HEURISTIC_NLP_MAX_ITER``) is not a TIME cap — on the no-relaxation
# flowsheet class a single IPM iteration carrying an exact Hessian is itself
# seconds long.
#
# NOT A HARD GUARANTEE: POUNCE tests its own ``max_wall_time`` between IPM
# iterations, so one expensive iteration still overruns it (``diving`` below and
# ``test_f4_root_budget_gate`` both record the same observation). The cap turns
# an UNBOUNDED overrun into a roughly one-iteration one; entry gating (F4) and
# this duration cap are complementary, not alternatives.
_DEADLINE_NLP_FLOOR_S = 0.1
_DEADLINE_NLP_CAP_S = 3.0


def _deadline_wall_cap(deadline: Optional[float]) -> Optional[float]:
    """Wall-clock cap for one heuristic sub-NLP, derived from ``deadline``.

    Returns ``None`` when there is no finite deadline, so a caller that never
    passed one keeps its existing unclamped behaviour bit-for-bit. The floor
    keeps a just-expired deadline from handing the backend a zero/negative
    ``max_wall_time`` (whose meaning is backend-defined) — a solve started at the
    edge gets a small positive slice rather than an undefined one.

    This clamp is a role-2 gate by #912's definition — the caller's ``deadline``
    may be an hour away and it still cuts one sub-NLP off after 3 s of *wall*, so
    which iterate comes back is a function of machine speed — and it is **not**
    suppressed under ``deterministic``. That was tried and falsified (#1187,
    CLAUDE.md §4), and the arm is recorded here because it cost real time to rule
    out. After routing the RENS slice, ``clay0303hfsg`` still alternated its
    incumbent between 26669.109572842466 and 26669.109572842823 in step with the
    run's wall time, and a ``perf_counter``-caller trace pointed at a step this
    helper caps. Returning ``None`` here under the flag left the alternation
    *exactly* unchanged (…842466 at 67.8/67.3 s, …842823 at 64.1/64.0/64.7 s, five
    repetitions) at no measurable wall cost. The change did not ship: a fix with no
    measured effect is a hypothesis, not a fix.

    The real cause was one frame further out — the plan wave in
    :func:`one_hot_config_subnlp`, whose ``_WAVE_SOLVE_CAP`` the caller's slice
    never let it reach — and the trace had been misread because it resolved every
    read in this module to the ``_now`` seam's own frame rather than to the site
    that called it. This clamp stays recorded ``residual`` in
    ``test_912_wall_budget_inventory``'s carved-slice inventory: still a role-2
    gate, just not the one that was moving ``clay0303hfsg``.
    """
    if deadline is None or not np.isfinite(deadline):
        return None
    return max(_DEADLINE_NLP_FLOOR_S, min(_DEADLINE_NLP_CAP_S, float(deadline) - _now()))


# VOLUME-1 (docs/dev/nlp-solve-volume-2026-07-06.md) + ILS-DEFAULT
# (docs/dev/ils-default-validation-2026-07-06.md): the objective-improvement
# coordinate descent inside ``integer_local_search`` (``_objective_improve``) is
# the single dominant NLP-solve SOURCE on the easy-panel instances BARON solves
# sub-second — nvs06 runs 888 sub-NLP solves there (of 911 total), nvs08 779,
# ex1224 217 — and its measured incumbent-improvement HIT RATE is 0 % on every
# one of them (the incumbent is already found by the root multistart's first
# start). Left uncapped, the descent keeps re-sweeping ``int_idx × {±1,±2}``
# until its wall deadline (~9 s), issuing hundreds of no-op sub-NLPs. The cap
# limits the number of sub-NLP solves a single descent may issue to
# ``ils_solve_cap × n_int`` (a small multiple of the integer dimension — enough
# for a full first-improvement sweep or two, which is where any real gain lands,
# but not the hundreds-of-solves plateau). The value lives on
# :class:`~discopt.solver_tuning.SolverTuning` (``ils_solve_cap``, **default 2 =
# ON** as of ILS-DEFAULT, broad-validated on a held-out integer sample), with the
# legacy ``DISCOPT_ILS_SOLVE_CAP`` env var as its default source; set it to 0 to
# restore the old UNCAPPED behavior (the debugging escape hatch). Read per-solve
# via ``solver_tuning.current()`` so it is per-``Model`` and thread-safe. Sound:
# capping this descent only ever *weakens* the incumbent it might find (the
# descent injects sub-NLP-verified points that B&B still re-verifies), and it
# never touches the dual bound or the certificate.


@dataclass
class MultiStartResult:
    """Result of multi-start NLP solving."""

    best_objective: Optional[float] = None
    best_solution: Optional[np.ndarray] = None
    n_starts: int = 0
    n_feasible: int = 0
    n_integer_feasible: int = 0
    all_objectives: list[float] = field(default_factory=list)


def _is_free_integer(v, model: Model) -> bool:
    """True when *v* is an integer/binary column a heuristic may round, fix or
    move on its own -- i.e. not an implied-integer lifted aux (see
    :func:`_get_integer_mask`). The one predicate every integer-fixing site here
    uses, so the mask and the bound pinning cannot disagree.

    Scope on the default path (``DISCOPT_LIFT_AFFINE_MONOMIALS`` ON): EVERY #1544
    INTEGER aux, not only the ones the translated-monomial lift creates -- the
    lifter records any ``integer=True`` aux, including those main's cancellation /
    term-limit path makes. ``=0`` is the documented opt-out and restores pre-#1588
    main exactly (nothing recorded, every INTEGER column free), so the flag A/Bs
    the lift and this handling together.

    Measured on its own (#1593): every corpus row whose reformulation makes a
    #1544 INTEGER aux (33 rows: in-repo corpus as written and under 1e3 / 1e6
    translations), this predicate vs main's, lift ON, 20 s, 2 interleaved reps:
    false certificates 0 / 0, unverifiable points 0 / 0, 37 ``minlplib.solu``
    checks; certified 19 vs 18 (ex1221@1e6 certifies in 3.3 s, uncertified at 20 s
    before); faster certificates on nvs09 (both shifts) and ex1225@1e6; better
    incumbents on nvs01@1e6, nvs05@1e3 and nvs05@1e6; total wall 990 vs 1065 s.
    Worse: ex1224 / st_e29 at 1e6 (still certified, 17 vs 5 nodes), hda@1e6's
    bound, and nvs06@1e6, which stops at node 1 with bound -20710 (vs 1.30). That
    last one is double-precision cancellation in the expanded 1e6-translated
    objective (an ILS point whose reformulated objective is garbage closes the
    gap; the #1383 reconciliation withdraws the certificate), the class
    ``DISCOPT_RECENTRE`` removes: with it on, nvs06@1e6 certifies 1.77031 in 5
    nodes."""
    if v.var_type not in (VarType.BINARY, VarType.INTEGER):
        return False
    from discopt._relax.factorable_reform import _lift_affine_monomials_enabled

    if not _lift_affine_monomials_enabled():
        return True
    implied = getattr(model, "_implied_integer_auxes", None)
    return not (implied and v.name in implied)


def _get_integer_mask(model: Model) -> np.ndarray:
    """Return a boolean mask over the flat variable vector: True where integer/binary.

    A lifted aux in ``model._implied_integer_auxes`` is excluded. It is typed
    INTEGER only because its exact defining equality ``w == a*x + b`` (integral
    ``a``, ``b`` over integer ``x``) makes it integral, so its value is implied by
    the integer columns it is defined by. Treated as a free integer, every
    heuristic here breaks on it: rounding or fixing ``x`` and ``w`` separately
    violates the equality, and a unit lattice move on either one alone leaves
    the row violated by ``|a|``. Measured on nvs22 under a 1e3 translation with
    ``DISCOPT_LIFT_AFFINE_MONOMIALS`` on (three such auxes): no incumbent in 20 s,
    integer local search spending 13,946 evaluations for 25 sub-NLP solves; with
    the auxes left to the continuous repair it finds 7.40348 (#1588 review). The
    point a heuristic returns is still checked against every constraint, including
    the defining equality, so the aux is integral to the feasibility tolerance.
    """
    from discopt._relax.model_utils import flat_column_flags

    return flat_column_flags(model._variables, lambda v: _is_free_integer(v, model))


def _get_variable_bounds(model: Model) -> tuple[np.ndarray, np.ndarray]:
    """Return (lb, ub) flat arrays for all variables (#2723: one shared helper)."""
    from discopt._relax.model_utils import flat_bounds_of

    if not model._variables:
        # The concatenation this replaced raised on an empty model; keep it loud.
        raise ValueError("need at least one array to concatenate")
    return flat_bounds_of(model._variables)


def _generate_starts(
    lb: np.ndarray,
    ub: np.ndarray,
    n_starts: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate diverse starting points within bounds.

    Uses stratified random sampling: divide [0, 1] into n_starts strata along
    each dimension and sample uniformly within each stratum, then scale to
    [lb, ub]. This gives better coverage than pure uniform random.
    """
    n = len(lb)
    # Clip infinite bounds for sampling purposes
    lb_safe = np.clip(lb, -1e6, 1e6)
    ub_safe = np.clip(ub, -1e6, 1e6)

    # Stratified sampling along a single axis with random permutation
    starts = np.empty((n_starts, n), dtype=np.float64)
    for j in range(n):
        # Divide [0,1] into n_starts strata, sample within each
        strata = (np.arange(n_starts) + rng.uniform(size=n_starts)) / n_starts
        rng.shuffle(strata)
        starts[:, j] = lb_safe[j] + strata * (ub_safe[j] - lb_safe[j])

    return starts


def _is_nlp_feasible(result: NLPResult) -> bool:
    """Check whether an NLP result represents a feasible solution."""
    return result.status in (SolveStatus.OPTIMAL,) and result.x is not None


# Statuses ``round_and_fix`` accepts from its fix-and-solve round.
#
# TIME_LIMIT is in the set *because* the pump now caps each projection from the
# caller's deadline (``_deadline_wall_cap``): a cap whose own time-limited points
# are then thrown away would trade the overshoot for a lost incumbent, which is
# not an improvement — it is a different regression. ``nlp_ipopt``'s status map
# turns Ipopt −5 ``Maximum_WallTime_Exceeded`` into exactly this status, so this
# is the status a clamped solve actually returns (verified, not assumed).
#
# ITERATION_LIMIT is deliberately NOT in the set, and #1435 measured why adding
# it is not the fix it looks like: that hypothesis was that the round-2
# projection's ITERATION_LIMIT iterate on ``heatexch_gen2`` was a feasible point
# being discarded unchecked. Admitting it (3 reps, ``time_limit=10``) left the
# instance with no incumbent 3/3 — the iterate is genuinely infeasible, so the
# widening buys a ``_check_constraint_feasibility`` call and nothing else. The
# real mechanism was that the objective projection is the wrong projection; see
# ``_repair_to_feasible``.
#
# Trusting a non-converged point here is sound ONLY because the pump re-verifies
# it independently of the status immediately below — ``_is_integer_feasible``
# after snapping the pinned integers, then ``_check_constraint_feasibility`` on
# the real constraint bodies — and ``inject_incumbent`` enforces strict
# improvement on top. That is the same footing on which ``subnlp`` and
# ``_solve_root_node_multistart`` already accept ITERATION_LIMIT. The status is
# a hint about convergence, never the feasibility evidence.
#
# Deliberately NOT folded into ``_is_nlp_feasible``: that gate is shared with
# call sites where no such re-verification follows, and widening it there would
# be weakening a check rather than relocating one.
_PUMP_ACCEPT_STATUSES = (SolveStatus.OPTIMAL, SolveStatus.TIME_LIMIT)

# Statuses whose iterate ``round_and_fix`` keeps IN RESERVE (#2957): never a
# round's candidate, so the repair below still runs, and returned only when the
# pump would otherwise return ``None``. #1435 is why ITERATION_LIMIT is not in
# ``_PUMP_ACCEPT_STATUSES``: promoting it there skips the repair, which on the
# #2957 lb=0 variant found 0.1600000001 where the iterate held 0.160604. Kept
# only after :func:`_reserve_pump_point` verifies it.
_PUMP_RESERVE_STATUSES = (SolveStatus.ITERATION_LIMIT,)


def _is_integer_feasible(
    x: np.ndarray,
    int_mask: np.ndarray,
    tol: float = 1e-5,
) -> bool:
    """Check if integer variables are within tolerance of integer values."""
    if not np.any(int_mask):
        return True
    frac = np.abs(x[int_mask] - np.round(x[int_mask]))
    return bool(np.all(frac <= tol))


class MultiStartNLP:
    """Multi-start NLP solver for finding good feasible solutions.

    Generates diverse starting points and solves an NLP from each.
    Tracks the best feasible (and integer-feasible) solution found.
    """

    def __init__(
        self,
        model: Model,
        n_starts: int = 64,
        seed: int = 42,
    ) -> None:
        self._model = model
        self._n_starts = n_starts
        self._seed = seed

    def solve(
        self,
        ipopt_options: Optional[dict] = None,
        backend: Optional[Callable] = None,
    ) -> MultiStartResult:
        """Run multi-start NLP solving.

        Args:
            ipopt_options: Options passed to the NLP backend (e.g. max_iter, tol).
            backend: ``solve_nlp(evaluator, x0, options=...)`` callable. If None,
                resolves to ``get_nlp_solver("auto")``
                (POUNCE-preferred, falling back to cyipopt).

        Returns:
            MultiStartResult with best solution and statistics.
        """
        model = self._model
        evaluator = cached_evaluator(model)
        lb, ub = evaluator.variable_bounds
        int_mask = _get_integer_mask(model)
        has_integers = np.any(int_mask)

        rng = np.random.default_rng(self._seed)
        starts = _generate_starts(lb, ub, self._n_starts, rng)

        opts = _heuristic_nlp_options(ipopt_options)
        if backend is None:
            from discopt.solvers.nlp_backend import get_nlp_solver

            backend = get_nlp_solver("auto")

        result = MultiStartResult(n_starts=self._n_starts)
        best_obj = float("inf")

        for i in range(self._n_starts):
            x0 = starts[i]
            nlp_result = backend(evaluator, x0, options=opts)
            if not _is_nlp_feasible(nlp_result):
                continue

            result.n_feasible += 1
            assert nlp_result.objective is not None
            assert nlp_result.x is not None

            int_feas = _is_integer_feasible(nlp_result.x, int_mask)
            if int_feas:
                result.n_integer_feasible += 1

            result.all_objectives.append(nlp_result.objective)

            # For MINLP, only update incumbent if integer-feasible
            if has_integers and not int_feas:
                continue

            if nlp_result.objective < best_obj:
                best_obj = nlp_result.objective
                result.best_objective = nlp_result.objective
                result.best_solution = nlp_result.x.copy()

        return result


def trivial_primal_enabled() -> bool:
    """``DISCOPT_TRIVIAL_PRIMAL`` gate (#2436), read at call time. Default ON; ``=0``
    opts out. See :func:`trivial_points`."""
    return os.environ.get("DISCOPT_TRIVIAL_PRIMAL", "1").strip() != "0"


def trivial_points(
    lb: np.ndarray, ub: np.ndarray, int_mask: Optional[np.ndarray] = None
) -> list[np.ndarray]:
    """Candidate points that cost nothing to try (#2436): zero, the lower bounds and
    the upper bounds, each clipped to the box ``[lb, ub]``.

    This is the point set of SCIP's ``trivial`` heuristic without its lock points
    (:cite:t:`Achterberg2007`): on the 43 integer instances of #2436 where discopt found
    no point in 30 s, ``trivial`` was SCIP's first finder on 4 (``autocorr_bern*``), all
    with the zero point, and the zero/lower/upper probe on all 43 passed only those 4.

    Per coordinate: zero is clipped to the box; an infinite lower (upper) bound falls
    back to the finite other bound, else zero, as SCIP does; a bound at or beyond
    ``DEFAULT_VARIABLE_BOUND`` counts as infinite. Integer coordinates are
    rounded into ``[ceil(lb), floor(ub)]``. Duplicates are dropped, so a nonnegative box
    yields zero and the lower-bound point once. These are only CANDIDATES: every caller
    verifies a point against the model before it may become an incumbent.
    """
    lb = np.asarray(lb, dtype=np.float64).ravel()
    ub = np.asarray(ub, dtype=np.float64).ravel()
    # The default box ``DEFAULT_VARIABLE_BOUND = 9.999e19`` (and the LP layer's 1e20
    # sentinel) means "no bound": a point on it is not a candidate (#1678's
    # ``max_free`` put ``x = 9.999e19`` on the corner and the false-primal guard
    # withheld it as an error).
    fin_lb = np.isfinite(lb) & (lb > -DEFAULT_VARIABLE_BOUND)
    fin_ub = np.isfinite(ub) & (ub < DEFAULT_VARIABLE_BOUND)
    zero = np.zeros_like(lb)
    lo = np.where(fin_lb, lb, np.where(fin_ub, ub, 0.0))
    hi = np.where(fin_ub, ub, np.where(fin_lb, lb, 0.0))
    out: list[np.ndarray] = []
    for p in (zero, lo, hi):
        x = np.where(fin_lb, np.maximum(p, lb), p)
        x = np.where(fin_ub, np.minimum(x, ub), x)
        if int_mask is not None and int_mask.shape == x.shape and int_mask.any():
            xi = np.round(x[int_mask])
            ilo = np.where(fin_lb[int_mask], np.ceil(lb[int_mask] - 1e-9), -np.inf)
            ihi = np.where(fin_ub[int_mask], np.floor(ub[int_mask] + 1e-9), np.inf)
            x[int_mask] = np.minimum(np.maximum(xi, ilo), ihi)
        if not any(np.array_equal(x, q) for q in out):
            out.append(x)
    return out


@attributed("round_and_fix")
@_stops_at_solve_deadline
def round_and_fix(
    model: Model,
    x_nlp: np.ndarray,
    max_rounds: int = 5,
    ipopt_options: Optional[dict] = None,
    backend: Optional[Callable] = None,
    evaluator: Optional[NLPEvaluator] = None,
    deadline: Optional[float] = None,
    stats: Optional[dict] = None,
) -> Optional[np.ndarray]:
    """Try to find an integer-feasible solution via rounding + re-solve.

    Named ``feasibility_pump`` until #2441 item 3: it has no projection, so it is
    not a feasibility pump in the published sense (Fischetti et al. 2005;
    D'Ambrosio et al. 2010). Those are
    :func:`~discopt._relax.lp_feasibility_pump.lp_feasibility_pump` and
    :func:`~discopt._relax.nonconvex_pump.nonconvex_pump`. The old name remains a
    deprecated alias.

    Given an NLP solution with fractional integer variables:
    1. Round integer variables to nearest integer.
    2. Fix integer variables and re-solve NLP for continuous variables.
    3. If feasible, return. Otherwise perturb and retry.

    Args:
        model: The optimization model.
        x_nlp: An NLP relaxation solution (may have fractional integers).
        max_rounds: Maximum rounding + re-solve attempts.
        ipopt_options: Options passed to the NLP backend.
        backend: ``solve_nlp(evaluator, x0, options=...)`` callable. If None,
            resolves to ``get_nlp_solver("auto")``
            (POUNCE-preferred, falling back to cyipopt).
        deadline: Optional ``time.perf_counter()`` wall-clock deadline. Bounds the
            pump two ways: the extra perturbation rounds stop once it has passed,
            AND each round's NLP solve is capped by ``_deadline_wall_cap`` so a
            projection already under way cannot run past it unbounded (#966 — the
            poll alone left a 2.4–4.7 s overrun on a 20 s budget). Returns the
            best feasible solution found so far (or None). Keeps a tight global
            ``time_limit`` from being overrun by the root heuristic's NLP solves.
        evaluator: Optional prebuilt :class:`NLPEvaluator` for ``model``. Reusing
            the caller's evaluator avoids rebuilding (and recompiling, ~3s) the
            JAX sparse-Hessian/Jacobian kernels for the same model structure.
            The evaluator reads variable bounds from the model on each solve, so
            the integer-pinning below is honoured regardless of which evaluator
            is used. If None, a fresh one is constructed.
        stats: Optional dict counting rounds ``posed`` (an NLP ran),
            ``screened`` (refuted before any solve under
            ``DISCOPT_HEUR_FIXING_SCREEN``, #2143), ``memo_skipped`` (an
            objective projection identical to one this call already saw fail,
            not re-solved; #2958, see :func:`_pump_failure_key`) and ``reserve``
            = 1 when the returned point is a verified ITERATION_LIMIT iterate
            (#2957).

    Returns:
        An integer-feasible solution vector, or None if not found.
    """
    int_mask = _get_integer_mask(model)
    if not np.any(int_mask):
        # No integer variables, the NLP solution is already integer-feasible.
        return x_nlp.copy()

    lb, ub = _get_variable_bounds(model)
    if evaluator is None:
        evaluator = cached_evaluator(model)

    opts = _heuristic_nlp_options(ipopt_options)
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")

    rng = np.random.default_rng(42)
    repairs_left = _PUMP_REPAIR_ATTEMPTS
    screen = _heur_fixing_screen_enabled()
    # #2957: the best verified non-converged iterate, returned only if no round
    # produces a candidate. ``(min-sense objective, point)``.
    reserve: Optional[tuple[float, np.ndarray]] = None
    # #2958: projections this call already saw fail, under the same screen flag as
    # the #2143 memo. Only for a built-in (deterministic) backend.
    failed_poses: Optional[set[bytes]] = (
        set() if screen and _is_builtin_nlp_backend(backend) else None
    )

    for round_idx in range(max_rounds):
        # Always run the first round (a feasible incumbent is the primary goal,
        # worth a small overrun); only the *extra* perturbation rounds are
        # deadline-gated so the pump cannot loop well past a tight ``time_limit``.
        if deadline is not None and round_idx > 0 and _now() >= deadline:
            break
        x_try = x_nlp.copy()

        # Round integer variables
        x_try[int_mask] = np.round(x_try[int_mask])

        # Perturb on rounds > 0 by randomly flipping some integer values
        if round_idx > 0:
            flip_mask = int_mask & (rng.random(len(x_try)) < 0.3)
            perturbation = rng.choice([-1, 0, 1], size=len(x_try))
            x_try[flip_mask] = x_try[flip_mask] + perturbation[flip_mask]

        # Clip to bounds
        x_try = np.clip(x_try, lb, ub)
        x0 = x_try.copy()

        # Actually FIX the integer variables at their rounded values by pinning
        # lb = ub = rounded value on the model (NLPEvaluator reads bounds from the
        # model each call), then re-solve only the continuous variables. Without
        # this, the re-solve uses the original (open) bounds and drifts the
        # integers straight back to their fractional relaxation values, so the
        # rounding — and the perturbation below — accomplishes nothing. Bounds are
        # always restored by ``saved_bounds`` (including on the ``continue``
        # below) so the search tree is left untouched.
        with model.saved_bounds():
            offset = 0
            for v in model._variables:
                sz = v.size
                if _is_free_integer(v, model):
                    fixed = x0[offset : offset + sz].reshape(v.lb.shape)
                    v.lb = fixed.copy()
                    v.ub = fixed.copy()
                offset += sz

            # #2143 (``DISCOPT_HEUR_FIXING_SCREEN``, default OFF): the two
            # refutations ``subnlp`` runs before its NLP. A refuted fixing has no
            # continuous completion, so neither the projection nor the repair
            # below can return a point: solve nothing, keep the repair for a
            # round that can use it, and perturb. Measured on GDPlib syngas under
            # hull: all 5 rounds refuted, 28.7 s of NLP and repair for nothing.
            if screen and (
                _refuted_by_integer_rows(model, int_mask, x0, _PUMP_SCREEN_TOL)
                or (evaluator.n_constraints > 0 and _implied_box(evaluator, deadline=deadline)[4])
            ):
                if stats is not None:
                    stats["screened"] = stats.get("screened", 0) + 1
                continue
            # #2504: the poll at the top of the loop gates whether a round starts,
            # not what it does after its screen. A perturbation round started just
            # before the deadline went on to pose its NLP (on the floor cap), verify
            # the result and restore the bounds after it: on watercontamination0202
            # at ``time_limit=10`` one started at 9.70 s and returned at 10.96 s. Past
            # the deadline after the screen, an extra round poses nothing. Round 0
            # keeps its exemption (the first rounding is the one the caller asked
            # for).
            if deadline is not None and round_idx > 0 and _now() >= deadline:
                if stats is not None:
                    stats["stopped_after_screen"] = stats.get("stopped_after_screen", 0) + 1
                break
            solve_opts = dict(opts)
            _wall_cap = _deadline_wall_cap(deadline)
            if _wall_cap is not None:
                # Bound THIS solve, not merely the gap between rounds. The poll at
                # the top of the loop cannot stop a projection that has already
                # started, and round 0 is not polled at all — which is how a pump
                # launched just under the deadline ran seconds past it (#966). An
                # explicit caller ``max_wall_time`` still wins (setdefault).
                solve_opts.setdefault("max_wall_time", _wall_cap)
            pose_key = (
                _pump_failure_key(model, x0, solve_opts) if failed_poses is not None else None
            )
            # #2958: the same deterministic solve already ran this call and gave no
            # verified point; it would again. Skip only the solve: the round, its
            # RNG draws and the repair below are unchanged.
            memo_hit = failed_poses is not None and pose_key in failed_poses
            if stats is not None:
                counter = "memo_skipped" if memo_hit else "posed"
                stats[counter] = stats.get(counter, 0) + 1
            try:
                nlp_result = None if memo_hit else backend(evaluator, x0, options=solve_opts)
            except BaseException as exc:
                # Some NLP backends (pounce via PyO3) raise PanicException, which
                # is not a subclass of Exception; treat any failure as this round
                # producing no point and perturb on the next round.
                logger.debug("fix-and-solve NLP round failed: %s: %s", type(exc).__name__, exc)
                nlp_result = None

            x_cand = None
            if (
                nlp_result is not None
                and nlp_result.status in _PUMP_ACCEPT_STATUSES
                and nlp_result.x is not None
            ):
                x_cand = _verified_pump_point(evaluator, nlp_result.x, int_mask)
            elif (
                nlp_result is not None
                and nlp_result.status in _PUMP_RESERVE_STATUSES
                and nlp_result.x is not None
            ):
                # Judged here, inside ``saved_bounds``, so the pinned integers are
                # the bounds ``verify_point`` holds the point to: the fixing is
                # checked, not assumed.
                kept = _reserve_pump_point(model, evaluator, nlp_result.x, int_mask)
                if kept is not None and (reserve is None or kept[0] < reserve[0]):
                    reserve = kept
            if (
                failed_poses is not None
                and pose_key is not None
                and x_cand is None
                and nlp_result is not None
                and nlp_result.status != SolveStatus.TIME_LIMIT
            ):
                # A completed solve that gave nothing (no exception, not stopped by
                # a clock). Remembered only to skip re-solving it: a local failure
                # proves nothing about the fixing and is never used to prune or to
                # claim infeasibility.
                failed_poses.add(pose_key)

            if x_cand is None and repairs_left > 0:
                # #1435: second candidate from the SAME pinned subproblem, a
                # min-norm feasibility repair rather than an objective solve.
                # Runs only when the objective projection produced nothing, so
                # no point this pump finds today is displaced or lost — the
                # repair can only add a round that would otherwise have failed.
                repairs_left -= 1
                x_rep = _repair_to_feasible(evaluator, x0, deadline)
                if x_rep is not None:
                    x_cand = _verified_pump_point(evaluator, x_rep, int_mask)

        if x_cand is not None:
            return x_cand

    if reserve is not None:
        if stats is not None:
            stats["reserve"] = stats.get("reserve", 0) + 1
        return reserve[1]
    return None


def _reserve_pump_point(
    model: Model,
    evaluator: NLPEvaluator,
    x: np.ndarray,
    int_mask: np.ndarray,
) -> Optional[tuple[float, np.ndarray]]:
    """``(min-sense objective, point)`` for a non-converged pump iterate, or ``None``.

    Called with the round's integers pinned on ``model``. The iterate is kept only
    if it passes :func:`~discopt.validation.feasibility.verify_point` as returned
    (finite coordinates, bounds and hence the fixing, integrality, rows, domains,
    declared logic), then the pump's own gate (:func:`_verified_pump_point`:
    integers snapped, rows under the heuristic's strict tolerance), and has a
    finite objective. #1435 measured an ITERATION_LIMIT iterate that was
    genuinely infeasible; this is what keeps such a point out.
    """
    x_arr = np.asarray(x, dtype=float)
    if x_arr.shape != int_mask.shape or not np.all(np.isfinite(x_arr)):
        return None
    # The raw iterate first: ``verify_point`` tests integrality and the fixing
    # before it snaps, where ``_verified_pump_point`` would round any value.
    if not verify_point(model, x_arr, evaluator=evaluator).ok:
        return None
    x_cand = _verified_pump_point(evaluator, x_arr, int_mask)
    if x_cand is None:
        return None
    obj = float(evaluator.evaluate_objective(x_cand))
    if not math.isfinite(obj):
        return None
    return obj, x_cand


def _is_builtin_nlp_backend(backend: Callable) -> bool:
    """Whether ``backend`` is a built-in ``solve_nlp`` (POUNCE or cyipopt), by identity (#2958).

    Those are deterministic for an identical pose (the assumption the #2143
    :class:`_FixingMemo` already makes). A user callable may be stateful or
    randomized, so it is never memoised; a ``functools.wraps`` wrapper is not
    identical to the module function and is treated as a user callable too.
    """
    import sys

    for name in ("discopt.solvers.nlp_pounce", "discopt.solvers.nlp_ipopt"):
        mod = sys.modules.get(name)
        if mod is not None and backend is getattr(mod, "solve_nlp", None):
            return True
    return False


def _pump_failure_key(model: Model, x0: np.ndarray, solve_opts: dict) -> Optional[bytes]:
    """The identity of one :func:`round_and_fix` projection, or ``None`` if not memoisable.

    Called inside the round's pinned bounds, so the key is the full start, the full
    (pinned) variable box and the solver options: everything the backend reads
    besides the evaluator, which is fixed for the call. ``None`` when the options
    carry a ``max_wall_time``: a wall cap makes the outcome a function of machine
    speed (and a deadline-derived cap changes every round), so such a solve is
    always re-posed (#2958).
    """
    if "max_wall_time" in solve_opts:
        return None
    lb, ub = _get_variable_bounds(model)
    parts = [
        (np.asarray(x0, dtype=np.float64) + 0.0).tobytes(),
        (np.asarray(lb, dtype=np.float64) + 0.0).tobytes(),
        (np.asarray(ub, dtype=np.float64) + 0.0).tobytes(),
        repr(sorted(solve_opts.items(), key=lambda kv: str(kv[0]))).encode(),
    ]
    return b"\x00|\x00".join(parts)


def _verified_pump_point(
    evaluator: NLPEvaluator,
    x: np.ndarray,
    int_mask: np.ndarray,
) -> Optional[np.ndarray]:
    """A pump candidate, or ``None`` — snap the pinned integers, then verify.

    Checking constraints here (not just integrality, which is trivially satisfied
    once the integers are pinned) is what makes the perturbation loop useful: an
    infeasible rounding is rejected and the next round tries a perturbed
    neighbour instead of returning a point the caller will only discard.

    This is the pump's whole feasibility evidence, and it is deliberately
    independent of how the candidate was produced — see ``_PUMP_ACCEPT_STATUSES``
    on why a solver status is a hint about convergence and never the evidence.
    """
    x_cand = np.asarray(x, dtype=float).copy()
    x_cand[int_mask] = np.round(x_cand[int_mask])
    if not _is_integer_feasible(x_cand, int_mask):
        return None
    if not _check_constraint_feasibility(evaluator, x_cand):
        return None
    return x_cand


def feasibility_pump(*args, **kwargs) -> Optional[np.ndarray]:
    """Deprecated alias of :func:`round_and_fix` (renamed by #2441 item 3)."""
    import warnings

    warnings.warn(
        "discopt._relax.primal_heuristics.feasibility_pump is deprecated; use round_and_fix",
        DeprecationWarning,
        stacklevel=2,
    )
    return round_and_fix(*args, **kwargs)


#: Repair attempts allowed per :func:`round_and_fix` call (#1435). The repair
#: is cheap when it succeeds and the pump returns immediately, so this bounds the
#: case that actually costs: a model whose rounding *cannot* be repaired, where
#: an uncapped repair pays ~0.2 s on every one of the five rounds and returns
#: nothing. Measured over a 118-instance MINLPLib panel, uncapped cost a median
#: **-8.5 %** node throughput on the 30 instances it moved -- 28 of those 30 moved
#: DOWN, worst **-76.2 %** (``multiplants_stg1a``, 63 nodes -> 15) -- for zero
#: primal gain outside the probe instance, CLAUDE.md §2's "benefit confined to a
#: named instance" verdict. One attempt keeps the gain, because a rounding whose
#: repair succeeds succeeds on the first round.
#:
#: (The worst-case figure was first published as "-25 %", which was wrong: it came
#: from eyeballing the head of the list rather than computing the distribution.
#: Retracted and corrected per CLAUDE.md §11.)
_PUMP_REPAIR_ATTEMPTS = 1

#: Outer re-linearizations allowed to :func:`_repair_to_feasible` (#1435). A
#: deterministic WORK cap in #912's sense, not a wall budget: the repair stops as
#: soon as its nonlinear violation is within ``_PUMP_REPAIR_TOL``, so on a model
#: whose rounding is easy to repair this costs one or two sparse QPs and the cap
#: never binds. It exists only so a rounding that cannot be repaired at all
#: cannot spin. pounce's own default is 3, which is a first-tangent-step budget;
#: measured on ``heatexch_gen2``'s root pump, 3 outer steps leave every round
#: infeasible and 10 repair 4 of 5 (0.20 s each), because the feasible set there
#: is curved enough that a tangent step lands outside it.
_PUMP_REPAIR_OUTER_ITERS = 10

#: Violation tolerance handed to the repair. The same 1e-6 that
#: :func:`_check_constraint_feasibility` verifies against, so the repair stops
#: exactly when the point it is producing would pass, rather than at some looser
#: or tighter criterion of its own.
_PUMP_REPAIR_TOL = 1e-6

#: Tolerance the pump's #2143 integer-row screen refuses beyond (ten times what
#: :func:`_refuted_by_integer_rows` derives from it). The ``tol`` that
#: :func:`_verified_pump_point`'s :func:`_check_constraint_feasibility` call
#: verifies a candidate with, so a screened round is one whose every candidate
#: that check would reject anyway.
_PUMP_SCREEN_TOL = 1e-6


def _subnlp_verify_any_status() -> bool:
    """Whether :func:`subnlp` accepts a verified point whatever the NLP status (#1760).

    **Default ON** since the #1760 panel (2026-10-18), graduated by the owner's
    decision on the evidence below: cert-clean everywhere, neutral broadly, positive
    on the class it targets.

    * In-repo corpus (66 ``.nl``, 30 s, ON/OFF interleaved, POUNCE PyPI 0.12.0 and
      b27bdbdd): 0 certification regressions, 0 crashes, 229 incumbents verified
      (max constraint violation 7.9e-12). Every difference (``casctanks``,
      ``cvxnonsep_*``, ``tanksize``) re-ran as timing noise within one arm.
    * GDPlib (12 models of the #993 panel, ``gdp.bigm``, 15 s / 60 s, b27bdbdd):
      23/24 pairs identical, the 24th (``methanol`` @15 s) noise on re-run; 28
      incumbents verified (max 1.2e-11).
    * The targeted class -- an NLP that reaches a feasible point and then reports
      an error: optimization-book II.B on b27bdbdd goes from no incumbent at 8 s and
      30 s to 2791.67 at both.

    ``0`` restores the legacy gate, which accepted
    only ``OPTIMAL``/``ITERATION_LIMIT`` returns before verifying. Sound either way:
    a point is accepted only if it passes ``subnlp``'s own integrality and
    constraint-feasibility checks, and ``inject_incumbent`` re-verifies it.
    """
    return os.environ.get("DISCOPT_SUBNLP_VERIFY_ANY_STATUS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _pump_repair_enabled() -> bool:
    """Whether the pump's feasibility repair runs (#1435). Default ON.

    An opt-*out* for a shipped default, not a graduation gate — it exists so the
    default can be A/B'd, which is how the panel in the #1435 PR was run in one
    tree. See CLAUDE.md §5's "Out of scope" clause.
    """
    return os.environ.get("DISCOPT_PUMP_REPAIR", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _sos_zero_columns(model: Model, x: np.ndarray) -> np.ndarray:
    """Flat columns a completion pins at 0 to satisfy ``model``'s SOS sets (#2491).

    SOS1: every member but the one with the largest ``|x|``; SOS2: every member
    outside the adjacent pair with the largest ``|x_i| + |x_{i+1}|``. A member whose
    box excludes 0 is never pinned (and is preferred as the kept one); a set with
    more such members than it allows is left as it is, for ``verify_point`` to
    reject. Ties go to the earlier member. Empty for a model without SOS sets.
    """
    from discopt.modeling.core import _SOSConstraint
    from discopt.validation.feasibility import _column_indices

    out: list[np.ndarray] = []
    lb, ub = _get_variable_bounds(model)
    for c in model._constraints:
        if not isinstance(c, _SOSConstraint):
            continue
        cols = np.concatenate([_column_indices(v, model) for v in c.variables])
        if cols.size == 0:
            continue
        must = (lb[cols] > 0.0) | (ub[cols] < 0.0)
        score = np.abs(x[cols]) + np.where(must, np.inf, 0.0)
        if int(c.sos_type) == 1:
            if int(must.sum()) > 1:
                continue
            keep = np.zeros(cols.size, dtype=bool)
            keep[int(np.argmax(score))] = True
        else:
            if cols.size == 1:
                continue
            pair = score[:-1] + score[1:]
            k = int(np.argmax(pair))
            keep = np.zeros(cols.size, dtype=bool)
            keep[k : k + 2] = True
            if np.any(must & ~keep):
                continue
        out.append(cols[~keep])
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def _start_repair_enabled() -> bool:
    """``DISCOPT_NLP_START_REPAIR`` (default ON): heuristic NLP starts where a row
    or the objective is undefined are moved to a point where they are defined
    (:func:`_finite_start`). ``=0`` leaves every start as it was.
    """
    return os.environ.get("DISCOPT_NLP_START_REPAIR", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _row_columns(evaluator: NLPEvaluator, x: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """``rows -> columns`` they touch, from the Jacobian's structure."""
    structure = getattr(evaluator, "jacobian_structure", None)
    if callable(structure):
        r_idx, c_idx = structure()
        r_idx = np.asarray(r_idx, dtype=np.int64)
        c_idx = np.asarray(c_idx, dtype=np.int64)
    else:
        J = np.asarray(evaluator.evaluate_jacobian(x), dtype=np.float64)
        r_idx, c_idx = np.nonzero((J != 0.0) | ~np.isfinite(J))

    def cols_of(rows: np.ndarray) -> np.ndarray:
        return np.unique(c_idx[np.isin(r_idx, rows)])

    return cols_of


def _failed_at_start(result: Any) -> bool:
    """Whether an NLP ended in ``ERROR`` without taking a step (POUNCE's -13 at an
    undefined start, #2491)."""
    return (
        result is not None
        and getattr(result, "status", None) == SolveStatus.ERROR
        and not getattr(result, "iterations", None)
    )


#: Samples :func:`_finite_start` draws before giving up.
_START_REPAIR_TRIES = 64


def _finite_start(
    evaluator: NLPEvaluator,
    x0: np.ndarray,
    frozen: Optional[np.ndarray] = None,
    seed: int = 0,
) -> np.ndarray:
    """``x0``, or ``x0`` moved to a point where the objective and every row are finite.

    An NLP started where a function is not defined stops before its first step
    (POUNCE status -13, invalid number). Measured on beuster (#2491): its
    log-mean-temperature rows ``c * x34 / log((x38 - x22) / (x14 - x22))`` are 0/0 at
    the box midpoint, where every heuristic started, and the shared relaxation start
    and every completion NLP failed there at iteration 0. With the oracle's integers
    fixed, ``subnlp`` from the midpoint failed the same way, and from this repair
    (4 draws) found the oracle's objective in 0.8 s.

    Only the columns of the rows (or, for a non-finite objective, of all columns)
    that are not finite are redrawn, uniformly in their box (an infinite side is
    taken 1e3 from the current value), never a ``frozen`` column or a fixed one.
    The draws are seeded, so the result is deterministic. ``x0`` itself (the same
    object) comes back when it is already finite, when the switch is off, or when no
    draw succeeds. ``subnlp`` uses it only after an NLP from ``x0`` failed at its start
    (:func:`_failed_at_start`): on small models POUNCE often solves from such a start
    anyway, and a redrawn start can lose that point (a synthetic LMTD row did). The
    heuristics' shared start (``heuristics._relaxation_start``) uses it up front.
    """
    if not _start_repair_enabled():
        return x0
    given = x0
    x0 = np.asarray(x0, dtype=np.float64)

    def nonfinite_rows(x: np.ndarray) -> Optional[np.ndarray]:
        # ``None``: finite everywhere. An empty array: the objective is not finite.
        with np.errstate(all="ignore"):
            f = float(evaluator.evaluate_objective(x))
            g = (
                np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)
                if evaluator.n_constraints > 0
                else np.zeros(0)
            )
        bad = np.flatnonzero(~np.isfinite(g))
        if bad.size == 0 and np.isfinite(f):
            return None
        return bad

    bad = nonfinite_rows(x0)
    if bad is None:
        return given
    lb, ub = evaluator.variable_bounds
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    movable = ub > lb
    if frozen is not None:
        movable &= ~np.asarray(frozen, dtype=bool)
    cols_of = _row_columns(evaluator, x0)
    rng = np.random.default_rng(seed)
    x = x0.copy()
    for _ in range(_START_REPAIR_TRIES):
        cols = cols_of(bad) if bad.size else np.arange(x.size)
        cols = cols[movable[cols]]
        if cols.size == 0:
            return given
        lo = np.where(np.isfinite(lb[cols]), lb[cols], x[cols] - 1e3)
        hi = np.where(np.isfinite(ub[cols]), ub[cols], x[cols] + 1e3)
        x[cols] = lo + (hi - lo) * rng.random(cols.size)
        bad = nonfinite_rows(x)
        if bad is None:
            return x
    return given


def _pin_columns_at_zero(model: Model, cols: np.ndarray) -> None:
    """Set the bounds of flat columns ``cols`` to ``[0, 0]`` on ``model``'s variables
    (the caller holds ``model.saved_bounds()``)."""
    if cols.size == 0:
        return
    offset = 0
    for v in model._variables:
        sz = int(v.size)
        sel = cols[(cols >= offset) & (cols < offset + sz)] - offset
        if sel.size:
            lo = np.array(v.lb, dtype=np.float64, copy=True).reshape(-1)
            hi = np.array(v.ub, dtype=np.float64, copy=True).reshape(-1)
            lo[sel] = 0.0
            hi[sel] = 0.0
            shape = np.shape(v.lb)
            v.lb = lo.reshape(shape)
            v.ub = hi.reshape(shape)
        offset += sz


def _implied_box(
    evaluator, deadline: Optional[float] = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """``(lb, ub, t_lb, t_ub, infeasible)``: the evaluator's box and its node-FBBT box.

    The tightening is :func:`discopt.solver._tighten_node_bounds_with_status`, the
    pass every B&B node box goes through, and ``infeasible`` is the proof B&B
    prunes a node on. ``deadline`` (absolute ``perf_counter``) bounds its nonlinear
    pass on top of the solve's own (#2431); a pass stopped early is a looser box.
    """
    from discopt.solver import _tighten_node_bounds_with_status
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    lb, ub = evaluator.variable_bounds
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    cl, cu = _infer_constraint_bounds(evaluator)
    t_lb, t_ub, infeasible = _tighten_node_bounds_with_status(
        evaluator, lb, ub, list(cl), list(cu), deadline=deadline
    )
    return lb, ub, t_lb, t_ub, bool(infeasible)


def _subnlp_reduced_enabled() -> bool:
    """Whether :func:`subnlp` poses its NLP on the FBBT-reduced problem (#2143).

    **Default ON** (graduated 2026-11-05, #2143, on its CLAUDE.md §5 panel and the owner's #2143
    rule: syngas hull certifies at 120 s and nothing is lost); ``0`` opts out to the legacy
    path. Row in
    ``docs/dev/flag-retirement-audit.md``.

    With the integers fixed, node FBBT (the ``_implied_box`` pass ``subnlp`` already
    runs to refute a fixing) pins some continuous columns to a single value: under
    the hull reformulation every disaggregated copy of a disjunct whose indicator is
    0 is pinned to exactly 0 by its linking rows. ON fixes those columns, drops the
    rows that are then structurally over fixed columns only (each is checked at the
    fixed point first, and a violation beyond ten times the final accept tolerance
    refuses the fixing without a solve), and solves ONCE on the remaining rows. A
    fixing with nothing pinned is posed exactly as before. The returned point is
    still verified against EVERY row of the full evaluator, so a dropped row cannot
    admit a point the legacy path would reject.

    Why: on the legacy pose the interior-point solve has to approach ``v = 0``
    through the eps-perspective rows ``yhat * g(v / yhat)`` at ``yhat ~ eps``, and
    POUNCE stops at ``Invalid_Number_Detected``. Measured (the #2143 entry
    experiment, sub-NLP by sub-NLP inside real hull solves, legacy result kept):
    ``ex_633_trespalacios`` 0 -> 20 points found, ``nonconvex_hen`` 1 -> 29
    (12.3 s -> 2.4 s of NLP), ``eight_process`` 0 -> 42, ``clay0203`` both
    infeasible; 349 comparisons in all, 0 lost, 0 refusals, 0 verification
    failures. Big-M controls: 0 pins on ``ex_633`` / ``nonconvex_hen`` (identical
    pose); ``eight_process`` big-M pins on 22 calls, 22/22 found in both arms,
    objective difference <= 7.9e-7. Toy (``test_1917_hull_subnlp_regression``'s
    ``_chain(3)``): 1/8 configurations legacy, 8/8 reduced.

    It differs from the retired ``DISCOPT_SUBNLP_FBBT_BOX`` / ``DISCOPT_SUBNLP_IMPLIED_BOX``
    in that it never narrows a column FBBT does not pin and never adds a second
    solve. Still bound-changing in §5's sense (incumbents move pruning), so it is
    default-OFF until ``issue1917_gdp_flag_panel.py --flag DISCOPT_SUBNLP_REDUCED
    --phase solve --all`` (hull and big-M) and the corpus ON/OFF panel pass both
    bars. **Kill criterion**: any sub-NLP where the legacy pose finds a verified
    point and the reduced pose does not, a reduced point that fails verification on
    the full rows, or a panel that is not cert-clean.
    """
    return os.environ.get("DISCOPT_SUBNLP_REDUCED", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


class _RowSubsetEvaluator:
    """``base`` restricted to the rows ``keep``, on the column box ``lb``/``ub`` (#2143).

    Everything else is forwarded. The rows left out are the ones over fixed columns
    only: constants, with no gradient in any free column, so the Lagrangian Hessian
    gives each of them a zero multiplier, which is what removing a constant row
    means. The box is carried explicitly (not read from the model), so the pins
    reach the solve whatever ``base.variable_bounds`` is built from.

    Hand it to an NLP backend only together with explicit ``constraint_bounds``:
    the source constraint list belongs to ``base`` and would describe the full row
    set, so the two attributes that expose it refuse instead of forwarding. Never
    verify a point with it; feasibility is judged on ``base``.
    """

    def __init__(self, base, keep: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> None:
        self._base = base
        self._keep = np.asarray(keep, dtype=np.int64)
        self._m_full = int(base.n_constraints)
        self._lb = np.asarray(lb, dtype=np.float64)
        self._ub = np.asarray(ub, dtype=np.float64)
        rows, cols = base.jacobian_structure()
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        new_index = np.full(self._m_full, -1, dtype=np.int64)
        new_index[self._keep] = np.arange(self._keep.size, dtype=np.int64)
        self._jac_mask = new_index[rows] >= 0
        self._jac_struct = (new_index[rows[self._jac_mask]], cols[self._jac_mask])

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def _source_constraints(self):
        raise TypeError("_RowSubsetEvaluator has no source constraint list; pass constraint_bounds")

    @property
    def _constraint_flat_sizes(self):
        raise TypeError("_RowSubsetEvaluator has no source constraint list; pass constraint_bounds")

    @property
    def n_constraints(self) -> int:
        return int(self._keep.size)

    @property
    def variable_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self._lb, self._ub

    def has_sparse_structure(self) -> bool:
        return True

    def jacobian_structure(self) -> tuple[np.ndarray, np.ndarray]:
        return self._jac_struct

    def evaluate_constraints(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._base.evaluate_constraints(x), dtype=np.float64)[self._keep]

    def evaluate_jacobian_values(self, x: np.ndarray) -> np.ndarray:
        vals = np.asarray(self._base.evaluate_jacobian_values(x), dtype=np.float64)
        return vals[self._jac_mask]

    def evaluate_jacobian(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._base.evaluate_jacobian(x), dtype=np.float64)[self._keep]

    def evaluate_sparse_jacobian(self, x: np.ndarray):
        # Defined here, not forwarded (#2387 review): ``__getattr__`` would return
        # all ``m_full`` rows of ``base`` (with its ``sparse_jacobian_is_exact``),
        # indexed in the full row space while this evaluator's rows are ``keep``.
        import scipy.sparse as sp

        J = self._base.evaluate_sparse_jacobian(x)
        if not sp.issparse(J):
            return np.asarray(J, dtype=np.float64)[self._keep]
        return sp.csr_matrix(J)[self._keep]

    def _full_lambda(self, lambda_: np.ndarray) -> np.ndarray:
        full = np.zeros(self._m_full, dtype=np.float64)
        full[self._keep] = np.asarray(lambda_, dtype=np.float64).ravel()
        return full

    def evaluate_hessian_values(
        self, x: np.ndarray, obj_factor: float, lambda_: np.ndarray
    ) -> np.ndarray:
        return self._base.evaluate_hessian_values(x, obj_factor, self._full_lambda(lambda_))

    def evaluate_lagrangian_hessian(
        self, x: np.ndarray, obj_factor: float, lambda_: np.ndarray
    ) -> np.ndarray:
        return self._base.evaluate_lagrangian_hessian(x, obj_factor, self._full_lambda(lambda_))


#: :func:`_reduce_subnlp`'s verdict that the fixing breaks a row over fixed columns.
_REDUCED_REFUTED = "refuted"


def _reduce_subnlp(
    evaluator, implied, x0: np.ndarray, feas_tol: float
) -> Optional[tuple[Any, np.ndarray, list[tuple[float, float]]] | str]:
    """The reduced pose of a fixed-integer sub-NLP (#2143), or why there is none.

    Returns ``None`` when FBBT pins no column, the evaluator has no sparse
    structure or no rows (the caller poses the legacy NLP, unchanged);
    :data:`_REDUCED_REFUTED` when a row over fixed columns only is non-finite or
    violated beyond ten times what :func:`subnlp`'s final
    :func:`_check_constraint_feasibility` accepts on it -- the same 10x rule as
    :func:`_refuted_by_integer_rows`, so no point the legacy pose could return is
    lost; else ``(ev_solve, x0, constraint_bounds)``.

    Only EXACT pins (``t_lb == t_ub``) are fixed; a column FBBT narrows to a
    sliver of width ~1e-14 stays free, and no column FBBT merely narrows is
    touched (narrowing every column is what lost ``heatexch_gen3`` incumbents under
    the retired ``DISCOPT_SUBNLP_IMPLIED_BOX``).
    """
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    m = int(evaluator.n_constraints)
    if m == 0 or not (
        hasattr(evaluator, "has_sparse_structure") and evaluator.has_sparse_structure()
    ):
        return None
    lb, ub, t_lb, t_ub, _ = implied
    t_lb = np.asarray(t_lb, dtype=np.float64)
    t_ub = np.asarray(t_ub, dtype=np.float64)
    already = lb == ub
    pinned = (t_lb == t_ub) & ~already & np.isfinite(t_lb)
    if not pinned.any():
        return None
    x0 = x0.copy()
    x0[pinned] = t_lb[pinned]
    lb_red = lb.copy()
    ub_red = ub.copy()
    lb_red[pinned] = t_lb[pinned]
    ub_red[pinned] = t_lb[pinned]

    fixed = already | pinned
    rows, cols = evaluator.jacobian_structure()
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    touches_free = np.zeros(m, dtype=bool)
    touches_free[rows[~fixed[cols]]] = True
    constant = ~touches_free
    cl, cu = _infer_constraint_bounds(evaluator)
    cl = np.asarray(cl, dtype=np.float64)
    cu = np.asarray(cu, dtype=np.float64)
    if constant.any():
        g = np.asarray(evaluator.evaluate_constraints(x0), dtype=np.float64)
        if not np.all(np.isfinite(g[constant])):
            return _REDUCED_REFUTED
        vals = np.asarray(evaluator.evaluate_jacobian_values(x0), dtype=np.float64)
        scale = np.zeros(m, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            np.add.at(scale, rows, np.abs(vals) * np.abs(x0[cols]))
        # #2144: a row's derivative can be non-finite at a point where the row
        # itself holds exactly -- under hull, an off disjunct's eps-perspective row
        # at ``v = 0, y = 0`` has a 0/0 partial. Its ``scale`` was then NaN, so was
        # its threshold, and ``~(viol <= NaN)`` refused the fixing. Measured on
        # GDPlib mod_hens (hull): a configuration feasible to 1.5e-12 (objective
        # 360045.09, the lifted big-M point) was refused on 14 such rows, and so was
        # every sampled configuration. Such a row is judged without its scale, i.e.
        # against ``10 * max(SMALL_ROW_ABS_FLOOR, feas_tol)``: the row is constant in
        # the reduced NLP, and the final check rejects any violation above
        # ``SMALL_ROW_ABS_FLOOR`` whose Jacobian it cannot form, so nothing the
        # legacy pose could return is refused, and a clearly violated row still is.
        scale = np.where(np.isfinite(scale), scale, 0.0)
        viol = row_bound_excess(g, cl, cu)
        threshold = 10.0 * np.maximum(SMALL_ROW_ABS_FLOOR, feas_tol + 1e-9 * scale)
        if np.any(constant & ~(viol <= threshold)):
            return _REDUCED_REFUTED
    keep = np.flatnonzero(touches_free)
    ev_solve = _RowSubsetEvaluator(evaluator, keep, lb_red, ub_red)
    bounds = list(zip(cl[keep].tolist(), cu[keep].tolist()))
    return ev_solve, x0, bounds


class _RepairDeadline(Exception):
    """Raised by :class:`_DeadlineCallbacks` once the caller's deadline has passed."""


class _DeadlineCallbacks:
    """Callbacks for ``pounce.project_to_feasible`` that stop it at ``deadline``.

    ``project_to_feasible`` reads no clock and takes no time limit, and each of its
    up to ``max_iter`` outer steps is a sparse QP. It calls back into Python for
    ``constraints``/``jacobian`` between those QPs, so checking the deadline there
    stops the repair after at most one more QP. #1917: on GDPlib ``gdp_col`` under
    hull each QP took ~27 s and the repair ran 10 of them, so a 120 s solve
    returned after 359 s, 270 s of it in this repair.
    """

    def __init__(self, inner, deadline: float):
        self._inner = inner
        self._deadline = float(deadline)

    def _check(self) -> None:
        if _now() >= self._deadline:
            raise _RepairDeadline()

    def constraints(self, x):
        self._check()
        return self._inner.constraints(x)

    def jacobian(self, x):
        self._check()
        return self._inner.jacobian(x)

    def __getattr__(self, name):
        return getattr(self._inner, name)


#: Bound magnitude treated as infinite by the projection, as in ``pounce._starts``.
_PROJECTION_BOUND_INF = 1e19


def _projection_violation(g: np.ndarray, g_l: np.ndarray, g_u: np.ndarray) -> float:
    """``‖max(cl − g, g − cu, 0)‖₂``, the merit ``pounce.project_to_feasible`` uses."""
    if g.size == 0:
        return 0.0
    return float(np.linalg.norm(np.maximum(np.maximum(g_l - g, g - g_u), 0.0)))


def _project_to_feasible_until(
    problem_obj: Any,
    x0: np.ndarray,
    *,
    lb: np.ndarray,
    ub: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    tol: float,
    max_iter: int,
    deadline: Optional[float] = None,
    rho: float = 1e3,
    sigma: float = 1.0,
    accept_ratio: float = 1e-2,
    max_trials: int = 5,
) -> np.ndarray:
    """``pounce.project_to_feasible`` of pounce-solver 0.15.0 to 0.24.1, its QPs time-limited.

    Each QP gets ``time_limit = deadline - now`` (#2143). pounce's own function
    takes no time limit and calls back into Python only between QPs, so one QP
    could not be stopped. Measured on GDPlib ``syngas`` under hull: one repair QP
    started at 105.95 s of a 120 s solve and returned at 123.48 s, so the solve
    ended 3.6 s late. The repair QPs of an earlier pump on the same model took
    1.1-1.9 s each, ten per repair.

    The algorithm is pounce's, step for step, with the defaults
    :func:`_repair_to_feasible` relies on (``radius=None``, ``margin=0``). A QP that
    stops on its time limit raises :class:`_RepairDeadline`, and so does a deadline
    that has already passed when a QP is due. A deadline that does not bind changes
    nothing.

    It is not the function of a later pounce. Since its commit ``0672b3d`` that one stops
    at a distance relative to the size of the point, no longer where every row is within
    ``tol`` (what :data:`_PUMP_REPAIR_TOL` is for). Measured with ``max_iter=10`` from 276
    random starts on 69 models of ``python/tests/data/minlplib_nl``: every row within 1e-6
    from 219 of them with this version, and from 162 with that one.
    """
    import scipy.sparse as sp
    from pounce.qp import solve_qp

    x0 = np.asarray(x0, dtype=float).ravel()
    n = x0.size
    x_l = np.asarray(lb, dtype=float).ravel()
    x_u = np.asarray(ub, dtype=float).ravel()
    x_l = np.where(x_l <= -_PROJECTION_BOUND_INF, -np.inf, x_l)
    x_u = np.where(x_u >= _PROJECTION_BOUND_INF, np.inf, x_u)
    g_l = np.asarray(cl, dtype=float).ravel()
    g_u = np.asarray(cu, dtype=float).ravel()
    m = g_l.size
    if m == 0:
        return np.clip(x0, x_l, x_u)
    g_l = np.where(g_l <= -_PROJECTION_BOUND_INF, -np.inf, g_l)
    g_u = np.where(g_u >= _PROJECTION_BOUND_INF, np.inf, g_u)
    eq_mask = np.isfinite(g_l) & np.isfinite(g_u) & (np.abs(g_u - g_l) <= 1e-12)
    lo_mask = np.isfinite(g_l) & ~eq_mask
    hi_mask = np.isfinite(g_u) & ~eq_mask

    x = np.clip(x0.copy(), x_l, x_u)
    g = np.asarray(problem_obj.constraints(x), dtype=float).ravel()
    theta = _projection_violation(g, g_l, g_u)
    best_x = x.copy()
    if theta == 0.0:
        return best_x

    d_scale = np.ones(n)
    for _outer in range(max(1, int(max_iter))):
        jv = np.asarray(problem_obj.jacobian(x), dtype=float).ravel()
        if hasattr(problem_obj, "jacobianstructure"):
            jr, jc = problem_obj.jacobianstructure()
            J = sp.coo_matrix(
                (jv, (np.asarray(jr, dtype=int).ravel(), np.asarray(jc, dtype=int).ravel())),
                shape=(m, n),
            ).tocsc()
        else:
            J = sp.csc_matrix(jv.reshape(m, n))
        row_norm = np.sqrt(np.asarray(abs(J).power(2).sum(axis=1)).ravel())
        w = 1.0 / np.maximum(row_norm, 1.0)
        delta = max(1.0, float(np.linalg.norm(x, ord=np.inf)))

        n_p = int(np.count_nonzero(eq_mask | lo_mask))
        n_q = int(np.count_nonzero(eq_mask | hi_mask))
        w_p = w[eq_mask | lo_mask]
        w_q = w[eq_mask | hi_mask]
        P = sp.diags(np.concatenate([sigma * d_scale**2, w_p**2, w_q**2]), format="csc")
        c_lin = np.concatenate([np.zeros(n), rho * np.ones(n_p + n_q)])
        Ep = sp.coo_matrix(
            (np.ones(n_p), (np.flatnonzero(eq_mask | lo_mask), np.arange(n_p))), shape=(m, n_p)
        ).tocsc()
        Eq = sp.coo_matrix(
            (np.ones(n_q), (np.flatnonzero(eq_mask | hi_mask), np.arange(n_q))), shape=(m, n_q)
        ).tocsc()
        row_block = sp.hstack([J, Ep, -Eq], format="csc")
        A = b = G = h = None
        if eq_mask.any():
            A = row_block.tocsr()[np.flatnonzero(eq_mask)].tocsc()
            b = (g_l - g)[eq_mask]
        g_blocks, h_blocks = [], []
        if hi_mask.any():
            g_blocks.append(row_block.tocsr()[np.flatnonzero(hi_mask)].tocsc())
            h_blocks.append((g_u - g)[hi_mask])
        if lo_mask.any():
            g_blocks.append(-row_block.tocsr()[np.flatnonzero(lo_mask)].tocsc())
            h_blocks.append(-(g_l - g)[lo_mask])
        if g_blocks:
            G = sp.vstack(g_blocks, format="csc")
            h = np.concatenate(h_blocks)

        accepted_this_outer = False
        trial_delta = delta
        for _trial in range(max(1, int(max_trials))):
            tr = trial_delta / d_scale
            # ``+ 0.0`` / ``- 0.0`` are pounce's ``margin=0`` terms, kept so the
            # bounds match bit for bit (they turn a ``-0.0`` into ``0.0``).
            d_lo = np.maximum(x_l - x + 0.0, -tr)
            d_hi = np.minimum(x_u - x - 0.0, tr)
            d_hi = np.maximum(d_hi, d_lo)
            z_lo = np.concatenate([d_lo, np.zeros(n_p + n_q)])
            z_hi = np.concatenate([d_hi, np.full(n_p + n_q, np.inf)])
            remaining = None if deadline is None else float(deadline) - _now()
            if remaining is not None and remaining <= 0.0:
                raise _RepairDeadline()
            res = solve_qp(
                P=P,
                c=c_lin,
                A=A,
                b=b,
                G=G,
                h=h,
                lb=z_lo,
                ub=z_hi,
                tol=tol,
                check_psd=False,
                time_limit=remaining,
            )
            if getattr(res, "status", None) == "time_limit":
                raise _RepairDeadline()
            if not res.success:
                trial_delta *= 0.5
                continue
            z = np.asarray(res.x, dtype=float).ravel()
            d = z[:n]
            theta_pred = _projection_violation(g + J @ d, g_l, g_u)
            predicted = theta - theta_pred
            x_try = np.clip(x + d, x_l, x_u)
            g_try = np.asarray(problem_obj.constraints(x_try), dtype=float).ravel()
            theta_try = _projection_violation(g_try, g_l, g_u)
            actual = theta - theta_try
            if (
                np.isfinite(theta_try)
                and theta_try < theta
                and actual >= accept_ratio * max(predicted, 0.0)
            ):
                x, g, theta = x_try, g_try, theta_try
                best_x = x_try
                accepted_this_outer = True
                break
            trial_delta *= 0.5
        if not accepted_this_outer:
            break
        if theta <= tol:
            break
    return best_x


def _repair_to_feasible(
    evaluator: NLPEvaluator,
    x0: np.ndarray,
    deadline: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Repair ``x0`` onto the constraints by a min-norm elastic normal step.

    This is the projection a feasibility pump actually wants, and the reason
    #1435 exists is that the pump was not doing it. The fix-and-solve round
    above minimizes the MODEL OBJECTIVE with the integers pinned and then tests
    only that solve's terminal iterate; feasibility is incidental to what it
    optimizes. Measured on ``heatexch_gen2``'s root pump, that trajectory is
    constraint-feasible at iteration ~100 and infeasible at 75, 150 and 300 — so
    whether the pump returned anything was decided by where the solve happened to
    stop, which ``_deadline_wall_cap`` derives from the caller's remaining wall.
    That is a primal heuristic whose OUTCOME is a function of ``time_limit``, and
    it is how a 10 s budget came to return no incumbent where a 5 s budget
    returned one on 1 run in 3 (#1153's gate; three reps per rung, statuses
    bit-identical at the large budget).

    :func:`_project_to_feasible_until` minimizes ``½‖x − x0‖²`` subject to a
    linearization of the rows, elastically relaxed and safeguarded on the TRUE
    nonlinear violation, so it never returns a point whose violation is worse
    than ``x0``'s. It reads no clock — its cost is ``max_iter`` sparse QPs — so
    unlike the objective projection its answer is the same on every machine and
    at every budget, which is the #912 direction §6.7 of
    ``docs/dev/budget-monotonicity-1153.md`` names as the one lever left.

    Returns ``None`` — leaving the round to fail exactly as it does today —
    when ``DISCOPT_PUMP_REPAIR=0``, when pounce is not installed, when the
    repair raises, or when the caller's deadline has passed, before the repair or
    during it: between its QPs (:class:`_DeadlineCallbacks`) and inside each QP
    (:func:`_project_to_feasible_until`, #2143). Soundness is unaffected either way:
    the returned point is verified by :func:`_verified_pump_point` like any
    other candidate, and ``inject_incumbent`` enforces strict improvement on top.
    """
    if not _pump_repair_enabled():
        return None
    if deadline is not None and _now() >= deadline:
        return None
    try:
        import pounce.qp  # noqa: F401 -- the solver of the repair's QPs

        from discopt.solvers.nlp_pounce import _infer_constraint_bounds, _IpoptCallbacks
    except ImportError as exc:
        logger.debug("feasibility repair unavailable (pounce absent): %s", exc)
        return None

    lb, ub = evaluator.variable_bounds
    if evaluator.n_constraints > 0:
        cl, cu = _infer_constraint_bounds(evaluator)
    else:
        cl = np.empty(0, dtype=float)
        cu = np.empty(0, dtype=float)
    callbacks: Any = _IpoptCallbacks(evaluator)
    if deadline is not None:
        callbacks = _DeadlineCallbacks(callbacks, deadline)
    try:
        # #2143: the deadline reaches inside each QP (``time_limit``), not only between
        # them (``_DeadlineCallbacks``).
        x_rep = _project_to_feasible_until(
            callbacks,
            np.asarray(x0, dtype=float),
            lb=np.asarray(lb, dtype=float),
            ub=np.asarray(ub, dtype=float),
            cl=np.asarray(cl, dtype=float),
            cu=np.asarray(cu, dtype=float),
            tol=_PUMP_REPAIR_TOL,
            max_iter=_PUMP_REPAIR_OUTER_ITERS,
            deadline=deadline,
        )
    except _RepairDeadline:
        logger.debug("feasibility repair stopped at the caller's deadline")
        return None
    except BaseException as exc:
        # Same contract as the fix-and-solve round above: pounce reaches Python
        # through PyO3 and can raise PanicException, which is not an Exception.
        logger.debug("feasibility repair failed: %s: %s", type(exc).__name__, exc)
        return None
    return np.asarray(x_rep, dtype=float)


# ── Linear-shift repair (#2441 item 1) ──────────────────────────────────────


@dataclass
class LinearShift:
    """What :func:`linear_shift` did to one point.

    ``x`` is the shifted point (integers snapped, inside the box); it is a
    candidate only. ``complete`` is true when every row ended within the kernel's
    tolerance. ``max_violation_before``/``_after`` are the largest absolute row
    violations, the measure :class:`StartpointSlot` ranks points by.
    """

    x: np.ndarray
    complete: bool
    rows_violated: int
    rows_repaired: int
    shifts: int
    max_violation_before: float
    max_violation_after: float


class StartpointSlot:
    """The best rejected candidate seen so far, kept as a start for a sub-NLP.

    SCIP's ``SCIPupdateStartpointHeurSubNlp`` (``heur_subnlp.c``): a point that
    failed a feasibility check is not thrown away but offered here, and the slot
    keeps the one with the lower maximum row violation, breaking a tie by the
    better (lower, minimisation-sense) objective. A later sub-NLP takes it
    (:meth:`take` empties the slot) and starts from it. Nothing here is a
    candidate incumbent: a point leaves the slot only as a start.

    Today it is a one-shot handoff: the linear shift in the native kernel's seed
    stage is the only producer, and the same seed call takes the point at once, so
    within a solve the ranking never compares two points. It is the shared slot for
    later producers (other rejected points, as in SCIP); the ranking is tested on
    its own so those can rely on it.
    """

    __slots__ = ("x", "violation", "objective", "offers", "kept")

    def __init__(self) -> None:
        self.x: Optional[np.ndarray] = None
        self.violation = math.inf
        self.objective = math.inf
        self.offers = 0
        self.kept = 0

    def offer(self, x: np.ndarray, violation: float, objective: float) -> bool:
        """Keep ``x`` if it beats the held point; returns whether it was kept.

        A point with a non-finite coordinate or violation is refused. A
        non-finite objective ranks last among equal violations.
        """
        self.offers += 1
        xv = np.asarray(x, dtype=np.float64).ravel()
        v = float(violation)
        if not (math.isfinite(v) and np.all(np.isfinite(xv))):
            return False
        o = float(objective) if math.isfinite(float(objective)) else math.inf
        if self.x is not None:
            tie = abs(v - self.violation) <= 1e-12 * max(1.0, abs(v), abs(self.violation))
            if v > self.violation and not tie:
                return False
            if tie and not o < self.objective:
                return False
        self.x, self.violation, self.objective = xv.copy(), v, o
        self.kept += 1
        return True

    def take(self) -> Optional[np.ndarray]:
        """The held point, emptying the slot (``None`` when empty)."""
        x, self.x = self.x, None
        self.violation = self.objective = math.inf
        return x


#: The active solve's start-point slot (#2441 item 1), opened by
#: ``Model.solve`` (``_heuristic_ledger.publishes_heuristic_stats``); ``None``
#: outside a solve.
_STARTPOINT: "contextvars.ContextVar[Optional[StartpointSlot]]" = contextvars.ContextVar(
    "discopt_startpoint_slot", default=None
)


@contextlib.contextmanager
def startpoint_scope():
    """Publish a fresh :class:`StartpointSlot` for the block (one per solve)."""
    slot = StartpointSlot()
    token = _STARTPOINT.set(slot)
    try:
        yield slot
    finally:
        _STARTPOINT.reset(token)


def current_startpoint_slot() -> Optional[StartpointSlot]:
    """The active solve's slot, or ``None`` outside a solve."""
    return _STARTPOINT.get()


def linear_shift_eligible(model: Model, evaluator: NLPEvaluator) -> np.ndarray:
    """Columns that enter every constraint row affinely: the only ones a linear
    shift may move (#2441 item 1).

    Read structurally from each constraint body with
    :func:`discopt._relax.sparsity._collect_nonlinear_columns`, which
    over-approximates the nonlinear set (``x**1`` counts as nonlinear), so a column
    is called affine only when it is. The objective is not a row: a column that
    enters only the objective nonlinearly is still eligible (moving it changes the
    objective, which the caller re-evaluates). Cached on the evaluator, whose row
    set it describes.
    """
    from discopt._relax.sparsity import _collect_nonlinear_columns

    cached = getattr(evaluator, "_discopt_linear_shift_eligible", None)
    if cached is not None:
        return cast(np.ndarray, cached)
    nonlin: set[int] = set()
    for _start, _stop, con in evaluator.constraint_row_map():
        _collect_nonlinear_columns(con.body, model, nonlin)
    eligible = np.ones(int(evaluator.n_variables), dtype=bool)
    if nonlin:
        eligible[np.fromiter(nonlin, dtype=np.int64, count=len(nonlin))] = False
    setattr(evaluator, "_discopt_linear_shift_eligible", eligible)
    return eligible


def linear_shift(
    evaluator: NLPEvaluator,
    x: np.ndarray,
    *,
    model: Optional[Model] = None,
    feastol: float = 1e-9,
) -> Optional[LinearShift]:
    """Shift columns that enter violated rows linearly so those rows close (#2441 item 1).

    The idea is SCIP's ``proposeFeasibleSolution`` (``cons_nonlinear.c``): for a
    point rejected on its rows, move a variable that enters a violated row
    affinely, and no other row harmfully, by exactly the amount that closes the
    violation. Integer columns are snapped and the point is clipped into the box
    first; the shift arithmetic runs in Rust over the sparse Jacobian
    (``discopt_core::bnb::linear_shift``, which documents the rules). ``None`` when
    the evaluator has no rows or the point is not finite. The result is NOT
    verified: a caller that wants an incumbent runs ``verify_point`` on it.
    """
    from discopt import _rust
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds
    from discopt.validation.feasibility import model_integer_mask, snap_integers

    if model is None:
        model = evaluator._model
    assert model is not None
    if int(evaluator.n_constraints) == 0:
        return None
    x0 = np.asarray(x, dtype=np.float64).ravel()
    n = int(evaluator.n_variables)
    if x0.shape[0] != n or not np.all(np.isfinite(x0)):
        return None
    lb, ub = evaluator.variable_bounds
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    is_int = np.asarray(model_integer_mask(model), dtype=bool)
    xs = np.clip(np.asarray(snap_integers(model, x0), dtype=np.float64), lb, ub)
    g = np.asarray(evaluator.evaluate_constraints(xs), dtype=np.float64)
    if not np.all(np.isfinite(g)):
        return None
    cl, cu = _infer_constraint_bounds(evaluator)
    import scipy.sparse as _sp

    # The evaluator contract allows a dense (m, n) array here (the JAX evaluator's
    # fallback when its sparsity machinery is unavailable): accept both.
    _j = evaluator.evaluate_sparse_jacobian(xs)
    jac = _j.tocsc() if _sp.issparse(_j) else _sp.csc_matrix(np.asarray(_j, dtype=np.float64))
    jac.sort_indices()
    grad = np.asarray(evaluator.evaluate_gradient(xs), dtype=np.float64)
    if not np.all(np.isfinite(grad)):
        grad = np.zeros(n)
    cl = np.asarray(cl, dtype=np.float64)
    cu = np.asarray(cu, dtype=np.float64)
    eligible = linear_shift_eligible(model, evaluator)

    def _kernel(lo, up, x_in, g_in, tol):
        return _rust.linear_shift_repair(
            np.asarray(jac.indptr, dtype=np.int64),
            np.asarray(jac.indices, dtype=np.int64),
            np.asarray(jac.data, dtype=np.float64),
            eligible,
            is_int,
            lb,
            ub,
            grad,
            lo,
            up,
            x_in,
            g_in,
            float(tol),
        )

    out = _kernel(cl, cu, xs, g, feastol)
    x_out = _polish_onto_bounds(
        evaluator, _kernel, jac, cl, cu, np.asarray(out["x"], dtype=np.float64)
    )
    return LinearShift(
        x=x_out,
        complete=int(out["rows_repaired"]) == int(out["rows_violated"]),
        rows_violated=int(out["rows_violated"]),
        rows_repaired=int(out["rows_repaired"]),
        shifts=int(out["shifts"]),
        max_violation_before=float(out["max_violation_before"]),
        max_violation_after=float(out["max_violation_after"]),
    )


def _raw_excess(g: np.ndarray, cl: np.ndarray, cu: np.ndarray) -> np.ndarray:
    """Per-row distance outside ``[cl, cu]`` with no tolerance (``1e20`` = no bound)."""
    up = np.where(cu < 1e20, g - cu, 0.0)
    lo = np.where(cl > -1e20, cl - g, 0.0)
    return np.maximum(np.maximum(up, lo), 0.0)


def _polish_onto_bounds(evaluator, kernel, jac, cl, cu, x1: np.ndarray) -> np.ndarray:
    """Move a shifted inequality row that rounding left just outside its bound back
    inside it (#2441 item 1).

    The kernel closes a row exactly at its bound, so the evaluated row can sit a few
    ulp outside it: inside every tolerance, but above the float-noise floor of the
    post-solve repair (:func:`discopt.validation.feasibility.repair_point`), which
    then rewrites the published incumbent. Measured: ``ex14_1_9`` with rows x1e-3
    left a row at +1.8e-14 and the repair fired. One more kernel pass aims each such
    row inside its bound by twice its excess plus a 16-ulp noise margin. Every other
    row is held at its current activity, so it still blocks a harmful move (the lock
    rule) and is not itself shifted. The polished point is kept only if no row ends
    further outside its bound and the largest excess falls; otherwise ``x1`` is
    returned unchanged. Equality rows are left alone: no shift lands strictly
    inside them.
    """
    g1 = np.asarray(evaluator.evaluate_constraints(x1), dtype=np.float64)
    if not np.all(np.isfinite(g1)):
        return x1
    e1 = _raw_excess(g1, cl, cu)
    eq = (cl > -1e20) & (cu < 1e20) & (cl == cu)
    target = (e1 > 0.0) & ~eq
    if not target.any():
        return x1
    eps = np.finfo(np.float64).eps
    bnd = np.where(cu < 1e20, np.abs(cu), 0.0) + np.where(cl > -1e20, np.abs(cl), 0.0)
    term = np.asarray(abs(jac) @ np.abs(x1), dtype=np.float64).ravel()
    margin = 2.0 * e1 + 16.0 * eps * (term + np.abs(g1) + bnd)
    over = target & (cu < 1e20) & (g1 > cu)
    under = target & (cl > -1e20) & (g1 < cl)
    # Hold every other row where it is (its activity, widened into its bounds), so
    # the lock rule still sees its finite sides and feastol 0 shifts nothing else.
    lo = np.where(cl > -1e20, np.minimum(cl, g1), cl)
    up = np.where(cu < 1e20, np.maximum(cu, g1), cu)
    up = np.where(over, cu - margin, up)
    lo = np.where(under, cl + margin, lo)
    out = kernel(lo, up, x1, g1, 0.0)
    x2 = np.asarray(out["x"], dtype=np.float64)
    g2 = np.asarray(evaluator.evaluate_constraints(x2), dtype=np.float64)
    if not np.all(np.isfinite(g2)):
        return x1
    e2 = _raw_excess(g2, cl, cu)
    if np.all(e2 <= e1) and float(e2.max()) < float(e1.max()):
        return x2
    return x1


def complete_dependent_columns(
    evaluator: NLPEvaluator,
    x: np.ndarray,
    unknown: np.ndarray,
    *,
    rtol: float = 1e-10,
    max_secant: int = 4,
) -> Optional[np.ndarray]:
    """Values for the ``unknown`` columns of ``x`` from the equality rows that
    define them, or ``None`` when some unknown is not determined.

    Built for a factorable lift (``_fr_aux_*`` columns, each defined by an equality
    row ``w - f(x) == 0`` or, after a cleared division, ``w * D - N == 0``): the
    original columns are known, and the auxes are filled in dependency order. A
    sweep takes every equality row with exactly one unknown column in its Jacobian
    pattern and solves that row for it by secant steps from its current value (one
    step is exact when the row is affine in the unknown); rows of one sweep share no
    unknown, so a sweep is one batch of evaluations. Nothing is clipped to a box:
    the caller verifies the completed point, which is a candidate only.
    """
    x = np.asarray(x, dtype=np.float64).copy()
    unknown = np.asarray(unknown, dtype=bool).copy()
    if not unknown.any():
        return x
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    cl, cu = (np.asarray(v, dtype=np.float64) for v in _infer_constraint_bounds(evaluator))
    rows, cols = evaluator.jacobian_structure()
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    eq = (
        np.isfinite(cl) & np.isfinite(cu) & (np.abs(cu - cl) <= 1e-12 * np.maximum(1.0, np.abs(cl)))
    )
    while unknown.any():
        on = unknown[cols] & eq[rows]
        n_unknown = np.bincount(rows[on], minlength=cl.shape[0])
        pick: dict[int, int] = {}  # unknown column -> its defining row
        for r, c in zip(rows[on].tolist(), cols[on].tolist()):
            if n_unknown[r] == 1 and c not in pick:
                pick[c] = r
        if not pick:
            return None
        pc = np.fromiter(pick.keys(), dtype=np.int64)
        pr = np.fromiter(pick.values(), dtype=np.int64)
        target = cl[pr]
        if not np.all(np.isfinite(x[pc])):
            x[pc] = 0.0
        a = x[pc].copy()
        ga = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)[pr] - target
        b = a + np.maximum(1.0, np.abs(a)) * 1e-3
        for _ in range(max_secant):
            x[pc] = b
            gb = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)[pr] - target
            done = np.abs(gb) <= rtol * np.maximum(1.0, np.abs(target))
            if np.all(done):
                break
            slope = gb - ga
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(done, b, b - gb * (b - a) / slope)
            if not np.all(np.isfinite(step)):
                return None
            a, ga, b = b, gb, step
        else:
            x[pc] = b
            g = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)[pr] - target
            if not np.all(np.abs(g) <= rtol * np.maximum(1.0, np.abs(target))):
                return None
        unknown[pc] = False
    return x


@attributed("linear_shift_repair", declined=lambda: None)
def linear_shift_candidate(
    evaluator: NLPEvaluator,
    x: np.ndarray,
    *,
    model: Optional[Model] = None,
    lift: Optional[tuple[NLPEvaluator, np.ndarray]] = None,
) -> Optional[np.ndarray]:
    """In-solve linear-shift repair (#2441 item 1): the shifted point when every
    violated row closed, else ``None``.

    ``lift=(lift_evaluator, lift_x)`` is for a solve on a factorable lift whose
    first ``len(x)`` columns are ``evaluator``'s model: the shift runs on that
    source model (on the lift, every aux-definition row a rounded integer moves is
    violated and none can be shifted), then the aux columns are recomputed from
    their defining rows (:func:`complete_dependent_columns`, ``lift_x`` supplying
    their starting values) and the returned point is in lift coordinates.

    A point the shift could not fully repair is offered to the active solve's
    :class:`StartpointSlot` (ranked by its remaining maximum violation), so a later
    sub-NLP can start from it. Inside a solve it runs unless the
    ``linear_shift_repair`` heuristic is switched off (``"auto"`` is on since its
    §5 panel); the returned point is a candidate the caller verifies.
    """
    sh = linear_shift(evaluator, x, model=model)
    if sh is None:
        return None
    point: Optional[np.ndarray] = sh.x
    if lift is not None:
        lift_ev, lift_x = lift
        full = np.asarray(lift_x, dtype=np.float64)[: lift_ev.n_variables].copy()
        n = sh.x.shape[0]
        full[:n] = sh.x
        unknown = np.arange(full.shape[0]) >= n
        point = complete_dependent_columns(lift_ev, full, unknown)
    if point is None:
        return None
    if sh.complete:
        return point
    slot = _STARTPOINT.get()
    if slot is not None:
        # A non-finite objective (a domain error) ranks last; see ``offer``.
        slot.offer(point, sh.max_violation_after, float(evaluator.evaluate_objective(sh.x)))
    return None


def _check_constraint_feasibility(
    evaluator: NLPEvaluator,
    x: np.ndarray,
    tol: float = 1e-6,
    rtol: float = 1e-9,
    cl: Optional[np.ndarray] = None,
    cu: Optional[np.ndarray] = None,
) -> bool:
    """Check that ``x`` satisfies the model's constraints to within tolerance.

    A pure ABSOLUTE tolerance (``tol``) is too strict for constraints built from
    large-magnitude nonlinear terms: an objective-linking row such as
    ``592*x1**0.65 + ... - objvar <= 0`` evaluates as the difference of two
    quantities near 1.5e5, so its floating-point cancellation noise alone is
    ~1e-6 -- exactly the absolute tolerance. discopt then rejects a genuinely
    optimal point (prob07: the true global basin at obj 154990 carries a 2.4e-6
    residual on that one row and was discarded, leaving a worse 162070 incumbent)
    while BARON, which scales feasibility by constraint magnitude, accepts it.

    Use the conventional combined test ``|viol| <= tol + rtol*scale``, capped by
    ``feasible_distance_cap`` (#1254), where the
    per-row ``scale`` is the absolute linearized magnitude ``sum_j |J_ij|*|x_j|``
    -- the size of the row's additive terms, derived from the Jacobian and NOT
    from the (possibly +/-1e20 sentinel) bound values, so an unbounded row cannot
    inflate the tolerance. ``rtol`` is kept extremely tight (1e-9) so this only
    ever forgives cancellation noise proportional to the terms; any violation of
    real consequence is still rejected. The absolute test is tried first and the
    Jacobian (the only added cost) is evaluated only for rows that fail it, so
    well-scaled feasible points keep the original cheap path unchanged.

    ``cl``/``cu`` override the evaluator's own inferred row bounds, for a caller
    that already holds the bounds its rows were built with (see
    :func:`row_violations`); :func:`scaled_violation_ratio` reports the same test
    as a magnitude, for a caller that must RANK two points rather than judge one.

    **This is a heuristic's accept gate, NOT the incumbent verifier.** To judge
    whether a point may BE an incumbent, call
    :func:`discopt.validation.feasibility.verify_point` — the single verifier
    every incumbent-promoting path agrees on (#908). The two differ on both
    halves of the job and must not be substituted for one another:

    * This function tests constraint rows only. ``verify_point`` additionally
      checks variable bounds and integrality, and snaps integers first (#1380).
      Using this one to verify an incumbent leaves those two conditions
      **entirely unchecked**.
    * This function is deliberately ~1000x stricter on the rows it does test
      (``tol + rtol*scale``, ``rtol=1e-9``, against ``verify_point``'s
      ``abs_tol*rowscale`` at 1e-6). Being conservative about what a *heuristic
      proposes* is sound; applying that bar to an incumbent the solver already
      holds reports failures that are not failures.

    Measured (gasnet, #1435's panel): a legitimate incumbent violating one row
    by 3.5e-5 — first-order distance to that row's surface 1.7e-9 — is rejected
    here (tolerance 3.26e-5) and accepted by ``verify_point`` (3.16e-2). A
    corpus panel used this function as its Gate 1 incumbent check and reported a
    cert-clean FAIL on that instance in both arms.
    """
    if evaluator.n_constraints == 0:
        return True
    viol = row_violations(evaluator, x, cl, cu)
    # The cheap early-out survives only for rows the distance cap (#1254) cannot
    # reach: exactly-satisfied rows, the common case, decided with no Jacobian.
    # The cap's floor shrinks with the row's gradient (#2312), so it has no
    # positive lower bound and any violated row needs the row's gradient before
    # it can be judged: ``viol <= tol`` alone is exactly the test that accepted a
    # point 0.87 away, in a variable whose whole box is 3 wide, from satisfying
    # its row.
    if viol.size == 0 or bool(np.all(viol <= 0.0)):
        return True
    # Re-test against the scaled tolerance — loosened on rows built from large
    # terms (cancellation noise), capped by the first-order distance to the row's
    # surface — before deciding.
    try:
        # #1619 B-12a: CSR from the tape evaluator (exactly the same matrix), so
        # this screen is O(nnz); the dense scatter made it quadratic in the mesh.
        jac = screen_jacobian(evaluator, x)
        scale = _scale_from_jacobian(jac, x)
        grad = _row_gradient_norms(evaluator, jac, x, cl, cu)
        plain = jacobian_row_gradient_norms(jac)
    except Exception:
        # No Jacobian, so neither half of the scaled test can be formed. Fall back
        # to the plain absolute verdict, which is exactly what this function
        # returned before the cap existed: a point inside ``tol`` short-circuited
        # to True above, and one outside it reached this ``except`` and returned
        # False. Same answer, same direction, no Jacobian.
        return bool(np.all(viol <= tol))
    n = viol.size
    refused = np.nonzero(~(viol <= combined_tolerance(scale[:n], tol, rtol, grad[:n], plain[:n])))[
        0
    ]
    if refused.size == 0:
        return True
    # A recentred row's own rounding is no violation of the declared row.
    return recentred_rows_hold(evaluator, x, refused, viol[refused], plain[refused])


def row_violations(
    evaluator: NLPEvaluator,
    x: np.ndarray,
    cl: Optional[np.ndarray] = None,
    cu: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-row constraint violation of ``x`` (``0`` on every satisfied row).

    ``cl``/``cu`` default to the evaluator's own inferred row bounds; pass them
    explicitly when the caller already holds the bounds the rows were built with.
    An evaluator carrying MORE rows than the bounds describe (a cut-augmented one)
    is truncated to the described rows: cuts are valid for the original feasible
    set, so they do not define feasibility of a point.
    """
    g = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)
    if cl is None or cu is None:
        from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

        cl, cu = _infer_constraint_bounds(evaluator)
    cl = np.asarray(cl, dtype=np.float64)
    cu = np.asarray(cu, dtype=np.float64)
    n = min(g.size, cl.size, cu.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    # The open side of a one-sided row is the +-1e20 sentinel, not a bound (#2571).
    return row_bound_excess(g[:n], cl[:n], cu[:n])


def _row_gradient_norms(
    evaluator: NLPEvaluator,
    jac: np.ndarray,
    x: np.ndarray,
    cl: Optional[np.ndarray],
    cu: Optional[np.ndarray],
) -> np.ndarray:
    """Row gradient norms for the distance cap, restricted to improving in-box moves.

    See :func:`~discopt.validation.feasibility.improving_gradient_norms` (#1284).
    An evaluator with no variable box keeps the plain sup-norm.
    """
    box = evaluator_box(evaluator)
    if box is None or box[0].size != jac.shape[1]:
        return jacobian_row_gradient_norms(jac)
    g = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)
    if cl is None or cu is None:
        from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

        cl, cu = _infer_constraint_bounds(evaluator)
    cl = np.asarray(cl, dtype=np.float64)
    cu = np.asarray(cu, dtype=np.float64)
    m = jac.shape[0]
    direction = np.zeros(m, dtype=np.float64)
    k = min(m, g.size, cl.size, cu.size)
    # An open side (the +-1e20 sentinel) is never violated (#2571).
    over = (cu[:k] < EFFECTIVE_INF) & (g[:k] > cu[:k])
    under = (cl[:k] > -EFFECTIVE_INF) & (g[:k] < cl[:k])
    direction[:k] = np.where(over, 1.0, np.where(under, -1.0, 0.0))
    lb, ub, int_mask = box
    return improving_gradient_norms(jac, x, lb, ub, direction, int_mask)


def row_term_scale(evaluator: NLPEvaluator, x: np.ndarray) -> np.ndarray:
    """Per-row absolute linearized magnitude ``sum_j |J_ij| * |x_j|``.

    The size of the row's additive terms, taken from the Jacobian and NOT from the
    (possibly +/-1e20 sentinel) bound values, so an unbounded row cannot inflate a
    tolerance built on it.
    """
    return _scale_from_jacobian(evaluator.evaluate_jacobian(x), x)


def _scale_from_jacobian(jac, x: np.ndarray) -> np.ndarray:
    """:func:`row_term_scale` from a Jacobian already in hand — the tolerance needs
    the row scale AND the row gradient norm, and evaluating the Jacobian twice for
    them is pure waste.

    Non-finite Jacobian entries contribute NOTHING (#1491). The tape reports the
    honest ``inf``/``NaN`` slope at a ``sqrt`` edge, and ``inf * |x_j|`` is ``NaN``
    at ``x_j = 0`` -- which made every comparison against the tolerance False and
    rejected a point 7e-8 from ``t <= sqrt(x)`` as infeasible -- and ``inf`` for
    ``x_j != 0``, which would make the tolerance infinite and accept ANY violation.
    Dropping the entry keeps the scale finite and only ever *shrinks* this
    loosening term, so the test can never become more permissive through it.
    """
    import scipy.sparse as _sp

    if _sp.issparse(jac):
        # #1619: same rule on the stored entries; an unstored entry is exactly 0
        # and contributes 0 either way. ``np.asarray`` on a sparse matrix would
        # return a 0-d object array instead of raising.
        a = _sp.csr_matrix(jac, dtype=np.float64, copy=True)
        a.data = np.abs(a.data)
        a.data[~np.isfinite(a.data)] = 0.0
        return np.asarray(a @ np.abs(np.asarray(x, dtype=np.float64)), dtype=np.float64)
    jac = np.abs(np.asarray(jac, dtype=np.float64))
    jac = np.where(np.isfinite(jac), jac, 0.0)
    return jac @ np.abs(np.asarray(x, dtype=np.float64))


def combined_tolerance(
    scale: np.ndarray,
    tol: float = 1e-6,
    rtol: float = 1e-9,
    grad_inf: Optional[np.ndarray] = None,
    plain_inf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """The per-row threshold of the combined feasibility test.

    ``plain_inf`` is the row's plain gradient sup-norm over every column, which
    holds the distance cap's absolute floor to the distance rule (#2312); omitted,
    ``grad_inf`` stands in for it.

    ``tol + rtol*scale`` is the loosening half — it forgives cancellation noise
    proportional to a row's terms. ``grad_inf`` (``max_j |J_ij|``) adds the
    tightening half (#1254): the point must also sit within
    ``FEASIBLE_DISTANCE_TOL`` of the row's surface in VARIABLE space, so a row
    that is nearly flat in every variable can no longer vouch for a point that no
    small move would make feasible. Omit ``grad_inf`` and only the loosening half
    applies, exactly as before it existed.

    One definition, used by every site that decides or reports against that test,
    so a threshold and the number compared to it can never drift apart.

    THIS IS DELIBERATELY STRICTER THAN ``verify_point``; DO NOT "FIX" IT (#1449).
    This gate is a heuristic PRE-FILTER, not the incumbent guard. The judge
    downstream, :func:`discopt.validation.feasibility.verify_point`, allows
    ``abs_tol*max(anchor, scale)``, which on a row whose terms are of magnitude
    3.16e4 is 3.16e-2 against this function's 3.26e-5 -- a ~970x gap. #1449
    proposed closing it. The gap is real and so is the discarded work: re-running
    ``verify_point`` on every rejection this gate made during real solves, 8 of 57
    compared rejections (14.0 %) on a 119-instance MINLPLib sample were points
    ``verify_point`` accepts outright (1 of 62 on the vendored corpus).

    Closing it changes nothing. A 117-instance differential panel at 20 s/instance
    (alignment ON vs OFF, interleaved) was cert-clean -- no bound above a reference
    optimum, no certification regression, every incumbent independently verified --
    and NEUTRAL: 30/30 instances certified, 61/61 with an incumbent, total wall
    +0.15 %, dual bound 6 tighter / 8 looser. Its single objective difference
    (``autocorr_bern40-20``) did not reproduce: 8 interleaved repeats per arm gave
    OFF -50223.5 +/- 158.0 and ON -50236.0 +/- 117.8, with the best value of all 16
    runs found by the OFF arm. The implementation was retired under CLAUDE.md §5's
    three-outcome rule rather than left as a stalled flag. Rejected points the
    judge would accept are evidently not points that become better incumbents --
    the pump goes on to find an equivalent one. Reopen only with evidence of a
    primal LOSS attributable to this threshold, not of a rejection count.
    """
    scale = np.asarray(scale, dtype=np.float64)
    allowed = tol + rtol * scale
    if grad_inf is None:
        return allowed
    return np.minimum(allowed, feasible_distance_cap(grad_inf, scale, plain_inf))


def scaled_violation_ratio(
    evaluator: NLPEvaluator,
    x: np.ndarray,
    cl: Optional[np.ndarray] = None,
    cu: Optional[np.ndarray] = None,
    tol: float = 1e-6,
    rtol: float = 1e-9,
) -> float:
    """How far outside the rows ``x`` sits, as a MULTIPLE of the combined tolerance.

    ``max_i viol_i / (tol + rtol*scale_i)``: the same quantity
    :func:`_check_constraint_feasibility` decides with, reported as a number rather
    than a bool. ``<= 1.0`` holds exactly when that function accepts, so two points
    can be RANKED by feasibility on the arbiter's own scale -- which is what a
    caller choosing between an incumbent and a candidate replacement needs, and
    what a bool cannot express. Raises rather than degrading to a verdict if the
    Jacobian cannot be evaluated (CLAUDE.md §7).
    """
    if evaluator.n_constraints == 0:
        return 0.0
    viol = row_violations(evaluator, x, cl, cu)
    if viol.size == 0 or not bool(np.any(viol > 0.0)):
        return 0.0
    jac = screen_jacobian(evaluator, x)
    scale = _scale_from_jacobian(jac, x)
    grad = _row_gradient_norms(evaluator, jac, x, cl, cu)
    plain = jacobian_row_gradient_norms(jac)
    n = viol.size
    return float(np.max(viol / combined_tolerance(scale[:n], tol, rtol, grad[:n], plain[:n])))


# --- The false-primal screen (#772 / #815 / #1061) ---------------------------
#
# Two call sites ask the same question with the same intended meaning: is this
# point GROSSLY infeasible in the original problem -- wrong in a way no converged
# solve could ever produce? They are the final incumbent guard in
# ``modeling/core.py`` and the single-NLP source screen in ``solver.py``. Both
# used to spell the answer inline as ``tol=1e-3``, and both therefore inherited
# ``rtol``'s ACCEPTANCE default of 1e-9.
#
# That combination is not "loose". It loosens only the ABSOLUTE leg (1000x, from
# 1e-6 to 1e-3) while leaving the RELATIVE leg at the value calibrated for
# accepting an incumbent, so on a row whose terms are large the screen collapses
# to an absolute-only test -- exactly the scale blindness the docstring above
# describes for prob07. Measured on nvs05 (#1061): row 2 has scale
# ``sum_j |J_2j|*|x_j| = 73674``, and a point whose RELATIVE residual on that row
# is 2.8e-8 -- converged by IPOPT's own default tolerance, and 1e-7 per component
# away from the point the very same solver certifies as optimal -- carries an
# absolute residual of 2.06e-3 and read as a false primal. The default path sits
# at 1.34e-4 on that row, a factor of 7.5 from tripping: a landmine, not a margin.
#
# So the screen loosens BOTH legs by the same 1000x, which is what "the same test,
# a thousand times looser" actually means. On a well-scaled row (scale ~1) the
# behaviour is unchanged at ``1e-3``; on nvs05's row 2 the threshold becomes
# ``1e-3 + 1e-6*73674 = 0.075``, still an order of magnitude below the smallest
# genuine false primal on record (the #770 violations were 0.4-17.6) and four
# orders of magnitude tighter than a mutation-scale error, whose residual is
# comparable to the row's OWN magnitude rather than 1e-8 of it.
#
# Defined once, here, because the two sites must never drift apart: solver.py's
# comment already says it uses "the SAME loose check" as core.py's, and the only
# thing keeping that true was that both had the same literal typed into them.
FALSE_PRIMAL_ATOL = 1e-3
FALSE_PRIMAL_RTOL = 1e-6


def passes_false_primal_screen(evaluator: NLPEvaluator, x: np.ndarray) -> bool:
    """Is ``x`` free of any GROSS infeasibility in ``evaluator``'s problem?

    The deliberately-loose screen used to refuse a false primal (#772/#815). It is
    not a feasibility test -- :func:`_check_constraint_feasibility` at its default
    tolerances is -- and must never be used as one: it is calibrated to flag only
    a violation no converged solve could produce, so that it can never withhold a
    point that is feasible within the solver's own tolerance.

    Scale-aware in both legs (see the note above); returns ``True`` when the point
    passes, i.e. when there is no reason to suspect a false primal.
    """
    return _check_constraint_feasibility(
        evaluator, x, tol=FALSE_PRIMAL_ATOL, rtol=FALSE_PRIMAL_RTOL
    )


def _heur_fixing_screen_enabled() -> bool:
    """Whether root heuristics skip integer fixings already known to fail (#2143).

    **Default ON** (graduated 2026-11-05, #2143, on its CLAUDE.md §5 panel and the owner's #2143
    rule: syngas hull certifies at 120 s and nothing is lost); ``0`` opts out to the legacy
    path. Row in
    ``docs/dev/flag-retirement-audit.md``. Two pieces, one question each -- "has
    this fixing already been shown to give nothing?":

    * :func:`integer_local_search` keeps a :class:`_FixingMemo` for the call and
      does not re-pose a fixing ``subnlp`` already refused by a proof over the
      fixed box (integer rows, node FBBT, the reduced pose's fixed rows), nor the
      SAME start (integers and continuous values bit-identical) whose NLP ended
      without a point on any status but ``TIME_LIMIT``. The work budget is charged
      exactly as if the sub-NLP had run, so the search visits the same fixings in
      the same order: only the repeated solve is skipped.
    * :func:`round_and_fix` screens each round's fixing with the same two
      refutations ``subnlp`` runs (:func:`_refuted_by_integer_rows`,
      :func:`_implied_box`) before its NLP and before :func:`_repair_to_feasible`;
      a refuted round solves nothing and does not spend the repair. With a
      built-in NLP backend and no wall cap it also skips an objective projection
      identical (start, pinned box, options) to one that already completed without
      a point in the same call (#2958); the round, its draws and the repair run as
      before.

    Measured on GDPlib ``syngas`` under hull (#2143 diagnosis): the root ILS posed
    7 sub-NLPs on ONE fixing at 3.5-4.2 s each (30.2 s); every one of the pump's
    5 rounds was FBBT-refuted (all but the first also integer-row refuted), and the
    pump spent 29.1 s on 5 capped NLPs and a 12.7 s repair. Inside the LOA route's
    native-kernel seed, 25 of 25 ILS sub-NLPs posed the same start.

    Why it is not simply ON: the pump half changes which round the repair runs on,
    so the pump's trajectory is not the legacy one, and the memo assumes the NLP
    backend is deterministic for an identical start. **Kill criterion**: a
    memoized fixing that a later identical pose would have solved, or a pump point
    the screen loses, on the panel.
    """
    return os.environ.get("DISCOPT_HEUR_FIXING_SCREEN", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


class _FixingMemo:
    """Integer fixings one heuristic call has already seen fail in :func:`subnlp` (#2143).

    Two kinds of failure, kept apart because they generalize differently:

    * ``refuted`` -- keyed by the integer values alone. ``subnlp`` refused the
      fixing on a proof over the fixed box (``outcome["refuted"]``): an integer
      row broken, node FBBT proving the box empty, or a fixed row of the reduced
      pose violated. None of these reads the continuous start, so ANY start with
      these integers is refused the same way.
    * ``failed`` -- keyed by the whole start, bit for bit. The NLP ran and gave
      no verified point. An NLP's outcome depends on its start (a local solver can
      fail from one start and succeed from another), so only the identical pose is
      skipped, and only when the solve did not stop on its wall clock
      (``TIME_LIMIT`` depends on machine speed, so a repeat might get further).

    Integer values come from :func:`_subnlp_start`, the same normalization
    ``subnlp`` applies, so a key names exactly the problem ``subnlp`` would pose.
    """

    def __init__(self, int_mask: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> None:
        self._int_mask = int_mask
        self._lb = lb
        self._ub = ub
        self._refuted: set[bytes] = set()
        self._failed: set[bytes] = set()
        #: Poses skipped because the integers were already refuted / the start already failed.
        self.skipped_refuted = 0
        self.skipped_failed = 0

    def _keys(self, x: np.ndarray) -> tuple[bytes, bytes]:
        x0 = _subnlp_start(x, self._int_mask, self._lb, self._ub)
        return x0[self._int_mask].tobytes(), x0.tobytes()

    def known_to_fail(self, x: np.ndarray) -> bool:
        """Whether ``subnlp`` from ``x`` is already known to return ``None``; counts the skip."""
        int_key, start_key = self._keys(x)
        if int_key in self._refuted:
            self.skipped_refuted += 1
            return True
        if start_key in self._failed:
            self.skipped_failed += 1
            return True
        return False

    def record(self, x: np.ndarray, outcome: dict) -> None:
        """Remember a ``subnlp`` call from ``x`` that returned ``None`` with ``outcome``."""
        int_key, start_key = self._keys(x)
        if outcome.get("refuted"):
            self._refuted.add(int_key)
            return
        status = outcome.get("nlp_status")
        if status is not None and status != SolveStatus.TIME_LIMIT:
            self._failed.add(start_key)


def _subnlp_start(
    x_relax: np.ndarray, int_mask: np.ndarray, lb: np.ndarray, ub: np.ndarray
) -> np.ndarray:
    """The start :func:`subnlp` poses from ``x_relax``: integers rounded, then clipped.

    One helper so :class:`_FixingMemo` keys a fixing exactly as ``subnlp`` poses it.
    ``+ 0.0`` maps ``-0.0`` to ``0.0`` so equal starts have equal bytes.
    """
    x0 = np.asarray(x_relax, dtype=np.float64).copy()
    if np.any(int_mask):
        x0[int_mask] = np.round(x0[int_mask])
        x0 = np.clip(x0, lb, ub)
    return x0 + 0.0


@attributed("subnlp")
@_stops_at_solve_deadline
def subnlp(
    model: Model,
    x_relax: np.ndarray,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    integer_tol: float = 1e-5,
    feas_tol: float = 1e-6,
    evaluator: Optional[NLPEvaluator] = None,
    time_budget: Optional[float] = None,
    outcome: Optional[dict] = None,
    bound_refutation: bool = False,
) -> Optional[tuple[np.ndarray, float]]:
    """SubNLP-style primal heuristic: fix integers, re-solve continuous NLP.

    Given a relaxation point ``x_relax``:
    1. Round integer variables to their nearest integer value and tighten
       their bounds to that single value (fixed). For pure-continuous models,
       this step is a no-op.
    2. Solve the resulting continuous NLP from ``x_relax`` as warm start.
    3. Verify that the returned point is integer-feasible (trivial when
       integers are fixed) and constraint-feasible.

    Args:
        model: The optimization model.
        x_relax: Relaxation point (NLP-relaxed solution at a B&B node).
        backend: ``solve_nlp(evaluator, x0, options=...)`` callable. If None,
            uses :func:`discopt.solvers.nlp_backend.get_nlp_solver('auto')`.
        nlp_options: Options dict forwarded to the NLP backend.
        integer_tol: Tolerance for declaring integer feasibility.
        feas_tol: Tolerance for declaring constraint feasibility.
        evaluator: Pre-built NLPEvaluator; one is constructed if omitted.
        time_budget: Optional wall-clock cap (seconds) for the inner NLP solve.
            When set (and positive), it is forwarded to the backend as the
            ``max_wall_time`` option so a single subNLP solve cannot run past the
            caller's deadline. Unaccepted by backends that ignore the key (it is
            silently skipped there). An explicit ``max_wall_time`` already in
            ``nlp_options`` takes precedence.
        outcome: Optional dict this call fills with why it returned what it did
            (#2143), for a caller that memoizes failed fixings
            (:class:`_FixingMemo`): ``"refuted"`` is set to ``"integer_rows"``,
            ``"dag_fbbt"``, ``"fbbt"`` or ``"reduced"`` when the integer fixing itself was proved
            to admit no point (a proof over the fixed box, independent of the
            start), and ``"nlp_status"`` to the backend's :class:`SolveStatus`
            when an NLP was solved (``"nlp_raised"`` when it raised).
        bound_refutation: When true (and ``time_budget`` is set), ``time_budget``
            also bounds the node-FBBT refutation's nonlinear pass, which otherwise
            runs to the solve's deadline (#2431). The native kernel's seed sets it:
            there that pass alone ran 13 s inside a 3 s budget (autocorr_bern35-18
            at ``time_limit=30``) and carried the seed 4.6 s past its own cap. It is
            not the default because, measured on tspn10 at ``time_limit=30``, the
            Python tree's sub-NLPs then grew its tree from 505-537 nodes to 631.

    Returns:
        ``(x, obj)`` if the heuristic produced a usable integer- and
        constraint-feasible point, else ``None``.
    """
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")

    if evaluator is None:
        evaluator = cached_evaluator(model)

    int_mask = _get_integer_mask(model)
    lb_orig, ub_orig = _get_variable_bounds(model)

    x0 = _subnlp_start(x_relax, int_mask, lb_orig, ub_orig)
    _t_entry = _now()
    # #2491: inside the heuristics-first phase the call keeps to ``time_budget`` in
    # all: the refutation pass gets at most a quarter of it and the NLP what is left
    # (``first_point_budget``). Elsewhere #2431's split stands.
    _phase_split = time_budget is not None and time_budget > 0.0 and first_point_budget()
    _budget_deadline = (
        _t_entry + float(time_budget) * (0.25 if _phase_split else 1.0)
        if (bound_refutation or _phase_split) and time_budget is not None and time_budget > 0.0
        else None
    )
    if outcome is None:
        outcome = {}

    # Fix integer variables by rounding and clamping bounds to that value.
    # We mutate the model variables' bounds in-place and restore afterwards
    # since NLPEvaluator.variable_bounds reads from the model on each call.
    with model.saved_bounds():
        if np.any(int_mask):
            # #1775 G6.2: with the integers fixed, a linear row over integers only
            # is a constant. If the assignment breaks one, no continuous
            # completion exists, so do not solve for one. Measured on the GDP
            # panel's big-M eight_process: integer_local_search spent 4.9 s on 24
            # sub-NLPs, every one breaking a ``sum_k y_k == 1`` row.
            # #2723: inside the phase the screen's one-time row extraction keeps to
            # the refutation share too (0.9 s on watercontamination0202's 107,209
            # rows, unbounded, ahead of the NLP). Elsewhere it is unbounded as before.
            if _refuted_by_integer_rows(
                model, int_mask, x0, feas_tol, _budget_deadline if _phase_split else None
            ):
                outcome["refuted"] = "integer_rows"
                return None

            # #2492: the Rust DAG FBBT on the fixed box, before node FBBT and the NLP
            # (``_subnlp_dag_refute_enabled``). A quarter of ``time_budget`` at most.
            if _subnlp_dag_refute_enabled():
                dag_s = _SUBNLP_DAG_FBBT_MAX_S
                if time_budget is not None and time_budget > 0.0:
                    dag_s = min(_SUBNLP_DAG_FBBT_MAX_S, 0.25 * float(time_budget))
                if _refuted_by_dag_fbbt(model, int_mask, x0, lb_orig, ub_orig, dag_s):
                    outcome["refuted"] = "dag_fbbt"
                    return None

            # Tighten bounds on integer variables; ``saved_bounds`` restores them.
            offset = 0
            for v in model._variables:
                sz = v.size
                if _is_free_integer(v, model):
                    fixed = x0[offset : offset + sz].reshape(v.lb.shape)
                    v.lb = fixed.copy()
                    v.ub = fixed.copy()
                offset += sz

        # #2491: the declared SOS sets, fixed the way the integers are: every member
        # but the start's choice pinned at 0 (``_sos_zero_columns``). Without it no
        # completion could pass ``verify_point`` on an SOS model (waters, watersbp).
        _pin_columns_at_zero(model, _sos_zero_columns(model, x0))

        # #1917: with the integers fixed, node FBBT can prove the box empty
        # through rows that also hold continuous columns, which the integer-only
        # row test above cannot see. That proof is the one B&B prunes a node on
        # (``_tighten_node_bounds_with_status``), so no point this function could
        # return lives in a box it refutes. Measured on GDPlib ``modprodnet`` under
        # hull at 6d3e2f79: all 101 objective-descent sub-NLPs of the root integer
        # local search were refuted (0.05 s of FBBT each) and every one returned
        # ERROR after ~1 s of NLP, which consumed the whole 120 s before B&B left
        # the root.
        implied = None
        if np.any(int_mask) and evaluator.n_constraints > 0:
            # #2431: ``bound_refutation`` puts this pass inside ``time_budget`` too;
            # every other call is the legacy one.
            implied = (
                _implied_box(evaluator)
                if _budget_deadline is None
                else _implied_box(evaluator, deadline=_budget_deadline)
            )
            if implied[4]:
                outcome["refuted"] = "fbbt"
                return None

        # #2143 (``DISCOPT_SUBNLP_REDUCED``, default OFF): pose the NLP with the
        # columns that FBBT pins fixed and the rows over fixed columns only checked
        # here and dropped. Under hull those are an off disjunct's copies and its
        # eps-perspective rows at ``yhat ~ eps``. Verification below stays on the
        # full ``evaluator``.
        reduced = None
        if implied is not None and _subnlp_reduced_enabled():
            reduced = _reduce_subnlp(evaluator, implied, x0, feas_tol)
            if isinstance(reduced, str):  # _REDUCED_REFUTED
                outcome["refuted"] = "reduced"
                return None

        # #2491: inside the heuristics-first phase the solve stops at its first
        # row-feasible iterate, on a limited-memory Hessian; the check below
        # verifies it like any other.
        opts = subnlp_lbfgs(completion_options(_heuristic_nlp_options(nlp_options)))
        if time_budget is not None and time_budget > 0.0:
            # #2431: the whole budget even after a bounded refutation above, not
            # what it left (measured on oil at ``time_limit=30``: the native seed's
            # sub-NLPs then all failed, and the seed lost the point it finds).
            # Inside the phase, what the refutation left (#2491).
            nlp_cap = float(time_budget)
            if _phase_split:
                nlp_cap = max(1e-3, float(time_budget) - (_now() - _t_entry))
            opts.setdefault("max_wall_time", nlp_cap)

        try:
            if reduced is None or isinstance(reduced, str):
                # #2491: at a start where a row is undefined, the NLP can spend its
                # whole cap and still stop before its first step (POUNCE -13). It then
                # gets a short slice, and an attempt that stopped before its first step
                # is tried once from ``_finite_start``'s point with the time left. The
                # first try is kept: a solver can step off an undefined start itself.
                x1 = _finite_start(evaluator, x0, frozen=int_mask)
                cap = opts.get("max_wall_time")
                t_nlp = _now()
                first = opts
                if x1 is not x0 and cap is not None:
                    first = {**opts, "max_wall_time": min(1.0, 0.25 * float(cap))}
                nlp_result = backend(evaluator, x0, options=first)
                if x1 is not x0 and _failed_at_start(nlp_result):
                    retry = opts
                    if cap is not None:
                        left = float(cap) - (_now() - t_nlp)
                        retry = {**opts, "max_wall_time": max(1e-3, left)}
                    nlp_result = backend(evaluator, x1, options=retry)
            else:
                ev_solve, x0, bounds = reduced
                nlp_result = backend(ev_solve, x0, constraint_bounds=bounds, options=opts)
        except BaseException:
            # Catch BaseException — some NLP backends (e.g. pounce via PyO3)
            # raise PanicException, which is not a subclass of Exception.
            outcome["nlp_raised"] = True
            return None
        outcome["nlp_status"] = nlp_result.status

    # Accept either a converged (OPTIMAL) solve or an ITERATION_LIMIT one: an
    # interior-point solver routinely caps out one step short of its convergence
    # test at a point that is already constraint-feasible (prob07's true-global
    # basin terminates at ITERATION_LIMIT, obj 154990). The shared
    # ``_is_nlp_feasible`` gate accepts OPTIMAL only and so discarded that point,
    # leaving a worse incumbent. Trusting the returned point is sound here only
    # because subnlp re-verifies genuine constraint- and integer-feasibility
    # below (``_check_constraint_feasibility`` / ``_is_integer_feasible``), and
    # ``inject_incumbent`` enforces strict improvement -- this mirrors the
    # acceptance set ``_solve_root_node_multistart`` already uses.
    #
    # #1760: with ``_subnlp_verify_any_status()`` the solver's status
    # is not consulted at all -- the verification below is the acceptance test, and
    # it does not care how the point was reached. Measured on the optimization-book
    # II.B GDP: under POUNCE b27bdbdd the first disjunct-configuration sub-NLP
    # reaches 2791.6686 (the 4ccf1487 / PyPI-0.12.0 optimum is 2791.6684) and then
    # exits "Error in step computation"; the status gate threw the point away and
    # the solve ended with no incumbent at 8 s and at 30 s.
    if nlp_result.x is None:
        return None
    if not _subnlp_verify_any_status() and (
        nlp_result.status not in (SolveStatus.OPTIMAL, SolveStatus.ITERATION_LIMIT)
        or nlp_result.objective is None
    ):
        return None

    x_out = np.asarray(nlp_result.x, dtype=np.float64)
    if x_out.shape != x0.shape or not np.all(np.isfinite(x_out)):
        return None

    # Clip integer slots back to the rounded value (the fixed-bounds solve
    # should already yield this, but guard against tiny drifts).
    if np.any(int_mask):
        x_out = x_out.copy()
        x_out[int_mask] = np.round(x_out[int_mask])
        if not _is_integer_feasible(x_out, int_mask, tol=integer_tol):
            return None

    if not _check_constraint_feasibility(evaluator, x_out, tol=feas_tol):
        return None

    # Recompute objective at the snapped point to keep it consistent.
    obj = float(evaluator.evaluate_objective(x_out))
    return x_out, obj


#: #2827: relative distance at which two local optima count as the same value; two
#: converged solves of one optimum differ by up to 1e-6 or so.
_MULTISTART_SAME_RTOL = 1e-5


def multistart_exhausted_stop() -> bool:
    """``DISCOPT_MULTISTART_EXHAUSTED_STOP`` (#2827), default ON; ``=0`` opts out.

    The ``exhausted_stop`` a solve passes to :func:`continuous_multistart`. Read at
    call time.

    Without it the only stops are the start count, the deadline and (native seed only)
    a wall-clock stall of at least 2 s. On ``demo7`` all 64 starts end at the same
    optimum: 1.9 s of a 3.3 s solve that needs 3 nodes. The rule counts solves, not
    seconds, so it is also active under ``deterministic``.

    Entry experiment (every start traced on the 384 continuous, not proven convex
    MINLPLib instances of 2 to 200 columns, the rule replayed as a prefix cut; 320
    reach the multistart): it cuts 63 s of 432 s of multistart and gives up a better
    point on 1 (hybriddynamic_varcc). Stopping at 5 returns to the best value instead
    cuts 144 s and gives one up on 8. ``performance-plan.md`` §214.

    Primal only: the multistart offers a point to the caller's verification; no bound
    or certificate rests on when it stops.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_MULTISTART_EXHAUSTED_STOP", default=True)


def _minima_exhausted(n_minima: int, n_solves: int) -> bool:
    """The Bayesian stopping rule of Boender and Rinnooy Kan (Math. Program. 37, 1987)
    for a multistart that has seen ``n_minima`` distinct local minima in ``n_solves``
    local solves: the posterior mean ``w (n - 1) / (n - w - 2)`` of the total number of
    local minima exceeds the number seen by at most one half. Two minima take 16
    solves, three take 29.

    ``w`` is at least 2: only a model not proven convex is multistarted, so one value
    seen is not evidence of one minimum. With ``w = 1`` the rule stops after 7 solves,
    and Haverly 2 (its first 7 starts end at 400, the 8th at 600) lost its optimum."""
    if n_minima < 1:
        return False
    w = max(2, n_minima)
    spare = n_solves - w - 2
    return spare > 0 and w * (n_solves - 1) / spare <= w + 0.5


@attributed("continuous_multistart")
@_stops_at_solve_deadline
def continuous_multistart(
    model: Model,
    n_starts: int = 32,
    seed: int = 42,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    evaluator: Optional[NLPEvaluator] = None,
    deadline: Optional[float] = None,
    feas_tol: float = 1e-6,
    incumbent_obj: Optional[float] = None,
    stop_when: Optional[Callable[[np.ndarray], bool]] = None,
    stall_floor_s: Optional[float] = None,
    stall_rtol: float = 1e-6,
    stats: Optional[dict] = None,
    held_x: Optional[np.ndarray] = None,
    exhausted_stop: bool = False,
) -> Optional[tuple[np.ndarray, float]]:
    """Stratified continuous multistart for pure-continuous nonconvex models.

    Basin diversification for the one model class the primal-heuristic suite
    otherwise leaves bare (issue #188): with no integers to round, flip or dive
    on, ``round_and_fix``/``integer_local_search``/``fractional_diving``/
    RINS/RENS all no-op, and on the McCormick-LP spatial path the node NLPs
    warm-start from the parent point — so every local solve stays locked in the
    first basin the relaxation vertex happens to fall into
    (kall_congruentcircles_c51: parks at the two-row packing 1.5371 while the
    single-row global basin at 1.0730 is reachable by 3/32 stratified starts,
    every seed tried).

    Draws ``n_starts`` stratified samples over the variable box (the
    :func:`_generate_starts` Latin-hypercube-style sampler MultiStartNLP uses)
    and runs one local NLP from each, keeping the best *constraint-verified*
    point. Deadline-gated between starts; each solve is individually capped so
    one pathological start cannot eat the remaining budget.

    Scope guard: returns ``None`` untried when the model has any integer
    variable — integer models have a full heuristic arsenal already, and a
    relaxed-integer local optimum is useless as an incumbent there.

    Sound (heuristic-policy regime, CLAUDE.md §5): a primal-side finder only.
    Every returned point is re-verified with ``_check_constraint_feasibility``
    and the caller's ``inject_incumbent`` enforces strict improvement, so the
    dual bound and the certificate math are untouched by construction.

    Args:
        model: The optimization model (must be pure-continuous to act).
        n_starts: Number of stratified starting points.
        seed: RNG seed for the stratified sampler (fixed for determinism).
        backend: ``solve_nlp(evaluator, x0, options=...)`` callable. If None,
            uses :func:`discopt.solvers.nlp_backend.get_nlp_solver('auto')`.
        nlp_options: Options dict forwarded to the NLP backend.
        evaluator: Pre-built NLPEvaluator; one is constructed if omitted.
        deadline: Absolute ``time.perf_counter()`` deadline. Starts are skipped
            once it has passed; the loop never begins a solve it cannot fit.
        feas_tol: Constraint-feasibility tolerance for accepting a point.
        incumbent_obj: Current incumbent objective, if any. Purely
            informational for early exit bookkeeping — points are kept only if
            they beat it, but the caller's injection still re-checks.
        stop_when: Called on each new best point; ``True`` ends the loop with that
            point. The native-kernel seed passes its root-bound stop rule
            (#2421), so a start that attains the root bound is not followed by
            the rest of the starts.
        stall_floor_s: Wall-clock stall stop (#2430; its caller was the native-kernel seed).
            ``None`` (the default) runs every start the deadline allows. Otherwise,
            once a verified point is held, no new start begins after
            ``t_imp + max(stall_floor_s, t_imp - t_enter)``, where ``t_enter`` is when
            this call began and ``t_imp`` when the best value last improved by more
            than ``stall_rtol * max(1, |best|)``. The wait is at least the time the
            search took to reach that value, so a search that improves late keeps
            going. A smaller improvement still replaces the point but does not
            reset the clock. Clock-dependent by construction: the caller must not
            pass it under ``deterministic``.
        stall_rtol: Relative improvement that resets the stall clock.
        stats: Optional counter; ``"stall_stop"`` is incremented when the stall
            rule ends the loop (the probe counter, CLAUDE.md section 6), and
            ``"held_armed"`` when ``held_x`` arms the clock.
        held_x: A point the caller already holds (#2649). When it lies in the box
            and passes the same ``_check_constraint_feasibility`` test as a start's
            point, the stall
            clock starts at entry with its objective as the value to beat, so a
            search that never improves on it stops after ``stall_floor_s`` instead
            of running every start. It does not change what is returned: a start
            is still kept on its own merit and the caller still re-verifies. Only
            read when ``stall_floor_s`` is set.
        exhausted_stop: Stop once the starts have probably seen every local minimum
            they can reach (:func:`_minima_exhausted`, #2827). Only constraint-verified
            local optima count, told apart by value. ``False`` (the default) runs
            every start. ``stats["exhausted_stop"]`` counts the stops.

    Returns:
        ``(x, obj)`` for the best constraint-feasible local optimum found that
        beats ``incumbent_obj`` (when given), else ``None``.
    """
    int_mask = _get_integer_mask(model)
    if np.any(int_mask):
        return None
    if n_starts <= 0:
        return None

    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")
    if evaluator is None:
        evaluator = cached_evaluator(model)

    lb, ub = _get_variable_bounds(model)
    rng = np.random.default_rng(seed)
    starts = _generate_starts(lb, ub, n_starts, rng)

    opts = _heuristic_nlp_options(nlp_options)

    best_obj = float("inf") if incumbent_obj is None else float(incumbent_obj)
    best_x: Optional[np.ndarray] = None
    t_enter = _now()
    t_imp: Optional[float] = None
    stall_ref = math.inf  # the best value at the last clock reset
    held = False
    # #2827: the distinct local minimum values seen, and the verified solves behind them.
    minima: list[float] = []
    n_verified = 0
    if (
        stall_floor_s is not None
        and held_x is not None
        and np.asarray(held_x).shape == (evaluator.n_variables,)
    ):
        hx = np.asarray(held_x, dtype=np.float64)
        in_box = np.all(hx >= lb - feas_tol) and np.all(hx <= ub + feas_tol)
        if (
            np.all(np.isfinite(hx))
            and in_box
            and _check_constraint_feasibility(evaluator, hx, tol=feas_tol)
        ):
            h_obj = float(evaluator.evaluate_objective(hx))
            if math.isfinite(h_obj):
                held = True
                stall_ref = h_obj
                t_imp = t_enter
                if stats is not None:
                    stats["held_armed"] = stats.get("held_armed", 0) + 1

    for i in range(n_starts):
        remaining = np.inf if deadline is None else deadline - _now()
        if remaining <= 0.05:
            break
        if exhausted_stop and _minima_exhausted(len(minima), n_verified):
            if stats is not None:
                stats["exhausted_stop"] = stats.get("exhausted_stop", 0) + 1
            break
        if (
            stall_floor_s is not None
            and (best_x is not None or held)
            and t_imp is not None
            and _now() >= t_imp + max(float(stall_floor_s), t_imp - t_enter)
        ):
            if stats is not None:
                stats["stall_stop"] = stats.get("stall_stop", 0) + 1
            break
        solve_opts = dict(opts)
        if np.isfinite(remaining):
            # Cap the single solve so a stiff start cannot eat the whole budget,
            # while still letting a typical (sub-second) local solve converge.
            solve_opts.setdefault("max_wall_time", float(min(3.0, remaining)))
        try:
            res = backend(evaluator, starts[i], options=solve_opts)
        except BaseException as exc:
            # PyO3 backends can raise PanicException (not an Exception subclass).
            logger.debug("multistart NLP start %d failed: %s: %s", i, type(exc).__name__, exc)
            continue
        # Accept OPTIMAL or ITERATION_LIMIT — the point is independently
        # re-verified below, mirroring subnlp's acceptance set.
        if res.status not in (SolveStatus.OPTIMAL, SolveStatus.ITERATION_LIMIT):
            continue
        if res.x is None or res.objective is None:
            continue
        obj = float(res.objective)
        if not np.isfinite(obj) or (obj >= best_obj and not exhausted_stop):
            continue
        x_out = np.asarray(res.x, dtype=np.float64)
        if not _check_constraint_feasibility(evaluator, x_out, tol=feas_tol):
            continue
        # Keep the verified objective consistent with the evaluator.
        obj = float(evaluator.evaluate_objective(x_out))
        if exhausted_stop and math.isfinite(obj):
            n_verified += 1
            if not any(abs(obj - v) <= _MULTISTART_SAME_RTOL * max(1.0, abs(v)) for v in minima):
                minima.append(obj)
        if obj < best_obj:
            best_obj = obj
            best_x = x_out.copy()
            if not math.isfinite(stall_ref) or obj < stall_ref - stall_rtol * max(
                1.0, abs(stall_ref)
            ):
                stall_ref = obj
                t_imp = _now()
            if stop_when is not None and stop_when(best_x):
                break

    if best_x is None:
        return None
    return best_x, best_obj


#: Half-width floor of the window :func:`integer_local_search` resamples an integer
#: column in when a bound is infinite (or beyond exact float integers).
_RESAMPLE_HALF_WIDTH = 10
#: Above this magnitude a float bound cannot be converted to an int64 draw range and
#: is treated as no bound (2**52: every integer below it is exactly representable).
_RESAMPLE_EXACT_INT = float(2**52)


def _resample_range(lo: float, hi: float, x: float) -> tuple[int, int]:
    """The integer range ``[lo_i, hi_i]`` to draw a resampled value from.

    The column's own ``[lo, hi]`` when both bounds are finite and int64-safe, which
    is every bounded column, so their draws are unchanged. A missing side is
    replaced by a window around the current value ``x`` of half-width
    ``max(_RESAMPLE_HALF_WIDTH, |x|)``: a full-domain draw has no meaning on an
    infinite domain, and ``int(inf)`` raised ``OverflowError`` (MINLPLib
    ``ball_mk4_15``, whose integers have no upper bound).
    """
    xr = float(np.round(x)) if np.isfinite(x) else 0.0
    w = max(float(_RESAMPLE_HALF_WIDTH), abs(xr))
    lo_ok = np.isfinite(lo) and abs(lo) <= _RESAMPLE_EXACT_INT
    hi_ok = np.isfinite(hi) and abs(hi) <= _RESAMPLE_EXACT_INT
    # ``int()`` on a finite bound, as before, so a bounded column's draw is identical.
    lo_i = int(lo) if lo_ok else int(xr - w)
    hi_i = int(hi) if hi_ok else int(xr + w)
    if lo_ok and not hi_ok:
        hi_i = max(hi_i, lo_i)
    if hi_ok and not lo_ok:
        lo_i = min(lo_i, hi_i)
    return lo_i, hi_i


@attributed("integer_local_search")
@_stops_at_solve_deadline
def integer_local_search(
    model: Model,
    x_relax: np.ndarray,
    backend: Optional[Callable] = None,
    evaluator: Optional[NLPEvaluator] = None,
    nlp_options: Optional[dict] = None,
    max_restarts: int = 24,
    max_steps: int = 60,
    pair_cap: int = 40,
    time_budget: float = 3.0,
    eval_budget: Optional[int] = None,
    solve_budget: Optional[int] = None,
    deadline: Optional[float] = None,
    feas_tol: float = 1e-6,
    box: Optional[tuple[np.ndarray, np.ndarray]] = None,
    seed: int = 0,
    stats: Optional[dict] = None,
) -> Optional[tuple[np.ndarray, float]]:
    """Constraint-violation-guided integer local search (1-opt + 2-opt).

    The round-and-repair heuristics (:func:`round_and_fix`, :func:`subnlp`)
    only repair the *continuous* variables — they take the relaxation's integer
    assignment as given. For integer-heavy nonconvex problems the relaxation's
    integers are optimal for the *relaxed* (e.g. McCormick) constraints yet
    violate the TRUE constraints, and no continuous re-solve fixes that. This
    heuristic instead searches the integer lattice directly: it descends the
    total true-constraint violation by unit moves (1-opt steepest descent; with
    pairwise 2-opt moves when 1-opt stalls — essential for bilinear constraints
    such as ``x*y >= c`` where a single variable cannot move the product), then
    repairs the continuous variables and verifies true feasibility via
    :func:`subnlp` at each local minimum. A few perturbation restarts escape
    shallow local minima.

    Sound by construction: only points that pass subnlp's integer- and
    constraint-feasibility checks are returned, so the caller may inject them as
    incumbents without affecting any dual bound or certification. The cost is
    bounded by ``eval_budget``/``solve_budget`` (deterministic operation counts),
    ``max_restarts`` and ``max_steps``; 2-opt is skipped when the integer count
    exceeds ``pair_cap`` to avoid the O(n^2) neighbourhood blowing up on large
    models.

    **Determinism (issue #912).** How far this search gets used to be decided by
    a wall clock (``time_budget``), which made the incumbent it returns — and
    therefore the whole B&B tree below it — a function of machine speed: the
    descent routinely never converges, so on the measured cliff case ``gear2``
    closed in 3 nodes with a 5 s budget and 91 nodes with 3 s. The extent is now
    counted in deterministic operations (:mod:`discopt._work_budget`): whichever
    of the evaluation cap and the sub-NLP-solve cap is reached first ends the
    search. The two are counted separately because they differ in cost by four
    orders of magnitude and by a 27x-varying ratio, so no single currency prices
    both (see the module docstring). ``deadline`` remains a *backstop* for the
    caller's ``time_limit`` — it decides when to stop, never how much work to do.
    Setting both budgets to 0 (``DISCOPT_ILS_EVAL_BUDGET=0
    DISCOPT_ILS_SOLVE_BUDGET=0``) restores the legacy wall-clock gate on
    ``time_budget``.

    Args:
        model: The optimization model.
        x_relax: Relaxation point (a B&B node's relaxed solution).
        backend: NLP backend for the continuous repair; resolved via
            ``get_nlp_solver('auto')`` when None.
        evaluator: Pre-built NLPEvaluator; one is constructed if omitted.
        nlp_options: Options forwarded to the NLP backend during repair.
        max_restarts: Number of perturbation restarts.
        max_steps: Max descent steps per restart.
        pair_cap: Max integer count for which 2-opt is enabled.
        time_budget: Legacy wall-clock budget in seconds. Used **only** when both
            deterministic budgets are disabled (set to 0).
        eval_budget: Max constraint/objective evaluations for the whole call.
            ``None`` resolves it from ``SolverTuning.ils_eval_budget``.
        solve_budget: Max continuous-repair sub-NLP solves for the whole call.
            ``None`` resolves it from ``SolverTuning.ils_solve_budget``.
        deadline: Absolute ``time.perf_counter()`` timestamp of the caller's
            overall solve deadline. A backstop only — it stops the search when
            the user's ``time_limit`` is up, and never decides how much work a
            within-limit search does.
        feas_tol: Constraint feasibility tolerance.
        seed: RNG seed for reproducible perturbations.
        stats: Optional dict filled with ``subnlp_calls`` (sub-NLPs actually
            posed) and ``memo_skipped_refuted`` / ``memo_skipped_failed`` (poses
            the ``DISCOPT_HEUR_FIXING_SCREEN`` memo skipped, #2143).

    Returns:
        ``(x, obj)`` for the best feasible point found, else ``None``.
    """
    if evaluator is None:
        evaluator = cached_evaluator(model)
    int_mask = _get_integer_mask(model)
    if not np.any(int_mask) or evaluator.n_constraints == 0:
        # Pure-continuous or unconstrained: nothing for an integer lattice
        # search to do — the continuous repair heuristics cover those.
        return None

    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")

    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    # Row-pinned columns count as fixed: a move off ``z == c`` is infeasible anyway,
    # and it costs a sub-NLP to find out (#1775 G3.3, see ``_pinned_bounds``).
    lb, ub = _pinned_bounds(model, *_get_variable_bounds(model))
    if box is not None:
        # The caller's node box (the root's, after its bound tightening): a column
        # it fixes -- e.g. a logic auxiliary decided through rows over pinned
        # indicators -- is fixed for every move too (#1775 G4.1).
        blo = np.asarray(box[0], dtype=np.float64)
        bhi = np.asarray(box[1], dtype=np.float64)
        if blo.shape == lb.shape and bhi.shape == ub.shape:
            lb, ub = np.maximum(lb, blo), np.minimum(ub, bhi)
    cl, cu = _infer_constraint_bounds(evaluator)
    cl = np.asarray(cl, dtype=np.float64)
    cu = np.asarray(cu, dtype=np.float64)
    int_idx = np.where(int_mask)[0]
    n_int = int(int_idx.size)
    use_2opt = n_int <= pair_cap

    # Scale the search budget to the integer dimensionality. ``max_restarts`` and
    # ``max_steps`` default to constants sized for large lattices; on a small
    # integer space every restart re-descends to the same handful of points, so
    # each surplus restart is a wasted ``subnlp`` NLP solve — the dominant fixed
    # cost on tiny instances (see the SCIP head-to-head). One descent step can
    # move each integer at most ±1, so a local minimum is reached within O(range)
    # steps; restarts grow ~linearly with the dimension that perturbations
    # explore. Effort is only ever *reduced* below the caller's cap (never raised
    # past it), and this is a pure incumbent heuristic — subnlp-verified points
    # only, injected as candidates — so fewer restarts can only weaken the
    # incumbent (which B&B then closes), never the dual bound or certification.
    eff_restarts = min(max_restarts, max(3, 3 * n_int))
    eff_steps = min(max_steps, max(8, 4 * n_int))

    # Deterministic extent gate (issue #912). ``budget`` counts the model-level
    # operations this search issues; the caller's solve deadline rides along as
    # a backstop so the heuristic still honours ``time_limit``. With
    # both budgets 0 the old wall-clock extent gate is restored: an unlimited
    # counter gated on ``time_budget`` exactly as before, with one deliberate
    # difference — a caller-supplied solve deadline still applies (as the
    # earlier of the two), so the escape hatch cannot overrun ``time_limit`` the
    # way the pre-#912 path could. It is the *extent* gate that is restored, not
    # the overrun.
    if eval_budget is None or solve_budget is None:
        from discopt import solver_tuning as _st

        _tuning = _st.current()
        if eval_budget is None:
            eval_budget = _tuning.ils_eval_budget
        if solve_budget is None:
            solve_budget = _tuning.ils_solve_budget
    if int(eval_budget) > 0 or int(solve_budget) > 0:
        budget = WorkBudget(
            {EVAL: int(eval_budget), NLP_SOLVE: int(solve_budget)},
            deadline=deadline,
            clock=_now,
        )
    else:
        _wall = _now() + max(0.0, time_budget)
        budget = WorkBudget(
            None, deadline=_wall if deadline is None else min(_wall, deadline), clock=_now
        )

    def violation(x: np.ndarray) -> float:
        budget.charge(EVAL)
        g = np.asarray(evaluator.evaluate_constraints(x))
        return float(np.sum(row_bound_excess(g, cl, cu)))

    has_continuous = bool(np.any(~int_mask))

    # #2143 (``DISCOPT_HEUR_FIXING_SCREEN``, default OFF): skip a repair whose
    # fixing this call already saw refuted, or whose identical start already
    # failed. The caller charges the budget before calling, skip or not, so the
    # search's path is the legacy one; only the repeated solve is saved.
    memo = (
        _FixingMemo(int_mask, *_get_variable_bounds(model))
        if _heur_fixing_screen_enabled()
        else None
    )
    n_posed = 0

    def _repair(x: np.ndarray) -> Optional[tuple[np.ndarray, float]]:
        nonlocal n_posed
        if memo is not None and memo.known_to_fail(x):
            return None
        n_posed += 1
        outcome: dict = {}
        cand = subnlp(
            model,
            x,
            backend=backend,
            nlp_options=nlp_options,
            evaluator=evaluator,
            feas_tol=feas_tol,
            # #966: cap the repair from whichever deadline the budget is
            # actually enforcing. ``budget.exhausted()`` is polled BETWEEN
            # solves, so without this a step launched just under the wall runs
            # past it.
            time_budget=_deadline_wall_cap(budget.deadline),
            outcome=outcome,
        )
        if cand is None and memo is not None:
            memo.record(x, outcome)
        return cand

    def _objective_improve(x_feas: np.ndarray, obj_feas: float) -> tuple[np.ndarray, float]:
        """Descend the OBJECTIVE over feasible integer neighbours from a feasible
        point. The violation descent above only reaches *a* feasible integer
        assignment; its objective can sit well above optimal (nvs24: a feasible
        -1022 vs the optimum -1033, two integer moves away). This first-improvement
        coordinate search over ±1/±2 integer steps — keeping only feasible,
        objective-improving moves — bridges that gap. Pure-integer models evaluate
        the objective directly; mixed models repair the continuous block via
        ``subnlp`` at each candidate so the returned point stays truly feasible.
        Sound: every returned point is feasible, so it is only ever an incumbent
        candidate and never affects the dual bound or certification."""
        bx = _round_clip(x_feas)
        best_x, best_obj = np.asarray(x_feas, dtype=np.float64).copy(), float(obj_feas)
        # VOLUME-1 / ILS-DEFAULT sub-NLP solve cap (default ON, mult 2). Cap the
        # number of continuous-repair sub-NLP solves this descent may issue to
        # ``ils_solve_cap × n_int`` — a full first-improvement sweep or two —
        # instead of re-sweeping until the wall deadline. Only the *extra* no-op
        # solves past a couple of sweeps are cut (measured 0 % hit rate); the
        # descent still injects any better point it finds. ``ils_solve_cap=0``
        # restores the old uncapped behavior (escape hatch). Read per-solve.
        from discopt import solver_tuning as _st

        _ils_cap_mult = _st.current().ils_solve_cap
        _solve_cap = _ils_cap_mult * max(1, n_int) if _ils_cap_mult > 0 else None
        _solves_used = 0
        improved = True
        while improved and not budget.exhausted():
            improved = False
            for j in int_idx:
                for d in (-1.0, 1.0, -2.0, 2.0):
                    if budget.exhausted():
                        break
                    if _solve_cap is not None and _solves_used >= _solve_cap:
                        return best_x, best_obj
                    nv = bx[j] + d
                    if nv < lb[j] - 1e-9 or nv > ub[j] + 1e-9:
                        continue
                    xt = bx.copy()
                    xt[j] = nv
                    if has_continuous:
                        _solves_used += 1
                        budget.charge(NLP_SOLVE)
                        cand = _repair(xt)
                        if cand is None:
                            continue
                        cx, cobj = np.asarray(cand[0], dtype=np.float64), float(cand[1])
                    else:
                        if violation(xt) > feas_tol:
                            continue
                        budget.charge(EVAL)
                        cx, cobj = xt, float(evaluator.evaluate_objective(xt))
                    if cobj < best_obj - 1e-9:
                        best_x, best_obj = cx.copy(), cobj
                        bx = _round_clip(best_x)
                        improved = True
                        break
                if improved:
                    break
        return best_x, best_obj

    def _round_clip(x: np.ndarray) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64).copy()
        y[int_mask] = np.round(y[int_mask])
        return np.clip(y, lb, ub)

    # Seed pool. The caller's relaxation point can be a degenerate vertex of a
    # *different* relaxation (e.g. a McCormick node solution that parks integer
    # multipliers at a bound, killing every bilinear product) — a dead basin for
    # local moves. So also seed from the model's own continuous relaxation: the
    # NLPEvaluator treats integers as continuous in [lb, ub], so a single NLP
    # solve from the box midpoint yields a balanced fractional point that rounds
    # into a far better basin. Both are rounded and used as restart bases.
    seeds: list[np.ndarray] = [_round_clip(x_relax)]
    try:
        # Clip the bounds to a finite window BEFORE averaging: unbounded
        # variables (lb=-inf and/or ub=+inf, common once a model has free
        # continuous vars like nvs05's x4..x7) make ``0.5*(lb+ub)`` evaluate to
        # +/-inf or NaN, which poisons the whole midpoint seed and silently
        # discards this second (relaxation) restart base. Clip first so every
        # coordinate is a finite, usable start.
        mid = np.clip(0.5 * (np.clip(lb, -1e3, 1e3) + np.clip(ub, -1e3, 1e3)), -1e3, 1e3)
        relax_opts = _heuristic_nlp_options(nlp_options)
        _relax_cap = _deadline_wall_cap(budget.deadline)  # #966
        if _relax_cap is not None:
            relax_opts.setdefault("max_wall_time", _relax_cap)
        budget.charge(NLP_SOLVE)
        relax_res = backend(evaluator, mid, options=relax_opts)
        if relax_res is not None and relax_res.x is not None:
            seeds.append(_round_clip(np.asarray(relax_res.x)))
    except BaseException as exc:
        # Backend may panic (pounce/PyO3); fall back to the caller's seed alone.
        logger.debug("relaxation restart seed unavailable: %s: %s", type(exc).__name__, exc)

    rng = np.random.default_rng(seed)
    best: Optional[tuple[np.ndarray, float]] = None
    n_seeds = len(seeds)

    for restart in range(max(eff_restarts, n_seeds)):
        if budget.exhausted():
            break
        # Try each seed clean first (descent alone often suffices), then spend
        # remaining restarts perturbing — from a feasible base once one is found,
        # else cycling the seed pool to diversify the basin.
        if restart < n_seeds:
            xc = seeds[restart].copy()
        else:
            base = best[0] if best is not None else seeds[restart % n_seeds]
            xc = _round_clip(base)
            sel = rng.choice(int_idx, size=int(rng.integers(1, n_int + 1)), replace=False)
            if rng.random() < 0.5:
                # Local ±1 nudge: explore the current basin's neighbourhood.
                step = rng.choice([-1.0, 0.0, 1.0], size=sel.size)
                xc[sel] = np.clip(xc[sel] + step, lb[sel], ub[sel])
            else:
                # Full-domain random resample: a global jump that can reach a
                # disconnected feasible well. Essential when feasibility lives on
                # an isolated discrete set — e.g. integers pinned by a high-degree
                # equality (i-1)(i-2)...(i-k)=0, where every ±1 step off a root
                # explodes the violation, so local moves can never hop roots.
                # Descent from the random point then drives each integer to its
                # nearest root, so diverse random draws cover diverse root combos.
                for j in sel:
                    lo_j, hi_j = _resample_range(lb[j], ub[j], xc[j])
                    xc[j] = float(rng.integers(lo_j, hi_j + 1))

        cur = violation(xc)
        for _ in range(eff_steps):
            if cur <= feas_tol or budget.exhausted():
                break
            best_v = cur
            best_move: Optional[tuple[tuple[int, float], ...]] = None
            # 1-opt steepest descent.
            for j in int_idx:
                for d in (-1.0, 1.0):
                    nv = xc[j] + d
                    if nv < lb[j] - 1e-9 or nv > ub[j] + 1e-9:
                        continue
                    xt = xc.copy()
                    xt[j] = nv
                    v = violation(xt)
                    if v < best_v - 1e-9:
                        best_v, best_move = v, ((j, nv),)
            # 2-opt fallback only when 1-opt cannot improve (bilinear coupling).
            if best_move is None and use_2opt and not budget.exhausted():
                for a in range(n_int):
                    ja = int_idx[a]
                    for b in range(a + 1, n_int):
                        jb = int_idx[b]
                        for da in (-1.0, 1.0):
                            na = xc[ja] + da
                            if na < lb[ja] - 1e-9 or na > ub[ja] + 1e-9:
                                continue
                            for db in (-1.0, 1.0):
                                nb = xc[jb] + db
                                if nb < lb[jb] - 1e-9 or nb > ub[jb] + 1e-9:
                                    continue
                                xt = xc.copy()
                                xt[ja] = na
                                xt[jb] = nb
                                v = violation(xt)
                                if v < best_v - 1e-9:
                                    best_v, best_move = v, ((ja, na), (jb, nb))
            if best_move is None:
                break  # local minimum
            for j, nv in best_move:
                xc[j] = nv
            cur = best_v

        # Repair the continuous variables at this (locally good) integer
        # assignment and verify TRUE feasibility. subnlp only returns feasible,
        # integer-consistent points, so anything it gives back is a valid
        # incumbent candidate.
        budget.charge(NLP_SOLVE)
        repaired = _repair(xc)
        if repaired is not None:
            x_ok, obj_ok = repaired
            # Turn "a feasible point" into "the locally objective-best feasible
            # point" before recording it (and before perturbed restarts dive from
            # it), so the heuristic returns the strong incumbent the dual bound is
            # already tight enough to certify (nvs24: -1022 -> the optimum -1033).
            x_ok, obj_ok = _objective_improve(np.asarray(x_ok), float(obj_ok))
            if best is None or obj_ok < best[1]:
                best = (np.asarray(x_ok).copy(), float(obj_ok))
            # Once feasible, later perturbed restarts dive from this point's
            # neighbourhood (see the restart-base selection above) to improve it.

    # Rule 6/#912: report what actually decided the extent of this search.
    # ``stopped_on="deadline"`` means the machine's speed cut it short, so the
    # incumbent it returns (and the tree below it) is NOT reproducible; the
    # determinism panel reads this line.
    skipped_refuted = memo.skipped_refuted if memo is not None else 0
    skipped_failed = memo.skipped_failed if memo is not None else 0
    logger.debug(
        "integer_local_search: evals=%d solves=%d limits=%s stopped_on=%s seeds=%d "
        "subnlp_posed=%d memo_skipped=%d+%d",
        budget.spent(EVAL),
        budget.spent(NLP_SOLVE),
        budget.limits,
        budget.stopped_on,
        n_seeds,
        n_posed,
        skipped_refuted,
        skipped_failed,
    )
    if stats is not None:
        stats["subnlp_calls"] = n_posed
        stats["memo_skipped_refuted"] = skipped_refuted
        stats["memo_skipped_failed"] = skipped_failed
    return best


def _box_work_budget(
    kind: str,
    limit: int,
    time_budget: float,
    deadline: Optional[float],
) -> WorkBudget:
    """A deterministic work budget of ``limit`` operations of ``kind``.

    ``limit <= 0`` is the documented #912 escape hatch: it restores the legacy
    wall-clock gate (``time_budget``), still clamped by the caller's ``deadline``.
    """
    if limit > 0:
        return WorkBudget({kind: limit}, deadline=deadline, clock=_now)
    _wall = _now() + max(0.0, time_budget)
    _dl = _wall if deadline is None else min(_wall, deadline)
    return WorkBudget(None, deadline=_dl, clock=_now)


# Default caps for :func:`integer_box_search`, one pair per inner loop. They differ
# because the per-cell cost does: a sub-NLP solve is 18.922 ms and a direct
# evaluation 0.014 ms -- 1385x (#1193). These are DEFAULTS only; a caller that
# passes ``max_int_vars``/``max_combos`` explicitly gets exactly that on either path.
_SUBNLP_MAX_INT_VARS = 3
_SUBNLP_MAX_COMBOS = 128
_DIRECT_MAX_INT_VARS = 64
_DIRECT_MAX_COMBOS = 20_000
# #1870: with an ``objective_cutoff`` a direct cell that cannot win costs ONE objective
# evaluation and skips the arbiter, so the cell cap and its eval budget are re-priced
# again. Measured on nvs24 (10 integers, radius 1 = 3**10 = 59,049 cells, beyond the
# 20,000 cap -- which is why its optimum two coordinates away was never tried): the
# whole cut grid costs 0.28-0.33 s including the cell sort, against ~0.38 ms/cell
# with the arbiter on every cell. Defaults only, like the caps above.
_DIRECT_CUTOFF_MAX_COMBOS = 100_000
_DIRECT_CUTOFF_EVAL_BUDGET = 2 * _DIRECT_CUTOFF_MAX_COMBOS


def integer_box_polish_enabled() -> bool:
    """Whether the #1193 integer primal-escape is active
    (``DISCOPT_INTEGER_BOX_POLISH``, **default ON**; ``=0`` restores pre-#1193
    behaviour).

    ONE flag deliberately governs BOTH halves of the #1193 fix: the zero-continuous
    direct path in :func:`integer_box_search` (below) and the post-kernel exit polish
    in :mod:`discopt.solver`. Gating only the polish made a graduation panel's OFF
    arm a hybrid -- the re-priced box search stayed live in both arms, so the A/B
    measured neither half honestly. Keep the two call sites on this one predicate.
    """
    return os.environ.get("DISCOPT_INTEGER_BOX_POLISH", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def integer_box_polish_may_fire(model: Model) -> bool:
    """Whether :func:`integer_box_search` with its *default* caps can enumerate
    anything on ``model`` -- the #1193 flag is on and the integer count fits the cap of
    the path the model takes (direct when it has no continuous slot, sub-NLP
    otherwise). Used by the solver to decide whether to set aside the #1870 exit-polish
    reserve: a reserve for a search that returns ``None`` on entry would just be
    search time thrown away. Grid-size and incumbent checks are left to the search
    itself; this predicate errs toward reserving, never toward skipping one the
    search could use.
    """
    if not integer_box_polish_enabled():
        return False
    int_mask = _get_integer_mask(model)
    n_int = int(np.count_nonzero(int_mask))
    if n_int == 0:
        return False
    direct = not bool(np.any(~int_mask))
    return n_int <= (_DIRECT_MAX_INT_VARS if direct else _SUBNLP_MAX_INT_VARS)


def _box_cells_by_distance(
    axes: list[list[float]], center: tuple[int, ...]
) -> list[tuple[int, ...]]:
    """Every cell of the box ``itertools.product(*axes)``, ordered by Chebyshev
    distance from ``center``, then L1 distance, ties in product order.

    Vectorised (#1870): the old ``sorted(itertools.product(...), key=...)`` built
    the key in Python at O(n_int) per cell, and this build runs *before* the search's
    first deadline check. At the largest grids the cut direct path admits it was
    0.10-0.16 s of the 0.5 s exit-polish slice (65,536 cells x 16 integers). The order
    is identical: an ``ij`` meshgrid flattened in C order is product order, and
    ``np.lexsort`` is stable, so ties keep it -- pinned against the old expression by
    ``test_box_cell_order_matches_the_python_sort``.
    """
    grid = np.stack(
        np.meshgrid(*[np.asarray(a, dtype=np.int64) for a in axes], indexing="ij"), axis=-1
    ).reshape(-1, len(axes))
    dev = np.abs(grid - np.asarray(center, dtype=np.int64))
    order = np.lexsort((dev.sum(axis=1), dev.max(axis=1)))
    return [tuple(row) for row in grid[order].tolist()]


@attributed("integer_box_search")
@_stops_at_solve_deadline
def integer_box_search(
    model: Model,
    x_incumbent: np.ndarray,
    *,
    radius: int = 2,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    evaluator: Optional[NLPEvaluator] = None,
    max_int_vars: Optional[int] = None,
    max_combos: Optional[int] = None,
    integer_tol: float = 1e-5,
    feas_tol: float = 1e-6,
    time_budget: float = 4.0,
    solve_budget: Optional[int] = None,
    eval_budget: Optional[int] = None,
    deadline: Optional[float] = None,
    objective_cutoff: Optional[float] = None,
) -> Optional[tuple[np.ndarray, float]]:
    """Objective-improving integer *box* search around an incumbent.

    :func:`local_branching` only flips *binary* variables, and
    :func:`integer_local_search` descends constraint *violation* — it stops at
    the first feasible integer point and never makes an objective-improving move
    among feasible neighbours. For general-integer models a feasible incumbent
    can sit next to a far better feasible assignment that no unit (1-opt/2-opt)
    move reaches, because the connecting lattice path is objective-*increasing*
    or threads through infeasible points. Concretely, nvs05 parks at the feasible
    ``(i1=3, i2=2) -> 7.75`` while the global ``(i1=5, i2=1) -> 5.47`` is two
    coupled integer steps away over an objective-increasing ridge, with
    ``(3,1)``/``(4,1)`` infeasible (``i1**2*i2 >= 16.8``).

    This enumerates the ``+/-radius`` integer box around the incumbent's integer
    assignment, fixes each combination, and re-solves the continuous sub-NLP via
    :func:`subnlp`, returning the best *strictly improving* feasible point (or
    ``None``). It is the general-integer analogue of local branching.

    Bounded and sound: it only fires for a small integer count
    (``n_int <= max_int_vars``) and a small grid (``<= max_combos`` cells, capped
    further by each variable's own ``[lb, ub]``), every returned point is
    subnlp-verified feasible, and the caller injects it only on strict
    improvement — so the dual bound and certification are untouched.

    **Determinism (issue #912).** Which cells get enumerated is bounded by
    ``solve_budget`` (one sub-NLP per cell), not by a wall clock, so the search
    stops at the same cell on every machine. ``deadline`` is the caller's
    ``time_limit`` backstop. ``solve_budget=0`` restores the legacy
    ``time_budget`` wall gate.

    **Zero-continuous models take the direct path (issue #1193).** When the model
    has no continuous slots at all, fixing every integer leaves the per-cell sub-NLP
    zero-dimensional: :func:`subnlp` degenerates to "round, verify, evaluate",
    which is exactly :func:`_finalize_candidate` — same acceptance arbiter, same
    integer snap, same objective. Measured on nvs19 (8 integers, 0 continuous):
    **18.922 ms/cell via subnlp vs 0.014 ms/cell direct, a 1385x gap** — the
    radius-1 grid costs 124.1 s one way and 0.09 s the other. ``max_int_vars`` and
    ``max_combos`` exist only to price that NLP solve, so on this path the *default*
    caps are re-priced against the operation actually performed
    (``_DIRECT_MAX_INT_VARS`` / ``_DIRECT_MAX_COMBOS`` instead of
    ``_SUBNLP_MAX_INT_VARS`` / ``_SUBNLP_MAX_COMBOS``), budgeted in ``EVAL`` rather
    than ``NLP_SOLVE``. nvs19's 3^8 = 6561-cell radius-1 grid is unreachable under
    the 3-variable/128-cell defaults and is enumerated in full under the direct ones.

    Only the *defaults* move. Both parameters default to ``None`` meaning "pick the
    cap that matches the inner loop"; a caller that passes either explicitly gets
    exactly that number on either path, because silently overriding a caller's cap
    would be a silent approximation (CLAUDE.md §3).

    The test is the *presence* of a continuous slot, not its width: a continuous
    variable that presolve has fixed still routes to the sub-NLP path. That is the
    conservative direction — it can only decline a speedup, never take one that is
    not warranted.

    **``objective_cutoff`` (issue #1870).** When given (evaluator convention, i.e.
    minimisation), only points with objective strictly below it are returned. On the
    direct path the objective -- one cheap evaluation -- is computed *before* the
    acceptance arbiter, and a cell that cannot beat the cutoff is skipped without
    the feasibility check. The arbiter, not the objective, is what a direct cell
    costs: on nvs19 the 6,560-cell grid takes 2.5 s with the arbiter on every cell
    (0.38 ms/cell; the 0.014 ms/cell figure above prices the objective alone) and
    only 12 cells beat the incumbent. A skipped cell is one a strict-improvement
    caller would reject anyway: over the same cells the cut search returns the
    uncut search's point whenever that point beats the cutoff, and ``None``
    otherwise, and the arbiter still vets every point it returns. (A skipped cell
    is charged one evaluation instead of two, so a budget-truncated search can
    reach further cells.) Because a cut cell is that cheap, the direct path's
    *default* cell cap and eval budget are re-priced once more under a cutoff
    (``_DIRECT_CUTOFF_MAX_COMBOS`` / ``_DIRECT_CUTOFF_EVAL_BUDGET``): nvs24's 59,049-
    cell radius-1 grid exceeds the 20,000 cap and was declined on entry, although its
    optimum is two coordinates from the stalled incumbent. ``None`` keeps the uncut
    search exactly.
    """
    # As in ``one_hot_swap_search``: a non-positive ``time_budget`` is the caller
    # saying there is no budget at all, and #912's deterministic cell budget must
    # not override that.
    if float(time_budget) <= 0.0:
        return None
    int_mask = _get_integer_mask(model)
    int_idx = np.where(int_mask)[0]
    n_int = int(int_idx.size)
    if n_int == 0:
        return None
    # #1193: see the "direct path" paragraph above. The cost of a cell, not the
    # number of integers, is what the caps were sized against, so the DEFAULT caps
    # differ by path. An *explicitly passed* cap is honoured on either path --
    # silently overriding a caller's cap because we happened to pick a cheaper
    # inner loop would be a silent approximation (CLAUDE.md §3).
    direct = not bool(np.any(~int_mask)) and integer_box_polish_enabled()
    cut_direct = direct and objective_cutoff is not None
    eff_max_int_vars = (
        max_int_vars
        if max_int_vars is not None
        else (_DIRECT_MAX_INT_VARS if direct else _SUBNLP_MAX_INT_VARS)
    )
    if n_int > eff_max_int_vars:
        return None

    lb, ub = _get_variable_bounds(model)
    x_inc = np.asarray(x_incumbent, dtype=np.float64)
    if x_inc.size <= int(int_idx.max()):
        return None
    centers = np.round(x_inc[int_idx])

    # Per-variable candidate values, clamped to the box AND to [lb, ub].
    axes: list[list[float]] = []
    for k, j in enumerate(int_idx):
        # An infinite bound does not narrow the box (``int(inf)`` raised
        # OverflowError on an unbounded integer column).
        lo = int(centers[k]) - radius
        hi = int(centers[k]) + radius
        if np.isfinite(lb[j]):
            lo = max(int(np.ceil(lb[j] - 1e-9)), lo)
        if np.isfinite(ub[j]):
            hi = min(int(np.floor(ub[j] + 1e-9)), hi)
        if hi < lo:
            return None
        axes.append([float(v) for v in range(lo, hi + 1)])

    n_combos = 1
    for ax in axes:
        n_combos *= len(ax)
    # A single-cell grid means the incumbent is pinned with no neighbours to try.
    cell_cap = int(
        max_combos
        if max_combos is not None
        else (
            _DIRECT_CUTOFF_MAX_COMBOS
            if cut_direct
            else (_DIRECT_MAX_COMBOS if direct else _SUBNLP_MAX_COMBOS)
        )
    )
    if n_combos <= 1 or n_combos > cell_cap:
        return None

    if evaluator is None:
        evaluator = cached_evaluator(model)

    # Warm-start propagation. The continuous sub-NLP at a *neighbour* integer
    # assignment often has a narrow nonconvex feasible basin that the incumbent's
    # continuous values (a poor start once the integers shift by more than a step)
    # or a generic midpoint/random start miss entirely — so a better feasible
    # assignment a few integer steps away is never reached. Instead, expand the
    # box in rings of increasing Chebyshev distance from the incumbent and seed
    # each cell from an ALREADY-SOLVED feasible lattice-neighbour's continuous
    # values. Every hop is then a single integer step from a feasible point, so
    # the NLP stays in-basin and walks outward one ring at a time (e.g. nvs05
    # (3,2) -> (4,2) -> (5,2) -> (5,1) reaches the global 5.47). One NLP per cell,
    # deterministic, deadline-bounded. Sound: subnlp-verified feasible points only.
    center_key = tuple(int(centers[k]) for k in range(n_int))
    cont_at: dict[tuple[int, ...], np.ndarray] = {center_key: x_inc.copy()}

    combos = _box_cells_by_distance(axes, center_key)

    # #912: the enumeration's extent is a deterministic sub-NLP count, not a wall
    # budget. One solve per cell and the cell list is already capped by
    # ``max_combos``, so this only ever trims a large box — but it trims it at the
    # same cell on every machine. ``deadline`` (the caller's ``time_limit``) stays
    # as a backstop. Both budgets off => the legacy ``time_budget`` wall gate.
    # #1193: the direct path spends *evaluations*, not NLP solves, so it is
    # budgeted in the cheap currency. #912 keeps the two separate on purpose --
    # their cost ratio varies 27x across the corpus and one number cannot price
    # both -- so charging a 0.014 ms cell against the 128-solve budget would
    # throttle it by a factor of ~1000 for no reason.
    if direct:
        if eval_budget is None and cut_direct:
            eval_budget = _DIRECT_CUTOFF_EVAL_BUDGET
        elif eval_budget is None:
            from discopt import solver_tuning as _st

            eval_budget = max(2, round(_BOX_BUDGET_RATIO * _st.current().ils_eval_budget))
        budget = _box_work_budget(EVAL, int(eval_budget), time_budget, deadline)
    else:
        if solve_budget is None:
            from discopt import solver_tuning as _st

            solve_budget = max(1, round(_BOX_BUDGET_RATIO * _st.current().ils_solve_budget))
        budget = _box_work_budget(NLP_SOLVE, int(solve_budget), time_budget, deadline)
    best: Optional[tuple[np.ndarray, float]] = None
    for combo in combos:
        if budget.exhausted():
            break
        if combo == center_key:
            continue  # the incumbent's own cell — nothing to improve on
        if direct:
            # No continuous slots, so ``cont_at`` propagates nothing and its
            # nearest-feasible scan would cost O(cells) per cell — quadratic over a
            # grid whose whole point is that it is large.
            seed = x_inc.copy()
        else:
            # Seed from the nearest already-solved feasible neighbour (smallest L1
            # gap), falling back to the incumbent's continuous values.
            seed_src = x_inc
            best_gap = None
            for key, cont in cont_at.items():
                gap = sum(abs(combo[k] - key[k]) for k in range(n_int))
                if best_gap is None or gap < best_gap:
                    best_gap, seed_src = gap, cont
            seed = seed_src.copy()
        for k, j in enumerate(int_idx):
            seed[j] = float(combo[k])
        if direct and objective_cutoff is not None:
            # #1870: price the cheap objective first; the arbiter only for a cell
            # that can still beat the cutoff.
            budget.charge(EVAL)
            if not float(evaluator.evaluate_objective(seed)) < objective_cutoff:
                continue
            budget.charge(EVAL)
            found = _finalize_candidate(evaluator, seed, int_mask, integer_tol, feas_tol)
        elif direct:
            # One constraint-vector evaluation plus one objective evaluation.
            budget.charge(EVAL, 2)
            found = _finalize_candidate(evaluator, seed, int_mask, integer_tol, feas_tol)
        else:
            budget.charge(NLP_SOLVE)
            found = subnlp(
                model,
                seed,
                backend=backend,
                nlp_options=nlp_options,
                evaluator=evaluator,
                integer_tol=integer_tol,
                feas_tol=feas_tol,
            )
        if found is not None:
            if not direct:
                cont_at[combo] = np.asarray(found[0]).copy()
            if objective_cutoff is not None and not found[1] < objective_cutoff:
                continue
            if best is None or found[1] < best[1]:
                best = (np.asarray(found[0]).copy(), float(found[1]))
    return best


@attributed("enumerate_binary_seeds", declined=list)
@_stops_at_solve_deadline
def enumerate_binary_seeds_subnlp(
    model: Model,
    x_relax: np.ndarray,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    evaluator: Optional[NLPEvaluator] = None,
    max_binaries: int = 4,
    integer_tol: float = 1e-5,
    stats: Optional[dict] = None,
) -> list[tuple[np.ndarray, float]]:
    """Root primal heuristic: enumerate every 0/1 assignment of the binaries.

    A single nearest-rounding :func:`subnlp` seed lands in whichever disjunct
    the relaxation's selector points at — and for a nonconvex disjunctive (GDP)
    model the relaxation can return an *integer-feasible but only locally
    optimal* selector (e.g. the wrong branch of an ``if_else``). Which branch it
    settles on is decided by tiny, platform-dependent floating-point differences
    in the relaxation solution, so the global optimum is found on one platform
    and missed on another — unwanted nondeterminism. Critically the offending
    selector is usually *not* fractional: the relaxation reports it at a clean
    0/1, so rounding heuristics never reconsider it.

    This heuristic removes that dependence at the root: it enumerates *all* 0/1
    assignments over the (capped) set of binary variables — fractional or not —
    and solves a fixed-integer sub-NLP from each. For a single disjunction the
    enumeration covers every disjunct, so the optimal one is always tried
    regardless of which branch the relaxation happened to lock onto. Seeds whose
    fixing is infeasible simply yield no sub-NLP solution and are dropped.

    Each disjunct is attempted from two continuous starts — the relaxation point
    and a neutral bound midpoint. The disaggregated perspective variables in the
    relaxation point carry the *settled* disjunct's values, a poor (and
    platform-sensitively convergent) start for the others; the second start
    makes escaping to the right disjunct robust across platforms.

    The cost is bounded to ``2 ** (max_binaries + 1)`` sub-NLP solves; when the
    model has more than ``max_binaries`` binaries the enumeration is skipped (an
    empty list is returned) to avoid combinatorial blow-up, leaving the regular
    rounding/pump heuristics in charge. Intended for a single root invocation.

    Args:
        model: The optimization model.
        x_relax: Relaxation point at the root node (used as the continuous seed).
        backend: ``solve_nlp(evaluator, x0, options=...)`` callable; resolved to
            ``get_nlp_solver("auto")`` if None.
        nlp_options: Options forwarded to the NLP backend.
        evaluator: Pre-built evaluator; one is constructed if omitted.
        max_binaries: Maximum number of binaries to enumerate over; above this
            the enumeration is skipped entirely.
        integer_tol: Integrality tolerance forwarded to :func:`subnlp`.
        stats: Optional dict, filled with ``{"attempted": n}`` -- the number of
            sub-NLP solves actually issued. The return value carries only the
            *feasible* points, so a caller counting ``len(result)`` as sub-NLP
            calls reports 0 on a model where every fixing is infeasible, which
            is indistinguishable from never having run (#1062, CLAUDE.md 6).

    Returns:
        Every feasible ``(x, obj)`` found across the enumerated seeds (possibly
        empty). The caller injects each as an incumbent candidate and lets the
        B&B tree keep the best, so this is agnostic to the objective sense.
    """
    if stats is not None:
        stats["attempted"] = 0
    int_mask = _get_integer_mask(model)
    if not np.any(int_mask):
        return []

    lb, ub = _get_variable_bounds(model)
    x_relax = np.asarray(x_relax, dtype=np.float64)

    # Binary variables: integer-typed with [0, 1] bounds. Enumerate over *all*
    # of them, not just the fractional ones — the selector that traps the
    # relaxation in the wrong disjunct is typically reported at a clean 0/1.
    binary_idx = [i for i in np.nonzero(int_mask)[0] if lb[i] >= -1e-9 and ub[i] <= 1.0 + 1e-9]
    if not binary_idx or len(binary_idx) > max_binaries:
        return []

    # Continuous (non-binary) base seeds. The relaxation point is a good start
    # for whichever disjunct it settled in, but a *bad* one for the others: the
    # disaggregated perspective variables carry the settled disjunct's (nonzero)
    # values, so for the other disjuncts the NLP must restore them toward 0 —
    # an ill-conditioned step (the hull perspective divides by y_k + eps) where
    # the solver can stall nondeterministically under load. A zero-continuous
    # start sidesteps that: the inactive disaggregated variables begin at their
    # feasible 0, leaving only the active (convex) disjunct to solve, which
    # converges robustly regardless of platform or CPU contention.
    cont_mask = ~np.isin(np.arange(len(x_relax)), binary_idx)
    zero_start = x_relax.copy()
    zero_start[cont_mask] = np.clip(0.0, lb, ub)[cont_mask]
    base_seeds = [zero_start, x_relax]

    results: list[tuple[np.ndarray, float]] = []
    attempted = 0
    for combo in itertools.product((0.0, 1.0), repeat=len(binary_idx)):
        for base in base_seeds:
            seed = base.copy()
            for idx, value in zip(binary_idx, combo):
                seed[idx] = value
            attempted += 1
            found = subnlp(
                model,
                seed,
                backend=backend,
                nlp_options=nlp_options,
                evaluator=evaluator,
                integer_tol=integer_tol,
            )
            if found is not None:
                results.append(found)
    if stats is not None:
        stats["attempted"] = attempted
    return results


def _residual_assignments(
    residual: list[int], x_relax: np.ndarray, limit: int
) -> list[tuple[float, ...]]:
    """Candidate 0/1 fixings for binaries outside every one-hot group.

    Ordered by how much information backs them: three *anchors* first — the
    relaxation's own nearest rounding, then the two homogeneous fixings (a big-M
    indicator's "off" and "on" values) — and then the rest by increasing **Hamming
    distance from an anchor**, one distance wave at a time. Deterministic in every
    branch: a primal heuristic that varies run to run makes a node-count comparison
    unreproducible.

    The distance ordering is what makes the list usable, not just complete. Raw
    ``itertools.product`` order is a *binary counter*, which has nothing to do with
    plausibility: measured on cstr, every feasible residual assignment sat at index
    **30 or 31 of 32** — one bit away from all-ones — so a budget that stopped
    anywhere short of the full enumeration missed all of them, while under this
    ordering those same fixings land in the first wave after the anchors. The
    anchors are the informative points on a big-M GDP (an uncovered indicator is
    usually at a bound), so "near an anchor" is where to spend the budget first.

    Always returns at least one assignment (the empty tuple when there is no
    residual), so the caller's cross product is never empty.
    """
    k = len(residual)
    if k == 0:
        return [()]

    nearest = tuple(float(np.clip(np.round(x_relax[j]), 0.0, 1.0)) for j in residual)
    anchors: list[tuple[float, ...]] = [nearest, (0.0,) * k, (1.0,) * k]
    out: list[tuple[float, ...]] = []
    seen: set[tuple[float, ...]] = set()
    for cand in anchors:
        if cand not in seen:
            seen.add(cand)
            out.append(cand)

    # Wave d: everything exactly d flips from some anchor, anchors in order.
    for dist in range(1, k + 1):
        if len(out) >= limit:
            break
        for anchor in anchors:
            for flips in itertools.combinations(range(k), dist):
                if len(out) >= limit:
                    break
                bits = list(anchor)
                for j in flips:
                    bits[j] = 1.0 - bits[j]
                cand = tuple(bits)
                if cand not in seen:
                    seen.add(cand)
                    out.append(cand)
            if len(out) >= limit:
                break
    return out[:limit]


#: Sub-NLP solves the #823 wave may spend before the #993 dive gets the rest of the
#: caller's grant. A **count**, not a slice of the clock, and that is the whole point:
#: a wall-clock split (``_now() + 0.5 * (deadline - _now())``) makes how much of the
#: wave runs a function of machine speed, which #912 forbids — and
#: ``test_912_wall_budget_inventory.test_the_converted_layer_stays_converted`` closes
#: the ``residual`` category to this module outright, so "record it in KNOWN" is not
#: an honest option here. Bounded by a count, the wave's extent is a function of the
#: model alone.
#:
#: 48 is calibrated, not chosen (``scratchpad/issue993`` E1/E2, 2026-08-12; run the
#: wave with ``deadline=None`` so only ``max_configs`` binds, and record every plan's
#: outcome and objective):
#:
#: ===============  ==========  =============  ==========================
#: model            solves/s    feasible at    best objective at plan
#: ===============  ==========  =============  ==========================
#: cstr             54.3        8, 42, 47, 57  **42** (3.0620146, optimal)
#: batch_processing 7.3         none of 256    —
#: syngas           5.1         none of 256    —
#: ===============  ==========  =============  ==========================
#:
#: So the yield is concentrated: past plan 57 the wave never produced anything on
#: this corpus, and the plans that matter for *quality* end at 42 — cstr's best is
#: there, while its plan-8 hit is +2.36 % off. The cap must therefore sit **above
#: 42** (a cap of 32 would trade cstr's true optimum for a 2.36 %-worse point), and
#: as far below 256 as that allows. 48 keeps every quality-relevant plan with six
#: plans of headroom for root-point drift, and costs the wave 6.6 s of a 15 s grant
#: on batch_processing (48 / 7.3) instead of the 35 s an uncapped wave wants — which
#: is what leaves the dive a share to work in.
_WAVE_SOLVE_CAP = 48

#: Sub-NLP solves the #2144 feasibility-first fallback may spend. A **count**, for
#: the same #912 reason as ``_WAVE_SOLVE_CAP``: how many samples run is a function
#: of the model, never of machine speed. The clock only stops it at the solve's own
#: deadline (role 1), which is the stopping contract, not a work budget.
#:
#: Sized from #2144's measurement on batch_processing (big-M, the 29-group GDP whose
#: relaxation argmax is infeasible): 54 of 60 uniformly sampled valid configurations
#: gave a feasible sub-NLP, so the chance that 16 samples all fail at that rate is
#: about 1e-16; and from the per-solve cost there (0.14-0.53 s), which puts the
#: worst case -- every sample infeasible, on a model where the fallback cannot help
#: -- at a few seconds, paid once per solve.
_FEAS_SAMPLE_ATTEMPTS = 16

#: Draws the fallback may make per attempt before giving up. A draw that is refuted
#: by the integer-only rows, or repeats an earlier one, costs no NLP.
_FEAS_SAMPLE_DRAWS_PER_ATTEMPT = 64

#: Process-wide firing record of the #2144 fallback (CLAUDE.md §6: a panel must be
#: able to show where the flag fired). Read by ``gdp_baseline``'s worker.
FEAS_FALLBACK_COUNTS = {"calls": 0, "attempted": 0, "feasible": 0}


def _gdp_config_feas_fallback_enabled() -> bool:
    """Whether the #2144 feasibility-first fallback runs (``DISCOPT_GDP_CONFIG_FEAS_FALLBACK``).

    **Default ON** (graduated 2026-11-05, #2144, on its CLAUDE.md §5 panel); ``0``
    opts out and restores the legacy path. Row in ``docs/dev/flag-retirement-audit.md``;
    data in ``docs/dev/data/2144-feas-fallback-panel/``. See
    :func:`one_hot_config_feasibility_fallback`.

    Panel: ``gdp_parity`` 24 x {big-M, hull} at 120 s, three arms interleaved per
    cell (``main``, this branch OFF, this branch ON), 144 rows (kaibel's 6 errored
    identically in every arm, before solving: its builder needs an ipopt
    executable the panel host lacked); plus the 74-instance in-repo ``.nl`` corpus at
    30 s with the flag ON.

    * cert-clean: 0 incorrect, 0 dual bounds past an oracle, 0 solved instances
      lost (27 -> 27); every ON incumbent re-checked in the Pyomo model.
    * net-positive where it can act: it fired on 2 cells, both batch_processing,
      and both gained their first incumbent (big-M 1034233.32, hull 1019222.46; OFF
      none). On every other cell it does not run -- it is a last resort, gated on
      no incumbent after every root constructor -- and those cells were unchanged
      OFF -> ON, including mod_hens big-M (106766.53, 445 nodes in both). It fired
      on 0 of the 74 corpus instances.
    """
    return os.environ.get("DISCOPT_GDP_CONFIG_FEAS_FALLBACK", "").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _one_hot_feasibility_samples(
    model: Model,
    groups: list[list[int]],
    residual: list[int],
    residual_assigns: list[tuple[float, ...]],
    zero_start: np.ndarray,
    *,
    backend: Optional[Callable],
    nlp_options: Optional[dict],
    evaluator: Optional[NLPEvaluator],
    integer_tol: float,
    max_attempts: int = _FEAS_SAMPLE_ATTEMPTS,
    seed: int = 0,
    stats: Optional[dict] = None,
) -> list[tuple[np.ndarray, float]]:
    """#2144: sample valid disjunct configurations until one is feasible.

    The fallback for the case the wave and the dive both miss: the relaxation's
    preference is *anti-correlated* with feasibility, so a search that ranks by it
    stays in an infeasible neighbourhood. Measured on GDPlib batch_processing
    (big-M): the root relaxation puts its weight on the first disjunct of every
    group, that argmax configuration is infeasible, LOA's feasible configuration
    differs from it in 17 of 29 groups -- and 54 of 60 *uniformly* sampled valid
    configurations are feasible. Ranking by the relaxation is worse there than not
    ranking at all, so this stops ranking.

    Each sample picks one disjunct per group uniformly (a valid configuration by
    construction, as in the wave), fixes the residual binaries to the relaxation's
    own rounding on even samples and to a uniformly drawn residual assignment on odd
    ones, and solves the fixed sub-NLP from the wave's zero start. It stops at the
    **first** feasible point: the goal is an incumbent, and improving it is the
    tree's job (and the deferred constructor call's).

    Its budget is its own, ``max_attempts`` sub-NLP solves, *not* a share of the
    wave's deadline. That is the lesson of #2150, which interleaved samples into
    the wave and lost either way: samples placed early took the time ``mod_hens``
    (big-M) needs to reach its ranked plan, and samples placed late got no time at
    all. Here the samples run only after every other root constructor has found
    nothing (see :func:`one_hot_config_feasibility_fallback`), so they cannot
    displace one, and they are bounded by a count, so they cannot be starved by a
    clock either. The solve's own deadline still stops them.

    Soundness: every point comes from :func:`subnlp`, which re-verifies integer-
    and constraint-feasibility. Primal only; the dual bound is never touched.
    """
    from discopt.solver import _role1_deadline

    rng = np.random.default_rng(seed)
    int_mask = _get_integer_mask(model)
    lb, ub = _get_variable_bounds(model)
    results: list[tuple[np.ndarray, float]] = []
    seen: set[tuple[int, ...]] = set()
    attempted = 0
    draws = 0
    refuted = 0
    stop = "draw cap"
    # Draws are cheap (no NLP) and only sub-NLP solves count as attempts, so the
    # draw cap is generous; it only stops a model whose integer rows admit too few
    # configurations for uniform draws to keep finding new ones.
    while attempted < max_attempts and draws < _FEAS_SAMPLE_DRAWS_PER_ATTEMPT * max_attempts:
        draws += 1
        picks = [int(rng.integers(len(g))) for g in groups]
        ri = 0 if attempted % 2 == 0 else int(rng.integers(len(residual_assigns)))
        key = tuple(picks) + (ri,)
        if key in seen:
            continue
        seen.add(key)
        x0 = zero_start.copy()
        for g, k in zip(groups, picks):
            for j in g:
                x0[j] = 0.0
            x0[g[k]] = 1.0
        for j, v in zip(residual, residual_assigns[ri]):
            x0[j] = v
        # The integer-only rows (logic between disjunctions, say) are checked here,
        # with no NLP -- the same check ``subnlp`` applies first -- so a draw they
        # refute is redrawn and not counted as an attempt.
        x_int = x0.copy()
        x_int[int_mask] = np.clip(np.round(x_int[int_mask]), lb[int_mask], ub[int_mask])
        if _refuted_by_integer_rows(model, int_mask, x_int, 1e-6):
            refuted += 1
            continue
        stop_at = _role1_deadline()
        if stop_at is not None and _now() >= stop_at:
            stop = "deadline"
            break
        attempted += 1
        found = subnlp(
            model,
            x0,
            backend=backend,
            nlp_options=nlp_options,
            evaluator=evaluator,
            integer_tol=integer_tol,
            time_budget=None if stop_at is None else max(0.0, stop_at - _now()),
        )
        if found is not None:
            results.append(found)
            stop = "feasible"
            break
    else:
        if attempted >= max_attempts:
            stop = "attempt cap"
    logger.debug(
        "one_hot_config feasibility fallback: %d sample(s) attempted (%s), %d draw(s), "
        "%d refuted by integer rows, %d feasible",
        attempted,
        stop,
        draws,
        refuted,
        len(results),
    )
    FEAS_FALLBACK_COUNTS["calls"] += 1
    FEAS_FALLBACK_COUNTS["attempted"] += attempted
    FEAS_FALLBACK_COUNTS["feasible"] += len(results)
    if stats is not None:
        stats["attempted"] = attempted
        stats["draws"] = draws
        stats["refuted"] = refuted
        stats["first_feasible_at"] = attempted if results else None
    return results


@attributed("one_hot_config", declined=list)
@_stops_at_solve_deadline
def one_hot_config_feasibility_fallback(
    model: Model,
    x_relax: np.ndarray,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    evaluator: Optional[NLPEvaluator] = None,
    integer_tol: float = 1e-5,
    max_attempts: int = _FEAS_SAMPLE_ATTEMPTS,
    stats: Optional[dict] = None,
) -> list[tuple[np.ndarray, float]]:
    """#2144: the last-resort GDP constructor -- sample valid configurations.

    Detects the one-hot groups and residual binaries exactly as
    :func:`one_hot_config_subnlp` does and hands them to
    :func:`_one_hot_feasibility_samples`. The *caller* decides when this runs; the
    B&B loops run it once, after every other root constructor (the configuration
    wave and dive, their deferred call, the pumps, the LOA proposer) has had its
    turn and no incumbent exists. Run any earlier and its first, usually poor,
    point displaces the constructors that are gated on "no incumbent yet": measured
    on GDPlib mod_hens (big-M, 120 s), firing it inside the root constructor gave
    110441.39 where the feasibility pump finds 106766.53 a few seconds later.
    """
    if stats is not None:
        stats["attempted"] = 0
    int_mask = _get_integer_mask(model)
    if not np.any(int_mask):
        return []
    lb, ub = _get_variable_bounds(model)
    n_vars = int(int_mask.size)
    x_relax = np.asarray(x_relax, dtype=np.float64)
    plb, pub = _pinned_bounds(model, lb, ub)
    all_groups = _scan_one_hot_rows(model, int_mask, n_vars)
    groups, decided = _prune_decided_groups(all_groups, plb, pub)
    if not groups:
        return []
    covered = {j for g in groups for j in g} | decided
    residual = [
        j
        for j in np.nonzero(int_mask)[0].tolist()
        if j not in covered and lb[j] >= -1e-9 and ub[j] <= 1.0 + 1e-9
    ]
    residual_assigns = _residual_assignments(residual, x_relax, 256)
    zero_start = x_relax.copy()
    cont = ~int_mask
    zero_start[cont] = np.clip(0.0, lb, ub)[cont]
    # A column pinned by a ROW (``_pinned_bounds``), not by its own box, starts at
    # its pinned value. Left at the relaxation point's rounding, it is refused by
    # the very integer row that pins it. Measured on GDPlib mod_hens (hull and
    # big-M, bound-midpoint start): 0 of 1024 draws survived the integer-row check
    # before this, because 40 such columns rounded to the wrong value.
    pinned = int_mask & (plb == pub)
    zero_start[pinned] = plb[pinned]
    # ... and a decided group's other members are 0, as its one-hot row says.
    for g in all_groups:
        ones = [j for j in g if plb[j] > 0.5]
        if ones:
            zero_start[g] = 0.0
            zero_start[ones[0]] = 1.0
    return _one_hot_feasibility_samples(
        model,
        groups,
        residual,
        residual_assigns,
        zero_start,
        backend=backend,
        nlp_options=nlp_options,
        evaluator=evaluator,
        integer_tol=integer_tol,
        max_attempts=max_attempts,
        stats=stats,
    )


@attributed("one_hot_config", declined=list)
@_stops_at_solve_deadline
def one_hot_config_subnlp(
    model: Model,
    x_relax: np.ndarray,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    evaluator: Optional[NLPEvaluator] = None,
    max_configs: int = 256,
    integer_tol: float = 1e-5,
    deadline: Optional[float] = None,
    stats: Optional[dict] = None,
    dive: bool = True,
) -> list[tuple[np.ndarray, float]]:
    """Root primal *constructor* for disjunctive (GDP) models: pick one disjunct
    per disjunction, then solve the fixed-integer sub-NLP.

    Motivation (#823). On a big-M reformulated GDP the indicator binaries are
    partitioned by ``sum_k y_k == 1`` rows, one per disjunction. Two existing
    paths both decline this structure:

    * :func:`enumerate_binary_seeds_subnlp` enumerates *all* 0/1 assignments and
      so self-gates off above ``max_binaries`` (4). Real GDPs carry one indicator
      per disjunct — measured 6..138 binaries across the GDPlib small set — so the
      root disjunct cover never runs on this class at all.
    * Plain :func:`subnlp` rounds each binary independently to nearest. Independent
      rounding does not respect ``sum_k y_k == 1``: a disjunction whose relaxed
      indicators read ``(0.4, 0.35, 0.25)`` rounds to *all zeros*, and one reading
      ``(0.6, 0.55)`` rounds to *two ones*. Either way the fixed sub-NLP is
      infeasible on a constraint the model states outright, so the heuristic
      returns nothing and the node contributes no incumbent.

    This constructor instead selects, per group, the indicator with the largest
    relaxed value (a valid configuration *by construction*), fixes the rest of the
    group to 0, and solves one sub-NLP. It then tries a bounded number of
    alternates by flipping the least-confident groups — those with the smallest
    margin between their best and runner-up indicator — to their runner-up, since
    those are where the relaxation's preference carries the least information.

    Binaries outside every group are searched too, by
    :func:`_residual_assignments` — measured, that is what separates a model this
    helps from one it does not (see that function and the ``max_configs`` note).

    Cost is bounded to ``max_configs`` sub-NLP solves in total across both
    searches (not ``2**k``), so it scales to the 138-binary models the enumerator
    skips, and the whole path is additionally deadline-bounded — in practice the
    deadline, not ``max_configs``, is what stops it.

    **When this search finishes, control passes to** :func:`one_hot_config_dive`
    **with whatever budget is left, and the two point sets are merged** (#993,
    #1062). Both searches here rank disjuncts from one static point and never
    re-solve, which measurably cannot reach the answer on the harder nonlinear
    GDPs: on syngas the proven configuration is 3 demotions from the argmax (plan
    743 of 256) and on batch_processing 15 of 29 (C(29,15) ~ 7.7e7). The dive
    re-solves the relaxation between choices, which is what makes those reachable.
    Ordering is deliberate — the wave is far cheaper when it works (0.018 s/plan on
    cstr) so it goes first, and the dive gets the remainder. The wave hands over
    after ``_WAVE_SOLVE_CAP`` sub-NLP solves: measured, an uncapped wave consumes
    the entire grant on precisely the models the dive is for, so the two searches
    would compete for one budget and the cheaper-but-useless one would always win.

    The handover is **not** conditioned on the wave having failed. It was until
    #1062, and that gate is what made the dive unreachable in practice: on the
    syn/rsyn family the wave always returns a feasible-but-poor plan, so
    "the wave found nothing" never fired and the better search never ran. Merging
    rather than substituting means the caller can only end up with a superset of
    the candidates it had before.

    ``max_configs`` is deliberately large. Measured on cstr, a fixed-integer
    sub-NLP here costs **0.018 s** (384 plans in 7 s), and the feasible plans sit
    at ``ci + ri`` = 17, 23 and 33 in the configuration x residual grid — so a
    32-solve budget cannot reach them under *any* ordering, and an earlier default
    of 32 returned nothing on a model where three feasible plans exist (one at the
    true optimum). A budget too small to reach the answer is not a cheap heuristic,
    it is a heuristic that does not work.

    Soundness: every returned point comes from :func:`subnlp`, which fixes the
    integers and then verifies both integer- and constraint-feasibility before
    returning. This proposes incumbents only; it never touches the dual bound, so
    it cannot weaken the optimality certificate. Binaries outside any detected
    group keep their nearest-rounded value from *x_relax* (subnlp's own rule).

    Args:
        model: The optimization model.
        x_relax: Relaxation point at the node (drives the per-group argmax).
        backend: ``solve_nlp(evaluator, x0, options=...)`` callable.
        nlp_options: Options forwarded to the NLP backend.
        evaluator: Pre-built evaluator; one is constructed if omitted.
        max_configs: Maximum number of plans (sub-NLP solves) to try, across
            both the configuration and residual searches combined.
        integer_tol: Integrality tolerance forwarded to :func:`subnlp`.
        deadline: Absolute ``perf_counter`` deadline; the loop stops before
            starting a configuration that cannot finish inside it.
        stats: Optional dict, filled with ``{"attempted": n}`` -- the number of
            sub-NLP solves this call and its dive actually issued. The caller
            needs this because the return value carries only the *feasible*
            points: counting those as sub-NLP calls reports 0 on exactly the
            models where the heuristic worked hardest and found nothing, which
            is the vacuous instrument #1062 is named after (CLAUDE.md 6).
        dive: Hand what the wave leaves of ``deadline`` to
            :func:`one_hot_config_dive` (the default). ``False`` runs the wave
            alone: the solver's pre-root call (#2399) does, because the dive
            re-solves relaxations between choices and the solver's own post-root
            call, which still runs, is where that search belongs.

    Returns:
        Every feasible ``(x, obj)`` found (possibly empty). The caller injects
        each as an incumbent candidate, so this is agnostic to objective sense.
    """
    if stats is not None:
        stats["attempted"] = 0
    int_mask = _get_integer_mask(model)
    if not np.any(int_mask):
        return []

    lb, ub = _get_variable_bounds(model)
    n_vars = int(int_mask.size)
    x_relax = np.asarray(x_relax, dtype=np.float64)

    # #2396: the SOS1 lowering's ``sum(binaries) <= 1`` selector rows are
    # selection groups too (one per complementarity pair), whose choices are a
    # member or none. Only rows over 0/1 columns qualify: "none" means all zero.
    scanned = [
        (g, is_packing)
        for g, is_packing in _scan_selection_rows(model, int_mask, n_vars, packing=True)
        if not is_packing or bool(np.all(lb[g] >= -1e-9) and np.all(ub[g] <= 1.0 + 1e-9))
    ]
    groups, decided = _prune_decided_groups([g for g, _ in scanned], *_pinned_bounds(model, lb, ub))
    if not groups:
        return []
    # Scanned groups are disjoint and a pruned group keeps a subset of its
    # members, so one member identifies where it came from.
    packing_members = {j for g, is_packing in scanned if is_packing for j in g}
    packing_of = [g[0] in packing_members for g in groups]

    # Per group: the relaxation's preference order, and how strongly it prefers.
    # A packing group's "none" choice is the sentinel ``-1``, ranked LAST
    # whatever the relaxation says. Packing groups come only from the SOS1
    # lowering (``_reformulate_sos``), where a selector only *permits* its member
    # to be nonzero (``x_k <= ub_k z_k``), so
    # "none" admits a subset of what every member choice admits and cannot
    # succeed where they fail. Measured on the SOS1 arm of the Gate-1 flash at
    # 350 K: ranked by the relaxation's slack, "none" displaced the liquid pair's
    # needed member to rank 2, which a rank-1 demotion never reaches, and no
    # plan in the budget tried the oracle's selection. Ranked last, "none" is
    # reached only where it is a group's second choice: a packing group left
    # with one live member, where "member or none" is the whole choice.
    ranked: list[list[int]] = []
    margins: list[float] = []
    for g, is_packing in zip(groups, packing_of):
        order = sorted(g, key=lambda j: -float(x_relax[j]))
        top = float(x_relax[order[0]])
        if len(order) > 1:
            second = float(x_relax[order[1]])
        elif is_packing:
            second = 1.0 - top  # the relaxation's weight on "none"
        else:
            second = 0.0
        margins.append(top - second)
        ranked.append(order + ([_NO_PICK] if is_packing else []))

    # Least-confident groups first: those are the flips most likely to matter.
    flip_order = sorted(range(len(groups)), key=lambda gi: margins[gi])

    # Configurations, by increasing number of demotions from the pure argmax and,
    # within a wave, least-confident groups first. Same principle as the residual
    # ordering: spend the budget near the informative anchor, outward.
    #
    # This has to be a distance enumeration, not a ladder. A cumulative chain
    # (config k demotes the first k groups of ``flip_order``) reaches |groups|+1 of
    # the 2**|groups| configurations, and never demotes group g alone unless g is
    # first in that order. Measured on cstr against the real in-solve relaxation
    # point, an exhaustive scan of the rank-0/rank-1 space found 6 feasible
    # configurations — best 3.0620146, the true optimum — at multi-flip positions
    # (configs 1, 17, 32, 33, 48, 49 of 64). Not one of them lies on the chain.
    flippable = [gi for gi in flip_order if len(ranked[gi]) >= 2]
    configs: list[dict[int, int]] = []
    for dist in range(len(flippable) + 1):
        if len(configs) >= max_configs:
            break
        for combo in itertools.combinations(flippable, dist):
            if len(configs) >= max_configs:
                break
            configs.append({gi: 1 for gi in combo})

    # Binaries that sit outside EVERY disjunction still have to be fixed, and
    # nearest-rounding them can be invalid on its own. Measured on the GDPlib
    # small set this is decisive, not a detail: valid disjunct selection alone
    # gives a feasible sub-NLP on batch_processing (one-hot rows cover 138/138
    # binaries) but not on cstr (15/20) — and on cstr, searching the 5 uncovered
    # binaries turns "no point at all" into a feasible 3.13020 against a true
    # optimum of 3.06201. So the residual gets its own bounded search.
    covered = {j for g in groups for j in g} | decided
    residual = [
        j
        for j in np.nonzero(int_mask)[0].tolist()
        if j not in covered and lb[j] >= -1e-9 and ub[j] <= 1.0 + 1e-9
    ]
    residual_assigns = _residual_assignments(residual, x_relax, max_configs)

    # A zero-continuous start: inactive disaggregated variables begin at their
    # feasible 0, leaving only the active disjunct to solve. Same reasoning as
    # ``enumerate_binary_seeds_subnlp`` — a relaxation point carries the settled
    # disjunct's values, an ill-conditioned start for any other configuration.
    cont = ~int_mask
    zero_start = x_relax.copy()
    zero_start[cont] = np.clip(0.0, lb, ub)[cont]
    interior = _interior_continuous_start(zero_start, int_mask, lb, ub)

    # Interleave the two searches DIAGONALLY, so neither can starve the other.
    # Concatenating them (all residual variants, then all group demotions) does not
    # interleave: it merely orders. Measured on cstr — 6 groups, 5 uncovered
    # binaries — the residual enumeration is 2**5 = 32 assignments, which exactly
    # fills ``max_configs``, so every slot went to a residual variant of
    # configuration 0 and NO alternative disjunct configuration was ever tried. With
    # the relaxation's argmax configuration infeasible there (0/32 feasible), the
    # search could not reach the demoted configuration that IS feasible at 3.0620146
    # — the true optimum — and returned nothing.
    #
    # Enumerating by increasing ``ci + ri`` keeps the most-informed fixing first
    # ((0,0) = argmax configuration with the relaxation's own residual rounding) and
    # thereafter spends the budget on both axes, whatever their relative sizes.
    plans: list[tuple[int, int]] = []
    for total in range(len(configs) + len(residual_assigns) - 1):
        for ci in range(min(total, len(configs) - 1), -1, -1):
            ri = total - ci
            if ri < len(residual_assigns):
                plans.append((ci, ri))
        if len(plans) >= max_configs:
            break

    results: list[tuple[np.ndarray, float]] = []
    attempted = 0
    stop = "exhausted"
    # Hand over to the dive after a bounded NUMBER of solves, so that what the wave
    # spends is a function of the model and not of the machine (#912; see
    # ``_WAVE_SOLVE_CAP`` for the calibration). Measured, an uncapped wave spends the
    # WHOLE grant on the models the dive exists for and hands it nothing: at a 9 s
    # constructor budget batch_processing got 66 of 256 plans (all infeasible) and
    # syngas 53, leaving the dive 0 relaxation solves. The cap costs the wave nothing
    # where the wave works -- on cstr every quality-relevant plan is reached by 42 --
    # and where the wave does not work, every solve past the cap is waste. Plans are
    # ordered most-informed-first, so a capped wave loses late alternates, never its
    # best-ranked candidates.
    wave_plans = plans[: min(max_configs, _WAVE_SOLVE_CAP)]
    if len(wave_plans) < len(plans[:max_configs]):
        stop = "wave-cap"
    # #1187: under ``deterministic`` the WAVE's extent is its own solve cap, not
    # the caller's clock.
    #
    # The wave already carries a deterministic bound — ``_WAVE_SOLVE_CAP`` — but
    # the caller's slice routinely expires first, and then *how many* plans get
    # tried is set by machine speed. Measured on ``clay0303hfsg`` with the flag on,
    # four repetitions of the same binary in one process: 36 / 37 / 38 / 37 plans
    # against a cap of 48, and a different prefix of the plan order means a
    # different disjunct wins. That is #1187's residual, the one that survived
    # routing the RENS slice — the incumbent alternated between
    # 26669.109572842466 and 26669.109572842823 in step with the run's wall time.
    #
    # Only the *wave* is freed. The dive below keeps the caller's deadline, so the
    # constructor's total envelope is still bounded by it: where the wave now runs
    # to 48, the dive polls an expired deadline and returns immediately (the
    # ``syn20m02m`` row in the comment on that call), which is itself a
    # deterministic outcome. Where the wave finishes early the dive is unaffected —
    # ``flay03m`` exhausts 72 plans in 2.62 s and ``flay02m`` 66 in 1.69 s of the
    # same 15 s slice, both already reproducible, and neither is touched.
    # Freed from the slice, not from ``time_limit`` (#1371): ``None`` here let GDPlib
    # hda run 526 s past a 100 s limit (#1775 G6.2).
    from discopt import solver_tuning as _st
    from discopt.solver import _role1_deadline

    wave_deadline = _role1_deadline() if _st.current().deterministic else deadline
    singular_starts = 0
    for ci, ri in wave_plans:
        if wave_deadline is not None and _now() >= wave_deadline:
            stop = "deadline"
            break
        seed = zero_start.copy()
        choice = configs[ci]
        for gi, g in enumerate(groups):
            pick = ranked[gi][choice.get(gi, 0)]
            for j in g:
                seed[j] = 0.0
            if pick != _NO_PICK:
                seed[pick] = 1.0
        for j, v in zip(residual, residual_assigns[ri]):
            seed[j] = v
        # The caller's deadline is a stopping contract, so the per-solve budget is
        # what remains of it — not a slice of it. ``wave_deadline`` is ``deadline``
        # except under ``deterministic``, where it is the solve's own role-1
        # deadline and the wave's extent is its solve cap (see above).
        budget = None if wave_deadline is None else max(0.0, wave_deadline - _now())
        if budget is not None and budget <= 0.0:
            stop = "deadline"
            break
        attempted += 1
        mid_seed = seed.copy()
        mid_seed[cont] = interior[cont]
        if _start_is_singular(
            evaluator if evaluator is not None else cached_evaluator(model),
            _subnlp_start(seed, int_mask, lb, ub),
            _subnlp_start(mid_seed, int_mask, lb, ub),
        ):
            # #2396: the zero start puts every continuous variable at its lower
            # bound, the singularity of ``log(x)`` / ``log(z - b)`` on a model
            # bounded just above it. Such a candidate's one solve starts from the
            # box midpoint instead -- still one start per candidate (#1004); a
            # non-singular zero start, which #1004 measured detecting 192 of 193
            # feasible GDPlib configurations, is untouched.
            seed = mid_seed
            singular_starts += 1
        found = subnlp(
            model,
            seed,
            backend=backend,
            nlp_options=nlp_options,
            evaluator=evaluator,
            integer_tol=integer_tol,
            time_budget=budget,
        )
        if found is not None:
            results.append(found)
    # An empty return has several distinct causes — no sub-NLP was even started,
    # the deadline cut the search short, or every fixing was genuinely infeasible.
    # Reporting the count and the stop reason is what makes those distinguishable
    # after the fact; without it "found nothing" is unfalsifiable (CLAUDE.md §6).
    logger.debug(
        "one_hot_config_subnlp: %d group(s), %d residual binaries, %d/%d sub-NLP(s) "
        "attempted (%s), %d from the interior start, %d feasible",
        len(groups),
        len(residual),
        attempted,
        len(plans[:max_configs]),
        stop,
        singular_starts,
        len(results),
    )
    if stats is not None:
        stats["attempted"] = attempted
    if not groups or not dive:
        return results
    # Spend what is left of the budget on the dive, which re-solves between choices
    # and can therefore reach configurations no wave around a single point can (see
    # this function's docstring, #993). Called from HERE rather than from the
    # solver's three call sites so that no path can be left unwired — that omission
    # is exactly how #823 shipped a flag that was dead on the model class it
    # targeted.
    #
    # This used to be gated on the wave having found *nothing* (``if results or not
    # groups``). That gate made the dive unreachable on the class it was written
    # for: the wave nearly always returns a feasible-but-poor plan, so "the wave
    # found nothing" almost never happens, and the better search never ran (#1062).
    # Measured on syn/rsyn at the production envelope (9 s shared by both searches,
    # i.e. what ``_gdp_config_deadline`` grants at a 60 s limit), wave best vs. the
    # two of them together, internal minimise convention:
    #
    #   rsyn0805m  -321.96 -> -1267.38 (dive 6.9 s)
    #   syn40m       +0.95 ->   -23.16 (dive 3.1 s)
    #   rsyn0840m   -11.06 ->   -92.11 (dive 5.5 s)
    #   syn20m02m  -636.72 ->  -636.72 (wave used the whole envelope; dive got 0 s)
    #
    # The dive is *added*, never substituted: its points are appended to the wave's
    # and the caller keeps the best, so this can only widen the candidate set. Both
    # searches return points from :func:`subnlp`, which re-verifies integer- and
    # constraint-feasibility, so neither can propose an infeasible incumbent and
    # neither touches the dual bound.
    #
    # Cost is bounded by the caller's own ``deadline`` — the dive gets what the wave
    # left and nothing more, so the heuristic's total budget is unchanged. When the
    # wave spends the whole envelope the dive polls the expired deadline and returns
    # immediately, which is the syn20m02m row above.
    _dive_stats: dict = {}
    results.extend(
        one_hot_config_dive(
            model,
            x_relax,
            backend=backend,
            nlp_options=nlp_options,
            evaluator=evaluator,
            integer_tol=integer_tol,
            deadline=deadline,
            stats=_dive_stats,
        )
    )
    if stats is not None:
        stats["attempted"] = attempted + int(_dive_stats.get("attempted", 0))
    return results


def _gdp_dive_memo_enabled() -> bool:
    """Whether :func:`one_hot_config_dive` remembers completed configurations
    (``DISCOPT_GDP_DIVE_MEMO``; ``=0`` restores the memo-less dive).

    Measured on gdplib (native-kernel seed path, on ``18d65f36a``): the dive's
    randomised restarts keep completing configurations it has already solved -- 15
    of 26 sub-NLP solves on ``eight_process`` big-M, 16 of 19 on ``modprodnet``
    big-M (one disjunction, two configurations) -- and run until the seed deadline.
    Interleaved A/B over 12 gdplib cells, 3 reps each: ``modprodnet`` big-M
    3.24 +/- 0.04 s -> 2.06 +/- 0.03 s (the dive stops "exhausted"); the other 11
    cells unchanged within their spread, with identical status, objective,
    ``gap_certified`` and node count on every certifying cell. A deadline-bound dive
    (``eight_process``) gains nothing: cheaper restarts only fit more restarts.

    When on, a configuration whose first start already returned a point is not
    solved again, one whose first start failed is retried from the dive's own
    point only, and the dive stops once every one-hot configuration has been
    completed. Primal only: it changes which incumbents are proposed, never a
    bound.

    A "stop after K restarts that complete nothing new" rule was tried and rejected:
    later restarts are *more* random (``p_rand`` grows with the restart count), so a
    stall early in the run does not mean the space is spent. On the one-disjunction
    model in ``test_gdp_dive_memo.py`` it stopped after 4 repeats of the argmax
    configuration and returned 4.0, where the memo-less dive found 3.25.
    """
    return os.environ.get("DISCOPT_GDP_DIVE_MEMO", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


@attributed("one_hot_config", declined=list)
@_stops_at_solve_deadline
def one_hot_config_dive(
    model: Model,
    x_relax: np.ndarray,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    evaluator: Optional[NLPEvaluator] = None,
    integer_tol: float = 1e-5,
    deadline: Optional[float] = None,
    max_restarts: int = 64,
    max_level_solves: int = 4000,
    seed: int = 0,
    stats: Optional[dict] = None,
) -> list[tuple[np.ndarray, float]]:
    """Root primal constructor for GDPs that *re-solves* between disjunct choices.

    Why this exists alongside :func:`one_hot_config_subnlp` (#993). That function
    enumerates configurations in Hamming waves around one static point — the
    relaxation's per-group argmax — and never re-solves. Measured against BARON's
    proven-optimal configuration on two nonlinear GDPlib models, the answer is not
    in reach of any such wave:

    ==================  ======  ========================  =========================
    model               groups  demotions from the argmax  plan index in the wave
    ==================  ======  ========================  =========================
    syngas                  26  3                         743 (``max_configs`` 256)
    batch_processing        29  15                        C(29,15) ~ 7.7e7
    ==================  ======  ========================  =========================

    Nothing else was the cause: with the integers pinned to BARON's configuration
    the fixed-integer sub-NLP solves in 0.07 s (batch_processing, obj 679365.33 =
    the reference optimum) and 0.36 s (syngas, 4669.0235) *from the constructor's
    own zero start*, and on batch_processing the environment, the presolved bounds,
    the seed ranking and the continuous start were each eliminated by a separate
    arm (all four cells of a 2x2, plus five starts, 0 feasible in 1329 attempts).
    A weak big-M relaxation (root 546850 vs 679365; 2.06 vs 4669) simply cannot
    rank disjuncts well enough for one-shot rounding, and a bigger ``max_configs``
    is the same wrong mechanism with a bigger constant.

    What re-solving buys. Fix one group, re-solve the relaxation, and the remaining
    fractional indicators move in response. In a design GDP the objective pulls
    *every* group's argmax to the cheap disjunct at once — hence 15 simultaneous
    demotions — but once a prefix of cheap choices is pinned the relaxation itself
    becomes infeasible, and that refusal is the information the wave never gets.
    Measured, the refusals are trustworthy: 0 of 412 flipped to feasible when
    retried from an independent start.

    Three ingredients, each added because a measurement demanded it:

    * **Learned decision order.** Plain chronological backtracking thrashes (60 s
      bought 21 of 26 groups on syngas, 17 of 29 on batch_processing, no feasible
      point). Recording the group that dead-ends and deciding it first on the next
      restart is what first completed batch_processing — obj 1063445 at 12.1 s,
      where the wave returns nothing at all.
    * **Randomised choice, GRASP-style.** A deterministic restart re-walks its own
      path: syngas repeated one dead end 65 times. Randomising the *score* is not
      enough — its size-2 groups sit at margins near 1.0, so additive noise never
      flips one — so the disjunct *order* itself is randomised with probability
      rising per restart. This cut batch_processing's time-to-first-feasible from
      12.3 s to 5.3 s and found 41 configurations in 60 s.
    * **Local repair.** A dead end at depth 25 of 26 means the answer is one repair
      away, so discarding the prefix is waste. Only the last ``k`` decisions are
      released (k doubling: 3, 6, 12, ...) with the dead-end group decided first,
      and a full restart happens only once ``k`` exceeds the depth.

    Cost is bounded three ways — the absolute ``deadline`` (polled before every
    solve, and each solve capped so one cannot overrun it), ``max_restarts``, and
    ``max_level_solves``.

    Soundness: every returned point comes from :func:`subnlp`, which re-verifies
    integer- and constraint-feasibility, so this proposes incumbents only and never
    touches the dual bound. A local "infeasible" verdict on a nonconvex partial
    fixing is used *only* to redirect this heuristic's own search — never to prune a
    node — so a wrong verdict costs candidates, never correctness. Every bound
    mutation is restored in a ``finally``.

    Args:
        model: The optimization model.
        x_relax: Relaxation point at the node; the dive's starting point.
        backend: ``solve_nlp(evaluator, x0, options=...)`` callable.
        nlp_options: Options forwarded to the NLP backend.
        evaluator: Pre-built evaluator; one is constructed if omitted.
        integer_tol: Integrality tolerance forwarded to :func:`subnlp`.
        deadline: Absolute ``perf_counter`` deadline.
        max_restarts: Cap on randomised restarts.
        max_level_solves: Cap on relaxation solves across all restarts.
        seed: RNG seed. Fixed by default so the heuristic is reproducible.

    Returns:
        Every feasible ``(x, obj)`` found, in discovery order (possibly empty).
    """
    int_mask = _get_integer_mask(model)
    if not np.any(int_mask):
        return []

    lb0, ub0 = _get_variable_bounds(model)
    n_vars = int(int_mask.size)
    x_relax = np.asarray(x_relax, dtype=np.float64)
    groups, _decided = _prune_decided_groups(
        _scan_one_hot_rows(model, int_mask, n_vars), *_pinned_bounds(model, lb0, ub0)
    )
    if not groups:
        return []

    backend = _resolve_backend(backend)
    if evaluator is None:
        evaluator = cached_evaluator(model)
    slot_map = _flat_slot_map(model)
    saved = [(v.lb.copy(), v.ub.copy()) for v in model._variables]
    opts = _heuristic_nlp_options(nlp_options)

    n_groups = len(groups)
    zero_cont = np.clip(0.0, lb0, ub0)
    rng = np.random.default_rng(seed)

    results: list[tuple[np.ndarray, float]] = []
    # Groups that have dead-ended, most recent first: the learned decision order,
    # carried ACROSS restarts. Deciding a known-constrained group early is what
    # first completed batch_processing.
    priority: list[int] = []
    level_solves = 0
    # Sub-NLP solves issued below. Distinct from ``level_solves``, which counts
    # *relaxation* solves: the caller's ``subnlp_calls`` must report the former.
    subnlp_attempts = 0
    restarts = 0
    dead_ends = 0
    repairs = 0
    stop = "restart cap"
    # Configuration memo (DISCOPT_GDP_DIVE_MEMO). Key: the rounded integer part of
    # the sub-NLP's first start, which fixes every integer the sub-NLP fixes; value:
    # whether that start returned a point. The first start's continuous part is the
    # constant ``zero_cont``, so a repeat of it is the same solve again.
    memo_on = _gdp_dive_memo_enabled()
    seen: dict[tuple, bool] = {}
    repeats = 0
    # Every one-hot configuration completed once: nothing a further restart can
    # complete is new. Only the group picks count -- an integer outside the groups
    # can still differ, which keeps this a lower bound on the key space.
    picks_seen: set[tuple[int, ...]] = set()
    n_configs = 1
    for group in groups:
        n_configs *= len(group)

    def _release_all() -> None:
        for v, (lb_v, ub_v) in zip(model._variables, saved):
            v.lb = lb_v.copy()
            v.ub = ub_v.copy()

    def _fix_group(gi: int, pick: int) -> None:
        for j in groups[gi]:
            v, local = slot_map[j]
            _fix_slot(v, local, 0.0)
        v, local = slot_map[pick]
        _fix_slot(v, local, 1.0)

    def _release_group(gi: int) -> None:
        for j in groups[gi]:
            v, local = slot_map[j]
            _set_slot_bounds(v, local, float(lb0[j]), float(ub0[j]))

    def _level_solve(x_start: np.ndarray) -> Optional[np.ndarray]:
        """Relaxation under the current partial fixing; None means 'refused'."""
        nonlocal level_solves
        lb_cur, ub_cur = _get_variable_bounds(model)
        step_opts = dict(opts)
        cap = _deadline_wall_cap(deadline)
        if cap is not None:
            step_opts.setdefault("max_wall_time", cap)
        level_solves += 1
        try:
            res = backend(evaluator, np.clip(x_start, lb_cur, ub_cur), options=step_opts)
        except BaseException:
            # Backends can raise PanicException (PyO3), which is not an Exception.
            # A failed step is a refusal like any other; it only redirects the dive.
            return None
        if res.x is None:
            return None
        x = np.asarray(res.x, dtype=np.float64)
        # Judge the POINT, not the status: the dive needs "is this partial fixing
        # satisfiable", and an interior-point solver reports ITERATION_LIMIT at
        # points that are already feasible and OPTIMAL at points that are not.
        return x if _check_constraint_feasibility(evaluator, x) else None

    def _out_of_budget() -> bool:
        return (deadline is not None and _now() >= deadline) or level_solves >= max_level_solves

    try:
        while restarts < max_restarts:
            if _out_of_budget():
                stop = "deadline" if level_solves < max_level_solves else "solve cap"
                break
            restarts += 1
            # Restart 1 is the pure deterministic dive; later restarts diversify.
            p_rand = 0.0 if restarts == 1 else min(0.05 * restarts, 0.5)
            _release_all()
            fixed: dict[int, int] = {}
            history: list[int] = []
            forced: list[int] = []
            x_cur = np.clip(x_relax, lb0, ub0)
            k_repair = 3

            while len(fixed) < n_groups and not _out_of_budget():
                remaining = [gi for gi in range(n_groups) if gi not in fixed]
                # A local repair's own groups first, then the learned order.
                candidates = [gi for gi in forced if gi in remaining]
                if not candidates:
                    candidates = [gi for gi in priority if gi in remaining]
                if candidates:
                    gi = (
                        candidates[int(rng.integers(len(candidates)))]
                        if rng.random() < p_rand
                        else candidates[0]
                    )
                else:
                    # Most decisive group first: the largest argmax margin at the
                    # CURRENT point, which moves as fixings accumulate.
                    best_gi, best_margin = remaining[0], -np.inf
                    for g in remaining:
                        o = sorted(groups[g], key=lambda j: -float(x_cur[j]))
                        mg = float(x_cur[o[0]]) - (float(x_cur[o[1]]) if len(o) > 1 else 0.0)
                        if mg > best_margin:
                            best_gi, best_margin = g, mg
                    gi = best_gi
                order = sorted(groups[gi], key=lambda j: -float(x_cur[j]))
                if rng.random() < p_rand:
                    order = [order[i] for i in rng.permutation(len(order))]

                placed = False
                for pick in order:
                    if _out_of_budget():
                        break
                    _fix_group(gi, pick)
                    x_new = _level_solve(x_cur)
                    if x_new is not None:
                        fixed[gi] = pick
                        history.append(gi)
                        x_cur = x_new
                        placed = True
                        break
                if placed:
                    if gi in forced:
                        forced.remove(gi)
                    continue
                if _out_of_budget():
                    break  # ran out mid-group; not a dead end, so learn nothing

                _release_group(gi)
                dead_ends += 1
                if k_repair > len(history):
                    break  # repair exhausted: restart instead
                repairs += 1
                undone = history[-k_repair:]
                for h in undone:
                    _release_group(h)
                    fixed.pop(h, None)
                history = history[: len(history) - k_repair]
                forced = [gi] + [h for h in undone if h != gi]
                x_back = _level_solve(x_cur)
                if x_back is not None:
                    x_cur = x_back
                k_repair *= 2

            if len(fixed) < n_groups:
                # Learn from the failure: whatever this restart could not place gets
                # decided first next time, while the prefix is still short enough to
                # accommodate it.
                for gi in range(n_groups):
                    if gi not in fixed:
                        if gi in priority:
                            priority.remove(gi)
                        priority.insert(0, gi)
                        break
                continue

            # A complete configuration: hand it to the ordinary sub-NLP, which fixes
            # every integer (the dive's groups plus any binary outside them, rounded
            # from the DIVE's point rather than the root's) and verifies the result.
            seed_x = x_cur.copy()
            seed_x[~int_mask] = zero_cont[~int_mask]
            for gi, group in enumerate(groups):
                for j in group:
                    seed_x[j] = 0.0
                seed_x[fixed[gi]] = 1.0
            starts: tuple[np.ndarray, ...] = (seed_x, x_cur)
            if memo_on:
                key = tuple(np.round(np.clip(seed_x, lb0, ub0)[int_mask]).tolist())
                picks_seen.add(tuple(fixed[gi] for gi in range(n_groups)))
                if key in seen:
                    repeats += 1
                    # A configuration whose first start already returned a point
                    # adds nothing; one whose first start failed still gets the
                    # dive's own point, which differs between restarts.
                    starts = () if seen[key] else (x_cur,)
            # Two starts, in the order measured to matter: the zero continuous start
            # (what makes a fresh configuration solve at all) then the dive's own
            # point (better once the configuration is nearly settled).
            found = None
            for si, x0 in enumerate(starts):
                subnlp_attempts += 1
                found = subnlp(
                    model,
                    np.clip(x0, lb0, ub0),
                    backend=backend,
                    nlp_options=nlp_options,
                    evaluator=evaluator,
                    integer_tol=integer_tol,
                    time_budget=(None if deadline is None else max(0.0, deadline - _now())),
                )
                if memo_on and si == 0 and x0 is seed_x:
                    seen[key] = found is not None
                if found is not None or _out_of_budget():
                    break
            if found is not None:
                results.append(found)
            if memo_on and len(picks_seen) >= n_configs:
                stop = "exhausted"
                break
    finally:
        for v, (lb_v, ub_v) in zip(model._variables, saved):
            v.lb = lb_v
            v.ub = ub_v

    # §6: without these counts an empty return is unfalsifiable — no restart ran,
    # the deadline cut it, or every configuration was genuinely infeasible.
    logger.debug(
        "one_hot_config_dive: %d group(s), %d restart(s), %d dead end(s), %d local "
        "repair(s), %d relaxation solve(s), %d sub-NLP solve(s) (%s), %d feasible, "
        "%d repeated configuration(s), %d distinct",
        n_groups,
        restarts,
        dead_ends,
        repairs,
        level_solves,
        subnlp_attempts,
        stop,
        len(results),
        repeats,
        len(seen),
    )
    if stats is not None:
        stats["attempted"] = subnlp_attempts
        stats["repeats"] = repeats
        stats["distinct"] = len(seen)
        stats["stop"] = stop
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Improvement heuristics: diving, RINS, local branching
#
# These follow the SOTA rule inventory's "incumbent search" component. They only
# ever *propose* feasible incumbents; they never alter the dual (lower) bound, so
# they cannot weaken the global optimality certificate. All bound mutations on
# the model are temporary and restored in a ``finally`` block.
# ─────────────────────────────────────────────────────────────────────────────


def _flat_slot_map(model: Model) -> list[tuple[object, int]]:
    """Map each flat variable index to ``(variable, local_offset)``.

    Lets a heuristic fix a single scalar slot of a (possibly vector) variable by
    writing into ``v.lb.flat[local]`` / ``v.ub.flat[local]``.
    """
    slots: list[tuple[object, int]] = []
    for v in model._variables:
        for local in range(v.size):
            slots.append((v, local))
    return slots


def _resolve_backend(backend: Optional[Callable]) -> Callable:
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        return get_nlp_solver("auto")
    return backend


def _set_slot_bounds(v: object, local: int, lo: float, hi: float) -> None:
    """Set scalar slot ``local`` of variable ``v`` to ``[lo, hi]``.

    Variable bound arrays are read-only views (``np.broadcast_to``), so writing in
    place raises; they must be replaced with writable copies. The caller
    saves/restores the originals.
    """
    new_lb = np.array(v.lb, dtype=np.float64)  # type: ignore[attr-defined]
    new_ub = np.array(v.ub, dtype=np.float64)  # type: ignore[attr-defined]
    new_lb.flat[local] = lo
    new_ub.flat[local] = hi
    v.lb = new_lb  # type: ignore[attr-defined]
    v.ub = new_ub  # type: ignore[attr-defined]


def _fix_slot(v: object, local: int, value: float) -> None:
    """Fix scalar slot ``local`` of variable ``v`` to ``value``."""
    _set_slot_bounds(v, local, value, value)


def _finalize_candidate(
    evaluator: NLPEvaluator,
    x: np.ndarray,
    int_mask: np.ndarray,
    integer_tol: float,
    feas_tol: float,
) -> Optional[tuple[np.ndarray, float]]:
    """Snap integers, verify integer + constraint feasibility, return (x, obj)."""
    x_out = np.asarray(x, dtype=np.float64).copy()
    if np.any(int_mask):
        x_out[int_mask] = np.round(x_out[int_mask])
        if not _is_integer_feasible(x_out, int_mask, tol=integer_tol):
            return None
    if not _check_constraint_feasibility(evaluator, x_out, tol=feas_tol):
        return None
    obj = float(evaluator.evaluate_objective(x_out))
    return x_out, obj


@attributed(_diving_key)
@_stops_at_solve_deadline
def diving(
    model: Model,
    x_relax: np.ndarray,
    *,
    mode: str = "fractional",
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    max_dives: Optional[int] = None,
    integer_tol: float = 1e-5,
    feas_tol: float = 1e-6,
    evaluator: Optional[NLPEvaluator] = None,
    deadline: Optional[float] = None,
) -> Optional[tuple[np.ndarray, float]]:
    """Diving heuristic: progressively fix one fractional integer and re-solve.

    Starting from a relaxation point, each dive step selects one fractional
    integer variable, fixes it to a rounded value, and re-solves the continuous
    NLP relaxation under the accumulated fixings. The dive ends when all integers
    are integral (success) or a sub-NLP is infeasible (failure).

    ``mode`` selects the variable/direction rule:

    * ``"fractional"`` — fix the most fractional integer (closest to 0.5),
      rounding to the nearest integer.
    * ``"objective"`` — fix the most fractional integer, rounding in the
      direction the objective gradient prefers (down where ``dF/dx_i > 0`` for a
      minimization, i.e. toward the cheaper neighbour).

    Returns ``(x, obj)`` for a feasible incumbent, else ``None``. The dual bound
    is never touched.
    """
    int_mask = _get_integer_mask(model)
    int_idx = np.nonzero(int_mask)[0]
    if int_idx.size == 0:
        return None

    backend = _resolve_backend(backend)
    if evaluator is None:
        evaluator = cached_evaluator(model)
    lb0, ub0 = _get_variable_bounds(model)
    slot_map = _flat_slot_map(model)

    opts = _heuristic_nlp_options(nlp_options)

    fixed = np.zeros(int_mask.shape[0], dtype=bool)
    x_cur = np.clip(np.asarray(x_relax, dtype=np.float64), lb0, ub0)
    saved = [(v.lb.copy(), v.ub.copy()) for v in model._variables]
    budget = max_dives if max_dives is not None else int(int_idx.size) + 1

    try:
        for _ in range(budget):
            # Each dive step is a full continuous NLP solve. On the no-relaxation
            # flowsheet class those solves are seconds each and (worse) overrun
            # their own ``max_wall_time`` because each IPM iteration's exact
            # Hessian is expensive — so ``budget`` unpolled dives blow a tight
            # ``time_limit`` (heatexch_gen3: diving alone ran tens of seconds past
            # the deadline, F4). Poll the absolute deadline before launching each
            # sub-NLP and stop the dive when it has passed. Skipping the remaining
            # dive steps is always sound: diving is a primal heuristic and never
            # affects the dual bound.
            if deadline is not None and _now() >= deadline:
                return None
            dive_opts = dict(opts)
            _dive_cap = _deadline_wall_cap(deadline)
            if _dive_cap is not None:
                # The poll above bounds how many dive steps START, not how long
                # the one that started runs — which is why the overrun this
                # comment describes survived the poll (#966). Cap the step too.
                dive_opts.setdefault("max_wall_time", _dive_cap)
            try:
                res = backend(evaluator, x_cur, options=dive_opts)
            except BaseException:
                return None
            # A capped step that hits TIME_LIMIT ends the dive, exactly as the
            # poll above would have one step later. Sound either way: diving is a
            # primal heuristic and never touches the dual bound.
            if not _is_nlp_feasible(res):
                return None
            x = np.asarray(res.x, dtype=np.float64)

            frac = np.abs(x - np.round(x))
            cand = [i for i in int_idx if not fixed[i] and frac[i] > integer_tol]
            if not cand:
                return _finalize_candidate(evaluator, x, int_mask, integer_tol, feas_tol)

            # Select the most fractional unfixed integer (closest to 0.5).
            sel = min(cand, key=lambda i: abs(frac[i] - 0.5))

            if mode == "objective":
                try:
                    grad = np.asarray(evaluator.evaluate_gradient(x))
                    # Minimization: round toward the cheaper neighbour.
                    rounded = np.floor(x[sel]) if grad[sel] > 0 else np.ceil(x[sel])
                except BaseException:
                    rounded = np.round(x[sel])
            else:
                rounded = np.round(x[sel])
            rounded = float(np.clip(rounded, lb0[sel], ub0[sel]))

            v, local = slot_map[sel]
            _fix_slot(v, local, rounded)
            fixed[sel] = True
            x_cur = x.copy()
            x_cur[sel] = rounded
            x_cur = np.clip(x_cur, lb0, ub0)
        return None
    finally:
        for v, (lb_v, ub_v) in zip(model._variables, saved):
            v.lb = lb_v
            v.ub = ub_v


@_stops_at_solve_deadline
def fractional_diving(
    model: Model, x_relax: np.ndarray, **kwargs
) -> Optional[tuple[np.ndarray, float]]:
    """Diving that fixes the most fractional integer, rounding to nearest."""
    return diving(model, x_relax, mode="fractional", **kwargs)


@_stops_at_solve_deadline
def objective_diving(
    model: Model, x_relax: np.ndarray, **kwargs
) -> Optional[tuple[np.ndarray, float]]:
    """Diving that rounds toward the objective-preferred neighbour."""
    return diving(model, x_relax, mode="objective", **kwargs)


@attributed("rins")
@_stops_at_solve_deadline
def rins(
    model: Model,
    x_incumbent: np.ndarray,
    x_relax: np.ndarray,
    *,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    integer_tol: float = 1e-5,
    feas_tol: float = 1e-6,
    evaluator: Optional[NLPEvaluator] = None,
    deadline: Optional[float] = None,
) -> Optional[tuple[np.ndarray, float]]:
    """RINS (Relaxation Induced Neighborhood Search).

    Fix every integer variable on which the incumbent and the relaxation agree,
    then dive on the remaining (disagreeing) integers. This searches the
    neighbourhood "between" the incumbent and the relaxation — often where better
    incumbents hide — at the cost of one restricted dive. Returns ``(x, obj)`` or
    ``None``; the dual bound is never touched.
    """
    int_mask = _get_integer_mask(model)
    int_idx = np.nonzero(int_mask)[0]
    if int_idx.size == 0:
        return None

    if evaluator is None:
        evaluator = cached_evaluator(model)
    lb0, ub0 = _get_variable_bounds(model)
    slot_map = _flat_slot_map(model)

    x_inc = np.asarray(x_incumbent, dtype=np.float64)
    x_rel = np.asarray(x_relax, dtype=np.float64)

    agree = [
        i
        for i in int_idx
        if abs(np.round(x_inc[i]) - np.round(x_rel[i])) <= integer_tol
        and abs(x_rel[i] - np.round(x_rel[i])) <= integer_tol
    ]
    # Nothing fixed (full disagreement) degenerates to a plain dive; nothing free
    # (full agreement) means RINS has no neighbourhood to explore.
    if len(agree) == int_idx.size:
        return None

    saved = [(v.lb.copy(), v.ub.copy()) for v in model._variables]
    try:
        for i in agree:
            val = float(np.clip(np.round(x_inc[i]), lb0[i], ub0[i]))
            v, local = slot_map[i]
            _fix_slot(v, local, val)
        # Dive on the restricted model (fresh evaluator reads the tightened bounds).
        return diving(
            model,
            x_rel,
            mode="fractional",
            backend=backend,
            nlp_options=nlp_options,
            integer_tol=integer_tol,
            feas_tol=feas_tol,
            deadline=deadline,
        )
    finally:
        for v, (lb_v, ub_v) in zip(model._variables, saved):
            v.lb = lb_v
            v.ub = ub_v


def _restrict_slot(v: object, local: int, lo: float, hi: float) -> None:
    """Restrict scalar slot ``local`` of ``v`` to the range ``[lo, hi]``.

    Like :func:`_fix_slot` but sets a (possibly non-degenerate) bound range; the
    caller saves/restores the originals.
    """
    new_lb = np.array(v.lb, dtype=np.float64)  # type: ignore[attr-defined]
    new_ub = np.array(v.ub, dtype=np.float64)  # type: ignore[attr-defined]
    new_lb.flat[local] = lo
    new_ub.flat[local] = hi
    v.lb = new_lb  # type: ignore[attr-defined]
    v.ub = new_ub  # type: ignore[attr-defined]


@attributed("rens")
@_stops_at_solve_deadline
def rens(
    model: Model,
    x_relax: np.ndarray,
    *,
    sub_solver: Callable[[Model], Optional[tuple[np.ndarray, float]]],
    integer_tol: float = 1e-5,
    max_free: int = 24,
) -> Optional[tuple[np.ndarray, float]]:
    """RENS (Relaxation Enforced Neighborhood Search).

    Fix every integer that is (near-)integral in the relaxation ``x_relax`` and
    restrict each *fractional* integer to its ``{floor, ceil}`` unit box. The
    resulting sub-MINLP — far smaller than the original, since only the fractional
    integers stay free — is solved *exactly* by ``sub_solver(model)``, which sees
    the tightened bounds and returns ``(x_flat, obj)`` or ``None``.

    RENS thus lands the **optimal** integer assignment in the relaxation's
    rounding neighbourhood, where all-at-once rounding (the feasibility pump) and
    greedy single-direction diving settle for a feasible-but-suboptimal one. On a
    near-integral convex relaxation (the typical MIQP case) the neighbourhood is
    tiny and its optimum is usually the global optimum, so injecting it early
    collapses the surrounding branch-and-bound search to a quick optimality proof.

    Returns ``None`` (cheaply, after only a fractionality count) when more than
    ``max_free`` integers are fractional — the neighbourhood is then too large to
    be worth an exact sub-solve, and the caller should fall back to the pump /
    diving. The model's bounds are always restored before returning; the dual
    bound is never touched (the caller injects the result only on improvement).

    Reference: Berthold, "RENS — the optimal rounding", Math. Prog. Comp. 2014.
    """
    int_mask = _get_integer_mask(model)
    int_idx = np.nonzero(int_mask)[0]
    if int_idx.size == 0:
        return None
    x = np.asarray(x_relax, dtype=np.float64)
    if x.size <= int(int_idx.max()):
        return None
    lb0, ub0 = _get_variable_bounds(model)
    frac = np.abs(x[int_idx] - np.round(x[int_idx]))
    if int((frac > integer_tol).sum()) > max_free:
        return None

    slot_map = _flat_slot_map(model)
    saved = [(v.lb.copy(), v.ub.copy()) for v in model._variables]
    try:
        for k, i in enumerate(int_idx):
            xi = float(x[i])
            if frac[k] <= integer_tol:
                lo = hi = float(np.clip(np.round(xi), lb0[i], ub0[i]))
            else:
                lo = float(np.clip(np.floor(xi), lb0[i], ub0[i]))
                hi = float(np.clip(np.ceil(xi), lb0[i], ub0[i]))
            v, local = slot_map[i]
            _restrict_slot(v, local, lo, hi)
        return sub_solver(model)
    finally:
        for v, (lb_v, ub_v) in zip(model._variables, saved):
            v.lb = lb_v
            v.ub = ub_v


def _binary_slot_term(model: Model, flat_idx: int):
    """Build a scalar modeling Expression for binary flat slot ``flat_idx``.

    Maps the flat index to its backing :class:`Variable` and component and
    returns either the scalar variable itself (``size == 1``) or the indexed
    component ``v[unravel(local)]``, suitable for assembling a linear cut.
    """
    slot_map = _flat_slot_map(model)
    v, local = slot_map[flat_idx]
    if v.size == 1:  # type: ignore[attr-defined]
        return v
    shape = v.shape  # type: ignore[attr-defined]
    if len(shape) <= 1:
        return v[local]  # type: ignore[index]
    return v[tuple(int(i) for i in np.unravel_index(local, shape))]  # type: ignore[index]


def _local_branching_submip(
    model: Model,
    x_incumbent: np.ndarray,
    binary_idx: list[int],
    *,
    k: int,
    backend: Optional[Callable],
    nlp_options: Optional[dict],
    integer_tol: float,
    feas_tol: float,
    evaluator: NLPEvaluator,
    time_limit: float,
    max_nodes: int,
    gap_tolerance: float,
) -> Optional[tuple[np.ndarray, float]]:
    """Scalable local branching via a bounded sub-MIP (Fischetti–Lodi 2003).

    Adds the Hamming-distance cut

        ``sum_{j: xbar_j=0} x_j + sum_{j: xbar_j=1} (1 - x_j) <= k``

    over the binary variables as a single linear constraint, then re-solves the
    restricted problem with a SMALL budget. Unlike the enumeration variant in
    :func:`local_branching`, the cost is independent of the binary count, so this
    works for the ``graphpart`` family (108 binaries) where enumerating ``C(n,k)``
    flip sets is hopeless.

    The cut is appended to ``model._constraints`` and removed in a ``finally`` so
    the caller's model is left byte-for-byte unchanged. The sub-solve is launched
    with ``_lns_enabled=False`` so it can NEVER re-enter this LNS layer (recursion
    guard), and is bounded by ``time_limit`` / ``max_nodes``.

    Returns the best feasible ``(x, obj)`` strictly improving the incumbent's
    objective, else ``None``. Heuristic only: the returned point is re-verified
    integer- and constraint-feasible and the dual bound is never touched.
    """
    import discopt.modeling as dm

    x_inc = np.asarray(x_incumbent, dtype=np.float64)
    incumbent_bits = {i: float(np.round(x_inc[i])) for i in binary_idx}

    # Assemble the symbolic Hamming-distance expression over the binaries.
    terms = []
    for i in binary_idx:
        term = _binary_slot_term(model, i)
        if incumbent_bits[i] >= 0.5:
            terms.append(1 - term)
        else:
            terms.append(term)
    cut = dm.sum(terms) <= float(k)

    inc_obj = float(evaluator.evaluate_objective(x_inc))

    n_constraints_before = len(model._constraints)
    model._constraints.append(cut)
    try:
        from discopt.solver import solve_model

        result = solve_model(
            model,
            time_limit=max(0.0, float(time_limit)),
            gap_tolerance=float(gap_tolerance),
            max_nodes=int(max_nodes),
            # Seed the sub-solve at the incumbent so it starts feasible for the cut.
            initial_point=x_inc.copy(),
            # CRITICAL recursion guard: the sub-solve must not re-enter this layer.
            _lns_enabled=False,
        )
    except Exception:
        return None
    finally:
        # Restore the model exactly: drop the appended cut (append-then-pop).
        del model._constraints[n_constraints_before:]

    x_dict = getattr(result, "x", None)
    if not isinstance(x_dict, dict):
        return None
    # SolveResult.x is keyed by variable name; flatten back to the model's flat
    # variable order to match the incumbent / evaluator layout.
    chunks: list[np.ndarray] = []
    for v in model._variables:
        if v.name not in x_dict:
            return None
        chunks.append(np.asarray(x_dict[v.name], dtype=np.float64).reshape(-1))
    x_out = np.concatenate(chunks) if chunks else np.array([], dtype=np.float64)
    if x_out.shape[0] != x_inc.shape[0]:
        return None

    cand = _finalize_candidate(evaluator, x_out, _get_integer_mask(model), integer_tol, feas_tol)
    if cand is None:
        return None
    _, obj_cand = cand
    # Strict improvement only — never propose a non-improving incumbent.
    if not np.isfinite(obj_cand) or obj_cand >= inc_obj - 1e-9:
        return None
    return cand


# #912: each converted primal heuristic gets a share of the root ILS budget in
# proportion to the wall slice it used to be given, so the deterministic budgets
# preserve the *relative* effort the tuned wall budgets encoded. ILS had 5 s,
# ``integer_box_search`` 4 s, ``local_branching`` a 2 s sub-MIP slice, and
# ``one_hot_swap_search`` 1 s. Handing all four the ILS number instead was
# measured (interleaved, 3 rounds/arm) at 1.38x wall on syn05hfsg and 1.18x on
# fac2 for identical node counts — sound but harmful, which under CLAUDE.md §5
# does not ship.
_BOX_BUDGET_RATIO = 0.8  # 4 s / 5 s
_LB_BUDGET_RATIO = 0.4  # 2 s / 5 s
_SWAP_BUDGET_RATIO = 0.2  # 1 s / 5 s

# (#912 removed ``_LB_SUBNLP_PRIOR_S``, the ~15 ms prior for one enumeration
# sub-NLP. It existed only to convert a round's *solve count* into a predicted
# wall time so the round could be compared against a remaining wall budget. Local
# branching now compares the solve count against a remaining *solve* budget, so
# there is nothing left to convert and no measured mean to drift with the
# machine. Deleted rather than left dangling — CLAUDE.md §3, no dead constants.)

# Minimum remaining budget (seconds) before it is worth dispatching the truncated
# neighbourhood to the bounded sub-MIP. A nested ``solve_model`` re-pays a fixed
# setup/JIT/root tax measured at ~1.6-2 s on this class (F4 territory); launching
# it with less than this is nearly all tax and no search, so below the threshold
# we truncate the enumeration outright rather than blow the slice on startup cost.
_LB_SUBMIP_MIN_BUDGET_S = 2.5


@attributed("local_branching")
@_stops_at_solve_deadline
def local_branching(
    model: Model,
    x_incumbent: np.ndarray,
    *,
    k: int = 2,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    integer_tol: float = 1e-5,
    feas_tol: float = 1e-6,
    evaluator: Optional[NLPEvaluator] = None,
    max_binaries: int = 12,
    submip_time_limit: float = 2.0,
    submip_max_nodes: int = 1000,
    submip_gap_tolerance: float = 1e-4,
    solve_budget: Optional[int] = None,
    deadline: Optional[float] = None,
    node_bound: Optional[float] = None,
    incumbent_obj: Optional[float] = None,
    gap_tolerance: float = 1e-4,
) -> Optional[tuple[np.ndarray, float]]:
    """Local branching: search the Hamming-radius-``k`` neighbourhood of a binary
    incumbent for a better feasible point.

    Classic local branching adds the constraint ``sum_{j: x*_j=0} x_j +
    sum_{j: x*_j=1}(1 - x_j) <= k`` and re-solves a sub-MIP. For up to
    ``max_binaries`` binaries we realise the same neighbourhood directly by
    enumeration: every flip of up to ``k`` binaries is fixed and the continuous
    sub-NLP (via :func:`subnlp`) is solved for each — exact and self-contained.

    For MORE than ``max_binaries`` binaries (e.g. the ``graphpart`` family's 108)
    the enumeration is hopeless, so we dispatch to :func:`_local_branching_submip`,
    which adds the Hamming cut as a single linear constraint and re-solves the
    restricted problem with a bounded budget (with a recursion guard so the
    sub-solve never re-enters the LNS layer).

    Budget enforcement (F1, bottleneck-profile-2026-07-05 §1.1). The enumeration
    branch issues ``sum_r C(n_bin, r<=k)`` sub-NLPs — 79 at k=2, 1586 at k=5 for
    12 binaries — which historically ignored its ``submip_time_limit`` slice and
    the solver's absolute ``deadline`` entirely (fac2: 1665 sub-NLPs = 84 % of
    wall; flay03m: 3330 = 96 %). It now:

    1. honours a hard absolute ``deadline`` in addition to the per-call slice,
       polling before every sub-NLP (~14 ms each — polling is free);
    2. predicts each radius round's cost as ``C(n_bin, r) x measured_mean`` and,
       when the round cannot fit the remaining budget, truncates the enumeration
       rather than blowing past it — dispatching the *unexplored* neighbourhood
       to the bounded :func:`_local_branching_submip` so the search is not simply
       abandoned; and
    3. skips the whole search when the incumbent already matches the node
       relaxation ``node_bound`` within ``gap_tolerance`` (nothing to improve).

    This is budget enforcement only: the neighbourhood, the k-schedule policy,
    and the soundness of every proposed point are unchanged. Only proposes
    incumbents — the dual bound is untouched.

    Returns the best feasible ``(x, obj)`` found in the neighbourhood, or
    ``None``.
    """
    int_mask = _get_integer_mask(model)
    lb0, ub0 = _get_variable_bounds(model)
    binary_idx = [
        int(i) for i in np.nonzero(int_mask)[0] if lb0[i] >= -1e-9 and ub0[i] <= 1.0 + 1e-9
    ]
    if not binary_idx:
        return None

    k = max(1, min(k, len(binary_idx)))

    # (3) Nothing to improve: the incumbent already sits at the node relaxation
    # bound within tolerance, so no point in the Hamming ball can beat it. Skip
    # the whole search (heuristic-only; the dual bound is untouched either way).
    if (
        node_bound is not None
        and incumbent_obj is not None
        and np.isfinite(node_bound)
        and np.isfinite(incumbent_obj)
    ):
        # Deliberately NOT the shared certification tolerance from
        # ``solvers._gap`` (1e-6), despite looking like the same test. This gate
        # decides whether to SKIP a heuristic, so its safe direction is the
        # opposite one: a floor tighter than the certificate tolerance runs the
        # search more often, which costs time and can only ever find a better
        # incumbent. Widening it here to 1e-6 for consistency would skip more and
        # is a search-behaviour change owing its own net-positive panel (#945).
        abs_gap = incumbent_obj - float(node_bound)
        denom = max(abs(incumbent_obj), abs(float(node_bound)), 1e-10)
        if abs_gap <= 1e-9 or abs_gap / denom <= gap_tolerance:
            return None

    # Absolute wall past which no further sub-NLP may start. The effective budget
    # is the tighter of the caller's per-call slice and the solver's deadline.
    slice_deadline = _now() + max(0.0, float(submip_time_limit))
    if deadline is not None and np.isfinite(deadline):
        effective_deadline = min(slice_deadline, float(deadline))
    else:
        effective_deadline = slice_deadline

    # Scalable sub-MIP variant for large binary blocks.
    if len(binary_idx) > max_binaries:
        if evaluator is None:
            evaluator = cached_evaluator(model)
        remaining = max(0.0, effective_deadline - _now())
        return _local_branching_submip(
            model,
            x_incumbent,
            binary_idx,
            k=k,
            backend=backend,
            nlp_options=nlp_options,
            integer_tol=integer_tol,
            feas_tol=feas_tol,
            evaluator=evaluator,
            time_limit=min(float(submip_time_limit), remaining),
            max_nodes=submip_max_nodes,
            gap_tolerance=submip_gap_tolerance,
        )

    if evaluator is None:
        evaluator = cached_evaluator(model)

    x_inc = np.asarray(x_incumbent, dtype=np.float64)
    incumbent_bits = {i: float(np.round(x_inc[i])) for i in binary_idx}
    k = max(1, min(k, len(binary_idx)))

    best: Optional[tuple[np.ndarray, float]] = None
    # #912: the enumeration's extent is a deterministic sub-NLP count.
    #
    # This is the site where the wall clock did the most damage. The round-cost
    # prediction used to be ``C(n, r) x mean_subnlp_s`` against ``deadline - now``
    # — a *measured* mean wall time against a *measured* remaining wall — so which
    # radius the enumeration reached, and therefore which neighbourhood was
    # searched by brute force versus handed to the sub-MIP, was decided by how
    # fast the machine happened to be running at that moment. The same quantity
    # in solve counts (``C(n, r)`` against the remaining sub-NLP budget) answers
    # the same question — "can I afford this round?" — as a function of the model
    # alone. ``deadline`` stays as the ``time_limit`` backstop.
    if solve_budget is None:
        from discopt import solver_tuning as _st

        solve_budget = max(1, round(_LB_BUDGET_RATIO * _st.current().ils_solve_budget))
    if int(solve_budget) > 0:
        budget = WorkBudget({NLP_SOLVE: int(solve_budget)}, deadline=effective_deadline, clock=_now)
    else:
        budget = WorkBudget(None, deadline=effective_deadline, clock=_now)
    # Highest radius whose full enumeration we could afford. If the budget runs
    # out mid-schedule we hand the *unexplored* radii to the bounded sub-MIP so
    # the neighbourhood is still searched, just not by brute force.
    truncated_at: Optional[int] = None

    # Enumerate flip sets of size 0..k (size 0 re-evaluates the incumbent itself).
    for radius in range(k + 1):
        # (2) Cost this round in sub-NLP solves and stop enumerating if it cannot
        # fit the remaining budget. C(n, 0)=1 (re-evaluate incumbent) is always
        # cheap and always worth doing; larger radii are gated.
        if budget.exhausted():
            truncated_at = radius
            break
        round_calls = math.comb(len(binary_idx), radius)
        affordable = budget.remaining(NLP_SOLVE)
        if radius >= 1 and affordable is not None and round_calls > affordable:
            # Cannot afford the full round; hand the rest to the bounded sub-MIP.
            truncated_at = radius
            break

        for flip in itertools.combinations(binary_idx, radius):
            # (1) Poll the budget before every sub-NLP. Never start one past it.
            if budget.exhausted():
                truncated_at = radius
                break
            seed = x_inc.copy()
            for i in binary_idx:
                seed[i] = incumbent_bits[i]
            for i in flip:
                seed[i] = 1.0 - incumbent_bits[i]
            budget.charge(NLP_SOLVE)
            found = subnlp(
                model,
                seed,
                backend=backend,
                nlp_options=nlp_options,
                evaluator=evaluator,
                integer_tol=integer_tol,
                feas_tol=feas_tol,
            )
            if found is not None and (best is None or found[1] < best[1]):
                best = found
        else:
            # Inner loop completed without a budget break; continue the schedule.
            continue
        # Inner loop broke on the deadline: stop the whole enumeration.
        truncated_at = radius
        break

    # If the budget cut the enumeration short, search the unexplored Hamming
    # ball (radius >= truncated_at, up to k) via the bounded sub-MIP, which adds
    # the Hamming cut as one linear constraint instead of enumerating C(n, r)
    # flips. This keeps the neighbourhood covered without blowing the deadline.
    if truncated_at is not None and truncated_at <= k:
        remaining = effective_deadline - _now()
        if remaining >= _LB_SUBMIP_MIN_BUDGET_S:
            submip = _local_branching_submip(
                model,
                x_inc,
                binary_idx,
                k=k,
                backend=backend,
                nlp_options=nlp_options,
                integer_tol=integer_tol,
                feas_tol=feas_tol,
                evaluator=evaluator,
                time_limit=min(float(submip_time_limit), remaining),
                max_nodes=submip_max_nodes,
                gap_tolerance=submip_gap_tolerance,
            )
            if submip is not None and (best is None or submip[1] < best[1]):
                best = submip
    return best


def _pinned_bounds(model: Model, lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``lb``/``ub`` with every single-variable equality applied (exact, #1775 G3.3).

    A binary pinned by a row ``b == 1`` is as decided as one with ``lb == ub == 1``;
    measured with two one-hot rows over four row-pinned binaries the solve took
    32 s against 0.2 s for the same model pinned by bounds, all of it in the
    one-hot searches. Fresh arrays; the model is not touched.
    """
    from discopt._relax.uniform_relax import _fix_single_var_equalities

    return _fix_single_var_equalities(model, lb, ub)


def _prune_decided_groups(
    groups: list[list[int]], lb: np.ndarray, ub: np.ndarray
) -> tuple[list[list[int]], set[int]]:
    """The one-hot groups the bounds leave open, and the columns they decide.

    A member fixed at 0 (``ub < 0.5``) is not a choice and leaves its group; a
    group with a member fixed at 1 (``lb > 0.5``), or with no live member, is
    decided and leaves the search, its columns returned as decided so the
    residual search leaves them alone too. A group left with ONE live member is
    not decided -- that member is still a free column -- and stays a one-member
    group, so the plans seed it to 1 as before (review of #1865). Searching the
    decided ones only proposes points outside the model's own bounds. Measured
    on a GDP subproblem with every indicator fixed (#1775 G3.3), the two one-hot
    searches spent 9.1 s on 152 sub-NLPs whose points the incumbent guard then
    rejected.
    Callers pass :func:`_pinned_bounds`, so a row-pinned member counts as fixed.
    """
    open_groups: list[list[int]] = []
    decided: set[int] = set()
    for g in groups:
        live = [j for j in g if ub[j] >= 0.5]
        if any(lb[j] > 0.5 for j in g) or not live:
            decided.update(g)
        else:
            open_groups.append(live)
            decided.update(j for j in g if j not in live)
    return open_groups, decided


#: The "none of them" choice of a packing (``sum(binaries) <= 1``) group (#2396).
_NO_PICK = -1


def _interior_continuous_start(
    x: np.ndarray, int_mask: np.ndarray, lb: np.ndarray, ub: np.ndarray
) -> np.ndarray:
    """``x`` with every continuous variable of finite box at its box midpoint.

    The start of a fixed-integer sub-NLP whose zero start is singular (#2396). A
    variable with an infinite (or sentinel) bound keeps its value in ``x``.
    """
    out = np.asarray(x, dtype=np.float64).copy()
    finite = (~int_mask) & (np.abs(lb) < 1e19) & (np.abs(ub) < 1e19)
    out[finite] = 0.5 * (lb[finite] + ub[finite])
    return out


#: A slope (objective-gradient or constraint-Jacobian entry) above this, and
#: :data:`_SINGULAR_START_RATIO` times the same entry at the box midpoint, marks a
#: start on a domain singularity: ``log(x)`` at ``x = 1e-12`` has slope 1e12
#: (#2396). The gate only decides which start a candidate's one solve uses.
_SINGULAR_START_SLOPE = 1.0e8
_SINGULAR_START_RATIO = 1.0e3


def _start_slopes(evaluator: Any, x: np.ndarray) -> Optional[np.ndarray]:
    """Gradient and Jacobian values at ``x``, or ``None`` if any value is non-finite.

    Function values are checked too (a ``log`` of a nonpositive argument is
    non-finite there). Floating-point warnings are silenced; nothing is caught.
    """
    with np.errstate(all="ignore"):
        values = [np.atleast_1d(np.asarray(evaluator.evaluate_objective(x), dtype=np.float64))]
        slopes = [np.asarray(evaluator.evaluate_gradient(x), dtype=np.float64).ravel()]
        if getattr(evaluator, "n_constraints", 0):
            values.append(np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64))
            jac = evaluator.evaluate_jacobian_values(x)
            slopes.append(np.asarray(jac, dtype=np.float64).ravel())
    out = np.concatenate(slopes)
    if not (all(np.all(np.isfinite(v)) for v in values) and np.all(np.isfinite(out))):
        return None
    return out


def _start_is_singular(evaluator: Any, x: np.ndarray, reference: np.ndarray) -> bool:
    """Whether ``x`` sits on a singularity that ``reference`` (same integers) avoids.

    Singular: a non-finite value at ``x`` where ``reference`` has none, or a slope
    above :data:`_SINGULAR_START_SLOPE` that is :data:`_SINGULAR_START_RATIO`
    times the same entry at ``reference``. The comparison is what keeps a model
    whose coefficients are simply large (a big-M of 1e9 has that slope at every
    point) from reading as singular.
    """
    if getattr(evaluator, "n_constraints", 0) and not hasattr(
        evaluator, "evaluate_jacobian_values"
    ):
        # Only a dense Jacobian is available: O(m*n) twice per candidate is not
        # worth it for a gate that only chooses a start. Keep the zero start.
        return False
    at_x = _start_slopes(evaluator, x)
    at_ref = _start_slopes(evaluator, reference)
    if at_ref is None:
        return False  # the reference start is no better
    if at_x is None:
        return True
    big = np.abs(at_x) > _SINGULAR_START_SLOPE
    return bool(np.any(big & (np.abs(at_x) > _SINGULAR_START_RATIO * np.abs(at_ref))))


def _scan_one_hot_rows(model: Model, binary_mask: np.ndarray, n_vars: int) -> list[list[int]]:
    """Scan for disjoint ``sum(binaries) == 1`` rows, of any sizes.

    The equality-only view of :func:`_scan_selection_rows`; see there.
    """
    return [g for g, packing in _scan_selection_rows(model, binary_mask, n_vars) if not packing]


def _scan_selection_rows(
    model: Model,
    binary_mask: np.ndarray,
    n_vars: int,
    *,
    packing: bool = False,
) -> list[tuple[list[int], bool]]:
    """Scan for disjoint ``sum(binaries) == 1`` (and, with *packing*, ``<= 1``) rows.

    Returns ``(group, is_packing)`` pairs. A packing row ``sum(binaries) <= 1``
    (#2396) is a selection group whose choices are its members *or none of them*.
    Only rows the SOS1 lowering (``_reformulate_sos``) marks
    ``origin="sos1_selector"`` qualify: there a selector only *permits* its member to
    be nonzero, which is what justifies ranking "none" last. A general
    ``sum(z) <= 1`` row (a pick with a fixed cost, say) carries no such
    guarantee and stays in the residual search, as before. Without the SOS1 rows
    the SOS1 arm of an MPEC has no groups and its selectors are only
    nearest-rounded. Only :func:`one_hot_config_subnlp` asks for packing rows; the
    other consumers below require ``== 1``.

    This is the raw structural scan shared by two consumers with *different*
    requirements:

    * :func:`_detect_one_hot_groups` (the #280 swap move) additionally demands at
      least two groups, all of equal size — the swap pairs members by sorted
      position, which is only well defined for a clean equal-size partition.
    * :func:`one_hot_config_subnlp` (disjunct selection) has no such need: picking
      one indicator per disjunction is well defined for groups of any sizes, and
      for a single group. Requiring equal sizes there would discard exactly the
      GDP models whose disjunctions have differing numbers of disjuncts.

    Returns the disjoint groups in scan order (each a sorted list of flat binary
    indices), or ``[]`` when the model has no such rows.
    """
    from discopt._relax.milp_relaxation import _linearize_affine_expr_sparse

    groups: list[tuple[list[int], bool]] = []
    seen: set[int] = set()
    # Equality rows first, so a packing row overlapping a one-hot row never
    # displaces it (the scan keeps the first of two overlapping groups).
    rows = [c for c in model._constraints if getattr(c, "sense", None) == "=="]
    if packing:
        rows += [
            c
            for c in model._constraints
            if getattr(c, "sense", None) == "<=" and getattr(c, "origin", None) == "sos1_selector"
        ]
    for c in rows:
        sense = c.sense
        try:
            # Sparse: this scan touches EVERY constraint, and the dense
            # linearization costs O(n_vars) per row to allocate and zero — the
            # #875 shape (~460 s of root setup on a 106,711-var instance from the
            # identical pattern in ``_fix_single_var_equalities``).
            terms, const = _linearize_affine_expr_sparse(c.body, model, n_vars)
        except Exception as exc:  # noqa: BLE001 - a non-affine row is not a one-hot row
            logger.debug("one-hot row scan skipped a body: %s: %s", type(exc).__name__, exc)
            continue
        if not np.isfinite(const) or abs(float(const) + 1.0) > 1e-9:
            continue  # not ``... == 1``
        nz = sorted(j for j, v in terms.items() if abs(v) > 1e-9)
        if len(nz) < 2:
            continue
        if nz[0] < 0 or nz[-1] >= n_vars:
            continue  # out of the flat range the dense array bounded by raising
        if any(abs(terms[j] - 1.0) > 1e-9 for j in nz):
            continue  # non-unit coefficients — not a plain one-hot sum
        if nz[-1] >= binary_mask.size or not np.all(binary_mask[nz]):
            continue  # support is not entirely binary
        g = [int(i) for i in nz]
        if seen.intersection(g):
            continue  # overlapping groups: not a clean partition
        seen.update(g)
        groups.append((sorted(g), sense == "<="))
    return groups


#: Per-model cache for :func:`_integer_linear_rows`, keyed weakly on the model so a
#: discarded model takes its entry with it.
_INT_ROW_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class _IntegerRow:
    """A linear row ``sum_j coef[j] * x[idx[j]] + const (sense) 0`` over integers only."""

    idx: np.ndarray
    coef: np.ndarray
    const: float
    sense: str


def _integer_linear_rows(
    model: Model, int_mask: np.ndarray, deadline: Optional[float] = None
) -> list[_IntegerRow]:
    """The model's linear rows whose whole support is integer (#1775 G6.2).

    Once :func:`subnlp` fixes the integers, each such row is a constant, so the
    assignment either satisfies it or no continuous completion can. Rows that are
    not affine, are vector-valued, or mention any continuous variable are left out;
    leaving a row out only means the NLP decides it, as before.

    The scan linearizes every constraint once per model (sparse, the
    :func:`_scan_one_hot_rows` route), so it is cached. The key is the identity of
    every constraint in order plus the integer mask, so adding or replacing a
    constraint, or changing a variable's type, rescans.
    """
    from discopt._relax.milp_relaxation import _linearize_affine_expr_sparse

    key = (tuple(id(c) for c in model._constraints), int_mask.tobytes())
    hit = _INT_ROW_CACHE.get(model)
    if hit is not None and hit[0] == key:
        return hit[1]
    n_vars = int(int_mask.size)
    rows: list[_IntegerRow] = []
    for k, c in enumerate(model._constraints):
        if deadline is not None and k % 256 == 0 and _now() >= deadline:
            # #2723: stopped at ``deadline`` -- the rows read so far, NOT cached. A
            # subset is sound for the refutation screen (it only refutes less);
            # the next call reads them all again.
            return rows
        sense = getattr(c, "sense", None)
        if sense not in ("<=", ">=", "=="):
            continue
        try:
            terms, const = _linearize_affine_expr_sparse(c.body, model, n_vars)
        except Exception as exc:  # noqa: BLE001 - a non-affine row is left to the NLP
            logger.debug("integer-row scan skipped a body: %s: %s", type(exc).__name__, exc)
            continue
        nz = sorted(j for j, v in terms.items() if v != 0.0)
        if not nz or not np.isfinite(const) or nz[0] < 0 or nz[-1] >= n_vars:
            continue
        if not np.all(int_mask[nz]):
            continue
        rows.append(
            _IntegerRow(
                np.asarray(nz, dtype=np.int64),
                np.asarray([terms[j] for j in nz], dtype=np.float64),
                float(const),
                sense,
            )
        )
    _INT_ROW_CACHE[model] = (key, rows)
    return rows


#: Most wall seconds the DAG FBBT check of one fixing may take
#: (:func:`_refuted_by_dag_fbbt`). Measured (#2492): on the pump's assignments it
#: decided in 6-97 ms, except nuclear14a's two infeasible ones, which it proved only
#: after 8.7 s each; past the cap the check is no claim and the fixing goes on.
_SUBNLP_DAG_FBBT_MAX_S = 0.5


def _subnlp_dag_refute_enabled() -> bool:
    """``DISCOPT_SUBNLP_DAG_REFUTE`` (#2492), read at call time. Default OFF, panel
    owed; ``=1`` opts in.

    ON: :func:`subnlp` first propagates the box with its integers fixed through the
    Rust DAG FBBT (``ModelRepr.propagate_box``, the propagation the LP dive refutes
    its boxes with) and refuses a fixing it proves empty, before node FBBT and the
    NLP. Heuristic only: a refused fixing is a sub-NLP not solved, and no bound reads
    it.

    Measured (#2492, the LP pump's assignments on 10 MINLPLib instances, each fixed in
    SCIP 10 as ground truth): of 7 assignments SCIP proves infeasible, this check
    refutes 4 in 6-18 ms (crudeoil_li05, portfol_robust200_03, gastrans582_cold13) and
    2 more only after 8.7 s (nuclear14a, past the cap); ``subnlp`` had spent 2.7-10.0 s
    on each, its node FBBT refuting one of them (portfol, after 2.4 s). On the 9
    assignments ``subnlp`` completes, it refutes none.

    Why OFF: its section 5 panel (89 instances, 30 s, one rep) was cert-clean, with
    certified 60 -> 61 (gastrans582_cold13) and points 77 -> 79. But in a 3-rep
    recheck, bchoco07's in-solve ``oa_rounding`` incumbent failed the panel's
    independent check (``check_feasibility``, absolute 1e-5) in 4 of 5 ON finds
    (equality residuals 1.9e-5 to 0.18), and in 0 of 5 OFF finds. The points pass
    ``verify_point``, whose allowance on that row scales with its terms (about 175
    there). The refutation only skips sub-NLPs, so the mechanism is the later
    completions it leaves time for, which stop at their first row-feasible iterate.
    Graduating it needs that bchoco07 disagreement resolved: either the completions
    meet the absolute check, or the panel's tolerance is changed on purpose.
    """
    return os.environ.get("DISCOPT_SUBNLP_DAG_REFUTE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _refuted_by_dag_fbbt(
    model: Model,
    int_mask: np.ndarray,
    x: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    max_s: float,
) -> bool:
    """Whether the Rust DAG FBBT proves the box ``(lb, ub)`` empty with the integer
    columns fixed at their values in ``x``, within ``max_s`` seconds.

    ``False`` is no claim: the model has no cacheable repr (a Rust builder, fast-API
    rows, or a constraint that is not a plain :class:`Constraint`), the repr is not in
    the model's column space, or propagation stopped at its time cap with a box. The
    repr is the bound-free one (:func:`~discopt._repr_cache.box_query_model_repr`):
    ``propagate_box`` reads its whole box from the arguments.

    FBBT is an interval proof with no feasibility tolerance, so a fixing whose only
    completions violate a row by up to the final check's tolerance can be refused.
    Such a fixing loses at most a point that tolerance would have admitted; the
    node-FBBT refutation that follows makes the same trade.
    """
    from discopt._lp_dive import _block_sizes, _propagate
    from discopt._repr_cache import box_query_model_repr, repr_in_model_space

    rep = box_query_model_repr(model)
    if rep is None or not repr_in_model_space(model, rep):
        return False
    lo = np.asarray(lb, dtype=np.float64).copy()
    hi = np.asarray(ub, dtype=np.float64).copy()
    lo[int_mask] = x[int_mask]
    hi[int_mask] = x[int_mask]
    ms = max(1, int(1000.0 * max_s))
    return _propagate(rep, _block_sizes(model), lo, hi, ms) is None


def _refuted_by_integer_rows(
    model: Model,
    int_mask: np.ndarray,
    x: np.ndarray,
    feas_tol: float,
    deadline: Optional[float] = None,
) -> bool:
    """Whether the integer values in ``x`` violate an integer-only linear row.

    Refuses only beyond what :func:`subnlp`'s own final
    :func:`_check_constraint_feasibility` could accept on that row at the same
    integer values: that check passes a row whose violation is at most
    ``max(SMALL_ROW_ABS_FLOOR, tol + rtol * scale)`` (its distance cap only lowers
    the second term), with ``rtol = 1e-9`` and ``scale = sum |a_j x_j|``. This uses
    ten times that, so a refused assignment is one that check rejects anyway and
    no point subnlp would have returned is lost.
    """
    for row in _integer_linear_rows(model, int_mask, deadline):
        vals = x[row.idx]
        body = float(row.coef @ vals) + row.const
        if row.sense == "<=":
            viol = body
        elif row.sense == ">=":
            viol = -body
        else:
            viol = abs(body)
        scale = float(np.abs(row.coef) @ np.abs(vals)) + abs(row.const)
        if viol > 10.0 * max(SMALL_ROW_ABS_FLOOR, feas_tol + 1e-9 * scale):
            return True
    return False


def _detect_one_hot_groups(model: Model, binary_mask: np.ndarray, n_vars: int) -> list[list[int]]:
    """Detect disjoint, equal-size one-hot groups (``sum of binaries == 1``).

    Scans the model's ``==`` constraints for the assignment / set-partition
    pattern ``sum_k x[i,k] == 1`` (each *item* i assigned to exactly one *slot*
    k). A row qualifies only when its affine form is ``sum(x_g) - 1`` with unit
    coefficients over an all-binary support; per-slot cardinality/balance rows
    (``sum == c`` with ``c != 1``) are naturally excluded (their constant is
    ``-c``). Overlapping or unequal-size groups are rejected — the swap move pairs
    members by sorted position, which is only well defined for a clean partition
    into equal-size groups.

    Returns the list of groups (each a sorted list of flat binary indices, one
    entry per slot), or ``[]`` when no such structure is present.
    """
    groups = _scan_one_hot_rows(model, binary_mask, n_vars)

    if len(groups) < 2:
        return []
    size = len(groups[0])
    if size < 2 or any(len(g) != size for g in groups):
        return []
    return groups


@attributed("one_hot_swap")
@_stops_at_solve_deadline
def one_hot_swap_search(
    model: Model,
    x_incumbent: np.ndarray,
    *,
    evaluator: Optional[NLPEvaluator] = None,
    integer_tol: float = 1e-5,
    feas_tol: float = 1e-6,
    max_restarts: int = 30,
    max_passes: int = 40,
    time_budget: float = 1.0,
    eval_budget: Optional[int] = None,
    deadline: Optional[float] = None,
    seed: int = 0,
) -> Optional[tuple[np.ndarray, float]]:
    """Assignment-aware *swap* local search for one-hot (set-partition) MIQPs.

    Many combinatorial MIQPs — graph partitioning, QAP, clustering, assignment —
    constrain disjoint binary groups to be one-hot (``sum_k x[i,k] == 1``): each
    item ``i`` occupies exactly one slot ``k``. On such models a single bit flip
    always breaks a one-hot row, so the generic constraint-violation search,
    RINS, and local-branching neighbourhoods make little progress and the solver
    settles for a *sound but poor* incumbent while the dual bound is already tight
    (issue #280). The feasibility-preserving move here is a **swap**: exchange the
    slots of two items. A swap leaves every one-hot row satisfied AND leaves every
    per-slot cardinality/balance row unchanged (each slot's count is preserved),
    so the search stays on the feasible manifold with no sub-solve at all.

    Greedy first-improving swap descent with perturbation restarts (a light
    Kernighan–Lin). Each candidate assignment is scored by the model
    :class:`NLPEvaluator` — the objective is never special-cased, so the move
    works for any objective over the one-hot structure. The best assignment found
    is re-verified integer- and constraint-feasible via :func:`_finalize_candidate`
    (this also catches any *other* constraint a swap might violate) and returned
    only on strict improvement.

    General (gated purely on detected one-hot structure, never on a problem name
    or shape — CLAUDE.md §2) and sound (heuristic-policy regime, CLAUDE.md §5:
    only a re-verified, strictly-improving incumbent is proposed; the dual bound
    and certificate are never touched). Returns ``(x, obj)`` or ``None``.
    """
    # A non-positive ``time_budget`` is the caller saying "there is no budget at
    # all", not "use the default": honour it in both arms. #912 replaced the wall
    # gate with an evaluation count, which would otherwise have quietly turned
    # ``time_budget=0`` into a full-effort search.
    if float(time_budget) <= 0.0:
        return None
    int_mask = _get_integer_mask(model)
    if not np.any(int_mask):
        return None
    lb0, ub0 = _get_variable_bounds(model)
    n_vars = int(int_mask.size)
    binary_mask = int_mask & (lb0 >= -1e-9) & (ub0 <= 1.0 + 1e-9)
    if not np.any(binary_mask):
        return None

    groups = _detect_one_hot_groups(model, binary_mask, n_vars)
    if not groups:
        return None

    if evaluator is None:
        evaluator = cached_evaluator(model)

    x_inc = np.asarray(x_incumbent, dtype=np.float64).copy()
    n_groups = len(groups)
    group_arr = np.asarray(groups, dtype=np.int64)  # (n_groups, group_size)

    # Decode the incumbent's active slot per group (the ~1 member).
    assign0 = np.empty(n_groups, dtype=np.int64)
    for gi in range(n_groups):
        assign0[gi] = int(np.argmax(x_inc[group_arr[gi]]))

    def _reconstruct(assign: np.ndarray) -> np.ndarray:
        x = x_inc.copy()
        x[group_arr.ravel()] = 0.0
        for gi in range(n_groups):
            x[int(group_arr[gi, int(assign[gi])])] = 1.0
        return x

    # #912: this descent is pure objective evaluation (no sub-solve), so its
    # extent is an evaluation count. A wall budget here made the swap sequence —
    # and therefore the incumbent — a function of machine speed. ``deadline`` (the
    # caller's ``time_limit``) remains as the backstop; ``eval_budget=0`` restores
    # the legacy ``time_budget`` wall gate.
    if eval_budget is None:
        from discopt import solver_tuning as _st

        eval_budget = max(1, round(_SWAP_BUDGET_RATIO * _st.current().ils_eval_budget))
    if int(eval_budget) > 0:
        budget = WorkBudget({EVAL: int(eval_budget)}, deadline=deadline, clock=_now)
    else:
        t_end = _now() + max(0.0, float(time_budget))
        if deadline is not None and np.isfinite(deadline):
            t_end = min(t_end, float(deadline))
        budget = WorkBudget(None, deadline=t_end, clock=_now)

    def _obj(assign: np.ndarray) -> float:
        budget.charge(EVAL)
        return float(evaluator.evaluate_objective(_reconstruct(assign)))

    inc_obj = _obj(assign0)  # incumbent's own objective on the reconstructed point

    def _expired() -> bool:
        return budget.exhausted()

    def _descend(assign: np.ndarray) -> tuple[np.ndarray, float]:
        """First-improving swap descent to a local minimum (budget-bounded)."""
        a = assign.copy()
        cur = _obj(a)
        for _ in range(max_passes):
            if _expired():
                break
            improved = False
            for gi in range(n_groups):
                if _expired():
                    break
                for gj in range(gi + 1, n_groups):
                    if a[gi] == a[gj]:
                        continue
                    a[gi], a[gj] = a[gj], a[gi]
                    o = _obj(a)
                    if o < cur - 1e-9:
                        cur = o
                        improved = True  # accept (first improvement)
                    else:
                        a[gi], a[gj] = a[gj], a[gi]  # revert
            if not improved:
                break
        return a, cur

    best_a, best_obj = _descend(assign0)

    rng = np.random.default_rng(seed)
    restarts = 0
    while restarts < max_restarts and not _expired():
        restarts += 1
        a = best_a.copy()
        # Perturb: a few random slot swaps between differing groups.
        for _ in range(int(rng.integers(1, 4))):
            gi, gj = (int(v) for v in rng.integers(0, n_groups, size=2))
            if a[gi] != a[gj]:
                a[gi], a[gj] = a[gj], a[gi]
        a, o = _descend(a)
        if o < best_obj - 1e-9:
            best_obj, best_a = o, a.copy()

    if not np.isfinite(best_obj) or best_obj >= inc_obj - 1e-9:
        return None

    cand = _finalize_candidate(evaluator, _reconstruct(best_a), int_mask, integer_tol, feas_tol)
    if cand is None:
        return None
    _, obj_cand = cand
    if not np.isfinite(obj_cand) or obj_cand >= inc_obj - 1e-9:
        return None
    return cand


def _linear_row_triplets(model: Model, n: int):
    """The model's linear rows as COO triplets: ``(ur, uc, uv, ub_rhs)`` for the
    ``<=`` rows (``>=`` rows negated) and ``(er, ec, ev, eq_rhs)`` for the ``==``
    rows, over the first ``n`` columns, and the number of rows read."""
    from discopt.solvers._root_presolve import _collect_linear_rows

    ur: list[int] = []
    uc: list[int] = []
    uv: list[float] = []
    ub_rhs: list[float] = []
    er: list[int] = []
    ec: list[int] = []
    ev_: list[float] = []
    eq_rhs: list[float] = []
    n_linear = 0
    for row in _collect_linear_rows(model, n):
        n_linear += 1
        cols = list(row.terms.keys())
        vals = [float(v) for v in row.terms.values()]
        rhs = -float(row.const)  # the row is ``sum terms + const <sense> 0``
        if row.sense == "==":
            er += [len(eq_rhs)] * len(cols)
            ec += cols
            ev_ += vals
            eq_rhs.append(rhs)
        elif row.sense == "<=":
            ur += [len(ub_rhs)] * len(cols)
            uc += cols
            uv += vals
            ub_rhs.append(rhs)
        else:  # ">="
            ur += [len(ub_rhs)] * len(cols)
            uc += cols
            uv += [-v for v in vals]
            ub_rhs.append(-rhs)
    return ur, uc, uv, ub_rhs, er, ec, ev_, eq_rhs, n_linear


def _append_elastic_cuts(cuts, slack0: int, ur, uc, uv, ub_rhs) -> int:
    """Append ``cuts = (A, b)`` as ``<=`` rows, each scaled to max |coefficient| 1 and
    given its own slack column (from column ``slack0`` on); the number of cuts."""
    import scipy.sparse as sp

    if cuts is None or cuts[0].shape[0] == 0:
        return 0
    A_cut = sp.csr_matrix(cuts[0])
    b_cut = np.asarray(cuts[1], dtype=np.float64)
    n_cut = int(A_cut.shape[0])
    coo = A_cut.tocoo()
    scale = np.maximum(np.abs(A_cut).max(axis=1).toarray().ravel(), 1e-12)
    base = len(ub_rhs)
    ur += (base + coo.row).tolist()
    uc += coo.col.tolist()
    uv += (coo.data / scale[coo.row]).tolist()
    ur += list(range(base, base + n_cut))
    uc += list(range(slack0, slack0 + n_cut))
    uv += [-1.0] * n_cut
    ub_rhs += [float(v) for v in b_cut / scale]
    return n_cut


def _oa_project_start(
    model: Model,
    xm: np.ndarray,
    ref: np.ndarray,
    int_mask: np.ndarray,
    cuts,
    sos1,
    box: tuple[np.ndarray, np.ndarray],
    engine: str,
    deadline: Optional[float],
) -> Optional[np.ndarray]:
    """The completion start for :func:`oa_rounding`'s MILP point ``xm`` (#2535).

    The MILP prices only the integer columns' distance to ``ref`` and the cut slacks,
    so a continuous column in no priced row is left wherever the MILP engine's
    vertex happens to put it. This LP keeps the integers and the SOS1 members at
    ``xm`` and moves the other columns L1-nearest ``ref``, under the same linear rows
    and elastic cuts (cut slack at :data:`_OA_CUT_PENALTY`). ``None`` when the LP
    returns no point; the caller then starts from ``xm``.

    Measured on routingdelay_bigm, standalone at 30 s: since #2491 moved this MILP
    to ``solve_milp_point`` the engine returns an alternative optimum with the same
    integers and two free columns at 1575.6 and 507 (24.3 and 3.6 at ``ref``); the
    completion from it stopped at its iteration limit (9 s) in every round and no
    point was found in 3 of 3 runs. From this start it is found in round 1 in
    3.8-4.4 s (5 of 5). waters, watersbp and hda stay found (2 of 2 each); the LP
    takes 0.01-0.06 s. Only the start changes: the next round still linearizes at
    ``xm``, because using the projected point there lost watersbp in 3 of 3.
    """
    import scipy.sparse as sp

    from discopt.solvers import milp_simplex

    solve: Callable[..., Any] = milp_simplex.solve_milp
    if engine == "highs":
        from discopt.solvers import milp_highs

        solve = milp_highs.solve_milp_point
    lb, ub = (np.asarray(v, dtype=np.float64) for v in box)
    n = lb.size
    fix = np.asarray(int_mask[:n], dtype=bool).copy()
    for members, _s_lb, _s_ub in sos1 or ():
        fix[np.asarray(members, dtype=np.int64)] = True
    r = np.clip(np.asarray(ref, dtype=np.float64)[:n], lb, ub)
    cont = np.flatnonzero(~fix)
    kc = int(cont.size)
    if kc == 0:
        return None
    ur, uc, uv, ub_rhs, er, ec, ev_, eq_rhs, _ = _linear_row_triplets(model, n)
    for t, j in enumerate(cont):  # e_t >= |x_j - r_j|
        ur += [len(ub_rhs), len(ub_rhs)]
        uc += [int(j), n + t]
        uv += [1.0, -1.0]
        ub_rhs.append(float(r[j]))
        ur += [len(ub_rhs), len(ub_rhs)]
        uc += [int(j), n + t]
        uv += [-1.0, -1.0]
        ub_rhs.append(-float(r[j]))
    n_cut = _append_elastic_cuts(cuts, n + kc, ur, uc, uv, ub_rhs)
    big = 1e19
    bounds = [
        (float(xm[j]), float(xm[j]))
        if fix[j]
        else (None if lb[j] <= -big else float(lb[j]), None if ub[j] >= big else float(ub[j]))
        for j in range(n)
    ] + [(0.0, None)] * (kc + n_cut)
    width = n + kc + n_cut
    A_ub = sp.csr_matrix((uv, (ur, uc)), shape=(len(ub_rhs), width))
    A_eq = sp.csr_matrix((ev_, (er, ec)), shape=(len(eq_rhs), width)) if eq_rhs else None
    left = None if deadline is None else max(1e-3, float(deadline) - _now())
    res = solve(
        np.concatenate([np.zeros(n), np.ones(kc), np.full(n_cut, _OA_CUT_PENALTY)]),
        A_ub,
        np.asarray(ub_rhs, dtype=np.float64),
        A_eq,
        np.asarray(eq_rhs, dtype=np.float64) if eq_rhs else None,
        bounds=bounds,
        integrality=np.zeros(width, dtype=np.int64),
        time_limit=left,
    )
    # Only a solved LP is the projection; a capped iterate is some other point, and
    # the caller then starts from ``xm`` as it did before the projection (#2596).
    if res.status != SolveStatus.OPTIMAL or res.x is None:
        return None
    y = np.asarray(res.x, dtype=np.float64)[:n].copy()
    y[fix] = xm[:n][fix]
    if not np.all(np.isfinite(y)):
        return None
    return y


def _linear_rounding_milp(
    model: Model,
    ref: np.ndarray,
    int_mask: np.ndarray,
    deadline,
    cuts: Optional[tuple[Any, np.ndarray]] = None,
    sos1: Optional[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    box: Optional[tuple[np.ndarray, np.ndarray]] = None,
    engine: str = "rust",
    all_linear_deadline=None,
    n_rows: Optional[int] = None,
):
    """The integer-feasible point of the model's linear rows nearest ``ref`` in the
    integer columns (L1), from a node- and time-capped MILP, or ``None``.

    ``all_linear_deadline``: the MILP's deadline instead of ``deadline`` when every
    one of the model's ``n_rows`` rows is linear, so that the MILP point is the
    heuristic's point and not only its integer guess (#2491).

    Columns ``[x (n), d (one per integer)]``; ``min sum d`` with ``d_t >= |x_j - ref_j|``.
    Every linear row of the model is kept (``_collect_linear_rows``: vector bodies
    fanned out, nonlinear rows dropped), so the point satisfies them all; the
    nonlinear rows are left to the sub-NLP that follows.

    ``cuts`` (``oa_rounding``, #2491): rows ``A x <= b`` added elastically, each with
    its own slack column priced :data:`_OA_CUT_PENALTY` and each scaled to a largest
    coefficient of 1, so a cut from a nonconvex row steers the MILP and can never
    make it infeasible. ``sos1``: ``(columns, lb, ub)`` per SOS1 set, finite bounds,
    modelled with one binary per member (``lb y <= x <= ub y``, ``sum y <= 1``).
    ``box``: column bounds to use instead of the declared ones (a valid tightening,
    such as the implied box). ``engine``: ``"rust"`` (discopt's MILP) or ``"highs"``.
    """
    import scipy.sparse as sp

    from discopt.solvers import milp_simplex

    solve_milp: Callable[..., Any] = milp_simplex.solve_milp
    if engine == "highs":
        from discopt.solvers import milp_highs

        # Only ``res.x`` is read, and the rounded point is verified downstream, so
        # the #1634 presolve-free cross-check that ``solve_milp`` runs to certify a
        # bound is wasted work here, as on the nonconvex pump's projection (#2491).
        # Measured on two captured gastrans582 rounding MILPs: 3.72 s / 29.3 s
        # through ``solve_milp``, 1.47 s / 11.17 s through ``solve_milp_point``.
        solve_milp = milp_highs.solve_milp_point

    lb, ub = (np.asarray(v, dtype=np.float64) for v in _get_variable_bounds(model))
    if box is not None:
        lb, ub = (np.asarray(v, dtype=np.float64) for v in box)
    n = lb.size
    ints = np.flatnonzero(int_mask[:n])
    k = ints.size
    r = np.clip(np.asarray(ref, dtype=np.float64)[:n], lb, ub)
    ur, uc, uv, ub_rhs, er, ec, ev_, eq_rhs, n_linear = _linear_row_triplets(model, n)
    for t, j in enumerate(ints):
        ur += [len(ub_rhs), len(ub_rhs)]
        uc += [int(j), n + t]
        uv += [1.0, -1.0]
        ub_rhs.append(float(r[j]))
        ur += [len(ub_rhs), len(ub_rhs)]
        uc += [int(j), n + t]
        uv += [-1.0, -1.0]
        ub_rhs.append(-float(r[j]))
    n_cut = _append_elastic_cuts(cuts, n + k, ur, uc, uv, ub_rhs)
    y0 = n + k + n_cut
    n_y = 0
    for members, s_lb, s_ub in sos1 or ():
        card = len(ub_rhs)
        ub_rhs.append(1.0)  # sum_q y_q <= 1
        for q, j in enumerate(members):
            yq = y0 + n_y + q
            ur.append(card)
            uc.append(yq)
            uv.append(1.0)
            i_row = len(ub_rhs)  # x_j - ub_q y_q <= 0
            ur += [i_row, i_row]
            uc += [int(j), yq]
            uv += [1.0, -float(s_ub[q])]
            ub_rhs.append(0.0)
            if s_lb[q] < 0.0:
                i_row = len(ub_rhs)  # lb_q y_q - x_j <= 0
                ur += [i_row, i_row]
                uc += [int(j), yq]
                uv += [-1.0, float(s_lb[q])]
                ub_rhs.append(0.0)
        n_y += len(members)
    big = 1e19
    bounds = (
        [
            (None if lb[j] <= -big else float(lb[j]), None if ub[j] >= big else float(ub[j]))
            for j in range(n)
        ]
        + [(0.0, None)] * (k + n_cut)
        + [(0.0, 1.0)] * n_y
    )
    width = n + k + n_cut + n_y
    A_ub = sp.csr_matrix((uv, (ur, uc)), shape=(len(ub_rhs), width))
    A_eq = sp.csr_matrix((ev_, (er, ec)), shape=(len(eq_rhs), width)) if eq_rhs else None
    if all_linear_deadline is not None and n_rows is not None and n_linear == n_rows:
        deadline = all_linear_deadline
    left = None if deadline is None else max(1e-3, float(deadline) - _now())
    res = solve_milp(
        np.concatenate([np.zeros(n), np.ones(k), np.full(n_cut, _OA_CUT_PENALTY), np.zeros(n_y)]),
        A_ub,
        np.asarray(ub_rhs, dtype=np.float64),
        A_eq,
        np.asarray(eq_rhs, dtype=np.float64) if eq_rhs else None,
        bounds=bounds,
        integrality=np.concatenate(
            [
                int_mask[:n].astype(np.int64),
                np.zeros(k + n_cut, np.int64),
                np.ones(n_y, np.int64),
            ]
        ),
        time_limit=left,
        max_nodes=LINEAR_ROUNDING_MAX_NODES,
    )
    if res.x is None:
        return None
    x = np.asarray(res.x, dtype=np.float64)[:n].copy()
    x[ints] = np.round(x[ints])
    return x


#: Node cap of :func:`linear_rounding`'s MILP (#2469). The rounding wants a feasible
#: point of the linear rows, not their optimum; 2000 nodes was enough on 88 of the 99
#: no-point MINLPLib instances whose MILP returned in the entry experiment.
LINEAR_ROUNDING_MAX_NODES = 2000


@attributed("linear_rounding")
def linear_rounding(
    model: Model,
    x_ref: np.ndarray,
    *,
    backend: Optional[Callable] = None,
    evaluator=None,
    deadline: Optional[float] = None,
    stats: Optional[dict] = None,
) -> Optional[tuple[np.ndarray, float]]:
    """Round ``x_ref`` onto the model's linear rows with a MILP, then sub-NLP (#2469).

    Rounding a fractional point integer by integer breaks the integer rows
    (assignments, cardinalities): :func:`subnlp` from the NLP relaxation was refuted
    by those rows before any NLP on most of the no-point MINLPLib instances, where
    SCIP's sub-NLP started from a simplex vertex. This takes the integer point of the
    linear rows nearest ``x_ref`` (:func:`_linear_rounding_milp`, at most 40% of the
    time left), then runs :func:`subnlp` with those integers fixed, first from the
    continuous values of ``x_ref`` and then from the MILP's. Returns ``(x, obj)`` from
    :func:`subnlp` (its own verification), or ``None``.

    The MILP's point satisfies every linear row, so on a model whose nonlinear rows it
    also meets -- every model whose rows are all linear -- it is a feasible point by
    itself. It is checked by the gate :func:`subnlp` applies
    (:func:`_finalize_candidate`) and returned when neither sub-NLP finds a point; a
    sub-NLP point still wins, so the result changes only where none was found before.
    Measured on #2491's watercontamination0202/0303 (all 107k rows linear, nonlinear
    objective): the MILP point verified in 2.2-2.4 s, and the sub-NLP over 107k
    columns found nothing in 30 s. When it is feasible only the sub-NLP from the
    MILP's point runs, to polish the objective.
    """
    st = stats if stats is not None else {}
    int_mask = np.asarray(_get_integer_mask(model), dtype=bool)
    if not int_mask.any():
        st["declined"] = "no integer column"
        return None
    if evaluator is None:
        evaluator = cached_evaluator(model)
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")
    t0 = _now()
    left = None if deadline is None else float(deadline) - t0
    milp_deadline = None if left is None else t0 + 0.4 * max(left, 0.0)
    # On a model whose rows are all linear the MILP point is a feasible point by
    # itself and the sub-NLP only polishes it, so the MILP may use 90% of the time:
    # watercontamination0202's MILP needs 2.3 s, and at 40% of a 4.7 s cap (#2491,
    # after #2490/#2492 moved 1 s of set-up in front of it) it returned nothing.
    full = None if left is None else t0 + 0.9 * max(left, 0.0)
    xm = _linear_rounding_milp(
        model,
        x_ref,
        int_mask,
        milp_deadline,
        all_linear_deadline=full,
        n_rows=int(evaluator.n_constraints),
    )
    st["milp_wall"] = _now() - t0
    if xm is None:
        st["stop"] = "the linear rows' MILP returned no point"
        return None
    milp_point = _finalize_candidate(evaluator, xm, int_mask[: xm.size], 1e-5, 1e-6)
    st["milp_point_feasible"] = milp_point is not None
    ref = np.asarray(x_ref, dtype=np.float64)[: xm.size]
    starts: tuple[tuple[str, np.ndarray], ...] = (
        ("ref_continuous", np.where(int_mask[: xm.size], xm, ref)),
        ("milp", xm),
    )
    if milp_point is not None:
        # The MILP point is feasible: the continuous start from ``x_ref`` exists to
        # repair nonlinear rows it breaks, so only the polish from it is left.
        starts = starts[1:]
    for k, (label, s0) in enumerate(starts):
        budget = None
        if deadline is not None:
            budget = (float(deadline) - _now()) / (len(starts) - k)
            if budget <= 0.0:
                st["stop"] = "time limit"
                return milp_point
        out: dict = {}
        cand = subnlp(
            model,
            s0,
            backend=backend,
            evaluator=evaluator,
            time_budget=budget,
            bound_refutation=budget is not None,
            outcome=out,
        )
        st[f"subnlp_{label}"] = str(out.get("refuted") or out.get("nlp_status") or "")
        if cand is not None:
            st["start"] = label
            return cand
    if milp_point is not None:
        st["start"] = "milp_point"
        return milp_point
    st["stop"] = "no sub-NLP point"
    return None


def _oa_project_start_enabled() -> bool:
    """``DISCOPT_OA_PROJECT_START`` (#2535), read at call time: :func:`oa_rounding`
    starts each completion from :func:`_oa_project_start`. Default ON; ``=0`` starts
    it from the MILP point, as before."""
    return os.environ.get("DISCOPT_OA_PROJECT_START", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


#: Price of one unit of violation of a (row-normalised) OA cut in
#: :func:`oa_rounding`'s MILP, against 1 per unit of integer distance. Measured on
#: routingdelay_bigm: at 10 the cuts barely moved the MILP's assignment (42 of 396
#: binaries off the reference solution's, as with no cuts) and no round completed;
#: at 1e4 it behaves like hard cuts (24-26 off, completed in round 2) without
#: making the MILP infeasible where hard cuts did (beuster round 2, nuclear49).
_OA_CUT_PENALTY = 1e4

#: Rounds of :func:`oa_rounding`: MILP, completion, cuts at the new MILP point.
_OA_ROUNDS = 3


def _nonlinear_rows(evaluator: NLPEvaluator, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Rows whose Jacobian differs between two points of the box (a heuristic test:
    a row taken for linear just gets no cut)."""
    lo = np.where(np.isfinite(lb), lb, np.minimum(ub, 0.0) - 1.0)
    hi = np.where(np.isfinite(ub), ub, np.maximum(lb, 0.0) + 1.0)
    lo = np.clip(lo, -1e3, 1e3)
    hi = np.clip(hi, lo, 1e3)
    pa = lo + 0.3 * (hi - lo)
    pb = lo + 0.7 * (hi - lo)
    with np.errstate(all="ignore"):
        values = getattr(evaluator, "evaluate_jacobian_values", None)
        structure = getattr(evaluator, "jacobian_structure", None)
        if callable(values) and callable(structure):
            rows = np.asarray(structure()[0], dtype=np.int64)
            va = np.asarray(values(pa), dtype=np.float64)
            vb = np.asarray(values(pb), dtype=np.float64)
            differ = ~(np.abs(va - vb) <= 1e-9 * (1.0 + np.abs(va)))
            return np.unique(rows[differ])
        ja = np.asarray(evaluator.evaluate_jacobian(pa), dtype=np.float64)
        jb = np.asarray(evaluator.evaluate_jacobian(pb), dtype=np.float64)
    return np.flatnonzero(np.any(~(np.abs(ja - jb) <= 1e-9 * (1.0 + np.abs(ja))), axis=1))


def _oa_cuts(
    evaluator: NLPEvaluator, x: np.ndarray, rows: np.ndarray, cl: np.ndarray, cu: np.ndarray
) -> tuple[Any, np.ndarray]:
    """First-order linearizations of ``rows`` at ``x`` as ``A x <= b``: one row per
    finite side, ``g(x) + J(x)(z - x) <= cu`` and ``>= cl``. Rows with a non-finite
    value or gradient at ``x`` get none."""
    import scipy.sparse as sp

    n = x.size
    with np.errstate(all="ignore"):
        g = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)
        values = getattr(evaluator, "evaluate_jacobian_values", None)
        structure = getattr(evaluator, "jacobian_structure", None)
        if callable(values) and callable(structure):
            jr, jc = (np.asarray(a, dtype=np.int64) for a in structure())
            J = sp.csr_matrix(
                (np.asarray(values(x), dtype=np.float64), (jr, jc)), shape=(g.size, n)
            )
        else:
            J = sp.csr_matrix(np.asarray(evaluator.evaluate_jacobian(x), dtype=np.float64))
    J = J[rows]
    gr = g[rows]
    ok = np.isfinite(gr) & np.asarray(
        [np.all(np.isfinite(J.data[J.indptr[i] : J.indptr[i + 1]])) for i in range(len(rows))],
        dtype=bool,
    )
    const = gr - J @ x  # row i: const_i + J_i z
    blocks = []
    rhs: list[np.ndarray] = []
    up = ok & np.isfinite(cu[rows]) & (cu[rows] < 1e19)
    if up.any():
        blocks.append(J[up])
        rhs.append(cu[rows][up] - const[up])
    dn = ok & np.isfinite(cl[rows]) & (cl[rows] > -1e19)
    if dn.any():
        blocks.append(-J[dn])
        rhs.append(-(cl[rows][dn] - const[dn]))
    if not blocks:
        return sp.csr_matrix((0, n)), np.zeros(0)
    return sp.vstack(blocks).tocsr(), np.concatenate(rhs)


def _sos1_sets(
    model: Model, lb: np.ndarray, ub: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``(columns, lb, ub)`` of every SOS1 set whose members all have finite bounds
    in ``lb``/``ub`` (a set with an unbounded member is left out)."""
    from discopt.modeling.core import _SOSConstraint
    from discopt.validation.feasibility import _column_indices

    out = []
    for c in model._constraints:
        if not isinstance(c, _SOSConstraint) or int(c.sos_type) != 1:
            continue
        cols = np.concatenate([_column_indices(v, model) for v in c.variables])
        if cols.size == 0:
            continue
        lo, hi = lb[cols], ub[cols]
        if np.all(np.isfinite(lo) & np.isfinite(hi) & (np.abs(lo) < 1e19) & (hi < 1e19)):
            out.append((cols, lo.copy(), hi.copy()))
    return out


def _oa_milp_engine() -> str:
    """:func:`oa_rounding`'s MILP engine under ``DISCOPT_LP_ENGINE``: HiGHS for
    ``auto``/``highs`` when ``highspy`` imports, else discopt's own.

    Measured (``oa_rounding`` alone, 30 s): with discopt's node-capped MILP, 2000
    nodes left an assignment that did not complete on watersbp and waters and took
    10-18 s on hda; with HiGHS, waters (0.34 s, round 0), hda (2.4 s, round 0),
    routingdelay_bigm (7.5 s, round 1) and watersbp (18.9 s, round 2) found points.
    """
    import os

    from discopt._optional_highs import highs_available

    choice = os.environ.get("DISCOPT_LP_ENGINE", "auto").strip().lower()
    if choice != "rust" and highs_available():
        return "highs"
    return "rust"


@attributed("oa_rounding")
def oa_rounding(
    model: Model,
    x_ref: np.ndarray,
    *,
    backend: Optional[Callable] = None,
    evaluator=None,
    deadline: Optional[float] = None,
    stats: Optional[dict] = None,
) -> Optional[tuple[np.ndarray, float]]:
    """:func:`linear_rounding` with the nonlinear rows linearized into its MILP (#2491).

    Round 0 adds the first-order linearizations of every nonlinear row at ``x_ref``,
    each later round those at the previous round's MILP point (the outer-approximation
    rounding of a feasibility pump), and every round's integer point is completed by
    :func:`subnlp`. The cuts are elastic (:data:`_OA_CUT_PENALTY`): on a nonconvex row
    a linearization is not valid, so it only steers the assignment. The declared SOS1
    sets are part of the MILP (one binary per member, bounds from the implied box), so
    its point satisfies them. The completion NLP uses the exact Hessian: on
    routingdelay_bigm the completion of the same assignment found a point with it and
    hit the iteration limit with a limited-memory one.

    Measured (entry probe, 30 s per instance, outside a solve): routingdelay_bigm
    found in round 1 (the plain MILP's assignment, 44 binaries off the reference
    solution's, never completed; round 1's, 24 off, did), watersbp in round 0 (the SOS
    sets in the MILP), and hda (a corpus instance the heuristics-first phase misses) in
    round 0. Nothing on beuster, nuclear49, waters, bchoco06 or gastrans582_cool12.
    """
    st = stats if stats is not None else {}
    int_mask = np.asarray(_get_integer_mask(model), dtype=bool)
    if evaluator is None:
        evaluator = cached_evaluator(model)
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    lb, ub = (np.asarray(v, dtype=np.float64) for v in _get_variable_bounds(model))
    n = lb.size
    rows = _nonlinear_rows(evaluator, lb, ub) if evaluator.n_constraints > 0 else np.zeros(0, int)
    # The implied box (FBBT, a valid tightening): every column's bounds in the MILP,
    # and the SOS members' big-M. On watersbp the SOS members are declared [0, inf)
    # and implied [0, 1].
    implied = (
        _implied_box(evaluator) if deadline is None else _implied_box(evaluator, deadline=deadline)
    )
    if implied[4]:
        st["stop"] = "the implied box is empty"
        return None
    # Only the infinite declared bounds are replaced: intersecting every bound with the
    # implied box made the MILP slower (hda: 4.4 s -> 18 s for round 0).
    t_lb = np.asarray(implied[2], dtype=np.float64)
    t_ub = np.asarray(implied[3], dtype=np.float64)
    box_lb = np.where((lb > -1e19) | ~np.isfinite(t_lb) | (t_lb <= -1e19), lb, t_lb)
    box_ub = np.where((ub < 1e19) | ~np.isfinite(t_ub) | (t_ub >= 1e19), ub, t_ub)
    if np.any(box_lb > box_ub):
        box_lb, box_ub = lb, ub
    sos1 = _sos1_sets(model, box_lb, box_ub)
    engine = _oa_milp_engine()
    st["milp_engine"] = engine
    if not int_mask.any() and not sos1:
        st["declined"] = "no integer column and no bounded SOS1 set"
        return None
    if rows.size == 0 and not sos1:
        st["declined"] = "no nonlinear row and no SOS1 set: linear_rounding's MILP is exact"
        return None
    st["nonlinear_rows"] = int(rows.size)
    st["sos1_sets"] = len(sos1)
    cl, cu = _infer_constraint_bounds(evaluator)
    cl = np.asarray(cl, dtype=np.float64)
    cu = np.asarray(cu, dtype=np.float64)
    import scipy.sparse as sp

    A = sp.csr_matrix((0, n))
    b = np.zeros(0)
    at = np.clip(np.asarray(x_ref, dtype=np.float64)[:n], lb, ub)
    ref = at
    best_feasible = None
    for k in range(_OA_ROUNDS):
        if rows.size:
            A_k, b_k = _oa_cuts(evaluator, at, rows, cl, cu)
            A = sp.vstack([A, A_k]).tocsr()
            b = np.concatenate([b, b_k])
        left = None if deadline is None else float(deadline) - _now()
        if left is not None and left <= 0.0:
            st["stop"] = "time limit"
            break
        rounds_left = _OA_ROUNDS - k
        milp_deadline = None if left is None else _now() + 0.4 * left
        t_m = _now()
        xm = _linear_rounding_milp(
            model,
            ref,
            int_mask,
            milp_deadline,
            cuts=(A, b),
            sos1=sos1,
            box=(box_lb, box_ub),
            engine=engine,
        )
        st[f"milp_{k}_wall"] = round(_now() - t_m, 3)
        if xm is None:
            st["stop"] = f"round {k}: the MILP returned no point"
            break
        point = _finalize_candidate(evaluator, xm, int_mask[: xm.size], 1e-5, 1e-6)
        if point is not None and best_feasible is None:
            best_feasible = point
        budget = None
        if deadline is not None:
            budget = (float(deadline) - _now()) / rounds_left
            if budget <= 0.0:
                st["stop"] = "time limit"
                break
        s0 = xm
        if _oa_project_start_enabled():
            t_p = _now()
            proj = _oa_project_start(
                model,
                xm,
                ref,
                int_mask,
                (A, b),
                sos1,
                (box_lb, box_ub),
                engine,
                # The caller's deadline, not a local budget (#912, #1153): one LP,
                # measured at 0.01-0.06 s on routingdelay_bigm, waters, watersbp, hda.
                deadline,
            )
            st[f"project_{k}_wall"] = round(_now() - t_p, 3)
            if proj is not None:
                s0 = proj
        out: dict = {}
        cand = subnlp(
            model,
            s0,
            backend=backend,
            evaluator=evaluator,
            nlp_options={"hessian_approximation": "exact"},
            time_budget=budget,
            bound_refutation=budget is not None,
            outcome=out,
        )
        st[f"subnlp_{k}"] = str(out.get("refuted") or out.get("nlp_status") or "")
        if cand is not None:
            st["round"] = k
            return cand
        at = xm
    if best_feasible is not None:
        st["round"] = "milp_point"
        return best_feasible
    st.setdefault("stop", "no sub-NLP point")
    return None
