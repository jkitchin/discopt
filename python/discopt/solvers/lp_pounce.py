"""POUNCE LP solver: solve a linear program through the pure-Rust IPM.

Mirrors :func:`discopt.solvers.lp_simplex.solve_lp` in signature and return
type so the two are drop-in interchangeable at call sites (OBBT, McCormick-LP,
OA/GDP masters). POUNCE is an interior-point method, so for a degenerate or
dual-degenerate LP it returns a point on the analytic center of the optimal
face rather than a simplex vertex: the *objective* matches the simplex optimum,
but the primal/dual point may differ. There is no simplex basis, so
``LPResult.basis`` is always ``None`` and warm-starting is not supported (an
IPM does not warm-start from a basis; see the POUNCE-only roadmap, P0.1).

An LP has a zero objective Hessian and a constant Jacobian; the callbacks
below expose exactly that to POUNCE.
"""

from __future__ import annotations

import contextlib as _contextlib
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, List, NamedTuple, Optional, Tuple, Union, cast

if TYPE_CHECKING:
    from collections.abc import Iterator

import numpy as np
import scipy.sparse as sp

from discopt import _timing
from discopt._one_thread import factor_options
from discopt.solvers import (
    InfeasibilityCertificate,
    LPResult,
    SolveStatus,
    pounce_option_defaults,
)
from discopt.solvers._dense_rows import tree_options

logger = logging.getLogger(__name__)

try:
    import pounce as _pounce  # noqa: F401

    POUNCE_AVAILABLE = True
except ImportError:
    POUNCE_AVAILABLE = False

# POUNCE/Ipopt treats |bound| beyond this as infinite. discopt's modeling layer
# also emits ~1e20 for unbounded variables, so anything past the "very large"
# threshold is mapped to a single sentinel infinity here.
_INF = 1e20

# |bound| at or beyond which a declared finite bound is handed to POUNCE as the
# infinity sentinel instead of as itself.
#
# ``_POUNCE_BOUND_INF`` is POUNCE's OWN threshold: Ipopt's ``nlp_lower_bound_inf``
# / ``nlp_upper_bound_inf`` default to ∓1e19, and a bound at or beyond that is
# what the engine itself calls infinite. Measured (#1319): on
# ``min (w-0.5)² + y`` over ``y ∈ [-L, 0]`` POUNCE returns the exact analytic
# optimum ``-L`` for every L up to 9.9e18 and flips to UNBOUNDED at exactly 1e19.
#
# ``_LEGACY_BOUND_THRESHOLD`` is the pre-#1319 value, four orders of magnitude
# more conservative than the engine requires. Every false status in #1319 lives in
# the [1e15, 1e19) window it needlessly discarded: because the bound never reached
# POUNCE, the box it solved was strictly LARGER than the declared one, so a
# bounded QP came back ``unbounded`` and a feasible LP came back ``infeasible``.
# This also falsifies the premise recorded at #850 Obs 1 — that the barrier
# "cannot condition so huge a finite bound" — for the whole [1e15, 1e19) range;
# the relaxation was never a conditioning requirement there, it was a guess.
#
# Honoring the declared box is the sound direction (a bound is a constraint;
# discarding it enlarges the feasible set), but it is bound-CHANGING under
# CLAUDE.md §5 — every node relaxation over a variable in this window now solves a
# tighter box — so it ships behind this flag with the legacy path intact.
_POUNCE_BOUND_INF = 1e19
_LEGACY_BOUND_THRESHOLD = 1e15


#: Per-thread override of :func:`finite_bound_threshold`, set only by
#: :func:`declared_box_honored`. Thread-local because the solve orchestrator may
#: run engine calls from more than one thread, and a module-global would leak one
#: thread's retry into another thread's ordinary solve.
_BOX_OVERRIDE = threading.local()


@_contextlib.contextmanager
def declared_box_honored() -> "Iterator[None]":
    """Honor the declared box up to POUNCE's own 1e19 infinity inside this block.

    The retry half of #1319. The legacy 1e15 threshold discards declared bounds
    the engine could in fact have handled, which is what made a feasible LP look
    infeasible and a bounded QP look unbounded. Those now end in an honest
    ``error`` rather than a false certificate — and an ``error`` is exactly the
    state in which re-solving over the box the caller actually declared can only
    help: there is no answer to lose.

    Scoped rather than a default flip: entering this block changes what a solve
    that has ALREADY failed does, and nothing about a solve that succeeded. That
    is why it needs no §5 graduation, unlike the process-wide flag retired in #1358,
    which moves the box for every solve in the window.
    """
    prev = getattr(_BOX_OVERRIDE, "value", None)
    _BOX_OVERRIDE.value = _POUNCE_BOUND_INF
    try:
        yield
    finally:
        _BOX_OVERRIDE.value = prev


def finite_bound_threshold() -> float:
    """``|bound|`` at or beyond which POUNCE is handed its infinity sentinel.

    The legacy 1e15 (#1319), except inside a :func:`declared_box_honored` block,
    where the declared box is honored up to POUNCE's own 1e19 infinity.

    **``DISCOPT_POUNCE_DECLARED_BOX`` was retired in #1358.** It moved this
    threshold for *every* solve, and its §5 panel
    (``scripts/pounce_declared_box_panel.py``, in-repo MINLPLib corpus, arms
    interleaved) came back cert-clean but **net-positive INCONCLUSIVE**::

        GATE 1 CERT-CLEAN : PASS
        GATE 2 NET-POSITIVE: INCONCLUSIVE
        affected by the flag : 2 of 66  (st_miqp3, st_miqp4, both at exactly 1e15)
        newly certified by ON: 0
        DEcertified by ON    : 0

    Inconclusive **by construction**: only 2 of 66 instances declare a bound in
    ``[1e15, 1e19)`` -- the rest are small-bounded or default-boxed at 1e20, above
    POUNCE's own infinity. Re-running cannot change that; it needs a corpus nobody
    has proposed acquiring. And #1327's retry removed anything that depended on the
    vote: the route re-solves over the declared box at the two entry points where a
    POUNCE answer was about to be abandoned, so all three of #1319's repros return
    the correct certified optimum with no flag set. Under §5's retirement rule a
    flag whose panel cannot terminate is deleted rather than held OFF forever.

    What is kept is the **scoped** override, which moves the threshold for one
    call rather than for the process -- that is the mechanism #1327's retry uses,
    and it is why the retry needs no §5 graduation.

    Correctness never depended on the flag either way: the #1319 cross-checks
    (Phase-1 row activity, the QP code-2 check, the #850 unbounded guard) hold on
    BOTH thresholds, so the box decides whether the right answer is *recovered*,
    never whether a wrong one can be certified.
    """
    override = getattr(_BOX_OVERRIDE, "value", None)
    if override is not None:
        return float(override)
    return _LEGACY_BOUND_THRESHOLD


# Above this total constraint violation, the elastic Phase-1 LP certifies the
# original LP infeasible (roadmap P0.2).
_FEAS_TOL = 1e-6
# Phase-1 slack below this fraction of the row activity |A|·|x| is roundoff, not a
# violation (#1319). The Phase-1 LP is itself solved by the IPM, so each row's
# residual is bounded by the floating-point resolution of evaluating that row --
# O(eps·|A||x|), NOT O(eps·|rhs|). On a box whose bounds reach ~1e15 the two differ
# by twenty orders of magnitude, and the rhs-only threshold read pure cancellation
# noise as a Farkas certificate: on the #1319 repro (x1 - x2 == 1 with x ~ 1.6e15)
# Phase-1 reported a total slack of 0.207 against a threshold of 4e-6 and certified
# a false `infeasible` on a problem whose optimum is 5.4e15.
#
# Measured (scratch sweep, 24 systems spanning L = 1e3..1e17, feasible thin-sliver
# and wide boxes vs. genuinely infeasible conflicts with gaps of L and 1e-3·L):
# slack/activity ratios were <= 4.6e-11 on every FEASIBLE system (<= 6.6e-17 for
# every L >= 1e9) and >= 1.9 on every INFEASIBLE one -- a separation of ~4e10.
# 1e-12 sits ~4500x above machine epsilon (so genuine cancellation noise clears it)
# and ~1e12 below the smallest measured genuine violation.
#
# Applied PER ROW, never to a sum over rows. That sweep only ever varied ONE
# magnitude at a time, so it could not see the failure the round-4 review of #1319
# found: summed, a single large but perfectly satisfiable row raises the floor for
# every other row, and an O(1) contradiction sitting beside a row of activity 1e12
# was read as feasible -- after which the ray certifier called an INFEASIBLE
# problem ``unbounded``. A row's residual can only be excused by its own
# arithmetic. See :func:`_phase1_verdict`.
_ROW_ACTIVITY_REL_TOL = 1e-12
# Tiny floating-point bound inversions (lb just above ub, e.g. ~1e-11 out of
# relaxation/bound-tightening) are snapped to a single fixed value before they
# reach POUNCE. POUNCE's IPM strictly validates bounds and rejects ``lb > ub``
# as Invalid_Problem_Definition; presolve-based solvers (HiGHS) silently snap
# them. Inversions beyond this tolerance are left intact so they surface as
# genuine infeasibility rather than being masked.
_BOUND_SNAP_TOL = 1e-7
# The POUNCE option baseline (constr_viol_tol, bound_relax_factor) lives in
# :func:`discopt.solvers.pounce_option_defaults` — one source of truth shared
# by every entry point that hands options to POUNCE. See the measurements and
# the per-build analysis there (issue #940).


# A recession direction must lower the objective by at least this much, relative
# to the cost vector's magnitude, before ``UNBOUNDED`` is certified. The ray LP's
# directions are normalized to the unit box, so a genuine ray registers as an
# O(|c|) drop while interior-point noise registers near zero. Erring toward NOT
# certifying is the safe direction: the caller then degrades to the exact simplex.
_RAY_COST_TOL = 1e-7

# An entry of the ray LP's direction this small, relative to the direction's
# max-norm, is indistinguishable from zero for the solve that produced it: the ray
# LP runs at ``constr_viol_tol = 1e-8`` (``pounce_option_defaults``), so a column
# the recession cone pins to 0 comes back at ~1e-8 rather than at 0. Measured on
# the ray LPs of the #940 QP family: 5.0e-9 on a free column, and a 1.0e-8
# excursion *outside* the direction box on a half-open one (Ipopt's default
# ``bound_relax_factor``; ``pounce_incumbent_options`` deliberately does not reach
# this call site). A decade of headroom over that 1e-8; genuine ray components in
# the same population sit at 5e-1 of the max-norm, five orders above the floor.
_RAY_DIRT_TOL = 1e-7


def _certify_unbounded_ray(
    c: np.ndarray,
    A: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    opts: dict,
    Q: Optional[np.ndarray] = None,
) -> bool:
    """Whether a genuine improving recession direction exists — an *earned*
    ``UNBOUNDED``, rather than one inferred from a numerical-failure code.

    POUNCE reaches ``UNBOUNDED`` through :data:`_LP_STATUS_MAP` from Ipopt codes
    3 and 4 (``Search_Direction_Becomes_Too_Small`` / ``Diverging_Iterates``).
    Those codes are *ambiguous*: they report that the interior-point iteration
    stalled or blew up, not that the problem has a ray. POUNCE never claims
    unboundedness — that inference was discopt's, and it is unsound. Measured
    (issue #940): on random LPs of data magnitude ~1e7 over an ordinary
    ``[0, 1e8]`` box, ~4 in 10 instances whose true status is ``optimal`` exit
    this way, and 42 of 90 do so on a box carrying one infinite bound, where the
    objective is ``min c'x`` with ``c >= 0, x >= 0`` and therefore cannot decrease
    along any ray by construction. Those bounds sit far below the
    ``[1e15, 1e20)`` window of the #850 Obs 1 deferral, so
    ``solver._solve_lp_matrix`` certified the verdict: ``model.solve()`` returned
    ``status='unbounded'`` for an LP whose exact optimum is 5.1e7.

    Rather than drop the verdict (which would cost the Benders dual seam its
    feasibility-cut signal, where an unbounded dual is the normal case), settle it
    with the recession cone: a **feasible** LP is unbounded **iff** its recession
    cone contains a direction of strictly negative cost. That cone is described by
    the same data:

        min  c'd   s.t.   (A d)_i <= 0 where cu_i is finite,
                          (A d)_i >= 0 where cl_i is finite,
                          d_j >= 0 where lb_j is finite,
                          d_j <= 0 where ub_j is finite,
                          -1 <= d <= 1                        (normalization)

    which is itself always feasible (``d = 0``) and bounded, so it is a far easier
    solve than the one that just failed. A strictly negative optimum exhibits the
    ray and ``x + t·d`` stays feasible for every ``t >= 0``, certifying
    unboundedness; anything else means the exit was numerical and the caller
    should degrade to the exact simplex.

    On the feasibility hypothesis of that "iff": ``solve_lp``'s elastic Phase-1
    establishes it on the paths where Phase-1 actually runs — ``m > 0`` and the
    Phase-1 solve itself returning slacks. It is *not* established when there are
    no constraint rows at all, or when that solve fails and returns ``None``
    (``qp_pounce.solve_qp`` has the identical structure). That gap costs nothing,
    because this test is one-directional: it can only ever WITHDRAW an ``UNBOUNDED``
    verdict, never add one. An infeasible LP that happens to own a recession ray
    keeps whatever verdict it already had, so an unestablished premise costs a
    certificate, never soundness.

    ``Q`` extends this to a convex QP: along ``d`` the objective is
    ``½t²·d'Qd + t·(c'd + x'Qd)``, so it can only fall without bound when
    ``d'Qd = 0``, which for positive-semidefinite ``Q`` is equivalent to
    ``Qd = 0`` — added here as equality rows.

    Returns ``False`` whenever the ray LP does not itself reach a clean optimum,
    so an undecidable case never becomes a certificate (CLAUDE.md §1).
    """
    n = len(c)
    finite_lo = lb > -_INF
    finite_hi = ub < _INF
    # Directions live in the unit box, tightened to a half-line (or to {0}) by
    # whichever variable bounds are finite.
    d_lo = np.where(finite_lo, 0.0, -1.0)
    d_hi = np.where(finite_hi, 0.0, 1.0)
    if not np.any(d_lo < 0.0) and not np.any(d_hi > 0.0):
        return False  # compact box: the only recession direction is d = 0

    rows: list = [sp.csr_matrix(A, dtype=np.float64)]
    row_lo = [np.where(cl > -_INF, 0.0, -_INF)]
    row_hi = [np.where(cu < _INF, 0.0, _INF)]
    if Q is not None:
        rows.append(sp.csr_matrix(_to_dense(Q).reshape(n, n)))
        row_lo.append(np.zeros(n))
        row_hi.append(np.zeros(n))
    A_ray = sp.vstack(rows, format="csr", dtype=np.float64)
    cl_ray = np.concatenate(row_lo)
    cu_ray = np.concatenate(row_hi)

    res = _solve_core(
        np.asarray(c, dtype=np.float64),
        A_ray,
        cl_ray,
        cu_ray,
        d_lo,
        d_hi,
        np.zeros(n),
        opts,
    )
    threshold = -_RAY_COST_TOL * max(1.0, float(np.max(np.abs(c))) if n else 1.0)
    if (
        res.status == SolveStatus.OPTIMAL
        and res.objective is not None
        and res.objective < threshold
        and res.x is not None
    ):
        d = np.asarray(res.x, dtype=np.float64)[:n]
        if _ray_verified_exactly(d, c, A_ray, cl_ray, cu_ray, d_lo, d_hi):
            return True
    # #1618 A-09: the interior-point ray LP returns an *interior* optimum of the
    # cone LP -- every column strictly inside its box, ~1e-8 off the faces -- whose
    # support is the whole cone, and the exact step can then reject it although a
    # ray exists (the 10-column gasoline-blending LP: ray-LP optimum -136.7, ``d``
    # refused). A vertex of the same LP has a minimal support. HiGHS (simplex with
    # crossover) proposes one, and the identical exact check decides it, so this
    # second candidate can only supply a proof, never loosen one.
    return _ray_verified_exactly_highs(c, A_ray, cl_ray, cu_ray, d_lo, d_hi)


def _ray_verified_exactly(d, c, A_ray, cl_ray, cu_ray, d_lo, d_hi) -> bool:
    """Decide the ray LP's ``d`` exactly (#1286).

    The ray LP meets its rows only to the interior-point tolerance, so a row whose
    one coupling to ``d`` is 1e-12 is invisible to it: ``x1 + x2 = 0``,
    ``x1 + x2 + 1e-12 x3 = 0``, ``max x3`` was certified unbounded (optimum 0).
    The recession system is put in standard form with one slack per row,
    ``A d - s = 0``, with ``s`` pinned, half-open or free by the row's finite sides.
    :func:`~discopt.solvers.lp_milp_highs.primal_ray_verified` then accepts only
    if an exact ray exists on ``d``'s support.

    ``d`` itself is an interior-point iterate, so it is put back inside the cone's
    own box first — see :data:`_RAY_DIRT_TOL`. Both cleanings only choose which
    candidate is proposed: ``primal_ray_verified`` decides whatever vector it is
    handed in exact rationals, so neither can make the verdict looser than the
    arithmetic, and a cleaning that overshoots costs a certificate, never
    soundness. Without them a column the cone pins to 0 keeps a ~1e-8 nonzero and
    is refused for round-off: the convex QP ``min ½x0² - x1`` on ``x >= 0`` (ray
    ``(0, 1)``, ``Qd = 0``) came back ``d = (-1.0e-8, 1.0)`` and lost its
    ``UNBOUNDED`` verdict to ``ERROR``.
    """
    from discopt.solvers.lp_milp_highs import RAY_REL, primal_ray_verified

    m = A_ray.shape[0]
    # Restore the declared direction box (Ipopt relaxes every bound by
    # ``bound_relax_factor``), then drop what is left below the solve's own
    # tolerance.
    d = np.clip(np.asarray(d, dtype=np.float64), d_lo, d_hi)
    d_scale = float(np.max(np.abs(d))) if d.size else 0.0
    if d_scale > 0.0:
        d = np.where(np.abs(d) <= _RAY_DIRT_TOL * d_scale, 0.0, d)
    s = np.asarray(A_ray @ d, dtype=np.float64) if m else np.zeros(0)
    # A row the ray LP holds at 0 comes back with interior-point round-off of either
    # sign; left in place, a +1e-9 on a ``<= 0`` row fails the sign screen before the
    # exact step runs. Zeroing it drops the slack from the support, so the exact
    # step then demands ``(A d')_i = 0`` exactly — stricter, never looser.
    if m:
        s = np.where(np.abs(s) <= RAY_REL * (_abs_matrix(A_ray) @ np.abs(d)), 0.0, s)
    sf = _ray_std_form(c, A_ray, cl_ray, cu_ray, d_lo, d_hi)
    return primal_ray_verified(np.concatenate([d, s]), sf)


def _ray_std_form(c, A_ray, cl_ray, cu_ray, d_lo, d_hi):
    """The recession system ``A d - s = 0`` in standard form, one slack per row,
    each column and slack open exactly on the sides the cone leaves open."""
    import scipy.sparse as sp

    from discopt.solvers.lp_milp_highs import INF, StdForm

    n = len(c)
    m = A_ray.shape[0]
    xl = np.where(d_lo < 0.0, -INF, 0.0)
    xu = np.where(d_hi > 0.0, INF, 0.0)
    s_lo = np.where(cl_ray > -_INF, 0.0, -INF)
    s_hi = np.where(cu_ray < _INF, 0.0, INF)
    A_ray_csc = sp.csc_matrix(A_ray) if sp.issparse(A_ray) else sp.csc_matrix(A_ray.reshape(m, n))
    A_std = sp.hstack([A_ray_csc, -sp.identity(m, format="csc")])
    return StdForm.from_arrays(
        np.concatenate([np.asarray(c, dtype=np.float64), np.zeros(m)]),
        A_std,
        np.zeros(m),
        np.concatenate([xl, s_lo]),
        np.concatenate([xu, s_hi]),
    )


def _ray_verified_exactly_highs(c, A_ray, cl_ray, cu_ray, d_lo, d_hi) -> bool:
    """A HiGHS vertex of the ray LP, decided by the same exact check (#1618 A-09).

    :func:`~discopt.solvers.lp_milp_highs.recession_ray` solves ``min c'd`` over the
    standard form's cone with the unit box; its candidate (structural columns and
    slacks together) goes to ``primal_ray_verified`` unchanged. ``False`` when HiGHS
    finds no negative-cost vertex or the exact step refuses it.
    """
    from discopt.solvers.lp_milp_highs import primal_ray_verified, recession_ray

    sf = _ray_std_form(c, A_ray, cl_ray, cu_ray, d_lo, d_hi)
    d = recession_ray(sf, time_limit=None)
    if d is None:
        return False
    return primal_ray_verified(d, sf)


def _settle_ambiguous_unbounded(
    result: LPResult,
    c: np.ndarray,
    A: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    opts: dict,
) -> LPResult:
    """Keep ``UNBOUNDED`` only when :func:`_certify_unbounded_ray` exhibits a ray.

    Reporting ``ERROR`` otherwise is the honest outcome: the engine could not
    decide, the caller degrades to the exact simplex, and no false certificate is
    produced (#940).
    """
    if result.status != SolveStatus.UNBOUNDED:
        return result
    if _certify_unbounded_ray(c, A, cl, cu, lb, ub, opts):
        return result
    logger.debug(
        "POUNCE exited with an ambiguous Ipopt code 3/4 and no improving recession "
        "direction exists, so the problem is not unbounded; reporting ERROR so the "
        "caller degrades to the exact simplex rather than certifying a false "
        "'unbounded' (#940)."
    )
    return LPResult(
        status=SolveStatus.ERROR,
        iterations=result.iterations,
        wall_time=result.wall_time,
        solve_report=result.solve_report,
    )


def _snap_inverted_bounds(lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Snap tiny ``lb > ub`` inversions to their midpoint (in place-safe)."""
    inverted = lb > ub
    if np.any(inverted):
        tiny = inverted & ((lb - ub) <= _BOUND_SNAP_TOL * (1.0 + np.abs(ub)))
        if np.any(tiny):
            lb = lb.copy()
            ub = ub.copy()
            mid = 0.5 * (lb[tiny] + ub[tiny])
            lb[tiny] = mid
            ub[tiny] = mid
    return lb, ub


class PounceKKTError(RuntimeError):
    """A KKT-point solve (``solve_lp_kkt`` / ``solve_qp_kkt``) failed to
    converge, so the returned point is not stationary. Raised instead of
    returning silently-wrong sensitivities to a differentiable layer."""


# Ipopt return codes (POUNCE is shape-compatible). Diverging iterates (4) and a
# too-small search direction (3) on an LP signal unboundedness.
#
# This table is the RAW reading of the code, not a verdict. #1309 falsified the
# claim this comment used to make -- that "for a convex LP local infeasibility
# is global, so code 2 is a sound INFEASIBLE": the barrier method raises code 2
# from numerical failure on badly-conditioned huge-magnitude-bound problems with
# no infeasibility behind it (reproduced with declared bounds in [5e15, 2e18] on
# an otherwise trivially feasible one-row LP). Every INFEASIBLE, 3 and 4 here is
# cross-checked before it reaches a caller: INFEASIBLE against the elastic
# Phase-1 LP in ``_solve_core``, and 3/4 against Phase-1 and then an exhibited
# recession ray (#940). See the note there.
_LP_STATUS_MAP = {
    0: SolveStatus.OPTIMAL,  # Solve_Succeeded
    1: SolveStatus.OPTIMAL,  # Solved_To_Acceptable_Level
    2: SolveStatus.INFEASIBLE,  # Infeasible_Problem_Detected (raw label; cross-checked)
    3: SolveStatus.UNBOUNDED,  # Search_Direction_Becomes_Too_Small
    4: SolveStatus.UNBOUNDED,  # Diverging_Iterates
    -1: SolveStatus.ITERATION_LIMIT,  # Maximum_Iterations_Exceeded
    -4: SolveStatus.TIME_LIMIT,  # Maximum_CpuTime_Exceeded
    -5: SolveStatus.TIME_LIMIT,  # Maximum_WallTime_Exceeded
}


class _LPCallbacks:
    """cyipopt/POUNCE callback object for ``min c^T x`` with linear rows.

    ``A`` is the stacked constraint matrix (inequalities then equalities, CSR
    from :func:`_stack_constraints`); its values and structure are constant in
    ``x``. The Hessian of the Lagrangian is identically zero.
    """

    def __init__(self, c: np.ndarray, A: Union[np.ndarray, sp.spmatrix]) -> None:
        self._c = c
        self._A = A
        self._m, self._n = A.shape
        # Constant Jacobian: only its exact structural nonzeros, row-major. The
        # dense ``m x n`` structure this used to declare made POUNCE factor a dense
        # KKT system (the qp_pounce._QPCallbacks note has the measurement).
        self._jac_rows, self._jac_cols, self._jac_flat = _jac_triplets(A)

    def objective(self, x: np.ndarray) -> float:
        return float(self._c @ x)

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return self._c

    def constraints(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._A @ x, dtype=np.float64)

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        return self._jac_flat

    def jacobianstructure(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._jac_rows, self._jac_cols

    def hessian(self, x: np.ndarray, lagrange: np.ndarray, obj_factor: float) -> np.ndarray:
        # LP: Hessian of the Lagrangian is zero — no structural entries.
        return np.empty(0, dtype=np.float64)

    def hessianstructure(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)


def _jac_triplets(
    A: Union[np.ndarray, sp.spmatrix],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-major ``(rows, cols, values)`` of ``A``'s exact nonzeros.

    The same triplets ``np.nonzero`` gives on the dense matrix: duplicates are
    summed, explicit zeros dropped, and entries ordered by row then column.
    """
    if sp.issparse(A):
        csr = sp.csr_matrix(A, dtype=np.float64, copy=True)
        csr.sum_duplicates()
        csr.eliminate_zeros()
        csr.sort_indices()
        coo = csr.tocoo()
        return coo.row.astype(np.intp), coo.col.astype(np.intp), coo.data.astype(np.float64)
    dense = np.asarray(A, dtype=np.float64)
    rows, cols = np.nonzero(dense)
    return rows, cols, dense[rows, cols]


def _abs_matrix(A: Union[np.ndarray, sp.spmatrix]) -> Union[np.ndarray, sp.spmatrix]:
    """Entrywise ``|A|`` without densifying a sparse ``A``."""
    return abs(A) if sp.issparse(A) else np.abs(A)


def _as_csr(A: Union[np.ndarray, sp.spmatrix], m: int, n: int) -> sp.csr_matrix:
    """``A`` as an ``m x n`` CSR matrix (a dense input is reshaped as before)."""
    if sp.issparse(A):
        out = sp.csr_matrix(A, dtype=np.float64)
    else:
        out = sp.csr_matrix(np.asarray(A, dtype=np.float64).reshape(m, n))
    if out.shape != (m, n):
        raise ValueError(f"constraint matrix has shape {out.shape}, expected {(m, n)}")
    return out


def _to_dense(A: Union[np.ndarray, sp.spmatrix]) -> np.ndarray:
    if sp.issparse(A):
        return np.asarray(cast(sp.spmatrix, A).todense(), dtype=np.float64)
    return np.asarray(A, dtype=np.float64)


def _stack_constraints(
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]],
    b_ub: Optional[np.ndarray],
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]],
    b_eq: Optional[np.ndarray],
    n: int,
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """Stack inequality and equality rows into (A, cl, cu).

    Inequalities ``A_ub x <= b_ub`` become rows with ``cl=-inf, cu=b_ub``;
    equalities ``A_eq x == b_eq`` become rows with ``cl=cu=b_eq``.

    ``A`` is CSR whatever the inputs were (#1917). The stack used to be dense:
    the convexity classifier's ``LinearContext.affine_range`` passes the whole
    linear system of the model, and on the hull of GDPlib biofuel (~15k rows)
    one ``np.vstack`` took the solve from 2.4 GB to 15.3 GB peak RSS and an OOM
    kill. Every consumer in this module and in ``qp_pounce`` works on CSR.
    """
    parts_A: list[sp.csr_matrix] = []
    parts_cl: list[np.ndarray] = []
    parts_cu: list[np.ndarray] = []

    if A_ub is not None and b_ub is not None:
        b = np.asarray(b_ub, dtype=np.float64).ravel()
        parts_A.append(_as_csr(A_ub, len(b), n))
        parts_cl.append(np.full(len(b), -_INF))
        parts_cu.append(b)
    if A_eq is not None and b_eq is not None:
        b = np.asarray(b_eq, dtype=np.float64).ravel()
        parts_A.append(_as_csr(A_eq, len(b), n))
        parts_cl.append(b.copy())
        parts_cu.append(b.copy())

    if not parts_A:
        return (
            sp.csr_matrix((0, n), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    A = sp.csr_matrix(sp.vstack(parts_A, format="csr", dtype=np.float64))
    return A, np.concatenate(parts_cl), np.concatenate(parts_cu)


def solve_lp(
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_eq: Optional[np.ndarray] = None,
    bounds: Optional[List[Tuple[float, float]]] = None,
    warm_basis: Optional[object] = None,
    time_limit: Optional[float] = None,
    x0: Optional[np.ndarray] = None,
    options: Optional[dict] = None,
    certificate: bool = False,
    solve_report: bool = False,
) -> LPResult:
    """Solve ``min c^T x`` s.t. linear constraints and bounds via POUNCE.

    Same semantics as :func:`discopt.solvers.lp_simplex.solve_lp`. ``bounds``
    default to ``(0, +inf)`` per variable when ``None``.

    ``warm_basis`` is accepted for signature compatibility but ignored: an IPM
    does not warm-start from a simplex basis. ``LPResult.basis`` is ``None``.

    A directly POUNCE-detected ``INFEASIBLE`` (Ipopt code 2) is not trusted as
    a certificate on its own: it is always cross-checked against the same
    elastic Phase-1 LP used to disambiguate ``ITERATION_LIMIT``/``ERROR``/
    ``UNBOUNDED`` exits, because that code can also fire from barrier-method
    numerical failure on badly-conditioned (huge-magnitude-bound) problems
    with no real infeasibility behind it (#1309). When the result is
    ``INFEASIBLE`` after that check, an
    :class:`~discopt.solvers.InfeasibilityCertificate` is always attached
    (the Phase-1 solve already ran to confirm it). ``certificate`` is
    retained for call-site compatibility; it no longer changes whether the
    check runs, since soundness cannot be conditional on an opt-in flag.

    ``solve_report=True`` attaches POUNCE's ``pounce.solve-report/v1`` document for
    the main LP solve as ``LPResult.solve_report`` (#1534). The elastic Phase-1 and
    recession-ray probes are separate problems and are not part of it.

    Raises:
        ImportError: If POUNCE is not installed.
        ValueError: If matrix dimensions are inconsistent.
    """
    if not POUNCE_AVAILABLE:
        raise ImportError(
            "pounce is required for this backend. Install it with:\n  pip install pounce-solver"
        )
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = len(c_arr)

    # ---- validate dimensions (parity with lp_simplex) -------------------------
    if A_ub is not None:
        shape = A_ub.shape if sp.issparse(A_ub) else np.asarray(A_ub).shape
        if len(shape) != 2 or shape[1] != n:
            raise ValueError(f"A_ub has {shape[1]} columns but c has {n} elements")
        if b_ub is None:
            raise ValueError("b_ub is required when A_ub is provided")
        if np.asarray(b_ub).ravel().shape[0] != shape[0]:
            raise ValueError(
                f"A_ub has {shape[0]} rows but b_ub has "
                f"{np.asarray(b_ub).ravel().shape[0]} elements"
            )
    if A_eq is not None:
        shape = A_eq.shape if sp.issparse(A_eq) else np.asarray(A_eq).shape
        if len(shape) != 2 or shape[1] != n:
            raise ValueError(f"A_eq has {shape[1]} columns but c has {n} elements")
        if b_eq is None:
            raise ValueError("b_eq is required when A_eq is provided")
        if np.asarray(b_eq).ravel().shape[0] != shape[0]:
            raise ValueError(
                f"A_eq has {shape[0]} rows but b_eq has "
                f"{np.asarray(b_eq).ravel().shape[0]} elements"
            )
    if bounds is not None and len(bounds) != n:
        raise ValueError(f"bounds has {len(bounds)} entries but c has {n} elements")

    # ---- variable bounds ----------------------------------------------------
    if bounds is not None:
        lb = np.array([b[0] for b in bounds], dtype=np.float64)
        ub = np.array([b[1] for b in bounds], dtype=np.float64)
    else:
        lb = np.zeros(n, dtype=np.float64)
        ub = np.full(n, _INF, dtype=np.float64)
    _bound_inf = finite_bound_threshold()
    lb = np.where(lb <= -_bound_inf, -_INF, lb)
    ub = np.where(ub >= _bound_inf, _INF, ub)
    lb, ub = _snap_inverted_bounds(lb, ub)

    # ---- stacked linear constraints -----------------------------------------
    A, cl, cu = _stack_constraints(A_ub, b_ub, A_eq, b_eq, n)
    m = A.shape[0]
    # Row split for mapping a certificate back to the caller's matrices: the
    # stack is inequality rows then equality rows (see _stack_constraints).
    n_ineq = A_ub.shape[0] if (A_ub is not None and b_ub is not None) else 0

    # ---- starting point: strictly interior where bounds are finite ----------
    if x0 is None:
        x0 = _interior_start(lb, ub)
    x0 = np.asarray(x0, dtype=np.float64).ravel()

    # Shared baseline first, so an explicit caller option still wins; see
    # solvers.pounce_option_defaults for why these are not Ipopt's (#940).
    opts: dict[str, Any] = pounce_option_defaults()
    if options:
        opts.update(options)
    if time_limit is not None:
        opts.setdefault("max_wall_time", float(time_limit))

    result = _solve_core(c_arr, A, cl, cu, lb, ub, x0, opts, solve_report=solve_report)

    # ---- infeasibility certificate (roadmap P0.2) ---------------------------
    # An IPM does not always certify infeasibility: an inconsistent system can
    # exit at the iteration limit, as a generic error, or — because diverging
    # iterates / a too-small search direction (Ipopt codes 4/3) look the same on
    # an infeasible LP as on an unbounded one — as a spurious UNBOUNDED. A direct
    # Ipopt code 2 ("Infeasible_Problem_Detected") is included here too: the
    # comment this code used to carry ("for a convex LP, local infeasibility is
    # global, so code 2 is a sound INFEASIBLE") is not true in practice on
    # badly-conditioned huge-magnitude-bound problems, where the barrier method
    # can raise code 2 from numerical failure with no real infeasibility behind
    # it (issue #1309: reproduced with declared bounds in [5e15, 2e18] on an
    # otherwise trivially feasible one-row LP). Disambiguate ALL of these with an
    # elastic Phase-1 LP that minimizes total constraint violation. By LP duality
    # a positive minimal violation is a Farkas certificate — but only when Phase-1
    # is solved exactly, and here it is solved by the same IPM on the same relaxed
    # box. So "positive" is read against BOTH the right-hand-side scale and the
    # row-activity roundoff floor (see ``_is_infeasible_violation``); below that
    # floor the slack is cancellation noise, not a violation (#1319). Above it,
    # infeasibility is proved; at or below it the original is taken as feasible,
    # so the prior status (numerical failure, or a genuine UNBOUNDED once
    # feasibility is established) is reported honestly.
    if m > 0 and result.status in (
        SolveStatus.ITERATION_LIMIT,
        SolveStatus.ERROR,
        SolveStatus.UNBOUNDED,
        SolveStatus.INFEASIBLE,
    ):
        phase1 = _phase1_min_violation(A, cl, cu, lb, ub, opts)
        verdict = (
            _phase1_verdict(phase1.slacks, cl, cu, phase1.row_activity)
            if phase1 is not None
            else PHASE1_UNDECIDED
        )
        if verdict == PHASE1_UNDECIDED:
            # #1336: Phase-1 could not answer -- it returned no point, or its two
            # noise floors straddle the violation. The constraint system is linear,
            # so this is an LP question and the exact simplex decides it over the
            # box as declared. Only a proof is taken: a verified Farkas ray, or an
            # exhibited point that is re-checked here.
            verdict = _simplex_feasibility_verdict(A, cl, cu, lb, ub)
        if verdict == PHASE1_INFEASIBLE:
            return LPResult(
                status=SolveStatus.INFEASIBLE,
                iterations=result.iterations,
                wall_time=result.wall_time,
                solve_report=result.solve_report,
                # The witness comes from Phase-1 when it produced one; the oracle
                # proves emptiness without per-row violations, and a certificate is
                # a witness, never a requirement for the verdict.
                infeasibility_certificate=(
                    _build_certificate(phase1.slacks, n_ineq) if phase1 is not None else None
                ),
            )
        if verdict == PHASE1_UNDECIDED:
            # Phase-1 could not tell a genuine small violation at a huge-magnitude
            # point from cancellation noise. Falling through would hand this to
            # ``_settle_ambiguous_unbounded``, which certifies UNBOUNDED on an
            # exhibited ray -- and on an INFEASIBLE problem that is a false
            # certificate (the regression #1319's own fix introduced: violation 9
            # under a 4000 roundoff floor). Undecided is not feasible; report
            # ERROR so the caller degrades to the exact simplex, which honors the
            # declared box and decides exactly.
            logger.debug(
                "POUNCE Phase-1 was undecided (violation above the rhs floor but "
                "under the row-activity roundoff floor); reporting ERROR rather "
                "than letting an unverified UNBOUNDED or a feasibility assumption "
                "stand."
            )
            return LPResult(
                status=SolveStatus.ERROR,
                iterations=result.iterations,
                wall_time=result.wall_time,
                solve_report=result.solve_report,
            )
        if result.status == SolveStatus.INFEASIBLE:
            # POUNCE's own code-2 verdict did NOT survive the exact Phase-1
            # check (~0 violation: the problem is actually feasible). Trusting
            # the raw label here would certify a false 'infeasible' (CLAUDE.md
            # §1); report ERROR instead so the caller (``_solve_lp``) degrades
            # to the exact simplex, mirroring the UNBOUNDED-without-ray case
            # just below.
            logger.debug(
                "POUNCE reported INFEASIBLE (Ipopt code 2) but the elastic "
                "Phase-1 LP found ~0 constraint violation, so the problem is "
                "actually feasible; reporting ERROR so the caller degrades to "
                "the exact simplex rather than certifying a false 'infeasible' "
                "(#1309)."
            )
            return LPResult(
                status=SolveStatus.ERROR,
                iterations=result.iterations,
                wall_time=result.wall_time,
                solve_report=result.solve_report,
            )

    # Phase-1 above settles the "was it really infeasible?" reading of an ambiguous
    # code-3/4 exit. This settles the other one: UNBOUNDED survives only if a ray
    # is actually exhibited, so the certificate is earned rather than inferred from
    # a numerical-failure code (#940).
    return _settle_ambiguous_unbounded(result, c_arr, A, cl, cu, lb, ub, opts)


def solve_lp_kkt(
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    x_l: np.ndarray,
    x_u: np.ndarray,
    options: Optional[dict] = None,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve ``min cᵀx  s.t.  A x = b,  x_l ≤ x ≤ x_u`` and return the full
    interior-point KKT point ``(obj, x, y, z_l, z_u)``.

    The signs follow the differentiable-layer stationarity convention
    ``c − Aᵀy − z_l + z_u = 0`` with ``z_l, z_u ≥ 0``; from Ipopt's stationarity
    ``∇f + Aᵀ·mult_g − mult_x_L + mult_x_U = 0`` that means ``y = −mult_g``,
    ``z_l = mult_x_L``, ``z_u = mult_x_U``. Because POUNCE is an IPM it returns
    the analytic center of the optimal face (strictly positive complementarity
    slacks), so the KKT sensitivity system used by ``differentiable_lp`` stays
    nonsingular — unlike a degenerate simplex vertex. All-equality form only
    (the differentiable LP layer feeds ``A_eq``/``b_eq``).
    """
    if not POUNCE_AVAILABLE:
        raise ImportError(
            "pounce is required for this backend. Install it with:\n  pip install pounce-solver"
        )
    import pounce

    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = c_arr.size
    A_arr = _to_dense(A).reshape(-1, n) if A is not None else np.empty((0, n), dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    m = A_arr.shape[0]

    lb = np.asarray(x_l, dtype=np.float64).ravel().copy()
    ub = np.asarray(x_u, dtype=np.float64).ravel().copy()
    _bound_inf = finite_bound_threshold()
    lb = np.where(lb <= -_bound_inf, -_INF, lb)
    ub = np.where(ub >= _bound_inf, _INF, ub)
    lb, ub = _snap_inverted_bounds(lb, ub)

    cl = b_arr.copy()
    cu = b_arr.copy()
    x0 = _interior_start(lb, ub)

    opts: dict[str, Any] = pounce_option_defaults()
    if options:
        opts.update(options)

    callbacks = _LPCallbacks(c_arr, A_arr)
    opts.update(tree_options(n, m, callbacks.jacobianstructure()[1], opts))
    opts.update(factor_options(n, m, opts))
    problem = pounce.Problem(n=n, m=m, problem_obj=callbacks, lb=lb, ub=ub, cl=cl, cu=cu)
    for key, value in opts.items():
        try:
            if isinstance(value, (np.floating, float)):
                problem.add_option(key, float(value))
            elif isinstance(value, (np.integer, int)):
                problem.add_option(key, int(value))
            else:
                problem.add_option(key, value)
        except (TypeError, ValueError, RuntimeError):
            pass

    with _timing.charge("pounce"):
        x, info = problem.solve(x0)
    # The differentiable LP layer linearizes the KKT system at this point, so a
    # non-converged solve (anything but Solve_Succeeded / Solved_To_Acceptable)
    # would yield silently wrong gradients. Fail loudly instead.
    status_code = info.get("status", -100)
    if status_code not in (0, 1):
        raise PounceKKTError(
            f"solve_lp_kkt did not converge (Ipopt status {status_code}); "
            "the KKT point is non-stationary and would give invalid gradients."
        )
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    mult_g = np.asarray(info.get("mult_g", np.zeros(m)), dtype=np.float64).ravel()
    z_l = np.asarray(info.get("mult_x_L", np.zeros(n)), dtype=np.float64).ravel()
    z_u = np.asarray(info.get("mult_x_U", np.zeros(n)), dtype=np.float64).ravel()
    if mult_g.size != m:
        mult_g = np.zeros(m)
    if z_l.size != n:
        z_l = np.zeros(n)
    if z_u.size != n:
        z_u = np.zeros(n)
    y = -mult_g
    obj = float(info.get("obj_val", c_arr @ x_arr))
    return obj, x_arr, y, z_l, z_u


#: Phase-1 proved infeasibility: the minimal violation clears both noise floors.
PHASE1_INFEASIBLE = "infeasible"
#: Phase-1 proved feasibility: the minimal violation is within even the rhs floor.
PHASE1_FEASIBLE = "feasible"
#: Phase-1 decided NOTHING: the violation is above the rhs floor but under the
#: row-activity roundoff floor, so it is either a genuine small violation at a
#: huge-magnitude point or cancellation noise, and this test cannot tell which.
PHASE1_UNDECIDED = "undecided"


def _phase1_verdict(
    slacks: Optional[np.ndarray],
    cl: np.ndarray,
    cu: np.ndarray,
    row_activity: Optional[np.ndarray],
) -> str:
    """Read the Phase-1 optimum as one of three verdicts, never two, per row.

    Two independent defects in #1319's first fix meet here.

    **Collapsing the answer to a bool.** "Not above the roundoff floor" is not
    proof of feasibility: a genuine conflict whose minimal violation is small in
    absolute terms sits under that floor whenever the Phase-1 point is large.
    Read as "feasible", the raw Ipopt code-3/4 ``UNBOUNDED`` then survived
    :func:`_settle_ambiguous_unbounded` and an **infeasible** LP was certified
    ``unbounded``. Hence the third verdict: undecided is undecided, and the
    caller must certify nothing from it — on the LP route it degrades to the
    exact simplex, which honors the declared box and decides exactly.

    **Summing the floor over rows.** The floor was ``1e-12 * Σ|A||x|``, so one
    large but perfectly satisfiable row lifted the bar for every other row. An
    O(1) contradiction (``a - b <= 0`` with ``a - b >= 1`` over ``[0, 10]``)
    beside an unrelated row of activity ~1e12 was read as feasible and certified
    ``unbounded`` — at a magnitude four orders below the declared-box window, so
    no flag was involved (round-4 review of #1319). Each row is now judged
    against its own rhs and its own activity, which also restores the correct
    ``infeasible`` certificates that the bool-with-summed-floor lost relative to
    ``main``.
    """
    if slacks is None:
        return PHASE1_UNDECIDED
    arr = np.abs(np.asarray(slacks, dtype=np.float64).ravel())
    if row_activity is None:
        # No Phase-1 point at all: there is nothing to measure the violation
        # against, so nothing can be certified from it in EITHER direction.
        # (Reading it against the rhs alone would restore exactly the #1319
        # false-``infeasible``; reading it as feasible would restore the false
        # ``unbounded``.)
        return PHASE1_UNDECIDED

    _sentinel = _POUNCE_BOUND_INF
    cl_a = np.asarray(cl, dtype=np.float64).ravel()
    cu_a = np.asarray(cu, dtype=np.float64).ravel()
    act = np.abs(np.asarray(row_activity, dtype=np.float64).ravel())

    # PER ROW, never summed. A summed floor lets one large but perfectly
    # satisfiable row raise the bar for a completely separate, well-scaled block
    # -- an O(1) contradiction beside a row of activity 1e12 was read as feasible,
    # and the ray certifier then called an INFEASIBLE problem ``unbounded``
    # (round-4 review of #1319). A row's residual can only be excused by ITS OWN
    # arithmetic, so each row is judged against its own rhs and its own activity.
    n = arr.size
    rhs_mag = np.zeros(n, dtype=np.float64)
    for i in range(n):
        vals = [
            abs(v)
            for v in (
                cl_a[i] if i < cl_a.size else np.nan,
                cu_a[i] if i < cu_a.size else np.nan,
            )
            if np.isfinite(v) and abs(v) < _sentinel
        ]
        rhs_mag[i] = max(vals) if vals else 0.0
    act_i = act[:n] if act.size >= n else np.zeros(n, dtype=np.float64)

    rhs_floor = _FEAS_TOL * (1.0 + rhs_mag)
    full_floor = rhs_floor + _ROW_ACTIVITY_REL_TOL * act_i

    if np.any(arr > full_floor):
        # At least one row is violated beyond anything its own arithmetic can
        # explain: a Farkas certificate this test is entitled to report.
        return PHASE1_INFEASIBLE
    if np.all(arr <= rhs_floor):
        return PHASE1_FEASIBLE
    # Some row sits between its rhs floor and its activity floor: a genuine small
    # violation at a huge-magnitude point and cancellation noise look identical
    # here, so decide nothing.
    return PHASE1_UNDECIDED


def _is_infeasible_violation(
    slacks: Optional[np.ndarray],
    cl: np.ndarray,
    cu: np.ndarray,
    row_activity: Optional[np.ndarray],
) -> bool:
    """Whether the Phase-1 minimal total violation certifies infeasibility.

    The decision uses a scale-aware threshold rather than the bare absolute
    ``_FEAS_TOL``: the interior-point Phase-1 leaves a small residual per row, so
    a constant tolerance summed over all ``m`` rows raises false ``INFEASIBLE``
    verdicts on large or large-magnitude systems. Two scales matter, and both
    terms are needed:

    * the **right-hand-side** magnitude, for an ordinary system whose rows are
      small but numerous, and
    * the **row activity** ``|A|·|x|`` at the Phase-1 point (``row_activity``),
      for a system solved over huge bounds. A row's residual cannot be resolved
      below the floating-point precision of evaluating that row, so a slack under
      ``_ROW_ACTIVITY_REL_TOL`` of the activity is cancellation noise rather than
      a violation. Omitting this term is #1309's remaining gap (#1319): the
      Phase-1 LP is solved by the same IPM on the same relaxed box, so "a positive
      minimal violation is a Farkas certificate" holds only down to that floor.

    Erring toward *not* certifying infeasibility is the safe direction — the
    caller then reports the prior status (e.g. iteration limit) or degrades to the
    exact simplex, rather than returning a wrong ``INFEASIBLE``.

    Only :data:`PHASE1_INFEASIBLE` is a proof. A ``False`` here therefore covers
    BOTH "proved feasible" and "could not tell" — callers that go on to certify
    some other status must consult :func:`_phase1_verdict` directly and refuse to
    certify on :data:`PHASE1_UNDECIDED`, or they will do what #1319's fix did and
    turn a missed infeasibility into a false ``unbounded``.
    """
    return _phase1_verdict(slacks, cl, cu, row_activity) == PHASE1_INFEASIBLE


#: Pivot cap on the feasibility oracle below. Soundness-neutral: hitting it exits
#: ``ITERATION_LIMIT``, which the oracle reads as "undecided", never as a verdict.
_FEASIBILITY_ORACLE_MAX_ITER = 100_000


def _simplex_feasibility_verdict(
    A: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> str:
    """Decide ``{x : cl <= A x <= cu, lb <= x <= ub}`` exactly, with the Rust simplex.

    #1336. When the elastic Phase-1 LP cannot answer -- it returned no point at
    all, or :func:`_phase1_verdict` came back ``undecided`` -- both POUNCE routes
    used to give up and report ``error``. That is sound but needlessly weak, and
    on the QP route it is a real loss against ``main``: the constraint system is
    **linear even there**, so feasibility is an LP question, and discopt ships an
    engine that answers it exactly over the box as declared.

    Asking it is strictly better than either alternative. ``main`` reports
    ``infeasible`` here by trusting the raw Ipopt code 2 that #1309/#1319 exist to
    stop trusting; the current tree reports ``error``. This returns ``infeasible``
    **with a proof** -- the simplex only exits ``Infeasible`` on a *verified*
    Farkas ray -- or ``feasible`` with an exhibited point, which is the positive
    feasibility proof the #1327 round-4 review asked for so that
    :func:`_settle_ambiguous_unbounded` stands on something rather than on
    "Phase-1 did not prove infeasible".

    Never guesses: anything other than a proof on either side is
    ``PHASE1_UNDECIDED``, and the caller reports ``error`` exactly as before. The
    feasible verdict is not taken on the engine's word either -- the point it
    returns is re-checked against the rows and the box here, so an engine that
    mislabels a violating point cannot manufacture a feasibility proof.
    """
    try:
        from discopt.solvers.lp_simplex import SIMPLEX_AVAILABLE
        from discopt.solvers.lp_simplex import solve_lp as _simplex_solve_lp
    except Exception as exc:  # noqa: BLE001 - absence is "undecided", not an error
        logger.debug("feasibility oracle unavailable: %s", exc)
        return PHASE1_UNDECIDED
    if not SIMPLEX_AVAILABLE:
        return PHASE1_UNDECIDED

    # CSR, never ``np.asarray``: on a sparse ``A`` that is a 0-d object array.
    A = sp.csr_matrix(A, dtype=np.float64)
    cl = np.asarray(cl, dtype=np.float64).ravel()
    cu = np.asarray(cu, dtype=np.float64).ravel()
    lb = np.asarray(lb, dtype=np.float64).ravel()
    ub = np.asarray(ub, dtype=np.float64).ravel()
    m, n = A.shape

    # Split the two-sided rows into the engine's one-sided form. An equality row
    # goes to A_eq rather than as two inequalities: same feasible set, half the
    # rows, and a better-conditioned basis. Rows are taken as sparse slices in
    # the order the per-row split produces them.
    eq_idx: list[int] = []
    eq_rhs: list[float] = []
    ub_idx: list[int] = []
    ub_sign: list[float] = []
    ub_rhs: list[float] = []
    for i in range(m):
        lo, hi = cl[i], cu[i]
        if lo == hi and abs(lo) < _INF:
            eq_idx.append(i)
            eq_rhs.append(lo)
            continue
        if hi < _INF:
            ub_idx.append(i)
            ub_sign.append(1.0)
            ub_rhs.append(hi)
        if lo > -_INF:
            ub_idx.append(i)
            ub_sign.append(-1.0)
            ub_rhs.append(-lo)
    A_ub_o = sp.csr_matrix(sp.diags(np.asarray(ub_sign)) @ A[ub_idx]) if ub_idx else None
    A_eq_o = sp.csr_matrix(A[eq_idx]) if eq_idx else None

    try:
        res = _simplex_solve_lp(
            np.zeros(n, dtype=np.float64),
            A_ub_o,
            np.asarray(ub_rhs, dtype=np.float64) if ub_idx else None,
            A_eq_o,
            np.asarray(eq_rhs, dtype=np.float64) if eq_idx else None,
            list(zip(lb.tolist(), ub.tolist())),
            max_iter=_FEASIBILITY_ORACLE_MAX_ITER,
        )
    except Exception as exc:  # noqa: BLE001 - the oracle may decline; it may not fail a solve
        logger.debug("feasibility oracle raised %s: %s", type(exc).__name__, exc)
        return PHASE1_UNDECIDED

    if res.status == SolveStatus.INFEASIBLE:
        # The engine exits Infeasible only on a Farkas ray it has verified
        # (``farkas_ray_certifies``), so this is a proof, not a label.
        return PHASE1_INFEASIBLE
    if res.status == SolveStatus.OPTIMAL and res.x is not None:
        x = np.asarray(res.x, dtype=np.float64).ravel()[:n]
        if x.size == n and _point_satisfies(A, cl, cu, lb, ub, x):
            return PHASE1_FEASIBLE
    return PHASE1_UNDECIDED


def _point_satisfies(
    A: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    x: np.ndarray,
    tol: float = 1e-6,
) -> bool:
    """Whether ``x`` really satisfies ``cl <= A x <= cu`` and its box.

    The oracle's positive half is only a proof if the point is checked, so it is
    checked here rather than taken from the engine's status (#1336). The per-row
    allowance is the same combined absolute/relative form the rest of the solver
    uses, keyed on the row's own term magnitude so a large-activity row is not
    judged by an absolute tolerance it cannot meet.
    """
    if not np.all(np.isfinite(x)):
        return False
    row = np.asarray(A @ x, dtype=np.float64).ravel()
    scale = np.asarray(_abs_matrix(A) @ np.abs(x), dtype=np.float64).ravel()
    allow = tol + 1e-9 * scale
    if np.any(row > np.where(cu < _INF, cu, np.inf) + allow):
        return False
    if np.any(row < np.where(cl > -_INF, cl, -np.inf) - allow):
        return False
    box = tol + 1e-9 * np.abs(x)
    return not (np.any(x < lb - box) or np.any(x > ub + box))


def _build_certificate(slacks: np.ndarray, n_ineq: int) -> InfeasibilityCertificate:
    """Split the Phase-1 per-row slacks into an inequality/equality witness."""
    return InfeasibilityCertificate(
        total_violation=float(slacks.sum()),
        ineq_violations=np.asarray(slacks[:n_ineq], dtype=np.float64),
        eq_violations=np.asarray(slacks[n_ineq:], dtype=np.float64),
    )


def _solve_core(
    c: np.ndarray,
    A: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    x0: np.ndarray,
    opts: dict,
    solve_report: bool = False,
) -> LPResult:
    """Solve ``min c^T x`` over stacked rows ``cl <= A x <= cu`` and bounds.

    The single POUNCE entry point shared by :func:`solve_lp` and the Phase-1
    feasibility probe. Status is mapped via :data:`_LP_STATUS_MAP`.
    """
    import pounce

    n = len(c)
    m = A.shape[0]
    callbacks = _LPCallbacks(c, A)
    opts = {**opts, **tree_options(n, m, callbacks.jacobianstructure()[1], opts)}
    opts.update(factor_options(n, m, opts))
    problem = pounce.Problem(n=n, m=m, problem_obj=callbacks, lb=lb, ub=ub, cl=cl, cu=cu)
    for key, value in opts.items():
        try:
            if isinstance(value, (np.floating, float)):
                problem.add_option(key, float(value))
            elif isinstance(value, (np.integer, int)):
                problem.add_option(key, int(value))
            else:
                problem.add_option(key, value)
        except (TypeError, ValueError, RuntimeError):
            pass

    t0 = time.perf_counter()
    report = None
    with _timing.charge("pounce"):
        if solve_report:
            from discopt.solvers._pounce_report import solve_with_report

            x, info, report = solve_with_report(problem, x0)
        else:
            x, info = problem.solve(x0)
    wall_time = time.perf_counter() - t0

    status = _LP_STATUS_MAP.get(info.get("status", -100), SolveStatus.ERROR)
    iters = int(info.get("iter_count", 0))

    if status != SolveStatus.OPTIMAL:
        return LPResult(status=status, iterations=iters, wall_time=wall_time, solve_report=report)

    x_arr = np.asarray(x, dtype=np.float64)
    obj = float(info.get("obj_val", c @ x_arr))
    dual = info.get("mult_g", None)
    # Ipopt's multipliers enter the Lagrangian as f + mult_g^T g, so they are
    # the *negation* of the shadow-price convention HiGHS reports (y = dz/db)
    # and that LPResult documents. Negate so both backends agree; the reduced
    # costs (mult_x_L - mult_x_U == c - A^T y) already match. On a
    # dual-degenerate LP the IPM returns an interior point of the dual optimal
    # face rather than a vertex — a valid dual solution, just not simplex's.
    dual_values = -np.asarray(dual, dtype=np.float64) if dual is not None and len(dual) else None
    mult_l = np.asarray(info.get("mult_x_L", []), dtype=np.float64)
    mult_u = np.asarray(info.get("mult_x_U", []), dtype=np.float64)
    reduced_costs = (mult_l - mult_u) if mult_l.size and mult_u.size else None
    # #1397: the round-off scale of that difference is the sum of the magnitudes of
    # the two multipliers it was taken of -- not the size of the difference itself.
    # A ``mult_l - mult_u`` of 1e-7 formed from two 1e9 multipliers is
    # indistinguishable from zero, and RC-fixing divides the gap by it.
    rc_absum = (np.abs(mult_l) + np.abs(mult_u)) if reduced_costs is not None else None

    return LPResult(
        status=status,
        x=x_arr,
        objective=obj,
        dual_values=dual_values,
        reduced_costs=reduced_costs,
        rc_absum=rc_absum,
        basis=None,
        iterations=iters,
        wall_time=wall_time,
        solve_report=report,
    )


def _interior_start(lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """A starting point in the box interior where bounds are finite."""
    lo = np.where(np.isfinite(lb) & (lb > -_INF), lb, -1.0)
    hi = np.where(np.isfinite(ub) & (ub < _INF), ub, 1.0)
    return np.clip(0.5 * (lo + hi), -1e3, 1e3)


class Phase1Solution(NamedTuple):
    """The elastic Phase-1 LP's optimum, as :func:`_is_infeasible_violation` reads it.

    ``slacks`` is the per-row minimal violation; ``row_activity`` is ``|A|·|x|``
    per row at the same point — the floating-point scale each row's residual was
    computed at, which is what bounds the precision of ``slacks`` (#1319). The two
    travel together so a caller cannot weigh the violation without its noise floor.
    """

    slacks: np.ndarray
    row_activity: np.ndarray


def _phase1_min_violation(
    A: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    opts: dict,
) -> Optional[Phase1Solution]:
    """Per-row minimal constraint violation of ``cl <= A x <= cu`` over the box.

    Builds and solves the elastic LP

        min  1^T s
        s.t. A x - s <= cu,   A x + s >= cl,   lb <= x <= ub,   s >= 0

    in the variables ``[x, s]`` (one slack per row). The elastic LP is always
    feasible and bounded below by 0; at the optimum each ``s_i`` is the minimal
    violation row ``i`` must incur. Returns that length-``m`` slack vector
    alongside the row activity it was computed at (see :class:`Phase1Solution`),
    or ``None`` if even the (well-posed) Phase-1 solve did not reach optimality.
    """
    m, n = A.shape
    A = sp.csr_matrix(A, dtype=np.float64)
    eye = sp.identity(m, dtype=np.float64, format="csr")
    # [A | -I] bounded above by cu;  [A | +I] bounded below by cl. Sparse: the
    # dense ``m x m`` identity alone is 1.8 GB at m = 15k (#1917).
    A2 = sp.csr_matrix(sp.bmat([[A, -eye], [A, eye]], format="csr"))
    cl2 = np.concatenate([np.full(m, -_INF), cl])
    cu2 = np.concatenate([cu, np.full(m, _INF)])
    c2 = np.concatenate([np.zeros(n), np.ones(m)])
    lb2 = np.concatenate([lb, np.zeros(m)])
    ub2 = np.concatenate([ub, np.full(m, _INF)])
    x0 = np.concatenate([_interior_start(lb, ub), np.ones(m)])

    res = _solve_core(c2, A2, cl2, cu2, lb2, ub2, x0, opts)
    if res.status == SolveStatus.OPTIMAL and res.x is not None:
        # The slacks are the trailing m entries; clip tiny negatives from the
        # interior-point tolerance.
        sol = np.asarray(res.x, dtype=np.float64)
        slacks = np.clip(sol[n:], 0.0, None)
        # |A|·|x| over the ORIGINAL rows at the Phase-1 point: the magnitude of the
        # arithmetic whose rounding error the slacks are measured against (#1319).
        row_activity = np.asarray(_abs_matrix(A) @ np.abs(sol[:n]), dtype=np.float64).ravel()
        return Phase1Solution(slacks=slacks, row_activity=row_activity)
    return None
