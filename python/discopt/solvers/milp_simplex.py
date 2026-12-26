"""Warm-started-simplex MILP backend (Rust ``solve_milp_py``).

A ``solve_milp(c, A_ub, b_ub, ..., integrality, ...)`` adapter, signature- and
``MILPResult``-compatible with :mod:`discopt.solvers.milp_pounce` and
:mod:`discopt.solvers.milp_pounce`, so it can be selected through
:func:`discopt.solvers.lp_backend.get_milp_solver`. It marshals the ``A_ub x <= b_ub``
form into the engine's standard form ``A_eq z = b`` (one explicit slack per row) and runs
the pure-Rust warm-started-simplex branch-and-bound.

Soundness: ``MILPResult.objective`` is the incumbent (an upper bound on a non-optimal
exit) and ``MILPResult.bound`` is the engine's **dual lower bound** — equal to the
incumbent once the solve is proven optimal, and a valid lower bound otherwise. Callers
that need a lower bound (AMP/OA/GDP-LOA) must read ``bound``, never ``objective``. If the
Rust binding is unavailable it raises :class:`SimplexBackendUnavailable` so the selector
can fall back.
"""

from __future__ import annotations

import collections
import logging
import math
import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any, Callable, NamedTuple, Optional, Union, cast

import numpy as np
import scipy.sparse as sp

from discopt import _timing
from discopt._relax.std_form import logical_block as _logical_block
from discopt._relax.std_form import row_logicals_enabled as _row_logicals_enabled
from discopt.solvers import MILPResult, SolveStatus

logger = logging.getLogger(__name__)


class SimplexBackendUnavailable(RuntimeError):
    """Raised when the Rust ``solve_milp_csc_py`` binding cannot be imported."""


_NS_MARGIN_REL = 1e-9
"""Magnitude-scaled relative margin for the safe-bound / Farkas-ray evaluations.

The two dot products below run in plain float64 (not directed-rounding interval
arithmetic), so a margin proportional to the operands' magnitude is subtracted to
dominate their rounding error and keep the returned bound a *rigorous*
under-estimate (and the Farkas test a rigorous proof). Mirrors the constant in
:func:`discopt._relax.obbt._ns_safe_lp_lower_bound`."""

_INF = 1e20  # discopt's effective-infinity sentinel for free variable bounds.

# A column bound list in the scipy/``milp_pounce`` shape: ``None`` on a side means
# that side is open (issue #1060). ``Sequence`` rather than ``list`` so the common
# ``list[tuple[float, float]]`` of a fully-bounded caller still type-checks --
# ``list`` is invariant, ``Sequence`` is not.
BoundList = Sequence[tuple[Optional[float], Optional[float]]]

#: The root cut budget every MILP that reaches the Rust driver *through Python*
#: has run at since #334: at most 16 cuts, in a single round, first-come (no
#: efficacy/orthogonality selection). Those numbers were not chosen against cut
#: quality — they were chosen against cut *cost*. Until #1102 every round of the
#: root loop re-derived the augmented LP from a cold slack basis, so a second
#: round cost a full root solve. Measured on the ``rsyn0840m`` OA master at
#: ``root_cuts=500, cut_rounds=15``: 14 cold root solves = 23.1 s of a 24.2 s cut
#: loop. #1102 made the round warm (re-optimize from the previous round's optimal
#: basis), and the budget was never revisited.
_LEGACY_CUT_PROFILE: dict[str, object] = {
    "root_cuts": 16,
    "cut_rounds": 1,
    "cut_select": False,
}


def _equilibrate_rows(A_ub, b_ub, A_eq, b_eq):
    """Scale each row of the lazy master by a power of two near ``1 / max|a_ij|``
    (highs-parity D3, ``DISCOPT_MILP_LAZY_ROW_EQUILIBRATE``).

    A positive row scaling changes neither the feasible set nor ``x``, the objective or
    the bound, and powers of two are exact in floating point. It exists because the
    P5.1 route panel loses its row-scaled variants (``m3@6``, ``flay03m@6``,
    ``tls2@6``, ``clay0303hfsg@3/@6``: rows multiplied by 10^U(-span, span)). On
    ``m3@6`` the Rust lazy master stops after 47 nodes / 0.16 s with status
    ``feasible`` and bound ``-inf``: a node fathomed without a proof (the unresolved
    path), where HiGHS's own scaling certifies it. Bound-changing in the §5 sense
    (different pivot paths). **Default ON** with the D3 master flip (owner,
    2026-11-07); ``=0`` opts out.
    """

    def scale(A, b):
        if A is None:
            return A, b
        A = sp.csr_matrix(A, dtype=np.float64)
        mx = np.zeros(A.shape[0])
        nz = np.diff(A.indptr) > 0
        if nz.any():
            mx[nz] = np.maximum.reduceat(np.abs(A.data), A.indptr[:-1][nz])
        f = np.ones(A.shape[0])
        ok = mx > 0
        # Scale UP only (f >= 1). Scaling a large row DOWN loosens its feasibility
        # tolerance in original units: measured on ``portfol_roundlot`` (span 0), a
        # down-scaled master returned a point violating an original row by 9e-6, and
        # the NLP-BB feasibility guard refused it. Up-scaling small rows, where the
        # pivoting trouble is, only tightens.
        f[ok] = np.maximum(1.0, np.exp2(-np.round(np.log2(mx[ok]))))
        return sp.csr_matrix(sp.diags(f) @ A), np.asarray(b, dtype=np.float64) * f

    A_ub, b_ub = scale(A_ub, b_ub)
    A_eq, b_eq = scale(A_eq, b_eq)
    return A_ub, b_ub, A_eq, b_eq


#: Ceiling on the lazy master's root cut-loop wall budget (#1153 saturation).
LAZY_ROOT_CUT_TIME_CAP_S = 15.0


def _lazy_gap_kwargs(
    abs_gap_tolerance: Optional[float] = None, objective_offset: float = 0.0
) -> dict:
    """Stop the lazy master on the decomposition loop's own gap criterion (#1352 class).

    The LP/NLP-BB loop converges when ``ub - lb <= max(GAP_ABS_TOL, gap_tolerance *
    |ub|)`` (:func:`discopt.solvers._gap.optimality_gap`, ``1e-10`` floor). The
    engine's default stopping test normalises by ``max(|incumbent|, 1)``
    (``TreeManager::gap``), so below unit objective scale ``gap_tolerance`` became
    an ABSOLUTE window: on the n=20 perspective portfolio of
    ``test_1658_pounce_tol_and_oa_master`` (optimum 0.010442) the master exited
    ``optimal`` 1.6e-5 short, a 0.155% relative gap, and the route reported
    ``feasible`` while this master's own verdict said ``optimal``. Whether that
    happened depended on which degenerate vertex the warm dual reached
    (``DISCOPT_LP_DUAL_PERTURB_FIRST`` flipped it), which is the sign of a
    criterion defect, not an LP one. Unlike the OA master
    (:func:`~discopt.solvers._gap.master_gap_tolerance`) there is no incumbent at
    launch to rescale by, so the engine's ``max(|incumbent|, |bound|, 1e-10)``
    denominator is selected plus the loop's absolute arm, which is the loop's
    criterion exactly. Only the stopping test changes; no node bound does.
    ``DISCOPT_OA_MASTER_GAP_SCALED=0`` restores the legacy test, the same opt-out
    as the OA master's.
    """
    from discopt.solvers._gap import requested_abs_gap

    # #2733: a public caller (``Model.solve(lazy_constraints=...)``) states its own
    # tolerances and the objective constant the master leaves out; the engine stops
    # on the objective that caller is handed. ``None``/``0.0`` keep the decomposition
    # master's criterion below exactly.
    explicit = {} if abs_gap_tolerance is None else {"abs_gap_tol": float(abs_gap_tolerance)}
    offset = {} if objective_offset == 0.0 else {"gap_obj_offset": float(objective_offset)}
    if os.environ.get("DISCOPT_OA_MASTER_GAP_SCALED", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return {**explicit, **offset}
    # #2730: the loop's absolute arm is the caller's ``abs_gap_tolerance`` when one
    # is in force (``GAP_ABS_TOL`` otherwise), so the master stops where the loop
    # would. The absolute gap is translation-invariant, so the objective constant
    # the master omits (``obj_const=0.0``) does not move this arm.
    return {
        "rel_gap_max_abs": True,
        "abs_gap_tol": requested_abs_gap(),
        **explicit,
        **offset,
    }


def _lazy_root_cut_kwargs(base: dict, time_limit) -> dict:
    """Root cut options for the lazy (OA / LP-NLP-BB) master (highs-parity D3).

    ``DISCOPT_MILP_LAZY_ROOT_CUTS=1`` gives the lazy master the root budget the pure-MILP
    route graduated in September (500 cuts over 50 rounds, efficacy selection) plus the
    #2107 aggregated c-MIR. That separator was built on exactly these masters: on the
    ``syn20m03m`` / ``rsyn0820m`` OA masters, one aggregation step closes most of the root
    gap. The master otherwise runs at :data:`_LEGACY_CUT_PROFILE` (16 cuts, 1 round).
    Profile of ``syn20m03m`` on the Rust master: 22.8 s of a 30 s solve is in the master
    tree (14,382 nodes, 35 lazy callbacks), while HiGHS's master certifies it in 9 s. The
    root-cut phase is capped at a quarter of the master's time. Bound-changing (different
    master cuts). **Default ON** with the D3 master flip (owner, 2026-11-07); ``=0``
    opts out. Read at call time.
    """
    if os.environ.get("DISCOPT_MILP_LAZY_ROOT_CUTS", "1") == "0" or base.get("root_cuts") == 0:
        return base
    out = dict(base)
    out.update(root_cuts=500, cut_rounds=50, cut_select=True, cmir_cuts=True)
    if time_limit is not None:
        # Saturated (#1153): a carve that kept growing with the caller's budget would
        # buy root separation instead of search. 15 s = the carve at the 60 s limit
        # the D3 panels measured, so every measured run is unchanged.
        out["root_cut_time_s"] = min(max(0.5, 0.25 * float(time_limit)), LAZY_ROOT_CUT_TIME_CAP_S)
    return out


#: The budget the loop is worth now that a round is warm (#1066) — reached ONLY
#: through :func:`solve_milp`'s escalation, never as a blanket default. Applying
#: it unconditionally was measured and rejected: it costs the ``tls2`` masters
#: their proof (see the escalation comment in :func:`solve_milp`). ``cut_select``
#: is the half that bounds the *cost*: it keeps only the strongest, most diverse
#: cuts up to the cap, so a 200-cut budget does not densify every node LP the way
#: 200 first-come Gomory rows would. Measured on the four OA masters #1066 still
#: loses (``master0``, 60 s cap, nodes to proven optimality):
#:
#: ==================  ===================  ====================
#: master              legacy 16/1          200/10/select
#: ==================  ===================  ====================
#: ``rsyn0820m``       139 267 n, 12.9 s    4 785 n, 0.8 s
#: ``rsyn0830m``       529 573 n, 57.1 s    1 197 n, 0.3 s
#: ``rsyn0840m``       no proof in 60 s     120 241 n, 33.5 s
#: ``rsyn0820m02m``    bound −5108.7        bound −4151.2
#: ==================  ===================  ====================
#:
#: The cap matters as much as the rounds: ``16/10/select`` leaves ``rsyn0840m``
#: unproven, and dropping GMI (``gmi_cuts=False``) is far worse than the legacy
#: profile on three of the four — the tableau cuts are what close this class.
_STRONG_CUT_PROFILE: dict[str, object] = {
    "root_cuts": 200,
    "cut_rounds": 10,
    "cut_select": True,
}


def milp_cmir_enabled() -> bool:
    """``DISCOPT_MILP_CMIR`` (#2107) -- add aggregated c-MIR cuts with variable-bound
    substitution (``crates/discopt-core/src/lp/cmir.rs``) to the #1066 strong cut
    budget.

    **Defect.** On big-M OA masters most continuous columns are bounded only through a
    variable-bound row ``x <= beta + M y``, which single-row MIR cannot use and the GMI
    loop does not exploit: on the ``syn20m03m`` / ``rsyn0820m`` ``lp_nlp_bb`` masters the
    in-house root stopped at -4096 / -1656 against claims of -2647 / -1150, so the #2069
    confirmation could not confirm a correct HiGHS claim there without SCIP. SCIP's
    c-MIR alone closes 99.6 % / 80 % of those root gaps.

    **Graduated (default ON, #2107).** CLAUDE.md section 5 panel, 150 instances (the
    in-repo corpus, 78 convex MINLPLib instances selected by metadata, the #2107 four)
    at 20 s, arms interleaved, pyscipopt absent: 757 checks, 0 violations (no bound past
    its ``minlplib.solu`` optimum, every incumbent independently verified); certified
    99 -> 102, none lost (``rsyn0820m`` and ``syn20m02m`` separate c-MIR cuts;
    ``launch`` separates none, so that gain is noise); total wall 1343.4 -> 1315.5 s.
    Of 7 looser bounds, 5 are on instances where no c-MIR cut is separated (timing
    noise) and ``syn20m03m`` is tighter in 3/3 interleaved reps (2806-2838 vs
    3402-3432, maximize). The one real loss is ``m7`` (bound 28.75 vs
    61.8-63.1 in 3/3, uncertified both ways): on its master the extra rows raise the
    node LPs' rejected unbounded verdicts 5 -> 27 against free layout columns, the open
    #2107 ``m6`` defect. ``=0`` restores the strong budget without c-MIR exactly.

    Read per call so an A/B panel can drive both arms from one build.
    """
    raw = os.environ.get("DISCOPT_MILP_CMIR")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _strong_cut_kwargs() -> dict[str, object]:
    """The #1066 strong cut budget, plus c-MIR when :func:`milp_cmir_enabled`."""
    kw = dict(_STRONG_CUT_PROFILE)
    if milp_cmir_enabled():
        kw["cmir_cuts"] = True
    return kw


#: Whether an unset ``DISCOPT_MILP_CUT_BUDGET`` enables the escalation. Escalating
#: changes which cuts the root loop adds on a master the probe cannot close, hence
#: that master's dual bound — a bound-changing knob (CLAUDE.md §5 regime 2). So it
#: ships default-off and is flipped only by a graduation panel that clears both
#: bars — cert-clean and net-positive — over the corpus. That panel passed on
#: 2026-08-29 (79 instances, 292 soundness checks, 0 violations; certificates
#: 56 -> 57, five dual bounds tighter and none looser, total wall -4.7 %), so the
#: default is ON. ``DISCOPT_MILP_CUT_BUDGET=0`` remains the opt-out and keeps the
#: single-legacy-solve path exactly as it was. The panel is recorded in
#: ``docs/dev/performance-plan.md`` §23.
_MILP_CUT_BUDGET_DEFAULT = True

#: Default separation rounds one node may run against a supplied
#: ``node_callback`` (#1141). Each round costs one callback plus one warm re-solve
#: of that node's LP and buys a tighter bound there; because the rows are global,
#: what one node does not separate the next one will, so a small budget is the
#: point rather than a compromise. Overridable per call and by
#: ``DISCOPT_MILP_NODE_HOOK_ROUNDS``.
_NODE_HOOK_ROUNDS_DEFAULT = int(os.environ.get("DISCOPT_MILP_NODE_HOOK_ROUNDS", "2"))

#: Default cap on the rows a supplied ``node_callback`` may fold into the shared
#: relaxation over one solve. A fractional cut is optional (it only tightens), so
#: unlike a lazy cut it is budgeted: an unbounded stream of gradient cuts would
#: densify every node LP and trade the node win back for wall time. Overridable
#: per call and by ``DISCOPT_MILP_NODE_HOOK_CUT_CAP``.
_NODE_HOOK_CUT_CAP_DEFAULT = int(os.environ.get("DISCOPT_MILP_NODE_HOOK_CUT_CAP", "500"))

_U64 = 2.0**-53  # float64 unit roundoff


def _gamma(p):
    """Higham's ``γ_p = p·u/(1−p·u)``: rigorous relative bound on the forward
    error of a length-``p`` float64 dot product / recursive sum (Higham 2002,
    Lemma 3.1 — valid for ANY summation order, so numpy's pairwise reduction is
    covered). ``p`` may be an ndarray."""
    pu = np.asarray(p, dtype=np.float64) * _U64
    return pu / (1.0 - pu)


def _safe_lp_lower_bound_sharp(
    y: np.ndarray,
    c: np.ndarray,
    a_std,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> Optional[float]:
    """Sharp-margin Neumaier–Shcherbina safe bound (#309, flag-gated).

    Same weak-duality bound as :func:`_safe_lp_lower_bound_std` — ``g(y) = bᵀy +
    Σ_k min_{z_k∈box} rc_k z_k`` is valid for ANY ``y`` — but instead of the flat
    ``1e-9``-relative margin it subtracts a *provably sufficient* forward-error
    bound assembled from the data:

    * per-column reduced-cost error ``E_k ≤ γ_{nnz_k+1}·(|c_k| + (|A|ᵀ|y|)_k)``
      (dot product + one subtraction, Higham 2002 §3.1);
    * a column whose computed ``rc_k`` is within ``E_k`` of zero has an
      *uncertain sign*: its box term is enclosed by the four interval corners
      ``{rc_k∓E_k}×{lb_k, ub_k}`` (rigorous, no side selection needed). If such
      a column still has an infinite side after FBBT the enclosure is ``−∞`` and
      the function abstains — the legacy path silently contributes 0 there,
      which a flat margin cannot cover (latent soundness gap, recorded in
      ``docs/dev/ns-sharp-margin-2026-07-16.md``);
    * summation errors ``γ_n·Σ|term|`` and ``γ_{m+1}·Σ|b_j y_j|``.

    The assembled margin is inflated by 1.0625 (exact power-of-two headroom) to
    dominate the O(u²) terms Higham's first-order gammas drop and the float64
    evaluation of the margin expression itself. On the gear4 piece LPs this
    replaces a 2.9e-4 loss with ~1e-6 (measured; see the dev doc §2).
    """
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0 or not np.all(np.isfinite(y)):
        return None
    lb = np.where(np.asarray(lb, dtype=np.float64) <= -_INF, -np.inf, lb)
    ub = np.where(np.asarray(ub, dtype=np.float64) >= _INF, np.inf, ub)
    c = np.asarray(c, dtype=np.float64)
    a_csc = a_std if sp.issparse(a_std) else sp.csc_matrix(np.asarray(a_std, dtype=np.float64))
    a_csc = a_csc.tocsc()
    n = a_csc.shape[1]
    rc = c - np.asarray(a_csc.T @ y).ravel()
    if not np.all(np.isfinite(rc)):
        return None

    abs_a = a_csc.copy()
    abs_a.data = np.abs(abs_a.data)
    aty_abs = np.asarray(abs_a.T @ np.abs(y)).ravel()
    col_nnz = np.diff(a_csc.indptr)
    err_rc = _gamma(col_nnz + 1) * (np.abs(c) + aty_abs)

    cert_pos = rc > err_rc
    cert_neg = rc < -err_rc
    uncertain = ~(cert_pos | cert_neg)
    # FBBT-recover a finite valid box wherever the selected/enclosed side is
    # infinite (superset of the legacy trigger: uncertain columns need BOTH
    # sides). FBBT bounds still contain the feasible set, so g stays ≤ p*.
    need = (
        (cert_pos & ~np.isfinite(lb))
        | (cert_neg & ~np.isfinite(ub))
        | (uncertain & ~(np.isfinite(lb) & np.isfinite(ub)))
    )
    if need.any():
        lb, ub = _fbbt_eq_bounds(a_csc, np.asarray(b, dtype=np.float64), lb, ub)

    term = np.zeros_like(rc)
    err_term = np.zeros_like(rc)
    term[cert_pos] = rc[cert_pos] * lb[cert_pos]
    term[cert_neg] = rc[cert_neg] * ub[cert_neg]
    # Certain-sign columns: |true term − computed| ≤ E_k·|side| + u·|computed|.
    side = np.zeros_like(rc)
    side[cert_pos] = lb[cert_pos]
    side[cert_neg] = ub[cert_neg]
    cert = cert_pos | cert_neg
    err_term[cert] = err_rc[cert] * np.abs(side[cert]) + _U64 * np.abs(term[cert])
    if uncertain.any():
        # Interval-corner enclosure of min_{z∈box} rc_true·z over rc_true ∈
        # [rc−E, rc+E]. np.minimum propagates the −inf of an unbounded side.
        rl, rh = rc[uncertain] - err_rc[uncertain], rc[uncertain] + err_rc[uncertain]
        lo_u, hi_u = lb[uncertain], ub[uncertain]
        with np.errstate(invalid="ignore"):  # 0·±inf → nan, handled below
            corners = np.minimum(np.minimum(rl * lo_u, rl * hi_u), np.minimum(rh * lo_u, rh * hi_u))
        # 0·±inf = nan in IEEE: an exact-zero interval edge on an infinite side
        # bounds a term that is exactly 0 from that corner; treat nan as that
        # corner not binding only when the WHOLE interval is the point 0.
        point_zero = (rl == 0.0) & (rh == 0.0)
        corners = np.where(point_zero, 0.0, corners)
        if not np.all(np.isfinite(corners)):
            return None
        term[uncertain] = corners
        err_term[uncertain] = 2.0 * _U64 * np.abs(corners)
    if not np.all(np.isfinite(term)):
        return None

    b64 = np.asarray(b, dtype=np.float64)
    by = float(b64 @ y)
    s = float(term.sum())
    g = by + s
    if not np.isfinite(g):
        return None
    margin = (
        float(err_term.sum())
        + float(_gamma(max(n, 1)) * np.abs(term).sum())
        + float(_gamma(y.size + 1) * (np.abs(b64) * np.abs(y)).sum())
        + 4.0 * _U64 * (abs(by) + abs(s) + abs(g))
    ) * 1.0625
    return g - margin


class LpWarmCert(NamedTuple):
    """Verified-certificate side-channel from :func:`solve_lp_warm_std`.

    * ``safe_bound`` — on an ``optimal`` solve, a Neumaier–Shcherbina safe lower
      bound computed from the simplex's own row duals: ``<=`` the true LP optimum
      at *any* conditioning, so a caller can use it as a rigorous bound without an
      independent second solve. ``None`` when unavailable.
    * ``farkas_certified`` — on an ``infeasible`` solve, ``True`` iff the
      simplex's Farkas dual-ray candidate was independently verified to prove the
      feasible set empty (a rigorous fathoming proof). ``False`` otherwise — the
      caller must then fall back rather than trust the bare verdict.
    * ``dual`` — on an ``optimal`` solve, the simplex's row-dual vector ``y`` (one
      entry per constraint row of the *standard-form* ``[A_ub | I] z = b`` system,
      so ``len(dual) == m``). ``None`` when unavailable. Additive side-channel for
      duality-based bound tightening (cert:T2.4a); it never changes the reported
      objective/bound (those are computed identically whether or not it is read).
    * ``col_status`` — on an ``optimal`` solve, the final column-status vector for
      the standard-form columns (structural first, then slacks) — the warm-start
      basis to thread into a downstream re-solve. ``None`` when unavailable.
    """

    safe_bound: Optional[float]
    farkas_certified: bool
    dual: Optional[np.ndarray] = None
    col_status: Optional[np.ndarray] = None


def _fbbt_eq_bounds(
    a_std: "object",
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    rounds: int = 3,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Feasibility-based bound tightening on the equality system ``A_std z = b``.

    Returns ``(lb, ub)`` tightened so that every derived bound is *implied* by the
    equalities plus the incoming box — i.e. the result still contains the whole
    feasible set ``{z : A_std z = b, lb <= z <= ub}``. Used to give the unbounded
    lifted/slack columns a finite, **valid** box for the Neumaier–Shcherbina safe
    bound: a superset-preserving tightening keeps ``g(y) <= p*`` sound while making
    the box-min term finite (an open side whose reduced cost selects it would
    otherwise collapse the whole bound to ``-inf``).

    Each equality ``Σ_j a_ij z_j = b_i`` bounds column ``k`` two-sidedly from the
    min/max activity of the *other* columns, with an explicit per-row infinity
    tally so a single open bound still propagates (vectorised over the sparse
    matrix; the per-element Python loop is too slow for this per-solve path).

    Every derived side is widened outward by a bound on its whole floating-point
    error, ``(nnz_i + 8)·eps·(Σ|terms| + |b_i|)/|a_ij| + 8·eps·|side|`` -- the bound
    :func:`discopt.solvers.lp_milp_highs.fbbt_box` uses -- so it holds in exact
    arithmetic. Unwidened, ``x0 + z1 + z2 = 1e16`` with ``z1 <= 1e16, z2 <= 1``
    derived ``x0 >= 0`` (exact: ``-1``): the activity sum absorbed ``z2``, and the NS
    bound and the Farkas check built on that box were above the optimum / proved a
    feasible system infeasible (#1956 sweep).
    """
    coo = sp.csr_matrix(a_std).tocoo()
    rows = coo.row
    cols = coo.col
    vals = coo.data
    n_rows = coo.shape[0]
    lb = np.array(lb, dtype=np.float64)
    ub = np.array(ub, dtype=np.float64)
    if vals.size == 0:
        return lb, ub
    pos = vals > 0.0
    b_r = b[rows]
    eps = float(np.finfo(np.float64).eps)
    slack_r = (np.bincount(rows, minlength=n_rows)[rows] + 8.0) * eps
    absb_r = np.abs(b_r)
    absa = np.abs(vals)

    for _ in range(rounds):
        # Min activity uses lb where coeff>0, ub where coeff<0; max activity swaps.
        min_used = np.where(pos, lb[cols], ub[cols])
        max_used = np.where(pos, ub[cols], lb[cols])
        min_term = vals * min_used  # may be -inf
        max_term = vals * max_used  # may be +inf
        min_inf = ~np.isfinite(min_term)
        max_inf = ~np.isfinite(max_term)
        n_min_inf = np.zeros(n_rows)
        np.add.at(n_min_inf, rows, min_inf.astype(np.float64))
        n_max_inf = np.zeros(n_rows)
        np.add.at(n_max_inf, rows, max_inf.astype(np.float64))
        sum_min = np.zeros(n_rows)
        np.add.at(sum_min, rows, np.where(min_inf, 0.0, min_term))
        sum_max = np.zeros(n_rows)
        np.add.at(sum_max, rows, np.where(max_inf, 0.0, max_term))
        mag_min = np.zeros(n_rows)
        np.add.at(mag_min, rows, np.abs(np.where(min_inf, 0.0, min_term)))
        mag_max = np.zeros(n_rows)
        np.add.at(mag_max, rows, np.abs(np.where(max_inf, 0.0, max_term)))
        # Activity of the row excluding column j (finite iff every *other* term is).
        minrest_finite = (n_min_inf[rows] - min_inf.astype(np.float64)) == 0
        maxrest_finite = (n_max_inf[rows] - max_inf.astype(np.float64)) == 0
        minrest = sum_min[rows] - np.where(min_inf, 0.0, min_term)
        maxrest = sum_max[rows] - np.where(max_inf, 0.0, max_term)
        # z_j = (b_i - rest)/a_ij; the rest-interval endpoints give z_j's bounds.
        # The quotient is computed densely over every stored coefficient, so on the
        # ill-conditioned narrow/RLT boxes this runs on (coefficient spreads of ~1e26
        # over ~1e-300 denormals — the same class as milp_relaxation.py's Stage-1B
        # guard, #732) a handful of entries overflow to inf / divide by a denormal /
        # go nan. Those results are rigorously discarded below by the ``*_valid`` mask
        # AND the ``np.isfinite`` filter, so the transient inf/nan never reaches a
        # bound — suppress the spurious RuntimeWarnings without changing any value
        # (bound-neutral by construction; the arithmetic is byte-identical).
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            from_max = (b_r - maxrest) / vals
            from_min = (b_r - minrest) / vals
            err_max = slack_r * (mag_max[rows] + absb_r) / absa + 8.0 * eps * np.abs(from_max)
            err_min = slack_r * (mag_min[rows] + absb_r) / absa + 8.0 * eps * np.abs(from_min)
            lo_cand = np.where(pos, from_max - err_max, from_min - err_min)
            hi_cand = np.where(pos, from_min + err_min, from_max + err_max)
        lo_valid = np.where(pos, maxrest_finite, minrest_finite)
        hi_valid = np.where(pos, minrest_finite, maxrest_finite)

        # #1656: a derived bound never passes the column's OPPOSITE bound. When the
        # feasible set is non-empty, exact FBBT cannot cross, so a float crossing is
        # rounding and the opposite bound is the value it rounds to (measured on the
        # corpus: ex1221/ex1225 cross by 4e-11..3e-10). Uncapped, a crossing fed back
        # into the next round and diverged: on a Haverly child box whose rows were
        # inconsistent by 2.9e-8, a column came back with lower bound 6.9e23 over an
        # upper bound of 0, and the NS bound built on it was +1.7e53.
        new_lo = np.full(lb.shape[0], -np.inf)
        sel = lo_valid & np.isfinite(lo_cand)
        if sel.any():
            np.maximum.at(new_lo, cols[sel], lo_cand[sel])
        cand_lo = np.minimum(new_lo, ub)
        upd_lo = cand_lo > lb + tol
        if upd_lo.any():
            lb = np.where(upd_lo, cand_lo, lb)

        new_hi = np.full(ub.shape[0], np.inf)
        sel = hi_valid & np.isfinite(hi_cand)
        if sel.any():
            np.minimum.at(new_hi, cols[sel], hi_cand[sel])
        cand_hi = np.maximum(new_hi, lb)
        upd_hi = cand_hi < ub - tol
        if upd_hi.any():
            ub = np.where(upd_hi, cand_hi, ub)

        if not (upd_lo.any() or upd_hi.any()):
            break
    return lb, ub


def rigorous_ns_bound_std(
    y: np.ndarray,
    c: np.ndarray,
    a_std,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> Optional[float]:
    """A float **proved** ``<= g(y) = bᵀy + Σ_k min_{z_k∈[lb_k,ub_k]} (c − Aᵀy)_k z_k``,
    or ``None`` when no proof is available (a reduced cost whose enclosure can take
    the sign that rides an open side, or overflow).

    The Rust ``ns_safe_bound_csc_py`` (#1956) accumulates every reduced cost in an
    enclosed double-double and rounds each box term down. The float64 evaluations in
    :func:`_safe_lp_lower_bound_std` and ``obbt._ns_safe_lp_lower_bound`` cannot be
    rescued by a relative margin: a reduced cost that cancels below one ulp of
    ``(Aᵀy)_k`` rounds to ``0`` and drops its ``rc·bound`` term, an error unbounded
    relative to the margin's scale. Callers take the minimum of this and their own
    value, so this can only lower a bound.
    """
    from discopt._rust import ns_safe_bound_csc_py

    a = sp.csc_matrix(a_std)
    m, n = a.shape
    g = ns_safe_bound_csc_py(
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(c, dtype=np.float64),
        m,
        n,
        np.ascontiguousarray(a.indptr, dtype=np.int64),
        np.ascontiguousarray(a.indices, dtype=np.int64),
        np.ascontiguousarray(a.data, dtype=np.float64),
        np.ascontiguousarray(b, dtype=np.float64),
        np.ascontiguousarray(lb, dtype=np.float64),
        np.ascontiguousarray(ub, dtype=np.float64),
    )
    return None if g is None or not np.isfinite(g) else float(g)


def _safe_lp_lower_bound_std(
    y: np.ndarray,
    c: np.ndarray,
    a_std: np.ndarray,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> Optional[float]:
    """Neumaier–Shcherbina safe lower bound on ``min cᵀz s.t. A z = b, lb<=z<=ub``
    from *free-sign* equality multipliers ``y`` (length m).

    Weak duality gives, for ANY ``y``,

        g(y) = bᵀy + Σ_k min_{z_k∈[lb_k,ub_k]} (c − Aᵀy)_k z_k  ≤  min cᵀz,

    so ``g(y)`` is a valid lower bound regardless of how ``y`` was obtained — it
    stays sound even when an ill-conditioned basis makes the reported vertex
    objective drift *above* the true optimum (the nvs22 false-certificate class).
    The float64 value minus a magnitude-scaled margin is capped by the enclosed
    :func:`rigorous_ns_bound_std` on the same box: the margin alone does not cover a
    reduced cost that cancels to ``0`` in float64 (#1956 sweep). Returns ``None``
    when no usable (finite) or no proved bound exists (e.g. an unbounded box term)."""
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0 or not np.all(np.isfinite(y)):
        return None
    # Map the ±1e20 sentinels to true infinities so an infinite box side with a
    # nonzero reduced cost yields −inf (an unusable bound → None), not a spurious
    # large-finite contribution.
    lb = np.where(np.asarray(lb, dtype=np.float64) <= -_INF, -np.inf, lb)
    ub = np.where(np.asarray(ub, dtype=np.float64) >= _INF, np.inf, ub)
    c = np.asarray(c, dtype=np.float64)
    at_y = a_std.T @ y if not sp.issparse(a_std) else (a_std.T @ y)
    rc = c - np.asarray(at_y).ravel()
    pos = rc > 0.0
    neg = rc < 0.0
    # A box-min term is -inf when the reduced cost selects an open side. The
    # lifted relaxation's objective-epigraph / sqrt-/division-lift aux columns and
    # the row slacks carry +/-inf bounds, and a roundoff-flipped tiny reduced cost
    # on such a column would otherwise collapse the whole safe bound to -inf (the
    # nvs05/nvs22/st_e36/chance root-bound drop). Recover a finite, *valid* box for
    # exactly those columns by feasibility-based bound tightening: FBBT bounds still
    # contain the feasible set, so g(y) stays <= p* (sound) while becoming finite.
    # Gated on actually needing it, so well-bounded LPs keep the cheap path.
    if (pos & ~np.isfinite(lb)).any() or (neg & ~np.isfinite(ub)).any():
        # The FBBT box is widened outward by its own rounding error (see
        # ``_fbbt_eq_bounds``). A comment here used to say no widening was needed
        # because ``margin`` dominates it; it does not -- an absorbed term in the
        # activity sum is lost entirely, not by an ulp (#1956 sweep).
        lb, ub = _fbbt_eq_bounds(a_std, np.asarray(b, dtype=np.float64), lb, ub)
    # min_{z_k∈[lb,ub]} rc_k z_k = lb_k if rc_k>0, ub_k if rc_k<0, else 0 (the
    # rc_k==0 case contributes 0 even when that bound is infinite).
    contrib = np.zeros_like(rc)
    contrib[pos] = rc[pos] * lb[pos]
    contrib[neg] = rc[neg] * ub[neg]
    # Any term still open after FBBT (a genuinely unbounded selected side) leaves
    # no usable bound — abstain rather than return a spurious value.
    if not np.all(np.isfinite(contrib)):
        return None
    by = float(np.asarray(b, dtype=np.float64) @ y)
    g = by + float(contrib.sum())
    if not np.isfinite(g):
        return None
    margin = _NS_MARGIN_REL * (1.0 + abs(by) + float(np.abs(contrib).sum()))
    proved = rigorous_ns_bound_std(y, c, a_std, b, lb, ub)
    if proved is None:
        return None
    return min(g - margin, proved)


def _safe_lp_lower_bound(
    y: np.ndarray,
    c: np.ndarray,
    a_std,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> Optional[float]:
    """Dispatch to the sharp-margin NS evaluation when ``ns_sharp_margin`` is on
    (#309), else the legacy flat-margin one. Both are rigorous lower bounds; the
    sharp one is tighter and additionally abstains on sign-uncertain columns
    with an unbounded side (see :func:`_safe_lp_lower_bound_sharp`)."""
    from discopt.solver_tuning import current as _tuning_current

    if _tuning_current().ns_sharp_margin:
        return _safe_lp_lower_bound_sharp(y, c, a_std, b, lb, ub)
    return _safe_lp_lower_bound_std(y, c, a_std, b, lb, ub)


#: Largest basis the verified-basis-dual bound (:func:`_safe_lp_lower_bound_basis`)
#: will factor densely. It runs only after the NS bound has abstained, and its cost
#: is one dense ``m×m`` inverse plus an ``m×m`` product (O(m³)); above this size it
#: abstains instead, exactly as before it existed.
_BASIS_VERIFY_MAX_M = 400

#: Outcome of the safe-bound step on every in-house ``optimal`` solve that goes
#: through :func:`solve_lp_warm_std` (#1595). Keys: ``ns`` (the dispatched NS bound
#: certified it), ``basis_verified`` (NS abstained; the verified-basis-dual bound
#: certified it), ``declined`` (no rigorous bound — the solve is reported unproven
#: and the caller falls back). Diagnostic only: nothing reads it back, so no bound
#: depends on it. It exists so the #1595 Layer-2 decline rate is measurable.
SAFE_BOUND_OUTCOMES: "collections.Counter[str]" = collections.Counter()


def _safe_lp_lower_bound_basis(
    y: np.ndarray,
    c: np.ndarray,
    a_std,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    col_status: np.ndarray,
) -> Optional[float]:
    """Weak-duality bound at the *exact* dual of the final basis (#1595).

    The NS bound (:func:`_safe_lp_lower_bound_sharp`) abstains when a column with
    an open side has a reduced cost that is zero only up to rounding. For a
    *basic* column that is the normal case: the simplex sets ``rc_k = 0`` by
    construction, but ``c_k − A_kᵀŷ`` evaluated in float64 is only known to within
    ``E_k``, and ``E_k·∞`` is ``−∞``. Measured on the #1597 random-LP panel, every
    abstention on an ``optimal`` solve was of this kind (a basic free or one-sided
    open column); the old code published the raw objective there, the #1595 fix
    reports no bound.

    This bound evaluates weak duality at the exact ``y* = B⁻ᵀ c_B`` instead of at
    the float ``ŷ``. At ``y*`` every basic column's reduced cost is *exactly* zero,
    so it contributes exactly 0 whatever its box. ``y*`` is not computed; it is
    enclosed: with ``R ≈ (Bᵀ)⁻¹`` and ``‖I − R Bᵀ‖∞ ≤ α < 1`` (evaluated with
    Higham's ``γ`` error terms), ``‖y* − ŷ‖∞ ≤ ‖R r‖∞ / (1 − α)`` for the residual
    ``r = c_B − Bᵀŷ``, since ``(R Bᵀ)⁻¹`` exists with norm ``≤ 1/(1 − α)`` (the
    standard approximate-inverse verification, Neumaier 1990, *Interval Methods
    for Systems of Equations*). Every non-basic reduced cost then lies in an interval of
    radius ``E_k + δ·Σ_i|a_ik|`` and is enclosed by box corners exactly as in the
    sharp bound; ``bᵀy*`` is bounded below by ``bᵀŷ − δ‖b‖₁``. The result is
    ``≤ g(y*) ≤ p*`` — rigorous at any conditioning, never a tolerance.

    Abstains (``None``) when the status vector does not hold exactly ``m`` basic
    columns, when ``m`` exceeds :data:`_BASIS_VERIFY_MAX_M`, when the basis is
    singular in float64 or too ill-conditioned for ``α < 1/2``, or when a
    *non-basic* column is sign-uncertain on a side FBBT cannot close.
    """
    y = np.asarray(y, dtype=np.float64)
    m = y.size
    if m == 0 or m > _BASIS_VERIFY_MAX_M or not np.all(np.isfinite(y)):
        return None
    col_status = np.asarray(col_status)
    basic = np.flatnonzero(col_status == 1)
    if basic.size != m:
        return None
    lb = np.where(np.asarray(lb, dtype=np.float64) <= -_INF, -np.inf, lb)
    ub = np.where(np.asarray(ub, dtype=np.float64) >= _INF, np.inf, ub)
    c = np.asarray(c, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    a_csc = a_std if sp.issparse(a_std) else sp.csc_matrix(np.asarray(a_std, dtype=np.float64))
    a_csc = a_csc.tocsc()
    n = a_csc.shape[1]

    mt = np.asarray(a_csc[:, basic].toarray(), dtype=np.float64).T  # Bᵀ, m×m
    if not np.all(np.isfinite(mt)):
        return None
    try:
        r_inv = np.linalg.inv(mt)
    except np.linalg.LinAlgError:
        # A singular float basis has no enclosure to verify: abstain (the caller
        # counts it as ``declined``), as the NS bound did.
        return None
    if not np.all(np.isfinite(r_inv)):
        return None
    c_b = c[basic]
    abs_mt = np.abs(mt)
    abs_r = np.abs(r_inv)
    g_m = float(_gamma(m + 2))
    # One refinement step only moves the centre; any centre is valid.
    y = y + r_inv @ (c_b - mt @ y)
    if not np.all(np.isfinite(y)):
        return None
    # ‖I − R Bᵀ‖∞ with the forward error of R·Bᵀ (length-m dot products) and the
    # subtraction from I folded into γ_{m+2}.
    e_hat = np.eye(m) - r_inv @ mt
    e_err = g_m * (abs_r @ abs_mt + np.eye(m))
    alpha = float(np.max((np.abs(e_hat) + e_err).sum(axis=1))) * (1.0 + g_m) * 1.0625
    if not (alpha < 0.5):
        return None
    # Residual r = c_B − Bᵀŷ: computed value ± its forward-error bound.
    r_hat = c_b - mt @ y
    r_err = g_m * (np.abs(c_b) + abs_mt @ np.abs(y))
    delta = float(np.max(abs_r @ (np.abs(r_hat) + r_err))) * (1.0 + g_m) / (1.0 - alpha) * 1.0625
    if not np.isfinite(delta):
        return None

    rc = c - np.asarray(a_csc.T @ y).ravel()
    abs_a = a_csc.copy()
    abs_a.data = np.abs(abs_a.data)
    aty_abs = np.asarray(abs_a.T @ np.abs(y)).ravel()
    col_abs = np.asarray(abs_a.sum(axis=0)).ravel()
    col_nnz = np.diff(a_csc.indptr)
    rad = (_gamma(col_nnz + 1) * (np.abs(c) + aty_abs) + delta * col_abs) * (
        1.0 + _gamma(col_nnz + 2)
    )
    if not (np.all(np.isfinite(rc)) and np.all(np.isfinite(rad))):
        return None

    nonbasic = np.ones(n, dtype=bool)
    nonbasic[basic] = False
    cert_pos = nonbasic & (rc > rad)
    cert_neg = nonbasic & (rc < -rad)
    uncertain = nonbasic & ~(cert_pos | cert_neg)
    need = (
        (cert_pos & ~np.isfinite(lb))
        | (cert_neg & ~np.isfinite(ub))
        | (uncertain & ~(np.isfinite(lb) & np.isfinite(ub)))
    )
    if need.any():
        lb, ub = _fbbt_eq_bounds(a_csc, b64, lb, ub)

    # Basic columns: rc(y*) = 0 exactly, so their term is exactly 0.
    term = np.zeros(n)
    err_term = np.zeros(n)
    term[cert_pos] = rc[cert_pos] * lb[cert_pos]
    term[cert_neg] = rc[cert_neg] * ub[cert_neg]
    side = np.zeros(n)
    side[cert_pos] = lb[cert_pos]
    side[cert_neg] = ub[cert_neg]
    cert = cert_pos | cert_neg
    err_term[cert] = rad[cert] * np.abs(side[cert]) + _U64 * np.abs(term[cert])
    if uncertain.any():
        rl, rh = rc[uncertain] - rad[uncertain], rc[uncertain] + rad[uncertain]
        lo_u, hi_u = lb[uncertain], ub[uncertain]
        with np.errstate(invalid="ignore"):  # 0·±inf → nan, handled below
            corners = np.minimum(np.minimum(rl * lo_u, rl * hi_u), np.minimum(rh * lo_u, rh * hi_u))
        corners = np.where((rl == 0.0) & (rh == 0.0), 0.0, corners)
        if not np.all(np.isfinite(corners)):
            return None
        term[uncertain] = corners
        err_term[uncertain] = 2.0 * _U64 * np.abs(corners)
    if not np.all(np.isfinite(term)):
        return None

    by = float(b64 @ y)
    s = float(term.sum())
    g = by + s
    b_l1 = float(np.abs(b64).sum())
    margin = (
        float(err_term.sum())
        + float(_gamma(max(n, 1)) * np.abs(term).sum())
        + float(_gamma(m + 1) * (np.abs(b64) * np.abs(y)).sum())
        + delta * b_l1 * (1.0 + float(_gamma(m + 1)))
        + 4.0 * _U64 * (abs(by) + abs(s) + abs(g))
    ) * 1.0625
    out = g - margin
    return out if np.isfinite(out) else None


# #671: geometric RHS-regularization schedule for the numerical-failure refinement.
# A small ``tau`` moves the ill-conditioned relaxation off its near-singular
# optimal configuration so the in-house simplex can certify the neighbour and
# return a good dual; too-small ``tau`` stays singular (drifted dual), too-large
# loosens the relaxation. Sweeping several orders and taking the *max* NS bound is
# rigorously safe (max of valid lower bounds) and robust to where the usable window
# sits for a given instance. Absolute perturbation, matching the measured hda sweet
# spot (~3e-3; docs/dev/issue-671-gsw-iterative-refinement-2026-07-18.md).
_REFINE_TAUS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def _refined_safe_bound_regularized(
    solve_lp_warm_csc_py,
    c_std: np.ndarray,
    a_std,
    b_vec: np.ndarray,
    lb_std: np.ndarray,
    ub_std: np.ndarray,
    m: int,
    n: int,
    *,
    time_limit: Optional[float] = None,
) -> Optional[float]:
    """#671 tight dual bound for a numerically-failed node LP, in-house only.

    Re-solve ``[A|I] z = b + tau`` for each ``tau`` in :data:`_REFINE_TAUS` with the
    in-house simplex, and for every recovered dual evaluate the Neumaier–Shcherbina
    safe bound against the **original** ``b_vec`` (never ``b+tau``). ``g(y)`` is a
    valid lower bound for *any* ``y`` (weak duality), so the regularization affects
    only the *tightness* of the recovered dual, never the *soundness* of the bound.
    Returns the **max** over the sweep (the tightest sound bound), or ``None`` if no
    tau yielded a usable dual — in which case the caller keeps candidate A's
    drifted-dual bound. Never returns a value above the true optimum.
    """
    indptr = np.ascontiguousarray(a_std.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(a_std.indices, dtype=np.int64)
    data = np.ascontiguousarray(a_std.data, dtype=np.float64)
    c_c = np.ascontiguousarray(c_std)
    lb_c = np.ascontiguousarray(lb_std)
    ub_c = np.ascontiguousarray(ub_std)
    best: Optional[float] = None
    # ``time_limit`` is the budget of the ONE node LP this sweep is recovering a bound
    # for, so spend it across the whole sweep rather than handing each of the seven
    # perturbations a fresh copy (which would multiply the caller's budget by 7).
    _deadline = None if time_limit is None else time.perf_counter() + max(0.0, time_limit)
    for tau in _REFINE_TAUS:
        _remaining = None if _deadline is None else max(0.0, _deadline - time.perf_counter())
        if _remaining == 0.0:
            break
        b_reg = np.ascontiguousarray(b_vec + tau)
        try:
            with _timing.charge("rust"):
                _status, _x, _obj, _iters, _cs, _bv, dual, _ray = solve_lp_warm_csc_py(
                    c_c,
                    m,
                    n + m,
                    indptr,
                    indices,
                    data,
                    b_reg,
                    lb_c,
                    ub_c,
                    None,
                    None,
                    time_limit_s=_remaining,
                )
        except Exception as exc:  # noqa: BLE001 - the next perturbation is tried instead
            logger.debug(
                "dual-bound refinement LP failed at tau=%g: %s: %s", tau, type(exc).__name__, exc
            )
            continue
        if dual is None or not np.size(dual):
            continue
        g = _safe_lp_lower_bound(
            np.asarray(dual, dtype=np.float64), c_std, a_std, b_vec, lb_std, ub_std
        )
        if g is not None and np.isfinite(g) and (best is None or g > best):
            best = float(g)
    return best


def _cold_dual_start_enabled() -> bool:
    """``DISCOPT_LP_COLD_DUAL_START`` — use the dual slack start on a cold,
    deadline-free pure LP too. Resolved per call so a test can set the env var."""
    from discopt.solver_tuning import current as _tuning_current

    return bool(_tuning_current().lp_cold_dual_start)


def _cold_dual_repair_enabled() -> bool:
    """``DISCOPT_LP_COLD_DUAL_REPAIR`` (**default ON** since #2427; ``=0`` opts out):
    two changes to :func:`solve_lp_warm_std` that are only useful together.

    * A cold solve that would run the cold primal (no start basis and no deadline;
      a deadline already starts the dual from the slack basis, #928) runs it under a
      2,000-pivot cap (``_cold_primal_pivot_cap``) and, at that cap, is re-solved by
      the pure-LP route's equilibrated cold dual plus an unscaled warm clean-up.
    * That solve, and every warm solve from its basis (``_ColdDualBasis``), gets
      :func:`_ns_dual_repair` when its certified bound trails its objective, and
      keeps the higher of the two bounds.

    The cold dual alone was retired in PR #2425 (``DISCOPT_LP_WARM_STD_COLD_DUAL``,
    highs-mip-replacement-plan 8.30): its duals carry noise that the NS bound
    multiplies by implied boxes of 1e9, so its certified bounds were looser. The
    repair recovers that bound (8.31). hda's root through ``MccormickLPRelaxer``:
    25.8 s / -7062.8463598416 off, 2.6 s / -7062.8463597884 on.

    Graduated by owner decision (2026-12-04): the section-5 panel (74 .nl, 20 s) was
    cert-clean and neutral, and a probe showed it fired on 0 of the 74 full solves,
    since every ``Model.solve`` passes a deadline. It changes deadline-free calls
    only (direct relaxer and root-LP calls, such as the claim-baseline gate).
    Resolved per call so a test can set the env var."""
    return os.environ.get("DISCOPT_LP_COLD_DUAL_REPAIR", "1") != "0"


def _cold_primal_pivot_cap(n: int, m: int) -> int:
    """Pivot cap for a cold solve under ``DISCOPT_LP_COLD_DUAL_REPAIR`` before it
    falls to the cold dual. A fixed 2,000: HiGHS solves hda's root LP (3,076 rows) in
    1,348 iterations and the cold dual in 1,379, so a cold primal still running at
    2,000 is already slower than either whole solve (it ran 51k-178k there). The cap
    bounds each of the engine's internal attempts, not their sum: on hda's root LP a
    cap of 12,669 still spent 6.0 s reaching ``numerical``, 2,000 spends 1.4 s
    (measured). A work count, not a clock, so the diversion is deterministic."""
    del n, m
    return 2000


class _ColdDualBasis(tuple):
    """An ``out_basis`` from ``solve_lp_warm_std`` whose lineage starts at a cold-dual
    diversion (``DISCOPT_LP_COLD_DUAL_REPAIR``). The type is the marker: a warm solve
    from such a basis gets :func:`_ns_dual_repair` and returns the marker again, so
    the repair runs only where the cold dual's noisy duals can reach. On nvs05,
    repairing every solve with a bound gap cost 13% wall (28 repairs, an identical
    tree). A caller that rebuilds the tuple drops the marker; that only skips the
    repair, so the bound stays rigorous."""

    __slots__ = ()


#: How often ``DISCOPT_LP_COLD_DUAL_REPAIR`` sent a cold solve to the cold dual,
#: keyed by the capped solve's exit status. Diagnostic only (proves the path fired).
COLD_DUAL_DIVERSIONS: "collections.Counter[str]" = collections.Counter()


#: :func:`_ns_dual_repair` parameters. A reduced cost below ``_REPAIR_NOISE`` in
#: magnitude may be rounding noise; a column whose implied box is wider than
#: ``_REPAIR_WIDE`` links the rows it appears in, because noise on it is what the
#: NS bound multiplies by that width. Measured on hda's root LP (#2427): the loss
#: sits on a chain of 1e4..9e9-wide columns two rows deep.
_REPAIR_NOISE = 1e-6
_REPAIR_WIDE = 1e6
_REPAIR_DEPTH = 3
_REPAIR_ROUNDS = 4
_REPAIR_MAX_ROWS = 2000
_REPAIR_BOX = 1e3
#: Repair only when the certified bound trails the vertex value by more than this
#: (relative): each repair costs an FBBT pass and a small LP (0.02-0.06 s measured).
_REPAIR_MIN_GAP = 1e-6


def _ns_dual_repair_step(y, c, a_csc, a_csr, b, flb, fub, obj):
    """One local repair of the row duals ``y`` (see :func:`_ns_dual_repair`).

    Returns a candidate ``y + delta`` or ``None``. Nothing here needs to be exact:
    the caller re-evaluates the candidate with the rigorous NS bound."""
    from discopt._rust import solve_lp_warm_csc_py

    d = c - np.asarray(a_csc.T @ y).ravel()
    with np.errstate(invalid="ignore"):
        width = fub - flb
        pot = np.nan_to_num(np.abs(d) * width, nan=0.0, posinf=1e300)
    scale = 1e-12 * max(1.0, abs(obj))
    seed = np.flatnonzero((np.abs(d) < _REPAIR_NOISE) & (pot > scale))
    if seed.size == 0:
        return None
    wide = np.nan_to_num(width, nan=np.inf) > _REPAIR_WIDE
    rows: set[int] = set()
    frontier = set(int(j) for j in seed)
    seen = set(frontier)
    for _ in range(_REPAIR_DEPTH):
        new_rows: set[int] = set()
        for j in frontier:
            new_rows.update(int(i) for i in a_csc.indices[a_csc.indptr[j] : a_csc.indptr[j + 1]])
        new_rows -= rows
        rows |= new_rows
        if len(rows) > _REPAIR_MAX_ROWS:
            return None
        nxt: set[int] = set()
        for i in new_rows:
            for jj in a_csr.indices[a_csr.indptr[i] : a_csr.indptr[i + 1]]:
                jj = int(jj)
                if jj not in seen and wide[jj]:
                    nxt.add(jj)
        seen |= nxt
        frontier = nxt
        if not frontier:
            break
    r_idx = np.array(sorted(rows), dtype=np.int64)
    cols = np.unique(a_csr[r_idx].indices)
    dj = np.abs(d[cols])
    dj = dj[dj < _REPAIR_NOISE]
    sigma = float(dj.max()) if dj.size and dj.max() > 0 else 0.0
    if sigma <= 0.0:
        return None
    # g(y + sigma*u) restricted to the touched columns J:
    #   max  sigma*b_R.u + sum_j t_j
    #   s.t. t_j <= (d_j - sigma*a_j.u) * side   for each finite side of column j
    #        d_j - sigma*a_j.u >= 0 (<= 0)       where the upper (lower) side is open
    #        |u| <= _REPAIR_BOX
    aj = a_csc[r_idx][:, cols].T.tocsr()  # |J| x |R|: rows give a_j restricted to R
    lo, hi = flb[cols], fub[cols]
    has_t = np.isfinite(lo) | np.isfinite(hi)
    t_of = -np.ones(cols.size, dtype=np.int64)
    t_of[has_t] = np.arange(int(has_t.sum()))
    n_u, n_t = r_idx.size, int(has_t.sum())
    blocks, rhs = [], []
    for side in (lo, hi):
        fin = np.isfinite(side)
        if not fin.any():
            continue
        k = np.flatnonzero(fin)
        u_part = sp.diags(sigma * side[k]) @ aj[k]
        t_part = sp.csr_matrix((np.ones(k.size), (np.arange(k.size), t_of[k])), shape=(k.size, n_t))
        blocks.append(sp.hstack([u_part, t_part]))
        rhs.append(d[cols][k] * side[k])
    for open_side, sign in ((~np.isfinite(hi), 1.0), (~np.isfinite(lo), -1.0)):
        if not open_side.any():
            continue
        k = np.flatnonzero(open_side)
        blocks.append(sp.hstack([sign * sigma * aj[k], sp.csr_matrix((k.size, n_t))]))
        rhs.append(sign * d[cols][k])
    if not blocks:
        return None
    big = sp.vstack(blocks).tocsc()
    rhs_v = np.concatenate(rhs)
    mk = big.shape[0]
    nv = n_u + n_t
    a_rep = sp.hstack([big, sp.identity(mk, format="csc")], format="csc").tocsc()
    c_rep = np.concatenate([-sigma * b[r_idx], -np.ones(n_t), np.zeros(mk)])
    lb_rep = np.concatenate([np.full(n_u, -_REPAIR_BOX), np.full(n_t, -_INF), np.zeros(mk)])
    ub_rep = np.concatenate([np.full(n_u, _REPAIR_BOX), np.full(n_t, _INF), np.full(mk, _INF)])
    with _timing.charge("rust"):
        st, x_rep, *_ = solve_lp_warm_csc_py(
            np.ascontiguousarray(c_rep),
            mk,
            nv + mk,
            np.ascontiguousarray(a_rep.indptr, dtype=np.int64),
            np.ascontiguousarray(a_rep.indices, dtype=np.int64),
            np.ascontiguousarray(a_rep.data, dtype=np.float64),
            np.ascontiguousarray(rhs_v),
            np.ascontiguousarray(lb_rep),
            np.ascontiguousarray(ub_rep),
            None,
            None,
        )
    if st != "optimal":
        return None
    y2 = np.array(y, dtype=np.float64, copy=True)
    y2[r_idx] += sigma * np.asarray(x_rep, dtype=np.float64)[:n_u]
    return y2


def _ns_dual_repair(
    y: np.ndarray,
    c: np.ndarray,
    a_std,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    obj: float,
) -> Optional[float]:
    """Raise the NS safe bound of an ``optimal`` solve by repairing its row duals
    locally (#2427). Returns a rigorous lower bound, or ``None`` when no candidate
    beats ``_safe_lp_lower_bound(y)``.

    The NS bound ``g(y) = b'y + sum_j min_{z_j in box} (c - A'y)_j z_j`` is valid for
    ANY ``y``. On a badly conditioned basis (hda's root: condition ~1e21) the simplex
    duals leave reduced costs of 1e-14..1e-8 with the wrong sign on columns whose
    implied box is 1e4..9e9 wide, and ``g`` loses their product: 0.0997 on hda's root
    LP, which neither a tighter-tolerance re-solve nor extended-precision refinement
    of ``B'y = c_B`` recovers (the noise is exact for that basis). Zeroing one bad
    reduced cost moves the loss to the next wide column in its row, so this solves a
    small LP over the rows linked to the noisy columns through wide columns:
    ``max g(y + delta)`` with ``delta`` supported on those rows, and keeps the result
    only when the rigorous NS evaluation of ``y + delta`` is higher. Measured on
    hda's root LP: -7062.945890 -> -7062.846359789 (the LP optimum is about
    -7062.846359), 38+43 repair rows, 0.02-0.06 s.

    Soundness does not depend on this LP: every candidate goes through
    :func:`_safe_lp_lower_bound`, which is valid for any multiplier vector."""
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0 or not np.all(np.isfinite(y)):
        return None
    a_csc = a_std.tocsc() if sp.issparse(a_std) else sp.csc_matrix(np.asarray(a_std))
    a_csr = a_csc.tocsr()
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    lbi = np.where(np.asarray(lb, dtype=np.float64) <= -_INF, -np.inf, lb)
    ubi = np.where(np.asarray(ub, dtype=np.float64) >= _INF, np.inf, ub)
    flb, fub = _fbbt_eq_bounds(a_csc, b, lbi, ubi)
    best = _safe_lp_lower_bound(y, c, a_csc, b, lb, ub)
    found: Optional[float] = None
    for _ in range(_REPAIR_ROUNDS):
        cand = _ns_dual_repair_step(y, c, a_csc, a_csr, b, flb, fub, obj)
        if cand is None:
            break
        g = _safe_lp_lower_bound(cand, c, a_csc, b, lb, ub)
        if g is None or not np.isfinite(g) or (best is not None and g <= best):
            break
        best = found = float(g)
        y = cand
    return found


def _dual_start_slack_basis(
    c_arr: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    m: int,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Sign-matched slack start basis for a deadline-carrying COLD pure-LP solve
    (#928), or ``None`` when it is not dual-feasible.

    Slacks basic (``B = I``, so ``y = B⁻ᵀc_B = 0`` and every reduced cost is
    ``c_j``), each structural column nonbasic at the bound its objective sign
    selects (``c_j > 0`` → lower, ``c_j < 0`` → upper, ``c_j = 0`` → lower). That
    basis is dual-feasible exactly when every selected side is finite, which this
    checks; the Rust ``PreparedDual::prepare`` re-verifies the same precondition
    exactly, so an accepted basis here can never make the engine converge wrong.

    Why: the primal simplex proves NO usable lower bound mid-run — on the hda
    separated-relaxation LP the floor recovered from a deadline-cut cold primal
    was -141697 at *any* deadline fraction (15/40/75% of the full solve) against
    an optimum of -64473. The dual simplex maintains dual feasibility, so its
    dual objective is a monotone anytime lower bound and a deadline exit banks
    the best bound proved so far. That is why a finite ``time_limit`` engages it.

    A cold solve with **no** deadline engages it only under
    ``DISCOPT_LP_COLD_DUAL_START`` (default OFF, so the historical cold-primal
    path stays bit-identical by default). The reason there is speed rather than
    bankability: on equality-rich lifted relaxations — every equality reaching the
    LP layer as two opposing, always-tight ``<=`` rows — the cold primal is
    massively degenerate and stalls, exhausting ``max_iter`` on LPs this start
    solves in seconds to the same optimum. See ``SolverTuning.lp_cold_dual_start``.
    """
    if m <= 0:
        return None
    need_lb = c_arr > 0.0
    need_ub = c_arr < 0.0
    if ((need_lb & (lb <= -_INF)) | (need_ub & (ub >= _INF))).any():
        return None  # a selected side is open → dual-infeasible → keep the primal
    # #1492: a ``c_j = 0`` column is dual-feasible at EITHER side, but it must sit
    # at a FINITE one -- a nonbasic column at an infinite bound is no basic
    # solution. It used to be put at lower unconditionally; with ``lb = -inf`` (an
    # aux whose interval floor is open below, ``w = asin(x - 1)`` on ``x in [0,1]``)
    # the engine then returned ``optimal`` at -0.5 for an LP whose optimum is
    # -2.07, and ``trusted_vertex`` certified it: ``min y s.t. y >= asin(x-1) - x/2``
    # was reported optimal at -0.5 against a true -pi/2. Put it at its upper bound
    # when only that side is finite. (A FREE zero-cost column at "lower" is the
    # engine's free-nonbasic encoding and solves correctly -- measured against
    # HiGHS on both row orientations -- so it is left as it was.)
    zero_at_ub = ~need_lb & ~need_ub & (lb <= -_INF) & (ub < _INF)
    n = c_arr.shape[0]
    # Rust basis encoding: AT_LOWER=0, BASIC=1, AT_UPPER=2 (crate::lp::basis).
    col_status = np.concatenate(
        [np.where(need_ub | zero_at_ub, 2, 0).astype(np.int8), np.ones(m, dtype=np.int8)]
    )
    basic_vars = np.arange(n, n + m, dtype=np.int64)
    return col_status, basic_vars


def _farkas_certified_std(
    ray: np.ndarray,
    a_std: np.ndarray,
    b: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
) -> bool:
    """Verify a Farkas dual-ray candidate proves ``A z = b, lb<=z<=ub`` is empty.

    The system is infeasible iff some free-sign ``y`` has ``bᵀy`` exceeding the
    box-maximum of ``(Aᵀy)ᵀz`` — i.e. the ``c=0`` safe bound ``g₀(y) > 0`` (the
    margin inside :func:`_safe_lp_lower_bound_std` already makes the strict
    inequality rigorous). The simplex hands us a ray up to an overall sign, so we
    try ``±ray``; a candidate that fails to verify simply returns ``False`` and
    the caller falls back — it can never produce an unsound fathom."""
    ray = np.asarray(ray, dtype=np.float64)
    if ray.size == 0 or not np.all(np.isfinite(ray)):
        return False
    zeros_c = np.zeros(a_std.shape[1], dtype=np.float64)
    robust = _farkas_robust_margin_enabled()
    if robust:
        # #2581: prove emptiness of the box widened by the feasibility tolerance,
        # not of the exact box. See ``_farkas_widened_box``.
        w_lb, w_ub = _farkas_widened_box(a_std, b, lb, ub)
    for sign in (1.0, -1.0):
        if robust:
            g0 = _safe_lp_lower_bound(sign * ray, zeros_c, a_std, b, w_lb, w_ub)
            if g0 is not None and g0 > 0.0:
                FARKAS_OUTCOMES["certified"] += 1
                return True
            g_exact = _safe_lp_lower_bound(sign * ray, zeros_c, a_std, b, lb, ub)
            if g_exact is not None and g_exact > 0.0:
                # Exactly empty, not empty within tolerance: the verdict #2581 stops.
                FARKAS_OUTCOMES["declined_within_tolerance"] += 1
                return False
        else:
            g0 = _safe_lp_lower_bound(sign * ray, zeros_c, a_std, b, lb, ub)
            if g0 is not None and g0 > 0.0:
                FARKAS_OUTCOMES["certified"] += 1
                return True
    FARKAS_OUTCOMES["unverified"] += 1
    return False


#: Outcome of every Farkas verification (#2581). ``certified`` -- the ray proved
#: the box empty (within tolerance when ``DISCOPT_FARKAS_ROBUST_MARGIN`` is on);
#: ``declined_within_tolerance`` -- it proved the exact box empty but not the
#: widened one; ``unverified`` -- it proved neither. Diagnostic only: nothing reads
#: it back, so no verdict depends on it. It exists so a panel can show the margin
#: fired.
FARKAS_OUTCOMES: "collections.Counter[str]" = collections.Counter()


#: Relative widening a Farkas fathom must survive (#2581). Measured, not chosen by
#: taste, on the two instances where the check fires (default route, 60 s, 500
#: nodes): it must exceed the tightening round-off that empties ``maxmineig2``'s
#: node LPs (margin ~5e-9; 1e-9 leaves the root fathomed and the solve with no
#: bound), and stay well below the scale at which genuine fathoms are lost (1e-6
#: kept ``ann_fermentation_exp``'s tolerance-empty nodes open: optimal -> feasible,
#: bound -99.9464 -> -100.0381). At 1e-8 both certify, and
#: ``ann_fermentation_exp`` is node-for-node identical to the exact check.
_FARKAS_ROBUST_TOL = 1e-8


def _farkas_robust_margin_enabled() -> bool:
    """``DISCOPT_FARKAS_ROBUST_MARGIN`` -- default ON; ``=0`` verifies the exact box.

    Kept as an opt-out for A/B only (CLAUDE.md §5): the ON arm fathoms strictly
    fewer nodes than the OFF arm, never more, so it cannot add a false bound.
    """
    return os.environ.get("DISCOPT_FARKAS_ROBUST_MARGIN", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _farkas_widened_box(
    a_std, b: np.ndarray, lb: np.ndarray, ub: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The standard-form box a Farkas fathom must prove empty (#2581).

    A verified ray proves the EXACT polytope empty, which is a proof about the
    MINLP only if the node box and the relaxation rows hold every feasible point
    exactly. They hold them up to the tightening passes' round-off and up to the
    solver's feasibility tolerance: measured on MINLPLib ``maxmineig2`` (bounds of
    1e-8 beside FBBT bounds of 4.5e7), root FBBT + OBBT pinned 21 columns to
    widths below 1e-6, the node LP's exact polytope was empty by a uniform row
    relaxation of only 5.4e-9 (HiGHS, at its 1e-7 tolerance, calls it feasible),
    and the in-house simplex returned a ray with ``g0 = 8.7e-8`` that fathomed the
    root; under CPU load the solve then ended ``infeasible`` on a model whose
    optimum is 0.3955. Widening every finite column bound by
    ``tol * max(1, |bound|)`` and every row (the slack column's bound, the last
    ``m`` columns of ``[A_ub | I]``) by ``tol * max(1, |b_i|)`` keeps that ray from
    proving anything; a ray with a real margin still clears it.
    """
    tol = _FARKAS_ROBUST_TOL
    lb = np.asarray(lb, dtype=np.float64).copy()
    ub = np.asarray(ub, dtype=np.float64).copy()
    b = np.asarray(b, dtype=np.float64)
    n_cols = lb.shape[0]
    m = b.shape[0]
    fin_lo = np.isfinite(lb) & (np.abs(lb) < _INF)
    fin_hi = np.isfinite(ub) & (np.abs(ub) < _INF)
    # Each bound is padded by ITS OWN magnitude. Scaling by max(|lb|, |ub|) let the
    # 1e20 sentinel of an open side widen the finite side by 1e12, which declined
    # every certificate resting on a one-sided column.
    pad_lo = np.zeros(n_cols)
    pad_hi = np.zeros(n_cols)
    pad_lo[fin_lo] = tol * np.maximum(1.0, np.abs(lb[fin_lo]))
    pad_hi[fin_hi] = tol * np.maximum(1.0, np.abs(ub[fin_hi]))
    if 0 < m <= n_cols and a_std.shape[1] == n_cols:
        row_pad = tol * np.maximum(1.0, np.abs(b))
        pad_lo[n_cols - m :] = row_pad
        pad_hi[n_cols - m :] = row_pad
    lb[fin_lo] -= pad_lo[fin_lo]
    ub[fin_hi] += pad_hi[fin_hi]
    return lb, ub


def milp_cut_budget_enabled() -> bool:
    """Is the #1066 cut-budget escalation switched on?

    Escalating changes which cuts the root loop adds on a master the probe cannot
    close, hence that master's dual bound and node count — CLAUDE.md §5 regime 2.
    ``DISCOPT_MILP_CUT_BUDGET=0`` restores the single :data:`_LEGACY_CUT_PROFILE`
    solve exactly, and that path stays tested.

    Read per call, not cached at import, so a test can flip it without reloading
    the module, and so an A/B panel can drive both arms from one build.
    """
    raw = os.environ.get("DISCOPT_MILP_CUT_BUDGET")
    if raw is None:
        return _MILP_CUT_BUDGET_DEFAULT
    return raw.strip() != "0"


#: Node cap for the escalation probe (#1066). Measured, not chosen by taste: on
#: the captured OA masters the two classes separate cleanly by node count. Every
#: master the legacy budget closes *fast* closes well inside the cap (tls2
#: masters 0/3/6 at 241, 515 and 595 nodes, each in 0.0 s), while every master
#: that needs the strong budget was still open at 20 000 nodes (all four rsyn
#: masters). 5 000 sits ~8x above the first class and far below the second, so
#: the probe decides correctly on both while costing ~0.2 s where it escalates.
_PROBE_MAX_NODES = 5_000

#: Statuses that make a probe result final — a *proof*, not a budget cut-off.
#: Escalating past one of these would spend the strong budget re-deriving an
#: answer already certified.
_PROBE_FINAL_STATUSES = frozenset(
    {SolveStatus.OPTIMAL, SolveStatus.INFEASIBLE, SolveStatus.UNBOUNDED}
)


def _decertified() -> Optional[str]:
    """Why the last driver solve on this thread is not certified, if it says so."""
    from discopt._rust import milp_last_solve_stats

    return cast(Optional[str], (milp_last_solve_stats() or {}).get("decertified"))


def terms_unmet(res: MILPResult) -> bool:
    """Whether a :func:`solve_milp` search with ``convex_terms`` finished on a point that
    misses them (#2895). Its bound is final: more nodes cannot raise it."""
    return bool((res.callback_stats or {}).get("convex_terms_unmet"))


class _StdForm(NamedTuple):
    """The engine's standard form ``[A_ub | I] z = b``, built column-major.

    ``n`` structural columns come first, then one slack per row; ``lb``/``ub``/``c``
    are over all ``n + m`` columns. ``lp_kwargs`` carries either the pure-LP
    short-circuit or the root cut budget, both described in
    :func:`_marshal_std_form`, and is forwarded by every entry point in this
    module — so the two never diverge between the plain and lazy-cut drivers.
    """

    m: int
    n: int
    col_ptr: np.ndarray
    row_idx: np.ndarray
    vals: np.ndarray
    b: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    c: np.ndarray
    int_cols: np.ndarray
    lp_kwargs: dict


def _marshal_col_bounds(
    bounds: Optional[BoundList],
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Marshal a scipy-style ``[(lo, hi), ...]`` list into the engine's bound arrays.

    Mirrors :func:`discopt.solvers.milp_pounce.solve_milp`'s documented contract:
    ``bounds=None`` means ``(0, +inf)`` per variable, and ``None`` on one side of a
    pair means that side is open.

    An open side becomes the ``±_INF`` sentinel (``1e20``) — what the Rust LP layer
    reads as unbounded. An **explicit** ``±inf`` is passed through untouched: that
    is what every pre-#1060 caller already sent (measured: on the McCormick root-LP
    path, ``None`` never occurs and ``±inf`` does), so clamping it here would be a
    silent bound-*changing* edit riding along with a marshaling fix. It is not
    hypothetical — clamping ``hda``'s infinite bounds to ``1e20`` moves its root LP
    bound from ``-64675.2`` to ``-11308304.4``, 175x weaker, and moves ``contvar``'s
    too. Narrowing the sentinel convention is its own change under CLAUDE.md §5,
    with its own differential gate; this function only fixes ``None``.

    The previous code built these arrays with
    ``np.array([hi for _, hi in bounds], dtype=np.float64)``, which turns a ``None``
    into ``nan`` **silently**: every caller holding an open-above column (169 of the
    280 columns of the ``rsyn0840m`` LP/NLP-BB master, issue #1060) had its solve
    rejected by the #1008 NaN guard from deep inside the driver, reported against a
    standard-form column index that does not name the offending variable. NaN is
    refused here instead — loudly, and in the caller's own index space (§3).
    """
    if bounds is None:
        return np.zeros(n, dtype=np.float64), np.full(n, _INF, dtype=np.float64)
    if len(bounds) != n:
        raise ValueError(
            f"bounds has {len(bounds)} entries but c has {n} columns; "
            "one (lo, hi) pair per structural variable is required"
        )
    lb = np.empty(n, dtype=np.float64)
    ub = np.empty(n, dtype=np.float64)
    for j, (lo, hi) in enumerate(bounds):
        lo_f = -_INF if lo is None else float(lo)
        hi_f = _INF if hi is None else float(hi)
        if np.isnan(lo_f) or np.isnan(hi_f):
            raise ValueError(
                f"bounds[{j}] = ({lo!r}, {hi!r}) contains NaN; an LP bound must be "
                "finite, None, or +/-inf (NaN is read as both open and closed by "
                "different guards -- see issue #1008)"
            )
        lb[j] = lo_f
        ub[j] = hi_f
    return lb, ub


def _open_default_box(lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Open every default-box side for the Rust MILP driver.

    ``DEFAULT_VARIABLE_BOUND = 9.999e19`` (``constants.py``) is the box of a column
    declared with no bound and means "no bound", but it sits just *below* the Rust
    LP layer's ``1e20`` infinity sentinel, so the driver read it as a FINITE bound.
    Bound-derived machinery (presolve, propagation, GMI/c-MIR cuts built from
    complemented bounds) then worked with ~1e20-magnitude coefficients, and the
    resulting invalid cuts produced a **false OPTIMAL**: on the clay0203 GDP master
    (6 structural columns at the default box) ``solve_milp`` returned OPTIMAL
    41907.46 with bound -752904 against a true optimum of 41420.272 (HiGHS with the
    box opened, and SCIP, agree). With these sides mapped to ``+-_INF`` every
    driver configuration probed returns 41420.272 with a matching bound.

    Opening a side only relaxes the problem, so it cannot cut off a feasible point.
    An explicit ``+-inf`` and every bound below the default box are untouched (see
    :func:`_marshal_col_bounds` on why ``inf`` itself is not clamped here). Scoped to
    the MILP std form only: the HiGHS wrappers share :func:`_marshal_col_bounds` and
    apply this same map before every HiGHS solve (``milp_highs._hand_highs_col_bounds``). Same
    defect class as the simplex's large-finite-bound failure (#2125) and the GDP
    LP-box fix (#2126).
    """
    from discopt.constants import DEFAULT_VARIABLE_BOUND

    lo = (lb <= -DEFAULT_VARIABLE_BOUND) & np.isfinite(lb)
    hi = (ub >= DEFAULT_VARIABLE_BOUND) & np.isfinite(ub)
    if np.any(lo) or np.any(hi):
        lb = np.where(lo, -_INF, lb)
        ub = np.where(hi, _INF, ub)
    return lb, ub


def _relaxable_std_rows(relaxable_ub_rows, A_ub, b_ub, m: int) -> Optional[list[bool]]:
    """Map an ``A_ub`` row mask onto the standard-form rows (#2223).

    :func:`_marshal_std_form` stacks the ``A_ub`` rows first, in order, then the
    equality rows (one or two per equality, depending on
    ``DISCOPT_LP_ROW_LOGICALS``); row equilibration only rescales. So ``A_ub`` row
    ``r`` is standard-form row ``r`` and every equality row is unmarked. ``None`` or
    an all-false mask returns ``None``: the driver then runs its unmasked path.
    """
    if relaxable_ub_rows is None:
        return None
    mask = np.asarray(relaxable_ub_rows, dtype=bool).ravel()
    m_ub = 0 if A_ub is None or b_ub is None else int(np.size(b_ub))
    if mask.shape[0] != m_ub:
        raise ValueError(f"relaxable_ub_rows has {mask.shape[0]} flags for {m_ub} A_ub rows")
    if not mask.any():
        return None
    out = [False] * m
    out[:m_ub] = mask.tolist()
    return out


def _marshal_std_form(
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]],
    b_ub: Optional[np.ndarray],
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]],
    b_eq: Optional[np.ndarray],
    bounds: Optional[BoundList],
    integrality: Optional[np.ndarray],
) -> _StdForm:
    """Marshal ``A_ub x <= b_ub, A_eq x == b_eq`` into the driver's CSC standard form.

    Shared verbatim by :func:`solve_milp` and :func:`solve_milp_with_lazy_cuts` so
    the two entry points cannot drift: a lazy-cut row is written in the *caller's*
    ``x`` space, which only means anything if both paths lay the columns out the
    same way (structural first, then one slack per row).

    The layout itself is owned by :mod:`discopt._relax.std_form`, shared with the
    ``Model.solve`` extractors so *those* two paths cannot drift either. Under
    ``DISCOPT_LP_ROW_LOGICALS`` an equality becomes ONE row with a logical fixed
    at ``[0, 0]``; with the flag off it keeps the legacy pair of opposing ``<=``
    rows. Either way every row owns exactly one logical at column ``n + r``, which
    is the shape ``BaseRows::build``, GMI separation and the dual warm start all
    index by — so both call sites' ``n + m`` total-column count stays correct.
    """
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = c_arr.shape[0]
    row_logicals = _row_logicals_enabled()

    # Assemble all rows, then one logical column per row. SPARSE throughout: a
    # dense `[A_ub | I]` would materialize an m×(n+m) matrix (~73 GB for qap's
    # 85k×21k McCormick relaxation) that the Rust driver never needs — it consumes
    # CSC. We keep every block sparse and hand the driver the CSC triplets of the
    # standard-form matrix; nothing is ever densified here.
    blocks: list[sp.spmatrix] = []
    rhs: list[float] = []
    senses: list[str] = []
    if A_ub is not None and b_ub is not None and np.size(b_ub) > 0:
        au = (
            sp.csr_matrix(cast("sp.spmatrix", A_ub))
            if sp.issparse(A_ub)
            else sp.csr_matrix(np.asarray(A_ub, dtype=np.float64).reshape(-1, n))
        )
        blocks.append(au)
        rhs.extend(np.asarray(b_ub, dtype=np.float64).ravel().tolist())
        senses.extend(["le"] * au.shape[0])
    if A_eq is not None and b_eq is not None and np.size(b_eq) > 0:
        ae = (
            sp.csr_matrix(cast("sp.spmatrix", A_eq))
            if sp.issparse(A_eq)
            else sp.csr_matrix(np.asarray(A_eq, dtype=np.float64).reshape(-1, n))
        )
        be = np.asarray(b_eq, dtype=np.float64).ravel()
        blocks.append(ae)
        rhs.extend(be.tolist())
        if row_logicals:
            senses.extend(["eq"] * ae.shape[0])
        else:
            # Legacy: `ae x = be` as `ae x <= be` and `-ae x <= -be`, so that both
            # halves get a logical. Doubles the equality rows into an always-tight
            # opposing pair — the degenerate configuration
            # `_dual_start_slack_basis`'s docstring blames for cold-primal stalls.
            senses.extend(["le"] * ae.shape[0])
            blocks.append(-ae)
            rhs.extend((-be).tolist())
            senses.extend(["le"] * ae.shape[0])

    if blocks:
        a_ub_sp = sp.vstack(blocks, format="csr")
    else:
        a_ub_sp = sp.csr_matrix((0, n), dtype=np.float64)
    b_vec = np.asarray(rhs, dtype=np.float64)
    m = a_ub_sp.shape[0]
    assert len(senses) == m, f"{len(senses)} senses for {m} rows"

    # `eq_logicals=True` unconditionally: the legacy arm already turned every
    # equality into `le` rows above, so this block is one logical per row in both
    # arms and only the ROW COUNT differs between them.
    block = _logical_block(senses, n, eq_logicals=True, inf_value=_INF)
    lg_rows, lg_cols, lg_vals = block.entries()

    # Standard form A_eq z = b with one logical per row, built directly as CSC
    # (never densified). ``sort_indices`` gives ascending row order within each
    # column, which ``SparseCols::from_csc`` requires.
    logical_sp = sp.coo_matrix(
        (lg_vals, (lg_rows, lg_cols - n)), shape=(m, block.n_logical), dtype=np.float64
    )
    a_std_sp = sp.hstack([a_ub_sp, logical_sp.tocsr()], format="csc")
    a_std_sp.sum_duplicates()
    a_std_sp.sort_indices()
    csc_col_ptr = np.ascontiguousarray(a_std_sp.indptr, dtype=np.int64)
    csc_row_idx = np.ascontiguousarray(a_std_sp.indices, dtype=np.int64)
    csc_vals = np.ascontiguousarray(a_std_sp.data, dtype=np.float64)

    lb, ub = _open_default_box(*_marshal_col_bounds(bounds, n))
    lb_std = np.concatenate([lb, block.lb])
    ub_std = np.concatenate([ub, block.ub])
    c_std = np.concatenate([c_arr, np.zeros(block.n_logical)])

    if integrality is not None:
        int_mask = np.asarray(integrality, dtype=np.int64).ravel()
        int_cols = np.flatnonzero(int_mask != 0).astype(np.int64)
    else:
        int_cols = np.zeros(0, dtype=np.int64)

    # Pure-LP short-circuit (THRU-2b): when there are no integer columns this is a
    # plain LP, yet the MILP driver still runs its integer-search machinery — root
    # cut rounds, GMI, primal heuristics, strong branching. With no integer
    # variables none of that can fire (GMI needs a fractional integer; the
    # heuristics round nothing; there is no candidate to branch on), so it is pure
    # overhead on the root LP whose optimum/infeasibility is the whole answer. This
    # path is the fallback the McCormick node relaxer reaches when the warm sparse
    # simplex breaks down numerically on a hard, ill-conditioned lifted LP
    # (``solve_lp_warm_csc_py`` -> ``numerical`` at iters=0); the driver's LP
    # presolve then decides it, but the wasted cut/heuristic passes inflate the
    # solve (nvs24 node LP 10.9 s -> 5.5 s with the machinery off). Turning the
    # machinery off on a genuine LP is bound-neutral by construction: the root LP
    # optimum and the infeasibility verdict are unchanged — only inert integer-side
    # work is skipped. It never triggers when ``int_cols`` is non-empty.
    _pure_lp = int(int_cols.size) == 0
    _lp_kwargs: dict = (
        dict(
            root_cuts=0,
            cut_rounds=0,
            gmi_cuts=False,
            heuristics=False,
            strong_branch=False,
        )
        if _pure_lp
        # A genuine MILP marshals at the LEGACY budget unconditionally. The #1066
        # strong budget is not a blanket default: it is reached only through
        # :func:`solve_milp`'s escalation, which spends it on the masters a cheap
        # probe fails to close. Marshaling it here would also hand it to
        # :func:`solve_milp_with_lazy_cuts`, a path no #1066 measurement covers.
        else dict(_LEGACY_CUT_PROFILE)
    )
    return _StdForm(
        m=m,
        n=n,
        col_ptr=csc_col_ptr,
        row_idx=csc_row_idx,
        vals=csc_vals,
        b=np.ascontiguousarray(b_vec),
        lb=np.ascontiguousarray(lb_std),
        ub=np.ascontiguousarray(ub_std),
        c=np.ascontiguousarray(c_std),
        int_cols=np.ascontiguousarray(int_cols),
        lp_kwargs=_lp_kwargs,
    )


def _certified_bound(obj: float, bound: float) -> float:
    """The dual bound to publish for a driver exit of ``"optimal"``.

    ``"optimal"`` from the Rust driver means *optimal within* ``gap_tol``
    (:func:`TreeManager::gap` <= ``opts.gap_tol``), NOT gap zero. This module used
    to publish ``bound = objective`` there, on the reasoning that a proven optimum
    has incumbent == dual bound. That reasoning holds only at gap zero; at any
    positive tolerance it over-states the dual bound by up to that tolerance, and
    the engine's gap is normalised by ``max(|incumbent|, 1.0)`` — so on an
    objective of magnitude 0.1 a 1e-4 "relative" tolerance is 1e-4 ABSOLUTE,
    i.e. 1e-3 relative. That is not a rounding artefact: measured on the #1141
    convex-MINLP panel, an OA master whose true optimum was −0.10091959 exited
    ``optimal`` with incumbent −0.10088167 and published −0.10088167 as a lower
    bound — 3.8e-5 ABOVE the true optimum, a false certificate that
    ``solve_lp_nlp_bb`` then republished as the MINLP's dual bound.

    The engine's own ``global_lower_bound`` is the honest answer: the frontier
    minimum, already floored by the unresolved-fathom floor and capped at the
    incumbent (``TreeManager::update_global_lower_bound``). It equals the
    incumbent exactly when the tree really did drain, so a genuinely proven
    optimum loses nothing. Take the incumbent only when the engine's bound is not
    finite (an empty frontier reports ``+inf``), and never publish a bound above
    the incumbent.
    """
    if not np.isfinite(bound):
        return float(obj)
    return min(float(bound), float(obj))


def solve_milp(
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_eq: Optional[np.ndarray] = None,
    bounds: Optional[BoundList] = None,
    integrality: Optional[np.ndarray] = None,
    time_limit: Optional[float] = None,
    gap_tolerance: float = 1e-4,
    max_nodes: int = 1_000_000,
    mip_start: Optional[np.ndarray] = None,
    batched_search: bool = False,
    max_improving_sols: int = 0,
    incumbent_pool: int = 0,
    objective_cutoff: Optional[float] = None,
    relaxable_ub_rows: Optional[np.ndarray] = None,
    tree_threads: int = 1,
    convex_terms: Optional[dict[str, Any]] = None,
) -> MILPResult:
    """Solve ``min c^T x  s.t.  A_ub x <= b_ub, A_eq x == b_eq, bounds, integrality``
    with the Rust warm-started-simplex B&B.

    Mirrors :func:`discopt.solvers.milp_pounce.solve_milp`. The returned
    ``objective`` is the engine's dual lower bound (see module docstring).

    ``mip_start`` (#2069) is a structural point offered to the driver as its first
    incumbent. The driver re-validates it against these rows and drops one it cannot
    prove feasible, so a seed can only prune, never manufacture a bound.

    ``time_limit`` counts from this call: marshaling the rows into CSC is charged
    to it (#2079, measured 6 s past the limit on a 7909 x 57828 GDP master).

    ``batched_search`` (#2235) runs the driver's batched tree search, which
    evaluates node LPs in parallel, where the default would run the HiGHS-design
    search (``DISCOPT_HIGHS_MIP_SEARCH``, a faithful port of HiGHS's serial default
    search). Both are complete and sound; it changes which tree is explored, so
    use it where only the bound matters and throughput on a multicore machine
    does (:func:`discopt.solvers.milp_highs._run_simplex_engine`).

    ``max_improving_sols`` (#2487; ``0``, the default, is no limit) is HiGHS's
    ``mip_max_improving_sols``: the search stops once it has adopted that many strictly
    improving solutions, the one it starts from included, and the result is a
    budget stop (``ITERATION_LIMIT``) carrying the last of them, with no certificate.
    It is honoured by the HiGHS-design search only (not by ``batched_search``), and a
    cut-budget escalation (#1066) is not started once the probe holds a point.

    ``incumbent_pool`` (#2770; ``0``, the default, is off and changes nothing) asks for
    the incumbents the solve adopted, not only the last: ``solution_pool`` holds them
    oldest first (the driver's starting incumbent, a ``mip_start`` or a pre-root
    heuristic's point, included) and ``solution_pool_objectives`` their objectives,
    strictly decreasing, the last entry being ``x`` / ``objective``. At most
    ``incumbent_pool`` points are kept: the first ``incumbent_pool - 1`` and the last.
    Each is a point of these rows, bounds and integrality, mapped back through MILP
    presolve as ``x`` is and verified on the original rows at the driver's relative
    tolerance (a point that fails is left out, not repaired). Empty when the solve
    holds no incumbent. It is for a caller whose MILP relaxes its real problem and
    who checks each point against the rest (``linear_rounding``'s nearest-point MILP).

    ``objective_cutoff`` (#2895) asks only for points with ``c @ x`` below it, HiGHS's
    ``objective_bound``: the search prunes on it as on an incumbent's value. Use it in
    place of ``mip_start`` when only the value is known or wanted: a start point also
    turns MILP presolve, symmetry handling and root restarts off, because it lives in
    the original space (one master: 7,851 nodes and 63 s with the point, 1,698 and 11 s
    without). Under a cutoff ``INFEASIBLE`` means that no point lies below it; ``bound``
    is then the cutoff, and every other ``bound`` is capped at it.

    ``relaxable_ub_rows`` (#2223, #2895) marks ``A_ub`` rows whose rounding-size entries
    the engine may absorb into the row's slack, as for :func:`solve_milp_with_lazy_cuts`.
    Without it such an entry withdraws the bound of the whole solve. The bound stays
    valid; a returned point may miss a marked row by ``1e-6 * max(|b|, 1)``, so mark only
    rows whose points the caller checks again.

    ``tree_threads`` (#2868, #2895) is the number of threads of the tree search, 1 unless
    asked for. The same number gives the same tree on every run. Only the main thread's
    adopted points and the final one reach ``incumbent_pool`` once the search has forked.

    ``convex_terms`` (#2895, ``SeparableEpigraph.engine_terms``) gives the search convex
    constraints that the rows only linearize. It adds their tangents where one of its
    points violates them. The bound is one of a relaxation, always. ``OPTIMAL`` means that
    ``x`` satisfies them to 1e-6 relative; a finished search whose point misses them, and
    that no further tangent cuts off, is ``ITERATION_LIMIT`` with
    ``callback_stats["convex_terms_unmet"]`` set. Points of ``solution_pool`` can miss
    them too, so the caller must check every point it uses.
    """
    if objective_cutoff is not None and mip_start is not None:
        raise ValueError("pass objective_cutoff or mip_start, not both")
    if max_improving_sols < 0:
        raise ValueError(f"max_improving_sols must be >= 0, got {max_improving_sols}")
    if incumbent_pool < 0:
        raise ValueError(f"incumbent_pool must be >= 0, got {incumbent_pool}")
    # Passed only when asked for: the binding then returns a 7th element.
    pool_kwargs = {"incumbent_pool": int(incumbent_pool)} if incumbent_pool > 0 else {}
    cutoff_kwargs: dict[str, float] = {}
    if objective_cutoff is not None and np.isfinite(objective_cutoff):
        cutoff_kwargs["objective_cutoff"] = float(objective_cutoff)
    t_enter = time.perf_counter()
    try:
        from discopt._rust import solve_milp_csc_py
    except ImportError as err:  # pragma: no cover - exercised via the selector
        raise SimplexBackendUnavailable(
            "discopt._rust.solve_milp_csc_py is unavailable; build the Rust extension"
        ) from err

    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = c_arr.shape[0]
    std = _marshal_std_form(c, A_ub, b_ub, A_eq, b_eq, bounds, integrality)
    m = std.m
    relaxable_std = _relaxable_std_rows(relaxable_ub_rows, A_ub, b_ub, m)

    def _left() -> Optional[float]:
        """What is left of ``time_limit`` (``None``: no limit), never negative."""
        if time_limit is None:
            return None
        return max(0.0, float(time_limit) - (time.perf_counter() - t_enter))

    # Interactive debugger: install the Rust checkpoint hook only when a debugger
    # is attached now, so the pure-Rust search stays bound-neutral otherwise.
    from discopt import debug as _debug

    def _drive(
        *,
        cut_kwargs: dict,
        node_cap: int,
        budget: Optional[float],
        seed: Optional[np.ndarray],
    ) -> MILPResult:
        """One call into the Rust driver, decoded into a :class:`MILPResult`."""
        with _timing.charge("rust"):
            out = solve_milp_csc_py(
                std.c,
                m,
                n + m,  # total columns: structural + one slack per row
                std.col_ptr,
                std.row_idx,
                std.vals,
                std.b,
                std.lb,
                std.ub,
                std.int_cols,
                n,  # n_struct: structural columns precede the slacks
                0.0,  # obj_const: caller (MilpRelaxationModel) applies its own offset
                int(node_cap),
                float(gap_tolerance),
                # #928: pass ``None`` for "no limit" and the number — INCLUDING an
                # exact 0.0 — for a real budget. The previous
                # ``0.0 if time_limit is None`` spelling collapsed the two: the
                # binding mapped 0.0 back to "no deadline", so a caller whose shared
                # budget was already spent by earlier attempts
                # (``MilpRelaxationModel.solve`` under ``DISCOPT_LP_WARM_DEADLINE``)
                # launched an *unbounded* B&B at the one moment it must not start at
                # all. The escalation below relies on this too: its second attempt
                # gets the budget the probe left, and an exhausted budget must return
                # at once rather than run unbounded.
                time_limit_s=None if budget is None else max(0.0, float(budget)),
                initial_incumbent=seed,
                debug_hook=_timing.as_interpreted(_debug.rust_hook()),
                batched_search=bool(batched_search),
                max_improving_sols=int(max_improving_sols),
                tree_threads=max(1, int(tree_threads)),
                **pool_kwargs,
                **cutoff_kwargs,
                **({} if relaxable_std is None else {"relaxable_rows": relaxable_std}),
                **({} if convex_terms is None else {"convex_terms": convex_terms}),
                **cut_kwargs,
            )
        status, x_full, obj, bound, nodes, _iters = out[:6]
        pool: Optional[list[np.ndarray]] = None
        pool_obj: Optional[list[float]] = None
        if pool_kwargs:
            entries, dropped = out[6]
            pool = [np.asarray(px, dtype=np.float64)[:n] for px, _ in entries]
            pool_obj = [float(pv) for _, pv in entries]
            if dropped:
                logger.debug(
                    "#2770 incumbent pool: %d adopted point(s) failed postsolve "
                    "verification and were left out",
                    dropped,
                )

        cutoff = cutoff_kwargs.get("objective_cutoff", np.inf)
        bound = min(float(bound), cutoff)
        # A heuristic may still return a point that does not meet the cutoff. The finished
        # search then says that nothing lies below it, not that this point is optimal.
        if status == "infeasible" or (status == "optimal" and float(obj) > cutoff):
            return MILPResult(
                status=SolveStatus.INFEASIBLE,
                bound=cutoff if np.isfinite(cutoff) else None,
                node_count=int(nodes),
                solution_pool=None if pool is None else [],
                solution_pool_objectives=None if pool_obj is None else [],
            )
        if status == "unbounded":
            return MILPResult(
                status=SolveStatus.UNBOUNDED,
                node_count=int(nodes),
                solution_pool=None if pool is None else [],
                solution_pool_objectives=None if pool_obj is None else [],
            )

        x_struct = np.asarray(x_full, dtype=np.float64)[:n]
        if status == "optimal":
            # Optimal WITHIN ``gap_tolerance`` — publish the engine's dual bound,
            # not the incumbent (see :func:`_certified_bound`).
            return MILPResult(
                status=SolveStatus.OPTIMAL,
                x=x_struct,
                objective=float(obj),
                bound=_certified_bound(obj, bound),
                node_count=int(nodes),
                solution_pool=pool,
                solution_pool_objectives=pool_obj,
            )

        if status == "feasible" and std.int_cols.size == 0 and np.isfinite(obj):
            # #1953: a pure LP has one node, and its only incumbent source is the
            # driver's NS-abstain arm, which offers the verified LP-optimal vertex
            # but proves no bound. That is a SOLVED LP whose bound is uncertified,
            # not a search that ran out: say so (``bound=None``) and leave the
            # certificate to the caller -- the McCormick relaxer's ``_certify``
            # ladder and its #1869 free-column handoff key on ``optimal``, and an
            # ``iteration_limit`` here cost them every such node.
            return MILPResult(
                status=SolveStatus.OPTIMAL,
                x=x_struct,
                objective=float(obj),
                bound=None,
                node_count=int(nodes),
                solution_pool=pool,
                solution_pool_objectives=pool_obj,
            )

        # node_limit / feasible: ``objective`` is the incumbent (upper bound) and
        # ``bound`` is the engine's dual lower bound (sound) if finite. Callers that
        # need a lower bound must read ``bound``, never ``objective``. With no
        # incumbent the engine's vector is unset (zeros), not a point: ``x`` is
        # ``None`` then, as ``objective`` is (#1775 G4.3: a GDP master read the
        # zeros as a selection of no disjunct).
        return MILPResult(
            status=SolveStatus.ITERATION_LIMIT,
            x=x_struct if np.isfinite(obj) else None,
            objective=float(obj) if np.isfinite(obj) else None,
            bound=float(bound) if np.isfinite(bound) else None,
            node_count=int(nodes),
            solution_pool=pool,
            solution_pool_objectives=pool_obj,
            callback_stats=(
                {"convex_terms_unmet": True}
                if convex_terms is not None and _decertified() == "convex_terms_unmet"
                else None
            ),
        )

    seed0 = None
    if mip_start is not None:
        seed0 = np.asarray(mip_start, dtype=np.float64).ravel()
        if seed0.shape[0] != n:
            raise ValueError(f"mip_start has {seed0.shape[0]} entries, expected {n}")
    legacy_kwargs = dict(_LEGACY_CUT_PROFILE)
    if not milp_cut_budget_enabled() or std.int_cols.size == 0:
        # Flag off, or a pure LP whose short-circuit already replaced the cut
        # budget with "no integer machinery at all": one solve, legacy budget,
        # byte-for-byte the pre-#1066 path.
        return _drive(cut_kwargs=std.lp_kwargs, node_cap=max_nodes, budget=_left(), seed=seed0)

    # --- #1066 escalation --------------------------------------------------
    # Measurement (docs/dev/performance-plan.md §23) killed the obvious fix of
    # simply raising the root cut budget for every MILP. Raising it is a large
    # win where the master is hard (rsyn0830m master: 49.2 s -> 0.3 s) and a
    # large *loss* where it is easy (tls2 masters close in 241-595 nodes at the
    # legacy budget and in 0.0 s; at the strong budget the extra rows derail the
    # search and it is still open at 60 s). Neither budget dominates, and nothing
    # in the master's shape predicts which class it is in — so the policy
    # measures instead of guessing: run the cheap budget under a node cap, and
    # spend the strong budget only on a master that cap fails to close.
    #
    # Soundness: both attempts bound the same MILP, so either one's dual bound is
    # valid and either one's incumbent is feasible. The merge takes the better of
    # each, which cannot invent a bound neither attempt proved.
    probe = _drive(
        cut_kwargs=legacy_kwargs,
        node_cap=min(int(max_nodes), _PROBE_MAX_NODES),
        budget=_left(),
        seed=seed0,
    )
    if probe.status in _PROBE_FINAL_STATUSES or terms_unmet(probe):
        # The cheap budget proved it. This is the tls2 class, and it is the
        # common case — escalating here would be pure overhead.
        return probe
    if max_improving_sols > 0 and probe.x is not None:
        # #2487: the caller asked for a point, not a proof, and the probe has one. A
        # second attempt seeded with it would stop on its first solution anyway.
        return probe

    remaining = _left()
    if remaining is not None:
        if remaining <= 0.0:
            # The probe spent the whole budget. A second attempt with no time
            # cannot improve on it, and #928 makes 0.0 a real (spent) budget
            # rather than "unlimited" — return what we proved.
            return probe

    second = _drive(
        cut_kwargs=_strong_cut_kwargs(),
        node_cap=max(1, int(max_nodes) - int(probe.node_count)),
        budget=remaining,
        # Hand over the probe's incumbent so the strong attempt starts with the
        # pruning power the probe already paid for. The driver re-validates the
        # seed and silently drops one it cannot prove feasible, so this can never
        # manufacture a certificate.
        seed=probe.x if probe.x is not None else seed0,
    )
    merged = _merge_escalation(probe, second)
    if incumbent_pool > 0:
        merged = _merge_incumbent_pools(probe, second, merged, int(incumbent_pool))
    return merged


def _merge_incumbent_pools(
    probe: MILPResult, second: MILPResult, merged: MILPResult, cap: int
) -> MILPResult:
    """#2770: the incumbent pool of a #1066 escalated solve: the probe's points, then
    the strong attempt's that improve on them (it starts from the probe's incumbent),
    with ``merged``'s returned point last, at most ``cap`` points (the first
    ``cap - 1`` and the last), as one driver call reports them."""
    if merged.x is None or merged.objective is None:
        return replace(merged, solution_pool=[], solution_pool_objectives=[])
    xs: list[np.ndarray] = []
    vs: list[float] = []

    def _push(x: np.ndarray, v: float) -> None:
        if vs and (not v < vs[-1] or np.array_equal(xs[-1], x)):
            return
        if len(xs) < cap:
            xs.append(x)
            vs.append(v)
        else:
            xs[-1], vs[-1] = x, v

    for part in (probe, second):
        for x, v in zip(part.solution_pool or [], part.solution_pool_objectives or []):
            _push(x, v)
    final_x, final_v = merged.x, float(merged.objective)
    keep = [
        (x, v)
        for x, v in zip(xs, vs)
        if v > final_v and not np.allclose(x, final_x, rtol=1e-9, atol=1e-9)
    ]
    xs = [x for x, _ in keep]
    vs = [v for _, v in keep]
    _push(final_x, final_v)
    return replace(merged, solution_pool=xs, solution_pool_objectives=vs)


def _merge_escalation(probe: MILPResult, second: MILPResult) -> MILPResult:
    """Combine the #1066 probe and strong attempts into one sound result.

    Both attempts bound the *same* MILP, so the tightest valid dual bound is the
    larger of the two (the driver minimizes) and the best incumbent is the
    smaller objective. Node counts add: the caller is told what the search cost.

    A ``second`` that reached a proof is returned as the proof it is — with one
    exception. If it contradicts a feasible point the probe actually found (it
    claims infeasibility, or an optimum worse than that point), the two arms
    disagree about the same problem and at least one is wrong. That is a
    soundness question, not a performance one, so the escalation declines to be
    the arm that produces a false certificate: it keeps the probe's result, which
    is backed by a point, and says so loudly. CLAUDE.md §1/§3.
    """
    probe_obj = probe.objective
    if probe_obj is not None and probe.x is not None:
        contradiction = (
            second.status == SolveStatus.INFEASIBLE
            or second.status == SolveStatus.UNBOUNDED
            or (
                second.status == SolveStatus.OPTIMAL
                and second.objective is not None
                and second.objective > probe_obj + 1e-6 * (1.0 + abs(probe_obj))
            )
        )
        if contradiction:
            logger.error(
                "#1066 escalation: the strong-cut attempt returned %s (objective %r) on a "
                "master where the probe holds a feasible point of objective %.12g. The two "
                "cut budgets disagree about the same MILP; keeping the probe result. This "
                "indicates an invalid cut and should be reported.",
                second.status,
                second.objective,
                probe_obj,
            )
            return replace(probe, node_count=probe.node_count + second.node_count)

    if second.status in _PROBE_FINAL_STATUSES or terms_unmet(second):
        return replace(second, node_count=probe.node_count + second.node_count)

    bounds = [b for b in (probe.bound, second.bound) if b is not None]
    best_bound = max(bounds) if bounds else None

    best = probe
    if probe.objective is None or (
        second.objective is not None and second.objective < probe.objective
    ):
        best = second

    return MILPResult(
        status=SolveStatus.ITERATION_LIMIT,
        x=best.x,
        objective=best.objective,
        bound=best_bound,
        node_count=probe.node_count + second.node_count,
    )


def _solve_lazy_tree(
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_eq: Optional[np.ndarray] = None,
    bounds: Optional[BoundList] = None,
    integrality: Optional[np.ndarray] = None,
    time_limit: Optional[float] = None,
    gap_tolerance: float = 1e-4,
    max_nodes: int = 1_000_000,
    lazy_callback: Optional[Callable[[np.ndarray], object]] = None,
    node_callback: Optional[Callable[[np.ndarray], object]] = None,
    node_hook_rounds: int = _NODE_HOOK_ROUNDS_DEFAULT,
    node_hook_cut_cap: int = _NODE_HOOK_CUT_CAP_DEFAULT,
    terminate_callback: Optional[Callable[[dict[str, object]], bool]] = None,
    mip_start: Optional[np.ndarray] = None,
    relaxable_ub_rows: Optional[np.ndarray] = None,
    incumbent_callback: Optional[Callable[[], Optional[np.ndarray]]] = None,
    dual_pricing: Optional[str] = None,
    incumbent_at_checkin: bool = False,
    overruled_callback: Optional[Callable[[np.ndarray], object]] = None,
    abs_gap_tolerance: Optional[float] = None,
    objective_offset: float = 0.0,
    _restarts_so_far: int = 0,
    _root_cut_time_cap: Optional[float] = None,
) -> MILPResult:
    """One tree of :func:`solve_milp_with_lazy_cuts` (the whole call when
    ``DISCOPT_MILP_LAZY_RESTARTS`` is 0). ``_restarts_so_far`` is reported in the
    ``terminate_callback`` snapshot; ``_root_cut_time_cap`` caps the root cut carve
    of a restarted tree (#2223).
    """
    try:
        from discopt._rust import solve_milp_lazy_csc_py
    except ImportError as err:  # pragma: no cover - exercised via the selector
        raise SimplexBackendUnavailable(
            "discopt._rust.solve_milp_lazy_csc_py is unavailable; build the Rust extension"
        ) from err

    if lazy_callback is None:
        raise ValueError(
            "solve_milp_with_lazy_cuts requires lazy_callback; use solve_milp for a "
            "plain MILP solve"
        )
    if node_callback is not None and (node_hook_rounds <= 0 or node_hook_cut_cap <= 0):
        # A separator wired in with a zero budget can never fire, and would report
        # ``mipnode_calls == 0`` -- indistinguishable from a separator that ran and
        # found nothing (CLAUDE.md §6). Refuse rather than silently dropping the
        # caller's cut strategy.
        raise ValueError(
            "node_callback was supplied with node_hook_rounds="
            f"{node_hook_rounds}/node_hook_cut_cap={node_hook_cut_cap}: a zero budget "
            "means the separator can never fire, which is indistinguishable from one "
            "that found nothing. Pass positive budgets, or omit node_callback."
        )

    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = c_arr.shape[0]
    if os.environ.get("DISCOPT_MILP_LAZY_ROW_EQUILIBRATE", "1") != "0":
        A_ub, b_ub, A_eq, b_eq = _equilibrate_rows(A_ub, b_ub, A_eq, b_eq)
    std = _marshal_std_form(c, A_ub, b_ub, A_eq, b_eq, bounds, integrality)
    m = std.m
    relaxable_std = _relaxable_std_rows(relaxable_ub_rows, A_ub, b_ub, m)

    # Separator invocations and vetoes, counted on this side too so the caller's
    # anti-vacuity check does not depend on the binding's bookkeeping alone.
    stats: dict[str, object] = {
        "mipsol_calls": 0,
        "mipnode_calls": 0,
        "lazy_cuts": 0,
        "node_cuts": 0,
        "terminated": False,
        "terminate_context": None,
        "relaxable_rows": 0 if relaxable_std is None else int(sum(relaxable_std)),
        "incumbent_offer_calls": 0,
        "incumbent_offers": 0,
        # #2494: accepting returns of ``lazy_callback`` the driver overruled.
        "lazy_overruled": 0,
        # #2415: the pricing actually requested of the engine ("default": the
        # process-wide DISCOPT_LP_DUAL_DSE), so a caller can check its pin reached it.
        "dual_pricing": "default" if dual_pricing is None else dual_pricing,
    }

    def _separate(x_full: np.ndarray) -> list[tuple[np.ndarray, float]]:
        stats["mipsol_calls"] = int(cast(int, stats["mipsol_calls"])) + 1
        out = _rows_from(lazy_callback, x_full, "lazy_callback")
        stats["lazy_cuts"] = int(cast(int, stats["lazy_cuts"])) + len(out)
        return out

    def _rows_from(callback, x_full: np.ndarray, kind: str) -> list[tuple[np.ndarray, float]]:
        """Marshal one separator return into the driver's row list.

        Shared by the integer-feasible and fractional separators so the two cannot
        drift in what they accept: the callback sees the master's own structural
        vector (the driver works in standard form and hands over
        ``[structural | slacks]``, so the slacks are trimmed rather than leaking a
        layout the caller never declared), and every row is checked against the
        structural width.
        """
        x_arr = np.asarray(x_full, dtype=np.float64).ravel()
        if x_arr.shape[0] < n:
            raise ValueError(
                f"driver returned a {x_arr.shape[0]}-vector for a master with {n} "
                "structural columns"
            )
        rows = callback(x_arr[:n])
        if rows is None:
            return []
        if not isinstance(rows, Iterable):
            raise TypeError(
                f"{kind} must return None or an iterable of (coefficients, rhs) "
                f"rows, got {type(rows).__name__}"
            )
        out: list[tuple[np.ndarray, float]] = []
        for coeffs, rhs in rows:
            row = np.asarray(coeffs, dtype=np.float64).ravel()
            if row.shape[0] != n:
                raise ValueError(
                    f"{kind} returned a row with {row.shape[0]} coefficients "
                    f"but the master has {n} variables"
                )
            out.append((row, float(rhs)))
        return out

    def _separate_node(x_full: np.ndarray) -> list[tuple[np.ndarray, float]]:
        assert node_callback is not None  # guarded by `_node_hook` below
        stats["mipnode_calls"] = int(cast(int, stats["mipnode_calls"])) + 1
        out = _rows_from(node_callback, x_full, "node_callback")
        stats["node_cuts"] = int(cast(int, stats["node_cuts"])) + len(out)
        return out

    _node_hook = None if node_callback is None else _separate_node

    def _overruled(x_full: np.ndarray) -> None:
        # #2494: the driver overruled an empty (accepting) return of
        # ``lazy_callback`` for this point: it breaks a row the driver holds (one
        # the callback returned earlier, or a ``node_callback`` row, folded or
        # staged), so the point is never adopted.
        stats["lazy_overruled"] = int(cast(int, stats["lazy_overruled"])) + 1
        if overruled_callback is not None:
            overruled_callback(np.asarray(x_full, dtype=np.float64).ravel()[:n])

    def _offer_incumbent() -> Optional[np.ndarray]:
        # #2302: a structural point the caller verified, asked for after a veto. The
        # driver validates it against the rows and re-separates it before adopting it.
        assert incumbent_callback is not None  # only wired when supplied
        stats["incumbent_offer_calls"] = int(cast(int, stats["incumbent_offer_calls"])) + 1
        pt = incumbent_callback()
        if pt is None:
            return None
        arr = np.ascontiguousarray(np.asarray(pt, dtype=np.float64).ravel())
        if arr.shape[0] != n:
            raise ValueError(
                f"incumbent_callback returned {arr.shape[0]} entries for {n} structural columns"
            )
        stats["incumbent_offers"] = int(cast(int, stats["incumbent_offers"])) + 1
        return arr

    # The driver has ONE hook slot and the interactive debugger already owns it,
    # so a caller's ``terminate_callback`` COMPOSES with it rather than replacing
    # it: silently dropping either would be the "callback that can never fire"
    # this function refuses everywhere else. Either one voting to stop stops the
    # search, and with neither attached the slot stays ``None`` so the search is
    # bit-for-bit the unhooked one.
    from discopt import debug as _debug

    _debug_hook = _debug.rust_hook()
    _term_state: dict[str, object] = {"calls": 0, "terminated": False}

    def _checkin(state: dict) -> bool:
        stop = False
        if _debug_hook is not None:
            stop = bool(_debug_hook(state))
        if terminate_callback is not None and str(state.get("checkpoint")) == "after_select":
            # One checkpoint of the five: this is a budget decision, and asking it
            # at every checkpoint would multiply its cost and make its own call
            # count meaningless as a signal.
            _term_state["calls"] = int(cast(int, _term_state["calls"])) + 1
            if bool(
                terminate_callback(
                    {
                        "dual_bound": state.get("bound"),
                        "restarts": int(_restarts_so_far),
                        "lazy_cuts": stats["lazy_cuts"],
                        # #2432: nodes this tree has processed, so a caller can
                        # budget on search work (the OA route's primal trigger).
                        "nodes": state.get("nodes"),
                        # #2470: the tree's frontier, so a caller can tell a flat
                        # bound over a growing frontier (stuck) from one over a
                        # shrinking frontier (closing).
                        "open_nodes": state.get("open_nodes"),
                    }
                )
            ):
                _term_state["terminated"] = True
                stop = True
        return stop

    _checkin_arg = None if (_debug_hook is None and terminate_callback is None) else _checkin

    # A caller-supplied start is a plain incumbent candidate: the driver validates
    # it against the constraints AND offers it to the separator before seeding, so
    # an infeasible or lazily-excluded start cannot prune the true optimum.
    #
    # The seed is a **structural** point of length ``n_struct``: that is what
    # ``validate_seed_incumbent`` checks (`if seed.len() != ns { return None }`)
    # and it derives the slack activity itself from the row residuals. This used
    # to pad the seed to ``n + m`` with zero slacks, which is the standard-form
    # layout of every *other* array here but the wrong length for the seed -- so
    # the validator dropped it on the length test and every ``mip_start`` on this
    # path was silently ignored (#1060). Rejection there is deliberately silent
    # (a seed that cannot be proven feasible must never prune the optimum), which
    # is exactly why a marshaling mistake could not announce itself. A wrong
    # length is a caller bug, not an unverifiable point, so it is refused here
    # instead of being quietly dropped downstream.
    seed = None
    if mip_start is not None:
        seed_arr = np.asarray(mip_start, dtype=np.float64).ravel()
        if seed_arr.shape[0] != n:
            raise ValueError(
                f"mip_start has {seed_arr.shape[0]} entries but the master has {n} "
                "structural variables; supply a point over the structural columns "
                "only (the driver derives the slacks from the row residuals)"
            )
        seed = np.ascontiguousarray(seed_arr)

    t0 = time.perf_counter()
    with _timing.charge("rust"):
        (
            status,
            x_full,
            obj,
            bound,
            nodes,
            _iters,
            lazy_calls,
            lazy_requeues,
            node_calls,
            node_cuts_added,
        ) = solve_milp_lazy_csc_py(
            std.c,
            m,
            n + m,
            std.col_ptr,
            std.row_idx,
            std.vals,
            std.b,
            std.lb,
            std.ub,
            std.int_cols,
            n,
            # #2289: callbacks are interpreted Python inside the native region.
            _timing.as_interpreted(_separate),
            0.0,  # obj_const
            int(max_nodes),
            float(gap_tolerance),
            time_limit_s=None if time_limit is None else max(0.0, float(time_limit)),
            initial_incumbent=seed,
            debug_hook=_timing.as_interpreted(_checkin_arg),
            node_callback=_timing.as_interpreted(_node_hook),
            node_hook_rounds=int(node_hook_rounds) if _node_hook is not None else 0,
            node_hook_cut_cap=int(node_hook_cut_cap) if _node_hook is not None else 0,
            **_capped_root_cut_time(
                _lazy_root_cut_kwargs(std.lp_kwargs, time_limit), _root_cut_time_cap
            ),
            **_lazy_gap_kwargs(abs_gap_tolerance, objective_offset),
            **({} if relaxable_std is None else {"relaxable_rows": relaxable_std}),
            **(
                {}
                if incumbent_callback is None
                else {"lazy_incumbent_callback": _timing.as_interpreted(_offer_incumbent)}
            ),
            **(
                {"lazy_checkin_offers": True}
                if incumbent_at_checkin and incumbent_callback is not None
                else {}
            ),
            **({} if dual_pricing is None else {"dual_pricing": dual_pricing}),
            lazy_overruled_callback=_timing.as_interpreted(_overruled),
        )
    wall_time = time.perf_counter() - t0
    # The binding counts calls the driver actually made; this side counts calls it
    # actually served. A mismatch means a call was lost between the two and the
    # separator's veto may not have been applied — report the driver's count and
    # let the discrepancy surface rather than papering over it.
    stats["driver_lazy_calls"] = int(lazy_calls)
    stats["lazy_requeues"] = int(lazy_requeues)
    # #2669: integral nodes pruned by their bound before the separator saw them
    # (the binding records the driver's counters for this thread's last solve).
    from discopt._rust import milp_last_solve_stats

    _last = milp_last_solve_stats() or {}
    stats["lazy_bound_pruned"] = int(_last.get("lazy_bound_pruned", 0))
    stats["lazy_heur_skipped"] = int(_last.get("lazy_heur_skipped", 0))
    stats["lazy_early_incumbents"] = int(_last.get("lazy_early_incumbents", 0))
    # Reported unconditionally so a caller can tell "the check-in ran and never
    # asked to stop" from "the check-in never ran" -- the same anti-vacuity rule
    # the separator counters follow (CLAUDE.md §6).
    stats["terminate_calls"] = int(cast(int, _term_state["calls"]))
    stats["terminated"] = bool(_term_state["terminated"])
    # Same two-sided bookkeeping for the fractional separator: this side counts
    # the calls it served, the driver counts the rows it actually folded in (after
    # dedup and the cap). A `node_cuts` far above `driver_node_cuts` means the
    # separator is re-deriving rows the relaxation already carries.
    stats["driver_node_calls"] = int(node_calls)
    stats["driver_node_cuts"] = int(node_cuts_added)

    if status == "infeasible":
        return MILPResult(
            status=SolveStatus.INFEASIBLE,
            node_count=int(nodes),
            wall_time=wall_time,
            callback_stats=stats,
        )
    if status == "unbounded":
        return MILPResult(
            status=SolveStatus.UNBOUNDED,
            node_count=int(nodes),
            wall_time=wall_time,
            callback_stats=stats,
        )

    x_struct = np.asarray(x_full, dtype=np.float64)[:n]
    if status == "optimal":
        # Optimal WITHIN ``gap_tolerance``: the dual bound is the engine's, and the
        # gap that goes with it is the real one, not a hardcoded 0.0 (which is what
        # made an OA caller read a tolerance-wide interval as a closed certificate).
        # See :func:`_certified_bound`.
        certified = _certified_bound(obj, bound)
        return MILPResult(
            status=SolveStatus.OPTIMAL,
            x=x_struct,
            objective=float(obj),
            bound=certified,
            gap=abs(float(obj) - certified) / max(1.0, abs(float(obj))),
            node_count=int(nodes),
            wall_time=wall_time,
            callback_stats=stats,
        )
    return MILPResult(
        status=SolveStatus.ITERATION_LIMIT,
        x=x_struct if np.isfinite(obj) else None,  # no incumbent: no point (see solve_milp)
        objective=float(obj) if np.isfinite(obj) else None,
        bound=float(bound) if np.isfinite(bound) else None,
        node_count=int(nodes),
        wall_time=wall_time,
        callback_stats=stats,
    )


def _lazy_restarts() -> int:
    """``DISCOPT_MILP_LAZY_RESTARTS``: how many times the in-house lazy master may
    rebuild its tree (#2223). **Default 3** (graduated 2026-11-16); ``0`` is the
    opt-out and restores the one true single tree exactly. Read at call time.

    **Why.** The Rust lazy master builds its root, its root cuts and its whole tree
    before any OA row exists, and folds every later row into that tree; it never
    restarts. The HiGHS master restarts after each lazy veto, so its later trees
    start from a root LP that already holds the rows. Static replay on
    ``cvxnonsep_psig40r`` (the planning probe for #2223): given the same rows as
    static rows the Rust MILP needs 31-37 nodes, against 2,321 when they arrive
    lazily; a restart emulation took the master from 2,321 nodes / 32 s to 11-64
    nodes / 0.7-1.6 s. Unlimited restarts hurt (``flay03m`` 1.07 s -> 6.87 s,
    ``clay`` lost its certificate); a cap of 3 kept the win with no regression on
    the 22-instance in-repo route population (single runs on a loaded machine).

    **What a restart carries.** Every row ``lazy_callback`` returned and the rows
    ``node_callback`` returned (exact duplicates dropped; node rows count against
    ``node_hook_cut_cap`` over the WHOLE call, so a restarted tree gets what is
    left of it and no ``node_callback`` once it is spent). The rows are appended
    to the caller's ``A_ub`` in the caller's units and go through the same
    ``_equilibrate_rows`` as the original rows. When the caller passed
    ``relaxable_ub_rows``, carried rows are marked relaxable too: they are rows of
    the same separator, which re-validates every accepted point. The best incumbent
    so far is offered as ``mip_start`` (the driver re-validates it against the
    extended rows and the separator before seeding). Each tree gets the wall time
    left; a restarted tree's root cut carve is halved per restart, so the carve
    over the whole call is at most twice the first tree's.

    **What is reported.** The bound is the largest finite bound any tree proved:
    every row is globally valid, so each tree's master is a relaxation of the next
    and every tree's bound is a lower bound on the final master's optimum. Status,
    point and certified bound come from the final tree only; a tree stopped for a
    restart never supplies a status. A caller stop ends the whole call
    (``terminated``); restart stops are not caller stops and are counted under
    ``restarts``. Counters are summed over the trees.

    Bound-changing (CLAUDE.md section 5 regime 2). **Graduated to default 3 on the
    #2223 panels** (commit ``0d77640``, 30 s, interleaved, both arms on the in-house
    master, ``DISCOPT_OA_MASTER_RELAX_CUT_NOISE`` as stated): 94-model in-repo route
    population, K=3 alone 90 -> 92 certified (+``flay03m@6``, +``portfol_roundlot@6``),
    0 lost, wall 391.6 -> 294.1 s, 0 violations over 167 bound checks; with the noise
    flag 92, 0 lost, 268.2 s, no bound looser; a repeated OFF arm (the spread) 90,
    388.9 s. 47 routed MINLPLib syn/rsyn masters: 30 = 30 certified, 0 lost, wall
    637.5 -> 613.7 s (621.7 with the noise flag), 16 uncertified bounds tighter, 1
    looser, 0 violations over 94 checks. K=1 lost ``clay0303hfsg@0`` (a 30 s edge) in
    one run; K=5 and K=10 lost it in the aborted first run (0d77640, 1 model), so 3 it
    is. ``0`` opts out.
    """
    raw = os.environ.get("DISCOPT_MILP_LAZY_RESTARTS", "3").strip()
    try:
        k = int(raw)
    except ValueError as err:
        raise ValueError(f"DISCOPT_MILP_LAZY_RESTARTS={raw!r}: expected an integer >= 0") from err
    if k < 0:
        raise ValueError(f"DISCOPT_MILP_LAZY_RESTARTS={raw!r}: expected an integer >= 0")
    return k


def _capped_root_cut_time(kwargs: dict, cap: Optional[float]) -> dict:
    """Cap ``root_cut_time_s`` at ``cap`` (a restarted tree's carve, #2223)."""
    if cap is None or "root_cut_time_s" not in kwargs:
        return kwargs
    out = dict(kwargs)
    out["root_cut_time_s"] = max(0.0, min(float(out["root_cut_time_s"]), float(cap)))
    return out


def solve_milp_with_lazy_cuts(
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_eq: Optional[np.ndarray] = None,
    bounds: Optional[BoundList] = None,
    integrality: Optional[np.ndarray] = None,
    time_limit: Optional[float] = None,
    gap_tolerance: float = 1e-4,
    max_nodes: int = 1_000_000,
    lazy_callback: Optional[Callable[[np.ndarray], object]] = None,
    node_callback: Optional[Callable[[np.ndarray], object]] = None,
    node_hook_rounds: int = _NODE_HOOK_ROUNDS_DEFAULT,
    node_hook_cut_cap: int = _NODE_HOOK_CUT_CAP_DEFAULT,
    terminate_callback: Optional[Callable[[dict[str, object]], bool]] = None,
    mip_start: Optional[np.ndarray] = None,
    relaxable_ub_rows: Optional[np.ndarray] = None,
    incumbent_callback: Optional[Callable[[], Optional[np.ndarray]]] = None,
    dual_pricing: Optional[str] = None,
    incumbent_at_checkin: bool = False,
    restart_allowed: Optional[Callable[[], bool]] = None,
    overruled_callback: Optional[Callable[[np.ndarray], object]] = None,
    abs_gap_tolerance: Optional[float] = None,
    objective_offset: float = 0.0,
) -> MILPResult:
    """Single-tree MILP solve with a lazy-constraint separator, on the Rust simplex.

    The in-house counterpart of :func:`discopt.solvers.gurobi.solve_milp_with_lazy_cuts`
    (issue #1060): ``lazy_callback`` is called with every integer-feasible point the
    search finds, before that point can become the incumbent, and returns an iterable
    of ``(coefficients, rhs)`` rows in ``coefficients @ x <= rhs`` form. An empty
    return (or ``None``) accepts the point; a non-empty return rejects it, adds the
    rows to the shared relaxation, and puts the node **back in the search** — a veto
    is not a proof that the box is empty, so the node is re-queued rather than
    fathomed.

    ``node_callback`` (#1141) is the *fractional*-node counterpart, the in-house
    equivalent of Gurobi's MIPNODE user cuts: it is called with each fractional node
    relaxation solution and returns rows in the same ``coefficients @ x <= rhs``
    form, which must be **globally valid** (for a convex MINLP, the first-order
    linearization ``g(x̄) + ∇g(x̄)·(x − x̄) ≤ 0`` of a violated constraint is a
    supporting hyperplane and therefore is). The rows fold into the shared
    relaxation and the node re-solves against them, so a node costs one LP plus one
    gradient evaluation instead of a full NLP. ``node_hook_rounds`` caps the
    separation rounds one node may run (``0`` disables the hook) and
    ``node_hook_cut_cap`` caps the rows it may add over the whole solve. Unlike a
    lazy veto -- which is mandatory, since it is the only thing keeping a point out
    of the incumbent -- a fractional separation only tightens a relaxation, so
    exhausting either budget is benign and never touches certification.

    ``terminate_callback`` (#1141) is consulted at the driver's per-iteration
    checkpoint -- the in-house analogue of the HiGHS master's per-restart
    check-in. It is handed the snapshot shape the other backends pass
    (``dual_bound``, ``restarts``, ``lazy_cuts``), and returning true stops the
    search, keeping the incumbent and the bound and reporting the result
    **uncertified**, exactly as the driver's own time limit does. ``restarts`` is
    the number of restarts so far (see below); with restarts off
    (``DISCOPT_MILP_LAZY_RESTARTS=0``) it is always ``0``, because the call is then
    one true single tree.

    ``DISCOPT_MILP_LAZY_RESTARTS=<K>`` (#2223, default ``3``; ``0`` opts out) lets the call rebuild
    its tree up to ``K`` times, the way the HiGHS master does: once a lazy veto
    returns a row, the tree stops at its next check-in, every row either separator
    returned is appended to ``A_ub`` and a fresh tree (fresh root cuts, re-derived
    from the extended matrix) starts from there. See
    :func:`_lazy_restarts` for the measurement and what the restart carries.

    This used to be refused, on the grounds that "the driver enforces
    ``time_limit`` itself and has no callback-termination hook". The first half is
    true and irrelevant; the second was stale. The driver has had a per-iteration
    checkpoint carrying ``incumbent``/``bound``/``gap``/``elapsed`` with a ``Stop``
    control since the interactive debugger landed, already exposed to Python as
    ``debug_hook``, so this is a composition rather than a new capability. The
    refusal was what stopped #1141's convex-MINLP route from targeting a
    discopt-native master: the #1066 route progress guard installs a
    ``termination_hook``, the refusal raised, and the whole route fell back to the
    spatial path.

    ``relaxable_ub_rows`` (#2223) is an optional boolean mask over the rows of
    ``A_ub``: a marked row's noise-floor entries (below the equilibration floor of
    their line) may be relaxed into its slack up to ``1e-6 * max(|b_i|, 1)`` in
    total, instead of the 1e-7 absolute cap that otherwise leaves them to withdraw
    the certificate (``MilpOptions::relaxable_rows``). It exists for the OA master's
    cut rows, whose incumbents ``lazy_callback`` re-validates against the
    constraint each row linearizes; any relaxation keeps every dual bound valid.
    The driver only checks that *some* lazy hook is installed, so the obligation is
    the caller's: ``lazy_callback`` must re-validate every point against the
    original (unrelaxed) rows it marks -- a separator that accepts everything makes
    a marked row's relaxation reach the returned incumbent.
    ``None`` or an all-false mask is the unmasked solve, bit for bit.

    ``incumbent_callback`` (#2302) is asked, after each veto, for a structural point
    the caller has verified feasible for the problem the separator guards, or
    ``None``. The driver checks the point against the box, integrality and every
    current row, hands it to ``lazy_callback``, and adopts it as the tree's incumbent
    only if that accepts it and it improves. With ``incumbent_at_checkin`` (#2470)
    it is also asked at every batch boundary, right after ``terminate_callback``'s
    check-in, so a point the caller found outside the tree's own separations (a
    primal phase run from that check-in) reaches the tree without a restart; off,
    the search is unchanged. It is how an LP/NLP-BB master learns
    the fixed-NLP incumbent its separator found, so the tree prunes on it as
    Quesada--Grossmann prescribe; without it the tree only knows the points it
    accepted. ``callback_stats`` reports ``incumbent_offer_calls`` and
    ``incumbent_offers`` (the calls that returned a point). ``None`` is the
    unhooked search, bit for bit.

    ``overruled_callback(x)`` (#2494) is told when the driver overrules an
    accepting return of ``lazy_callback`` for ``x``: ``x`` breaks a globally valid
    row the driver holds, either one ``lazy_callback`` returned earlier (folded into
    the relaxation) or a ``node_callback`` row (folded or still staged), which
    ``lazy_callback`` may never have returned. Either way it is rejected and never
    adopted. A separator returns each row once, so it can accept such a point; one
    that records the points it accepts (as its own incumbent) must forget ``x`` here.
    ``callback_stats["lazy_overruled"]`` counts the overrules whether or not the
    callback is given.

    ``callback_stats`` reports ``mipsol_calls`` (separator invocations),
    ``lazy_cuts`` (rows the separator returned), ``driver_lazy_calls`` (the same
    count as the driver saw it) and ``lazy_requeues`` (vetoed nodes put back in
    the search). ``mipsol_calls == 0`` means the separator never saw a point — NOT
    that it accepted everything (CLAUDE.md §6). With a ``node_callback`` attached it
    also reports ``mipnode_calls`` (fractional separator invocations, counted on
    this side), ``node_cuts`` (rows it returned) and ``driver_node_cuts`` (rows the
    driver actually folded in, after dedup and the cap). ``mipnode_calls == 0`` is
    the same kind of signal: the fractional separator never ran, which is NOT the
    same as it having found nothing to cut.

    ``restart_allowed`` (#2470) is asked at each veto that would request a
    #2223 restart; ``False`` keeps the running tree and folds the veto's rows into
    it, as a single tree does. ``None`` (default) restarts exactly as before. The
    LP/NLP-BB route uses it to keep a tree that has already run past its primal
    phase: a restart there discards that tree's progress (measured on ``m7``).

    ``objective_offset`` and ``abs_gap_tolerance`` (#2733) state the caller's
    stopping test: the engine works on ``c @ x`` and every value it returns (objective,
    bound, incumbents across restarts) stays constant-free, but its relative gap is
    measured on ``c @ x + objective_offset``, the objective the caller is handed, and
    ``abs_gap_tolerance`` replaces its absolute arm. The defaults (``0.0``/``None``)
    keep the decomposition master's criterion (:func:`_lazy_gap_kwargs`) exactly.

    ``dual_pricing`` (#2415) pins the dual simplex pricing of every LP this call
    solves: ``"devex"`` or ``"dse"``. ``None`` keeps the process-wide default
    (``DISCOPT_LP_DUAL_DSE``). It changes only the pivot path, and so, on a
    degenerate LP, which optimal vertex the tree sees; never a bound's validity.
    ``"dse"`` turns on steepest-edge pricing only: the ``choose`` switch to Devex,
    exact start weights and weight carry still follow their own process-wide flags,
    so ``"dse"`` matches the engine default only while those are at their defaults.
    """
    if dual_pricing not in (None, "devex", "dse"):
        raise ValueError(f"dual_pricing={dual_pricing!r}: expected None, 'devex' or 'dse'")
    if not np.isfinite(objective_offset):
        raise ValueError(f"objective_offset={objective_offset!r} must be finite")
    if abs_gap_tolerance is not None and not (
        np.isfinite(abs_gap_tolerance) and abs_gap_tolerance >= 0.0
    ):
        raise ValueError(f"abs_gap_tolerance={abs_gap_tolerance!r} must be finite and >= 0")
    max_restarts = _lazy_restarts()
    common = dict(
        c=c,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        integrality=integrality,
        gap_tolerance=gap_tolerance,
        max_nodes=max_nodes,
        node_hook_rounds=node_hook_rounds,
        dual_pricing=dual_pricing,
        incumbent_at_checkin=incumbent_at_checkin,
        overruled_callback=overruled_callback,
        abs_gap_tolerance=abs_gap_tolerance,
        objective_offset=float(objective_offset),
    )
    if max_restarts == 0:
        # One true single tree: exactly the pre-#2223 call.
        return _solve_lazy_tree(
            **common,  # type: ignore[arg-type]
            A_ub=A_ub,
            b_ub=b_ub,
            time_limit=time_limit,
            lazy_callback=lazy_callback,
            node_callback=node_callback,
            node_hook_cut_cap=node_hook_cut_cap,
            terminate_callback=terminate_callback,
            mip_start=mip_start,
            relaxable_ub_rows=relaxable_ub_rows,
            incumbent_callback=incumbent_callback,
        )
    return _solve_lazy_restarting(
        common,
        A_ub=A_ub,
        b_ub=b_ub,
        time_limit=time_limit,
        lazy_callback=lazy_callback,
        node_callback=node_callback,
        node_hook_cut_cap=node_hook_cut_cap,
        terminate_callback=terminate_callback,
        mip_start=mip_start,
        relaxable_ub_rows=relaxable_ub_rows,
        max_restarts=max_restarts,
        incumbent_callback=incumbent_callback,
        restart_allowed=restart_allowed,
    )


#: ``callback_stats`` counters summed over the trees of a restarting call.
_SUMMED_LAZY_STATS = (
    "incumbent_offer_calls",
    "incumbent_offers",
    "lazy_overruled",
    "mipsol_calls",
    "mipnode_calls",
    "lazy_cuts",
    "node_cuts",
    "driver_lazy_calls",
    "lazy_requeues",
    "lazy_bound_pruned",
    "lazy_heur_skipped",
    "lazy_early_incumbents",
    "driver_node_calls",
    "driver_node_cuts",
)


def _solve_lazy_restarting(
    common: dict,
    *,
    A_ub,
    b_ub,
    time_limit: Optional[float],
    lazy_callback,
    node_callback,
    node_hook_cut_cap: int,
    terminate_callback,
    mip_start,
    relaxable_ub_rows,
    max_restarts: int,
    incumbent_callback=None,
    restart_allowed=None,
) -> MILPResult:
    """The ``DISCOPT_MILP_LAZY_RESTARTS > 0`` arm of :func:`solve_milp_with_lazy_cuts`;
    the contract is in :func:`_lazy_restarts`."""
    if lazy_callback is None:
        raise ValueError(
            "solve_milp_with_lazy_cuts requires lazy_callback; use solve_milp for a "
            "plain MILP solve"
        )
    node_hook_rounds = int(common["node_hook_rounds"])
    if node_callback is not None and (node_hook_rounds <= 0 or node_hook_cut_cap <= 0):
        # The same refusal as the single tree: a zero budget is indistinguishable
        # from a separator that found nothing (CLAUDE.md section 6).
        raise ValueError(
            "node_callback was supplied with node_hook_rounds="
            f"{node_hook_rounds}/node_hook_cut_cap={node_hook_cut_cap}: a zero budget "
            "means the separator can never fire, which is indistinguishable from one "
            "that found nothing. Pass positive budgets, or omit node_callback."
        )
    n = int(np.asarray(common["c"]).ravel().shape[0])
    if A_ub is not None and b_ub is not None and np.size(b_ub) > 0:
        A_cur = (
            sp.csr_matrix(A_ub, dtype=np.float64)
            if sp.issparse(A_ub)
            else sp.csr_matrix(np.asarray(A_ub, dtype=np.float64).reshape(-1, n))
        )
        b_cur = np.asarray(b_ub, dtype=np.float64).ravel().copy()
    else:
        A_cur = sp.csr_matrix((0, n), dtype=np.float64)
        b_cur = np.zeros(0, dtype=np.float64)
    mask_cur = None if relaxable_ub_rows is None else np.asarray(relaxable_ub_rows, bool).ravel()
    if mask_cur is not None and mask_cur.shape[0] != A_cur.shape[0]:
        raise ValueError(
            f"relaxable_ub_rows has {mask_cur.shape[0]} flags for {A_cur.shape[0]} A_ub rows"
        )
    # Carried rows are deduplicated among themselves (a separator re-deriving a row
    # it already returned); a carried row equal to an original one is harmless.
    seen: set[bytes] = set()
    t_start = time.perf_counter()
    first_carve = _lazy_root_cut_kwargs({"root_cuts": 1}, time_limit).get("root_cut_time_s")
    totals: dict[str, int] = {k: 0 for k in _SUMMED_LAZY_STATS}
    caller_calls = [0]
    restarts = 0
    node_rows_carried = 0
    lazy_rows_carried = 0
    running_bound: Optional[float] = None
    nodes_total = 0
    seed = mip_start
    # The best point any tree's separator accepted (#2223 review). A restart hands
    # it on only as ``mip_start``, which the next tree may drop at seed validation;
    # the call must never report less than it has already accepted.
    c_vec = np.asarray(common["c"], dtype=np.float64).ravel()
    best_acc: list = [None, math.inf]
    while True:
        new_lazy: list[tuple[np.ndarray, float]] = []
        new_node: list[tuple[np.ndarray, float]] = []
        want_restart = [False]
        restart_stop = [False]
        caller_stop = [False]
        may_restart = restarts < max_restarts

        def _lazy(x, _sink=new_lazy, _want=want_restart, _may=may_restart):
            rows = lazy_callback(x)
            rows = [] if rows is None else list(rows)
            if not rows:
                xa = np.asarray(x, dtype=np.float64).ravel().copy()
                obj = float(c_vec @ xa)
                if obj < best_acc[1]:
                    best_acc[0], best_acc[1] = xa, obj
                return None
            if rows:
                _sink.extend(rows)
                if _may and (restart_allowed is None or restart_allowed()):
                    _want[0] = True
            return rows

        def _node(x, _sink=new_node):
            rows = node_callback(x)
            if rows is None:
                return None
            rows = list(rows)
            _sink.extend(rows)
            return rows

        def _term(snap, _want=want_restart, _rs=restart_stop, _cs=caller_stop):
            if terminate_callback is not None:
                caller_calls[0] += 1
                if bool(terminate_callback(snap)):
                    _cs[0] = True
                    return True
            if _want[0]:
                _rs[0] = True
                return True
            return False

        node_cap_left = max(0, int(node_hook_cut_cap) - node_rows_carried)
        use_node = node_callback is not None and node_cap_left > 0
        remaining = None
        if time_limit is not None:
            remaining = max(0.0, float(time_limit) - (time.perf_counter() - t_start))
        carve_cap = None
        if restarts > 0 and first_carve is not None:
            carve_cap = float(first_carve) * 0.5**restarts
        res = _solve_lazy_tree(
            **common,
            A_ub=A_cur if A_cur.shape[0] > 0 else None,
            b_ub=b_cur if A_cur.shape[0] > 0 else None,
            time_limit=remaining,
            lazy_callback=_lazy,
            node_callback=_node if use_node else None,
            node_hook_cut_cap=node_cap_left if use_node else node_hook_cut_cap,
            terminate_callback=_term,
            mip_start=seed,
            relaxable_ub_rows=mask_cur,
            incumbent_callback=incumbent_callback,
            _restarts_so_far=restarts,
            _root_cut_time_cap=carve_cap,
        )
        stats = dict(res.callback_stats or {})
        for k in _SUMMED_LAZY_STATS:
            totals[k] += int(cast(int, stats.get(k, 0) or 0))
        nodes_total += int(res.node_count or 0)
        if res.bound is not None and np.isfinite(res.bound):
            running_bound = (
                float(res.bound) if running_bound is None else max(running_bound, float(res.bound))
            )
        out_of_time = time_limit is not None and (time.perf_counter() - t_start) >= float(
            time_limit
        )
        if restart_stop[0] and not caller_stop[0]:
            # Carry the rows this tree's separators returned.
            add_rows: list[tuple[np.ndarray, float]] = []
            for coeffs, rhs in new_lazy:
                key = _row_key(coeffs, rhs)
                if key not in seen:
                    seen.add(key)
                    add_rows.append((np.asarray(coeffs, dtype=np.float64).ravel(), float(rhs)))
                    lazy_rows_carried += 1
            node_budget = max(0, int(node_hook_cut_cap) - node_rows_carried)
            for coeffs, rhs in new_node:
                if node_budget <= 0:
                    break
                key = _row_key(coeffs, rhs)
                if key not in seen:
                    seen.add(key)
                    add_rows.append((np.asarray(coeffs, dtype=np.float64).ravel(), float(rhs)))
                    node_rows_carried += 1
                    node_budget -= 1
            if add_rows:
                A_cur = sp.vstack(
                    [A_cur, sp.csr_matrix(np.vstack([a for a, _ in add_rows]))], format="csr"
                )
                b_cur = np.concatenate([b_cur, [r for _, r in add_rows]])
                if mask_cur is not None:
                    mask_cur = np.concatenate([mask_cur, np.ones(len(add_rows), dtype=bool)])
            restarts += 1
            if best_acc[0] is not None:
                seed = best_acc[0]
            elif res.x is not None and res.objective is not None:
                seed = np.asarray(res.x, dtype=np.float64)
            if not out_of_time:
                continue
            # Out of wall after a restart stop: a limit, never a certificate.
            final = MILPResult(
                status=SolveStatus.ITERATION_LIMIT,
                x=res.x,
                objective=res.objective,
                bound=running_bound,
                node_count=nodes_total,
                wall_time=time.perf_counter() - t_start,
                callback_stats=stats,
            )
        else:
            # The final tree supplies status, point and (when OPTIMAL) its own
            # certified bound. A limit exit publishes the best bound any tree proved.
            final = res
            if res.status == SolveStatus.ITERATION_LIMIT and running_bound is not None:
                final.bound = running_bound
            final.node_count = nodes_total
            final.wall_time = time.perf_counter() - t_start
        if best_acc[0] is not None:
            if final.status == SolveStatus.INFEASIBLE:
                # A point was accepted, so the call is not infeasible: the final tree
                # lost the seed. Report the accepted point, uncertified.
                final = MILPResult(
                    status=SolveStatus.ITERATION_LIMIT,
                    x=best_acc[0],
                    objective=best_acc[1],
                    bound=running_bound,
                    node_count=nodes_total,
                    wall_time=time.perf_counter() - t_start,
                    callback_stats=final.callback_stats,
                )
            elif final.x is None or final.objective is None:
                final.x, final.objective = best_acc[0], best_acc[1]
        out_stats = dict(final.callback_stats or {})
        out_stats.update(totals)
        out_stats["restarts"] = restarts
        out_stats["restart_rows_lazy"] = lazy_rows_carried
        out_stats["restart_rows_node"] = node_rows_carried
        out_stats["terminate_calls"] = caller_calls[0]
        out_stats["terminated"] = bool(caller_stop[0])
        # #2591: the last tree's OWN bound, before the restart merge above. A tree
        # that withdrew its certificate (-inf) is the one a stopping check-in came
        # from, and the merged bound would hide that behind an earlier tree's.
        out_stats["final_tree_bound"] = None if res.bound is None else float(res.bound)
        final.callback_stats = out_stats
        return final


def _row_key(coeffs, rhs: float) -> bytes:
    """Exact identity of a row ``coeffs @ x <= rhs`` (dedup of carried rows)."""
    arr = np.ascontiguousarray(np.asarray(coeffs, dtype=np.float64).ravel())
    return arr.tobytes() + np.float64(rhs).tobytes()


def solve_lp_warm_std(
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]],
    b_ub: Optional[np.ndarray],
    bounds: Optional[BoundList],
    in_basis: Optional[tuple[np.ndarray, np.ndarray]] = None,
    *,
    return_cert: bool = False,
    time_limit: Optional[float] = None,
):
    """Warm-startable **pure-LP** solve of ``min c^T x s.t. A_ub x <= b_ub, bounds``.

    Marshals the ``A_ub x <= b_ub`` form into standard form ``[A_ub | I] z = b_ub``
    (one explicit slack per row, structural columns first) and calls the Rust
    ``solve_lp_warm_py``. ``in_basis`` is a ``(col_status, basic_vars)`` pair from a
    previous solve of a *prefix* of the same column set (rows since appended); Rust
    extends it by making the appended slacks basic and dual-simplex re-optimizes.

    Returns ``(result, out_basis)``. ``out_basis`` is the final ``(col_status,
    basic_vars)`` to thread into the next re-solve (``None`` when the LP is not
    optimal). ``result`` is ``None`` for ``iter_limit``/``numerical`` exits so the
    caller can fall back to a cold/HiGHS path — and also for an ``optimal`` exit
    whose Neumaier–Shcherbina safe bound abstains (#1595): that vertex is not
    proven dual feasible, so its objective is never published as a bound.
    Soundness: the dual simplex
    converges to the LP optimum exactly as a cold solve (a bad basis is ignored
    inside Rust), so the returned objective/bound is unchanged — only the speed is.

    ``time_limit`` bounds this one LP in wall-clock seconds (``None`` = unbounded,
    the historical behaviour). It reaches ``SimplexOptions::deadline``, which the
    dual and primal pivot loops poll, so a stalling LP yields a limit exit instead of
    running past a budget its caller already computed. Without it every per-node LP
    budget on this path was silently dropped: on nvs24 one node LP ran **47 s**
    against the 0.2 s its caller passed (59 494 degenerate dual pivots, Bland never
    activated), turning a 3.9 s solve budget into 53 s. Soundness is untouched — a
    deadline exit returns ``None`` (an ``iter_limit``-class result) exactly as a
    pivot-cap exit does, never a bound.

    When ``return_cert`` is set, returns ``(result, out_basis, cert)`` with a
    :class:`LpWarmCert` built from the simplex's own duals / Farkas ray: a
    rigorous safe lower bound on an ``optimal`` solve, and an independently
    verified infeasibility proof on an ``infeasible`` one — both without a second
    external solve (issue #356).
    """
    from discopt._rust import solve_lp_warm_csc_py

    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = c_arr.shape[0]

    if A_ub is not None and b_ub is not None and np.size(b_ub) > 0:
        a_struct = (
            sp.csc_matrix(A_ub)
            if sp.issparse(A_ub)
            else sp.csc_matrix(np.asarray(A_ub, dtype=np.float64).reshape(-1, n))
        )
        b_vec = np.asarray(b_ub, dtype=np.float64).ravel()
    else:
        a_struct = sp.csc_matrix((0, n), dtype=np.float64)
        b_vec = np.zeros(0, dtype=np.float64)
    m = a_struct.shape[0]

    # Standard form ``[A_ub | I_m] z = b`` (one slack per row) assembled directly in
    # CSC, with the slack identity left implicit-sparse — the lifted relaxations are
    # ~0.3% dense, so the old dense ``a_std`` (np.zeros((m, n+m)) + np.eye(m)) was a
    # 431MB / O(m^2) allocation per solve that the Rust side then re-scanned. The
    # sparse matrix flows straight to the CSC-native simplex and the safe-bound /
    # Farkas helpers (both accept a SciPy sparse matrix). (issue #356)
    if m > 0:
        a_std = sp.hstack(
            [a_struct, sp.identity(m, format="csc", dtype=np.float64)], format="csc"
        ).tocsc()
    else:
        a_std = a_struct.tocsc()

    lb, ub = _marshal_col_bounds(bounds, n)
    lb_std = np.concatenate([lb, np.zeros(m)])
    ub_std = np.concatenate([ub, np.full(m, _INF)])
    c_std = np.concatenate([c_arr, np.zeros(m)])

    # #928: a COLD solve carrying a finite deadline starts the DUAL simplex from
    # the sign-matched slack basis when that basis is dual-feasible, because only
    # the dual loop has an anytime (monotone, bankable) lower bound to return when
    # the deadline fires — the cold primal proves nothing usable mid-run. An
    # ineligible LP (an open bound on a selected side) keeps the primal path.
    #
    # ``lp_cold_dual_start`` (default OFF) extends the SAME start to a cold solve
    # with no deadline, for a different reason: speed. On equality-rich lifted
    # relaxations the cold primal grinds — on the RLT-on QPLIB_1157 root LP it
    # exhausted ``max_iter`` after >150 s where this start returns the identical
    # optimum in 6.2 s. See ``SolverTuning.lp_cold_dual_start`` for the 8-LP table.
    # With the flag off, a deadline-free solve stays bit-identical to before.
    #
    # ``DISCOPT_LP_COLD_DUAL_REPAIR`` (default OFF, #2427): a cold solve runs the
    # route below under a pivot cap (``_cold_primal_pivot_cap``); when it stops at
    # that cap it is re-solved by the pure-LP route's
    # equilibrated dual from HiGHS's slack start (``cold_dual_csc``, with LP presolve
    # first when that is on). An LP the route below finishes under the cap is solved
    # exactly as with the flag off. On hda's root relaxation (3,076 x 1,147, entries
    # 2e-16..6.3e10) the cold primal ran 51,282 phase-1 pivots and 6.4 s to no
    # result; the cold dual returns -7062.846 in 1,379 pivots and 0.08 s.
    repair_on = _cold_dual_repair_enabled()
    was_cold = in_basis is None
    if in_basis is None and (
        (time_limit is not None and np.isfinite(time_limit)) or _cold_dual_start_enabled()
    ):
        in_basis = _dual_start_slack_basis(c_arr, lb, ub, m)

    cs0 = None if in_basis is None else np.ascontiguousarray(in_basis[0], dtype=np.int8)
    bv0 = None if in_basis is None else np.ascontiguousarray(in_basis[1], dtype=np.int64)
    # Only the cold PRIMAL is capped: a cold solve that already starts the dual from
    # the slack basis (the #928 deadline route) keeps its own path. Capping that one
    # too sent hda's 3,384-row root (full solve, 20 s) to a cold dual that failed:
    # bound -6995.665 -> -7035.540.
    capped = repair_on and was_cold and in_basis is None
    repair_lineage = repair_on and isinstance(in_basis, _ColdDualBasis)
    cap_kw = {"max_iter": _cold_primal_pivot_cap(n, m)} if capped else {}
    _t_start = time.perf_counter()

    with _timing.charge("rust"):
        status, x_full, obj, _iters, cs, bv, dual, ray = solve_lp_warm_csc_py(
            np.ascontiguousarray(c_std),
            m,
            n + m,
            np.ascontiguousarray(a_std.indptr, dtype=np.int64),
            np.ascontiguousarray(a_std.indices, dtype=np.int64),
            np.ascontiguousarray(a_std.data, dtype=np.float64),
            np.ascontiguousarray(b_vec),
            np.ascontiguousarray(lb_std),
            np.ascontiguousarray(ub_std),
            cs0,
            bv0,
            time_limit_s=time_limit,
            **cap_kw,
        )
    cold_dual = False
    # Only the cap's own early exit is diverted. A ``numerical`` exit keeps the
    # existing recovery (the caller's equilibrated retry): on nvs05 diverting it too
    # sent 36 cold LPs to the cold dual and cost 25% wall for an identical tree.
    if capped and status == "iter_limit":
        left = None
        if time_limit is not None and np.isfinite(time_limit):
            left = float(time_limit) - (time.perf_counter() - _t_start)
        # A deadline exit is not a numerical failure: the budget is spent.
        if left is None or left > 0.0:
            COLD_DUAL_DIVERSIONS[status] += 1
            cold_dual = True
            with _timing.charge("rust"):
                status, x_full, obj, _iters, cs, bv, dual, ray = solve_lp_warm_csc_py(
                    np.ascontiguousarray(c_std),
                    m,
                    n + m,
                    np.ascontiguousarray(a_std.indptr, dtype=np.int64),
                    np.ascontiguousarray(a_std.indices, dtype=np.int64),
                    np.ascontiguousarray(a_std.data, dtype=np.float64),
                    np.ascontiguousarray(b_vec),
                    np.ascontiguousarray(lb_std),
                    np.ascontiguousarray(ub_std),
                    None,
                    None,
                    time_limit_s=left,
                    cold_dual=True,
                )
    # ``cold_dual_csc`` returns an empty basis when a logical ended basic: no usable
    # warm start and no column status to verify a bound against.
    if cs is not None and (np.size(cs) != n + m or np.size(bv) != m):
        cs, bv = None, None
    # HiGHS's unscaled clean-up (as in ``RustEngine``, highs-mip-replacement-plan
    # 8.27): the cold dual solves an equilibrated copy, and its mapped-back dual
    # carries the scaled solve's tolerance into the certified bound. Re-solve this
    # exact LP warm from its basis and keep that answer when it is optimal.
    if cold_dual and status == "optimal" and cs is not None:
        with _timing.charge("rust"):
            re = solve_lp_warm_csc_py(
                np.ascontiguousarray(c_std),
                m,
                n + m,
                np.ascontiguousarray(a_std.indptr, dtype=np.int64),
                np.ascontiguousarray(a_std.indices, dtype=np.int64),
                np.ascontiguousarray(a_std.data, dtype=np.float64),
                np.ascontiguousarray(b_vec),
                np.ascontiguousarray(lb_std),
                np.ascontiguousarray(ub_std),
                np.ascontiguousarray(cs, dtype=np.int8),
                np.ascontiguousarray(bv, dtype=np.int64),
                time_limit_s=time_limit,
            )
        if re[0] == "optimal":
            status, x_full, obj, _iters, cs, bv, dual, ray = re

    def _result_basis_cert():
        x_struct = np.asarray(x_full, dtype=np.float64)[:n]
        if status == "optimal":
            # Rigorous safe lower bound from the simplex's own row duals (sound at
            # any conditioning — never above the true optimum), reported as the
            # ``bound`` so a caller can fathom on it without an independent solve.
            # ``objective`` stays the raw vertex value; ``bound`` is the certified
            # one (the safe bound, clamped to never exceed the raw value, since a
            # well-conditioned raw value <= safe bound is itself sound and tighter).
            safe = _safe_lp_lower_bound(dual, c_std, a_std, b_vec, lb_std, ub_std)
            if safe is not None:
                SAFE_BOUND_OUTCOMES["ns"] += 1
            elif dual is not None and cs is not None:
                # #1595 / #1597 review N1: the NS bound abstains on a column with
                # an open side whose reduced cost is zero only up to rounding —
                # in practice a *basic* free or one-sided-open column. Evaluate
                # weak duality at the exact basis dual instead, where every basic
                # reduced cost is exactly zero (rigorous; see the function).
                safe = _safe_lp_lower_bound_basis(
                    dual, c_std, a_std, b_vec, lb_std, ub_std, np.asarray(cs)
                )
                if safe is not None:
                    SAFE_BOUND_OUTCOMES["basis_verified"] += 1
            # #2427 (``DISCOPT_LP_COLD_DUAL_REPAIR``, default OFF): on a cold-dual
            # solve or a warm solve from its basis (``_ColdDualBasis``), repair the
            # duals when the certified bound trails the vertex value; keep the higher.
            if (
                (cold_dual or repair_lineage)
                and dual is not None
                and np.isfinite(float(obj))
                and (
                    safe is None
                    or float(obj) - float(safe) > _REPAIR_MIN_GAP * max(1.0, abs(float(obj)))
                )
            ):
                repaired = _ns_dual_repair(
                    np.asarray(dual, dtype=np.float64),
                    c_std,
                    a_std,
                    b_vec,
                    lb_std,
                    ub_std,
                    float(obj),
                )
                if repaired is not None and (safe is None or repaired > safe):
                    safe = repaired
                    SAFE_BOUND_OUTCOMES["ns_repaired"] += 1
            if safe is None:
                SAFE_BOUND_OUTCOMES["declined"] += 1
                # #1595: no rigorous bound exists for this "optimal" vertex — it
                # is not proven dual feasible (a wrong-signed reduced cost on an
                # open side, or one too close to zero to sign). The raw ``obj`` is
                # then an upper estimate of the LP minimum, not a lower bound, and
                # publishing it as ``bound`` was a false bound (0 against a true -1
                # on the issue witness). Report it unproven: result ``None`` is the
                # existing fallback signal (as for iter_limit / numerical), so every
                # caller re-solves on its generic path instead of trusting it.
                return (
                    None,
                    None,
                    LpWarmCert(
                        safe_bound=None,
                        farkas_certified=False,
                        dual=np.asarray(dual, dtype=np.float64) if dual is not None else None,
                        col_status=np.asarray(cs) if cs is not None else None,
                    ),
                )
            bound = min(float(obj), float(safe))
            return (
                MILPResult(
                    status=SolveStatus.OPTIMAL,
                    x=x_struct,
                    objective=float(obj),
                    bound=bound,
                    node_count=0,
                ),
                (
                    None
                    if cs is None
                    else (
                        _ColdDualBasis((np.asarray(cs), np.asarray(bv)))
                        if cold_dual or repair_lineage
                        else (np.asarray(cs), np.asarray(bv))
                    )
                ),
                LpWarmCert(
                    safe_bound=(None if safe is None else float(safe)),
                    farkas_certified=False,
                    # Additive marginals (cert:T2.4a): row duals ``y`` and the final
                    # column status. Reduced costs ``d = c - A^T y`` are derived by
                    # the consumer from ``dual``; exposing the raw dual keeps this a
                    # pure plumbing change (no new math here).
                    dual=np.asarray(dual, dtype=np.float64) if dual is not None else None,
                    col_status=np.asarray(cs) if cs is not None else None,
                ),
            )
        if status == "infeasible":
            certified = _farkas_certified_std(dual, a_std, b_vec, lb_std, ub_std)
            return (
                MILPResult(status=SolveStatus.INFEASIBLE, node_count=0),
                None,
                LpWarmCert(safe_bound=None, farkas_certified=certified),
            )
        if status == "unbounded":
            return (
                MILPResult(status=SolveStatus.UNBOUNDED, node_count=0),
                None,
                LpWarmCert(safe_bound=None, farkas_certified=False),
            )
        # iter_limit / numerical: no clean optimum — signal fallback (result None).
        # But if the engine exported a dual candidate from the broken basis (#517),
        # carry a Neumaier–Shcherbina safe lower bound in the cert. It is valid for
        # ANY multiplier vector, so a drifted-basis dual only loosens it — never
        # lifts it above the optimum. The caller (behind a default-OFF flag) uses it
        # only as a last-resort floor when nothing else produced a bound.
        safe = None
        if dual is not None and np.size(dual):
            safe = _safe_lp_lower_bound(dual, c_std, a_std, b_vec, lb_std, ub_std)
        # #671: on a numerical break-down, optionally recover a *tight* bound by
        # re-solving a few RHS-regularized neighbours and keeping the tightest NS
        # bound their duals imply (max over the sweep — always a valid lower bound,
        # so never looser than candidate A above, never unsound). Flag default-OFF;
        # in-house simplex only; the NS bound is evaluated against the ORIGINAL
        # ``b_vec`` for every tau.
        from discopt.solver_tuning import current as _tuning_current

        if _tuning_current().lp_iterative_refinement:
            refined = _refined_safe_bound_regularized(
                solve_lp_warm_csc_py,
                c_std,
                a_std,
                b_vec,
                lb_std,
                ub_std,
                m,
                n,
                time_limit=time_limit,
            )
            if refined is not None and (safe is None or refined > safe):
                safe = refined
        return (
            None,
            None,
            LpWarmCert(
                safe_bound=(None if safe is None else float(safe)),
                farkas_certified=False,
            ),
        )

    result, out_basis, cert = _result_basis_cert()
    if return_cert:
        return result, out_basis, cert
    return result, out_basis
