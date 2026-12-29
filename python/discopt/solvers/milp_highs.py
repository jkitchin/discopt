"""HiGHS matrix-form MILP backend for the OA / GDP-LOA **master** (issue #1060).

Why this exists when #356 removed HiGHS
=======================================
#356 took HiGHS off the *per-node LP* path of the spatial branch-and-bound, where
the in-house Rust simplex gives a rigorous, warm-startable bound and HiGHS did
not. That decision is untouched here: this module is never in the ``"auto"``
fallback order and never solves a spatial-B&B node. It is an **opt-in master
engine** (``milp_solver="highs"``) for the MIP-NLP family, whose master is a
plain MILP whose only product is a dual bound and an integer point.

The measured reason (#1060, ``rsyn0840m`` master, n=280, 1029 rows, 104 binaries,
published master optimum -482.206969, root LP -2778.1802164922506 — identical to
HiGHS's to 4.09e-12, so the *relaxation* is right and only the search differs):

===============================================  ============  ==========
root loop                                        bound         gap closed
===============================================  ============  ==========
in-house driver, knapsack cover + GMI (today)      -2778.18         0.0%
  + MIR and aggregation c-MIR                      -2536.13        10.5%
  + probing-derived implied bounds                 -1912.49        37.7%
  all of the above, iterated to tailing-off        -1685.31        47.6%
HiGHS, all families, node 0                         -801.81        86.1%
===============================================  ============  ==========

HiGHS then finishes that master in **92 nodes / 0.42 s**; the in-house driver was
still at a -802.77 bound after 655 003 nodes and 60 s, *even when seeded with the
exact optimum* — so the deficiency is dual, not primal, and it is a cut-arsenal
gap (clique, flow cover, tableau-aggregated c-MIR, path) that a root loop built
from the families in-tree provably cannot close: iterating those to tailing-off
plateaus at 47.6%.

Soundness contract
==================
``bound`` is HiGHS's ``mip_dual_bound`` and nothing else. Reading the incumbent as
a bound would inflate the OA global LB past the true optimum and falsely certify
optimality — the failure :class:`~discopt.solvers.MILPResult` documents. When
HiGHS reports no usable dual bound, ``bound`` is ``None``; it is never synthesized.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Optional, Union

import numpy as np
import scipy.sparse as sp

from discopt.solvers import MILPResult, SolveStatus
from discopt.solvers._gap import requested_abs_gap as _requested_abs_gap
from discopt.solvers.lp_milp_highs import _PRESOLVE_RULE_SPARSIFY, MILP_PRESOLVE_RULE_OFF
from discopt.solvers.milp_simplex import _INF, BoundList, _marshal_col_bounds, _open_default_box

logger = logging.getLogger(__name__)

# #1634: every master solve here switches off the HiGHS presolve rule the
# pure-MILP route does (:data:`~discopt.solvers.lp_milp_highs.MILP_PRESOLVE_RULE_OFF`,
# rule 13, ParallelRowsAndCols). Measured on the #1634 generator written with explicit
# slacks (``A x + s = b``) plus a convex quadratic, so it takes the convex-MINLP route
# with OA on this master: 35/1200 false certificates on main (seed 181 at cost scale
# 1e-3 certified 0.02082 against an enumerated 0.00801). The same masters through this
# backend directly: 35/1200 false bounds with HiGHS defaults, 1/1200 with rule 13 off.
#: The ``presolve_rule_off`` value every master solve here sets: the pure-MILP route's
#: rule 13 (#1634) plus sparsify (rule 14). The route dropped sparsify in #2335; the
#: masters keep it as a documented choice, not a cycle guard (highspy >= 1.16 does not
#: cycle). Why, and what would change it, is the #2335 record at
#: :data:`~discopt.solvers.lp_milp_highs._PRESOLVE_RULE_SPARSIFY`: on the lazy master
#: over tls2, portfol_roundlot and syn/rsyn, sparsify on did not beat off (certified
#: 64/108 vs 65/108 runs, better incumbent 3 vs 7 on the uncertified rows).
MASTER_PRESOLVE_RULE_OFF = MILP_PRESOLVE_RULE_OFF | _PRESOLVE_RULE_SPARSIFY
#: Row/bound slack the #1634 cross-check grants a point before it counts as verified,
#: relative to ``max(1, |rhs|, |a| @ |x|)``. A verified point is only ever used to
#: LOWER a bound, so a loose value errs toward a weaker bound, never a false one.
_VERIFY_REL = 1e-6
#: Integrality slack for the same check (CLAUDE.md: integrality 1e-5).
_VERIFY_INT = 1e-5
#: #1759: a cut term whose largest magnitude over its finite column box is at most
#: this fraction of the row's largest term is dropped (on its valid side) rather
#: than allowed to scale the row toward ``large_matrix_value``. Dropping it loosens
#: the row by at most this fraction of its largest term -- five orders below
#: HiGHS's default ``primal_feasibility_tolerance`` (1e-7) -- so no master point it
#: admits is one HiGHS would not already have accepted within tolerance.
_NEGLIGIBLE_REL = 1e-12
#: Opt-out for the #1759 rule (``=0`` restores the pre-#1759 scale choice, in
#: which every liftable term may set the row's scale). Default ON: measured on the
#: #1759 panel (portfolio, squfl-class and the in-repo MINLPLib corpus, both
#: HiGHS-master routes) with no certification regression; kept so the shipped
#: default can be A/B'd.
DROP_NEGLIGIBLE_ENV = "DISCOPT_HIGHS_DROP_NEGLIGIBLE"


def _drop_negligible_enabled() -> bool:
    from discopt.solver_tuning import _env_flag

    return _env_flag(DROP_NEGLIGIBLE_ENV, default=True)


from discopt._optional_highs import MissingHighsError as HighsBackendUnavailable  # noqa: E402, F401
from discopt._optional_highs import (  # noqa: E402
    last_refusal,
    run_checked,
    run_highs,
    wrap_callback,
)


def _require_highspy():
    from discopt._optional_highs import require_highspy

    return require_highspy("milp_solver='highs' (the HiGHS MILP master)")


def _hand_highs_col_bounds(bounds: Optional[BoundList], n: int) -> tuple[np.ndarray, np.ndarray]:
    """The column bounds HiGHS is given: the declared ones with the default box opened.

    ``DEFAULT_VARIABLE_BOUND = 9.999e19`` is the box of a column declared with no
    bound and *means* no bound, but it is below both discopt's ``1e20`` sentinel and
    HiGHS's own infinity, so it reached HiGHS as a finite bound. HiGHS computing at that
    scale certified a FALSE optimum: on the clay0203 GDP master
    (``python/tests/data/milp_default_box_clay0203_master.npz``, 6 of 30 columns at the
    default box) ``solve_milp`` returned OPTIMAL with bound 41573.26 -- the primary solve
    41595.42, the #1634 presolve-free cross-solve 41573.26, so the cross-check passed a
    false bound -- against a true optimum of 41420.272 that the Rust engine, SCIP and
    HiGHS over the opened box all reach (found by the highs-parity P0.4 master replay).
    The Rust adapter has opened the box since the same instance's Rust false optimum
    (:func:`~discopt.solvers.milp_simplex._open_default_box`); this is the same map.

    Opening a side only relaxes the master, so every bound HiGHS returns stays valid
    for the declared master and an infeasibility proof stays a proof; every point is
    still verified against the DECLARED arrays (:func:`_verified_objective`). This
    replaces #1917's narrower fix, which re-solved over the opened box only when the
    presolve-free cross-solve failed to confirm and so missed a confirmed false bound.
    """
    lb, ub = _marshal_col_bounds(bounds, n)
    return _open_default_box(lb, ub)


def _to_highs_inf(arr: np.ndarray, highspy) -> np.ndarray:
    """Map discopt's ``1e20`` open-bound sentinel onto HiGHS's own infinity.

    discopt treats ``|v| >= 1e20`` as unbounded (CLAUDE.md), HiGHS uses ``1e30``.
    Handing HiGHS a literal ``1e20`` would make an open bound a *finite* one and
    silently change the model, so the sentinel is translated rather than passed.
    """
    out = np.array(arr, dtype=np.float64, copy=True)
    out[out >= _INF] = highspy.kHighsInf
    out[out <= -_INF] = -highspy.kHighsInf
    return out


def _highs_matrix_window(h, highspy) -> tuple[float, float]:
    """HiGHS's ``(small_matrix_value, large_matrix_value)`` -- the window it accepts.

    An entry at or below the small value is DROPPED and reported as ``kWarning``;
    one at or above the large value is refused outright. Both are read from the live
    solver rather than hardcoded, so a caller that moves either option stays in sync
    with the row preparation below instead of silently disagreeing with it.
    """
    out = []
    for key in ("small_matrix_value", "large_matrix_value"):
        st, val = h.getOptionValue(key)
        if st != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS would not report {key} (status {st})")
        out.append(float(val))
    return out[0], out[1]


def _violates_pending(a: np.ndarray, r: float, x: np.ndarray) -> bool:
    """Whether ``x`` violates the pending lazy row ``a @ x <= r`` (#1658).

    The threshold is the smaller of a ``1e-9`` relative test and OA's separator
    test (``1e-6 * min(1, |a|_inf)``, ``oa.collect_new_lazy_cuts``), so every
    point the separator would call violated is declined here too. With the
    relative test alone, a row of norm 1e-5 left a window -- violations between
    1e-11 and 1e-9 -- in which neither the decline nor the separator acted
    (review of #1673). Declining more is always safe: the point is offered again
    by the rebuilt tree, where the row is present.
    """
    a_norm = float(np.max(np.abs(a))) if a.size else 0.0
    tol = min(1e-9 * max(1.0, abs(r)), 1e-6 * min(1.0, a_norm))
    return float(np.dot(a, x)) > r + tol


class HighsRowRefusal(ValueError):
    """A row HiGHS cannot take without silently changing it (see :func:`_prepare_cut_row`).

    A ``ValueError`` subclass, so every existing ``except ValueError`` still catches it;
    the type lets :func:`solve_milp_point` answer this refusal, and only this one, with
    an ``ERROR`` result its callers' engine fallback acts on.
    """


def _prepare_cut_row(
    coeffs: np.ndarray,
    rhs: float,
    lb: np.ndarray,
    ub: np.ndarray,
    small_tol: float,
    large_tol: float,
    *,
    lift_to_unit: bool = False,
    drop_negligible: bool = True,
    columns: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Make ``coeffs @ x <= rhs`` safe to hand :meth:`highspy.Highs.addRow`.

    ``columns``, when given, names the model column of each entry of ``coeffs`` (a
    row passed by its nonzeros, :func:`_fit_rows_to_window`); it is used only to name
    the columns in a refusal. The returned indices are positions in ``coeffs``.

    ``drop_negligible`` (#1759) keeps a term from setting the row's scale when its
    largest magnitude over the (finite) column box is at most ``_NEGLIGIBLE_REL``
    of the row's largest term; such a term is dropped on its valid side in step 2
    rather than rescued by scaling the whole row toward ``large_matrix_value``.

    ``lift_to_unit`` (#1658) additionally lifts a row whose largest coefficient is
    below 1 into [1, 2) by a power of two. Only the LP/NLP-BB lazy rows ask for it
    (see the comment at the lift); the whole-model fitting that serves the OA,
    GOA and GDP masters leaves it off, so those masters are unchanged.

    HiGHS silently discards any matrix entry with ``|value| <= small_matrix_value``
    and reports the discard as ``kWarning`` -- neither an error nor a clean add.
    Both readings are wrong: treating it as a rejection killed every ``squfl``
    instance under ``lp_nlp_bb`` (#1066; ``squfl025-040`` died in 1.0 s), and
    treating it as a clean add would let HiGHS *change the cut* behind the
    separator's back. So the row is fitted to HiGHS's window here:

    1. **Scale.** An OA cut is an inequality, so multiplying it by any ``s > 0``
       leaves it mathematically identical. ``squfl025-040``'s first cut spans
       ``2.05e-19`` to ``114`` -- 21 orders -- but HiGHS's window is 24 wide, so the
       whole row fits once lifted. ``s`` is rounded down to a power of two, which
       makes the scaled row *bit-for-bit* the original one rescaled: no coefficient
       is perturbed, so there is no question of a rounding-tightened cut.
    2. **Drop what still will not fit**, on the valid side only: with ``rhs``
       untouched when ``a_j * x_j >= 0`` over the whole column box (removing a
       non-negative term can only make the row easier to satisfy), otherwise with
       ``rhs`` loosened by the most that term can contribute. Either way the result
       is *implied by* the original row -- every point the cut kept, it keeps.
    3. **Refuse loudly** when neither applies, rather than ship a row that is not
       implied by the cut.

    The unboundedness test is on the *bound* (``>= _INF``), never on the product:
    ``1e-9 * 1e20`` is an unremarkable ``1e11``, which is exactly how an open bound
    sneaks past a finiteness check (CLAUDE.md).
    """
    nz = np.flatnonzero(coeffs)
    if nz.size == 0:
        return nz, coeffs[nz], rhs

    a_abs = np.abs(coeffs[nz])
    a_max = float(np.max(a_abs))
    # The largest scale the big end tolerates, i.e. without bringing it within a
    # decade of the value HiGHS refuses. Scale UP only: scaling down would push
    # entries that fit today below the threshold.
    scale_cap = large_tol / (10.0 * a_max)
    # Only terms this scale can actually lift clear of the drop threshold get a
    # say in how far to scale. A term too small to be rescued is dropped below no
    # matter what, so letting it set the scale buys nothing and costs the whole
    # row its conditioning -- measured on ``squfl020-150`` (#1066): a perspective
    # row at reference ``z=1.2e-16`` spans 3e-32 (its ``q*z**2`` term) to 1, the
    # 3e-32 drove ``headroom`` to 46, and ``2**46 * 3e-32 = 2.1e-18`` was still
    # under ``small_matrix_value`` and dropped -- so the row was scaled by
    # 7.04e13 to rescue a term it discarded, and what reached the master was a
    # redundant ``s_k >= 0`` carrying a 7.04e13 coefficient.
    if a_max >= large_tol:
        # The big end is one HiGHS REFUSES (kError), not drops: scale the row DOWN,
        # by a power of two so it stays the same inequality bit-for-bit. Measured on
        # ``clay0303hfsg`` with rows scaled by up to 1e6: OA cut coefficients reached
        # 1.6e22 and the whole master was rejected. Whatever this pushes under
        # ``small_tol`` is handled below like any other tiny term -- dropped on its
        # valid side, or refused.
        scale = 2.0 ** math.floor(math.log2(scale_cap))
        coeffs = coeffs * scale
        rhs *= scale
    else:
        can_lift = a_abs * scale_cap > small_tol
        if drop_negligible and _drop_negligible_enabled():
            # #1759: a term that cannot move the row anywhere in the column box gets
            # no say in the scale either. Measured on a big-M portfolio OA master:
            # cuts linearized at x_i ~ 1e-22 carried a 2*d_i*x_i ~ 1e-22 gradient
            # entry next to a -1 on the epigraph column; rescuing it scaled the row
            # by 2**44, entries reached -1.76e13, and HiGHS answered "Solve error"
            # on a master that solves to optimality unscaled -- every master from
            # OA iteration 26 on, so OA looped to the time limit. The rescued term
            # was worth at most 4e-23 on a row whose terms reach 0.4. It is dropped
            # below on its valid side instead (rhs loosened by its worst case,
            # under ``_NEGLIGIBLE_REL`` of the row), and the row keeps its scale.
            # Only terms with a FINITE box on both sides qualify: their effect has
            # a bound to compare. Equality rows pass ``drop_negligible=False``,
            # since they have no valid side to drop on.
            reach = np.maximum(np.abs(lb[nz]), np.abs(ub[nz]))
            bounded = reach < _INF
            term = np.where(bounded, a_abs * np.where(bounded, reach, 0.0), np.inf)
            ref = float(np.max(term[bounded])) if bounded.any() else a_max
            negligible = bounded & (term <= _NEGLIGIBLE_REL * max(ref, a_max))
            can_lift &= ~negligible
        # ``a_max`` itself always qualifies (``a_max * scale_cap`` is
        # ``large_tol/10``, far above ``small_tol``), so this is never empty.
        can_lift |= a_abs == a_max
        liftable = a_abs[can_lift]
        a_min = float(np.min(liftable))
        room = min(10.0 * small_tol / a_min, scale_cap)
        headroom = math.floor(math.log2(room))
        # #1658: a row whose largest coefficient is below 1 is also lifted until it
        # is in [1, 2). HiGHS judges a row against an ABSOLUTE feasibility
        # tolerance, so on a row with coefficients ~5.5e-5 (flay03m, rows scaled by
        # 10^U(-6,6)) a master point violating an OA cut by 1.2e-2 per unit of
        # coefficient read as feasible (6.6e-7 raw), and LP/NLP-BB stopped 3.3e-4
        # short of the optimum. Exact for the same reason as above, and capped by
        # the same ``scale_cap``.
        if lift_to_unit and a_max < 1.0:
            headroom = max(
                headroom,
                min(math.ceil(-math.log2(a_max)), math.floor(math.log2(scale_cap))),
            )
        if headroom > 0:
            scale = 2.0**headroom
            coeffs = coeffs * scale
            rhs *= scale

    tiny = (coeffs != 0.0) & (np.abs(coeffs) <= small_tol)
    if not tiny.any():
        nz = np.flatnonzero(coeffs)
        return nz, coeffs[nz], rhs

    a = coeffs[tiny]
    lo, hi = lb[tiny], ub[tiny]
    # ``a_j * x_j >= 0`` everywhere: a positive coefficient on a non-negative
    # column, or a negative one on a non-positive column. Those drop for free.
    free = np.where(a > 0.0, lo >= 0.0, hi <= 0.0)
    # Otherwise rhs must absorb the term's worst contribution, which needs the
    # bound on the binding side to be finite.
    binding_open = np.where(a > 0.0, lo <= -_INF, hi >= _INF)
    stuck = ~free & binding_open
    if stuck.any():
        bad = np.flatnonzero(tiny)[stuck][:5]
        if columns is not None:
            bad = np.asarray(columns)[bad]
        raise HighsRowRefusal(
            "cannot add this lazy cut to the HiGHS master: even rescaled it has "
            f"coefficients at or below HiGHS's small_matrix_value ({small_tol:g}) on "
            f"columns that are unbounded on the binding side (columns {bad.tolist()}), "
            "so HiGHS would drop those terms and no finite right-hand side can "
            "compensate. The cut would silently stop being valid. Bound those "
            "columns, or separate a cut that does not touch them."
        )
    absorb = ~free
    if absorb.any():
        aa, lo_a, hi_a = a[absorb], lo[absorb], hi[absorb]
        # One ulp up, because the loosening can be smaller than the ulp of ``rhs``
        # and round straight back off it -- which would leave the row a hair
        # TIGHTER than the one that is provably implied. Rounding the slack up is
        # always the safe direction: it can only weaken the cut.
        rhs = float(np.nextafter(rhs + float(np.sum(np.maximum(-aa * lo_a, -aa * hi_a))), np.inf))

    kept = coeffs.copy()
    kept[tiny] = 0.0
    nz = np.flatnonzero(kept)
    return nz, kept[nz], rhs


def _fit_rows_to_window(
    a: sp.csr_matrix,
    rhs: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    small_tol: float,
    large_tol: float,
    equality: bool,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Apply :func:`_prepare_cut_row` to every row with an entry HiGHS would not take.

    ``passModel`` drops ``|a_ij| <= small_matrix_value`` and answers ``kWarning``,
    and refuses the model (``kError``) on ``|a_ij| >= large_matrix_value``, exactly
    as ``addRow`` does, so a whole master built from OA cuts needs the same
    fitting the lazy path already gets. Rows with no such entry are returned
    bit-for-bit, so every master that HiGHS accepted before is unchanged.

    An equality row may only be *scaled* (power of two: exact); it has no valid
    side to drop a term on, so one that still holds a tiny entry after scaling is
    refused rather than silently perturbed.
    """
    if a.nnz == 0:
        return a, rhs
    misfit_row = np.zeros(a.shape[0], dtype=bool)
    rows_of_nz = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    a_abs = np.abs(a.data)
    misfit_row[rows_of_nz[(a_abs <= small_tol) | (a_abs >= large_tol)]] = True
    if not misfit_row.any():
        return a, rhs
    # #2492: each misfit row is fitted on its own nonzeros, not on a dense copy of the
    # row, and the matrix is reassembled from row slices. ``_prepare_cut_row`` reads
    # only a row's nonzero positions (in column order) and returns positions into what
    # it was given, so the result is the dense route's bit for bit
    # (``test_highs_master_matrix_window``); the dense route cost O(rows x columns): 23 s
    # of Python on the 15413 misfit rows of an undercover sub-MIP (pooling_sppb5stp,
    # 9191 columns), where HiGHS then solved the MILP in under 1 s.
    a = sp.csr_matrix(a, copy=True)
    a.sum_duplicates()  # sorted column indices, one entry per column: the dense order
    rhs = rhs.copy()
    indptr, indices, data = a.indptr, a.indices, a.data
    new_idx: list[np.ndarray] = []
    new_val: list[np.ndarray] = []
    counts = np.diff(indptr).astype(np.int64)
    for i in range(a.shape[0]):
        lo_p, hi_p = int(indptr[i]), int(indptr[i + 1])
        cols, vals = indices[lo_p:hi_p], data[lo_p:hi_p]
        if not misfit_row[i]:
            new_idx.append(cols)
            new_val.append(vals)
            continue
        nnz_before = int(np.count_nonzero(vals))
        pos, kept, new_rhs = _prepare_cut_row(
            vals.astype(np.float64, copy=True),
            float(rhs[i]),
            lb[cols],
            ub[cols],
            small_tol,
            large_tol,
            drop_negligible=not equality,
            columns=cols,
        )
        if equality and pos.size != nnz_before:
            raise HighsRowRefusal(
                f"equality row {i} of the HiGHS master has coefficients at or below "
                f"HiGHS's small_matrix_value ({small_tol:g}) that no exact rescaling "
                "lifts clear of it; HiGHS would drop them and the row would change."
            )
        new_idx.append(cols[pos])
        new_val.append(np.asarray(kept, dtype=np.float64))
        counts[i] = pos.size
        rhs[i] = new_rhs
    out_ptr = np.concatenate(([0], np.cumsum(counts)))
    out = sp.csr_matrix((np.concatenate(new_val), np.concatenate(new_idx), out_ptr), shape=a.shape)
    return out, rhs


def _mip_row_scaling_hazard(
    a_csc: sp.spmatrix, int_mask: Optional[np.ndarray], large_tol: float
) -> Optional[tuple[int, float]]:
    """The first row HiGHS's MIP solver would scale past its own matrix window, or ``None``.

    HiGHS's MIP presolve (``HPresolve::scaleMIP``, HiGHS 1.16) multiplies every row
    holding a continuous column by ``2**round(-log2 m_c)``, ``m_c`` the row's largest
    continuous ``|a_ij|``, and leaves integer columns unscaled. A row whose largest
    integer term ``m_i`` dwarfs ``m_c`` therefore leaves presolve with an integer
    coefficient near ``m_i / m_c``. At or past ``large_matrix_value`` the MIP solver's
    own LP relaxation is refused by ``passModel``, the root LP is empty (0 columns,
    "LP solved to unexpected status: Empty"), and the RENS heuristic then reads that
    empty LP's bounds: a null dereference that kills the process
    (``HighsSearch::evaluateNode``), or with other numerics a final "Empty" status.
    Every coefficient handed in is inside the window, so :func:`_fit_rows_to_window`
    cannot see it: the hazard is the *ratio*, which no row scaling changes.

    Measured on the nonconvex pump's projection of gdplib syngas under the hull
    lowering (72 such rows, ratio 1e16: hull eps-perspective rows pairing a big-M
    near 3e13 on a binary with 1e-8 terms) and on its 5-row delta-debugged reduction
    (ratio 3e21), which segfaults the HiGHS 1.16.1 CLI. Dropping the tiny terms
    removes the crash; rescaling one row exactly leaves the crash or the "Empty"
    status.

    Conservative: rounding the scale to a power of two can multiply the ratio by up
    to ``sqrt(2)``, so a row is flagged at ``ratio * sqrt(2) >= large_tol``. It may
    flag a row HiGHS's presolve would have removed first; a false hit costs one point
    MILP on the other engine, never an answer.
    """
    if int_mask is None or a_csc.nnz == 0:
        return None
    is_int = np.asarray(int_mask, dtype=bool)
    if not is_int.any() or is_int.all():
        return None
    a = sp.csr_matrix(a_csc)
    col_is_int = is_int[a.indices]
    a_abs = np.abs(a.data)
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    max_int = np.zeros(a.shape[0])
    max_cont = np.zeros(a.shape[0])
    np.maximum.at(max_int, rows[col_is_int], a_abs[col_is_int])
    np.maximum.at(max_cont, rows[~col_is_int], a_abs[~col_is_int])
    mixed = (max_int > 0) & (max_cont > 0)
    ratio = np.zeros(a.shape[0])
    ratio[mixed] = max_int[mixed] / max_cont[mixed]
    hit = np.flatnonzero(ratio * math.sqrt(2.0) >= large_tol)
    if hit.size == 0:
        return None
    return int(hit[0]), float(ratio[hit[0]])


def _stack_rows(
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]],
    b_ub: Optional[np.ndarray],
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]],
    b_eq: Optional[np.ndarray],
    n: int,
    highs_inf: float,
    window: Optional[tuple[np.ndarray, np.ndarray, float, float]] = None,
) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
    """Stack ``A_ub x <= b_ub`` and ``A_eq x == b_eq`` into HiGHS's row-range form.

    ``window=(lb, ub, small_tol, large_tol)`` fits every row to HiGHS's coefficient
    window first (:func:`_fit_rows_to_window`); without it rows pass as given.
    """
    blocks, lowers, uppers = [], [], []
    if A_ub is not None and b_ub is not None:
        a = sp.csr_matrix(A_ub, dtype=np.float64)
        rhs = np.asarray(b_ub, dtype=np.float64).ravel()
        if a.shape[1] != n or a.shape[0] != rhs.shape[0]:
            raise ValueError(f"A_ub {a.shape} inconsistent with c ({n},) / b_ub {rhs.shape}")
        if window is not None:
            a, rhs = _fit_rows_to_window(a, rhs, *window, equality=False)
        blocks.append(a)
        lowers.append(np.full(a.shape[0], -highs_inf))
        uppers.append(rhs)
    if A_eq is not None and b_eq is not None:
        a = sp.csr_matrix(A_eq, dtype=np.float64)
        rhs = np.asarray(b_eq, dtype=np.float64).ravel()
        if a.shape[1] != n or a.shape[0] != rhs.shape[0]:
            raise ValueError(f"A_eq {a.shape} inconsistent with c ({n},) / b_eq {rhs.shape}")
        if window is not None:
            a, rhs = _fit_rows_to_window(a, rhs, *window, equality=True)
        blocks.append(a)
        lowers.append(rhs)
        uppers.append(rhs)
    if not blocks:
        return sp.csc_matrix((0, n), dtype=np.float64), np.zeros(0), np.zeros(0)
    return (
        sp.vstack(blocks, format="csc"),
        np.concatenate(lowers),
        np.concatenate(uppers),
    )


#: HiGHS terminal status -> discopt status. Anything absent is an ERROR: a status
#: this module has not reasoned about must not be silently read as a clean exit.
def _status_map(highspy) -> dict:
    ms = highspy.HighsModelStatus
    return {
        ms.kOptimal: SolveStatus.OPTIMAL,
        ms.kInfeasible: SolveStatus.INFEASIBLE,
        ms.kUnbounded: SolveStatus.UNBOUNDED,
        ms.kUnboundedOrInfeasible: SolveStatus.UNBOUNDED,
        ms.kTimeLimit: SolveStatus.TIME_LIMIT,
        ms.kIterationLimit: SolveStatus.ITERATION_LIMIT,
        ms.kObjectiveBound: SolveStatus.CUTOFF,
        ms.kObjectiveTarget: SolveStatus.CUTOFF,
        ms.kSolutionLimit: SolveStatus.ITERATION_LIMIT,
        ms.kInterrupt: SolveStatus.ITERATION_LIMIT,
    }


def _clamp_nodes(max_nodes: int) -> int:
    """``max_nodes`` as HiGHS's ``mip_max_nodes`` accepts it: a 32-bit int >= 0."""
    from discopt.solvers.lp_milp_highs import _MAX_NODES_CAP

    return int(min(max(int(max_nodes), 0), _MAX_NODES_CAP))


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
    confirm_bound_from: Optional[float] = None,
) -> MILPResult:
    """Solve ``min c^T x  s.t.  A_ub x <= b_ub, A_eq x == b_eq`` with HiGHS.

    ``max_nodes`` caps the branch-and-bound nodes (HiGHS ``mip_max_nodes``,
    clamped to its 32-bit range), as it does on the simplex engine whose
    signature this shares. It used to be accepted and silently dropped, so a
    caller's node budget was never applied on this engine.

    Signature-compatible with :func:`discopt.solvers.milp_simplex.solve_milp`, so
    it drops into ``get_milp_solver``'s contract. ``bound`` is HiGHS's dual bound,
    held against a second, presolve-free HiGHS solve (#1634,
    :func:`_cross_check_presolve`) before it is returned.

    ``confirm_bound_from`` (#1658) lets a caller that will only *certify* a bound
    at or above some level skip the cross-solve below it: when the primary is
    not ``infeasible`` and its bound is below ``confirm_bound_from``, the primary
    is returned unconfirmed, marked ``callback_stats["presolve_cross_check"]
    ["confirmed"] = False``. Such a bound is HiGHS's word only (the #1634 panel
    measured 1/1200 false bounds with presolve on), so the caller must not treat it
    as certified. ``None`` (the default) cross-checks every claim, as before.
    """
    t0 = time.time()
    kw: dict[str, Any] = dict(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        integrality=integrality,
        gap_tolerance=gap_tolerance,
        mip_start=mip_start,
        max_nodes=max_nodes,
    )
    primary = _solve_milp_once(time_limit=time_limit, presolve=True, **kw)
    if primary.status == SolveStatus.ERROR:
        return _recover_from_error(primary, kw, time_limit, t0)
    if (
        confirm_bound_from is not None
        and primary.status != SolveStatus.INFEASIBLE
        and primary.bound is not None
        and float(primary.bound) < float(confirm_bound_from)
    ):
        primary.callback_stats = {
            **(primary.callback_stats or {}),
            "presolve_cross_check": {
                "ran": False,
                "confirmed": False,
                "primary_status": primary.status.value,
                "confirm_bound_from": float(confirm_bound_from),
            },
        }
        return primary
    res = _cross_check_presolve(primary, kw, time_limit, t0)
    diag = (res.callback_stats or {}).get("presolve_cross_check")
    if isinstance(diag, dict):
        diag["confirmed"] = True
    return res


def solve_milp_point(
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
) -> MILPResult:
    """One presolved HiGHS solve, for a caller that uses only the returned point (#2491).

    :func:`solve_milp` holds every bound against a second, presolve-free HiGHS solve
    (#1634, :func:`_cross_check_presolve`) and re-solves an errored primary the same way
    (#1759), because its callers publish the bound. A primal heuristic's MILP (the
    nonconvex pump's projection) reads only the point, which the caller verifies
    downstream, so the second solve is wasted work and is not run. It was also where
    highspy crashed the process: measured on the pump's projection of the
    ``test_1858_disjunct_rhs`` seed-41 hull model (137 rows, coefficients 1e-8 to 8e16
    after row fitting), the presolve-free solve segfaulted inside HiGHS while the
    presolved one returned.

    The result's ``bound`` and status are HiGHS's word only: never a certificate. An
    ``error`` is returned as is (no presolve-free retry).

    A row HiGHS cannot take unchanged (:class:`HighsRowRefusal`) is also answered with
    ``ERROR``, its reason in ``callback_stats["highs_refusal"]``, instead of raising:
    every caller of this entry has another engine for "HiGHS could not solve this",
    and the refusal is that case. Measured on gdplib ``gdp_col`` under the hull
    lowering: the pump's projection rows held a sub-window coefficient on a free
    column, and the raise escaped ``Model.solve`` past the pump's Rust fallback.
    :func:`solve_milp`, whose callers publish the bound, still raises.

    SAFETY GUARD (not a flag, not a graduation candidate): a model with a row
    :func:`_mip_row_scaling_hazard` flags is refused the same way, before HiGHS sees
    it. Such a row makes HiGHS 1.16's MIP solver dereference an empty LP relaxation
    and kill the process (gdplib syngas under the hull lowering), which no in-process
    fallback can catch. The rule is a property of the matrix, so a refusal costs one
    point MILP on the next engine, never an answer.
    """
    t0 = time.time()
    try:
        return _solve_milp_once(
            c,
            A_ub,
            b_ub,
            A_eq,
            b_eq,
            bounds,
            integrality,
            time_limit,
            gap_tolerance,
            None,
            presolve=True,
            max_nodes=max_nodes,
            refuse_scaling_hazard=True,
        )
    except HighsRowRefusal as exc:
        return MILPResult(
            status=SolveStatus.ERROR,
            wall_time=time.time() - t0,
            callback_stats={"highs_refusal": str(exc)},
        )


def _recover_from_error(
    primary: MILPResult, kw: dict, time_limit: Optional[float], t0: float
) -> MILPResult:
    """#1759: a primary HiGHS solve that errored is re-solved with presolve off.

    Measured on the optimization-book II.22 portfolio masters: HiGHS answered
    "Solve error" with presolve on and "Optimal" with it off, on the same rows. How
    often that holds is machine-dependent: under the legacy row scaling
    (``DISCOPT_HIGHS_DROP_NEGLIGIBLE=0``) one macOS run had 17 errored masters and
    the re-solve recovered 1 of them (single-option retries -- scale strategy, ipm,
    random seed -- reached at most 4/17). The cure for those rows is the
    drop-negligible rule; this re-solve is a second chance, not the fix. OA
    reads a master with no point as "add cuts at the box midpoint", which on a
    repeat error adds the same cuts every iteration, so an error is a loop until
    the time limit rather than one lost iteration.

    The re-solve is ONE HiGHS configuration, which the #1634 rule does not let
    certify a bound on its own, and the primary that would cross-check it is the
    one that errored. So the result carries the re-solve's point -- only if it
    verifies against the caller's own arrays (:func:`_verified_objective`) -- and
    no bound at all; ``OPTIMAL`` becomes ``ITERATION_LIMIT``. A re-solve that
    also errors, or has no verified point, returns the primary's ERROR unchanged.
    """
    diag: dict[str, object] = {"ran": False, "primary_status": primary.status.value}
    primary.callback_stats = {**(primary.callback_stats or {}), "presolve_cross_check": diag}
    remaining = None
    if time_limit is not None:
        remaining = float(time_limit) - (time.time() - t0)
        if remaining <= 0.0:
            diag["recovery"] = "no time budget left"
            return primary
    retry = _solve_milp_once(time_limit=remaining, presolve=False, **kw)
    diag.update(ran=True, cross_status=retry.status.value, recovery="presolve_off")
    # HiGHS can error after it has an incumbent; keep the better verified point.
    points = [(o, r.x) for r in (primary, retry) if (o := _verified_objective(kw, r.x)) is not None]
    if not points:
        diag["recovery"] = "presolve_off: no verified point"
        return primary
    obj, x_best = min(points, key=lambda p: p[0])
    logger.warning(
        "HiGHS master: primary solve errored; presolve-free re-solve gave a verified "
        "point (objective %.12g) and no bound claim (#1759)",
        obj,
    )
    retry.objective, retry.x = obj, np.asarray(x_best, dtype=np.float64)
    retry.bound = retry.gap = None
    if retry.status == SolveStatus.OPTIMAL:
        retry.status = SolveStatus.ITERATION_LIMIT
    retry.node_count += max(primary.node_count, 0)
    retry.wall_time = time.time() - t0
    # Nothing is left to confirm: the result makes no bound claim.
    diag["confirmed"] = True
    retry.callback_stats = {**(retry.callback_stats or {}), "presolve_cross_check": diag}
    return retry


def is_unconfirmed(res: MILPResult) -> bool:
    """True iff *res* is a :func:`solve_milp` result returned unconfirmed (#1658)."""
    diag = (res.callback_stats or {}).get("presolve_cross_check")
    return isinstance(diag, dict) and diag.get("confirmed") is False


def confirm_bound(
    primary: MILPResult,
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]] = None,
    b_eq: Optional[np.ndarray] = None,
    bounds: Optional[BoundList] = None,
    integrality: Optional[np.ndarray] = None,
    time_limit: Optional[float] = None,
    gap_tolerance: float = 1e-4,
    mip_start: Optional[np.ndarray] = None,
) -> MILPResult:
    """Run the deferred #1634 cross-solve on a result :func:`solve_milp` left unconfirmed.

    For a caller that passed ``confirm_bound_from`` and later decides it does need
    the bound certified (#1680: the Lagrangian dual confirms a block bound only when
    the dual value it feeds would improve the best certified one). The arguments
    must be the ones the primary was solved with. ``time_limit`` is the budget for
    the cross-solve alone. The primary goes through the same
    :func:`_cross_check_presolve` that :func:`solve_milp` applies when it does not
    defer, so the published bound is ``min`` of both configurations and a claim the
    cross-solve cannot confirm is withdrawn. A result that is not unconfirmed is
    returned unchanged.
    """
    if not is_unconfirmed(primary):
        return primary
    kw: dict[str, Any] = dict(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        integrality=integrality,
        gap_tolerance=gap_tolerance,
        mip_start=mip_start,
    )
    res = _cross_check_presolve(primary, kw, time_limit, time.time())
    diag = (res.callback_stats or {}).get("presolve_cross_check")
    if isinstance(diag, dict):
        diag["confirmed"] = True
    return res


def _solve_milp_once(
    c: np.ndarray,
    A_ub: Optional[Union[np.ndarray, sp.spmatrix]],
    b_ub: Optional[np.ndarray],
    A_eq: Optional[Union[np.ndarray, sp.spmatrix]],
    b_eq: Optional[np.ndarray],
    bounds: Optional[BoundList],
    integrality: Optional[np.ndarray],
    time_limit: Optional[float],
    gap_tolerance: float,
    mip_start: Optional[np.ndarray],
    presolve: bool,
    max_nodes: Optional[int] = None,
    refuse_scaling_hazard: bool = False,
    ref: Optional[float] = None,
) -> MILPResult:
    """One HiGHS MILP solve; ``presolve=False`` is the #1634 cross-solve, not an option.

    A model that HiGHS must not get without presolve (``_optional_highs.mip_refusal``) is
    cross-solved by :func:`_solve_in_house`; ``ref`` is the scale of its gap, the value the
    first solve found.

    ``refuse_scaling_hazard`` raises :class:`HighsRowRefusal`, before HiGHS sees the
    model, when :func:`_mip_row_scaling_hazard` flags a row.
    """
    if time_limit is not None and float(time_limit) <= 0.0:
        # A spent budget is a time limit, and no solve starts after the deadline. A
        # caller's remainder arrived here a hair below zero (-1.8e-4 s in CI on 4stufen);
        # HiGHS rejects a negative ``time_limit`` with kError, which raised out of the solve.
        return MILPResult(status=SolveStatus.TIME_LIMIT, wall_time=0.0)
    highspy = _require_highspy()
    t0 = time.time()

    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = c_arr.shape[0]
    lb, ub = _hand_highs_col_bounds(bounds, n)
    h = highspy.Highs()
    small_tol, large_tol = _highs_matrix_window(h, highspy)
    a_csc, row_lower, row_upper = _stack_rows(
        A_ub, b_ub, A_eq, b_eq, n, highspy.kHighsInf, window=(lb, ub, small_tol, large_tol)
    )

    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = a_csc.shape[0]
    lp.col_cost_ = c_arr
    lp.col_lower_ = _to_highs_inf(lb, highspy)
    lp.col_upper_ = _to_highs_inf(ub, highspy)
    lp.row_lower_ = row_lower
    lp.row_upper_ = row_upper
    lp.sense_ = highspy.ObjSense.kMinimize
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_ = n
    lp.a_matrix_.num_row_ = a_csc.shape[0]
    lp.a_matrix_.start_ = a_csc.indptr.astype(np.int32)
    lp.a_matrix_.index_ = a_csc.indices.astype(np.int32)
    lp.a_matrix_.value_ = a_csc.data
    if integrality is not None:
        int_mask = np.asarray(integrality).ravel().astype(bool)
        if int_mask.shape[0] != n:
            raise ValueError(f"integrality has {int_mask.shape[0]} entries but c has {n}")
        lp.integrality_ = [
            highspy.HighsVarType.kInteger if f else highspy.HighsVarType.kContinuous
            for f in int_mask
        ]
        if refuse_scaling_hazard:
            hazard = _mip_row_scaling_hazard(a_csc, int_mask, large_tol)
            if hazard is not None:
                row, ratio = hazard
                raise HighsRowRefusal(
                    f"row {row} has integer/continuous coefficient ratio {ratio:.3g}; "
                    "HiGHS's MIP presolve would scale its integer term past "
                    f"large_matrix_value ({large_tol:g}), and the MIP solver then reads an "
                    "empty LP relaxation (process crash in HiGHS 1.16)"
                )

    # Every option write is checked: a rejected option would silently leave the
    # solve on a different configuration than the one reported (CLAUDE.md §6/§7).
    opts: list[tuple[str, object]] = [
        ("output_flag", False),
        ("mip_rel_gap", float(gap_tolerance)),
        # #2730: the absolute arm of the decomposition loop the master serves --
        # the caller's ``abs_gap_tolerance`` when one is in force, else
        # ``GAP_ABS_TOL`` (1e-6, HiGHS's own default, so an unrequested solve is
        # configured exactly as before).
        ("mip_abs_gap", float(_requested_abs_gap())),
        # #1634: HiGHS's parallel-column presolve fixes integers on an absolute
        # cost-tie test that bad coefficient ratios defeat; see the constant.
        ("presolve_rule_off", int(MASTER_PRESOLVE_RULE_OFF)),
    ]
    if not presolve:
        opts.append(("presolve", "off"))
    if time_limit is not None:
        opts.append(("time_limit", float(time_limit)))
    if max_nodes is not None:
        opts.append(("mip_max_nodes", _clamp_nodes(max_nodes)))
    for key, val in opts:
        st = h.setOptionValue(key, val)
        if st != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected option {key}={val!r} (status {st})")
    if h.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS rejected the master model")

    if mip_start is not None:
        seed = np.asarray(mip_start, dtype=np.float64).ravel()
        if seed.shape[0] != n:
            raise ValueError(
                f"mip_start has {seed.shape[0]} entries but the master has {n} columns"
            )
        sol = highspy.HighsSolution()
        sol.col_value = seed
        # A rejected start is not fatal -- it is a warm-start hint, and HiGHS
        # validates it itself -- but it must not pass unnoticed either.
        h.setSolution(sol)

    run_highs(h, mip=True)  # #2766: charged to the ``highs`` timing bucket
    wall = time.time() - t0
    if not presolve and last_refusal(h) is not None:
        left = None if time_limit is None else float(time_limit) - wall
        return _solve_in_house(h, highspy, left, gap_tolerance, max_nodes, mip_start, ref)

    model_status = h.getModelStatus()
    status = _status_map(highspy).get(model_status, SolveStatus.ERROR)
    info = h.getInfo()

    x = None
    objective = None
    if info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible:
        x = np.asarray(h.getSolution().col_value, dtype=np.float64).ravel()[:n]
        if not np.all(np.isfinite(x)):
            # HiGHS 1.16 can report kOptimal / "feasible" with NaN in the point (a
            # pump projection with a free-choice binary read back as NaN). A
            # postsolve that produced NaN is no evidence for its status or bound
            # either, so the whole solve is an error: ``solve_milp`` then re-solves
            # presolve-free, and ``solve_milp_point``'s callers use their fallback.
            return MILPResult(
                status=SolveStatus.ERROR,
                node_count=int(info.mip_node_count),
                iterations=int(info.simplex_iteration_count),
                wall_time=wall,
                callback_stats={"highs_nonfinite_point": int(np.sum(~np.isfinite(x)))},
            )
        objective = float(c_arr @ x)

    # SOUNDNESS: the dual bound comes from HiGHS and is never synthesized from the
    # incumbent. `mip_dual_bound` is +/-inf before the root LP finishes.
    bound = None
    raw_bound = float(info.mip_dual_bound)
    # #1614 D-26: with no integer column HiGHS runs its LP solver, never the MIP
    # one, and ``mip_dual_bound`` keeps a stale FINITE 0.0. Read as a bound it
    # capped an optimal LP's bound at 0 (a continuous Benders master then never
    # closed) and, on an LP stopped by a limit, would have claimed 0 as a lower
    # bound on an LP whose optimum is below it. An LP's bound is its optimum,
    # which the OPTIMAL arm below supplies; otherwise there is none.
    has_integer = integrality is not None and bool(np.any(np.asarray(integrality).ravel()))
    # #1759: an errored solve claims nothing. HiGHS leaves ``mip_dual_bound`` at
    # whatever it last held (a stale finite 0.0 on the measured "Solve error"
    # masters), which is not a bound on the model it gave up on.
    if has_integer and np.isfinite(raw_bound) and status != SolveStatus.ERROR:
        bound = raw_bound
    if status == SolveStatus.OPTIMAL and objective is not None:
        # HiGHS may report a dual bound a hair above the incumbent at its own
        # gap tolerance; a bound is only a bound if it does not cross.
        bound = objective if bound is None else min(bound, objective)

    gap = None
    if np.isfinite(info.mip_gap):
        gap = float(info.mip_gap)

    return MILPResult(
        status=status,
        x=x,
        objective=objective,
        bound=bound,
        gap=gap,
        node_count=int(info.mip_node_count),
        iterations=int(info.simplex_iteration_count),
        wall_time=wall,
    )


def _solve_in_house(
    h,
    highspy,
    time_limit: Optional[float],
    gap_tolerance: float,
    max_nodes: Optional[int],
    mip_start: Optional[np.ndarray],
    ref: Optional[float],
) -> MILPResult:
    """The MIP that ``h`` holds on discopt's own engine, whose rows can have any scale."""
    from discopt.solvers import milp_simplex

    t0 = time.time()
    if time_limit is not None and time_limit <= 0.0:
        return MILPResult(status=SolveStatus.TIME_LIMIT, wall_time=0.0)
    arrays = _lp_as_arrays(h.getLp(), highspy)
    arrays.pop("offset")  # none in a model of :func:`_solve_milp_once`
    res = milp_simplex.solve_milp(
        **arrays,
        time_limit=time_limit,
        gap_tolerance=_engine_gap(gap_tolerance, ref),
        max_nodes=1_000_000 if max_nodes is None else int(max_nodes),
        mip_start=mip_start,
        batched_search=True,  # as in :func:`_run_simplex_engine`
    )
    # Its ``objective`` is the engine's dual bound.
    res.objective = None if res.x is None else float(arrays["c"] @ res.x)
    res.wall_time = time.time() - t0
    return res


def _verified_objective(kw: dict, x: Optional[np.ndarray]) -> Optional[float]:
    """``c @ x`` when ``x`` satisfies the ORIGINAL master (rows, bounds, integrality).

    #1634: the point is checked against the caller's arrays, not against the model
    HiGHS was handed (which ``_stack_rows`` may have windowed), so a verified point is
    a point of the master the caller asked about.
    """
    if x is None:
        return None
    c_arr = np.asarray(kw["c"], dtype=np.float64).ravel()
    x = np.asarray(x, dtype=np.float64).ravel()
    n = c_arr.shape[0]
    if x.shape[0] != n or not np.all(np.isfinite(x)):
        return None
    lb, ub = _marshal_col_bounds(kw["bounds"], n)
    lo_ok = (lb <= -_INF) | (x >= lb - _VERIFY_REL * np.maximum(1.0, np.abs(lb)))
    hi_ok = (ub >= _INF) | (x <= ub + _VERIFY_REL * np.maximum(1.0, np.abs(ub)))
    if not (np.all(lo_ok) and np.all(hi_ok)):
        return None
    if kw["integrality"] is not None:
        mask = np.asarray(kw["integrality"]).ravel().astype(bool)
        if np.any(np.abs(x[mask] - np.round(x[mask])) > _VERIFY_INT):
            return None
    for key_a, key_b, eq in (("A_ub", "b_ub", False), ("A_eq", "b_eq", True)):
        a = kw[key_a]
        if a is None:
            continue
        a = sp.csr_matrix(a)
        if a.shape[0] == 0:
            continue
        rhs = np.asarray(kw[key_b], dtype=np.float64).ravel()
        act = a @ x
        scale = np.maximum(np.maximum(1.0, np.abs(rhs)), abs(a) @ np.abs(x))
        viol = np.abs(act - rhs) if eq else act - rhs
        if np.any(viol > _VERIFY_REL * scale):
            return None
    return float(c_arr @ x)


def _cross_check_presolve(
    primary: MILPResult, kw: dict, time_limit: Optional[float], t0: float
) -> MILPResult:
    """#1634: hold a HiGHS master's bound against a second, presolve-free HiGHS solve.

    An OA / GDP master's ``bound`` becomes the global lower bound, so a master solve
    that prunes its own optimum is a FALSE certificate on a convex MINLP. HiGHS's MIP
    presolve and tree decide on ABSOLUTE tolerances that a badly scaled master
    defeats. Rule 13 is off (:data:`~discopt.solvers.milp_highs.MASTER_PRESOLVE_RULE_OFF`),
    but measured on the
    #1634 slack panel through this backend that still leaves 1/1200 false bounds with
    presolve on, and 6/1200 with presolve off entirely; the two configurations never
    failed on the same instance. So:

    * the published bound is ``min`` of the two configurations' bounds -- valid
      whenever either one is -- and never above a VERIFIED point of either solve
      (:func:`_verified_objective`): a verified point below a bound refutes it;
    * the returned incumbent is the better verified point (the primary's own when
      neither verifies, as before);
    * ``infeasible`` stands only when the cross-solve agrees; a verified point
      refutes it;
    * a claim the cross-solve cannot confirm (no budget left, or no bound of its
      own) is withdrawn -- ``bound=None`` -- rather than standing on the absence of
      evidence (#1309).

    ``OPTIMAL`` is kept only when both solves were optimal and the published bound
    still closes the gap at ``gap_tolerance``; otherwise the result is an uncertified
    ``ITERATION_LIMIT`` carrying the (valid) bound. Diagnostics are in
    ``callback_stats["presolve_cross_check"]``.
    """
    infeasible = primary.status == SolveStatus.INFEASIBLE
    if not infeasible and primary.bound is None:
        return primary  # no claim to check
    diag: dict[str, object] = {"ran": False, "primary_status": primary.status.value}
    primary.callback_stats = {**(primary.callback_stats or {}), "presolve_cross_check": diag}

    def _withdraw(why: str) -> MILPResult:
        diag["withdrawn"] = why
        logger.warning("HiGHS master: claim withdrawn: %s (#1634)", why)
        primary.bound = None
        primary.gap = None
        if infeasible:
            primary.status, primary.x, primary.objective = SolveStatus.ERROR, None, None
        elif primary.status == SolveStatus.OPTIMAL:
            primary.status = SolveStatus.ITERATION_LIMIT
        return primary

    remaining = None
    if time_limit is not None:
        remaining = float(time_limit) - (time.time() - t0)
        if remaining <= 0.0:
            return _withdraw("no time budget left for the presolve-free cross-solve")
    ref = primary.bound if primary.objective is None else primary.objective
    cross = _solve_milp_once(time_limit=remaining, presolve=False, ref=ref, **kw)
    diag.update(ran=True, cross_status=cross.status.value, cross_bound=cross.bound)
    primary.node_count += cross.node_count
    primary.iterations += cross.iterations
    primary.wall_time = time.time() - t0

    points = []
    for r in (primary, cross):
        obj = _verified_objective(kw, r.x)
        if obj is not None:
            points.append((obj, r.x))
    best = min(points, key=lambda p: p[0]) if points else None
    diag["verified_points"] = len(points)

    if infeasible:
        if cross.status == SolveStatus.INFEASIBLE:
            return primary
        if best is not None:
            diag["refuted"] = f"infeasible, but a verified point of objective {best[0]:.12g}"
            logger.warning("HiGHS master: infeasible refuted by a presolve-free solve (#1634)")
            primary.status = SolveStatus.ITERATION_LIMIT
            primary.objective, primary.x = best[0], np.asarray(best[1], dtype=np.float64)
            primary.bound = primary.gap = None
            return primary
        return _withdraw(
            f"the presolve-free cross-solve did not confirm infeasible ({cross.status.value})"
        )

    if cross.bound is None:
        return _withdraw(f"the presolve-free cross-solve has no bound ({cross.status.value})")
    assert primary.bound is not None
    bound = min(float(primary.bound), float(cross.bound))
    if best is not None and best[0] < bound:
        diag["refuted"] = f"bound {bound:.12g} above a verified point's objective {best[0]:.12g}"
        bound = best[0]
    if bound < float(primary.bound):
        diag["bound_lowered"] = float(primary.bound) - bound
        # An ulp-level lowering is still applied, but at WARNING it fired on nearly
        # every master once the decomposition masters moved to HiGHS (#1614 D-26).
        material = float(primary.bound) - bound > 1e-9 * max(1.0, abs(bound))
        logger.log(
            logging.WARNING if material else logging.DEBUG,
            "HiGHS master: bound %.12g lowered to %.12g by the presolve-free cross-solve (#1634)",
            primary.bound,
            bound,
        )
    if best is not None:
        primary.objective, primary.x = best[0], np.asarray(best[1], dtype=np.float64)
    primary.bound = bound
    if primary.objective is not None:
        gap = max(0.0, primary.objective - bound)
        denom = max(abs(primary.objective), abs(bound), 1e-10)
        primary.gap = gap / denom
        closed = gap <= 1e-9 or gap / denom <= float(kw["gap_tolerance"])
    else:
        closed = False
    both_optimal = primary.status == SolveStatus.OPTIMAL and cross.status == SolveStatus.OPTIMAL
    if primary.status == SolveStatus.OPTIMAL and not (both_optimal and closed):
        primary.status = SolveStatus.ITERATION_LIMIT
    return primary


def _cross_check_lazy_master(
    h,
    highspy,
    status: SolveStatus,
    bound: Optional[float],
    time_left: Optional[float],
    objective: Optional[float] = None,
    extra_options: Optional[dict[str, object]] = None,
) -> tuple[SolveStatus, Optional[float], dict]:
    """#1634 for the lazy-cut master: re-solve its FINAL model with presolve off.

    The cross-solve's incumbent is not separated, so it is never returned as the
    master's point; only its verdict and bound are used, as in
    :func:`_cross_check_presolve`: ``min`` of the two bounds, ``infeasible`` only if
    both agree, and a claim the cross-solve cannot confirm is withdrawn.

    ``OPTIMAL`` survives a lowered bound when the gap against ``objective`` (the
    master's returned incumbent) is still closed at the master's ``mip_rel_gap``:
    two B&B runs stopping at different points inside that gap is not a refutation.

    **The cross-solve is driven to the claim, not to its own gap (#2013).** A bound
    claim is confirmed when a presolve-free tree's dual bound reaches it, so the
    cross-solve runs at ``mip_rel_gap = mip_abs_gap = 0`` and is interrupted
    (``kCallbackMipInterrupt``) the moment its dual bound reaches the claimed
    ``bound``; it ends otherwise at optimality (a refutation: the primary's tree
    pruned its own optimum) or at the time limit (unconfirmed, lowered as before).
    Until this it ran at the master's ``mip_rel_gap``, and a MIP's dual bound at a
    gap stop is a function of the incumbent it happened to hold: on
    smallinvDAXr3b150-165 the primary's check-in bound 88.09689 (gap 9.1e-5 to the
    NLP incumbent) was "lowered" to 88.09371 by a cross-solve that had stopped at
    gap 1e-4 against a weaker incumbent of its own, the early exit was withdrawn,
    the route fell back with 20 s left and the certificate was lost -- a verdict
    about HiGHS's stopping rule, not about the bound. ``diag["reached_claim"]``
    says whether the interrupt fired; ``cross_bound`` is still the dual bound
    HiGHS reports after the run, and ``min`` with the primary's still applies.

    ``extra_options`` are the master's caller-supplied HiGHS options
    (``solve_milp_with_lazy_cuts(highs_options=...)``), applied here too so the
    cross-solve searches like the master it checks (#2021). They are applied before
    this function's own options, which therefore win on a clash: presolve stays off
    and the gap stays at the claim.
    """
    infeasible = status == SolveStatus.INFEASIBLE
    diag: dict[str, object] = {"ran": False, "primary_status": status.value}
    if not infeasible and bound is None:
        return status, bound, diag
    if time_left is not None and time_left <= 0.0:
        diag["withdrawn"] = "no time budget left for the presolve-free cross-solve"
        if infeasible:
            return SolveStatus.ERROR, None, diag
        if status == SolveStatus.OPTIMAL:
            status = SolveStatus.ITERATION_LIMIT
        return status, None, diag
    g = highspy.Highs()
    st, rel_gap = h.getOptionValue("mip_rel_gap")
    if st != highspy.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS would not report mip_rel_gap (status {st})")
    opts: list[tuple[str, object]] = [
        *(extra_options or {}).items(),
        ("output_flag", False),
        ("presolve", "off"),
        ("presolve_rule_off", int(MASTER_PRESOLVE_RULE_OFF)),
    ]
    if infeasible:
        opts.append(("mip_rel_gap", float(rel_gap)))
    else:
        # A bound claim: no gap stop of its own, the interrupt below is the stop.
        opts.extend([("mip_rel_gap", 0.0), ("mip_abs_gap", 0.0)])
    if time_left is not None:
        opts.append(("time_limit", float(time_left)))
    for key, val in opts:
        if g.setOptionValue(key, val) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected option {key}={val!r}")
    if g.passModel(h.getLp()) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS rejected the master model for the #1634 cross-solve")
    reached = [False]
    if not infeasible:
        assert bound is not None
        claim = float(bound)
        # Rounding slack only: a dual bound a hair below the claim is the ordinary
        # B&B noise ``_gap_closed`` and the driver's gap test already absorb, and
        # the published bound is still ``min`` of the two readings below.
        claim_floor = claim - 1e-9 * max(1.0, abs(claim))

        def _stop_at_claim(callback_type, message, data_out, data_in, user_data):
            if callback_type != highspy.cb.HighsCallbackType.kCallbackMipInterrupt:
                return
            d = float(data_out.mip_dual_bound)
            if np.isfinite(d) and d >= claim_floor:
                reached[0] = True
                data_in.user_interrupt = True
            else:
                data_in.user_interrupt = False

        g.setCallback(wrap_callback(g, _stop_at_claim), None)
        g.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
    run_checked(g, mip=True)  # #2221: highspy >= 1.16 swallows a callback's exception
    if not infeasible:
        g.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
        g.clearCallbacks()
    refusal = last_refusal(g)
    if refusal is not None:
        # HiGHS must not get this model without presolve, so another engine checks the claim.
        status, bound, found = _confirm_lazy_master_independently(
            h, highspy, status, bound, time_left, objective, None, float(rel_gap)
        )
        return status, bound, {**diag, **found, "refused": refusal}
    cstatus = _status_map(highspy).get(g.getModelStatus(), SolveStatus.ERROR)
    raw = float(g.getInfo().mip_dual_bound)
    # A run that failed claims nothing: ``mip_dual_bound`` is then a stale 0.0 (#1759).
    cbound = raw if np.isfinite(raw) and cstatus != SolveStatus.ERROR else None
    diag.update(
        ran=True,
        cross_status=cstatus.value,
        cross_bound=cbound,
        reached_claim=bool(reached[0]),
        cross_nodes=int(g.getInfo().mip_node_count),
    )
    if infeasible:
        if cstatus == SolveStatus.INFEASIBLE:
            return status, bound, diag
        diag["withdrawn"] = f"cross-solve did not confirm infeasible ({cstatus.value})"
        return SolveStatus.ERROR, None, diag
    if cbound is None:
        diag["withdrawn"] = f"cross-solve has no bound ({cstatus.value})"
        if status == SolveStatus.OPTIMAL:
            status = SolveStatus.ITERATION_LIMIT
        return status, None, diag
    assert bound is not None
    if cbound < bound:
        diag["bound_lowered"] = bound - cbound
        logger.warning(
            "HiGHS lazy master: bound %.12g lowered to %.12g by the presolve-free "
            "cross-solve (#1634)",
            bound,
            cbound,
        )
        bound = cbound
        if status == SolveStatus.OPTIMAL and not _gap_closed(objective, bound, float(rel_gap)):
            status = SolveStatus.ITERATION_LIMIT
    return status, bound, diag


#: #2069: a column side this large is handed to the in-house engine as open.
_OPEN_SIDE = 1e15


def _lp_as_arrays(lp, highspy) -> dict[str, Any]:
    """A HiGHS ``HighsLp`` as :func:`milp_simplex.solve_milp` arrays (#2069).

    The model HiGHS holds: equality rows go to ``A_eq``, every finite row side to
    ``A_ub`` (a ranged row gives two). Rows are scaled by exact powers of two and
    near-infinite column sides are opened (both explained inline); the first is the
    same MILP, the second a relaxation of it, so the engine's bound is a valid bound
    on the master HiGHS solved.
    """
    n, m = int(lp.num_col_), int(lp.num_row_)
    inf = float(highspy.kHighsInf)
    a = lp.a_matrix_
    if a.format_ == highspy.MatrixFormat.kRowwise:
        A = sp.csr_matrix((a.value_, a.index_, a.start_), shape=(m, n))
    else:
        A = sp.csc_matrix((a.value_, a.index_, a.start_), shape=(m, n)).tocsr()
    rl = np.asarray(lp.row_lower_, dtype=np.float64)
    ru = np.asarray(lp.row_upper_, dtype=np.float64)
    # Each row is scaled by a power of two that brings its largest |a_ij| into
    # [0.5, 1). A power-of-two scale is exact in binary floating point, so this is
    # the same MILP bit for bit; it only spares the engine's LP a row-norm spread
    # its safe bound cannot absorb (measured on the #1658 ``tls2`` master with rows
    # scaled by 10^U(-6,6), |a| in [2e-6, 8e6]: no bound after 444 nodes unscaled,
    # optimal at 5.3 in 157 nodes scaled).
    absA = abs(A)
    rowmax = np.asarray(absA.max(axis=1).todense(), dtype=np.float64).ravel()
    rowmax[~(rowmax > 0.0)] = 1.0
    scale = np.ldexp(1.0, -np.frexp(rowmax)[1])
    A = sp.diags(scale).dot(A).tocsr()
    with np.errstate(invalid="ignore"):
        rl = np.where(rl > -inf, rl * scale, rl)
        ru = np.where(ru < inf, ru * scale, ru)
    eq = (rl == ru) & np.isfinite(rl) & (np.abs(rl) < inf)
    up = ~eq & (ru < inf)
    lo = ~eq & (rl > -inf)
    A_ub = sp.vstack([A[up], -A[lo]]).tocsr() if (up.any() or lo.any()) else None
    b_ub = np.concatenate([ru[up], -rl[lo]]) if A_ub is not None else None
    A_eq = A[eq].tocsr() if eq.any() else None
    b_eq = rl[eq] if A_eq is not None else None
    # A column side at or past ``_OPEN_SIDE`` (discopt's default box is
    # ``+-9.999e19``, just inside the engine's ``1e20`` sentinel) is passed as open.
    # That only RELAXES the master, so the engine's bound stays a valid bound on it;
    # read as finite, those sides leave the engine's safe LP bound at ``-inf`` at
    # every node (measured on the #2069 master: no bound after 38 nodes even when
    # seeded with the optimum).
    bounds = [
        (
            None if lo_j <= -_OPEN_SIDE else float(lo_j),
            None if hi_j >= _OPEN_SIDE else float(hi_j),
        )
        for lo_j, hi_j in zip(lp.col_lower_, lp.col_upper_)
    ]
    integ = np.zeros(n, dtype=np.int64)
    if len(lp.integrality_):
        kinds = list(lp.integrality_)
        for j, kind in enumerate(kinds):
            if kind == highspy.HighsVarType.kInteger:
                integ[j] = 1
            elif kind != highspy.HighsVarType.kContinuous:
                # Semi-continuous / semi-integer columns are not in the engine's
                # model class; refuse rather than bound a different MILP.
                raise ValueError(f"column {j} has HiGHS type {kind}; cannot confirm")
    return dict(
        c=np.asarray(lp.col_cost_, dtype=np.float64),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        integrality=integ,
        offset=float(lp.offset_),
    )


def _engine_gap(rel_gap: float, ref: Optional[float]) -> float:
    """The in-house engine's ``gap_tolerance`` for a #2069 confirmation.

    The engine closes on ``(incumbent - bound) / max(|incumbent|, 1)``, so below
    unit scale its relative tolerance is an absolute one: handed the master's
    ``mip_rel_gap = 0.01`` on an objective of 0.008, it stopped after 3 nodes at a
    bound of 0.0028 and "lowered" a correct claim. The tolerance passed is half of
    ``rel_gap`` relative to ``ref`` (the master's incumbent, else the claim), with
    an absolute floor of 1e-9, expressed in the engine's normalisation. The half
    leaves the confirmed bound inside the caller's own gap test with room for the
    two engines stopping at different points.
    """
    scale = abs(float(ref)) if ref is not None and np.isfinite(ref) else 1.0
    return 0.5 * max(float(rel_gap) * scale, 1e-9) / max(scale, 1.0)


#: #2069: seconds the in-house engine gets when SCIP is installed to take over
#: after it (see :func:`_confirm_lazy_master_independently`). Measured over the 92
#: confirmations of the routed panel (Rust only): median 0.08 s, p90 0.83 s; the
#: masters it could not confirm (clay0303hfsg, m6) it failed on for 2.9 and 15.5 s
#: while SCIP confirms them in under 1 s. A fraction of the remaining budget spent
#: those seconds for nothing on every such master.
_SIMPLEX_BUDGET_BEFORE_SCIP_S = 1.0


def _run_simplex_engine(arrays, budget, gap, seed):
    """The in-house Rust B&B on *arrays*: ``(status, bound or None, nodes)``.

    #2235: on the driver's batched search (``batched_search=True``), which
    evaluates node LPs in parallel, not the HiGHS-design search the driver runs
    by default since #2196. That search is a port of HiGHS's serial default search,
    and this call only needs a valid bound on a fixed MILP as fast as possible.
    It is also an independent check of HiGHS, and the batched search is a design
    of discopt's own. Measured on the 21 confirmation masters the in-repo
    ``minlplib_nl`` corpus produces under ``DISCOPT_CONVEX_ROUTE_OA_MASTER=highs``
    (4-core machine, 60 s, 3 interleaved reps per thread count), every master
    certified by both searches in every rep:

    * 4 threads: sum of median walls 20.2 s (HiGHS search) vs 2.3 s (batched);
      the worst batched loss was 0.07 s (tls2, 0.05 -> 0.12 s).
    * 1 thread: 21.5 s vs 3.5 s; the batched search is slower on the small
      masters by up to 0.27 s (``cvxnonsep_psig40r`` master 1, 0.20 -> 0.47 s).
    * Either way the second ``cvxnonsep_psig40r`` master dominates: 19.2-20.2 s
      (652 nodes) against 1.2-1.4 s (3 nodes).

    End to end over the 21 instances, old vs new confirmation (SCIP present at 4
    and 1 threads, and absent at 4 threads): every instance certified in both
    arms, no claim withdrawn, the same engine confirmed each claim, and every
    certified point verified feasible. The one claim the in-house engine cannot
    confirm within ``_SIMPLEX_BUDGET_BEFORE_SCIP_S`` (``portfol_classical050_1``)
    falls through to SCIP in both arms. Without SCIP the 21 solves took 279 s
    (old) and 96 s (new); ``portfol_classical050_1`` alone 255 s and 81 s.

    There is no environment opt-out. ``DISCOPT_HIGHS_MIP_SEARCH=1`` does not put
    this call back on the HiGHS-design search, because the keyword is fixed here;
    an A/B edits this call.
    """
    from discopt.solvers import milp_simplex

    res = milp_simplex.solve_milp(
        **arrays, time_limit=budget, gap_tolerance=gap, mip_start=seed, batched_search=True
    )
    ebound = None if res.bound is None or not np.isfinite(res.bound) else float(res.bound)
    return res.status, ebound, int(res.node_count)


def _scip_available() -> bool:
    try:
        import pyscipopt  # noqa: F401
    except ImportError:
        return False
    return True


def _run_scip_engine(arrays, budget, gap, seed, feastol=None):
    """SCIP on *arrays*: ``(status, bound or None, nodes)``.

    SCIP closes on ``|primal - dual| / min(|primal|, |dual|)``; *gap* is passed as
    that relative limit with no absolute one, so near zero it proves optimality.
    Its dual bound is valid at every exit, as the in-house engine's is.
    """
    import pyscipopt

    s = pyscipopt.Model()
    s.hideOutput()
    s.setParam("limits/gap", float(gap))
    # FAST presolve: measured on the three panel masters only SCIP confirmed
    # (#2069), SCIP's default spent 8.47 / 0.87 / 1.57 s on clay0303hfsg / m6 /
    # slay07m and FAST 0.46 / 0.77 / 0.60 s, same bounds. A presolve setting does
    # not change what SCIP's dual bound means.
    s.setPresolve(pyscipopt.SCIP_PARAMSETTING.FAST)
    if feastol is not None:
        # #2069: judge feasibility AND integrality at the tolerance HiGHS solved the
        # master at. SCIP's default 1e-6 accepts an integer column at 3.999999; on
        # the #1561 epsilon witness that point is -8 against an exact master
        # optimum of -7, so a correct HiGHS claim (-7.00027) was "refuted" by
        # tolerance slack alone. The in-house engine's 1e-5 is a Rust constant.
        s.setParam("numerics/feastol", float(feastol))
    if budget is not None:
        s.setParam("limits/time", max(0.0, float(budget)))
    c = arrays["c"]
    integ = arrays["integrality"]
    xs = []
    for j, (lo, hi) in enumerate(arrays["bounds"]):
        xs.append(
            s.addVar(
                name=f"x{j}",
                vtype="I" if integ[j] else "C",
                lb=lo,  # ``None`` is SCIP's -infinity / +infinity
                ub=hi,
                obj=float(c[j]),
            )
        )
    for key, sense in (("A_ub", "le"), ("A_eq", "eq")):
        M = arrays[key]
        if M is None:
            continue
        b = arrays["b_ub" if key == "A_ub" else "b_eq"]
        M = M.tocsr()
        for i in range(M.shape[0]):
            lo_i, hi_i = M.indptr[i], M.indptr[i + 1]
            expr = pyscipopt.quicksum(
                float(v) * xs[int(j)] for j, v in zip(M.indices[lo_i:hi_i], M.data[lo_i:hi_i])
            )
            if sense == "le":
                s.addCons(expr <= float(b[i]))
            else:
                s.addCons(expr == float(b[i]))
    if seed is not None:
        sol = s.createSol()
        for j, v in enumerate(seed):
            s.setSolVal(sol, xs[j], float(v))
        # SCIP checks the point and discards it if infeasible, as the engine does.
        s.addSol(sol)
    s.optimize()
    st = s.getStatus()
    if st == "infeasible":
        return SolveStatus.INFEASIBLE, None, int(s.getNNodes())
    if st == "unbounded" or st == "inforunbd":
        return SolveStatus.UNBOUNDED, None, int(s.getNNodes())
    raw = float(s.getDualbound())
    ebound = raw if np.isfinite(raw) and abs(raw) < 1e19 else None
    # ``gaplimit`` is optimal within ``gap``, as the in-house engine's "optimal" is.
    status = SolveStatus.OPTIMAL if st in ("optimal", "gaplimit") else SolveStatus.ITERATION_LIMIT
    return status, ebound, int(s.getNNodes())


def _confirm_lazy_master_independently(
    h,
    highspy,
    status: SolveStatus,
    bound: Optional[float],
    time_left: Optional[float],
    objective: Optional[float],
    x_seed: Optional[np.ndarray],
    rel_gap: float,
    engines: Optional[tuple[str, ...]] = None,
) -> tuple[SolveStatus, Optional[float], dict]:
    """#2069: hold the lazy master's certifying verdict against another ENGINE.

    The #1634 cross-solve re-runs HiGHS with presolve off, so it confirms a claim
    only against HiGHS's own search. That is not independent: on the
    ``constrained_layout_clay0203`` big-M master (#2069,
    ``python/tests/data/issue2069/clay0203_master.mps.gz``) HiGHS 1.10-1.15 returns
    ``Optimal`` at 55015-56725 with presolve on and 41907 with it off, every one
    above SCIP's proven optimum 41420.27, so ``min`` of the two HiGHS bounds is
    still false. A false master bound inside the gap tolerance of a suboptimal
    incumbent is a false certificate.

    The final master HiGHS holds (:func:`_lp_as_arrays`) is solved by up to two
    engines in turn, each seeded with the master's accepted point (both re-check a
    seed and drop it if infeasible): the in-house Rust simplex B&B
    (:func:`discopt.solvers.milp_simplex.solve_milp`), always available, then SCIP
    when ``pyscipopt`` is installed. The in-house engine cannot bound every master
    HiGHS can (measured on ``m6`` before #2115: 62.83 after 38 594 nodes and 11 s
    against a claim of 82.26 that SCIP confirms in 0.3 s; since #2115's exact dual
    projection for the node NS bound it certifies that master in 25 406 nodes, but
    SCIP remains far faster), so with SCIP present it gets
    at most ``_SIMPLEX_BUDGET_BEFORE_SCIP_S`` and SCIP the rest; the chain stops at
    the first engine that confirms. SCIP runs at HiGHS's own
    ``primal_feasibility_tolerance`` (see :func:`_run_scip_engine`).

    Every engine's dual bound is valid at every exit, so the best of them is an
    independent bound; the published bound is ``min`` of it and HiGHS's, i.e. a
    certificate needs HiGHS and at least one other engine to agree. With no engine
    reaching a finite bound the claim is withdrawn. An ``infeasible`` claim survives
    only when another engine proves infeasibility too. ``OPTIMAL`` drops to
    ``ITERATION_LIMIT`` when the lowered bound no longer closes the gap to
    ``objective`` at ``rel_gap``, as in :func:`_cross_check_lazy_master`.

    Each engine stops on a gap against its own incumbent, which the seed makes at
    least as good as the master's, so a true claim is confirmed without driving it
    to gap zero; :func:`_engine_gap` sets that gap. ``engines`` overrides the chain
    (tests); the default is ``("simplex", "scip")`` with SCIP dropped when absent.
    """
    infeasible = status == SolveStatus.INFEASIBLE
    diag: dict[str, object] = {"ran": False}
    if not infeasible and bound is None:
        return status, bound, diag
    if engines is None:
        engines = ("simplex", "scip") if _scip_available() else ("simplex",)
    diag["engines"] = list(engines)
    if time_left is not None and time_left <= 0.0:
        diag["withdrawn"] = "no time budget left for the independent confirmation"
        if infeasible:
            return SolveStatus.ERROR, None, diag
        if status == SolveStatus.OPTIMAL:
            status = SolveStatus.ITERATION_LIMIT
        return status, None, diag
    arrays = _lp_as_arrays(h.getLp(), highspy)
    offset = arrays.pop("offset")
    st_tol, feastol = h.getOptionValue("primal_feasibility_tolerance")
    if st_tol != highspy.HighsStatus.kOk:
        raise RuntimeError(f"HiGHS would not report primal_feasibility_tolerance ({st_tol})")
    ref = objective if objective is not None else bound
    seed = None if infeasible or x_seed is None else x_seed
    t_c = time.time()
    runs: list[dict[str, object]] = []
    best: Optional[float] = None
    confirmed_by: Optional[str] = None
    for k, engine in enumerate(engines):
        remaining = None if time_left is None else float(time_left) - (time.time() - t_c)
        if remaining is not None and remaining <= 0.0:
            break
        budget = remaining
        if engine == "simplex" and k + 1 < len(engines) and remaining is not None:
            budget = min(remaining, _SIMPLEX_BUDGET_BEFORE_SCIP_S)
        if engine == "simplex":
            run = _run_simplex_engine(arrays, budget, _engine_gap(rel_gap, ref), seed)
        elif engine == "scip":
            run = _run_scip_engine(arrays, budget, 0.5 * float(rel_gap), seed, feastol)
        else:
            raise ValueError(f"unknown confirmation engine {engine!r}")
        est, eb, nodes = run
        eb = None if eb is None else eb + offset
        runs.append(dict(engine=engine, status=est.value, bound=eb, nodes=nodes))
        if infeasible:
            if est == SolveStatus.INFEASIBLE:
                confirmed_by = engine
                break
            continue
        assert bound is not None
        if est == SolveStatus.INFEASIBLE or eb is None:
            # No bound from this engine (an "infeasible" here contradicts a master
            # HiGHS holds a bound for, so it confirms nothing either).
            continue
        best = eb if best is None else max(best, eb)
        # Confirmed: the engine's bound reaches the claim to within ``rel_gap`` of
        # the CLAIM. Not of ``objective``: that is the master's accepted point, and
        # the caller certifies against its own (often better) incumbent, so a test
        # against ``objective`` sent confirmed claims down the chain for nothing.
        if _gap_closed(bound, best, float(rel_gap)):
            confirmed_by = engine
            break
    diag.update(
        ran=bool(runs),
        runs=runs,
        confirmed_by=confirmed_by,
        engine_bound=best,
        engine_time=time.time() - t_c,
    )
    if infeasible:
        if confirmed_by is not None:
            return status, bound, diag
        diag["withdrawn"] = "no engine confirmed infeasible"
        logger.warning(
            "HiGHS lazy master: infeasibility claim not confirmed by %s; withdrawn (#2069)",
            ", ".join(f"{r['engine']} ({r['status']})" for r in runs) or "any engine",
        )
        return SolveStatus.ERROR, None, diag
    assert bound is not None
    if best is None:
        diag["withdrawn"] = "no engine reached a bound"
        logger.warning(
            "HiGHS lazy master: bound %.12g not confirmed (%s reached no bound); withdrawn (#2069)",
            bound,
            ", ".join(f"{r['engine']} ({r['status']})" for r in runs) or "no engine",
        )
        if status == SolveStatus.OPTIMAL:
            status = SolveStatus.ITERATION_LIMIT
        return status, None, diag
    if best < bound:
        diag["bound_lowered"] = bound - best
        if bound - best > 1e-9 * max(1.0, abs(bound)):
            logger.warning(
                "HiGHS lazy master: bound %.12g lowered to %.12g by an independent "
                "engine (%s; #2069)",
                bound,
                best,
                "; ".join(f"{r['engine']} {r['status']} {r['nodes']} nodes" for r in runs),
            )
        bound = best
        if status == SolveStatus.OPTIMAL and not _gap_closed(objective, bound, float(rel_gap)):
            status = SolveStatus.ITERATION_LIMIT
    return status, bound, diag


def _gap_closed(objective: Optional[float], bound: float, rel_gap: float) -> bool:
    """Whether ``bound`` still closes the gap to ``objective`` at ``rel_gap`` (#1634)."""
    if objective is None or not np.isfinite(objective):
        return False
    gap = max(0.0, float(objective) - float(bound))
    return gap <= 1e-9 or gap / max(abs(float(objective)), abs(float(bound)), 1e-10) <= rel_gap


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
    lazy_callback=None,
    node_callback=None,
    terminate_callback=None,
    terminate_poll_s: float = 1.0,
    mip_start: Optional[np.ndarray] = None,
    node_lp_rounds: int = 0,
    node_hook_cut_cap: int = 500,
    highs_options: Optional[dict[str, object]] = None,
    abandon_cross_check_fraction: float = 0.0,
    confirm_bound_if=None,
) -> MILPResult:
    """LP/NLP-BB master on HiGHS: separate at integer-feasible nodes, restart on a cut.

    Interface-compatible with
    :func:`discopt.solvers.milp_simplex.solve_milp_with_lazy_cuts`, so
    ``solve_lp_nlp_bb`` dispatches to it unchanged.

    **Why this is a restart loop and not a true single tree.** Quesada-Grossmann
    wants to *inject* a row from inside the tree. HiGHS 1.12 declares
    ``kCallbackMipDefineLazyConstraints`` but its callback *input* struct exposes
    only ``user_interrupt`` / ``setSolution`` / ``repairSolution`` — there is no
    field through which a row can be handed back, so row injection is genuinely
    unavailable and pretending otherwise would silently drop the caller's cuts.
    What HiGHS does give is ``kCallbackMipImprovingSolution``: a hook at every
    integer-feasible incumbent, which is exactly the QG separation trigger. So the
    tree is rebuilt whenever a cut is actually needed, and only then — strictly
    fewer restarts than multi-tree OA, which restarts at every master *optimum*
    whether or not a cut was required.

    That is affordable precisely because of the measurement that motivates this
    module: HiGHS solves the ``rsyn0840m`` master in 92 nodes / 0.42 s, so a
    handful of restarts costs a few seconds where the in-house driver had not
    finished one tree in 60 s.

    **Soundness.** The returned incumbent is only ever a point the separator
    *accepted*. A point that triggered a cut is a point the OA cuts exclude, so
    reporting HiGHS's own last incumbent could hand back a MINLP-infeasible
    solution on a time-limited exit; the accepted point is tracked separately for
    that reason. ``bound`` is HiGHS's dual bound on the master, which only ever
    gains valid cuts, so it stays a valid lower bound throughout.

    ``callback_stats["mipsol_calls"] == 0`` means the separator never ran — NOT
    that it accepted everything (CLAUDE.md §6).

    ``terminate_callback`` is consulted at two kinds of instant: **at each
    restart**, after a tree has finished and produced cuts; and **inside the
    tree**, through ``kCallbackMipInterrupt``. The snapshot is the running
    ``callback_stats`` plus ``context`` (``"restart"`` or ``"interrupt"``),
    ``elapsed`` and ``dual_bound`` — the master's current dual bound, ``None``
    when HiGHS has none yet. Returning true stops the search and sets
    ``callback_stats["terminated"]``.

    Returning the string ``"abandon"`` (#1658 review B2) stops it the same way and
    also says the caller is handing its remaining budget elsewhere: the #1634
    presolve-free cross-solve then gets no time, so the bound it would have
    confirmed is withdrawn (``callback_stats["abandoned"]``). Without it the
    cross-solve ran on the route's *full* budget after the #1066 guard had
    already handed over: on ``rsyn0815m03m`` it ran from 17.0 s to 26.2 s of a
    30 s limit, the fallback got 4.2 s, and the solve ended at 36.3 s. A
    convergence stop (plain ``True``) keeps the cross-solve, which is what
    confirms its certificate.

    ``abandon_cross_check_fraction`` (#2059) is the share of the remaining budget
    an abandoned master's cross-solve may still spend, so that a route handing
    over with a better bound than its fallback's can confirm and publish it.
    ``0`` (the default) is the behaviour above: nothing, and the bound is
    withdrawn. The soundness rule does not move -- a bound the cross-solve does
    not confirm inside that share is lowered or withdrawn exactly as before; the
    cross-solve already stops the moment its dual bound reaches the claim (#2013),
    so the share is a ceiling, not a cost. Without a ``time_limit`` there is no
    remaining budget to take a share of, so an abandoned master still gets no
    cross-solve and its bound is withdrawn, whatever the share.

    The in-tree poll is what makes a progress budget honest: restarts alone are
    not a clock. On ``rsyn0820m02m`` the master separates rarely enough that a
    restart-only hook had nothing to judge at the checkpoint and abandoned a run
    that certifies 2 s later. But HiGHS fires that callback about **3000 times a
    second** (measured), which is neither affordable to answer in Python nor a
    sensible sampling rate for a trend, so it is answered at most once every
    ``terminate_poll_s`` seconds. ``last_poll`` is reset by a restart too, since
    a restart *is* a consultation -- so the two arms compose into one guarantee:
    the hook is consulted about every ``terminate_poll_s``, whatever the restart
    cadence. (Frequent restarts therefore mean the interrupt arm rarely fires,
    which is the hook being consulted MORE often than promised, not a dead clock.
    Measured in ``scripts/entry_poll_clock_cadence.py``.)

    Size a budget window for **~2x ``terminate_poll_s``, not 1x**: HiGHS offers
    the interrupt when it reaches one, not on a timer, so a gap is the interval
    plus the time to the next callback. Measured worst case over five arms at
    ``terminate_poll_s=1.0`` was 1.76 s -- a caller that read the interval as a
    bound and sized a 2 s window would get two samples where it planned for
    four.

    The hook can only ever give budget *back*: ``time_limit`` is still enforced
    through the HiGHS option on every run, so nothing here can overrun it.

    ``highs_options`` (#2021) are extra HiGHS options for the master and for the
    #1634 cross-solve; a rejected option raises ``RuntimeError`` like the built-in
    ones. Pass only options that do not change what a dual bound means (heuristic
    switches, say): the cross-solve's own presolve/gap settings override them.

    ``confirm_bound_if`` (#2069) is a predicate on the final (cross-checked) bound
    that says whether the caller would *certify* on it. When it returns true, or
    the master ends ``infeasible``, the claim is held against the in-house engine
    (:func:`_confirm_lazy_master_independently`) before it is returned, because
    both HiGHS configurations can be wrong together.
    ``callback_stats["independent_confirmation"]`` records what ran. ``None`` (the
    default) skips it.
    """
    highspy = _require_highspy()
    t0 = time.time()

    if not 0.0 <= float(abandon_cross_check_fraction) <= 1.0:
        raise ValueError(
            f"abandon_cross_check_fraction must be in [0, 1], got {abandon_cross_check_fraction!r}"
        )
    if lazy_callback is None:
        raise ValueError(
            "solve_milp_with_lazy_cuts requires lazy_callback; use solve_milp for a "
            "plain MILP solve"
        )
    if node_callback is not None and int(node_lp_rounds) <= 0:
        raise NotImplementedError(
            "the HiGHS lazy-cut backend has no MIPNODE equivalent: it separates only "
            "at integer-feasible incumbents, so node_callback (fractional user cuts) "
            "cannot be honoured inside the tree. Pass node_lp_rounds > 0 to separate "
            "it at the master's LP relaxation before each tree (#2013), or use "
            "milp_solver='gurobi'."
        )

    c_arr = np.asarray(c, dtype=np.float64).ravel()
    n = c_arr.shape[0]
    lb, ub = _hand_highs_col_bounds(bounds, n)
    h = highspy.Highs()
    small_tol, large_tol = _highs_matrix_window(h, highspy)
    a_csc, row_lower, row_upper = _stack_rows(
        A_ub, b_ub, A_eq, b_eq, n, highspy.kHighsInf, window=(lb, ub, small_tol, large_tol)
    )

    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = a_csc.shape[0]
    lp.col_cost_ = c_arr
    lp.col_lower_ = _to_highs_inf(lb, highspy)
    lp.col_upper_ = _to_highs_inf(ub, highspy)
    lp.row_lower_ = row_lower
    lp.row_upper_ = row_upper
    lp.sense_ = highspy.ObjSense.kMinimize
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_ = n
    lp.a_matrix_.num_row_ = a_csc.shape[0]
    lp.a_matrix_.start_ = a_csc.indptr.astype(np.int32)
    lp.a_matrix_.index_ = a_csc.indices.astype(np.int32)
    lp.a_matrix_.value_ = a_csc.data
    if integrality is not None:
        int_mask = np.asarray(integrality).ravel().astype(bool)
        if int_mask.shape[0] != n:
            raise ValueError(f"integrality has {int_mask.shape[0]} entries but c has {n}")
        lp.integrality_ = [
            highspy.HighsVarType.kInteger if f else highspy.HighsVarType.kContinuous
            for f in int_mask
        ]

    for key, val in [
        ("output_flag", False),
        ("mip_rel_gap", float(gap_tolerance)),
        ("mip_abs_gap", float(_requested_abs_gap())),  # #2730, as above
        ("presolve_rule_off", int(MASTER_PRESOLVE_RULE_OFF)),  # #1634
        # #2021: caller options (e.g. the sub-MIP switch of
        # ``oa._HIGHS_MASTER_NO_SUBMIP_OPTIONS``); the same object ``h`` is reused
        # by every restart, so they hold for every rebuilt tree.
        *(highs_options or {}).items(),
    ]:
        if h.setOptionValue(key, val) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected option {key}={val!r}")
    if h.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS rejected the master model")

    if mip_start is not None:
        seed = np.asarray(mip_start, dtype=np.float64).ravel()
        if seed.shape[0] != n:
            raise ValueError(
                f"mip_start has {seed.shape[0]} entries but the master has {n} columns"
            )
        sol = highspy.HighsSolution()
        sol.col_value = seed
        h.setSolution(sol)

    counts = {
        "mipsol_calls": 0,
        "mipnode_calls": 0,
        "lazy_cuts": 0,
        "node_cuts": 0,
        "restarts": 0,
        # #1658: improving solutions HiGHS offered from a stale tree that
        # violate a pending row, and so were not judged -- see ``_callback``.
        "stale_offers": 0,
        # #1658: final tree solutions no callback had judged, separated after the
        # tree finished -- see the loop below.
        "final_offers": 0,
        # How many times the hook was actually asked. Zero with a hook installed
        # is "it never got a look in", NOT "it kept saying continue" (§6).
        "terminate_polls": 0,
    }
    terminated = False
    terminate_context: Optional[str] = None
    stop = [False]
    last_poll = [t0]
    poll_interval = float(terminate_poll_s)
    if poll_interval < 0.0:
        raise ValueError(f"terminate_poll_s must be non-negative, got {terminate_poll_s!r}")
    pending: list[tuple[np.ndarray, float]] = []
    # The accepted incumbent is tracked separately from HiGHS's own: HiGHS's best
    # solution may be a point the separator VETOED, and returning that as the OA
    # incumbent would report an infeasible point as feasible (CLAUDE.md §1). Only
    # a point the separator declined to cut is eligible.
    best: list[Optional[np.ndarray]] = [None]
    best_obj: list[Optional[float]] = [None]

    abandoned = [False]

    def _consult(context: str, dual_bound, elapsed: float) -> bool:
        """Ask the caller's hook whether to stop. Never swallows (CLAUDE.md §7)."""
        snapshot: dict[str, object] = dict(counts)
        snapshot["context"] = context
        snapshot["elapsed"] = elapsed
        snapshot["dual_bound"] = dual_bound
        counts["terminate_polls"] += 1
        answer = terminate_callback(snapshot)
        if isinstance(answer, str) and answer == "abandon":
            if context != "final":
                abandoned[0] = True
            return True
        return bool(answer)

    def _callback(callback_type, message, data_out, data_in, user_data):
        if callback_type == highspy.cb.HighsCallbackType.kCallbackMipInterrupt:
            # HiGHS hands every callback the SAME input struct, so the flag the
            # separator sets to request a restart is still set when the rebuilt
            # tree's first interrupt arrives -- and interrupts it before it has
            # done anything. Measured: with this branch not writing the flag, the
            # toy model below dropped from 7 restarts / optimal 9.0 to 1 restart /
            # feasible 15.0. Every path through here states the flag it wants.
            if stop[0]:
                data_in.user_interrupt = True
                return
            # Fires thousands of times a second, so it is answered on an interval.
            now = time.time()
            if now - last_poll[0] < poll_interval:
                data_in.user_interrupt = False
                return
            last_poll[0] = now
            raw_lb = float(data_out.mip_dual_bound)
            # #2013: report the master's RUNNING bound, as the restart arm and the
            # final result do, not the current tree's own. Rows are only ever added
            # to the master, so a finished tree's dual bound stays a valid lower
            # bound for every later tree, while a rebuilt tree's own bound starts
            # over at its root. Measured: the #1066 guard read that sawtooth as no
            # progress and abandoned converging routes -- slay07m (gap read
            # 0.0406 vs 0.0423 at 15 s) and p_ball_10b_5p_2d_m ("relative gap 1 vs
            # 1"). Panel over the 102 routed instances, 30 s: certified 94 -> 96
            # (those two, 20.6 / 21.2 s), none lost, 612 checks, 0 problems
            # (performance-plan section 103.3). The early exit that reads the same
            # snapshot is still held to the #1634 presolve-free cross-solve.
            lb_now = raw_lb if np.isfinite(raw_lb) else None
            if bound is not None:
                lb_now = bound if lb_now is None else max(bound, lb_now)
            stop[0] = _consult("interrupt", lb_now, now - t0)
            data_in.user_interrupt = stop[0]
            return

        x = np.asarray(data_out.mip_solution, dtype=np.float64).ravel()[:n]
        counts["mipsol_calls"] += 1
        if pending and any(_violates_pending(a, r, x) for a, r in pending):
            # #1658: this tree is already stale. A cut was requested and HiGHS has
            # not honoured the interrupt yet, so it keeps offering improving
            # solutions of a model that lacks the pending rows. One that violates
            # a pending row must not be judged: a separator that reports only rows
            # it has not emitted before (OA's) finds nothing new and accepts it.
            # Measured on the #1658 n=20 big-M portfolio: a point with master
            # objective 0.0058 and true objective 0.0301 (optimum 0.0104) was
            # accepted, became HiGHS's incumbent, capped the master's dual bound
            # at 0.0058 and left LP/NLP-BB uncertified. An offer that satisfies
            # every pending row is judged as usual -- it is checked against the
            # whole row set the separator has emitted.
            counts["stale_offers"] += 1
            data_in.user_interrupt = True
            return
        # CLAUDE.md §7: a separator that raises must crash the solve, not be read
        # as "this point is fine" -- an accepted point becomes the OA incumbent.
        raw = lazy_callback(x)
        rows = (
            []
            if raw is None
            else [(np.asarray(a, dtype=np.float64).ravel(), float(r)) for a, r in raw]
        )
        if rows:
            pending.extend(rows)
            counts["lazy_cuts"] += len(rows)
            data_in.user_interrupt = True
        else:
            obj = float(c_arr @ x)
            if best_obj[0] is None or obj < best_obj[0]:
                best[0], best_obj[0] = x.copy(), obj

    def _lp_relaxation_rounds() -> None:
        """#2013: separate ``node_callback`` at the master's LP relaxation.

        HiGHS offers no hook at fractional nodes, so a master built only from
        incumbent cuts keeps its initial linearization at every fractional node
        (smallinvDAXr2b200-220: 21,769 nodes uncertified at 30 s, against 1,565 to
        optimal with the in-house master's node hook). Before each tree, up to
        ``node_lp_rounds`` times: solve the LP relaxation, ask the separator for
        rows at that point, add them. The separator's rows are supporting
        hyperplanes of certified-convex functions, valid at every point, so this
        changes the master's bound only by tightening it.
        """
        for _ in range(int(node_lp_rounds)):
            if counts["node_cuts"] >= int(node_hook_cut_cap):
                return
            if time_limit is not None and float(time_limit) - (time.time() - t0) <= 0.0:
                return
            for key, val in (("solve_relaxation", True),):
                if h.setOptionValue(key, val) != highspy.HighsStatus.kOk:
                    raise RuntimeError(f"HiGHS rejected option {key}={val!r}")
            run_checked(h, mip=False)  # an LP
            if h.setOptionValue("solve_relaxation", False) != highspy.HighsStatus.kOk:
                raise RuntimeError("HiGHS rejected option solve_relaxation=False")
            counts["mipnode_calls"] += 1
            if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                return
            x_lp = np.asarray(h.getSolution().col_value, dtype=np.float64).ravel()[:n]
            if not np.all(np.isfinite(x_lp)):
                return  # no point to separate; these rounds are optional
            raw = node_callback(x_lp)
            rows = (
                []
                if raw is None
                else [(np.asarray(a, np.float64).ravel(), float(r)) for a, r in raw]
            )
            added = 0
            for coeffs, rhs in rows:
                if coeffs.shape[0] != n:
                    raise ValueError(f"node cut has {coeffs.shape[0]} coefficients, expected {n}")
                idx, vals, row_rhs = _prepare_cut_row(
                    coeffs, float(rhs), lb, ub, small_tol, large_tol, lift_to_unit=True
                )
                if idx.size == 0:
                    continue  # optional row: nothing HiGHS would take survived
                st = h.addRow(
                    -highspy.kHighsInf, row_rhs, int(idx.size), idx.astype(np.int32), vals
                )
                if st != highspy.HighsStatus.kOk:
                    raise RuntimeError(f"HiGHS rejected a node cut row (status {st})")
                added += 1
            counts["node_cuts"] += added
            if added == 0:
                return

    # #2221: highspy >= 1.16 swallows an exception raised in a callback (``run``
    # returns kError); the wrapper records it and ``run_checked`` re-raises it
    # after every ``run`` below, so a raising separator still crashes the solve.
    h.setCallback(wrap_callback(h, _callback), None)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    if terminate_callback is not None:
        h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)

    status = SolveStatus.ERROR
    bound = None
    nodes = 0
    iters = 0
    while True:
        # The node budget spans every rebuilt tree, like the time limit: each
        # restart gets what the earlier trees left (it was never forwarded).
        nodes_left = int(max_nodes) - nodes
        if nodes_left <= 0:
            status = SolveStatus.ITERATION_LIMIT
            break
        if h.setOptionValue("mip_max_nodes", _clamp_nodes(nodes_left)) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS rejected the remaining node limit")
        remaining = None
        if time_limit is not None:
            remaining = float(time_limit) - (time.time() - t0)
            if remaining <= 0.0:
                status = SolveStatus.TIME_LIMIT
                break
            if h.setOptionValue("time_limit", remaining) != highspy.HighsStatus.kOk:
                raise RuntimeError("HiGHS rejected the remaining time limit")
        pending.clear()
        if node_callback is not None:
            _lp_relaxation_rounds()
        run_checked(h, mip=True)

        info = h.getInfo()
        nodes += int(info.mip_node_count)
        iters += int(info.simplex_iteration_count)
        raw_bound = float(info.mip_dual_bound)
        # A run that failed claims nothing: ``mip_dual_bound`` is then a stale 0.0 (#1759).
        failed = _status_map(highspy).get(h.getModelStatus()) in (None, SolveStatus.ERROR)
        if np.isfinite(raw_bound) and not failed:
            bound = raw_bound if bound is None else max(bound, raw_bound)

        if stop[0]:
            # The hook interrupted the tree. HiGHS reports that as kInterrupt,
            # which is true but says nothing about who asked; record who.
            terminated = True
            terminate_context = "interrupt"
            status = _status_map(highspy).get(h.getModelStatus(), SolveStatus.ERROR)
            break

        if not pending:
            # #1658 (review of #1673): HiGHS does not route every solution through
            # kCallbackMipImprovingSolution -- one found in presolve or postsolve
            # is never offered. A tree can then finish "optimal" on a point the
            # separator never saw, and the loop ends with its bound stuck below the
            # incumbent: tls2 with rows scaled by 10^U(-6,6), under #1667's
            # presolve rules, finished optimal at 4.3 with the separator's only
            # accepted point at 5.3 (optimum 5.3). The final solution is therefore
            # separated here whenever it beats the best accepted point; cuts
            # rebuild the tree as usual, no cuts make it the accepted point.
            final_info = h.getInfo()
            if final_info.primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible:
                x_fin = np.asarray(h.getSolution().col_value, dtype=np.float64).ravel()[:n]
                if not np.all(np.isfinite(x_fin)):
                    # As in ``_solve_milp_once``: a NaN point voids this tree's
                    # verdict and bound. An incumbent the separator accepted stays.
                    status, bound = SolveStatus.ERROR, None
                    counts["nonfinite_points"] = counts.get("nonfinite_points", 0) + 1
                    break
                obj_fin = float(c_arr @ x_fin)
                if best_obj[0] is None or obj_fin < best_obj[0] - 1e-9 * max(1.0, abs(best_obj[0])):
                    counts["final_offers"] += 1
                    raw_fin = lazy_callback(x_fin)
                    fin_rows = (
                        []
                        if raw_fin is None
                        else [
                            (np.asarray(a, dtype=np.float64).ravel(), float(r)) for a, r in raw_fin
                        ]
                    )
                    if fin_rows:
                        pending.extend(fin_rows)
                        counts["lazy_cuts"] += len(fin_rows)
                    else:
                        best[0], best_obj[0] = x_fin.copy(), obj_fin
        if not pending:
            status = _status_map(highspy).get(h.getModelStatus(), SolveStatus.ERROR)
            if terminate_callback is not None:
                # The tree finished on its own, so there is nothing left to
                # interrupt -- but this is the ONLY moment at which a master that
                # converges inside its FINAL tree can be observed at all. The
                # separator falls silent exactly when the incumbent becomes good,
                # so that convergence arrives with no restart left to carry a
                # check-in, and the hook never sees the certificate it exists to
                # detect. The answer is deliberately ignored: reporting "stopped
                # early" for a tree that ran to completion would be false.
                _consult("final", bound, time.time() - t0)
            break

        # A cut was requested, so this tree is stale: append the rows and rebuild.
        counts["restarts"] += 1
        if terminate_callback is not None:
            last_poll[0] = time.time()
            if _consult("restart", bound, last_poll[0] - t0):
                terminated = True
                terminate_context = "restart"
                status = _status_map(highspy).get(h.getModelStatus(), SolveStatus.ERROR)
                if status == SolveStatus.OPTIMAL:
                    # The tree that just finished was solved to optimality, but its
                    # rows are stale -- the separator vetoed its incumbent. Calling
                    # that "optimal" would hand the caller a certificate for a
                    # master that is missing the cut we are about to not add.
                    status = SolveStatus.TIME_LIMIT
                break
        for coeffs, rhs in pending:
            if coeffs.shape[0] != n:
                raise ValueError(f"lazy cut has {coeffs.shape[0]} coefficients, expected {n}")
            idx, vals, row_rhs = _prepare_cut_row(
                coeffs, float(rhs), lb, ub, small_tol, large_tol, lift_to_unit=True
            )
            if idx.size == 0:
                # Nothing survived, so there is no row to add. Adding nothing would
                # restart an identical tree forever on a point the separator keeps
                # vetoing, so refuse instead of spinning.
                raise ValueError(
                    "the separator returned a lazy cut with no coefficient HiGHS will "
                    f"accept (small_matrix_value {small_tol:g}); there is no row to "
                    "add and the master would not change."
                )
            st = h.addRow(-highspy.kHighsInf, row_rhs, int(idx.size), idx.astype(np.int32), vals)
            if st != highspy.HighsStatus.kOk:
                raise RuntimeError(
                    f"HiGHS rejected a lazy cut row (status {st}): {idx.size} nonzeros, "
                    f"|coef| in [{np.min(np.abs(vals)):.3g}, {np.max(np.abs(vals)):.3g}], "
                    f"rhs {row_rhs:.6g}"
                )

    h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    if terminate_callback is not None:
        h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
    h.clearCallbacks()

    x_out, obj_out = best[0], best_obj[0]
    if bound is not None and obj_out is not None and bound > obj_out:
        # Only possible at HiGHS's own gap tolerance; a bound that crosses the
        # incumbent is not a bound.
        bound = obj_out

    # #1634: the master's bound is the OA lower bound; hold it against a presolve-free
    # solve of the final master before it leaves this function.
    time_left = None if time_limit is None else float(time_limit) - (time.time() - t0)
    if abandoned[0]:
        # The caller stopped this search to spend its budget elsewhere (see the
        # docstring): the cross-solve gets only the share the caller reserved for
        # it (#2059; none by default), and a bound it cannot confirm in that share
        # is withdrawn rather than published.
        time_left = (
            0.0
            if time_left is None
            else max(0.0, float(abandon_cross_check_fraction) * float(time_left))
        )
    status, bound, cross_diag = _cross_check_lazy_master(
        h, highspy, status, bound, time_left, objective=obj_out, extra_options=highs_options
    )
    independent_diag: dict[str, object] = {"ran": False, "requested": False}
    if confirm_bound_if is not None and (
        status == SolveStatus.INFEASIBLE or (bound is not None and bool(confirm_bound_if(bound)))
    ):
        # #2069: a verdict the caller will certify on is checked by a second engine.
        time_left = None if time_limit is None else float(time_limit) - (time.time() - t0)
        if abandoned[0] and time_left is not None:
            time_left = max(0.0, float(abandon_cross_check_fraction) * time_left)
        st_gap, rel_gap = h.getOptionValue("mip_rel_gap")
        if st_gap != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS would not report mip_rel_gap (status {st_gap})")
        status, bound, independent_diag = _confirm_lazy_master_independently(
            h, highspy, status, bound, time_left, obj_out, x_out, float(rel_gap)
        )
        independent_diag["requested"] = True

    return MILPResult(
        status=status,
        x=x_out,
        objective=obj_out,
        bound=bound,
        node_count=nodes,
        iterations=iters,
        wall_time=time.time() - t0,
        callback_stats={
            **counts,
            "terminated": terminated,
            "terminate_context": terminate_context,
            "abandoned": bool(abandoned[0]),
            "presolve_cross_check": cross_diag,
            "independent_confirmation": independent_diag,
        },
    )
