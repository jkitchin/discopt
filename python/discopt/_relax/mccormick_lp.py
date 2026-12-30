"""LP-form McCormick relaxation: bilinears lifted to aux columns, solved by HiGHS.

This is the "spatial-BB" relaxation: a polyhedral underestimator of the
nonconvex feasible set. Unlike the retired McCormick-NLP path (#1873), it
returns a globally optimal value of
the linear relaxation in one LP solve — no local minima, no warm-start
sensitivity. The trade-off is that bound information per node is loose
until spatial branching tightens variable domains.

The heavy lifting (term classification, McCormick row construction, aux
column bookkeeping) lives in :func:`build_milp_relaxation`. This module
is a thin wrapper that strips integrality on aux columns so the result is
a pure LP and exposes a simple ``compute(model, node_lb, node_ub)`` API
that fits the per-node call shape in :mod:`discopt.solver`.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from discopt._relax.discretization import DiscretizationState
from discopt._relax.milp_relaxation import (
    _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE,
    _RELAX_NUMERIC_CAP,
    _any_linear_constraint_form,
    _collect_affine_powers,
    _lp_warm_deadline_enabled,
    _quadratic_constraint_forms,
    build_milp_relaxation,
)
from discopt._relax.term_classifier import NonlinearTerms, classify_nonlinear_terms
from discopt._relax.uniform_relax import _OBJ_BOX_FLOOR_GARBAGE_CAP, RelaxationBuildAborted
from discopt.modeling.core import Model, VarType
from discopt.solver_tuning import _env_flag
from discopt.solver_tuning import current as _tuning

logger = logging.getLogger(__name__)
# Dedup key set so the oversize-lift fallback warns once per (cols, rows) shape.
_oversize_warned: set[int] = set()


# ── Cut-pool row helpers (P1: global cut pool) ──────────────────────────────
def _as_csr(A):
    import scipy.sparse as sp

    return A if sp.issparse(A) else sp.csr_matrix(A)


def _sparse_rows(A) -> int:
    return int(_as_csr(A).shape[0]) if A is not None else 0


def _sparse_cols(A) -> int:
    return int(_as_csr(A).shape[1]) if A is not None else 0


def _pool_has_rows(inherited_cuts: Optional[tuple]) -> bool:
    """True iff ``inherited_cuts`` is a non-empty ``(A_rows, b_rows[, idents])`` pool.

    Sparse-safe row count: the pool ``A_rows`` is a scipy CSR matrix, whose
    ``len()`` is *ambiguous and raises* — so a naive ``len(A_rows) > 0`` check
    throws and (when swallowed by the caller's node-solve guard) silently skips
    the node. Use ``.shape[0]`` via :func:`_sparse_rows` instead. Used to gate
    the C-43 pool-infeasible re-verification (only re-verify when a pool that
    could have been appended was actually on offer)."""
    if inherited_cuts is None:
        return False
    a_rows = inherited_cuts[0]
    return a_rows is not None and _sparse_rows(a_rows) > 0


# ── Column-identity-safe cut inheritance (C-44 / #567) ──────────────────────
#
# A root-pool row is stated by *column position* over the ROOT build's lifted
# column layout. Per node the relaxation is re-built (cold path) or re-lifted by
# lifted-FBBT, which can produce the *same column count* with *different column
# semantics* — a given position that was ``x_2·x_5·x_8`` at the root can become
# ``x_3·x_4`` at a node (measured on nvs22: 16–24 of 69 columns remap while the
# count is unchanged). Appending a pool row by position onto such a node then
# constrains the WRONG lifted variables → an invalid cut → a node holding the
# true optimum can be falsely Farkas-fathomed (the C-43 mechanism). The
# count-only guard (``sparse_cols == n_total``) cannot see this.
#
# The fix tags every pool row with the *identities* of the lifted columns it
# references (the structural term key — the ``(i,j)`` bilinear pair, the
# ``(i,p)`` monomial, the trilinear/multilinear tuple, the fractional power, the
# univariate-square base) and, per node, remaps each row's coefficients from
# root-column-identity → the node's current position for that SAME identity. A
# row that references a column whose identity is absent or changed at the node is
# INAPPLICABLE and is skipped (skipping an optional cut is always sound).


def column_identities(varmap: dict, n_total: int, n_orig: int) -> tuple:
    """Stable per-column identity keys for a lifted McCormick column layout.

    Returns a tuple of length ``n_total``. Position ``k`` carries a hashable
    identity that is *stable across builds* iff the column is either an original
    model variable (``("orig", k)``, always fixed) or an aux lifted by a
    structurally-keyed term map (bilinear ``(i,j)``, monomial ``(i,p)``,
    trilinear/multilinear tuple, fractional power, or univariate square). Any
    aux column not so claimed is tagged ``("opaque", k)`` — an identity that is
    only ever equal to itself at the *same* position, so a pool row that
    references it never remaps across a re-lifted layout and is skipped (sound).

    The univariate-square key ``(base_col, 2)`` is resolved through the *base*
    column's own identity, so a square of a lifted aux carries the aux's
    structural identity rather than a raw (unstable) column index.
    """
    ident: list = [("orig", k) if k < n_orig else None for k in range(n_total)]
    # Structurally-keyed aux maps: value is a column index, key is a stable
    # structural term identity (independent of build order / Python ``id``).
    for mapname in (
        "bilinear",
        "monomial",
        "trilinear",
        "multilinear",
        "fractional_power",
    ):
        m = varmap.get(mapname) or {}
        for key, col in m.items():
            if isinstance(col, (int, np.integer)) and 0 <= int(col) < n_total:
                ident[int(col)] = (mapname, key)
    # Univariate square: key ``(base_col, 2)``; resolve the base to its identity
    # (which may itself be a lifted aux) so the square is stably identified.
    usq = varmap.get("univariate_square") or {}
    for key, col in usq.items():
        if not (isinstance(col, (int, np.integer)) and 0 <= int(col) < n_total):
            continue
        base = key[0] if isinstance(key, tuple) and key else None
        base_id: object
        if isinstance(base, (int, np.integer)) and 0 <= int(base) < n_total:
            base_id = ident[int(base)]  # nested identity of the squared column
        else:
            base_id = base
        ident[int(col)] = ("univariate_square", (base_id, key[1] if len(key) > 1 else 2))
    # Any aux column left unclaimed: opaque, position-locked (never remaps).
    for k in range(n_total):
        if ident[k] is None:
            ident[k] = ("opaque", k)
    return tuple(ident)


def _incremental_pool_extend_enabled() -> bool:
    """``DISCOPT_INCREMENTAL_POOL_EXTEND`` (#1941 item 4A): carry a root cut pool
    wider than the incremental structure by appending its extra product / even-power
    columns (``PoolColumnExtension``) instead of cold-building the node.

    Graduated default-ON (2026-10-26) on the CLAUDE.md section-5 panel: 384 MINLPLib
    instances <= 200 vars/cons, 30 s, interleaved; cert-clean (2,304 checks, 0
    problems); fires on 8, where rbrock newly certifies (30 s limit -> 18.4 s) and
    the wall drops 99.2 -> 78.7 s with node counts unchanged on the other 7. ``=0``
    restores the cold build for a wider pool. Recorded in
    ``docs/dev/flag-retirement-audit.md``."""
    return os.environ.get("DISCOPT_INCREMENTAL_POOL_EXTEND", "1") != "0"


def _remap_pool_rows(a_rows, b_rows, root_idents, node_idents, ncol: int):
    """Remap root-pool rows onto a node's column layout by column identity.

    ``a_rows`` (dense 2-D array, one row per pooled cut over the ROOT layout) and
    ``b_rows`` are remapped so each root column position is moved to the node
    position that carries the SAME identity (``root_idents``/``node_idents`` are
    the identity tuples from :func:`column_identities`). A row is emitted only if
    EVERY column it references with a nonzero coefficient has its identity present
    at the node; otherwise the row is inapplicable and is dropped (sound — fewer
    cuts only loosen the relaxation).

    Returns ``(A_remapped, b_remapped, n_kept, n_skipped)`` where ``A_remapped``
    is an ``(n_kept, ncol)`` dense array in the NODE column space (or ``None`` if
    no row survives)."""
    a = np.atleast_2d(np.asarray(a_rows, dtype=np.float64))
    b = np.asarray(b_rows, dtype=np.float64).ravel()
    if a.size == 0 or a.shape[0] == 0:
        return None, None, 0, 0
    # node identity -> node column position (first wins; identities are unique
    # per build by construction — orig cols are unique, structural keys unique,
    # opaque keys carry their own position).
    node_pos: dict = {}
    for pos, key in enumerate(node_idents):
        if key not in node_pos:
            node_pos[key] = pos
    n_root_cols = len(root_idents)
    out_rows = []
    out_b = []
    n_skipped = 0
    for r in range(a.shape[0]):
        row = a[r]
        nz = np.nonzero(np.abs(row) > 0.0)[0]
        new_row = np.zeros(ncol, dtype=np.float64)
        ok = True
        for c in nz:
            if c >= n_root_cols:
                ok = False  # references a column absent from the root identity map
                break
            rid = root_idents[c]
            # An opaque root column has no verifiable stable identity across builds
            # (only its own position), so a nonzero coefficient on one cannot be
            # soundly remapped — refuse the row. (In practice pool rows never touch
            # opaque columns; this is defense-in-depth.)
            if isinstance(rid, tuple) and rid and rid[0] == "opaque":
                ok = False
                break
            tgt = node_pos.get(rid)
            if tgt is None:
                ok = False  # this lifted term is not present at the node → skip row
                break
            new_row[tgt] += row[c]
        if ok:
            out_rows.append(new_row)
            out_b.append(b[r])
        else:
            n_skipped += 1
    if not out_rows:
        return None, None, 0, n_skipped
    A_out = np.array(out_rows, dtype=np.float64)
    b_out = np.array(out_b, dtype=np.float64)
    return A_out, b_out, len(out_rows), n_skipped


def _append_relax_rows(milp, A_rows, b_rows) -> None:
    """Append ``A_rows z <= b_rows`` to a relaxation model's inequality block."""
    import scipy.sparse as sp

    R = _as_csr(A_rows)
    b = np.asarray(b_rows, dtype=np.float64)
    if milp._A_ub is None:
        milp._A_ub, milp._b_ub = R, b
    elif sp.issparse(milp._A_ub):
        milp._A_ub = sp.vstack([milp._A_ub, R], format="csr")
        milp._b_ub = np.concatenate([np.asarray(milp._b_ub), b])
    else:
        milp._A_ub = np.vstack([np.asarray(milp._A_ub), R.toarray()])
        milp._b_ub = np.concatenate([np.asarray(milp._b_ub), b])


# When a per-node wall-clock budget is threaded through solve_at_node, no single
# internal re-solve is handed less than this floor (keeps a node that straddles
# the deadline from receiving a zero/negative budget the backend would reject).
_SOLVE_DEADLINE_FLOOR_S = 0.05

# Empty-box guard tolerance (#732 Stage 1): a node box whose lower bound crosses
# its upper bound by more than this (relative to the bound magnitude) is a
# genuinely empty box — ``solve_at_node`` answers ``infeasible`` (the
# definitionally correct verdict) instead of crashing the relaxation build. A
# crossing within the tolerance is treated as float round-off and repaired by
# widening to the enclosing box (sound — widening only enlarges the relaxation).
_EMPTY_BOX_TOL = 1e-6


def _tolerance_robust_emptiness() -> bool:
    """``DISCOPT_FARKAS_ROBUST_MARGIN`` (#2581), read where the Farkas check lives."""
    from discopt.solvers.milp_simplex import _farkas_robust_margin_enabled

    return _farkas_robust_margin_enabled()


#: Relative widenings tried, in order, when a node LP is empty only within the
#: robust-Farkas tolerance (#2581, ``_resolve_tolerance_widened``): the same value
#: as ``milp_simplex._FARKAS_ROBUST_TOL``, where the measurement for it is recorded.
#: A 1e-6 second step was measured and dropped: it bounds the nodes 1e-8 cannot,
#: but on ``ann_fermentation_exp`` those bounds sit 1e-3 below the incumbent and
#: cost the certificate.
_TOLERANCE_WIDEN_STEPS = (1e-8,)
#: Outcome of each ``_resolve_tolerance_widened`` call (#2581): ``bounded``,
#: ``infeasible`` (robustly, on the widened box) or ``inconclusive``. Diagnostic
#: only; it exists so a panel can show the re-solve fired.
TOLERANCE_WIDEN_OUTCOMES: "collections.Counter[str]" = collections.Counter()

# #1229: an ``optimal`` node's certified bound this far below its vertex objective
# (relative, floor 1) triggers the row-filtered re-solve. A healthy NS bound is
# within ~1e-9 relative of the vertex; hda's root loose bound is ~87x the vertex.
_LOOSE_BOUND_REL_GAP = 1e-3

# Cap on constraints probed per node by the (opt-in, default-OFF) G-convexity
# separator (#181) — bounds the per-node interval-Hessian certification cost.
_GCONV_MAX_CONSTRAINTS = 16

# Per-node wall budget for the integer-ratio partition dive (issue #309). The
# dive runs a handful of piece LPs; this cap keeps a pathological node from
# stalling the loop (the partitioner also caps its LP count).
_INTEGER_RATIO_DIVE_BUDGET_S = 5.0

# Densification cap for the lifted relaxation. The matrix-form MILP backends
# (warm-started Rust simplex, POUNCE) materialize a DENSE ``(m, n+m)`` constraint
# array plus a dense ``m×m`` slack identity, so their footprint scales as
# ``(n_cols + n_rows) * n_rows`` cells. A binary-multilinear lift explodes the row
# count -- e.g. autocorr_bern's degree-4 objective lifts to ~3.7k cols × ~85k rows,
# whose dense form is ~7.5e9 cells (~60 GB): the allocation thrashes swap and never
# returns (a hang, not a bound). Above this cap the LP relaxer declines the node
# (returns no bound) and the spatial/integer B&B falls back to the rigorous
# alphaBB/interval underestimator -- a valid, if weaker, lower bound -- so the
# solve still returns its incumbent within the time limit instead of hanging.
# ~1e8 cells ≈ 800 MB dense: far above any well-posed relaxation in practice
# (typical MINLP lifts are < 1e6 cells) and far below the multi-GB blowup.
_MAX_RELAX_DENSE_CELLS = 1.0e8

# Nonzero ceiling for the per-node McCormick LP under the opt-in
# ``SolverTuning.sparse_large_lp`` flag. The whole per-node path is sparse now, so
# the dense-cell guard above is the wrong cost model — memory is O(nnz), not
# O(rows*cols). With the flag set the guard becomes nnz-based against this cap
# (~0.4 GB of f64 data), so a large *sparse* lift earns its rigorous McCormick LP
# bound instead of being declined. Matches ``incremental_mccormick._MAX_INCREMENTAL_NNZ``.
_MAX_SPARSE_LP_NNZ = 50_000_000


def _lp_lift_too_large(n_cols: int, n_rows: int, nnz: int) -> bool:
    """Whether a per-node lift should be declined (``skipped_oversize``).

    Default: the legacy dense-cell guard ``(n_cols+n_rows)*n_rows > cap`` — a proxy
    for the matrix-form backend's dense allocation. Under the opt-in
    ``sparse_large_lp`` flag the path is fully sparse, so switch to a nonzero-based
    ceiling: a large sparse lift is memory-safe and its LP is a valid (rigorous)
    bound, so decline only a pathologically dense structure. Sound either way — a
    decline only forgoes a node's LP bound, never fathoms."""
    if _tuning().sparse_large_lp:
        return nnz > _MAX_SPARSE_LP_NNZ
    return (n_cols + n_rows) * n_rows > _MAX_RELAX_DENSE_CELLS


# (The lifted-LP FBBT constants — ``_LIFTED_FBBT_ROUNDS/_TOL/_UNPIN_EPS`` — and the
# ``_lifted_lp_fbbt`` propagation sweep were removed with the ``DISCOPT_LIFTED_FBBT``
# flag in #581, #184's default-OFF opt-in that graduated-gated net-negative.)

# Lazy re-separation, relaxer-side arm (C-42, the THRU-4 follow-on). Under
# root-pool inheritance (``skip_pool_separators``) a node normally skips the
# per-node square/PSD point-separation loops — sound (skipping only loosens)
# but not free on every class: on tspn05-shape spatial models the inherited
# pool alone leaves each node too loose to fathom, the tree's bound stalls,
# and the certificate is lost at budget (THRU-4 graduation, #552). The full
# trigger is split between two layers:
#   (a) the DRIVER's global-bound-stall governor (``solver.py``,
#       ``_LAZY_RESEP_STALL_WINDOW`` there): when the tree's global lower
#       bound stagnates, it stops passing ``skip_pool_separators`` for a
#       bounded probe of node solves, and mutes again if the probe does not
#       move the bound;
#   (b) this module's stride safety net: every ``_LAZY_RESEP_STRIDE``-th
#       skip-eligible node solve runs the full separation pass regardless, so
#       inheritance can never fully starve a class the governor misjudges.
#
# Two per-NODE signals were tried first and FALSIFIED by measurement
# (2026-07-07, this branch — kept as a negative result per CLAUDE.md §4):
#   * "node LP value fails to improve on the parent's bound" fires on 185/191
#     nvs19 nodes — on the dense integer-QP class the node LP sitting at the
#     parent bound is the NORMAL state (closure comes from branching depth),
#     and the resulting re-separation destroys the 2–5× throughput win of
#     #551 (nvs19 loses its 53 s certificate again);
#   * "LP-value gain of the re-separation pass below a threshold" does not
#     discriminate either: on nvs19 the per-fire LP gain is LARGE (median
#     rel. gain 0.117) yet worthless for the 60 s certificate — separation
#     there is bound-productive but wall-unproductive.
# The discriminating signal is the GLOBAL bound's progress per wall spent,
# which only the driver can see — hence the split above.
#
# The stride is GLOBAL — never tuned per instance. Firing more only tightens
# a node's relaxation (every emitted cut is valid) and firing less only
# loosens it, so the net affects performance, never soundness. Sized by
# measurement: one separation pass on the dense integer-QP class costs
# seconds (THRU-3: the loops are 73%+12% of the nvs24 solve wall), and a
# 1-in-16 net measurably degraded nvs24's node throughput (49 -> 29 nodes at
# the same 60 s budget); 1-in-64 keeps the starvation guarantee at a bounded
# ~1.5 % worst-case node overhead.
_LAZY_RESEP_STRIDE = 64


#: Provenance tally for the node-bound certificate (#1278 F). ``_certify`` bumps
#: exactly one key per certified node, naming WHICH argument certified the bound:
#:
#:   ``ns_safe_bound``   a Neumaier-Shcherbina safe bound from the in-house
#:                       simplex's own duals -- rigorous for ANY dual vector, so
#:                       a drifted basis only loosens it;
#:   ``milp_dual``       the engine's own B&B dual bound (``node_bound_mode="milp"``);
#:   ``trusted_backend`` the ``auto`` backend's optimum (HiGHS / POUNCE), taken on
#:                       trust -- no certificate is produced on that path;
#:   ``trusted_vertex``  the in-house simplex's vertex objective with no computable
#:                       safe bound (a free nonlinear column), accepted only when
#:                       the relaxation is well-conditioned;
#:   ``declined``        no bound this node could certify -- the driver branches.
#:
#: Diagnostic only: nothing reads it back and no bound depends on it, so the
#: relaxation is byte-identical whether or not it is consulted. It exists because
#: "is this bound rigorous?" was not answerable from outside the solver, which is
#: what #1278 F asked for.
BOUND_PROVENANCE: "collections.Counter[str]" = collections.Counter()


def reset_bound_provenance() -> None:
    """Zero the tally (per-solve scoping is the caller's business)."""
    BOUND_PROVENANCE.clear()


# ``expm1`` is ``exp`` shifted by a constant, which leaves its secant gap unchanged.
_UNI_KIND = {"exp": 0, "expm1": 0, "log": 1, "sqrt": 2}


def spatial_score_univariate_enabled() -> bool:
    """``DISCOPT_SPATIAL_SCORE_UNIVARIATE`` (performance-plan §155).

    Adds the secant gap of ``exp``/``log``/``sqrt`` of an affine function of one
    column to the #1978 spatial branching score, which otherwise sees only
    products and powers. Branching-only: both children still cover the parent
    box, so no bound or cut moves. Probe: ``tree/py_spatial_score_univariate_terms``.

    **Graduated (default ON, 2026-12-13); ``=0`` restores the products-only score.**

    Entry experiment: ann_fermentation_exp with ``x6 = 0.025 x2 - 3.5``
    substituted (what ``DISCOPT_PRESOLVE_APPLY`` does) was open after 3,003 nodes
    OFF and certified in 57 ON; the real file with the route ON certifies in 55
    nodes / 5.8 s. Section 5 panels (30 s, interleaved, 0 problems in either):
    default route, 198 instances (in-repo corpus + every MINLPLib instance with an
    exp/log/sqrt opcode and <= 200 vars/cons), certified 138 -> 138, fires on 9,
    changes a pick on 1 with the same bound (neutral); route ON, the 264 §154.4
    instances, certified 119 -> 120 (ann_fermentation_exp, both reps), no loss.
    Graduated under bar 2 reason (b): it removes the only bar-1 failure of the
    presolve-apply route. Read at call time.
    """
    return _env_flag("DISCOPT_SPATIAL_SCORE_UNIVARIATE", default=True)


def _affine_one_column(expr, model: Model):
    """``(col, a, b)`` with ``expr == a * x[col] + b``, or ``None``.

    Handles variable references, scalar constants, ``+``/``-``, negation and
    multiplication or division by a constant; anything else (two columns, a
    nonlinear node, an array) is ``None``.
    """
    from discopt._relax.term_classifier import _get_flat_index
    from discopt.modeling.core import BinaryOp, Constant, UnaryOp

    def walk(e):
        if isinstance(e, Constant):
            v = np.asarray(e.value, dtype=np.float64)
            return (None, 0.0, float(v)) if v.size == 1 else None
        if isinstance(e, UnaryOp):
            if e.op != "neg":
                return None
            r = walk(e.operand)
            return None if r is None else (r[0], -r[1], -r[2])
        if isinstance(e, BinaryOp):
            lft, rgt = walk(e.left), walk(e.right)
            if lft is None or rgt is None:
                return None
            if e.op in ("+", "-"):
                sg = 1.0 if e.op == "+" else -1.0
                if lft[0] is not None and rgt[0] is not None and lft[0] != rgt[0]:
                    return None
                col = lft[0] if lft[0] is not None else rgt[0]
                return (col, lft[1] + sg * rgt[1], lft[2] + sg * rgt[2])
            if e.op == "*":
                if lft[0] is None:
                    return (rgt[0], lft[2] * rgt[1], lft[2] * rgt[2])
                if rgt[0] is None:
                    return (lft[0], rgt[2] * lft[1], rgt[2] * lft[2])
                return None
            if e.op == "/" and rgt[0] is None and rgt[2] != 0.0:
                return (lft[0], lft[1] / rgt[2], lft[2] / rgt[2])
            return None
        idx = _get_flat_index(e, model)
        return None if idx is None else (int(idx), 1.0, 0.0)

    r = walk(expr)
    if r is None or r[0] is None or r[1] == 0.0:
        return None
    if not (np.isfinite(r[1]) and np.isfinite(r[2])):
        return None
    return r


def univariate_score_terms(general_nl, model: Model) -> list[tuple[int, float, float, int]]:
    """The ``exp``/``log``/``sqrt`` calls in ``general_nl`` whose argument is an
    affine function of one column, deduplicated, as ``(col, a, b, kind)``."""
    from discopt.modeling.core import FunctionCall

    out: set[tuple[int, float, float, int]] = set()
    for e in general_nl:
        if not isinstance(e, FunctionCall) or len(e.args) != 1:
            continue
        kind = _UNI_KIND.get(e.func_name)
        if kind is None:
            continue
        r = _affine_one_column(e.args[0], model)
        if r is not None:
            out.add((r[0], float(r[1]), float(r[2]), kind))
    return sorted(out)


@dataclass
class MccormickLPResult:
    """Outcome of one LP-form McCormick relaxation solve.

    The ``dual`` / ``col_status`` / ``safe_bound`` / ``reduced_costs`` fields are
    additive node-LP marginals (cert:T2.4a), populated only on the incremental
    fast path (``_try_incremental_node``) and only when the caller requests them
    (``want_marginals=True``). They are a pure side-channel for per-node
    duality-based reduction (cert:T2.4b ``reduce_node``); they never influence the
    reported ``lower_bound``/``x`` (those are byte-identical whether or not the
    marginals are computed), so a solve that does not request them is unchanged.
    """

    status: str
    lower_bound: Optional[float] = None
    x: Optional[np.ndarray] = None  # first ``n_orig`` columns of the LP solution
    # cert:T2.4a marginals (incremental fast path only; None otherwise).
    dual: Optional[np.ndarray] = None  # row duals y of the std-form node LP
    col_status: Optional[np.ndarray] = None  # final std-form column status (warm basis)
    safe_bound: Optional[float] = None  # Neumaier-Shcherbina safe LP lower bound (== lower_bound)
    reduced_costs: Optional[np.ndarray] = None  # d_j = c_j - (A^T y)_j for the ORIGINAL columns
    #: #1397: per-column round-off scale of ``reduced_costs``, ``|c_j| + (|A|^T|y|)_j``.
    #: ``d_j`` is a *difference*, so its own magnitude says nothing about how much of
    #: it could be arithmetic noise -- a ``d_j`` of 1e-7 built by cancelling two 1e9
    #: terms is indistinguishable from zero, and reduced-cost fixing divides by it.
    #: Populated on exactly the same path and under the same conditions as
    #: ``reduced_costs``; ``None`` means a consumer must not trust a small ``d_j``.
    rc_absum: Optional[np.ndarray] = None
    #: #2581: the node LP came back ``infeasible`` with a Farkas ray that did not
    #: prove emptiness beyond the feasibility tolerance (``status`` is then
    #: ``numerical``). The wrapper re-solves such a node once over a widened box.
    uncertified_empty: bool = False

    def __post_init__(self) -> None:
        # #961 contract: ``optimal`` asserts a solved relaxation WITH a certified
        # finite bound. A solve that finished but could not certify one must use
        # ``"uncertified"`` (non-fathoming, no bound) instead — five corpus
        # instances leaked ``optimal``/``lower_bound=None`` to callers, and the
        # baseline generator recorded the resulting crash as a plausible "no
        # bound". Refuse loudly here so the pair can never be constructed again.
        if self.status == "optimal" and (
            self.lower_bound is None or not np.isfinite(self.lower_bound)
        ):
            raise ValueError(
                "MccormickLPResult contract violation (#961): status='optimal' "
                f"requires a finite lower_bound, got {self.lower_bound!r}; "
                "use status='uncertified' for a solved-but-uncertified node"
            )


def _no_retry_past_deadline_disabled() -> bool:
    """``DISCOPT_NODE_RETRY_PAST_DEADLINE=1`` restores the pre-#1989 behaviour.

    By default (#1989) ``solve_at_node`` does not START the C-42 pool-strip retry or
    the #671 row-filter retry once the node's own deadline has passed. This is an
    opt-out for that shipped default, kept so it can be A/B'd: it re-admits both
    retries on a spent budget (each then runs on the ``_SOLVE_DEADLINE_FLOOR_S``
    grant, as before). Read at call time.
    """
    import os as _os

    return _os.environ.get("DISCOPT_NODE_RETRY_PAST_DEADLINE", "0") not in (
        "0",
        "",
        "false",
        "False",
        "off",
    )


def free_column_lp_cert_enabled() -> bool:
    """``DISCOPT_FREE_COLUMN_LP_CERT`` gate (#1869 (b)): certify a declined McCormick
    node LP with an unbounded nonlinear column through the verified HiGHS LP route.

    With open columns the floating dual's reduced costs land on an open side and the
    in-house Neumaier--Shcherbina bound is ``-inf`` even where the LP is bounded;
    ``lp_milp_highs.solve_lp_std`` can still certify such an LP (#1729 dual scaling,
    the rational ``exact_ns_bound``). ``prolog`` was the motivating example, wrongly:
    see the retraction below.
    Its bound is rigorous for ANY dual, so HiGHS's accuracy decides only whether a
    bound is found. Bound-changing (a node that had none gets one), so gated per
    CLAUDE.md section 5; read at call time.

    **Graduated (default ON, 2026-10-22).** Panel over the 120 local MINLPLib
    instances (<= 200 vars/cons) that keep an unbounded continuous variable after
    FBBT, ON vs OFF, 30 s, interleaved: cert-clean (240 rows, 0 problems: no bound
    past an optimum, every incumbent passes ``verify_point`` on a fresh model) and
    net-positive -- certified 88 -> 91, none lost (``prolog`` time limit with no
    bound -> optimal in 289 nodes / 13.3 s; ``ex7_3_3`` and ``ex9_1_1`` also gained);
    fewer nodes where both certify (``ex9_1_5`` 3 -> 1, ``ex9_1_8`` 5 -> 3), total
    wall 1494 -> 1424 s. ``=0`` restores the decline.

    **Retracted in part (#1966):** the ``prolog`` gain was a false certificate.
    prolog's root LP over the FBBT box is *exactly unbounded below* over its double
    data: a rational ray ``d >= 0`` on columns open above has ``A d = 0`` and
    ``c^T d = -1.7053e-13``, because ``x18 <= fl(3340.8) x7``, ``x19 <= fl(371.2) x7``,
    ``x7`` is priced at ``3712`` and ``fl(3340.8) + fl(371.2) - 3712 = 1.7053e-13``
    in binary (zero in decimal). The pre-#1956 NS bound rounded the matching
    reduced cost to 0.0. No dual correction can bound this LP, and root OBBT
    (``run_obbt``: ``x2 <= 1918``, ``x4 <= 862``) leaves an exact ray of the same
    cost, so ``exact_ns_bound``'s abstention is correct
    (``test_1966_prolog_root_lp_exactly_unbounded.py``). Certifying prolog needs a
    relaxation whose limit along ``x7 -> inf`` respects the shared budget
    ``x2 + x3 <= 0.94 S1 - ...`` (e.g. RLT products of that row with ``x0``), not a
    better dual. The other gains (``ex7_3_3``, ``ex9_1_1``, ``ex9_1_5``,
    ``ex9_1_8``) still certify; the net-positive bar rests on them.
    """
    return os.environ.get("DISCOPT_FREE_COLUMN_LP_CERT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def declined_lp_cert_enabled() -> bool:
    """``DISCOPT_DECLINED_LP_CERT`` gate (#1941, ex14_1_7): widen the #1869 (b)
    verified-HiGHS handoff from "an unbounded *nonlinear* column" to any optimal,
    continuous node LP that every in-house certificate declined.

    Measured on ex14_1_7 (minimax: ``g_k <= x10``, ``-g_k <= x10``, ``x10`` free and
    only linear): the uniform relaxation already shares each ``g_k`` aux column
    between the paired rows and its root LP solves to 0.0, the ``.solu`` optimum. The
    bound is lost to certification, not relaxation: the NS safe bound abstains on the
    free ``x10`` (reduced-cost interval straddles 0), ``trusted_vertex`` is refused
    because aux bounds reach 1.77e9 (> ``_LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE``), and
    the #1869 handoff never fires because ``x10`` is linear. Handing that LP to
    ``_verified_free_column_bound`` returns -1e-12. The bound is rigorous for any
    dual (same route as #1869 (b)), so this only decides whether a node gets one.

    Bound-changing, so gated per CLAUDE.md section 5; read at call time.

    **Graduated (default ON, 2026-10-26).** Screen: all 782 local MINLPLib instances
    with <= 200 vars and <= 200 cons, 20 s, counting handoffs that only this arm
    reaches (the #1869 arm short-circuits it): it fires on 3 (``btest14``,
    ``ex14_1_2``, ``ex14_1_7``); on the other 779 ON and OFF run identical code.
    Panel on those 3, OFF/ON interleaved, 3 reps, 60 s: *cert-clean* (18 rows, 39
    executed checks, 0 problems: no bound past ``minlplib.solu``'s opt/best dual,
    every incumbent passes ``verify_point`` on a fresh model) and net-positive --
    ``ex14_1_7`` time limit (bound -341.28, ~430 nodes) -> **optimal 3/3 in 3 nodes,
    1.7 +/- 0.1 s**; ``ex14_1_2`` unchanged (the route abstains there); ``btest14``
    within run-to-run spread (bound -168.07..-168.26 OFF vs -168.17..-168.26 ON).
    ``=0`` restores the decline.
    """
    return os.environ.get("DISCOPT_DECLINED_LP_CERT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def _verified_lp_engines() -> tuple[Optional[str], ...]:
    """The ``solve_lp_std`` engines :func:`_verified_free_column_bound` tries, in order.

    #2226: this route was written as "the verified HiGHS LP route" (#1869 (b)), and
    ``solve_lp_std``'s own default became the Rust engine in #2196 (P6.4), which
    silently moved it. #2233 returned the LP seams to ``DISCOPT_LP_ENGINE=auto``
    (HiGHS where ``highspy`` imports, the Rust engine on ``error``) but missed this
    one. Measured on ex8_5_3 (bundle ON, 300 nodes): one node LP (155 x 192, |A| in
    [8e-3, 171]) on which the Rust simplex reports ``numerical`` -- its final audit
    finds a basic column outside its bound after EXPAND -- while HiGHS solves it to
    ``optimal`` -0.0676; the declined node was fathomed without proof, its pop-time
    bound -0.5665 became the reported floor, and the solve stopped uncertified where
    it had certified at 219 nodes. Same rule as #2233: an explicit
    ``DISCOPT_LP_STD_ENGINE`` (``None`` here: ``solve_lp_std`` reads it) or
    ``DISCOPT_LP_ENGINE`` is honoured with no fallback. Every engine's answer is
    re-verified against the LP by ``solve_lp_std``, so the order never decides
    soundness.

    The fallback decision is the shared one (``solver._lp_engine_falls_back``). User
    HiGHS options suppress it only where they actually reach HiGHS: inside the pure
    LP/MILP route's ``user_options`` scope (``lp_milp_highs._USER_OPTIONS``), where
    ``engine=None`` makes ``solve_lp_std`` pick HiGHS and a HiGHS error is reported,
    as in ``_engine_fallback_applies``. On an MINLP ``highs_options`` never reach this
    route (the solve warns they were not used), so they do not move it to Rust
    (#2226 re-review). Every case that is not the ``auto`` fallback or an explicit
    ``DISCOPT_LP_ENGINE=highs`` passes ``engine=None``, so ``solve_lp_std``'s own
    rules still apply (its seam variable, the options scope, the HiGHS-MILP route).
    """
    from discopt._optional_highs import highs_available
    from discopt.solver import _env_selector, _lp_engine, _lp_engine_falls_back
    from discopt.solvers.lp_milp_highs import _USER_OPTIONS

    # #2868 made ``auto`` Rust first on the pure LP / MILP seams; this route is not one
    # of them (it certifies node LPs the in-house certificates declined, #1869 (b)) and
    # keeps HiGHS first. The reason was ex14_1_7's root LP, where the Rust dual's noise
    # left the NS bound 5.4e-5 short; ``denoised_dual`` certifies it now, but Rust first
    # on this route has not been measured since.
    if _lp_engine_falls_back("DISCOPT_LP_STD_ENGINE"):
        if highs_available() and not _USER_OPTIONS.get():
            return ("highs", "rust")
        return (None,)
    if _env_selector("DISCOPT_LP_STD_ENGINE") is None and _lp_engine() == "highs":
        return ("highs",)
    return (None,)


def _verified_free_column_bound(milp, time_limit: Optional[float]):
    """``(bound, x)`` from the verified LP route on ``min c'x, A_ub x <= b_ub``
    (slacks in ``[0, inf)`` make it the route's equality form), or ``(None, None)``.
    The engine follows ``DISCOPT_LP_ENGINE`` (:func:`_verified_lp_engines`)."""
    import scipy.sparse as sp

    from discopt.solvers.lp_milp_highs import StdForm, solve_lp_std

    A = milp._A_ub
    if A is None or milp._b_ub is None:
        return None, None
    A = sp.csr_matrix(A) if not sp.issparse(A) else A.tocsr()
    m, n = A.shape
    lo = np.array([b[0] for b in milp._bounds], dtype=np.float64)
    hi = np.array([b[1] for b in milp._bounds], dtype=np.float64)
    lo[lo <= -_RELAX_NUMERIC_CAP] = -np.inf
    hi[hi >= _RELAX_NUMERIC_CAP] = np.inf
    sf = StdForm.from_arrays(
        np.concatenate([np.asarray(milp._c, dtype=np.float64), np.zeros(m)]),
        sp.hstack([A, sp.identity(m, format="csr")]).tocsc(),
        np.asarray(milp._b_ub, dtype=np.float64),
        np.concatenate([lo, np.zeros(m)]),
        np.concatenate([hi, np.full(m, np.inf)]),
        obj_const=float(milp._obj_offset),
    )
    t0 = time.perf_counter()
    engines = _verified_lp_engines()
    for k, eng in enumerate(engines):
        rem = None if time_limit is None else float(time_limit) - (time.perf_counter() - t0)
        if rem is not None and rem <= 0.0:
            return None, None
        out = solve_lp_std(sf, time_limit=rem, engine=eng)
        if out.status != "error" or k == len(engines) - 1:
            break
        BOUND_PROVENANCE["verified_engine_fallback"] += 1
    if out.status != "optimal" or out.bound is None or not np.isfinite(out.bound):
        return None, None
    if out.x is None:
        return None, None
    return float(out.bound), np.asarray(out.x, dtype=np.float64)[:n]


def _no_bound_status(status: str) -> str:
    """Status for a no-bound result derived from an LP solve with ``status``.

    ``"optimal"`` may not travel without a finite bound (#961, see
    :class:`MccormickLPResult`); a solved LP whose bound every certification
    route declined is reported as ``"uncertified"``. Any other status (already
    non-fathoming, bound-less) passes through unchanged.
    """
    return "uncertified" if status == "optimal" else status


# Rolling window over recent singular-tangent rows (#1119). Sized to a few nodes'
# worth of separation rounds so the gate reacts within a subtree rather than to the
# whole tree's history.
_ST_WINDOW = 256
# A row counts as binding when its slack at the LP optimum it was added to is within
# this relative tolerance of zero — the same scale the separator's own violation test
# uses, so "emitted because violated" and "binding after re-solve" are measured
# against one yardstick.
_ST_BINDING_TOL = 1e-7


#: Process-wide totals of the #1990 retry across every relaxer (the per-relaxer
#: ``_rlt_strip_stats`` reach ``solver_stats`` only for the tree's own relaxer).
RLT_STRIP_TOTALS: dict[str, int] = {"retries": 0, "certified": 0}


def _rlt_strip_retry_enabled() -> bool:
    """Re-solve a node without its level-1 RLT rows when the RLT LP does not certify
    (``DISCOPT_RLT_STRIP_RETRY``, issue #1990; **default ON**, ``=0`` restores the
    legacy path).

    Bound-changing (CLAUDE.md §5): it changes the bound of exactly the nodes whose
    RLT-augmented LP gave no certified verdict, which otherwise fall through to the
    #671 row filter. Graduated on its panel (``docs/dev/performance-plan.md`` §97):
    cert-clean everywhere it fires (haverly, mathopt3, nvs16, ex8_5_4, ex1252a of
    424 screened), neutral at 30 s, and ex1252a's 600 s bound 56 665 -> 87 589."""
    return _env_flag("DISCOPT_RLT_STRIP_RETRY", default=True)


class MccormickLPRelaxer:
    """Reusable per-node LP-form McCormick relaxation.

    Term classification and the empty :class:`DiscretizationState` are built
    once at construction time. Each call to :meth:`solve_at_node` rebuilds
    the lifted LP with the node's bound box and solves it via HiGHS.
    """

    def __init__(
        self,
        model: Model,
        *,
        backend: str = "simplex",
        psd_cuts: bool = False,
        rlt_cuts: bool = False,
        rlt_level1: bool = False,
        build_incremental: bool = True,
        deadline: Optional[float] = None,
        terms_deadline: Optional[float] = None,
    ) -> None:
        """``deadline`` (absolute ``perf_counter`` time) bounds the incremental
        structure's construction builds; ``None`` reads the model's
        ``_solve_deadline`` (#654). A caller with its own grant passes it so the
        bound does not depend on the model carrying the attribute (#2394).

        Past ``terms_deadline`` the reading of the model's terms ends with
        ``WalkDeadlineReached``, for a caller that goes on without a relaxer: it takes
        1.5 s for a dense quadratic in 1,000 variables."""
        self._model = model
        # The solve-level deadline the construction builds and the composite-lift
        # probe honour (#2394); ``None`` when there is none (outside a solve).
        self._solve_deadline: Optional[float] = (
            deadline if deadline is not None else getattr(model, "_solve_deadline", None)
        )
        self._terms: NonlinearTerms = classify_nonlinear_terms(model, abort_deadline=terms_deadline)
        # #1978: the MODEL's own bilinear pairs / monomials (flat original
        # columns) for the Python tree's spatial branching score. Not the
        # engine's ``bilinear_map``: that also holds the products RLT lifts
        # (#1944), whose gaps are relaxation artefacts -- scoring them steered
        # branching onto columns the model only uses linearly.
        self._score_terms: tuple[list[tuple[int, int]], list[tuple[int, int]]] = (
            sorted((int(a), int(b)) for a, b in self._terms.bilinear),
            sorted((int(i), int(p)) for i, p in self._terms.monomial),
        )
        # performance-plan §155: the model's exp/log/sqrt of an affine function
        # of one column, as ``(col, a, b, kind)`` (kind 0 exp, 1 log, 2 sqrt),
        # for the same score. Empty with ``DISCOPT_SPATIAL_SCORE_UNIVARIATE=0``.
        self._score_univariate: list[tuple[int, float, float, int]] = (
            univariate_score_terms(self._terms.general_nl, model)
            if spatial_score_univariate_enabled()
            else []
        )
        # Opt-in per-node PSD (moment) cut separation (W2e): enforce the lifted
        # moment matrix M = [[1, x^T],[x, X]] >= 0 by separating dense clique cuts
        # at each node, tightening the bound toward the SDP relaxation.
        self._psd_cuts = psd_cuts
        # Opt-in per-node targeted RLT (constraint-factor x bound-factor) cuts:
        # for each linear constraint and variable bound factor, separate the
        # violated product cut linearized over the lifted columns.
        self._rlt_cuts = rlt_cuts
        # LP backend for the per-node relaxation solve: "simplex" routes to the
        # pure-Rust warm-started simplex (no JAX in the spatial-B&B relaxation
        # path); "auto" keeps HiGHS->POUNCE. Falls back automatically if the
        # Rust binding is unavailable.
        self._backend = backend
        # Per-family separation timers (cert:T0.3). Accumulated across every
        # ``solve_at_node`` call for this relaxer instance; surfaced on the final
        # SolveResult.solver_stats. Pure instrumentation — never affects control
        # flow or the emitted cuts.
        self._sep_timers: dict[str, float] = {
            "multilinear": 0.0,
            "edge_concave": 0.0,
            "univariate_square": 0.0,
            "convex": 0.0,
            "psd": 0.0,
            "rlt": 0.0,
        }
        # Root-cut-pool inheritance counters (THRU-4, ``DISCOPT_CUT_INHERIT``).
        # Pure instrumentation — never affects control flow or the emitted cuts:
        #   * inherited_nodes / inherited_rows: node solves that appended the
        #     root pool (and how many rows in total), across the cold AND fast
        #     paths;
        #   * skipped_separations: node solves where the square/PSD point
        #     separators were skipped in favour of the inherited pool, on the
        #     cold path AND on the incremental fast path (which returns before
        #     the separation chain runs at all);
        #   * dropped_nodes: cold node solves where the pool-augmented system
        #     produced no certified verdict and the pool rows were stripped for
        #     a no-pool retry (C-42 — the pool is an accelerator, never a
        #     dependency).
        #   * lazy_reseparations: skip-eligible node solves where the lazy
        #     trigger (bound stall vs the parent, or the stride safety net)
        #     re-enabled the square/PSD separation pass (C-42 Part 2).
        self._pool_stats: dict[str, int] = {
            "inherited_nodes": 0,
            "inherited_rows": 0,
            # C-44: pool rows dropped at a node because a lifted term they
            # reference is absent/remapped there (column-identity skip — sound).
            "inherited_rows_skipped": 0,
            "skipped_separations": 0,
            "dropped_nodes": 0,
            "lazy_reseparations": 0,
            # #1941: fast-path nodes that carried a wider pool via a
            # ``PoolColumnExtension`` (``DISCOPT_INCREMENTAL_POOL_EXTEND``).
            "extended_nodes": 0,
        }
        # Extension per pool, keyed by the pool's identity tuple (#1941).
        self._pool_ext_cache: dict = {}
        # #1039: observability for the #671 failure-triggered row filter. The
        # filter is *failure*-triggered, so on an already-solving instance it
        # never fires and the node is byte-identical with the flag ON or OFF.
        # That claim used to be tested only indirectly, by comparing two whole
        # solves under a wall-clock ``time_limit`` -- a proxy that a truncated
        # search defeats (``beuster`` returned BOTH {9 nodes, bound 8362.52} and
        # {5 nodes, bound 6395.35} within a single arm). Counting invocations
        # tests the claim directly and is immune to where the clock happens to
        # cut the tree.
        #   * invocations: node solves where the filter branch opened (the LP
        #     produced no certified verdict and the flag was on).
        #   * rows_dropped: rows the filter actually removed across those.
        self._row_filter_stats: dict[str, int] = {"invocations": 0, "rows_dropped": 0}
        # #1990 (``DISCOPT_RLT_STRIP_RETRY``): node solves whose level-1-RLT LP gave
        # no certified verdict, and how many of those the RLT-free re-solve certified.
        self._rlt_strip_stats: dict[str, int] = {"retries": 0, "certified": 0}
        # True only inside that re-solve, so it takes the cold path and cannot recurse.
        self._rlt_strip_active = False
        # Skip-eligible node-solve counter for the lazy-trigger stride net
        # (see the module-level ``_LAZY_RESEP_STRIDE`` rationale).
        self._lazy_skip_ctr: int = 0
        # Measured cold-build cost EMA (#966, ``DISCOPT_NODE_ROUND_BUDGET``): the
        # wall of this relaxer's ``build_milp_relaxation`` calls, exponentially
        # averaged (alpha 0.5) so the node loop's round-admission check can tell
        # a round whose grant covers a full round from one that must yield.
        # ``None`` until the first cold build; the incremental fast path does not
        # update it (its per-node cost is negligible by construction).
        # Pure measurement — read via :meth:`expected_build_cost`.
        self._build_wall_ema: Optional[float] = None
        # #1493: the first relaxation-build failure of this relaxer is reported at
        # WARNING (later ones stay at DEBUG -- this is a per-node hot path).
        self._build_failure_reported = False
        # Count of rounds run in yield mode (#966). Read by the node loops for
        # ``solver_stats`` and by the tests to prove the mechanism fired
        # (CLAUDE.md §6: a gate that never fires must not read as a pass).
        self.yield_rounds: int = 0
        # #1924: cold builds discarded at the caller's ``abort_deadline``
        # (``status="aborted"``, no bound). Diagnostic only.
        self.aborted_builds: int = 0
        # Spatial-BB uses standard McCormick globally — no partitioning here.
        self._disc = DiscretizationState(partitions={})
        self._n_orig = sum(v.size for v in model._variables)
        # Rows of the MODEL that arrive after the build (#1954: lazy constraints),
        # as upper-form ``A x <= b`` over the original columns. Set by the solver
        # through :meth:`set_model_rows`; every node build (cold and incremental)
        # appends them. Unlike ``inherited_cuts`` they are constraints, not an
        # accelerator, so the C-42 strip-and-retry never removes them.
        self._model_rows: Optional[tuple[np.ndarray, np.ndarray]] = None
        # Integer-ratio partition bound (issue #309, flag-gated default-OFF):
        # attached by the solver when the pre-reform model carries a
        # ratio-of-integer-products structure; ``solve_at_node`` then max-combines
        # the partitioner's sound node bound with the LP bound.
        self._integer_ratio_partitioner = None
        # Disjunctive configuration floor (#732 Stage 2, flag-gated default-OFF):
        # stashed on the model by the solver's root disjunctive-config pass. A
        # valid lower bound over the ROOT box is valid over every node's sub-box,
        # so ``solve_at_node`` max-combines it into every optimal node bound —
        # the same plumbing precedent as the integer-ratio partitioner.
        _dcf = getattr(model, "_disjunctive_config_floor", None)
        self._disjunctive_floor: Optional[float] = (
            float(_dcf) if _dcf is not None and np.isfinite(_dcf) else None
        )
        # Pre-compute which original columns are integer/binary so that
        # integrality is preserved (only aux columns get relaxed).
        flags: list[int] = []
        for v in model._variables:
            flag = 1 if v.var_type in (VarType.BINARY, VarType.INTEGER) else 0
            flags.extend([flag] * v.size)
        self._orig_integrality = np.asarray(flags, dtype=np.int32)
        # A scaled affine power ``(c*x)**n`` (n>=3) is lifted by the build path but
        # is not catalogued in :class:`NonlinearTerms`; record its presence so the
        # rigorous LP relaxer engages on a model whose *only* nonlinearity is such a
        # power (issue #175) instead of falling back to an unsound nonconvex bound.
        self._has_affine_power = bool(_collect_affine_powers(model, set()))
        # Level-1 RLT (issue #175): multiply the model's linear constraints by
        # variable bound factors and lift the products, tightening the root bound
        # for high-degree-product instances (nvs20: 87.35 -> 91.74). It ~doubles
        # the relaxation size, so it is a root-bound tightener rather than a
        # per-node B&B default. Enabled via the first-class ``rlt_level1=True``
        # constructor argument (threaded from ``Model.solve(rlt=...)``), with the
        # legacy ``DISCOPT_RLT=1`` environment variable kept as a force-on
        # override for benchmarking. Applicable when the model has any constraint
        # to multiply by a bound factor — a *linear* constraint (Phase-1 RLT) OR a
        # *quadratic* one (Phase-2 quadratic-constraint RLT, issue #15). The old
        # gate required a linear constraint, which silently excluded pure-quadratic
        # models (e.g. the indefinite integer QPs nvs17/nvs24, whose constraints
        # are all quadratic) from RLT entirely — exactly the dense-QP instances
        # whose McCormick bound is hopelessly loose without it.
        # ``_any_linear_constraint_form`` short-circuits and stays sparse: the old
        # ``bool(_linear_constraint_forms(...))`` linearized every row into a dense
        # ``n_orig`` vector and kept them all just to test emptiness — O(rows * vars)
        # in the relaxer constructor, on the pre-B&B root path (issue #875).
        self._rlt_applicable = (rlt_level1 or _tuning().rlt) and (
            _any_linear_constraint_form(model, self._n_orig)
            or bool(_quadratic_constraint_forms(model, self._n_orig))
        )
        # Lever 1 (issue #194): solve each spatial-B&B node's relaxation as a pure
        # LP for the dual bound, rather than as a nested integer MILP B&B. The LP
        # relaxation of the lifted McCormick MILP is still a valid (if looser)
        # lower bound, is ~5-10x cheaper than re-running an integer branch-and-bound
        # at every node, and returns a *fractional* solution the OUTER spatial/
        # integer tree can branch on (the old MILP node solve returned integer
        # values, which dead-ended the spatial path). Integrality is enforced by
        # the outer tree, not redundantly at every node. Set
        # ``DISCOPT_NODE_BOUND_MODE=milp`` to restore the legacy nested-MILP node
        # bound (for A/B comparison).
        self._lp_node_bound = _tuning().node_bound_mode == "lp"
        # Per-node lifted-LP FBBT (issue #184) was a default-OFF, bound-changing
        # opt-in (``DISCOPT_LIFTED_FBBT``); it graduated-gated net-negative (#685)
        # and was DEPRECATED/removed in #581 — the default B&B path never entered it.
        # Original columns that participate in a nonlinear (product/power) term.
        # A McCormick/RLT envelope for such a term is only valid when its
        # variables have FINITE bounds: over an unbounded box the lifted aux is
        # effectively free, so the relaxation has no valid finite lower bound for
        # that term and is genuinely unbounded. The fast Rust simplex nonetheless
        # fabricates a finite "optimal" there (himmel16: simplex says 0.0 / RLT
        # cuts -0.6749 where HiGHS correctly says "unbounded"), which would be
        # trusted as a too-high lower bound and certify a suboptimal incumbent.
        # We record these columns to gate a HiGHS unboundedness cross-check in
        # ``solve_at_node`` whenever any of them is still unbounded at a node.
        nl_cols: set[int] = set()
        t = self._terms
        for i, j in t.bilinear:
            nl_cols.update((int(i), int(j)))
        for i, j, k in t.trilinear:
            nl_cols.update((int(i), int(j), int(k)))
        for term in t.multilinear:
            nl_cols.update(int(c) for c in term)
        for base, _power in t.monomial:
            nl_cols.add(int(base))
        for base, _exp in t.fractional_power:
            nl_cols.add(int(base))
        self._nonlinear_cols = nl_cols

        # Incremental McCormick fast path (Phase B throughput). The default
        # ``solve_at_node`` cold-rebuilds the relaxation (``build_milp_relaxation``)
        # and re-equilibrates it every node — together ~half the spatial-B&B wall
        # clock. ``IncrementalMcCormickLP`` builds the LP *structure* once and per
        # node patches only the box-dependent product rows in closed form (numpy),
        # then warm-starts the Rust simplex (no equilibration). Its patched matrix
        # is validated row-for-row against the cold build at construction
        # (``IncrementalMcCormickLP._validate``), so the LP bound is sound; the fast
        # path is a strict valid relaxation and ``solve_at_node`` falls back to the
        # cold build for any node out of scope (near-unbounded box, unsupported
        # term, build/solve failure). Disable with ``DISCOPT_INCREMENTAL_MC=0``.
        self._inc = None
        self._inc_warm_basis = None
        self._inc_basis_nrows = -1
        # Singular-tangent separation accounting (#1119). One relaxer serves every
        # node, so these persist across the tree and are what a hit-rate gate would
        # read. ``_st_recent`` is a bounded FIFO of per-row binding outcomes at the
        # LP optimum the row was added to; the aggregate counters are the panel's
        # report. Kept unconditionally rather than behind a debug flag: the cost is
        # one dot product per emitted batch, against a batch that has already been
        # vstacked into the constraint matrix and re-solved.
        self._st_recent: collections.deque[bool] = collections.deque(maxlen=_ST_WINDOW)
        self._st_rows = 0
        self._st_binding = 0
        self._st_rounds = 0
        self._st_nodes = 0
        self._st_obj_gain = 0.0
        self._st_calls = 0
        self._st_specs = 0
        # ``build_incremental=False`` skips this (the structure build + its
        # row-for-row validation cold-build the relaxation a handful of times) for
        # callers that only want the relaxer's model/terms/disc and never invoke
        # ``solve_at_node`` (e.g. structural OBBT), avoiding wasted cold builds.
        if build_incremental and os.environ.get("DISCOPT_INCREMENTAL_MC", "1") != "0":
            # #1520: no except. ``IncrementalMcCormickLP`` declines by ``ok=False`` (its
            # constructor absorbs its documented decline types itself), so a raise here is a
            # defect.
            from discopt._relax.incremental_mccormick import IncrementalMcCormickLP

            # Scope gate (cert:T1.3): gate ONLY on the constructor's row-for-row
            # self-validation (`ok`), for ANY model — any variable mix, any
            # objective sense. The prior `_is_in_scope` (pure-integer, minimize)
            # was a conservative rollout limit inherited from the opt-in
            # lp_spatial engine (#355), not a soundness boundary: the fast path
            # solves the *McCormick LP relaxation* (a valid lower bound for
            # continuous, mixed, and integer models alike), and `_validate`
            # proves the patched rows reproduce the cold `build_milp_relaxation`
            # exactly; any uncovered term (univariate/NN-embedding smooth
            # activations, RLT-lifted rows, …) makes `_validate` fail → `ok=False`
            # → the trusted cold build runs unchanged.
            #
            # A first attempt at this widening collapsed the spatial bound
            # (``dispatch`` 3 → 9843 nodes) because the fast path returns before
            # the per-node separation chain and no root cut pool was built off
            # the PSD path. That is fixed by the *general* root-cut-pool capture
            # in solver.py (built whenever ``_inc`` is set) which the fast path
            # inherits; and by skipping the fast path during pool capture
            # (``out_cuts``) so the pool actually separates. Bound-changing
            # behaviour is verified by the differential-neutrality check.
            # No ``box=`` here, deliberately: this relaxer is constructed before
            # it knows which box the caller will branch in, so the structure
            # anchors its probe/validation boxes to the model's own bounds
            # (#861's default). ``lp_spatial_bb`` DOES have a post-OBBT root box
            # and passes it. Handing this call site a guessed box would be worse
            # than the default — the boxes must be reachable, and only the caller
            # knows what it tightened.
            _inc = IncrementalMcCormickLP(model, self._terms, deadline=self._solve_deadline)
            if _inc.ok:
                self._inc = _inc

        # Composite convex/concave OA lift detection is LAZY (see
        # ``_model_has_composite_lift``): computed at most once, and only the first
        # time a ``solve_at_node(separate=True)`` on the fast path with no inherited
        # pool actually needs it. Most relaxers (structural OBBT, pooled spatial
        # nodes, non-separating solves) never trigger it, so the extra cold build it
        # costs stays off their hot path.
        self._has_composite_lift_cache: Optional[bool] = None
        # Binary-variable columns (moment diagonal X_ii = x_i) for the PSD moment
        # separator; computed once, only when the opt-in PSD path first fires.
        self._binary_cols_cache: Optional[frozenset] = None

    def _pool_extension(self, inc, a_rows, root_idents):
        """The :class:`PoolColumnExtension` for this pool (built once), or ``None``."""
        key = (id(root_idents), a_rows.shape)
        hit = self._pool_ext_cache.get(key)
        if hit is None or hit[0] is not root_idents:
            from discopt._relax.incremental_mccormick import PoolColumnExtension

            hit = (root_idents, PoolColumnExtension.build(inc, a_rows, root_idents))
            self._pool_ext_cache[key] = hit
        return hit[1]

    @staticmethod
    def _extension_box_ok(ext, lb, ub) -> bool:
        """The extension's envelopes need finite, conditioned bounds on their
        factors; otherwise the node keeps the cold build (as the fast path does for
        its own nonlinear columns)."""
        for term in ext.terms:
            for i in term[1:3] if term[0] == "bilinear" else term[1:2]:
                if not (abs(lb[i]) < _RELAX_NUMERIC_CAP and abs(ub[i]) < _RELAX_NUMERIC_CAP):
                    return False
        return True

    def _model_has_composite_lift(self, abort_deadline: Optional[float] = None) -> bool:
        """Whether the model carries a composite convex/concave OA lift whose
        Kelley tightening the incremental fast path would drop. Computed once and
        cached; only ever called from the fast-path bound-neutrality guard, so its
        one probe build stays off every other relaxer's hot path.

        ``abort_deadline`` (absolute ``perf_counter`` time) bounds the probe build
        (#2394: it is a full relaxation build and ran with no deadline). The caller
        passes the solve-level deadline, not a node's, so a probe that would finish
        is never cut short and retried node after node. A probe that does not
        finish answers ``True``, uncached: the guard then declines the fast path's
        result in favour of the cold build, which is the full-strength relaxation,
        so no bound is weakened."""
        if self._has_composite_lift_cache is None:
            # #1520: no except around the build. ``build_uniform_relaxation`` is the same
            # builder every node uses; a raise other than the abort is a defect, not
            # "no composite lift".
            from discopt._relax.model_utils import flat_variable_bounds
            from discopt._relax.uniform_relax import (
                RelaxationBuildAborted,
                build_uniform_relaxation,
            )

            _flb, _fub = flat_variable_bounds(self._model)
            try:
                _probe = build_uniform_relaxation(
                    self._model, box=(_flb, _fub), abort_deadline=abort_deadline
                )
            except RelaxationBuildAborted:
                return True
            self._has_composite_lift_cache = bool(_probe.composite_multivar_specs)
        return self._has_composite_lift_cache

    @property
    def nonlinear_columns(self) -> frozenset[int]:
        """Original-variable flat columns in any nonlinear term (product,
        monomial, fractional power). Used by the spatial B&B driver to flag
        integer variables eligible for spatial domain-partition branching when no
        continuous variable remains to bisect (issue #194)."""
        return frozenset(self._nonlinear_cols)

    @property
    def has_bilinear(self) -> bool:
        """True if the model has any bilinear / trilinear / multilinear product."""
        return bool(self._terms.bilinear or self._terms.trilinear or self._terms.multilinear)

    @property
    def has_relaxable_nonlinearity(self) -> bool:
        """True if the model has any nonlinear term the LP relaxer can bound.

        :func:`build_milp_relaxation` emits valid outer-approximation cuts not
        only for products (bilinear/trilinear/multilinear) but also for
        ``monomial`` (x^n, n≥2) and ``fractional_power`` (x^p) terms. Gating the
        spatial LP relaxer on :attr:`has_bilinear` alone routes purely
        univariate-power nonconvex models to the McCormick "nlp" bound, which is
        not a valid dual bound for nonconvex models (issue #120). The LP
        relaxation is a rigorous polyhedral outer approximation for every term
        type here, so engaging it on these models yields a valid lower bound
        (and any per-node term it cannot relax safely errors out to "no bound"
        rather than an unsound one).
        """
        t = self._terms
        return bool(
            t.bilinear
            or t.trilinear
            or t.multilinear
            or t.monomial
            or t.fractional_power
            or t.general_nl
            or self._has_affine_power
        )

    def _try_incremental_node(
        self,
        node_lb: np.ndarray,
        node_ub: np.ndarray,
        inherited_cuts: Optional[tuple],
        *,
        want_marginals: bool = False,
        deadline: Optional[float] = None,
    ) -> Optional["MccormickLPResult"]:
        """Incremental McCormick node solve: patch the cached structure + warm-start,
        instead of a cold ``build_milp_relaxation`` + equilibration. Returns a
        :class:`MccormickLPResult` on success or ``None`` to fall back to the cold
        build. Sound: the patched matrix is validated equal to the cold build at
        construction, so the pure-LP value is a valid lower bound (integrality is
        branched by the outer tree); the inherited root cut pool is appended only
        when its column layout matches exactly (a mismatch is skipped — sound).

        When ``want_marginals`` is set, the returned result additionally carries the
        node LP's row duals, safe bound, and the ORIGINAL-column reduced costs
        (cert:T2.4a). Those are computed from the same solve — no extra LP — and
        never change ``lower_bound``/``x``.

        ``deadline`` (absolute ``perf_counter`` time, ``None`` = unbounded) bounds the
        LPs this path issues. Issue #1009: this path used to receive no budget at all
        — ``_solve_at_node_impl`` anchors its deadline *after* the fast path has
        already returned — on the assumption, written at the fast-path call site, that
        "the incremental fast path is already cheap". That holds until the patched LP
        is large: one warm solve at m=3937 ran 416 s against a caller's 20 s budget
        with nothing able to interrupt it. A spent budget yields no certified verdict,
        so this method returns ``None`` and the node falls back to the cold build —
        the same decline as any other inconclusive LP, never a fathom."""
        inc = self._inc
        if inc is None:
            return None

        # Per-LP slice of the caller's remaining budget. Gated on the SAME flag that
        # already promises this exact guarantee elsewhere — ``DISCOPT_LP_WARM_DEADLINE``
        # (#928), whose docstring is "honour the caller's ``time_limit`` on the warm
        # pure-LP node path" and which is default-ON. This path was simply never
        # covered by it; with ``=0`` the historical unbounded behaviour is unchanged.
        _budget_on = _lp_warm_deadline_enabled()

        def _lp_budget() -> Optional[float]:
            if deadline is None or not _budget_on:
                return None
            return max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)

        lb = np.asarray(node_lb, dtype=np.float64).ravel()
        ub = np.asarray(node_ub, dtype=np.float64).ravel()
        if lb.size != inc.n or ub.size != inc.n:
            return None
        # No valid finite McCormick envelope over a near-unbounded box on a
        # nonlinear column: route to the cold path (clamp + HiGHS unboundedness
        # cross-check). Mirrors the cold-path conditioning guard.
        if self._nonlinear_cols:
            idx = np.fromiter(self._nonlinear_cols, dtype=int)
            if np.any(np.abs(lb[idx]) >= _RELAX_NUMERIC_CAP) or np.any(
                np.abs(ub[idx]) >= _RELAX_NUMERIC_CAP
            ):
                return None
        # #1520: no except. Pool remapping, ``assemble`` and ``solve_assembled_full`` all decline
        # by return value (``None`` / a non-optimal status -> cold fallback); a raise is a defect.
        cut_rows = None
        ext = None  # #1941: a PoolColumnExtension when the pool is wider than ``inc``
        if inherited_cuts is not None:
            a_rows = inherited_cuts[0]
            b_rows = inherited_cuts[1]
            root_idents = inherited_cuts[2] if len(inherited_cuts) > 2 else None
            if a_rows is not None and _sparse_rows(a_rows) > 0:
                a_rows = _as_csr(a_rows).toarray()
                b_rows = np.asarray(b_rows, dtype=np.float64).ravel()
                node_idents = getattr(inc, "col_identities", None)
                # A pool captured over a WIDER column layout than this incremental
                # structure carries (``a_rows.shape[1] != inc.ncol``) cannot be
                # applied here — decline the incremental path (fall to the cold
                # build, which re-lifts to the pool's own layout and can inherit
                # it there). This preserves the pre-C-44 routing (the count check
                # gated inheritance to the cold path on such models, e.g.
                # dispatch: pool 23 cols vs incremental 10 cols) while C-44 makes
                # the equal-count case IDENTITY-safe below.
                _count_ok = (
                    a_rows.ndim == 2
                    and a_rows.shape[1] == inc.ncol
                    and len(b_rows) == a_rows.shape[0]
                )
                # #1941 item 4A: a WIDER pool whose extra columns are all products /
                # even powers of original columns is carried by appending those
                # columns with their per-node envelopes (``PoolColumnExtension``),
                # instead of cold-building the node.
                if (
                    not _count_ok
                    and _incremental_pool_extend_enabled()
                    and root_idents is not None
                    and a_rows.ndim == 2
                    and len(b_rows) == a_rows.shape[0]
                    and a_rows.shape[1] == len(root_idents)
                ):
                    ext = self._pool_extension(inc, a_rows, root_idents)
                    if ext is None or not self._extension_box_ok(ext, lb, ub):
                        return None
                    A_rm, b_rm, n_kept, n_skip = _remap_pool_rows(
                        a_rows, b_rows, root_idents, inc.col_identities + ext.idents, ext.ncol
                    )
                    if n_skip or A_rm is None:
                        # Every used column is covered, so nothing may be dropped; a
                        # skip means the layouts disagree -- keep the cold build.
                        return None
                    cut_rows = list(zip(A_rm, b_rm))
                    self._pool_stats["inherited_nodes"] += 1
                    self._pool_stats["inherited_rows"] += n_kept
                    self._pool_stats["extended_nodes"] += 1
                elif not _count_ok:
                    return None
                # C-44: at the SAME column count, remap the root pool from its
                # ROOT column identities onto this structure's layout by matching
                # identity — the old count-only gate appended a row by position
                # even when a re-lift remapped which lifted variable each position
                # means (same count, different semantics → the C-43 false-fathom).
                # A row referencing a lifted term this layout does not carry at
                # that count is skipped (sound — fewer cuts only loosen).
                if ext is not None:
                    pass
                elif root_idents is not None and node_idents is not None:
                    A_rm, b_rm, n_kept, n_skip = _remap_pool_rows(
                        a_rows, b_rows, root_idents, node_idents, inc.ncol
                    )
                    self._pool_stats["inherited_rows_skipped"] += n_skip
                    if A_rm is not None and n_kept > 0:
                        cut_rows = list(zip(A_rm, b_rm))
                        self._pool_stats["inherited_nodes"] += 1
                        self._pool_stats["inherited_rows"] += n_kept
                elif root_idents is None or node_idents is None:
                    # Untagged pool or unavailable node identities (defensive
                    # fallback): legacy count-gated positional append (we already
                    # passed the equal-count precondition). Should not occur once
                    # every capture tags idents and the structure builds them.
                    cut_rows = list(zip(a_rows, b_rows))
                    self._pool_stats["inherited_nodes"] += 1
                    self._pool_stats["inherited_rows"] += len(cut_rows)
        _mrows = self._padded_model_rows(inc.ncol if ext is None else ext.ncol)
        if _mrows is not None:
            # #1954: the model's lazy rows, ahead of the pool rows.
            cut_rows = list(zip(_mrows[0], _mrows[1])) + (cut_rows or [])
        if ext is None:
            A, b, bounds = inc.assemble(lb, ub, cut_rows=cut_rows)
        else:
            import scipy.sparse as sp

            A, b, bounds = inc.assemble(lb, ub)
            A, b, bounds = ext.extend(A, b, bounds, lb, ub)
            if cut_rows:
                A = sp.vstack([A, sp.csr_matrix(np.array([r for r, _ in cut_rows]))], format="csr")
                b = np.concatenate([b, [float(r) for _, r in cut_rows]])
        nrows = int(A.shape[0])
        # Densification guard (Issue #20), same cap as the cold path below.
        # T1.3 widened the fast path to any model, so a large multilinear lift
        # can now reach it; decline an oversize node here too rather than force
        # a multi-GB dense solve. Sound: no bound is returned, so the caller
        # keeps the rigorous alphaBB/interval underestimator (identical to the
        # cold-path decline). Falling back to the cold build would only hit the
        # same guard, so return the oversize verdict directly. Under the opt-in
        # ``sparse_large_lp`` flag the check is nnz-based (the path is sparse; see
        # ``_lp_lift_too_large``), so a large sparse lift is solved, not declined.
        import scipy.sparse as sp

        _nnz = int(A.nnz) if sp.issparse(A) else int(np.count_nonzero(A))
        if _lp_lift_too_large(inc.ncol, nrows, _nnz):
            return MccormickLPResult(status="skipped_oversize")
        in_basis = (
            self._inc_warm_basis
            if (self._inc_warm_basis is not None and self._inc_basis_nrows == nrows)
            else None
        )
        _solved = inc.solve_assembled_full(
            A,
            b,
            bounds,
            in_basis=in_basis,
            return_cert=want_marginals,
            time_limit=_lp_budget(),
        )
        if want_marginals:
            status, bound, x_full, basis, farkas_certified, cert = _solved
        else:
            status, bound, x_full, basis, farkas_certified = _solved
            cert = None

        if status == "optimal" and bound is not None and np.isfinite(bound):
            self._inc_warm_basis = basis
            self._inc_basis_nrows = nrows
            x_orig = np.asarray(x_full, dtype=np.float64)[: self._n_orig]
            res = MccormickLPResult(status="optimal", lower_bound=float(bound), x=x_orig)
            if want_marginals and cert is not None and cert.dual is not None:
                # Original-column reduced costs d_j = c_j - (A^T y)_j from THIS solve
                # (no extra LP). ``A`` is the constraint matrix (m x ncol) and ``y``
                # the row duals of the std-form ``[A | I] z = b`` system, so it has
                # one entry per row of ``A``. Only the first ``n_orig`` structural
                # columns are needed by DBBT / RC-fixing (aux columns are branched
                # by the tree, never reduced here).
                # #1520: no except. The shape check is the decline; the rest is sparse arithmetic
                # with no failure mode.
                y = np.asarray(cert.dual, dtype=np.float64)
                n0 = self._n_orig
                # ``A`` is the assembled node matrix — SPARSE CSR since the
                # incremental structure went sparse (T11). Compute the structural
                # reduced costs ``d_j = c_j - (Aᵀy)_j`` with a sparse matvec on the
                # first ``n0`` columns; never densify ``A`` (would reintroduce the
                # O(rows*cols) blow-up on a large lift).
                A_sp = A if sp.issparse(A) else sp.csr_matrix(np.asarray(A, dtype=np.float64))
                if A_sp.shape[0] == y.shape[0] and A_sp.shape[1] >= n0:
                    c_full = np.asarray(inc.c, dtype=np.float64)
                    Ay = np.asarray(A_sp[:, :n0].T @ y, dtype=np.float64).ravel()
                    rc = c_full[:n0] - Ay
                    res.reduced_costs = rc
                    # #1397: the two terms this difference is taken of, summed in
                    # absolute value -- the only scale that says how much of a
                    # small ``d_j`` could be round-off. ``|A|^T|y|`` (not
                    # ``|A^T y|``) because the dot product's own cancellation is
                    # part of the error, and the same sparse structure makes it
                    # one extra matvec.
                    res.rc_absum = (
                        np.abs(c_full[:n0])
                        + np.asarray(abs(A_sp[:, :n0]).T @ np.abs(y), dtype=np.float64).ravel()
                    )
                    res.dual = y
                    res.col_status = cert.col_status
                    res.safe_bound = (
                        float(cert.safe_bound) if cert.safe_bound is not None else float(bound)
                    )
            return res

        if status == "infeasible":
            # An empty McCormick polytope over a FINITE box is a rigorous
            # infeasibility proof for this node's subtree (the relaxation is a valid
            # outer approximation), so the node is fathomed WITHOUT a cold rebuild.
            # A *verified Farkas dual ray* (issue #356) makes that verdict rigorous
            # with no second solve at all: the ray is an independent certificate
            # that the lifted LP's feasible set is empty, so when it checks out we
            # fathom directly — closing the #355-review gap where the incremental
            # infeasible-trust path dropped the cold path's independent cross-check.
            if farkas_certified:
                return MccormickLPResult(status="infeasible")
            # No verified Farkas ray. When the solve was WARM-STARTED, the verdict is
            # untrustworthy: the in-house dual simplex can converge from a stale
            # cross-node basis to a *false* ``infeasible`` on a feasible LP whose ray
            # does not certify emptiness (C-38: kall_circles_c8a — the warm basis of
            # one node's box, reused on a sibling's, drove a spurious infeasible that
            # fathomed the sub-box holding the true optimum, both prematurely
            # terminating the search AND certifying a false-optimal dual bound). A
            # cold solve of the IDENTICAL assembled system (``in_basis=None``) is
            # authoritative — the warm-start artifact vanishes — so re-solve cold once
            # before concluding. A genuine emptiness re-emerges as a Farkas-certified
            # infeasible (fathom); a false one re-solves to ``optimal`` (keep the node
            # with its valid bound). This restores both soundness and completeness.
            if in_basis is not None:
                # #1520: no except. ``solve_assembled_full`` declines by returning a non-optimal
                # status.
                (
                    c_status,
                    c_bound,
                    c_x,
                    _c_basis,
                    c_farkas,
                ) = inc.solve_assembled_full(A, b, bounds, in_basis=None, time_limit=_lp_budget())
                if c_status == "optimal" and c_bound is not None and np.isfinite(c_bound):
                    x_orig = np.asarray(c_x, dtype=np.float64)[: self._n_orig]
                    return MccormickLPResult(status="optimal", lower_bound=float(c_bound), x=x_orig)
                if c_status == "infeasible" and c_farkas:
                    return MccormickLPResult(status="infeasible")
                # Cold solve inconclusive (uncertified infeasible / numerical): fall
                # through to the equilibration re-verify below.
            # The ray did not verify (an ill-conditioned candidate): fall back to
            # the equilibration re-verify, which fathoms ONLY on a verified Farkas
            # ray and otherwise defers to the cold rebuild (never trusts an
            # uncertified infeasible — see :meth:`_reverify_incremental_infeasible`).
            return self._reverify_incremental_infeasible(inc, A, b, bounds, time_limit=_lp_budget())

        # time_limit / unbounded / numerical error: no certified verdict — fall back
        # to the trusted cold build.
        return None

    def _reverify_incremental_infeasible(
        self,
        inc,
        A: np.ndarray,
        b: np.ndarray,
        bounds: np.ndarray,
        *,
        time_limit: Optional[float] = None,
    ) -> Optional["MccormickLPResult"]:
        """Confirm an incremental ``infeasible`` verdict soundly, without a cold
        rebuild, when the simplex's Farkas ray did not already certify it. A node
        fathom on ``infeasible`` is rigorous ONLY when a *verified Farkas dual ray*
        proves the lifted polytope empty; the raw simplex verdict is not itself a
        proof. So this re-solves once with exact geometric-mean equilibration (a
        feasible-set-preserving rescale) and accepts ``infeasible`` **only** when
        that solve returns a verified Farkas ray. If the equilibrated solve recovers
        a feasible point, that was a false infeasible (return it as ``optimal``).
        Any other outcome — infeasible with no Farkas ray, or a solver failure —
        yields ``None`` (cold fallback), NOT a fathom.

        C-38 rationale: the in-house simplex returns *numerical false* ``infeasible``
        on ill-conditioned lifted McCormick LPs that HiGHS proves feasible, and it
        does so with no Farkas ray both cold AND after equilibration (coefficient
        spread as low as ~1e2 — well under any conditioning heuristic). The old
        ``if not ill: return infeasible`` and ``if status=="infeasible": return
        infeasible`` both trusted such an uncertified verdict and fathomed the
        sub-box containing the true optimum, certifying a false-optimal dual bound
        (kall_circles_c8a: 3.6142 > true opt 2.5409). A conditioning heuristic is not
        a soundness proof — only a Farkas ray is — so an uncertified infeasible must
        never fathom.

        Returns ``MccormickLPResult(status="infeasible")`` (Farkas-certified) to
        fathom, an ``"optimal"`` result if equilibration recovers a feasible point,
        or ``None`` (cold fallback) otherwise."""
        import scipy.sparse as sp

        from discopt._relax.milp_relaxation import equilibrate_relaxation_lp

        # #1520: no except. ``csr_matrix`` of the assembled node matrix has no failure mode.
        a_csr = sp.csr_matrix(A)

        # #1520: no except. ``equilibrate_relaxation_lp`` is an exact numpy rescale and
        # ``solve_assembled_full`` declines by status (``"other"`` -> ``None`` below).
        bl = [(float(bounds[i, 0]), float(bounds[i, 1])) for i in range(bounds.shape[0])]
        # #2660: ``A`` may be wider than ``inc.c`` when a ``PoolColumnExtension``
        # appended columns; they carry no objective cost, exactly as in
        # ``solve_assembled_full``. Without the pad the equilibration crashed.
        c_full = np.asarray(inc.c, dtype=np.float64)
        if a_csr.shape[1] > c_full.size:
            c_full = np.concatenate([c_full, np.zeros(a_csr.shape[1] - c_full.size)])
        c2, a2, b2, bd2, col_scale = equilibrate_relaxation_lp(c_full, a_csr, b, bl, None)
        status, bound, x_s, _, farkas = inc.solve_assembled_full(
            a2,
            b2,
            np.asarray(bd2, dtype=np.float64),
            in_basis=None,
            c_override=c2,
            time_limit=time_limit,
        )
        if status == "infeasible":
            # Fathom ONLY on a verified Farkas ray; an uncertified infeasible is not a
            # rigorous emptiness proof and must not prune (C-38). Cold fallback lets
            # the driver keep the node open on its inherited (valid) parent bound.
            if farkas:
                return MccormickLPResult(status="infeasible")
            logger.debug(
                "incremental McCormick infeasible not Farkas-certified after "
                "equilibration; declining fathom (cold fallback) to avoid a "
                "false-infeasible prune"
            )
            return None
        if status == "optimal" and bound is not None and np.isfinite(bound):
            # False infeasible recovered: map the scaled point back (x = D·x'). The
            # equilibrated basis has different scaling, so don't carry it as a warm
            # start (the ``nrows`` guard would reject it anyway).
            x_orig = (np.asarray(x_s, dtype=np.float64) * col_scale)[: self._n_orig]
            # #2660: ``c_override`` makes ``solve_assembled_full`` drop the objective
            # offset, so add it back here. Equilibration leaves the optimal value
            # unchanged, so ``bound + obj_offset`` is the relaxation's ``c·x +
            # obj_offset`` that every other path returns. Without it a negative
            # offset yielded a lower bound above the LP optimum (unsound).
            return MccormickLPResult(
                status="optimal", lower_bound=float(bound) + float(inc.obj_offset), x=x_orig
            )
        return None

    def expected_build_cost(self) -> Optional[float]:
        """EMA of this relaxer's cold-build wall (#966), ``None`` before any build.

        The node loop's round-admission check reads this (under
        ``DISCOPT_NODE_ROUND_BUDGET``) to decide whether a round's remaining
        grant can cover a FULL round; a round whose grant falls short is run in
        yield mode (``yield_round``) rather than skipped.
        """
        return self._build_wall_ema

    #: Set for the duration of a ``solve_at_node(..., rigorous_only=True)`` call.
    _rigorous_only = False

    def set_model_rows(self, A: Optional[np.ndarray], b: Optional[np.ndarray]) -> None:
        """Install model rows ``A x <= b`` over the original columns (#1954).

        A lazy constraint returned by a callback is a row of the model, valid at
        every feasible point. Before this the node McCormick LP never saw one: the
        rows reached only the node NLP (through ``_AugmentedEvaluator``), the LP
        kept returning the point the row cuts off, and a correct separator drove
        the node to the requeue cap. Original columns occupy positions
        ``0..n_orig-1`` of every lifted layout (:func:`column_identities`), so the
        rows are applied by zero-padding to the build's width.
        """
        if A is None or b is None or len(b) == 0:
            self._model_rows = None
            return
        A = np.atleast_2d(np.asarray(A, dtype=np.float64))
        b = np.asarray(b, dtype=np.float64).ravel()
        if A.shape != (b.shape[0], self._n_orig):
            raise ValueError(
                f"model rows must be (k, {self._n_orig}) with k rhs entries; "
                f"got A{A.shape}, b{b.shape}"
            )
        self._model_rows = (A, b)

    def _padded_model_rows(self, ncol: int) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """The installed model rows widened to ``ncol`` columns, or ``None``."""
        if self._model_rows is None:
            return None
        A, b = self._model_rows
        if ncol < self._n_orig:
            raise ValueError(f"layout width {ncol} < original column count {self._n_orig}")
        out = np.zeros((A.shape[0], ncol), dtype=np.float64)
        out[:, : self._n_orig] = A
        return out, b

    def solve_at_node(
        self,
        node_lb: np.ndarray,
        node_ub: np.ndarray,
        time_limit: Optional[float] = None,
        *,
        inherited_cuts: Optional[tuple] = None,
        separate: bool = True,
        out_cuts: Optional[list] = None,
        psd_max_rounds: int = 8,
        want_marginals: bool = False,
        skip_pool_separators: bool = False,
        build_deadline: Optional[float] = None,
        abort_deadline: Optional[float] = None,
        round_deadline: Optional[float] = None,
        solve_deadline: Optional[float] = None,
        yield_round: bool = False,
        rigorous_only: bool = False,
    ) -> MccormickLPResult:
        """Solve the McCormick LP relaxation restricted to the given bound box.

        ``rigorous_only=True`` asks for a bound only a certificate stands behind:
        the two trust arms of the node certificate (``trusted_backend`` and
        ``trusted_vertex``, see :data:`BOUND_PROVENANCE`) decline instead of
        accepting the LP optimum, and the tally records ``declined``. For a caller
        whose contract is a *rigorous* bound, such as the root-relaxation fallback.
        #1712's investigation measured that fallback publishing a ``trusted_vertex``
        value on ``bchoco08`` when the time limit ran out before root tightening, so
        the declared box still held free columns and no safe bound existed. The node
        loop keeps the default.

        Every other argument goes to :meth:`_solve_at_node_checked` unchanged.

        ``solve_deadline`` (#1989, absolute ``perf_counter`` time, default None) caps
        the node's internal solve/separation deadline and nothing else: the cold build
        is not clamped by it. ``time_limit`` is anchored AFTER the cold build (so a
        caller passing a fixed LP budget still gets it), which means a node-loop grant
        of "time left until the solve deadline" restarted on build exit and let the
        node's LPs run up to one build past the solve's own deadline. The spatial
        node loops pass their solve deadline here; every other caller is unchanged.
        """
        previous = self._rigorous_only
        self._rigorous_only = rigorous_only
        try:
            return self._solve_at_node_checked(
                node_lb,
                node_ub,
                time_limit,
                inherited_cuts=inherited_cuts,
                separate=separate,
                out_cuts=out_cuts,
                psd_max_rounds=psd_max_rounds,
                want_marginals=want_marginals,
                skip_pool_separators=skip_pool_separators,
                build_deadline=build_deadline,
                abort_deadline=abort_deadline,
                round_deadline=round_deadline,
                solve_deadline=solve_deadline,
                yield_round=yield_round,
            )
        finally:
            self._rigorous_only = previous

    def _resolve_tolerance_widened(
        self,
        res: "MccormickLPResult",
        node_lb: np.ndarray,
        node_ub: np.ndarray,
        time_limit: Optional[float],
        **kwargs,
    ) -> "MccormickLPResult":
        """Bound a node whose relaxation is empty only within tolerance (#2581).

        The node LP was exactly empty, but its Farkas ray did not prove it empty
        once the box is widened by the feasibility tolerance
        (``milp_simplex._farkas_widened_box``), so the node may hold points the
        solver itself accepts as feasible. Measured on MINLPLib ``maxmineig2``,
        which is infeasible in exact arithmetic (two of its rows sum to
        ``x199 <= 0`` while ``x199 >= x99 >= 1e-8``) and whose 0.3955 optimum is
        feasible to 1e-8: once root FBBT derives ``x199 >= 1.09e-8`` every node LP
        is exactly empty, so without this every node returned no bound at all.

        Re-solve over the box widened by ``tol * max(1, |bound|)`` for each ``tol``
        in ``_TOLERANCE_WIDEN_STEPS``.
        A widened box contains the node box, so its relaxation bound is a valid
        (weaker) bound for the node. Its duals and reduced costs describe the
        widened LP and are dropped; ``x`` is clipped into the node box. A robustly
        certified ``infeasible`` on the widened box stands (the node box is a
        subset). Anything else returns the original inconclusive result.
        """
        lo = np.asarray(node_lb, dtype=np.float64)
        hi = np.asarray(node_ub, dtype=np.float64)
        fin_lo = np.isfinite(lo)
        fin_hi = np.isfinite(hi)
        for tol in _TOLERANCE_WIDEN_STEPS:
            w_lo = lo.copy()
            w_hi = hi.copy()
            w_lo[fin_lo] -= tol * np.maximum(1.0, np.abs(lo[fin_lo]))
            w_hi[fin_hi] += tol * np.maximum(1.0, np.abs(hi[fin_hi]))
            wide = self._solve_at_node_impl(w_lo, w_hi, time_limit, inherited_cuts=None, **kwargs)
            if wide.status == "infeasible":
                # Robustly certified on a superset of the node box.
                TOLERANCE_WIDEN_OUTCOMES["infeasible"] += 1
                return MccormickLPResult(status="infeasible")
            if wide.status == "optimal" and wide.lower_bound is not None:
                TOLERANCE_WIDEN_OUTCOMES["bounded"] += 1
                n = 0 if wide.x is None else len(wide.x)
                return MccormickLPResult(
                    status="optimal",
                    lower_bound=wide.lower_bound,
                    x=None if wide.x is None else np.clip(wide.x, lo[:n], hi[:n]),
                    safe_bound=wide.safe_bound,
                )
        TOLERANCE_WIDEN_OUTCOMES["inconclusive"] += 1
        return res

    def _solve_at_node_checked(
        self,
        node_lb: np.ndarray,
        node_ub: np.ndarray,
        time_limit: Optional[float] = None,
        *,
        inherited_cuts: Optional[tuple] = None,
        separate: bool = True,
        out_cuts: Optional[list] = None,
        psd_max_rounds: int = 8,
        want_marginals: bool = False,
        skip_pool_separators: bool = False,
        build_deadline: Optional[float] = None,
        abort_deadline: Optional[float] = None,
        round_deadline: Optional[float] = None,
        solve_deadline: Optional[float] = None,
        yield_round: bool = False,
    ) -> MccormickLPResult:
        """:meth:`solve_at_node`'s body: the solve plus the C-43 pool re-verification.

        Thin wrapper around :meth:`_solve_at_node_impl` that enforces the C-43
        pool-soundness invariant: **an inherited pool row may only accelerate the
        node solve; it may never be the sole reason a node is fathomed.** When a
        non-empty pool was on offer (``inherited_cuts`` present) and the
        pool-augmented solve returns ``infeasible``, the node is re-solved WITHOUT
        the pool; the ``infeasible`` fathom is kept only if the pool-free
        relaxation is *also* infeasible.

        Why (C-43, nvs22): the code assumed a cut separated at the ROOT box is
        valid on every sub-box (so an inherited row could only tighten, never cut
        a feasible point). That premise is **false for at least one captured cut
        family** — measured on nvs22: a node whose box contains the true optimum
        ``(x0,x1,x2,x3)=(5,1,1,2)`` becomes *Farkas-certified infeasible* once the
        pool is appended, though the pool-free relaxation of the same box solves
        to ``optimal``. The Farkas ray certifies the *pool-augmented* polytope is
        empty, which is a real proof only if every pool row is valid on the box;
        when a pool row is invalid there, it is a **false fathom** that closes the
        tree around a suboptimal incumbent and certifies a false optimum
        (nvs22: ``optimal 33.55`` vs oracle ``6.0582``). C-42 (#553) extended the
        same "pool is an accelerator, never a dependency" guarantee to the
        *no-certified-verdict* branch of the cold path; C-43 (#564) extends it to
        the *Farkas-infeasible* branch across BOTH the incremental fast path and
        the cold path — the branch C-42's cold-path-only, verdict-gated retry did
        not cover. Re-solving pool-free only *loosens* the relaxation, so this can
        never introduce a false fathom of its own; it only forgoes a possible (and
        possibly-invalid) prune, then keeps the node open on its valid parent
        bound. See ``docs/dev/c43-nvs22-fix-graduate-2026-07-08.md``.

        See :meth:`_solve_at_node_impl` for the full parameter contract.
        """
        # Empty-box guard (#732 Stage 1). A node whose box is crossed (lb > ub)
        # contains no point at all, so ``infeasible`` is the definitionally
        # correct verdict for the box given — previously the crossed box crashed
        # the relaxation build (``Interval lo > hi``) into a diagnostic-free
        # ``status="error"``, losing the prune that a sound tightener (OBBT
        # returning ``infeasible=True``) had already earned. Two tiers so a
        # hair-crossing from float round-off can never trigger a false prune:
        # a crossing beyond the conservative tolerance is a genuinely empty box
        # (the observed case is a binary crossed by a full unit); a crossing
        # within it is repaired by WIDENING to the enclosing box — widening only
        # enlarges the relaxed feasible set, so the bound stays valid.
        node_lb = np.asarray(node_lb, dtype=np.float64)
        node_ub = np.asarray(node_ub, dtype=np.float64)
        _cross = node_lb - node_ub
        if np.any(_cross > _EMPTY_BOX_TOL * np.maximum(1.0, np.abs(node_ub))):
            return MccormickLPResult(status="infeasible")
        if np.any(_cross > 0.0):
            _lo = np.minimum(node_lb, node_ub)
            _hi = np.maximum(node_lb, node_ub)
            node_lb, node_ub = _lo, _hi
        res = self._solve_at_node_impl(
            node_lb,
            node_ub,
            time_limit,
            inherited_cuts=inherited_cuts,
            separate=separate,
            out_cuts=out_cuts,
            psd_max_rounds=psd_max_rounds,
            want_marginals=want_marginals,
            skip_pool_separators=skip_pool_separators,
            build_deadline=build_deadline,
            abort_deadline=abort_deadline,
            round_deadline=round_deadline,
            solve_deadline=solve_deadline,
            yield_round=yield_round,
        )
        if res.uncertified_empty and _tolerance_robust_emptiness():
            res = self._resolve_tolerance_widened(
                res,
                node_lb,
                node_ub,
                time_limit,
                separate=separate,
                psd_max_rounds=psd_max_rounds,
                skip_pool_separators=skip_pool_separators,
                build_deadline=build_deadline,
                abort_deadline=abort_deadline,
                round_deadline=round_deadline,
                solve_deadline=solve_deadline,
            )
        # C-43 pool-infeasible re-verification. Only relevant when (a) this was a
        # regular node solve (not a root pool-capture call, which passes no pool),
        # (b) inherited pool rows were on offer, and (c) the augmented solve
        # fathomed the node as infeasible. Re-solve the IDENTICAL box with no pool
        # (and no pool-separator skip — a pool-free node must see the full chain,
        # exactly like the default path); trust the ``infeasible`` fathom only when
        # the pool-free relaxation confirms it. A pool row that is genuinely valid
        # on this box cannot flip a feasible relaxation to empty, so on the common
        # (sound-pool) case the re-solve re-confirms ``infeasible`` and the verdict
        # stands — the cost is one extra LP on the *rare* pool-infeasible node, not
        # on the hot feasible path. Not pre-gated on the pool's column width: a
        # column-mismatched pool that was never appended yields an identical
        # pool-free re-solve, so at worst this spends one extra LP re-confirming a
        # genuine infeasible — it can never *keep* a false fathom, which is the
        # invariant that matters.
        #
        # This is a runtime GUARD, not a root fix: the underlying defect is that a
        # pool row stated over the root's lifted column layout can be applied at a
        # node whose re-lifted/pinned layout changed the columns' meaning (same
        # count, different semantics — column remapping), so the row is no longer
        # valid there. #567 tracks the source fix (column-identity-safe inheritance)
        # that would make this guard inert; until then it keeps the certificate
        # sound. Part of the #396 backlog.
        if out_cuts is None and res.status == "infeasible" and _pool_has_rows(inherited_cuts):
            # Cheap first: the BASE McCormick relaxation (no separators, no pool) is
            # the loosest valid outer approximation. If IT is already infeasible, the
            # node's subtree is genuinely empty (a valid relaxation with an empty
            # feasible set is a rigorous fathom) and the pool did not cause it — keep
            # the original ``infeasible`` verdict without a full re-separated re-solve.
            # This is the hot path for a *sound* pool (its infeasibles re-confirm here
            # in one loose LP), so inheritance keeps its throughput where the pool is
            # valid. Only when the base relaxation is FEASIBLE was the fathom
            # pool-induced (a pool row cut the non-empty node empty) — then pay the
            # full pool-free re-solve to recover the node with the tightest valid
            # bound the default path would have produced.
            base_free = self._solve_at_node_impl(
                node_lb,
                node_ub,
                time_limit,
                inherited_cuts=None,
                separate=False,
                out_cuts=None,
                psd_max_rounds=psd_max_rounds,
                want_marginals=False,
                skip_pool_separators=False,
                abort_deadline=abort_deadline,
                solve_deadline=solve_deadline,
            )
            if base_free.status != "infeasible":
                # The pool row(s) caused a FALSE fathom of a non-empty node. Re-solve
                # pool-free WITH the full separation chain (byte-identical to the
                # default path's node solve) so the recovered node carries a bound as
                # tight as the pool-free tree would give, then trust that valid
                # relaxation. Count the recovery — same role as C-42's
                # ``dropped_nodes``.
                pool_free = self._solve_at_node_impl(
                    node_lb,
                    node_ub,
                    time_limit,
                    inherited_cuts=None,
                    separate=separate,
                    out_cuts=None,
                    psd_max_rounds=psd_max_rounds,
                    want_marginals=want_marginals,
                    skip_pool_separators=False,
                    abort_deadline=abort_deadline,
                    solve_deadline=solve_deadline,
                )
                self._pool_stats["dropped_nodes"] += 1
                # Adopt the pool-free result unconditionally: it is a valid relaxation
                # of the identical box (optimal → recovered node with a sound bound;
                # infeasible → the *default-path* separators tightened the loose base
                # to empty, a rigorous fathom, since every separated cut is valid).
                res = pool_free
        res = self._apply_integer_ratio_partition(res, node_lb, node_ub, out_cuts)
        # #732 Stage 2 (flag-gated default-OFF at wiring time): floor every
        # optimal node bound at the root disjunctive-configuration bound. The
        # floor is a valid lower bound over the ROOT box, hence over every
        # node's sub-box; raising an optimal node bound to it is sound and
        # flows through the tree's existing bound plumbing. Every other verdict
        # passes through untouched.
        if (
            self._disjunctive_floor is not None
            and out_cuts is None
            and res.status == "optimal"
            and res.lower_bound is not None
            and np.isfinite(res.lower_bound)
            and res.lower_bound < self._disjunctive_floor
        ):
            res = dataclasses.replace(res, lower_bound=float(self._disjunctive_floor))
        return res

    def set_integer_ratio_partitioner(self, partitioner) -> None:
        """Attach an :class:`~discopt._relax.integer_ratio.IntegerRatioPartitioner`.

        Wired by the solver (issue #309) when ``DISCOPT_INTEGER_RATIO_PARTITION=1``
        and the pre-reform model carries an eligible ratio-of-integer-products.
        """
        self._integer_ratio_partitioner = partitioner

    def _apply_integer_ratio_partition(
        self, res: "MccormickLPResult", node_lb, node_ub, out_cuts
    ) -> "MccormickLPResult":
        """Max-combine the node LP bound with the integer-ratio partition bound.

        Sound: the partitioner's bound is the min over a valid disjunction of the
        quotient's achievable rational values, each piece a valid outer relaxation
        of this node (see ``integer_ratio.py``). Only ever *raises* an ``optimal``
        node's bound; every other verdict (infeasible / no bound / capture calls
        via ``out_cuts``) passes through untouched, and any partitioner failure
        abstains. Attached partitioner is flag-gated at wiring time, so the
        default path never reaches this branch.
        """
        p = self._integer_ratio_partitioner
        if (
            p is None
            or out_cuts is not None
            or res.status != "optimal"
            or res.lower_bound is None
            or not np.isfinite(res.lower_bound)
        ):
            return res
        # #1520: no except. ``IntegerRatioPartitioner.node_bound`` documents "never raises" and
        # abstains with ``None``; a raise is a defect.
        # #1116: a fixed per-node second count is a role-2 clock — it decides
        # how many piece LPs the dive runs, so the BOUND it returns is a
        # function of machine speed. Under ``deterministic`` the
        # partitioner's own LP cap is the only bound (see
        # ``solver_tuning.SolverTuning.deterministic``).
        deadline = (
            None if _tuning().deterministic else time.perf_counter() + _INTEGER_RATIO_DIVE_BUDGET_S
        )
        lifted = p.node_bound(node_lb, node_ub, deadline=deadline)
        if lifted is not None and np.isfinite(lifted) and lifted > res.lower_bound:
            lifted_res: MccormickLPResult = dataclasses.replace(res, lower_bound=float(lifted))
            return lifted_res
        return res

    def _solve_at_node_impl(
        self,
        node_lb: np.ndarray,
        node_ub: np.ndarray,
        time_limit: Optional[float] = None,
        *,
        inherited_cuts: Optional[tuple] = None,
        separate: bool = True,
        out_cuts: Optional[list] = None,
        psd_max_rounds: int = 8,
        want_marginals: bool = False,
        skip_pool_separators: bool = False,
        build_deadline: Optional[float] = None,
        abort_deadline: Optional[float] = None,
        round_deadline: Optional[float] = None,
        solve_deadline: Optional[float] = None,
        yield_round: bool = False,
    ) -> MccormickLPResult:
        """Solve the McCormick LP relaxation restricted to the given bound box.

        ``round_deadline`` (#966, absolute ``perf_counter`` time, default None)
        bounds the WHOLE round: it clamps the cold build (like
        ``build_deadline``) AND anchors the internal solve/separation deadline,
        so the round's non-LP cost cannot restart the clock. Passed only by the
        spatial node loops under ``DISCOPT_NODE_ROUND_BUDGET``; every other
        caller's behavior is byte-identical.

        ``yield_round`` (#966) runs the round in **yield mode**: the round's
        grant cannot cover a full round, so instead of banking nothing the round
        buys whatever the grant affords — the per-node separation chain is
        skipped and the cold build is truncated by ``round_deadline`` (the #694
        anytime mechanism, one whole constraint at a time), leaving a valid but
        weaker outer relaxation. Dropping cuts and constraint rows only ENLARGES
        the relaxed feasible set, so the LP optimum is still a valid lower bound
        on this box — a yielded round is sound, just looser. Requires
        ``round_deadline`` (the clamp is the whole point); the incremental fast
        path, when in scope, is cheaper *and* full-strength, so it is still tried
        first and its result is preferred.

        Returns a :class:`MccormickLPResult`. ``lower_bound`` is a valid lower
        bound on the original problem within this box (for minimization).
        ``x`` is the LP solution projected to the original variable columns.
        On any solver failure, ``status != "optimal"`` and the LB is ``None``;
        a solve that reached LP optimality but whose bound every certification
        route declined reports ``status="uncertified"`` (#961) — ``"optimal"``
        always carries a finite ``lower_bound``.

        Global cut pool (P1, see ``docs/design/global-cut-pool.md``):

        * ``inherited_cuts``: ``(A_rows, b_rows)`` of cut rows separated once at
          the root, appended to this node's relaxation before solving. Applied
          only when the lifted column layout matches the pool's (a tightened child
          box can pin/fold columns); a mismatch skips them, which is sound (fewer
          cuts only loosens the bound). NOTE: a pool row is NOT assumed valid on
          every sub-box — see :meth:`solve_at_node`, which re-verifies any
          pool-augmented ``infeasible`` against a pool-free solve (C-43).
        * ``separate``: when ``False`` skip the per-node cut-separation chain (use
          the inherited pool instead of re-deriving cuts every node).
        * ``out_cuts``: when a list is supplied, the rows the separation chain
          appended at THIS call are pushed onto it as ``(A_rows, b_rows)`` — used
          to capture the root pool once and replay it at every node.
        * ``skip_pool_separators``: skip ONLY the two point-separation loops the
          root pool already covers — the univariate-square tangent loop and the
          PSD (moment) loop — while keeping the rest of the chain. Set by the
          driver at non-pool node solves under ``DISCOPT_CUT_INHERIT`` (THRU-4):
          those loops each re-derive the pool's cut families via up to 8 full
          MILP re-solves per node (73% + 12% of the nvs24 solve wall, THRU-3),
          and every cut they emit is valid independent of the node box (a square
          tangent under-estimates ``x**2`` everywhere; a PSD eigencut
          ``vᵀMv ≥ 0`` holds wherever ``X = x xᵀ``), so the inherited root pool
          already supplies the family and skipping re-separation only *loosens*
          this node's relaxation — never cuts a feasible point. The driver's
          global-stall governor and this module's stride net (C-42, see
          ``_LAZY_RESEP_STRIDE``) selectively re-enable the pass.
        """
        # Phase-B fast path: incremental patch + warm-started solve, reusing the
        # structure built once at construction instead of a per-node cold rebuild +
        # equilibration. Sound (validated patch == cold build; a valid relaxation),
        # and it carries the inherited (root RLT/PSD) cut pool so it keeps the
        # default path's bound strength. Returns ``None`` for any out-of-scope node,
        # falling through to the trusted cold build below.
        #
        # cert:T1.3: skip the fast path when *capturing* a cut pool (``out_cuts``
        # set). The fast path returns before the per-node separation chain, so it
        # would capture nothing; a pool-building call must run the cold, separating
        # path. Regular nodes (``out_cuts is None``) still take the fast path and
        # inherit the pool this captures. Without this, the root cut pool is never
        # populated once the incremental engine is active — exactly why the T1.3
        # gate flip collapsed the spatial bound (dispatch 3 → 9843).
        # Bound-neutrality: with a composite convex lift present, a FEASIBLE fast-path
        # bound omits the lift's Kelley tightening unless it can inherit those cuts
        # from the pool (``inherited_cuts``). When separation is requested with no
        # inherited pool, fall back to the cold, separating build for an OPTIMAL
        # result so the lift actually tightens the node (fixes test_convex_claimer's
        # -204 -> -350 on a direct solve_at_node call). An ``infeasible`` fast verdict
        # is bound-independent (an empty McCormick polytope over a finite box is a
        # rigorous infeasibility proof), so it is always trusted; pooled spatial
        # nodes, which DO inherit cuts, keep the fast path for both verdicts.
        # #966 yield mode: the round's grant cannot cover a full round, so buy what
        # it affords instead of banking nothing. Skipping the separation chain and
        # truncating the build only DROP rows, which enlarges the relaxed feasible
        # set — the LP optimum stays a valid lower bound on this box (sound, looser).
        # ``round_deadline`` carries the grant, so a yield without one would be an
        # unclamped round wearing the yield's weaker relaxation: refuse loudly.
        if yield_round:
            if round_deadline is None:
                raise ValueError(
                    "solve_at_node(yield_round=True) requires round_deadline: the "
                    "yield's whole purpose is to fit the round inside its grant"
                )
            separate = False
            self.yield_rounds += 1
        _skip_fast_for_lift = (
            separate
            and self._inc is not None
            and not inherited_cuts
            and self._model_has_composite_lift(abort_deadline=self._solve_deadline)
        )
        if out_cuts is None and not self._rlt_strip_active:
            # #1009: the fast path needs its OWN anchor. The node-wide ``_deadline``
            # below is taken deliberately AFTER the cold build (see its comment), so
            # it does not exist yet here — which is exactly why this path used to run
            # unbudgeted. Anchoring now, from the same ``time_limit``/``round_deadline``
            # pair, bounds the fast path without moving the cold path's anchor.
            _fast_deadline = None if time_limit is None else time.perf_counter() + time_limit
            if round_deadline is not None:
                _fast_deadline = (
                    round_deadline
                    if _fast_deadline is None
                    else min(_fast_deadline, round_deadline)
                )
            _fast = self._try_incremental_node(
                node_lb,
                node_ub,
                inherited_cuts,
                want_marginals=want_marginals,
                deadline=_fast_deadline,
            )
            if _fast is not None and not (_skip_fast_for_lift and _fast.status == "optimal"):
                if separate and skip_pool_separators:
                    # The fast path applies the inherited pool and returns before the
                    # separation chain below ever runs, so this node's square/PSD
                    # separators were skipped in favour of the pool just as surely as
                    # on the cold path — count it under the same stat rather than
                    # leaving the skip invisible on whichever path served the node.
                    # Pure instrumentation; the returned result is unchanged. Before
                    # #1256 the incremental structure never built for a model with a
                    # shaped variable, so every such node took the cold path and this
                    # branch could not be reached.
                    self._pool_stats["skipped_separations"] += 1
                return _fast

        try:
            # Issue #694 anytime build: ``build_deadline`` (a ``perf_counter`` time,
            # default None) truncates the cold relaxation build's constraint loop
            # once spent, yielding a valid weaker relaxation. It truncates only this
            # cold, row-generating build (the ~16.8s sonet23v4 cost, #694); the
            # incremental fast path above generates no rows, and is bounded instead by
            # its own ``_fast_deadline`` on the LP itself (#1009 — it is not always
            # cheap: a large patched LP ran 416 s against a 20 s budget).
            # #966: a ``round_deadline`` clamps the build too (the round's grant
            # covers the build), min-combined with any caller ``build_deadline``.
            _eff_build_deadline = build_deadline
            if round_deadline is not None:
                _eff_build_deadline = (
                    round_deadline
                    if _eff_build_deadline is None
                    else min(_eff_build_deadline, round_deadline)
                )
            _t_build = time.perf_counter()
            milp, varmap = build_milp_relaxation(
                self._model,
                self._terms,
                self._disc,
                bound_override=(
                    np.asarray(node_lb, dtype=np.float64),
                    np.asarray(node_ub, dtype=np.float64),
                ),
                rlt_level1=self._rlt_applicable,
                build_deadline=_eff_build_deadline,
                abort_deadline=abort_deadline,
            )
            # #966 round-admission measurement: EMA of the cold-build wall. A
            # deadline-truncated build stopped early, so its wall underestimates
            # what a full build costs — only whole builds update the estimate.
            if not getattr(milp, "_build_truncated", False):
                _build_wall = time.perf_counter() - _t_build
                self._build_wall_ema = (
                    _build_wall
                    if self._build_wall_ema is None
                    else 0.5 * self._build_wall_ema + 0.5 * _build_wall
                )
        except RelaxationBuildAborted:
            # #1924: the caller's ``abort_deadline`` reached into the build. Not a
            # failure: the build is discarded whole (never used truncated), so the
            # node simply gets no LP bound this time -- the same sound decline as a
            # skipped round. Counted, not warned.
            self.aborted_builds += 1
            return MccormickLPResult(status="aborted")
        except Exception as exc:
            # Build failures here are otherwise invisible: the node silently gets
            # no LP bound. The full traceback goes to DEBUG on every node (hot
            # path), but the FIRST failure of this relaxer is a WARNING naming the
            # exception: #1493's array-norm TypeError sat here at DEBUG for every
            # node of every such solve, and the only user-visible trace was the
            # generic "No valid dual bound" advice, which blamed a missing
            # envelope rather than a crashed build.
            if not self._build_failure_reported:
                self._build_failure_reported = True
                logger.warning(
                    "McCormick LP relaxation build failed (%s: %s); nodes whose "
                    "relaxation cannot be built get no LP bound. Further failures "
                    "of this relaxer are logged at DEBUG.",
                    type(exc).__name__,
                    exc,
                )
            logger.debug("McCormick LP relaxation build failed", exc_info=True)
            return MccormickLPResult(status="error")

        # Densification guard: decline nodes whose lifted relaxation would force a
        # multi-GB dense allocation in the matrix-form backend (see
        # ``_MAX_RELAX_DENSE_CELLS``). Returning no bound here is sound -- it only
        # forgoes this node's LP underestimator; the caller keeps the rigorous
        # alphaBB/interval bound and the incumbent search, so the solve respects
        # its time limit instead of hanging on the dense solve.
        import scipy.sparse as sp

        n_cols = int(np.size(milp._c))
        _a_ub = milp._A_ub
        n_rows = 0 if _a_ub is None else int(_a_ub.shape[0])
        _nnz = 0 if _a_ub is None else int(sp.csr_matrix(_a_ub).nnz)
        # Under the opt-in ``sparse_large_lp`` flag this is nnz-based (the path is
        # sparse — no dense allocation); by default the legacy dense-cell guard.
        if _lp_lift_too_large(n_cols, n_rows, _nnz):
            key = (n_cols, n_rows).__hash__()
            if key not in _oversize_warned:
                _oversize_warned.add(key)
                logger.warning(
                    "McCormick LP relaxation too large to solve densely "
                    "(%d cols x %d rows ~ %.1e dense cells > cap %.0e); declining "
                    "the per-node LP bound and falling back to the rigorous "
                    "alphaBB/interval underestimator.",
                    n_cols,
                    n_rows,
                    float((n_cols + n_rows) * n_rows),
                    _MAX_RELAX_DENSE_CELLS,
                )
            return MccormickLPResult(status="skipped_oversize")

        # (The per-node lifted-LP FBBT rebuild, issue #184, was a default-OFF
        # ``DISCOPT_LIFTED_FBBT`` opt-in — removed in #581 as net-negative.)

        # Pad original integrality flags to the lifted column count; aux cols
        # remain continuous (flag 0). If the model has no integers this is a
        # pure LP anyway.
        #
        # Under level-1 RLT the relaxation is solved as a pure LP (integrality
        # dropped): RLT is an opt-in root-bound tightener whose LP bound — made
        # tighter than the integer-aware relaxation without it (nvs20: 87.35 ->
        # 91.74) by the product cuts — is far cheaper than the RLT-augmented MILP's
        # branch-and-bound. The bound stays a valid lower bound either way.
        n_total = len(milp._c)
        if self._rlt_applicable or self._lp_node_bound:
            # Pure-LP node bound (lever 1, issue #194): drop integrality entirely.
            # A valid lower bound for the outer tree; integrality is branched there.
            milp._integrality = None
        elif n_total > self._n_orig:
            pad = np.zeros(n_total - self._n_orig, dtype=np.int32)
            milp._integrality = np.concatenate([self._orig_integrality, pad])
        else:
            milp._integrality = self._orig_integrality
        if milp._integrality is not None and not int(milp._integrality.sum()):
            milp._integrality = None

        # Soundness/conditioning guard (issue #15): the warm-started Rust simplex
        # mishandles effectively-infinite *finite* variable bounds -- the ``1e20``
        # sentinel discopt assigns to unbounded variables -- and declares a
        # premature "optimal" at a wrong value. On ex9_2_6's root McCormick LP the
        # simplex returns 0.0 where HiGHS returns -406.0; the bogus 0.0 (which
        # exceeds the true optimum) then prunes the root and certifies a
        # suboptimal incumbent -- a false-"optimal", the worst failure class.
        # Clamp any bound whose magnitude reaches the effective-infinity cap to a
        # true +/-inf before solving. This only WIDENS a variable's box, so it
        # merely enlarges the relaxed feasible set and the LP optimum stays a
        # valid (never-too-high) lower bound; it is a no-op on well-scaled boxes
        # and routes genuine unbounded variables through the simplex's correct
        # free-variable handling. Mirrors the root path's
        # ``sanitize_relaxation_for_conditioning``.
        #
        # The widening must be DIRECTIONAL (#732 Stage 1): a crossing lower bound
        # always drops to -inf and a crossing upper bound always rises to +inf.
        # The old sign-based mapping sent a large-*positive* lower bound to +inf
        # (and a large-negative upper bound to -inf), i.e. it PINNED the box to
        # [+inf, +inf) instead of widening it — a nonsense LP the simplex reports
        # as spuriously "unbounded", which the objective-floor fallback then turns
        # into a uselessly weak node bound (ex1252 config children: the x6^3
        # monomial aux has lb 1.9e10 >= the 1e10 cap on high-speed sub-boxes,
        # collapsing the child bound from ~62k to the 0.0 floor). Sentinel cases
        # (lo <= -cap / hi >= +cap) behave identically under both mappings.
        _cap = _RELAX_NUMERIC_CAP
        milp._bounds = [
            (
                lo if abs(lo) < _cap else -np.inf,
                hi if abs(hi) < _cap else np.inf,
            )
            for (lo, hi) in milp._bounds
        ]

        # The caller's ``time_limit`` is the budget for the WHOLE node, but this
        # method re-solves the relaxation many times (the initial solve, up to
        # 8+6 cut-separation rounds, and up to two HiGHS soundness re-verifies).
        # Passing the same duration to each gave every re-solve the full budget,
        # so one node could run (1 + rounds + verifies) x time_limit — e.g.
        # du-opt's hard relaxation overshot a 2s budget to 7.3s wall, and the
        # spatial B&B (one such node per step) blew a 25s limit out to ~75s.
        # Convert the duration to a single deadline and hand each internal solve
        # only the time that remains, so the node's TOTAL respects the budget.
        # #966: this anchor is taken AFTER the cold build, so with only a
        # duration ``time_limit`` the build restarts the round's clock. A caller
        # ``round_deadline`` caps the anchor at the round's absolute grant end,
        # so build + solves + separation together respect the round budget.
        _deadline = None if time_limit is None else time.perf_counter() + time_limit
        if round_deadline is not None:
            _deadline = round_deadline if _deadline is None else min(_deadline, round_deadline)
        # #1989: ``solve_deadline`` is the enclosing solve's own end. The post-build
        # anchor above hands the LPs a fresh ``time_limit`` after however long the
        # build took; this cap keeps them from outliving the solve. Not a build clamp
        # (that is ``round_deadline``'s job, behind its own flag), so it is bound-
        # neutral on every node that finishes inside the solve's limit.
        if solve_deadline is not None:
            _deadline = solve_deadline if _deadline is None else min(_deadline, solve_deadline)

        def _remaining() -> Optional[float]:
            if _deadline is None:
                return None
            return max(_deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)

        def _node_budget_spent() -> bool:
            """#1989: the node's deadline has passed, so no RECOVERY re-solve may start.

            ``_remaining`` floors every grant at ``_SOLVE_DEADLINE_FLOOR_S`` and is never
            spent, so the C-42 pool-strip and #671 row-filter retries below — each a
            full re-solve of the node LP, the second after a filter pass over every
            row — used to run on a deadline that had already expired (#1989 traced a 1 s
            grant at 21 s through that cascade). Skipping a retry leaves the first
            solve's uncertified verdict in place, which the certification below turns
            into a no-fathom ``numerical`` / ``time_limit`` result: the node stays open
            on its parent bound. Sound — a forgone retry can only forgo a bound, never
            fabricate one.
            """
            if _no_retry_past_deadline_disabled():
                return False
            return _deadline is not None and time.perf_counter() >= _deadline

        # #1954: the model's lazy rows go in BEFORE the pool's row count is taken,
        # so the C-42 strip-and-retry (which drops rows past that count) keeps
        # them: they are constraints of the model, not an accelerator.
        _mrows = self._padded_model_rows(n_total)
        if _mrows is not None:
            _append_relax_rows(milp, _mrows[0], _mrows[1])

        # Root cut-pool inheritance (P1 + C-44): append globally-valid cut rows
        # separated once at the root instead of re-separating them every node.
        # Each pool row is a valid inequality at every feasible point regardless
        # of the node box — but it is stated over the ROOT's lifted column
        # positions, and this node's re-built / re-lifted layout can carry
        # *different* lifted variables at the same positions (same count,
        # different semantics — the C-43 remapping). So instead of the old
        # count-only gate (which appended a positionally-wrong row), remap each
        # row from its ROOT column identities onto THIS build's column positions
        # by :func:`column_identities`; a row referencing a lifted term this node
        # does not carry is skipped (sound — fewer cuts only loosen the bound).
        _n_pre_pool_rows = 0 if milp._A_ub is None else _sparse_rows(milp._A_ub)
        _pool_rows_appended = 0
        if inherited_cuts is not None:
            _ia = inherited_cuts[0]
            _ib = inherited_cuts[1]
            _root_idents = inherited_cuts[2] if len(inherited_cuts) > 2 else None
            if _ia is not None and _sparse_rows(_ia) > 0:
                _node_idents = None
                # #1520: no except. ``column_identities`` is a pure structural map with no failure
                # mode.
                _node_idents = column_identities(varmap, n_total, self._n_orig)
                # Equal-count precondition (matches the legacy ``sparse_cols ==
                # n_total`` gate): only inherit when the pool was captured over the
                # same column count as this build, so C-44 stays behaviour-neutral on
                # the layouts the legacy gate rejected and only *remaps* (never newly
                # inherits) at equal count — exactly where the C-43 false-fathom lived.
                _count_ok = _sparse_cols(_ia) == n_total
                if _root_idents is not None and _node_idents is not None and _count_ok:
                    _ia_dense = _as_csr(_ia).toarray()
                    _A_rm, _b_rm, _n_kept, _n_skip = _remap_pool_rows(
                        _ia_dense, _ib, _root_idents, _node_idents, n_total
                    )
                    self._pool_stats["inherited_rows_skipped"] += _n_skip
                    if _A_rm is not None and _n_kept > 0:
                        _append_relax_rows(milp, _A_rm, _b_rm)
                        _pool_rows_appended = _n_kept
                        self._pool_stats["inherited_nodes"] += 1
                        self._pool_stats["inherited_rows"] += _pool_rows_appended
                elif (_root_idents is None or _node_idents is None) and _count_ok:
                    # Untagged pool or unavailable node identities (defensive
                    # fallback): legacy count-gated positional append. Should not
                    # occur once every capture site tags identities and the node
                    # build produces them; kept so it degrades safely.
                    _append_relax_rows(milp, _ia, _ib)
                    _pool_rows_appended = _sparse_rows(_ia)
                    self._pool_stats["inherited_nodes"] += 1
                    self._pool_stats["inherited_rows"] += _pool_rows_appended
        _n_base_rows = 0 if milp._A_ub is None else _sparse_rows(milp._A_ub)

        res = milp.solve(
            time_limit=_remaining(), backend=self._backend, want_marginals=want_marginals
        )

        # C-42: the inherited pool is an ACCELERATOR, never a dependency — a node
        # solve must be no worse with it than without it. The warm/equilibrated
        # in-house simplex can fail numerically on the pool-augmented system even
        # though the pool rows are valid (nvs06: one valid root PSD eigencut flips
        # the root node's integer-aware relaxation solve from ``optimal`` to an
        # uncertified ``infeasible``/``iteration_limit`` — the C-38 failure class,
        # now triggered by the extra row instead of a stale basis). Losing the
        # node bound is what truncated the flag-ON B&B loop at the root (the
        # driver's deliberately-skipped node NLP leaves the failure sentinel in
        # place, the sentinel prunes the root non-rigorously, and the tree
        # exhausts after one node). So: when pool rows were appended and the
        # solve produced no certified verdict — not ``optimal`` and not a
        # Farkas-certified ``infeasible`` — strip the pool rows and re-solve.
        # Dropping valid rows only loosens the relaxation (sound), and the retry
        # is byte-identical to the no-pool solve the default path performs, so
        # the pool can perturb neither the incumbent search nor loop termination.
        # The per-node square/PSD skip is likewise lifted for this node: its
        # justification ("the pool already supplies the family") no longer holds
        # once the pool is dropped here.
        if (
            _pool_rows_appended
            and not _node_budget_spent()
            and not (
                res.status == "optimal"
                or (res.status == "infeasible" and getattr(res, "farkas_certified", False))
            )
        ):
            _a_ub_cur = milp._A_ub
            if _n_pre_pool_rows == 0 or _a_ub_cur is None:
                milp._A_ub, milp._b_ub = None, None
            else:
                milp._A_ub = _a_ub_cur[:_n_pre_pool_rows]
                milp._b_ub = np.asarray(milp._b_ub)[:_n_pre_pool_rows]
            _n_base_rows = _n_pre_pool_rows
            skip_pool_separators = False
            self._pool_stats["dropped_nodes"] += 1
            res = milp.solve(
                time_limit=_remaining(), backend=self._backend, want_marginals=want_marginals
            )

        # #1990 RLT strip-and-retry (``DISCOPT_RLT_STRIP_RETRY``, default ON). Level-1
        # RLT rows only tighten a relaxation that is valid without them, so, like the
        # C-42 pool rows above, they must never be what costs a node its bound. On
        # ex1252a they do: the RLT-augmented node LP gives no certified verdict, the
        # #671 filter below then drops ~140 rows, and the node bounds at 14 522 where
        # the same box without RLT certifies 47 742. Before that filter, re-solve the
        # node with the RLT rows left out (the cold path, no pool: the pool is stated
        # over the RLT layout) and keep that verdict when it is certified. Dropping
        # valid rows only enlarges the relaxed set, so the re-solve's optimum and a
        # Farkas proof of its emptiness are both valid for this box. When it does not
        # certify either, the filter runs on the original system, as before.
        if (
            self._rlt_applicable
            and not self._rlt_strip_active
            and _rlt_strip_retry_enabled()
            and not (
                res.status == "optimal"
                or (res.status == "infeasible" and getattr(res, "farkas_certified", False))
            )
        ):
            self._rlt_strip_stats["retries"] += 1
            RLT_STRIP_TOTALS["retries"] += 1
            self._rlt_strip_active = True
            self._rlt_applicable = False
            try:
                _strip = self._solve_at_node_impl(
                    node_lb,
                    node_ub,
                    _remaining(),
                    inherited_cuts=None,
                    separate=separate,
                    out_cuts=None,
                    psd_max_rounds=psd_max_rounds,
                    want_marginals=want_marginals,
                    skip_pool_separators=False,
                    build_deadline=build_deadline,
                    abort_deadline=abort_deadline,
                    round_deadline=round_deadline,
                )
            finally:
                self._rlt_applicable = True
                self._rlt_strip_active = False
            if _strip.status == "optimal" or (
                _strip.status == "infeasible" and getattr(_strip, "farkas_certified", False)
            ):
                self._rlt_strip_stats["certified"] += 1
                RLT_STRIP_TOTALS["certified"] += 1
                return _strip

        # #671 float64-intractable-row filter — FAILURE-TRIGGERED. When the node LP
        # breaks down without a certified verdict (the hda-class ill-conditioned
        # relaxation: a near-singular system feral cannot certify — `numerical`, or
        # a spurious `infeasible` with no Farkas proof), drop the rows whose
        # coefficients float64 cannot resolve at the feasibility tolerance and
        # re-solve once. Sound by superset (dropping relaxation rows only loosens,
        # never falsifies). Failure-triggered by design: on an already-solving node
        # the un-filtered solve is `optimal`/Farkas-`infeasible`, so this never
        # fires and the node is byte-identical — unlike an always-on build-time
        # filter, which loosened 10/66 in-repo instances (nvs09 lost its `optimal`
        # certificate; #671 differential panel). Default OFF.
        #
        # #2236: "breaks down" includes an ``optimal`` solve whose own NS safe bound is
        # missing or loose against its objective by the #1229 ``_LOOSE_BOUND_REL_GAP``:
        # the LP was decided, but its duals certify nothing usable. On hda's raw root
        # the cold primal used to fail here (the filter then certified -7062.847); with
        # ``DISCOPT_LP_PRIMAL_DUAL_CLEANUP`` the same LP comes back ``optimal`` with an
        # NS bound of -1.5e7, skipped this filter, and left the later loose-bound
        # trigger to filter the *separated* LP, which certified only -7062.951. Same
        # soundness argument: the filtered LP is a superset.
        _decided_but_loose = (
            res.status == "optimal"
            and res.objective is not None
            and np.isfinite(res.objective)
            and (
                res.safe_bound is None
                or not np.isfinite(res.safe_bound)
                or res.safe_bound
                < res.objective - _LOOSE_BOUND_REL_GAP * max(1.0, abs(res.objective))
            )
        )
        if (
            _tuning().relax_row_filter
            and not _node_budget_spent()
            and (
                _decided_but_loose
                or not (
                    res.status == "optimal"
                    or (res.status == "infeasible" and getattr(res, "farkas_certified", False))
                )
            )
        ):
            from discopt._relax.milp_relaxation import _filter_unresolvable_rows

            self._row_filter_stats["invocations"] += 1  # #1039
            _n_filtered = _filter_unresolvable_rows(milp)
            if _n_filtered > 0:
                self._row_filter_stats["rows_dropped"] += _n_filtered  # #1039
                res = milp.solve(time_limit=_remaining(), backend=self._backend)

        # Lazy re-separation, stride safety net (C-42): every
        # ``_LAZY_RESEP_STRIDE``-th skip-eligible node solve runs the full
        # square/PSD separation pass regardless of the driver's global-stall
        # governor, so pool inheritance can never fully starve a class the
        # governor misjudges. Separating more only tightens (each emitted cut
        # is valid), so the net is performance-only — see the constants above.
        if skip_pool_separators and separate:
            self._lazy_skip_ctr += 1
            if self._lazy_skip_ctr % _LAZY_RESEP_STRIDE == 0:
                skip_pool_separators = False
                self._pool_stats["lazy_reseparations"] += 1

        # Snapshot the pre-separation solve. Every separated cut is a valid
        # inequality, so the pre-separation LP optimum is a valid lower bound on the
        # separated (tighter) system too. On a wide/ill-conditioned box a valid cut
        # can nonetheless flip the warm simplex to an uncertifiable re-solve (safe
        # bound lost AND the integer-aware dual bound not recomputed → no finite
        # bound), which would make separation *degrade* the node to no-bound. Keep
        # this snapshot as a floor so separation can never make a node less
        # certifiable than it was before (sound: the floor is a valid lower bound).
        _presep_res = res
        if separate:
            _st = self._sep_timers  # cert:T0.3 per-family separation timers
            # On-demand separation of the exact multilinear hull for products with
            # more factors than the dense RLT cap (those carry only the loose
            # recursive chain). Every separated cut is a supporting hyperplane of
            # the convex/concave envelope, hence valid; adding them only tightens
            # the bound, so the loop is sound at any round.
            _t = time.perf_counter()
            res = self._separate_multilinear(milp, varmap, res, _deadline)
            _st["multilinear"] += time.perf_counter() - _t
            # Edge-concave / edge-convex quadratic blocks: tighten the joint
            # vertex-polyhedral envelope (cuts on bilinear/square auxes).
            _t = time.perf_counter()
            res = self._separate_edge_concave(milp, varmap, res, _deadline)
            _st["edge_concave"] += time.perf_counter() - _t
            # Univariate squares ``s = x**2``: the static envelope cuts only at the
            # box endpoints, so deep inside a wide box the convex underestimator is
            # slack. Add the exact supporting tangent at the LP point each round.
            # Under root-pool inheritance (THRU-4, ``skip_pool_separators``) the
            # inherited pool already carries the root's tangents and this loop —
            # up to 8 full MILP re-solves — is skipped; every tangent is a global
            # underestimator of ``x**2``, so the pool rows stay valid on any
            # sub-box and skipping only loosens the node bound (sound).
            if skip_pool_separators:
                self._pool_stats["skipped_separations"] += 1
            else:
                _t = time.perf_counter()
                res = self._separate_univariate_square(milp, varmap, res, _deadline)
                _st["univariate_square"] += time.perf_counter() - _t
            # Convex/concave composite lifts (#358): add the exact supporting
            # hyperplane at the LP point, closing the gap the fixed reference-point
            # gradient cuts leave. Inert unless the convex claimer lifted a node.
            _t = time.perf_counter()
            res = self._separate_convex(milp, varmap, res, _deadline)
            _st["convex"] += time.perf_counter() - _t
            # Vertical-tangent facets (#1115): the tangent ``_emit_1d`` could not
            # write at a singular endpoint, placed at the LP point instead of a
            # fixed geometric anchor. Inert unless ``singular_tangent`` is on.
            _t = time.perf_counter()
            res = self._separate_singular_tangent(milp, varmap, res, _deadline)
            _st["singular_tangent"] = _st.get("singular_tangent", 0.0) + (time.perf_counter() - _t)
            # G-convexity transformation cuts (#181, DISCOPT_G_CONVEX_CUTS,
            # default-OFF). These are BOX-LOCAL — valid only on this node box, not
            # globally — so they run ONLY on a regular node solve (``out_cuts is
            # None``), never a pool-capture solve, guaranteeing they can never be
            # captured into the inheritable root pool and replayed on a sub-box
            # (the C-43 / nvs22 false-optimum hazard). They only tighten this
            # node's LP and are discarded with the per-node ``milp``.
            if out_cuts is None and self._g_convex_enabled():
                _t = time.perf_counter()
                res = self._separate_g_convex(milp, res, node_lb, node_ub, _deadline)
                _st["gconvex"] = _st.get("gconvex", 0.0) + (time.perf_counter() - _t)
            # PSD (moment) cuts: enforce M = [[1,x^T],[x,X]] >= 0 over fully-lifted
            # cliques. Each cut v^T M v >= 0 is valid for every feasible point
            # (X = x x^T), so adding them only tightens the bound. Skipped under
            # root-pool inheritance (THRU-4): the eigencuts are valid wherever the
            # lifting relations hold — independent of the node box — so the
            # inherited root pool already supplies the family.
            if not skip_pool_separators:
                _t = time.perf_counter()
                res = self._separate_psd(milp, varmap, res, _deadline, max_rounds=psd_max_rounds)
                _st["psd"] += time.perf_counter() - _t
            # Targeted RLT (constraint-factor x bound-factor) cuts.
            _t = time.perf_counter()
            res = self._separate_rlt(milp, varmap, res, _deadline)
            _st["rlt"] += time.perf_counter() - _t

        # Capture the rows the separation chain just appended, for the root cut
        # pool. Stated over this node's lifted column space (``n_total`` columns).
        # C-44: tag the chunk with the per-column IDENTITIES of this build's
        # layout (``column_identities``), so a node inheriting the pool can remap
        # each row from these root-column identities onto its own (possibly
        # re-lifted) column positions — or skip a row whose lifted term the node
        # does not carry. The identity vector is captured from the SAME
        # ``varmap`` the separated rows are stated over (post-FBBT-rebuild if that
        # fired, since ``milp``/``varmap`` are swapped together above).
        if out_cuts is not None and milp._A_ub is not None:
            _A = _as_csr(milp._A_ub)
            if _A.shape[0] > _n_base_rows:
                _n_total_cap = int(np.size(milp._c))
                # #1520: no except. ``column_identities`` is a pure structural map with no failure
                # mode.
                _idents = column_identities(varmap, _n_total_cap, self._n_orig)
                out_cuts.append(
                    (
                        _A[_n_base_rows:].copy(),
                        np.asarray(milp._b_ub)[_n_base_rows:].copy(),
                        _idents,
                    )
                )

        # Rigorous bound / fathom from pure-Rust certificates (issue #356) — no
        # HiGHS cross-check. The four failure modes the old ``milp.solve(
        # backend="auto")`` guards protected against (false infeasible, unconverged
        # non-optimal, too-high optimal, fabricated-finite unbounded) are now
        # handled by the certificate the warm simplex itself produces:
        #
        #  * infeasible  -> ``milp.solve`` already re-verifies the verdict with an
        #    exact, feasible-set-preserving equilibration re-solve (pure Rust) — the
        #    same soundness bar the incremental path's ``_reverify`` accepts — and
        #    surfaces ``farkas_certified`` when a verified Farkas dual ray
        #    additionally proves the lifted polytope empty. Either is sound to
        #    fathom (the McCormick relaxation is a valid outer approximation); this
        #    is the pure-Rust replacement for the old HiGHS cross-check.
        #  * unbounded / iteration_limit / numerical -> no certified finite bound,
        #    so report the status with no lower bound and let the driver branch.
        #  * optimal -> use the Neumaier–Shcherbina *safe* lower bound built from
        #    the simplex's own row duals (``res.safe_bound``), which is ``<=`` the
        #    true LP optimum at *any* conditioning — a drifted vertex objective can
        #    never be reported as the bound, so the too-high failure class is
        #    eliminated by construction rather than caught by a second solve. When
        #    no safe bound is computable (the lifted LP has a free variable — e.g.
        #    the objective epigraph — whose reduced cost makes the safe-bound box
        #    term unbounded), fall back to the warm simplex's vertex objective: it
        #    equilibrates internally (so a wide coefficient spread is handled in the
        #    factorization, not left to drift the vertex) and verifies dual
        #    feasibility on exact reduced costs before declaring optimal, so its
        #    reported optimum is the converged LP value. A genuinely unbounded
        #    relaxation returns "unbounded" above (not "optimal"), so this is never
        #    a fabricated finite bound.
        if res.status == "infeasible":
            # A node fathom on ``infeasible`` is rigorous ONLY when the verdict is
            # backed by a *verified Farkas dual ray* (``res.farkas_certified``): the
            # ray is an independent certificate that the lifted McCormick polytope is
            # empty. The warm/equilibrated in-house simplex can otherwise return a
            # *numerical false* ``infeasible`` on an ill-conditioned lifted relaxation
            # that is in fact feasible — and it does so with NO Farkas ray (C-38:
            # kall_circles_c8a's reverse-convex non-overlap relaxation, coefficient
            # spread only ~1e2–1e4, is declared infeasible cold AND after
            # equilibration though HiGHS proves it feasible; trusting that fathomed
            # the sub-box holding the true optimum and certified a false-optimal dual
            # bound 3.6142 > true opt 2.5409). ``milp.solve``'s equilibration
            # re-verify only fires above a 1e3 spread and, even when it does, the same
            # simplex can re-confirm the false infeasible — so equilibration is not a
            # sufficient guard. A verified Farkas ray is the only rigorous proof of LP
            # emptiness, so without it the verdict is not a proof and must NOT fathom:
            # report a non-fathoming status so the driver keeps the node open on its
            # inherited (valid) parent bound and branches, exactly as for an
            # ``iteration_limit``/``numerical`` exit. This forgoes a *possible* prune,
            # never a valid bound — sound by construction.
            if res.farkas_certified:
                return MccormickLPResult(status="infeasible")
            logger.debug(
                "McCormick LP node reported infeasible without a Farkas certificate; "
                "treating as inconclusive (no fathom) to avoid a false-infeasible prune"
            )
            return MccormickLPResult(status="numerical", uncertified_empty=True)
        # #928: the rigorous floor a round CUT SHORT still owns. A round is cut
        # short when its cold build stopped on a deadline (``_build_truncated`` —
        # the #966 ``round_deadline`` or the #694/#832 root-build flags) or when
        # its LP yielded on one (``time_limit`` — ``DISCOPT_LP_WARM_DEADLINE``).
        # In that state the relaxation is weaker, so every certification route
        # below can decline and the node used to return NOTHING — measured on the
        # in-repo binding subset with a spent round grant, 16 of 114 cells returned
        # ``uncertified``/no bound where the same box with an unclamped round
        # certifies one (``scratchpad/issue928_round_cut_short_entry.py``), and in
        # every one of them the truncated build (0 rows) still carried a valid
        # finite ``_objective_floor`` equal to the control bound on 4 of 5
        # instances: bchoco06/07/08 -1.0 (control -0.99999), tls2 0.0 (control
        # 0.0), hda -172201.82 (``scratchpad/issue928_floor_inventory.py``).
        #
        # SOUNDNESS: ``_objective_floor`` is the box-interval lower bound of the
        # (minimize-equivalent) objective over this build's COLUMN box, computed
        # from the cost-column bounds alone — independent of which constraint rows
        # were emitted. Dropping rows only enlarges the feasible set, and the LP
        # feasible region is a subset of the column box, so the floor is <= this
        # node's true optimum however truncated the build was. It is the identical
        # quantity, with the identical argument, that the ``unbounded`` branch
        # below already reports. ``_objective_bound_valid`` gates it: False marks
        # an un-relaxable / under-constrained objective or the #248 garbage-wide
        # floor, where reporting the value would anchor the tree on a bound that
        # never certifies (that is the "sound but harmful" trade §14b measured).
        #
        # Default path untouched by construction: with the shipped flags neither
        # ``_build_truncated`` (no build deadline is ever set) nor a ``time_limit``
        # status (``node_bound_mode="lp"`` makes every node solve a pure LP, and
        # only ``DISCOPT_LP_WARM_DEADLINE`` produces that status there) can occur,
        # so ``_cut_short_floor`` is None and nothing below fires.
        _cut_short_floor: Optional[float] = None
        if bool(getattr(milp, "_build_truncated", False)) or res.status == "time_limit":
            if milp._objective_bound_valid:
                _floor_v = getattr(milp, "_objective_floor", None)
                if _floor_v is not None and np.isfinite(_floor_v):
                    _cut_short_floor = float(_floor_v)

        if res.status != "optimal" or res.x is None:
            # Objective-floor fallback (issue #640 Bucket 2, nvs22). The conditioning
            # clamp above widens a free non-cost column to true +/-inf, which can make
            # the fast simplex spuriously report ``unbounded`` on a relaxation whose
            # OBJECTIVE is provably bounded below (its cost columns are never
            # near-inf, so they are never clamped). The relaxation's rigorous
            # box-interval objective floor is a valid global lower bound in that case,
            # so report it rather than declining — a sound (never-too-high) bound that
            # keeps the node from being dropped for want of a certificate. Only fires
            # for a finite floor (a genuinely unbounded-below objective has none).
            floor = getattr(milp, "_objective_floor", None)
            if res.status == "unbounded" and floor is not None and np.isfinite(floor):
                return MccormickLPResult(status="optimal", lower_bound=float(floor))
            # A node LP that YIELDED on the caller's deadline (#917 follow-up) still
            # leaves a rigorous Neumaier–Shcherbina floor whenever its dual is usable
            # (``MilpRelaxationModel._time_limit_result``). ``g(y)`` is a valid lower
            # bound for ANY multiplier vector by weak duality, so stopping the simplex
            # early can only LOOSEN it — it can never lift it above this node's true
            # optimum. Adopt it instead of discarding the node's bound outright.
            #
            # Deliberately NOT gated on #517's flag below. That flag guards using a
            # *numerically broken* solve's dual, where the concern is a drifted basis;
            # this is a deliberate, caller-requested early exit of a healthy solve. And
            # the alternative is measurably worse: without this, honouring the deadline
            # COST a bound outright — bchoco08 1.0 -> None and contvar 171244.81 ->
            # None on the 15 s panel — trading a budget overrun for a lost certificate,
            # which is the wrong trade (CLAUDE.md §1). Reachable only with
            # ``DISCOPT_LP_WARM_DEADLINE`` on: nothing else produces a ``time_limit``
            # node result, so the default path is untouched.
            #
            # #928: the banked dual floor and the round's box floor are BOTH valid
            # lower bounds on this node, so report the tighter one. They are not
            # ordered a priori: ``g(y)`` for a partial dual can sit *below* the box
            # floor — measured, the hda node LP banked exactly ``g(0) = -141697``,
            # the box floor itself, at every deadline fraction (§14a) — while a dual
            # that got further is tighter. ``max`` of two valid floors is valid.
            if res.status == "time_limit":
                _tl_cands = [
                    b for b in (res.bound, _cut_short_floor) if b is not None and np.isfinite(b)
                ]
                if _tl_cands:
                    return MccormickLPResult(status="optimal", lower_bound=float(max(_tl_cands)))
            # #517 (flag-gated): the node LP broke down numerically but the in-house
            # simplex's own dual yielded a rigorous Neumaier–Shcherbina safe lower
            # bound (``milp.solve`` attached it to ``res.bound``). It is valid for ANY
            # dual — so ``<=`` the true LP optimum ``<=`` this node's true optimum,
            # sound even with unbounded nonlinear columns and no vertex ``x`` — which
            # gives the hda-class no-bound nodes a dual bound instead of nothing.
            if (
                _tuning().node_numerical_dual_bound
                and res.bound is not None
                and np.isfinite(res.bound)
            ):
                return MccormickLPResult(status="optimal", lower_bound=float(res.bound))
            # #928: a cut-short round reports its rigorous box floor rather than
            # nothing. Last, so it can never displace a tighter certified/banked
            # bound above — only fill the gap where the round had none.
            if _cut_short_floor is not None:
                return MccormickLPResult(status="optimal", lower_bound=_cut_short_floor)
            return MccormickLPResult(status=_no_bound_status(res.status))

        def _certify(r) -> Optional[float]:
            """The valid lower bound this optimal solve certifies (or None)."""
            if r is None or r.status != "optimal" or r.x is None:
                return None
            tag = "declined"
            if self._backend == "auto":
                # HiGHS/POUNCE already returns a trustworthy optimum; keep the
                # legacy behaviour (no certificate is produced on that path).
                # A ``rigorous_only`` caller does not accept it.
                b: Optional[float] = None if self._rigorous_only else r.objective
                tag = "declined" if self._rigorous_only else "trusted_backend"
            elif r.safe_bound is not None:
                # The common pure-LP warm-simplex path: rigorous safe bound.
                b = r.safe_bound
                tag = "ns_safe_bound"
            elif milp._integrality is not None:
                # Integer-aware node bound (non-default ``node_bound_mode="milp"``):
                # the engine's own B&B dual bound is the valid lower bound here.
                b = r.bound
                tag = "milp_dual"
            elif self._nonlinear_cols and self._has_unbounded_nonlinear_col(milp):
                # A nonlinear-participating variable is still unbounded at this node,
                # so the McCormick/RLT envelope may be genuinely UNBOUNDED — and the
                # fast simplex can fabricate a finite "optimal" there (himmel16 with
                # RLT cuts). With no computable safe bound (free variable) we cannot
                # certify the vertex is not too high, so decline: report no bound and
                # let the driver branch, rather than trust a fabricated value that
                # would fathom the optimal region. (Pure-Rust replacement of the old
                # HiGHS unbounded-relaxation cross-check.)
                b = None
                tag = "declined"
            elif self._rigorous_only:
                # No computable safe bound and the caller wants only a certified
                # one: decline rather than take the vertex on trust (below).
                b = None
                tag = "declined"
            elif self._max_finite_magnitude(milp) <= _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE:
                # Pure-LP with a free variable but a bounded relaxation: trust the
                # internally-equilibrated, dual-feasibility-verified vertex objective
                # only when well-conditioned (mirrors the old guard's conditioning
                # gate — below it the vertex carries no meaningful drift).
                b = r.objective
                tag = "trusted_vertex"
            else:
                # Free variable AND ill-conditioned beyond where the fast simplex is
                # reliable, with no computable safe bound: decline (branch) rather
                # than risk a too-high vertex value (pure-Rust replacement of the old
                # too-high-optimal HiGHS cross-check).
                b = None
                tag = "declined"
            ok = b is not None and np.isfinite(b)
            BOUND_PROVENANCE[tag if ok else "declined"] += 1
            return b if ok else None

        bound = _certify(res)
        x_source = res
        if bound is None and _presep_res is not res:
            # Separation left the node uncertifiable (a valid cut flipped the warm
            # simplex on a wide box); fall back to the pre-separation certified bound
            # — still a valid lower bound on the separated system, so sound.
            presep_bound = _certify(_presep_res)
            if presep_bound is not None:
                bound, x_source = presep_bound, _presep_res

        # #1229: an ``optimal`` node whose certified bound lost most of its value
        # against the vertex objective (hda root: vertex −64675.25, NS bound −5.71e6
        # read off inaccurate duals). The #671 failure trigger above does not fire
        # on an ``optimal`` solve, so re-solve a row-filtered COPY and keep the
        # tighter certified bound. Sound: the filtered LP is a superset, so its
        # certified bound is valid, and ``max`` of two valid bounds is valid.
        # ``_certify`` still judges conditioning on the unfiltered ``milp``, which
        # only makes it more conservative. The node's own LP and ``x`` are untouched.
        if (
            bound is not None
            and _tuning().relax_row_filter
            and _tuning().relax_row_filter_loose_bound
            and x_source.objective is not None
            and np.isfinite(x_source.objective)
            and bound
            < x_source.objective - _LOOSE_BOUND_REL_GAP * max(1.0, abs(x_source.objective))
        ):
            from discopt._relax.milp_relaxation import _filter_unresolvable_rows

            _filtered = copy.copy(milp)
            _filtered._warm_basis = None
            if _filter_unresolvable_rows(_filtered) > 0:
                _filtered_bound = _certify(
                    _filtered.solve(time_limit=_remaining(), backend=self._backend)
                )
                if _filtered_bound is not None and _filtered_bound > bound:
                    bound = _filtered_bound

        if (
            (bound is None or not np.isfinite(bound))
            and res.status == "optimal"
            and milp._integrality is None
            and (
                (
                    self._nonlinear_cols
                    and self._has_unbounded_nonlinear_col(milp)
                    and free_column_lp_cert_enabled()
                )
                or declined_lp_cert_enabled()
            )
        ):
            # #1869 (b): every in-house certificate declined an LP with an unbounded
            # nonlinear column -- the NS safe bound needs every open column's reduced
            # cost on its safe side, and a floating dual rarely has it. The verified
            # HiGHS LP route does exactly that certification (#1729 dual scaling, the
            # rational ``exact_ns_bound``), so hand it this node LP.
            # #1941: ``DISCOPT_DECLINED_LP_CERT`` widens this to any declined LP
            # (ex14_1_7: a free *linear* column plus 1.77e9 aux bounds).
            # ``_objective_bound_valid`` is deliberately not consulted: it marks an
            # infinite or garbage-wide box floor, i.e. distrust of the in-house
            # simplex value or a sound-but-harmful bound, not an invalid LP, and the
            # verified route reports an unbounded LP as such.
            _vb, _vx = _verified_free_column_bound(milp, _remaining())
            if (
                _vb is not None
                and getattr(milp, "_objective_bound_valid", True) is False
                and _vb < -_OBJ_BOX_FLOOR_GARBAGE_CAP
            ):
                # The verified value is sound but as garbage-wide as the box floor the
                # relaxer already distrusts; reporting it pre-empts the rigorous
                # fallback (alphaBB / prereform interval) that the decline path below
                # leads to. Measured 2026-11-15 on nvs16 (#248): once the std-form
                # engine's equilibrated retry let this LP certify, the solve reported
                # -4.8e10 instead of a bound near the optimum 0.703125. Declining a
                # valid bound costs bound only, never soundness.
                _vb = None
            if _vb is not None:
                BOUND_PROVENANCE["verified_highs"] += 1
                return MccormickLPResult(
                    status="optimal", lower_bound=_vb, x=_vx[: self._n_orig].copy()
                )
        if bound is None or not np.isfinite(bound):
            # #961: the LP may have solved to optimality, yet every certification
            # route above declined (no NS safe bound; the vertex objective refused
            # by the unbounded-nonlinear-column / conditioning guards or invalidated
            # by ``_objective_bound_valid=False``). Passing ``res.status`` through
            # here returned ``status="optimal"`` with ``lower_bound=None`` — a
            # contract violation that read as a solved node with no bound. Report
            # the decline as its own non-fathoming status instead; every caller
            # gates on ``lower_bound``, so this only fixes the label, not behavior.
            #
            # #928: unless the round was cut short and still owns a rigorous box
            # floor — this is the exit the measurement above actually lands in (all
            # 16 lost cells reported ``uncertified``: a 0-row truncated relaxation
            # solves to LP optimality, and every certification route then declines
            # it for want of a safe bound). Reporting the floor is sound (see
            # ``_cut_short_floor``) and is the whole point of the round having run.
            if _cut_short_floor is not None:
                return MccormickLPResult(status="optimal", lower_bound=_cut_short_floor)
            return MccormickLPResult(status=_no_bound_status(res.status))
        x_orig = np.asarray(x_source.x)[: self._n_orig].copy()
        _out = MccormickLPResult(status="optimal", lower_bound=float(bound), x=x_orig)
        if want_marginals:
            # Cold-path node-LP marginals (Phase 2 / cert:T2.4a): take the
            # reduced costs + NS-safe bound from the PRE-separation direct warm-simplex
            # solve (``_presep_res``). That solve is a valid McCormick relaxation and
            # its ``(reduced_costs, safe_bound)`` are a mutually-consistent pair on the
            # original scale, so DBBT's ``gap = cutoff - safe_bound`` and ``d_j`` refer
            # to the same LP — sound (a weaker but valid reduction than post-separation
            # would give). Only the first ``n_orig`` STRUCTURAL columns are exported
            # (DBBT/RC-fixing tighten original variables; aux columns are branched by
            # the tree). ``None`` on any path that did not produce marginals
            # (equilibrated/generic/MILP-B&B, or a cut-changed column count) — DBBT
            # then no-ops, still sound. Pure side-channel: does not touch ``bound``.
            _rc = getattr(_presep_res, "reduced_costs", None)
            _sb = getattr(_presep_res, "safe_bound", None)
            if _rc is not None:
                _rc = np.asarray(_rc, dtype=np.float64)
                if _rc.shape[0] >= self._n_orig:
                    _out.reduced_costs = _rc[: self._n_orig]
                    _out.safe_bound = (
                        float(_sb) if _sb is not None and np.isfinite(_sb) else float(bound)
                    )
                    # #1397: carry the round-off scale of those same reduced costs.
                    # Absent (``None``) when the inner solve did not produce one, in
                    # which case a consumer must not trust a small ``d_j``.
                    _abs = getattr(_presep_res, "rc_absum", None)
                    if _abs is not None:
                        _abs = np.asarray(_abs, dtype=np.float64)
                        if _abs.shape[0] >= self._n_orig:
                            _out.rc_absum = _abs[: self._n_orig]
        # The bound of the LP is rounded to the safe side, by more the worse its duals are, and
        # can end below what the box alone proves, the bound of a round cut short above. Last:
        # the marginals belong to the bound of their own LP.
        _box = getattr(milp, "_objective_floor", None)
        if (
            _tuning().node_box_floor
            and milp._objective_bound_valid
            and _box is not None
            and _box > bound
        ):
            _out.lower_bound = float(_box)
        return _out

    def _has_unbounded_nonlinear_col(self, milp) -> bool:
        """True if any nonlinear-term original column has a non-finite bound.

        After the ``solve_at_node`` clamp, a variable that was effectively
        unbounded (``|bound| >= _RELAX_NUMERIC_CAP``) carries a true ``+/-inf``
        bound. A McCormick/RLT envelope over such a column is not a valid finite
        relaxation, so the LP is genuinely unbounded and the fast simplex's
        finite "optimal" cannot be trusted.
        """
        bounds = milp._bounds
        for col in self._nonlinear_cols:
            if col >= len(bounds):
                continue
            lo, hi = bounds[col]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                return True
        return False

    @staticmethod
    def _max_finite_magnitude(milp) -> float:
        """Largest finite magnitude across the LP's data (cost, rows, RHS, bounds).

        A cheap conditioning proxy used only on the rare free-variable LPs where
        the Neumaier–Shcherbina safe bound is not computable: below the threshold a
        dual-feasible optimal vertex carries no meaningful drift and is trusted;
        above it the bound is declined. Non-finite entries (the +/-inf bounds left
        by the clamp) are ignored.
        """
        import scipy.sparse as sp

        worst = 0.0
        A = milp._A_ub
        if A is not None:
            data = A.data if sp.issparse(A) else np.asarray(A).ravel()
            if np.size(data):
                fin = np.abs(data[np.isfinite(data)])
                if fin.size:
                    worst = max(worst, float(fin.max()))
        for arr in (milp._b_ub, milp._c):
            if arr is not None and np.size(arr):
                a = np.abs(np.asarray(arr, dtype=np.float64).ravel())
                fin = a[np.isfinite(a)]
                if fin.size:
                    worst = max(worst, float(fin.max()))
        for lo, hi in milp._bounds:
            for v in (lo, hi):
                if np.isfinite(v):
                    worst = max(worst, abs(float(v)))
        return worst

    def _separate_multilinear(self, milp, varmap, res, deadline):
        """Tighten products beyond the dense RLT cap by on-demand hull separation.

        For each multilinear/trilinear product with more factors than
        ``DISCOPT_MULTILINEAR_RLT_MAX`` (the dense-cut cap), repeatedly solve the
        relaxation, separate the convex/concave envelope cuts the current point
        violates (``multilinear_separation``), append them, and re-solve — up to
        a small round limit. Each cut is a valid supporting hyperplane, so the
        returned bound is always sound; a re-solve that is not ``optimal`` keeps the
        prior ``res`` (an exception is a defect and propagates, #1520).
        """
        if not _tuning().multilinear_separate:
            return res
        if res is None or res.status != "optimal" or res.x is None:
            return res
        # #1520: no except. The separator's rows are built in-house and ``milp.solve`` declines by
        # status (a non-optimal re-solve breaks the loop with the prior bound), so a raise is a
        # defect, not "no cut".
        import scipy.sparse as sp

        from discopt._relax.multilinear_separation import separate_multilinear_envelope

        cap = _tuning().multilinear_rlt_max
        n_total = len(milp._c)
        # Build (factor-columns, product-column) specs for over-cap products.
        specs: list[tuple[list[int], int]] = []
        for src in ("multilinear", "trilinear"):
            for term, prod_col in (varmap.get(src) or {}).items():
                cols = sorted(set(int(c) for c in term))
                if len(cols) > cap and len(cols) == len(set(term)):
                    specs.append((cols, int(prod_col)))
        if not specs:
            return res

        def _append(rows: list[np.ndarray], rhs: list[float]) -> None:
            R = np.asarray(rows, dtype=np.float64)
            b = np.asarray(rhs, dtype=np.float64)
            if milp._A_ub is None:
                milp._A_ub = R
                milp._b_ub = b
            elif sp.issparse(milp._A_ub):
                milp._A_ub = sp.vstack([milp._A_ub, sp.csr_matrix(R)], format="csr")
                milp._b_ub = np.concatenate([milp._b_ub, b])
            else:
                milp._A_ub = np.vstack([np.asarray(milp._A_ub), R])
                milp._b_ub = np.concatenate([np.asarray(milp._b_ub), b])

        for _round in range(8):
            # Stop separating once the node's wall-clock budget is spent;
            # each round costs a full MILP re-solve.
            if deadline is not None and time.perf_counter() >= deadline:
                break
            x = np.asarray(res.x, dtype=np.float64)
            rows: list[np.ndarray] = []
            rhs: list[float] = []
            for cols, prod_col in specs:
                lb = np.array([milp._bounds[c][0] for c in cols], dtype=np.float64)
                ub = np.array([milp._bounds[c][1] for c in cols], dtype=np.float64)
                xs = x[cols]
                ws = float(x[prod_col])
                for cut in separate_multilinear_envelope(lb, ub, xs, ws):
                    row = np.zeros(n_total)
                    if cut.sense == "under":
                        # w >= a.x + b  ->  a.x - w <= -b
                        for d, c in enumerate(cols):
                            row[c] += float(cut.a[d])
                        row[prod_col] += -1.0
                        rows.append(row)
                        rhs.append(-float(cut.b))
                    else:
                        # w <= a.x + b  ->  w - a.x <= b
                        for d, c in enumerate(cols):
                            row[c] += -float(cut.a[d])
                        row[prod_col] += 1.0
                        rows.append(row)
                        rhs.append(float(cut.b))
            if not rows:
                break
            _append(rows, rhs)
            _tl = (
                None
                if deadline is None
                else max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)
            )
            new_res = milp.solve(time_limit=_tl, backend=self._backend)
            if new_res.status != "optimal" or new_res.objective is None:
                break
            res = new_res
        return res

    def _separate_univariate_square(self, milp, varmap, res, deadline):
        """Tighten lifted univariate squares ``s = x**2`` by tangent separation.

        The static relaxation pins ``s`` with tangents only at the box endpoints
        (and 0), so deep inside a wide box the convex underestimator ``s >= x**2``
        is slack: on ex9_2_6 each ``s_i - 2 x_i`` is driven down to ~``-|box|``,
        giving a root LP bound of ~-200 against a true optimum of -1. Each round
        we add the *exact* supporting tangent at the current LP point ``x0``:
        ``s >= 2 x0 x - x0**2``. A tangent of a convex function is a global
        underestimator and every original point has ``s = x**2 >= 2 x0 x - x0**2``,
        so no feasible point is ever cut -- the bound stays sound at any round.
        A re-solve that is not ``optimal`` keeps the prior ``res`` (an exception is
        a defect and propagates, #1520).
        """
        if not _tuning().square_separate:
            return res
        if res is None or res.status != "optimal" or res.x is None:
            return res
        # #1520: no except. The separator's rows are built in-house and ``milp.solve`` declines by
        # status (a non-optimal re-solve breaks the loop with the prior bound), so a raise is a
        # defect, not "no cut".
        import scipy.sparse as sp

        monomial = varmap.get("monomial") or {}
        # (base_col, aux_col) for every lifted univariate square ``x**2``.
        specs: list[tuple[int, int]] = []
        for key, aux in monomial.items():
            base, power = key
            if int(power) == 2:
                specs.append((int(base), int(aux)))
        if not specs:
            return res
        n_total = len(milp._c)

        def _append(rows: list[np.ndarray], rhs: list[float]) -> None:
            R = np.asarray(rows, dtype=np.float64)
            b = np.asarray(rhs, dtype=np.float64)
            if milp._A_ub is None:
                milp._A_ub, milp._b_ub = R, b
            elif sp.issparse(milp._A_ub):
                milp._A_ub = sp.vstack([milp._A_ub, sp.csr_matrix(R)], format="csr")
                milp._b_ub = np.concatenate([milp._b_ub, b])
            else:
                milp._A_ub = np.vstack([np.asarray(milp._A_ub), R])
                milp._b_ub = np.concatenate([milp._b_ub, b])

        tol = 1e-7
        # Per-node univariate-square (``s = x**2``) tangent-separation loop: up
        # to 8 MILP re-solves adding valid tangent cuts. (The former
        # ``DISCOPT_SQUARE_COST_GATE`` cost-aware early-exit was default-OFF and
        # graduated-gated net-negative — removed in #581. This is the loop's
        # pre-THRU-3, shipped-default behaviour.)
        for _round in range(8):
            # Each round costs a full re-solve.
            if deadline is not None and time.perf_counter() >= deadline:
                break
            x = np.asarray(res.x, dtype=np.float64)
            rows: list[np.ndarray] = []
            rhs: list[float] = []
            for base, aux in specs:
                if base >= x.size or aux >= x.size:
                    continue
                x0 = float(x[base])
                s = float(x[aux])
                if not (np.isfinite(x0) and np.isfinite(s)):
                    continue
                # Conditioning guard (mirrors ``_separate_convex``): on a very
                # wide box the tangent ``s >= 2 x0 x - x0**2`` has coefficient
                # ``2 x0`` and intercept ``x0**2`` that blow up (``x0`` ~ 1e15
                # on st_miqp4's ``[0,1e15]`` square), and a cut with ~1e30
                # entries fools the fast simplex into an uncertifiable basis —
                # the node then reports no finite bound at all. Skip it; the
                # static envelope still bounds ``s`` and the relaxation stays
                # sound, just looser at this point (dropping a cut only loosens).
                if abs(x0) > _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE:
                    continue
                # Separate only where the convex underestimator is slack:
                # the LP put ``s`` below the true parabola at ``x0``.
                if x0 * x0 - s > tol * max(1.0, abs(x0 * x0)):
                    row = np.zeros(n_total)
                    row[base] += 2.0 * x0
                    row[aux] += -1.0
                    rows.append(row)
                    rhs.append(x0 * x0)
            if not rows:
                break
            _append(rows, rhs)
            _tl = (
                None
                if deadline is None
                else max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)
            )
            new_res = milp.solve(time_limit=_tl, backend=self._backend)
            if new_res.status != "optimal" or new_res.objective is None:
                break
            res = new_res
        return res

    def _record_singular_tangent_hits(self, rows, rhs, x) -> None:
        """Tally how many just-emitted singular-tangent rows BIND at the new optimum.

        #1119's entry experiment. The separator fires on the *operator* -- a
        ``sqrt``/``asin``/``acos``/``acosh``/fractional-power atom with a singular
        endpoint -- but what predicts payoff is whether the recovered facet actually
        constrains the LP. #1115's timing panel charged +25.6 % wall on ``eq6_1``
        and +54.2 % on ``maxmin``, the two instances that gain nothing and draw
        3-4x the rows, so the question is whether a binding-rate observable
        separates them from the instances that do gain.

        Every row here is a ``<=`` row, so its slack at the optimum is
        ``rhs - row @ x`` and it binds when that slack is ~0 -- measured against the
        solution of the LP the row was added to, the only point at which "did this
        row do anything" has an answer.

        Pure accounting: no row is dropped and no bound changes. A shape mismatch
        returns without recording rather than raising, because a stats mishap must
        not perturb a certificate -- but it also must not silently read as "nothing
        bound", which is why the panel asserts a non-zero row count before believing
        a binding fraction.
        """
        if x is None:
            return
        xv = np.asarray(x, dtype=np.float64)
        if xv.ndim != 1:
            return
        R = np.asarray(rows, dtype=np.float64)
        b = np.asarray(rhs, dtype=np.float64)
        if R.ndim != 2 or R.shape[0] != b.size or R.shape[1] != xv.size:
            return
        slack = b - R @ xv
        scale = _ST_BINDING_TOL * np.maximum(1.0, np.abs(b))
        hits = np.abs(slack) <= scale
        self._st_rows += int(hits.size)
        self._st_binding += int(np.count_nonzero(hits))
        self._st_recent.extend(bool(h) for h in hits)

    def singular_tangent_stats(self) -> dict:
        """The #1119 accounting, as a plain dict for panels and tests."""
        return {
            "nodes": self._st_nodes,
            "calls": self._st_calls,
            "specs": self._st_specs,
            "rounds": self._st_rounds,
            "rows": self._st_rows,
            "binding": self._st_binding,
            "binding_frac": (self._st_binding / self._st_rows) if self._st_rows else None,
            "recent_binding_frac": (
                (sum(self._st_recent) / len(self._st_recent)) if self._st_recent else None
            ),
            "obj_gain": self._st_obj_gain,
        }

    def _separate_singular_tangent(self, milp, varmap, res, deadline):
        """Recover a dropped vertical-tangent facet at the LP point (issue #1115).

        ``_emit_1d`` places tangents at ``lo``, the midpoint and ``hi``. Where ``f``
        is finite at an endpoint but ``f'`` diverges there — ``sqrt`` at ``t=0``,
        ``asin``/``acos`` at ``t=±1`` — no tangent row can be written and the
        envelope is left one-sided on that side (#1111).

        #1111 recovered the facet EAGERLY, at a fixed geometric anchor near the
        endpoint, on every node. That is measurably harmful: on ``tspn08`` the tree
        grows 135 → 191 nodes (+41 %) for a bound gain in the 11th digit, because a
        row that rarely binds still moves the LP vertex and therefore the branching
        choice. This places the same facet where the LP actually binds instead:

            concave:  w <= f(t0) + f'(t0)*(t - t0)
            convex:   w >= f(t0) + f'(t0)*(t - t0)

        with ``t0`` the current LP value of ``t = coeffs·x + const``, and only when
        that point is violated. A tangent of a concave (resp. convex) function is a
        global over- (under-) estimator wherever the curvature holds, and ``curv``
        was certified for the whole box, so no feasible point is ever cut — the
        bound stays sound at every round. A non-``optimal`` re-solve keeps the prior
        ``res`` (an exception is a defect and propagates, #1520).

        Inert unless ``SolverTuning.singular_tangent`` is on: the spec list is only
        populated then.
        """
        specs = varmap.get("singular_tangent_relaxations") or []
        if not specs:
            return res
        self._st_specs = max(self._st_specs, len(specs))
        if res is None or res.status != "optimal" or res.x is None:
            return res
        # Counted here rather than at the first emitted row, so "the separator ran
        # and emitted nothing" stays distinguishable from "the separator never ran".
        # #1119 records that on all three ``elec*`` instances the lazy arm
        # registered thousands of specs and the separator ran zero times, because
        # the separation chain is gated on ``if separate:`` upstream — conflating
        # the two would read as a 0 % binding rate on an instance that was never
        # asked a question.
        self._st_calls += 1
        # #1520: no except. The separator's rows are built in-house and ``milp.solve`` declines by
        # status (a non-optimal re-solve breaks the loop with the prior bound), so a raise is a
        # defect, not "no cut".
        import scipy.sparse as sp

        from discopt._relax.uniform_relax import _interior_tangent_point

        n_total = len(milp._c)

        def _append(rows: list[np.ndarray], rhs: list[float]) -> None:
            R = np.asarray(rows, dtype=np.float64)
            b = np.asarray(rhs, dtype=np.float64)
            if milp._A_ub is None:
                milp._A_ub, milp._b_ub = R, b
            elif sp.issparse(milp._A_ub):
                milp._A_ub = sp.vstack([milp._A_ub, sp.csr_matrix(R)], format="csr")
                milp._b_ub = np.concatenate([milp._b_ub, b])
            else:
                milp._A_ub = np.vstack([np.asarray(milp._A_ub), R])
                milp._b_ub = np.concatenate([milp._b_ub, b])

        tol = 1e-7
        for _round in range(8):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            x = np.asarray(res.x, dtype=np.float64)
            rows: list[np.ndarray] = []
            rhs: list[float] = []
            for s in specs:
                aux = s.aux_col
                if aux >= x.size:
                    continue
                wv = float(x[aux])
                if not np.isfinite(wv):
                    continue
                t0 = float(s.const)
                ok = True
                for j, c in s.coeffs.items():
                    if j >= x.size or not np.isfinite(x[j]):
                        ok = False
                        break
                    t0 += float(c) * float(x[j])
                if not ok or not np.isfinite(t0):
                    continue
                # The tangent is only a valid global estimator where the box's
                # certified curvature holds, i.e. for t in [lo, hi]. An LP point
                # a hair outside (simplex tolerance) is clamped back in rather
                # than extrapolated; a point far outside is skipped.
                if t0 < s.lo:
                    if s.lo - t0 > 1e-6 * max(1.0, abs(s.lo)):
                        continue
                    t0 = s.lo
                elif t0 > s.hi:
                    if t0 - s.hi > 1e-6 * max(1.0, abs(s.hi)):
                        continue
                    t0 = s.hi
                # ``ta`` is where the tangent TOUCHES the graph; ``t0`` is where
                # the LP sits. They coincide except at the singularity itself.
                ta = t0
                try:
                    g, gp = float(s.f(ta)), float(s.fp(ta))
                except (ValueError, ArithmeticError):
                    continue
                if not (np.isfinite(g) and np.isfinite(gp)):
                    # The LP point landed ON the vertical tangent, where no
                    # finite-slope facet exists — and this is exactly the point
                    # the dropped facet was supposed to cover, so skipping here
                    # would make the separator a no-op precisely where it is
                    # needed (measured: ``min 2x - sqrt(x)`` over ``[0,4]`` puts
                    # the LP vertex at ``t=0``). Fall back to #1111's
                    # conditioning-capped ladder anchor for the touch point; the
                    # violation test below still decides whether the row goes in,
                    # so this stays lazy — the facet appears only at nodes whose
                    # LP the static envelope actually fails to bound.
                    ta_l = _interior_tangent_point(s.f, s.fp, s.lo, s.hi, s.slope, s.edge)
                    if ta_l is None:
                        continue
                    ta = float(ta_l)
                    try:
                        g, gp = float(s.f(ta)), float(s.fp(ta))
                    except (ValueError, ArithmeticError):
                        continue
                    if not (np.isfinite(g) and np.isfinite(gp)):
                        continue
                # Conditioning guard, mirroring ``_separate_convex``: a cut whose
                # coefficients have blown up (the slope diverges as the LP point
                # approaches the singular endpoint) fools the fast simplex into an
                # uncertifiable basis. Dropping a cut only loosens, never unsounds.
                if abs(gp) > _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE:
                    continue
                if any(
                    abs(gp * float(c)) > _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE
                    for c in s.coeffs.values()
                ):
                    continue
                # Tangent line value AT THE LP POINT. When ``ta == t0`` this is
                # just ``g``; at the ladder fallback it is the extrapolation of
                # the anchor's tangent out to where the LP sits, which is what
                # decides violation.
                pred = g + gp * (t0 - ta)
                scale = tol * max(1.0, abs(pred))
                if s.sign > 0.0:
                    # convex: w >= g + gp*(t - ta)
                    #   -> sum(gp*c_j x_j) - w <= gp*ta - g - gp*const
                    if pred - wv > scale:
                        row = np.zeros(n_total)
                        for j, c in s.coeffs.items():
                            row[j] += gp * float(c)
                        row[aux] += -1.0
                        rows.append(row)
                        rhs.append(gp * ta - g - gp * float(s.const))
                else:
                    # concave: w <= g + gp*(t - ta)
                    #   -> w - sum(gp*c_j x_j) <= g - gp*ta + gp*const
                    if wv - pred > scale:
                        row = np.zeros(n_total)
                        for j, c in s.coeffs.items():
                            row[j] += -gp * float(c)
                        row[aux] += 1.0
                        rows.append(row)
                        rhs.append(g - gp * ta + gp * float(s.const))
            if not rows:
                break
            _append(rows, rhs)
            _prev_obj = res.objective
            _tl = (
                None
                if deadline is None
                else max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)
            )
            new_res = milp.solve(time_limit=_tl, backend=self._backend)
            if new_res.status != "optimal" or new_res.objective is None:
                break
            if _round == 0:
                self._st_nodes += 1
            self._st_rounds += 1
            self._record_singular_tangent_hits(rows, rhs, new_res.x)
            if _prev_obj is not None:
                # Minimisation form throughout the LP layer, so a tightening
                # RAISES the objective; record the gain with that sign so a
                # negative total is visible as the anomaly it would be.
                self._st_obj_gain += float(new_res.objective) - float(_prev_obj)
            res = new_res
        return res

    def _separate_convex(self, milp, varmap, res, deadline):
        """Tighten lifted convex/concave composite nodes by supporting-hyperplane
        separation at the LP point (issue #358 Phase 2).

        A convex subexpression ``g`` lifted to aux ``d`` (the #358 claimer) carries
        only a few static gradient cuts at fixed reference points, so deep inside
        the box ``d >= g(x)`` is slack. Each round add the EXACT supporting tangent
        at the current LP point ``x0``:

            convex:  d >= g(x0) + ∇g(x0)·(x − x0)
            concave: d <= g(x0) + ∇g(x0)·(x − x0)

        A tangent of a convex (resp. secant-free concave) function is a global
        under- (over-) estimator, so no feasible point is ever cut — the bound
        stays sound at every round. A tangent whose evaluation fails is skipped
        (reported once, #1520); a non-``optimal`` re-solve keeps the prior ``res``.
        """
        relaxations = varmap.get("composite_multivar_relaxations") or []
        specs = [
            r
            for r in relaxations
            if getattr(r, "value_fn", None) is not None
            and getattr(r, "grad_fn", None) is not None
            and r.idxs
        ]
        if not specs:
            return res
        if res is None or res.status != "optimal" or res.x is None:
            return res
        # #1520: no except. The separator's rows are built in-house and ``milp.solve`` declines by
        # status (a non-optimal re-solve breaks the loop with the prior bound), so a raise is a
        # defect, not "no cut".
        import scipy.sparse as sp

        # #75 Stage 2: import jax ONLY to marshal an argument for JAX-backed
        # tangent callables. Tape-backed ones take plain numpy and mark
        # themselves ``numpy_native``, so a fully tape-backed model must not
        # pay a jax import here -- this function was the last thing pulling
        # JAX onto an otherwise JAX-free separation path.
        _jnp = None
        if any(not getattr(r.value_fn, "numpy_native", False) for r in specs):
            from discopt._optional_jax import require_jax

            require_jax(
                "a JAX separation tangent (DISCOPT_SEPGRAD=jax or DISCOPT_ANALYTIC_SEPGRAD=1)"
            )
            import jax.numpy as _jnp_mod

            _jnp = _jnp_mod

        n_total = len(milp._c)
        n_orig = self._n_orig

        def _append(rows: list[np.ndarray], rhs: list[float]) -> None:
            R = np.asarray(rows, dtype=np.float64)
            b = np.asarray(rhs, dtype=np.float64)
            if milp._A_ub is None:
                milp._A_ub, milp._b_ub = R, b
            elif sp.issparse(milp._A_ub):
                milp._A_ub = sp.vstack([milp._A_ub, sp.csr_matrix(R)], format="csr")
                milp._b_ub = np.concatenate([milp._b_ub, b])
            else:
                milp._A_ub = np.vstack([np.asarray(milp._A_ub), R])
                milp._b_ub = np.concatenate([milp._b_ub, b])

        tol = 1e-7
        for _round in range(8):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            x = np.asarray(res.x, dtype=np.float64)
            xv = (
                np.asarray(x[:n_orig], dtype=np.float64)
                if _jnp is None
                else _jnp.asarray(x[:n_orig], dtype=_jnp.float64)
            )
            rows: list[np.ndarray] = []
            rhs: list[float] = []
            for r in specs:
                aux = r.aux_col
                if aux >= x.size:
                    continue
                d = float(x[aux])
                try:
                    _raw = r.value_fn(xv)
                    gval = float(_raw if _jnp is None else _jnp.reshape(_raw, ()))
                    grad = np.asarray(r.grad_fn(xv), dtype=np.float64).ravel()
                except Exception as exc:  # noqa: BLE001 - a missing cut is always safe
                    # #1520: kept as a sound fallback. ``value_fn``/``grad_fn`` run the
                    # POUNCE tape (native code) or the JAX opt-out on a subexpression of
                    # the user's model at an LP point; a failure there is external to
                    # this loop, and skipping the tangent only forgoes a cut (the static
                    # rows still bound ``d``). Reported, no longer silent.
                    from discopt._relax._fallback import warn_fallback_once

                    warn_fallback_once(
                        "composite OA cut evaluation (_separate_convex)",
                        exc,
                        "that composite's Kelley tangent is skipped at this point",
                    )
                    continue
                if not np.isfinite(gval) or not all(
                    j < grad.size and np.isfinite(grad[j]) for j in r.idxs
                ):
                    continue
                # Conditioning guard (#358): a cut whose coefficients have blown
                # up (steep gradient on a wide box) fools the fast simplex into a
                # garbage bound. Skip it — the static cuts still bound ``d`` and
                # the relaxation stays sound, just looser at this point.
                if any(abs(float(grad[j])) > _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE for j in r.idxs):
                    continue
                # ``slope·x0`` with x0 the LP point restricted to dependent cols.
                slope_dot_x0 = float(sum(float(grad[j]) * float(x[j]) for j in r.idxs))
                if r.curvature == "convex":
                    # slack iff the LP put d below g at x0; cut d >= g(x0)+∇g·(x−x0)
                    # i.e. ∇g·x − d <= ∇g·x0 − g(x0).
                    if gval - d > tol * max(1.0, abs(gval)):
                        row = np.zeros(n_total)
                        for j in r.idxs:
                            row[j] += float(grad[j])
                        row[aux] += -1.0
                        rows.append(row)
                        rhs.append(slope_dot_x0 - gval)
                else:  # concave: d <= g(x0)+∇g·(x−x0)  ->  −∇g·x + d <= g(x0)−∇g·x0
                    if d - gval > tol * max(1.0, abs(gval)):
                        row = np.zeros(n_total)
                        for j in r.idxs:
                            row[j] += -float(grad[j])
                        row[aux] += 1.0
                        rows.append(row)
                        rhs.append(gval - slope_dot_x0)
            if not rows:
                break
            _append(rows, rhs)
            _tl = (
                None
                if deadline is None
                else max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)
            )
            new_res = milp.solve(time_limit=_tl, backend=self._backend)
            if new_res.status != "optimal" or new_res.objective is None:
                break
            res = new_res
        return res

    def _g_convex_enabled(self) -> bool:
        """Cached read of the ``DISCOPT_G_CONVEX_CUTS`` flag (default OFF)."""
        v = getattr(self, "_gconv_flag", None)
        if v is None:
            # #1520: no except. ``g_convex_cuts_enabled`` reads an env flag; no failure mode.
            from discopt._relax.convexity.g_convex_inject import g_convex_cuts_enabled

            v = bool(g_convex_cuts_enabled())
            self._gconv_flag = v
        return v

    def _gconv_candidate_constraints(self):
        """Cache of inequality constraints eligible for G-convex separation.

        Scalar-variable models only (so the flat gradient maps 1:1 onto the
        first ``n_orig`` LP columns); ``<=`` / ``>=`` inequalities with a
        nonlinear body. Computed once and memoised on ``self``. Returns
        ``None`` when the model is out of scope (any array variable), which
        disables the separator entirely.
        """
        cached = getattr(self, "_gconv_cands", False)
        if cached is not False:
            return cached
        from discopt.modeling.core import Constraint

        variables = list(self._model._variables)
        if any(v.size != 1 for v in variables) or len(variables) != self._n_orig:
            self._gconv_cands = None
            return None
        cands = []
        for c in self._model._constraints:
            if isinstance(c, Constraint) and c.sense in ("<=", ">="):
                cands.append(c)
        self._gconv_cands = cands
        return cands

    def _separate_g_convex(self, milp, res, node_lb, node_ub, deadline):
        """Per-node **box-local** G-convexity transformation cuts (#181).

        For each candidate inequality whose body is certified G-convex on THIS
        node box, add the rigorous transformation cut ``g·x ≤ rhs`` (see
        :func:`rigorous_g_convex_cut_coeffs`) as a local row of the node LP, then
        re-solve. The cut is valid only on the node box, so — unlike the
        globally-valid square/convex/PSD/RLT tangents — it must NEVER enter the
        inheritable root pool. The caller guarantees this by invoking this method
        only when ``out_cuts is None`` (a regular node solve, never a
        pool-capture solve); the box-local rows are used for this one solve and
        discarded with the per-node ``milp``.

        Sound no-op on abstention (no certificate, no candidate, a non-``optimal``
        re-solve); an exception is a defect and propagates (#1520).
        """
        # #1520: no except. in-package imports; no failure mode.
        import scipy.sparse as sp

        from discopt._relax.convexity.g_convex_inject import rigorous_g_convex_cut_coeffs
        from discopt._relax.convexity.g_convexity import certify_g_convex
        from discopt._relax.convexity.interval import Interval

        cands = self._gconv_candidate_constraints()
        if not cands:
            return res
        if res is None or res.status != "optimal" or res.x is None:
            return res

        variables = list(self._model._variables)
        lb = np.asarray(node_lb, dtype=np.float64).ravel()
        ub = np.asarray(node_ub, dtype=np.float64).ravel()
        n_orig = self._n_orig
        if lb.size < n_orig or ub.size < n_orig:
            return res
        box = {v: Interval(np.array([lb[i]]), np.array([ub[i]])) for i, v in enumerate(variables)}
        x = np.asarray(res.x, dtype=np.float64).ravel()
        x0 = np.clip(x[:n_orig], lb[:n_orig], ub[:n_orig])
        n_total = len(milp._c)

        def _append(rows, rhs):
            R = np.asarray(rows, dtype=np.float64)
            b = np.asarray(rhs, dtype=np.float64)
            if milp._A_ub is None:
                milp._A_ub, milp._b_ub = R, b
            elif sp.issparse(milp._A_ub):
                milp._A_ub = sp.vstack([milp._A_ub, sp.csr_matrix(R)], format="csr")
                milp._b_ub = np.concatenate([milp._b_ub, b])
            else:
                milp._A_ub = np.vstack([np.asarray(milp._A_ub), R])
                milp._b_ub = np.concatenate([milp._b_ub, b])

        rows, rhs = [], []
        for c in cands[:_GCONV_MAX_CONSTRAINTS]:
            phi = c.body if c.sense == "<=" else -c.body
            # #1520: no except. ``certify_g_convex`` abstains with ``None`` (it absorbs
            # ``interval_hessian``'s documented ``ValueError`` itself); a raise is a defect.
            cert = certify_g_convex(phi, self._model, box=box)
            if cert is None or cert.kind != "g_convex" or not (cert.rho > 0.0):
                continue
            coeffs = rigorous_g_convex_cut_coeffs(self._model, phi, float(cert.rho), x0, box)
            if coeffs is None:
                continue
            g, b_rhs = coeffs
            g = np.asarray(g, dtype=np.float64).ravel()
            if g.size < n_orig or not np.all(np.isfinite(g)):
                continue
            # Skip a cut already satisfied with slack at the LP point (adds no
            # separation) and any ill-conditioned blow-up.
            if float(np.dot(g[:n_orig], x0)) <= b_rhs - 1e-9:
                continue
            if np.any(np.abs(g[:n_orig]) > _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE):
                continue
            row = np.zeros(n_total)
            row[:n_orig] = g[:n_orig]
            rows.append(row)
            rhs.append(float(b_rhs))
        if not rows:
            return res
        _append(rows, rhs)
        _tl = (
            None
            if deadline is None
            else max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)
        )
        new_res = milp.solve(time_limit=_tl, backend=self._backend)
        if new_res.status != "optimal" or new_res.objective is None:
            return res
        return new_res

    def _separate_rlt(self, milp, varmap, res, deadline):
        """Separate targeted RLT (constraint-factor x bound-factor) cuts.

        For each linear constraint ``a^T x <= b`` and variable bound factor
        ``x_j - l >= 0`` / ``u - x_j >= 0``, the product ``(b - a^T x)(factor)``
        is non-negative; linearized over the lifted columns it is a valid cut.
        Separates only violated ones (targeted) and re-solves. Each cut is valid
        for every feasible point, so the bound only tightens; a non-``optimal``
        re-solve keeps the prior ``res``. Off unless ``rlt_cuts=True``.
        """
        if not self._rlt_cuts:
            return res
        if res is None or res.status != "optimal" or res.x is None:
            return res
        # #1520: no except. The separator's rows are built in-house and ``milp.solve`` declines by
        # status (a non-optimal re-solve breaks the loop with the prior bound), so a raise is a
        # defect, not "no cut".
        import scipy.sparse as sp

        from discopt._relax.milp_relaxation import _linear_constraint_forms
        from discopt._relax.rlt_cuts import rlt_constraint_bound_cut

        forms = _linear_constraint_forms(self._model, self._n_orig)
        if not forms:
            return res
        n_total = len(milp._c)
        bounds = milp._bounds  # original-variable bounds live in cols 0..n_orig-1
        max_cuts_per_round = 128

        def _append(rows: list[np.ndarray], rhs: list[float]) -> None:
            R = np.asarray(rows, dtype=np.float64)
            bb = np.asarray(rhs, dtype=np.float64)
            if milp._A_ub is None:
                milp._A_ub, milp._b_ub = R, bb
            elif sp.issparse(milp._A_ub):
                milp._A_ub = sp.vstack([milp._A_ub, sp.csr_matrix(R)], format="csr")
                milp._b_ub = np.concatenate([milp._b_ub, bb])
            else:
                milp._A_ub = np.vstack([np.asarray(milp._A_ub), R])
                milp._b_ub = np.concatenate([milp._b_ub, bb])

        for _round in range(6):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            x = np.asarray(res.x, dtype=np.float64)
            rows: list[np.ndarray] = []
            rhs: list[float] = []
            for coeff, const in forms:
                # coeff . x + const <= 0  ==>  a^T x <= b with a=coeff, b=-const.
                a = {i: float(coeff[i]) for i in range(self._n_orig) if coeff[i] != 0.0}
                if not a:
                    continue
                b = -float(const)
                for j in range(self._n_orig):
                    if j >= len(bounds):
                        break
                    lo, hi = bounds[j]
                    for lower, bnd in ((True, lo), (False, hi)):
                        if not np.isfinite(bnd):
                            continue
                        cut = rlt_constraint_bound_cut(
                            a, b, j, float(bnd), lower, varmap, x, n_total
                        )
                        if cut is not None:
                            rows.append(cut.coeffs)
                            rhs.append(cut.rhs)
                            if len(rows) >= max_cuts_per_round:
                                break
                    if len(rows) >= max_cuts_per_round:
                        break
                if len(rows) >= max_cuts_per_round:
                    break
            if not rows:
                break
            # cut is ``coeffs . z >= rhs`` -> ``(-coeffs) . z <= -rhs``.
            _append([-r for r in rows], [-v for v in rhs])
            _tl = (
                None
                if deadline is None
                else max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)
            )
            new_res = milp.solve(time_limit=_tl, backend=self._backend)
            if new_res.status != "optimal" or new_res.objective is None:
                break
            res = new_res
        return res

    def _separate_psd(self, milp, varmap, res, deadline, max_rounds: int = 8):
        """Separate moment (PSD) cuts on the lifted relaxation at the LP point.

        Enforces ``M = [[1, x^T], [x, X]] >= 0`` over cliques of variables whose
        pairwise products and squares are all lifted. Each separated cut
        ``v^T M v >= 0`` is valid for every feasible point (``X = x x^T`` makes
        ``M`` rank-1 PSD), so the bound only tightens; a non-``optimal`` re-solve
        keeps the prior ``res``. Off unless ``psd_cuts=True``.

        The spectral cutting plane converges to the Shor SDP bound only with many
        rounds (each adds a few eigenvector cuts), so ``max_rounds`` is large for a
        one-shot *root* separation (P2): on nvs17 ~150 rounds reaches -1221 (Shor
        is -1104.7) in ~1.4 s, vs -2453 at the old 8-round cap. Per-node callers
        keep the small default and instead inherit the root pool.
        """
        if not self._psd_cuts:
            return res
        if res is None or res.status != "optimal" or res.x is None:
            return res
        # #1520: no except. The separator's rows are built in-house and ``milp.solve`` declines by
        # status (a non-optimal re-solve breaks the loop with the prior bound), so a raise is a
        # defect, not "no cut".
        import scipy.sparse as sp

        from discopt._relax.psd_cuts import separate_psd_cuts_on_relaxation

        n_total = len(milp._c)

        def _append(rows: list[np.ndarray], rhs: list[float]) -> None:
            R = np.asarray(rows, dtype=np.float64)
            b = np.asarray(rhs, dtype=np.float64)
            if milp._A_ub is None:
                milp._A_ub, milp._b_ub = R, b
            elif sp.issparse(milp._A_ub):
                milp._A_ub = sp.vstack([milp._A_ub, sp.csr_matrix(R)], format="csr")
                milp._b_ub = np.concatenate([milp._b_ub, b])
            else:
                milp._A_ub = np.vstack([np.asarray(milp._A_ub), R])
                milp._b_ub = np.concatenate([milp._b_ub, b])

        # Cost-aware gate (THRU-2a, DISCOPT_PSD_COST_GATE, default OFF). PSD
        # separation dominates the QCQP node wall (~60% on nvs17/19/24) while
        # the certified bound is set by McCormick+RLT and recovered by branching
        # when PSD is absent, so unbudgeted PSD starves the tree search. When on,
        # cap this node's PSD wall to ``budget × base_solve_wall`` and abandon on
        # per-round diminishing returns. SOUND: dropping cuts can only loosen the
        # relaxation — never cut a feasible point or cross the optimum. Keying is
        # purely on observed per-node cost/bound-delta (§0.2, general). The gate
        # only ever *shortens* the loop, so the default (gate-off) path below is
        # bit-identical to the pre-THRU-2a code.
        _tun = _tuning()
        _gate = _tun.psd_cost_gate
        _gate_budget = _tun.psd_cost_gate_budget
        _gate_tau = _tun.psd_cost_gate_tau
        _psd_t0 = time.perf_counter()
        _base_solve_wall: Optional[float] = None
        _psd_stop = "max_rounds"
        _psd_rounds = 0
        for _round in range(max_rounds):
            if deadline is not None and time.perf_counter() >= deadline:
                _psd_stop = "deadline"
                break
            if (
                _gate
                and _base_solve_wall is not None
                and (time.perf_counter() - _psd_t0) > _gate_budget * _base_solve_wall
            ):
                # Per-node PSD wall budget spent — stop feeding the search.
                # #912 instrumentation: this criterion compares one measured
                # wall against another, so which round it fires on is a
                # function of machine speed — and unlike the primal
                # heuristics this loop moves the node's DUAL BOUND. The log
                # line records whether a node was decided by it or by the
                # deterministic diminishing-returns test.
                _psd_stop = "wall_gate"
                break
            if self._binary_cols_cache is None:
                from discopt._relax.model_utils import binary_flat_cols

                self._binary_cols_cache = binary_flat_cols(self._model)
            cuts = separate_psd_cuts_on_relaxation(
                varmap,
                np.asarray(res.x, dtype=np.float64),
                n_total,
                binary_vars=self._binary_cols_cache,
            )
            if not cuts:
                _psd_stop = "no_cuts"
                break
            _psd_rounds += 1
            _lb_before = res.objective if _gate else None
            # ``coeffs . z >= rhs``  ->  ``(-coeffs) . z <= -rhs`` for A_ub<=b_ub.
            _append([-c.coeffs for c in cuts], [-c.rhs for c in cuts])
            _tl = (
                None
                if deadline is None
                else max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)
            )
            _solve_t0 = time.perf_counter()
            new_res = milp.solve(time_limit=_tl, backend=self._backend)
            if _gate and _base_solve_wall is None:
                _base_solve_wall = max(time.perf_counter() - _solve_t0, 1e-4)
            if new_res.status != "optimal" or new_res.objective is None:
                _psd_stop = "lp_status"
                break
            res = new_res
            if _gate and _lb_before is not None:
                _delta = new_res.objective - _lb_before
                if _delta <= _gate_tau * (1.0 + abs(_lb_before)):
                    # Diminishing returns — abandon the remaining PSD rounds.
                    _psd_stop = "tau"
                    break
        logger.debug("psd_cut_loop: rounds=%d stopped_on=%s", _psd_rounds, _psd_stop)
        return res

    def _separate_edge_concave(self, milp, varmap, res, deadline):
        """Tighten edge-concave/edge-convex quadratic blocks by hull separation.

        Each block's vertex-hull supporting hyperplane gives a valid cut on the
        existing ``x_i^2`` / ``x_i x_j`` auxiliary columns (no lifting). Sound at
        any round; a non-``optimal`` re-solve keeps the prior ``res``.
        """
        if not _tuning().edge_concave:
            return res
        if res is None or res.status != "optimal" or res.x is None:
            return res
        # #1520: no except. The separator's rows are built in-house and ``milp.solve`` declines by
        # status (a non-optimal re-solve breaks the loop with the prior bound), so a raise is a
        # defect, not "no cut".
        import scipy.sparse as sp

        from discopt._relax.edge_concave import (
            collect_edge_concave_quadratics,
            separate_edge_concave_quadratic,
        )

        if getattr(self, "_ec_blocks", None) is None:
            self._ec_blocks = collect_edge_concave_quadratics(self._model)
        blocks = self._ec_blocks
        if not blocks:
            return res

        bilinear = varmap.get("bilinear") or {}
        monomial = varmap.get("monomial") or {}
        n_total = len(milp._c)
        lb = np.array([b[0] for b in milp._bounds], dtype=np.float64)
        ub = np.array([b[1] for b in milp._bounds], dtype=np.float64)

        # Resolve each block's aux columns once; drop blocks missing any aux.
        specs = []
        for blk in blocks:
            cols_sq = {}
            cols_bl = {}
            ok = True
            for i in blk.sq:
                col = monomial.get((i, 2))
                if col is None:
                    ok = False
                    break
                cols_sq[i] = col
            if ok:
                for key in blk.bilin:
                    col = bilinear.get(key)
                    if col is None:
                        ok = False
                        break
                    cols_bl[key] = col
            if ok:
                specs.append((blk, cols_sq, cols_bl))
        if not specs:
            return res

        def _append(rows, rhs):
            R = np.asarray(rows, dtype=np.float64)
            b = np.asarray(rhs, dtype=np.float64)
            if milp._A_ub is None:
                milp._A_ub, milp._b_ub = R, b
            elif sp.issparse(milp._A_ub):
                milp._A_ub = sp.vstack([milp._A_ub, sp.csr_matrix(R)], format="csr")
                milp._b_ub = np.concatenate([milp._b_ub, b])
            else:
                milp._A_ub = np.vstack([np.asarray(milp._A_ub), R])
                milp._b_ub = np.concatenate([np.asarray(milp._b_ub), b])

        for _round in range(6):
            # Stop separating once the node's wall-clock budget is spent;
            # each round costs a full MILP re-solve.
            if deadline is not None and time.perf_counter() >= deadline:
                break
            x = np.asarray(res.x, dtype=np.float64)
            rows, rhs = [], []
            for blk, cols_sq, cols_bl in specs:
                vi = list(blk.var_idxs)
                blk_lb = lb[vi]
                blk_ub = ub[vi]
                x_star = x[vi]
                q_star = blk.const
                for i, coeff in blk.sq.items():
                    q_star += coeff * x[cols_sq[i]]
                for key, coeff in blk.bilin.items():
                    q_star += coeff * x[cols_bl[key]]
                for i, coeff in blk.lin.items():
                    q_star += coeff * x[i]
                cut = separate_edge_concave_quadratic(blk, blk_lb, blk_ub, x_star, q_star)
                if cut is None:
                    continue
                A, B = cut
                row = np.zeros(n_total)
                if blk.sense == "under":
                    # q >= A.x + B  ->  A.x - q <= -B
                    for d, v in enumerate(vi):
                        row[v] += float(A[d])
                    for i, coeff in blk.sq.items():
                        row[cols_sq[i]] += -coeff
                    for key, coeff in blk.bilin.items():
                        row[cols_bl[key]] += -coeff
                    for i, coeff in blk.lin.items():
                        row[i] += -coeff
                    rows.append(row)
                    rhs.append(blk.const - float(B))
                else:
                    # q <= A.x + B  ->  q - A.x <= B
                    for i, coeff in blk.sq.items():
                        row[cols_sq[i]] += coeff
                    for key, coeff in blk.bilin.items():
                        row[cols_bl[key]] += coeff
                    for i, coeff in blk.lin.items():
                        row[i] += coeff
                    for d, v in enumerate(vi):
                        row[v] += -float(A[d])
                    rows.append(row)
                    rhs.append(float(B) - blk.const)
            if not rows:
                break
            _append(rows, rhs)
            _tl = (
                None
                if deadline is None
                else max(deadline - time.perf_counter(), _SOLVE_DEADLINE_FLOOR_S)
            )
            new_res = milp.solve(time_limit=_tl, backend=self._backend)
            if new_res.status != "optimal" or new_res.objective is None:
                break
            res = new_res
        return res
