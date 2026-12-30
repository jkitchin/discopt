"""Uniform factorable relaxation engine (issue #632).

One entry point — :func:`build_uniform_relaxation` — that relaxes *every* atom
class of the R1.1 canonical DAG (``canonical_expr.atomize`` taxonomy) soundly and
uniformly, composing via the auxiliary-variable method (AVM). The federation
cutover (``docs/dev/factorable-capability-blueprint.md``) is complete: this engine
**IS the default relaxation** — ``build_milp_relaxation`` (``milp_relaxation.py``)
unconditionally delegates every default build to :func:`build_uniform_relaxation`,
so this module is the load-bearing per-node certificate path (in-house Rust
simplex), not an alongside experiment. No new ``DISCOPT_*`` runtime flag is added:
the delegation is unconditional. The full-panel correctness gate (``global50``,
``cert0``) is green on this path (``incorrect_count = 0``).

The pipeline (blueprint §3.1)::

    relax(canonical_dag, box) =
        dag   = canonicalize(model)                    # R1.1
        walk each root (objective + constraint bodies) bottom-up:
            for every nonlinear CNode:
                w         = new aux column
                [lo, hi]  = SOUND interval enclosure of the node over the box
                            (AVM: inner-atom bounds flow into the outer envelope)
                rows      = ENVELOPE_LIBRARY[kind](ctx, node, w)   # sound O.A.
        assemble the LP (c, A_ub, b_ub, bounds, integrality) in the SAME shape as
        build_milp_relaxation so it is directly comparable.

Coverage is **0 fallbacks by construction** (blueprint §3.5): every canonical node
is exactly one of the ``atomize`` kinds; each kind has a builder; and the *floor*
every builder guarantees is the sound interval box on the aux column
(``lo <= w <= hi``) — a valid outer relaxation that never cuts a feasible point.
On top of that floor each builder adds tighter sound rows (secant/tangent for a
definite-curvature 1-D atom, McCormick for a product, facets for min/max). There
is therefore no atom for which the objective drops to the separable feasibility
fallback; the "could not linearize the objective" path cannot fire.

Soundness (blueprint §3.4, CLAUDE.md §Development Philosophy) is **absolute and by
construction**: every row a builder emits is a proven valid inequality for the
lifted point ``(x, w=f(x))`` at every feasible ``x`` over the aux box. Each builder
documents its soundness argument inline. Where a class is not yet tightened to its
exact envelope (sign-straddling odd powers, wide multilinear boxes, general
``callN``), the builder emits the sound interval floor (plus any partial tightening)
and is reported ``loose-but-sound`` — never unsound, never a fallback.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import itertools
import logging
import math
import os
import sys
import time
from typing import Any, Callable, Iterable, Optional, cast

import numpy as np

from discopt._relax import _directed
from discopt._relax._directed import div_up, lib_down, lib_up, next_down, next_up
from discopt._relax.canonical_expr import (
    _RECONSTRUCT_FOLD_WIDTH,
    ABORT_POLL_STRIDE,
    CanonicalDAG,
    CNode,
    RelaxationBuildAborted,
    canonicalize,
    is_affine,
    reconstruct,
)
from discopt._relax.convexity.interval import Interval, mul_scalar_floats
from discopt._relax.convexity.interval_eval import evaluate_interval
from discopt._relax.function_domains import (
    affine_domain_rows,
    domain_clip_enabled,
    function_domains_enabled,
)
from discopt._relax.milp_relaxation import (
    MilpRelaxationModel,
    _expression_lower_bound_for_lift,
    _flat_variable_types,
    _integer_domain_values,
    _linearize_affine_expr_sparse,
)
from discopt._relax.model_utils import flat_variable_bounds
from discopt._relax.outward_rounding import (
    envelope_1d_slack,
    outward_rounding_enabled,
    relaxed_rhs,
)
from discopt._rust import PyRowBuffer
from discopt.modeling.core import (
    Expression,
    IndexExpression,
    Model,
    ObjectiveSense,
    UnaryOp,
    Variable,
)

logger = logging.getLogger(__name__)

#: Warn once per process that `DISCOPT_ANALYTIC_SEPGRAD=1` is preempting the
#: graduated tape default, not once per node (`_compiled` runs per B&B node).
_analytic_sepgrad_preempt_warned = False

#: Nodes whose expression the tape could not lower. Such a node abstains from the
#: composite-convex lift and keeps its ordinary term-by-term decomposition, which
#: is sound but possibly looser; it does NOT fall through to JAX (#75). See the
#: comment at the abstention site for why abstaining is sound.
#:
#: Counted and warned once so that the weakening is never silent. Not observed to
#: fire on any instance measured: 66 in-repo plus 139 off-corpus MINLPLib
#: instances, and 734 lift-node compiles at the real call site with 100% tape
#: coverage. A nonzero count here is therefore news.
_tape_unlowerable_nodes = 0
_tape_unlowerable_warned = False

__all__ = [
    "LinForm",
    "Envelope",
    "UniformRelaxation",
    "ENVELOPE_LIBRARY",
    "RelaxationBuildAborted",
    "build_uniform_relaxation",
    "relaxation_report",
]


# Defined beside the canonicalizer (the lowest layer that polls an abort
# deadline) and re-exported: one exception type for the whole build.
_ABORT_POLL_STRIDE = ABORT_POLL_STRIDE

# A finite endpoint magnitude beyond which we treat a bound as "not usable" for a
# tangent/secant/McCormick row (an infinite or astronomically large coefficient
# would be numerically meaningless and can inject spurious constraints). The aux
# interval floor still applies, so dropping such a row only loosens — never
# unsound.
_BIG = 1e19
# Below this box width a secant/tangent construction divides by ~0; the aux
# interval floor already pins the (near-degenerate) column, so we skip.
_MIN_WIDTH = 1e-12
# Max distinct integer values a finite-domain trig-square selector table may
# enumerate (issue #640 Bucket 1); larger domains keep the loose double-lift.
_MAX_FINITE_DOMAIN_TRIG_TABLE_VALUES = 256


def _finite(*vals: float) -> bool:
    return all(math.isfinite(v) and abs(v) < _BIG for v in vals)


# --------------------------------------------------------------------------- #
# LinForm — an affine expression over the relaxation's columns
# --------------------------------------------------------------------------- #
def perspective_oa_enabled() -> bool:
    """``DISCOPT_PERSPECTIVE_OA`` (#1662): prove perspective composites for OA cuts.

    With it ON, the convex-lift certificate (``_Builder._dcp``) runs the
    perspective-composite rule (``convexity.rules._classify_perspective_composite``,
    #1617 C-12b) inside :func:`~discopt._relax.convexity.rules.perspective_proof_scope`,
    so a proven-convex GDP hull row ``yhat*g(v/yhat) - eps*g(0)*(1-y)`` is lifted
    and outer-approximated by gradient cuts in the spatial tree instead of being
    McCormick-relaxed factor by factor. Only the node relaxation sees the proof:
    ``classify_model`` and the NLP-BB route switch do not, which is what kept
    ``DISCOPT_PERSPECTIVE_COMPOSITE`` default-OFF, and neither do the OBBT/DBBT
    relaxations (:func:`perspective_oa_suppressed`). Read at call time.

    Default ON since #1662's CLAUDE.md section 5 panel: cert-clean on the 66-instance
    corpus (404 bound checks, 102/102 certified both arms) and on 7 ``*hfsg``
    instances at 300 s, where no bound got looser, the root bound tightened on 5
    of 7 and the final bound on 2 (``rsyn0830m03hfsg`` 4333.8 -> 1581.5, optimum
    1543.06), and every incumbent the flag produced passed ``verify_point``.
    ``DISCOPT_PERSPECTIVE_OA=0`` restores the McCormick path; see
    ``docs/dev/flag-retirement-audit.md``.
    """
    return os.environ.get("DISCOPT_PERSPECTIVE_OA", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def dcp_exact_quadratic_enabled() -> bool:
    """``DISCOPT_DCP_EXACT_QUADRATIC`` (#2487): prove a quadratic node's curvature by
    its constant Hessian before the DCP rule walk in ``_Builder._dcp``.

    Default ON. A definite constant Hessian proves global convexity (concavity),
    which is exactly the DCP verdict, with ``eigvalsh`` and a round-off margin
    (``convex_tangent_rows._positive_definite_with_margin``). Measured on
    ``pedigree_ex485``: the walk of its 485-column row took 5.4 s of a 30 s solve's
    relaxation build, uninterruptibly, overrunning the heuristics-first phase's
    budget; the proof takes ~0.03 s. It can also prove a quadratic the rule walk
    leaves UNKNOWN, which adds a sound composite lift. ``=0`` restores the walk
    alone (an opt-out for the shipped default, for A/B). Read at call time.
    """
    return os.environ.get("DISCOPT_DCP_EXACT_QUADRATIC", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


#: #1662: set while a bound-tightening pass (root/node OBBT, DBBT) builds its
#: relaxation. The perspective OA rows then stay out of that relaxation, so the
#: flag changes only the node LP and the tightening passes see exactly the OFF
#: relaxation -- their budgets, candidate filters and results are the OFF ones.
_PERSPECTIVE_OA_SUPPRESSED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "discopt_perspective_oa_suppressed", default=False
)


@contextlib.contextmanager
def perspective_oa_suppressed():
    """Build relaxations inside this block as if ``DISCOPT_PERSPECTIVE_OA`` were OFF.

    #1662: with the OA rows in the OBBT relaxation, each OBBT LP is larger, the
    sweep's time budget covers fewer of them, and its LP solutions -- hence its
    candidate filtering -- differ. On ``casctanks`` that left x121..x128 untightened
    (ub 1.4 instead of 1.066) and the root bound looser than OFF (6.041 vs 6.068).
    Bound tightening is a separate lever from the node bound; keeping it on the OFF
    relaxation makes the flag add rows to the node LP and change nothing else.
    """
    token = _PERSPECTIVE_OA_SUPPRESSED.set(True)
    try:
        yield
    finally:
        _PERSPECTIVE_OA_SUPPRESSED.reset(token)


def _perspective_oa_active() -> bool:
    """The flag is ON and no bound-tightening pass has suppressed it."""
    return perspective_oa_enabled() and not _PERSPECTIVE_OA_SUPPRESSED.get()


def convex_lift_vertex_enclosure_enabled() -> bool:
    """``DISCOPT_CONVEX_LIFT_VERTEX_ENCLOSURE`` (#1678 II.7): curvature-based aux box.

    ``_Builder._try_convex_lift`` sizes the lifted aux column from the node's
    natural interval enclosure and declines the lift when that enclosure is
    non-finite or exceeds the #358 conditioning magnitude. For a GDP hull row
    ``yhat*g(v/yhat)`` the natural enclosure is the dependency-problem product
    ``[eps, 1] * [0, v_ub/eps]`` -- about ``2e10`` for a true range of a few
    hundred -- so at the ROOT box (``y`` free) the proven-convex row was never
    lifted, the root LP carried no perspective OA, and ``root_bound`` stayed at
    the McCormick value while the children (``y`` fixed) were lifted.

    With the flag ON, a node the guard would decline, whose curvature is
    already certified over the box and whose support has at most
    ``_VERTEX_ENCLOSURE_MAX_VARS`` variables, gets the enclosure its curvature
    implies: a convex function attains its maximum over a box at a vertex, and
    lies above its tangent at the box centre, whose minimum over the box is
    closed-form (concave: mirrored). Both sides are widened by an outward margin
    and intersected with the natural enclosure. If the refined range still fails
    the guard the lift is declined as before. The refined range gates the lift
    and bounds a fresh aux; when the decomposition already collapsed to a single
    aux (the hull product does), that aux keeps the bounds it was built with,
    which are exactly the OFF relaxation's -- the lift then only ADDS the OA rows.
    Bound-tightening passes (:func:`perspective_oa_suppressed`) keep the old
    enclosure, so OBBT/DBBT see the unchanged relaxation. Read at call time.

    **Graduated 2026-10-10 (#1678): default ON**, ``=0`` restores the natural
    enclosure. §5 panel (``issue1678_vertex_enclosure_panel.py``, 30 s, OFF/ON
    interleaved, fresh subprocess per arm; 1017 executed checks, 0 violations):
    30 convex GDPs under ``gdp_method="hull"`` (big-M oracle) certified 30/30 both
    arms, synthesis family root tighter on 18/18 and nodes 148 -> 54 (fewer on 17,
    none more), placement family identical; the 66-instance corpus and MINLPLib's
    54 ``*hfsg`` certified 49/49 and 41/41, zero node/bound drift where both
    certify -- it fires there only on ``nvs06``/``nvs21``, outcome unchanged.
    """
    return os.environ.get("DISCOPT_CONVEX_LIFT_VERTEX_ENCLOSURE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


#: Support-size cap for the vertex enclosure (2**k value evaluations per node).
_VERTEX_ENCLOSURE_MAX_VARS = 10
#: Relative outward margin on the vertex/tangent enclosure (covers floating-point
#: error in the value and gradient evaluations; the enclosure is otherwise exact).
_VERTEX_ENCLOSURE_REL_MARGIN = 1e-9


def _curvature_enclosure(
    f: Callable,
    grad_f: Callable,
    idxs: list[int],
    flat_lb: np.ndarray,
    flat_ub: np.ndarray,
    curvature: str,
) -> Optional[tuple[float, float]]:
    """Enclosure of a box-certified convex/concave ``f`` from its curvature.

    Convex: ``max f`` is attained at a vertex of the box; ``f(x) >= f(c) +
    grad f(c).(x - c)`` gives ``min f >= f(c) - sum_i |grad_i f(c)| h_i`` with
    ``c`` the centre and ``h`` the half-widths. Concave is the mirror image. Each
    side is widened by ``_VERTEX_ENCLOSURE_REL_MARGIN`` (relative to its
    magnitude and to the tangent's spread). ``None`` when the support is too
    large or any evaluation is non-finite (the caller then keeps declining).
    """
    k = len(idxs)
    if k == 0 or k > _VERTEX_ENCLOSURE_MAX_VARS:
        return None
    lo = flat_lb[idxs]
    hi = flat_ub[idxs]
    centre = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    x = np.where(
        np.isfinite(flat_lb) & np.isfinite(flat_ub), 0.5 * (flat_lb + flat_ub), 0.0
    ).astype(np.float64)
    vals = []
    for mask in range(1 << k):
        for b in range(k):
            x[idxs[b]] = hi[b] if (mask >> b) & 1 else lo[b]
        v = float(np.asarray(f(x)).reshape(()))
        if not math.isfinite(v):
            return None
        vals.append(v)
    x[idxs] = centre
    fc = float(np.asarray(f(x)).reshape(()))
    g = np.asarray(grad_f(x), dtype=np.float64).ravel()
    if not math.isfinite(fc) or g.size <= max(idxs):
        return None
    gi = g[idxs]
    if not np.all(np.isfinite(gi)):
        return None
    spread = float(np.sum(np.abs(gi) * half))
    m = _VERTEX_ENCLOSURE_REL_MARGIN
    if curvature == "convex":
        top = max(vals)
        low = fc - spread
    else:
        top = fc + spread
        low = min(vals)
    pad_top = m * (1.0 + abs(top) + spread)
    pad_low = m * (1.0 + abs(low) + spread)
    return low - pad_low, top + pad_top


@dataclasses.dataclass
class LinForm:
    """``const + sum_j coef_j * col_j`` over relaxation columns (orig ∪ aux).

    Every canonical node's *value in the relaxation* is represented by a
    ``LinForm``: an affine node folds into an affine combination of columns (no
    aux); a nonlinear node is represented by its single aux column (``{w: 1}``).
    """

    coeffs: dict[int, float] = dataclasses.field(default_factory=dict)
    const: float = 0.0

    @classmethod
    def col(cls, j: int) -> "LinForm":
        return cls({j: 1.0}, 0.0)

    @classmethod
    def constant(cls, c: float) -> "LinForm":
        return cls({}, float(c))

    def scaled(self, s: float) -> "LinForm":
        return LinForm({j: c * s for j, c in self.coeffs.items()}, self.const * s)

    def __add__(self, other: "LinForm") -> "LinForm":
        out = dict(self.coeffs)
        for j, c in other.coeffs.items():
            out[j] = out.get(j, 0.0) + c
        return LinForm({j: c for j, c in out.items() if c != 0.0}, self.const + other.const)


# --------------------------------------------------------------------------- #
# Envelope — a builder's contribution (blueprint §3.2)
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class Envelope:
    """One atom's contribution: rows over (orig ∪ aux) cols + aux metadata.

    ``rows`` are ``(coeffs, rhs)`` meaning ``sum_j coeffs[j]*col_j <= rhs``.
    ``tight`` records whether the builder reached the exact envelope for this atom
    (``True``) or fell to the sound interval floor / a partial tightening
    (``False``) — consumed by :func:`relaxation_report` for the coverage census.
    """

    rows: list[tuple[dict[int, float], float]]
    tight: bool
    # Optional multiplier applied to the aux column when it becomes the node's
    # representation: ``rep(node) = rep_scale · col(w)``. Lets a builder make ``w``
    # the EXACT product/atom (so the RLT/PSD separators and cut-inheritance identities
    # see one clean lifted column) while a leading scalar rides in the rep, avoiding a
    # second ``w == scalar·w_pure`` binding column (issue #640 Bucket 2/4).
    rep_scale: float = 1.0


@dataclasses.dataclass
class FiniteDomainTrigSquareTable:
    """Exact selector table for ``sin(int-affine)**2`` / ``cos(int-affine)**2``.

    Issue #640 Bucket 1 (recovered). When the trig argument is affine in a SINGLE
    integer/binary variable ``x_i`` over a small finite domain, the square takes
    finitely many EXACT values; a one-hot selector ``λ_v`` per domain value
    (``Σλ_v = 1``, ``λ_v ∈ {0,1}``) with the exact equality links ``x_i = Σ v·λ_v``,
    ``base = Σ trig(v)·λ_v``, ``sq = Σ trig(v)²·λ_v`` reproduces the square exactly
    at every integer point (vs. the loose double-lift ``(trig-envelope)²``). Sound:
    the links are exact equalities at the finitely many feasible integer points,
    and their LP relaxation (continuous ``λ``) is the convex hull of those points —
    a valid relaxation.
    """

    func_name: str
    var_idx: int
    domain_values: list[int]
    trig_values: list[float]
    square_values: list[float]
    selector_cols: list[int]
    base_col: int
    square_col: int


@dataclasses.dataclass
class UniformRelaxation:
    """The assembled uniform relaxation of a model over a box."""

    model: MilpRelaxationModel
    n_orig: int
    n_aux: int
    obj_sense_sign: float  # +1 minimize native, -1 if maximize was negated
    obj_offset: float
    # per-node coverage: id(CNode) -> (kind, tight)
    coverage: dict[int, tuple[str, bool]]
    # Structural varmaps over ORIGINAL columns (0..n_orig-1) that the proven
    # legacy separators (PSD / RLT / edge-concave / univariate-square / multilinear)
    # consume — see ``_uniform_relaxation_delegate``. Each entry maps a product /
    # power of original variables to the aux column that lifts it in this
    # relaxation, so the separators fire on the engine's decomposition exactly as
    # they did on the federation's. Every registration is EXACT (the aux equals the
    # product/power of the named originals, tied to them by the McCormick /
    # secant-tangent rows already emitted), so every separated cut stays sound.
    bilinear_map: dict[tuple[int, int], int]
    monomial_map: dict[tuple[int, int], int]
    trilinear_map: dict[tuple[int, int, int], int]
    multilinear_map: dict[tuple[int, ...], int]
    univariate_square_map: dict[tuple[int, int], int]
    # Composite convex/concave lifts (issue #632 P2) — ``CompositeMultivarRelaxation``
    # specs the ``_separate_convex`` Kelley loop consumes (value_fn/grad_fn/idxs/
    # aux_col/curvature). Each is a certified-convex/-concave multivariate node
    # lifted to a single aux; the OA tangents added lazily at the LP point are
    # global under-/over-estimators (sound, never cut a feasible point).
    composite_multivar_specs: list
    # Univariate facets dropped at a vertical tangent, deferred to separation at
    # the LP point (#1115). Each tangent of a concave (resp. convex) ``f`` is a
    # global over- (under-) estimator on the box, so a separated row never cuts a
    # feasible point — sound by the same argument as ``composite_multivar_specs``.
    singular_tangent_specs: list = dataclasses.field(default_factory=list)
    # Affine squares ``(c·x_j+d)**2`` -> ``(var, aux) -> (coeff, const)`` (issue #640
    # Bucket 3), consumed by the incremental McCormick patch to regenerate their
    # box-dependent envelope rows in closed form.
    affine_square_map: dict = dataclasses.field(default_factory=dict)
    # Ratio-of-products lifts ``((num_cols...), (den_cols...)) -> aux`` over bare
    # originals with integer exponents (issue #309); consumed by the integer-ratio
    # partition bound to address the quotient column of its piece LPs.
    ratio_map: dict = dataclasses.field(default_factory=dict)
    # Finite-domain trig-square selector tables (issue #640 Bucket 1). Consumed by
    # the delegate to populate the ``finite_domain_trig_square_tables`` varmap family.
    finite_domain_trig_square_tables: list = dataclasses.field(default_factory=list)
    # Per-column integrality (0/1) over ALL columns (orig ∪ aux). Original-variable
    # integrality is applied by the delegate; this carries the ENGINE-created integer
    # aux (e.g. the trig-square selector binaries) so the delegate marks them too.
    integrality: list = dataclasses.field(default_factory=list)
    # Univariate intrinsic atoms ``w = fname(coeff*x_i + const)`` whose argument is
    # affine in ONE original variable — entries ``(fname, w, var_idx, coeff, const)``.
    # Exposed so the native-kernel producer (#764) can emit the box-independent term
    # descriptor (e.g. ``sqrt``) whose envelope the Rust kernel regenerates per box.
    univariate_atom_specs: list = dataclasses.field(default_factory=list)
    # #2142: ``(w, var_idx, coeff, const, p)`` for every product factor
    # ``w = (coeff*x_var + const)**p`` with a NEGATIVE integer ``p`` (the hull
    # eps-perspective's ``1/yhat``) that ``_factor_value`` gave its full 4-row
    # ``_emit_1d`` envelope. The native-kernel producer emits one ``AffinePow`` term
    # per entry; the Rust kernel regenerates the same 4 rows per box.
    affine_pow_kernel_specs: list = dataclasses.field(default_factory=list)
    # #2421: ``(w, col, coeff, const, secant_row)`` per ``w = |coeff*x_col + const|``
    # (``DISCOPT_KERNEL_REAL_POW``), the kernel's ``AffineAbs`` term.
    abs_kernel_specs: list = dataclasses.field(default_factory=list)
    # #2421: ``(w, var_idx, coeff, const, p)`` for every power atom
    # ``w = (coeff*x_var + const)**p`` that ``_build_power`` gave its full 4-row
    # ``_emit_1d`` envelope, with ``p`` a non-integer or a negative integer (a
    # positive integer power is a monomial / affine square, or an odd power whose
    # straddling box takes the two-piece hull instead). ``p`` is a float. Read by
    # the native-kernel producer only under ``DISCOPT_KERNEL_REAL_POW``.
    affine_real_pow_kernel_specs: list = dataclasses.field(default_factory=list)
    # #2421: ``(w, coeffs, const, atom, p, rows)`` for every 1-D atom ``w = f(t)``,
    # ``t = const + sum coeffs[j]*col_j`` over ANY columns, that ``_emit_1d`` gave its
    # full 4-row envelope, from ``_build_univariate_call`` (``f`` in
    # ``_KERNEL_UNI_ATOMS``), ``_build_power`` and ``_factor_value`` (``f = t**p``).
    # ``atom`` is the kernel's code (0 = pow, then exp, log, log10, log2, sqrt, and
    # 6 = ``p * exp(t)`` for the log-space band, 7 = sin, 8 = cos); ``p`` is read
    # for pow and 6 only.
    # ``rows`` are the ``_A_ub`` indices ``_emit_1d`` wrote (placeholders included).
    # One ``w`` can carry two entries (an atom and a log-space band on it). Read by
    # the native-kernel producer only under ``DISCOPT_KERNEL_LINFORM_UNI``; an atom
    # another kernel family claims is left to that family.
    linform_uni_kernel_specs: list = dataclasses.field(default_factory=list)
    # ``DISCOPT_KERNEL_POLE_AUX`` (``keep_pole_shape``): ``w -> (4 row indices)`` of a
    # McCormick product that held a slot for a row dropped over an open factor bound.
    blf_held_rows: dict = dataclasses.field(default_factory=dict)
    blf_emit_rows: dict = dataclasses.field(default_factory=dict)
    # #2423: ``w -> (r0..r3)``, the 4 ``_emit_1d`` rows of a multi-column square
    # recorded in ``linform_square_specs`` (``DISCOPT_KERNEL_SQUARE_ROWS``).
    square_emit_rows: dict = dataclasses.field(default_factory=dict)
    #: #2892: ``{aux: rows}``, the 4 rows :func:`_emit_1d` wrote for ``aux``; ``()`` when
    #: it wrote for that column more than once. Read under ``DISCOPT_KERNEL_POWER_ROWS``.
    atom_emit_rows: dict = dataclasses.field(default_factory=dict)
    # #2421: under ``record_lift_cols`` (with ``skip_convex_lift``), the columns of
    # every node the default build lifts to an exact convex/concave OA aux. The
    # native kernel relaxes such a node by its atoms instead (looser): the producer
    # declines a ``UniTerm`` on one of these columns.
    lift_certified_cols: frozenset = frozenset()
    # #2421: ``w -> [(coeffs, const), ...]``, the forms ``u_i`` with ``w = ||u||_2``,
    # for the lift-certified Euclidean norms (``DISCOPT_KERNEL_NORM_OA``).
    norm_specs: dict = dataclasses.field(default_factory=dict)
    # Squares of an affine form over SEVERAL columns, ``w = (sum_k a_k x_k + c)**2``
    # (``(x0 - x2)**2``, squared distances): entries ``(w, dict(coeffs), const)`` for
    # every such square ``_build_power`` gave its exact 4-row ``_emit_1d`` envelope
    # with the base enclosure equal to the form's own interval. A pure record (no
    # row depends on it), exposed so the native-kernel producer can emit a
    # square ``BlfTerm`` (``blf_square``) whose rows the kernel regenerates per box. The
    # single-column case stays in ``affine_square_map``.
    linform_square_specs: list = dataclasses.field(default_factory=list)
    # Affine-form product envelopes `w = A*B` emitted by `_emit_mccormick` — entries
    # `(w, dict(A.coeffs), A.const, dict(B.coeffs), B.const)`. Exposed so the
    # native-kernel producer (#764) can emit a `BlfTerm` per product (bilinear and the
    # variable × linear-form / form × form products the factorable engine folds).
    bilinear_linform_specs: list = dataclasses.field(default_factory=list)
    # Indices (into ``model._A_ub``) of rows that are NOT the envelope of any lifted
    # term, though their support can lie inside one: the constraint-factor RLT rows
    # (``_emit_linear_equality_rlt``). ``x36 == 0`` times ``x_j`` linearizes to the
    # one-column row ``X_{36,j} == 0``, whose support ``{X}`` is inside the product's
    # ``{x36, x_j, X}``, so the native-kernel producer's support-based claim took it
    # for a fifth McCormick row and declined the whole model (#1944). The producer
    # skips these when it claims envelope rows; they stay subject to its
    # box-independence check like any other fixed row.
    nonenvelope_rows: list = dataclasses.field(default_factory=list)
    # Indices of rows whose coefficients come from the BUILD box rather than from
    # the model alone: the bound-factor RLT rows of ``_emit_linear_inequality_rlt``.
    # Each is valid in every sub-box of the build box and in no larger box. Every
    # entry is also in ``nonenvelope_rows``.
    root_box_rows: list = dataclasses.field(default_factory=list)
    # #2142: indices of the vacuous ``0 <= 0`` rows a ``keep_row_shape=True`` build
    # kept in place of rows ``add_row`` / ``_emit_mccormick`` dropped. Always empty
    # for the default build.
    shape_placeholder_rows: list = dataclasses.field(default_factory=list)
    # #2421: the subset of ``shape_placeholder_rows`` held for ``_emit_1d`` rows
    # not emitted: a tangent ``_tangent_row`` dropped (``f``/``f'`` not finite at
    # the tangent point, e.g. the vertical tangent of ``t**0.6`` at ``t = 0``), or
    # all 4 rows on a base fixed to a point. Only a
    # ``keep_tangent_shape=True`` build records any.
    tangent_placeholder_rows: list = dataclasses.field(default_factory=list)
    # #2423: ``{w: (r0, r1, r2, r3)}`` -- the 4 slots ``_emit_1d`` held for ``w``
    # over a FIXED base (``keep_tangent_shape``). A column pinned by a model
    # equality is fixed on the producer's probe box too, so the producer needs to
    # know whose slots they are.
    fixed_base_slots: dict = dataclasses.field(default_factory=dict)
    # #2679: ``{w: cols}`` -- the columns of the fixed base whose slots
    # ``fixed_base_slots`` holds, so the producer can check each is pinned in the
    # real box (and so in every node box the kernel visits).
    fixed_base_cols: dict = dataclasses.field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Node classification for the envelope-library dispatch
# --------------------------------------------------------------------------- #
def _node_kind(node: CNode) -> str:
    """Map a nonlinear CNode to its ENVELOPE_LIBRARY key.

    Per-node (AVM granularity), not the maximal-atom kind: a ``call``/``pow`` is
    always a 1-D atom over its (single) child's LinForm, a ``prod`` is a product
    (``ratio`` when any exponent is negative), a ``callN`` is a multivariable
    intrinsic, and everything unrepresentable is ``opaque``.
    """
    if node.kind == "call":
        return "univariate_call"
    if node.kind == "pow":
        return "power"
    if node.kind == "prod":
        (exps,) = node.payload
        return "ratio" if any(e < 0 for e in exps) else "product"
    if node.kind == "callN":
        return "multivar"
    return "opaque"


# --------------------------------------------------------------------------- #
# 1-D function table: value, derivative, and a SOUND curvature verdict on [lo,hi]
# --------------------------------------------------------------------------- #
# curvature(lo, hi) -> "convex" | "concave" | None (indefinite / abstain).
# Every verdict is rigorous: for a monotone-second-derivative atom the sign of
# f'' is read off the sign of the box; for sin/cos the sign of f'' = -f is read
# off a sound interval enclosure. None => the builder uses the interval floor.
def _curv_const(kind: str) -> Callable[[float, float], Optional[str]]:
    return lambda lo, hi: kind


def _curv_by_sign(convex_when_nonneg: bool) -> Callable[[float, float], Optional[str]]:
    """f'' has the sign of ``x`` (or its negation). Sign-definite box => verdict."""

    def curv(lo: float, hi: float) -> Optional[str]:
        if lo >= 0.0:
            return "convex" if convex_when_nonneg else "concave"
        if hi <= 0.0:
            return "concave" if convex_when_nonneg else "convex"
        return None  # straddles the inflection at 0

    return curv


def _curv_sin(lo: float, hi: float) -> Optional[str]:
    # sin'' = -sin. Enclose sin over [lo,hi]; a sign-definite enclosure certifies.
    enc = Interval(np.asarray(float(lo)), np.asarray(float(hi)))
    from discopt._relax.convexity import interval as iv

    s = iv.sin(enc)
    if float(s.hi) <= 0.0:
        return "convex"
    if float(s.lo) >= 0.0:
        return "concave"
    return None


def _curv_cos(lo: float, hi: float) -> Optional[str]:
    # cos'' = -cos.
    enc = Interval(np.asarray(float(lo)), np.asarray(float(hi)))
    from discopt._relax.convexity import interval as iv

    c = iv.cos(enc)
    if float(c.hi) <= 0.0:
        return "convex"
    if float(c.lo) >= 0.0:
        return "concave"
    return None


# --------------------------------------------------------------------------- #
# Derivatives with a VERTICAL TANGENT at an admitted endpoint (issue #1111).
#
# Three ``_UNIVARIATE_FN`` derivatives divide by a quantity that is exactly zero at
# a point the domain guard admits: ``sqrt'`` at ``t = 0`` (``dom_ok`` is
# ``lo >= 0``) and ``asin'``/``acos'`` at ``|t| = 1`` (``dom_ok`` only constrains
# ``lo``, so ``hi = 1`` is admitted). Written as a bare ``0.5/np.sqrt(t)`` the
# f64 division returns the mathematically correct ``+inf`` but ALSO raises
# ``RuntimeWarning: divide by zero encountered in scalar divide`` on every affected
# solve — which reads as a defect to a user (issue #1111, motivation 1).
#
# The fix is to evaluate the LIMIT explicitly rather than to lean on IEEE
# division-by-zero — not to suppress the warning. The returned values are
# bit-identical to what the division produced (``inf`` / ``-inf`` at the
# singularity, ``nan`` outside the domain, the same quotient inside it), so every
# downstream ``_finite`` verdict and every emitted row is unchanged.
#
# ``acosh`` gets the same treatment; its singular point ``t = 1`` is reached since
# #1510 admits the closed lower domain edge (``_closed_edge_lo``).
# --------------------------------------------------------------------------- #
def _dsqrt(t: float) -> float:
    """``d/dt sqrt(t)`` = ``0.5/sqrt(t)``; ``+inf`` at the vertical tangent t=0."""
    t = float(t)
    if t > 0.0:
        return 0.5 / math.sqrt(t)
    return math.inf if t == 0.0 else math.nan


def _dasin(t: float) -> float:
    """``d/dt asin(t)`` = ``1/sqrt(1-t^2)``; ``+inf`` at the vertical tangents t=±1."""
    t = float(t)
    r = 1.0 - t * t
    if r > 0.0:
        return 1.0 / math.sqrt(r)
    return math.inf if r == 0.0 else math.nan


def _dacos(t: float) -> float:
    """``d/dt acos(t)`` = ``-1/sqrt(1-t^2)``; ``-inf`` at the vertical tangents t=±1."""
    t = float(t)
    r = 1.0 - t * t
    if r > 0.0:
        return -1.0 / math.sqrt(r)
    return -math.inf if r == 0.0 else math.nan


def _dacosh(t: float) -> float:
    """``d/dt acosh(t)`` = ``1/sqrt(t^2-1)``; ``+inf`` at the vertical tangent t=1."""
    t = float(t)
    r = t * t - 1.0
    if r > 0.0:
        return 1.0 / math.sqrt(r)
    return math.inf if r == 0.0 else math.nan


# --------------------------------------------------------------------------- #
# Intrinsics discopt models natively but never enveloped (issue #1277).
#
# ``entropy`` (``dm.xlogx``), ``softplus``, ``sigmoid`` and ``tan`` are first-class
# operators of the modeling layer -- ``canonical_expr`` emits a ``call`` node for
# each -- yet none had an entry below, so ``_build_univariate_call`` fell through
# to ``Envelope(rows=[], tight=False)``: the aux interval floor, a box with no
# secant and no tangent. The floor DECOUPLES ``w`` from ``t``, so the LP may take
# every such term's independent minimum at once.
#
# That is invisible on a bare univariate objective (the aux IS the objective, so
# its enclosure is exact -- measured 0.00% root gap, which is why this went
# unnoticed) and expensive as soon as the atom sits beside a term the
# composite-convex lift cannot certify. Measured root gap, floor -> envelope
# (``scripts/entry_1277_univariate_floor.py``):
#
#     CALPHAD compound-energy (entropy + bilinear)   28.84% -> 5.45%
#     coupled f(x)+f(y)+c*x*y, entropy               73.57% -> 69.31%
#     coupled f(x)+f(y)+c*x*y, softplus               5.75% ->  2.41%
#     coupled f(x)+f(y)+c*x*y, sigmoid               14.71% ->  0.00%
#     coupled f(x)+f(y)+c*x*y, tan                   84.75% -> 22.37%
#
# No new mechanism: each entry is the same exact secant/tangent envelope
# ``_emit_1d`` already emits for ``exp``/``log``/``tanh``, and each curvature
# verdict is a closed-form sign argument on ``f''`` stated at its definition.
# --------------------------------------------------------------------------- #
def _xlogx(t: float) -> float:
    """``dm.xlogx`` / the ``entropy`` intrinsic: ``t ln t`` on ``t >= 0``.

    ``t = 0`` is the continuous extension ``0`` (``lim t ln t = 0``, the value
    ``dm.xlogx`` itself takes there), so a box whose argument starts at the CLOSED
    edge ``0`` gets a secant through ``(0, 0)`` (#1242 / #1510 class)."""
    t = float(t)
    if t == 0.0:
        return 0.0
    return t * math.log(t)


def _xlogx_prime(t: float) -> float:
    """``ln t + 1``; ``-inf`` at the vertical tangent ``t = 0`` (like ``_dsqrt``),
    which ``_tangent_row`` drops rather than emitting."""
    t = float(t)
    if t == 0.0:
        return -math.inf
    return math.log(t) + 1.0


def _sigmoid(t: float) -> float:
    """``1/(1+e^-t)``, evaluated on the overflow-free branch for each sign."""
    t = float(t)
    if t >= 0.0:
        return 1.0 / (1.0 + math.exp(-t))
    e = math.exp(t)
    return e / (1.0 + e)


def _sigmoid_prime(t: float) -> float:
    s = _sigmoid(t)
    return s * (1.0 - s)


def _softplus(t: float) -> float:
    """``log(1+e^t)`` via ``logaddexp``: the naive form overflows for ``t`` large."""
    return float(np.logaddexp(0.0, float(t)))


def _dtan(t: float) -> float:
    """``d/dt tan(t) = sec^2(t)``; ``+inf`` only at a pole, which the curvature
    guard excludes from every admitted box."""
    c = math.cos(float(t))
    return math.inf if c == 0.0 else 1.0 / (c * c)


def _curv_tan(lo: float, hi: float) -> Optional[str]:
    """``tan'' = 2 sec^2(t) tan(t)``, so the sign of ``tan''`` is the sign of
    ``tan`` -- but ONLY within a single branch, where ``tan`` is finite and
    increasing. A box touching or crossing a pole has no finite enclosure and no
    sound chord, so it abstains; inside branch ``k`` the inflection is at
    ``k*pi`` and the verdict is the sign of ``t - k*pi``.

    This is why ``tan`` was absent from the table rather than merely overlooked:
    the guard is two-sided and ``domain_ok`` only sees ``lo``.

    Both tests go through the sound enclosure ``interval.tan`` (#2190): it is
    finite only when the box provably lies in one branch (#1908), and its sign
    then gives the verdict. The previous inline version compared ``lo`` and
    ``hi`` with the rounded ``k*pi``, which lies off the true inflection by up
    to ``|k| * 1.2e-16`` -- so a box ending a few ulps past ``k*pi`` was called
    ``concave`` while ``tan`` is positive (hence convex) on that sliver.
    """
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        return None
    from discopt._relax.convexity import interval as iv

    t = iv.tan(Interval(np.asarray(float(lo)), np.asarray(float(hi))))
    t_lo, t_hi = float(t.lo), float(t.hi)
    if not (math.isfinite(t_lo) and math.isfinite(t_hi)):
        return None  # touches or crosses a pole
    if t_lo >= 0.0:
        return "convex"
    if t_hi <= 0.0:
        return "concave"
    return None  # straddles the inflection at k*pi


# name -> (f, f', curvature, domain_ok(lo) )
_UNIVARIATE_FN: dict[str, tuple[Callable, Callable, Callable, Callable]] = {
    "exp": (np.exp, np.exp, _curv_const("convex"), lambda lo: True),
    "log": (np.log, lambda t: 1.0 / t, _curv_const("concave"), lambda lo: lo > 0.0),
    "log2": (
        np.log2,
        lambda t: 1.0 / (t * math.log(2.0)),
        _curv_const("concave"),
        lambda lo: lo > 0.0,
    ),
    "log10": (
        np.log10,
        lambda t: 1.0 / (t * math.log(10.0)),
        _curv_const("concave"),
        lambda lo: lo > 0.0,
    ),
    "log1p": (np.log1p, lambda t: 1.0 / (1.0 + t), _curv_const("concave"), lambda lo: lo > -1.0),
    "expm1": (np.expm1, np.exp, _curv_const("convex"), lambda lo: True),
    "sqrt": (np.sqrt, _dsqrt, _curv_const("concave"), lambda lo: lo >= 0.0),
    "sin": (np.sin, np.cos, _curv_sin, lambda lo: True),
    "cos": (np.cos, lambda t: -np.sin(t), _curv_cos, lambda lo: True),
    "sinh": (np.sinh, np.cosh, _curv_by_sign(True), lambda lo: True),
    "cosh": (np.cosh, np.sinh, _curv_const("convex"), lambda lo: True),
    "tanh": (np.tanh, lambda t: 1.0 - np.tanh(t) ** 2, _curv_by_sign(False), lambda lo: True),
    "atan": (np.arctan, lambda t: 1.0 / (1.0 + t * t), _curv_by_sign(False), lambda lo: True),
    "asin": (
        np.arcsin,
        _dasin,
        _curv_by_sign(True),
        lambda lo: lo > -1.0,
    ),
    "acos": (
        np.arccos,
        _dacos,
        _curv_by_sign(False),
        lambda lo: lo > -1.0,
    ),
    "asinh": (
        np.arcsinh,
        lambda t: 1.0 / np.sqrt(1.0 + t * t),
        _curv_by_sign(False),
        lambda lo: True,
    ),
    "acosh": (
        np.arccosh,
        _dacosh,
        _curv_const("concave"),
        lambda lo: lo > 1.0,
    ),
    "atanh": (np.arctanh, lambda t: 1.0 / (1.0 - t * t), _curv_by_sign(True), lambda lo: lo > -1.0),
    "erf": (
        lambda t: math.erf(t),
        lambda t: 2.0 / math.sqrt(math.pi) * math.exp(-t * t),
        _curv_by_sign(False),
        lambda lo: True,
    ),
    # --- #1277: the four native intrinsics that used to reach the floor ------- #
    # t*ln(t): f'' = 1/t > 0 on the domain, so convex wherever it is defined.
    "entropy": (_xlogx, _xlogx_prime, _curv_const("convex"), lambda lo: lo > 0.0),
    # log(1+e^t): f'' = sigmoid(t)*(1-sigmoid(t)) > 0 everywhere -> convex on R.
    "softplus": (_softplus, _sigmoid, _curv_const("convex"), lambda lo: True),
    # 1/(1+e^-t): f'' = s(1-s)(1-2s), and s >= 1/2 iff t >= 0, so f'' has the sign
    # of -t -- the same sigmoid shape as tanh/atan.
    "sigmoid": (_sigmoid, _sigmoid_prime, _curv_by_sign(False), lambda lo: True),
    # tan: the branch containment is in `_curv_tan`, not in `domain_ok` (which
    # only sees `lo`); a pole-touching box abstains and keeps the interval floor.
    "tan": (math.tan, _dtan, _curv_tan, lambda lo: True),
}


# --------------------------------------------------------------------------- #
# Per-model analysis cache (issue #632 EP1) — box-INDEPENDENT work computed once
# --------------------------------------------------------------------------- #
# The uniform engine is the load-bearing per-node relaxation path: every B&B node
# calls ``build_uniform_relaxation`` with the SAME model and a different box. The
# analysis below is a pure function of the model (not the box): the canonical DAG,
# the reconstructed expression trees, the global DCP curvature verdicts, and the
# compiled ``value_fn``/``grad_fn`` of each node. Re-deriving them at every build
# was the dominant per-node cost (EP0: ~294 ms/node on nvs09). We compute them once
# and pin them on the model, so the second and later builds read through the cache.
#
# Two box-DEPENDENT results are also cached, but soundly keyed by the box so a cache
# hit is byte-identical to a fresh computation:
#   * interval enclosures, keyed by ``(id(cnode), support-restricted box bytes)`` —
#     the enclosure of a node depends only on the box entries for the variables in
#     its support, so branching on one variable invalidates only the nodes that
#     depend on it;
#   * interval-Hessian curvature certificates, with MONOTONE INHERITANCE: a
#     ``convex``/``concave`` verdict proven on a box is valid — and, because the
#     interval Hessian is inclusion-monotone (a sub-box's Hessian enclosure is a
#     subset of the box's, so the same Gershgorin sign certificate holds at an
#     equal-or-coarser refinement), *re-certified with the same verdict* — on every
#     sub-box. So returning a proven super-box's verdict for a query sub-box is
#     byte-identical to re-proving it. Abstained boxes are also recorded to skip
#     re-proving a box that is not meaningfully smaller (see ``_curvature_cert``).
#
# Staleness is guarded by a token ``(len(_variables), len(_constraints),
# id(_objective))``; a mismatch rebuilds the entry. Mid-solve model mutation is
# unsupported, but a stale *objective* would be flat-out wrong, so the token is
# mandatory. The pinned CNodes make every ``id(cnode)`` key stable for the model's
# life (the cache keeps the DAG alive), which also stabilizes ``expr_id`` in every
# ``CompositeMultivarRelaxation``.
_ANALYSIS_ATTR = "_uniform_relax_analysis"
_UNSET = object()
# Stable empty-box bytes for the support-box key of a variable-free (constant) node.
_EMPTY_BOX = np.empty(0, dtype=np.float64)
# Cap on the per-model ``bounds_by_box`` dict before it is cleared (branching over a
# deep tree can accumulate many distinct support-boxes; the per-build ``self._bounds``
# memo still absorbs the within-build hits after a clear).
_BOUNDS_CACHE_CAP = 500_000
# Distinct full boxes whose bytes ``_shared_box_bytes`` keeps canonical. Clearing
# only loses sharing for later keys (never correctness); B&B revisits few boxes.
_BOX_BYTES_CAP = 256
# Cap on the per-node proven/abstained curvature-box lists (drop-oldest).
_CERT_LIST_CAP = 8
# Indefinite-point witnesses short-circuit curvature proofs that must abstain
# (bound-neutral; ``_curvature_cert``, and inside the proof's refinement loop since
# #2394). ``DISCOPT_CURV_WITNESS=0`` restores the always-prove path for A/B.
_DISCOPT_CURV_WITNESS = os.environ.get("DISCOPT_CURV_WITNESS", "1") != "0"
# #248: magnitude past which the objective's box-interval floor is treated as
# garbage — the factorable-reform signature where a wide-boxed monomial-lift
# auxiliary (e.g. nvs16's ``_fr_aux == x1**6`` over [0, 6.4e13]) with a negative
# objective coefficient sinks the LP objective bound to a garbage-but-sound value
# (~-5e11) that anchors the tree and never certifies. The LP bound is refused so
# the solver falls back to the rigorous alphaBB/interval bound. Matches the
# relaxation's 1e10 aux-bound cap (milp_relaxation._RELAX_NUMERIC_CAP).
_OBJ_BOX_FLOOR_GARBAGE_CAP = 1e10


class _TracedEvalFn:
    """Lazy, byte-neutral replacement for re-tracing a JAX callable each call
    (issue #632 EP5).

    Wraps a pure JAX function ``fn`` — a ``compile_expression`` output or its
    ``jax.grad`` — that the separation loop (``mccormick_lp._separate_convex``)
    calls up to 8 rounds per node. A *bare* ``jax.grad`` re-runs the autodiff
    trace (``linearize`` / ``ad.py`` process) on **every** call in interpreted
    JAX — a large avoidable per-node cost (measured on nvs09: the full
    ``m.solve()`` drops 44.9 → 32.8 s and the ``ad.py``+``linearize`` cProfile
    tottime drops 3.23 → 0.085 s). This wrapper traces ``fn`` to a
    jaxpr **once** on first use (``jax.make_jaxpr``) and thereafter evaluates that
    jaxpr op-by-op via ``jax.core.eval_jaxpr`` — the SAME primitive-by-primitive
    dispatch the eager call performs, so the result is **bit-identical** to
    ``fn(x)`` (verified on the EP5 corpus lift points: 0/311 bit mismatches on
    value AND grad across nvs09/tspn05), while the re-linearization happens once
    for the model's life (measured ~5.7× on the grad path).

    NOT ``jax.jit``: XLA fusion reorders float operations and is **not**
    bit-identical (measured value drift ~7e-15, grad drift ~2e-15 on the same
    points), which would make the separation cut sequence differ — a
    bound-CHANGING optimization (EP4b/EP6 territory), not this bound-neutral item.

    Lazy: the trace is deferred to the first separation call, so a lifted spec
    that is never actually separated pays nothing beyond the cheap
    ``compile_expression`` closure. Exception-transparent: a trace failure at
    first use raises exactly where the eager call would have, so
    ``_separate_convex``'s try/except skips that spec's separation — the same
    sound no-op as before.
    """

    __slots__ = ("_fn", "_jaxpr", "_consts", "_eval")

    def __init__(self, fn):
        self._fn = fn
        self._jaxpr = None
        self._consts = None
        self._eval = None

    def __call__(self, x):
        ev = self._eval
        if ev is None:
            import jax
            from jax import core as _jcore

            closed = jax.make_jaxpr(self._fn)(x)
            self._jaxpr = closed.jaxpr
            self._consts = closed.consts
            ev = self._eval = _jcore.eval_jaxpr
        return ev(self._jaxpr, self._consts, x)[0]


def _analysis_token(model: Model) -> tuple:
    # The product-distribution setting changes the canonical DAG itself (#1944),
    # so a DAG canonicalized under the other setting must not be reused.
    from discopt.solver_tuning import current as _tuning

    _tun = _tuning()
    dist = int(_tun.distribute_affine_products_max) if _tun.distribute_affine_products else 0
    return (len(model._variables), len(model._constraints), id(model._objective), dist)


class _ModelAnalysisCache:
    """Box-independent analysis pinned on a model (see the module note above)."""

    __slots__ = (
        "token",
        "dag",
        "flat_expr",
        "expr",
        "dcp",
        "compiled",
        "support_cols",
        "bounds_by_box",
        "hessian_certs",
        "hessian_abstain",
        "hessian_witness",
        "linear_rows",
        "implied_by_box",
        "box_bytes",
        "met_twice",
    )

    def __init__(self, model: Model, dag: CanonicalDAG):
        from discopt._relax.canonical_expr import _flat_var_expr

        self.token = _analysis_token(model)
        self.dag = dag  # pins CNodes -> stable id(cnode) for the model's life
        self.flat_expr = _flat_var_expr(model)
        # id(cnode) -> reconstructed Expression (box-independent; pinned so a
        # shared evaluate_interval id() memo can never go stale — see bounds()).
        self.expr: dict[int, object] = {}
        # id(cnode) -> classify_expr verdict (Curvature enum or None on failure).
        self.dcp: dict[tuple[int, bool], object] = {}
        # id(cnode) -> (value_fn, grad_fn) or None if compilation failed.
        self.compiled: dict[int, object] = {}
        # id(cnode) -> sorted tuple of support columns, or None if the subtree
        # hides variables inside an opaque node (then the full box is the key).
        self.support_cols: dict[int, object] = {}
        # (id(cnode), lb.tobytes(), ub.tobytes()) -> (lo, hi) interval enclosure.
        self.bounds_by_box: dict[tuple, tuple[float, float]] = {}
        # id(cnode) -> [(lo_support, hi_support, verdict)] proven boxes (capped).
        self.hessian_certs: dict[int, list[tuple[np.ndarray, np.ndarray, str]]] = {}
        # id(cnode) -> [(lo_support, hi_support)] abstained boxes (capped).
        self.hessian_abstain: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        # id(cnode) -> [point] where the Hessian is provably indefinite (capped). The
        # certificate abstains on every box containing one (see ``_curvature_cert``).
        self.hessian_witness: dict[int, list[np.ndarray]] = {}
        # #2012: the model's linear rows (``poles._LinearRows``, built on first need)
        # and (id(cnode), lb.tobytes(), ub.tobytes()) -> proved implied range.
        self.linear_rows: Any = None
        self.implied_by_box: dict[tuple, tuple[float, float]] = {}
        # Full-box bytes, canonicalized: one shared object per distinct box.
        # See ``_shared_box_bytes``.
        self.box_bytes: dict[bytes, bytes] = {}
        # ``_met_twice(dag)``, made when the first function with a pole asks.
        self.met_twice: Optional[frozenset[int]] = None


#: The functions, a negative power aside, that are infinite at a finite argument.
_LOGS = ("log", "log2", "log10")


def _met_twice(dag: CanonicalDAG) -> frozenset[int]:
    """The ``id`` of each sum that two or more different functions with a pole have as their
    argument: ``u`` of ``x / u`` and ``log(u)``, not of ``x / u`` and ``y / u``, which have the
    one reciprocal (Rust: ``met_twice``, ``spatial_build.rs``)."""
    first: dict[int, object] = {}
    out, seen = set(), set()
    stack = [*dag.constraints, *([] if dag.objective is None else [dag.objective])]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.children)
        if node.kind == "prod":
            functions = node.payload[0]
        elif node.kind == "pow" or (node.kind == "call" and node.payload in _LOGS):
            functions = (node.payload,)
        else:
            continue
        for f, base in zip(functions, node.children):
            pole = f in _LOGS or float(f) < 0.0
            if pole and base.kind == "sum" and first.setdefault(id(base), f) != f:
                out.add(id(base))
    return frozenset(out)


def _get_analysis_cache(
    model: Model, abort_deadline: Optional[float] = None
) -> _ModelAnalysisCache:
    """Fetch (or rebuild if stale) the model's box-independent analysis cache.

    ``abort_deadline`` bounds a cold rebuild (:func:`canonicalize`); an aborted one
    raises :class:`RelaxationBuildAborted` and caches nothing."""
    token = _analysis_token(model)
    cache = model.__dict__.get(_ANALYSIS_ATTR)
    if cache is None or cache.token != token:
        cache = _ModelAnalysisCache(model, canonicalize(model, abort_deadline=abort_deadline))
        model.__dict__[_ANALYSIS_ATTR] = cache
    return cache


def clear_analysis_cache(model: Model) -> None:
    """Drop the box-independent relaxation analysis cache pinned on ``model``.

    The cache (canonical DAG, reconstructed exprs, DCP verdicts, compiled fns,
    and interval enclosures in ``bounds_by_box``) is keyed by ``_analysis_token``
    — ``(len(_variables), len(_constraints), id(_objective))`` — which guards
    *structural* changes only and intentionally does NOT hash parameter *values*
    (they can be large arrays; hashing them on the per-node cache lookup would be
    a hot-path cost). Parameters are constant within a solve, so across the B&B
    nodes of one solve the token is stable and the cache is correctly reused (the
    intended win). But changing a :class:`~discopt.modeling.core.Parameter`'s
    ``.value`` *between* solves — the supported use of parameters — leaves the
    token unchanged while the cached interval bounds still embed the OLD value,
    so the stale relaxation would be reused on the spatial B&B path and yield an
    incorrect (unsound) bound on the re-solve (issue #742: NBI's per-weight
    subproblems change the CHIM-target parameters between solves and stalled at
    the dominated ``t = 0`` CHIM point). ``solve_model`` calls this at the start
    of every solve, in lockstep with the convexity-classification reset, so each
    solve rebuilds the analysis against the current parameter values.
    """
    model.__dict__.pop(_ANALYSIS_ATTR, None)


def _node_support_cols(node: CNode) -> Optional[tuple[int, ...]]:
    """Original columns a node's interval enclosure can depend on.

    Returns a sorted tuple of flat variable indices, or ``None`` if the subtree
    contains an ``opaque`` node. ``opaque`` nodes wrap an original subexpression
    whose variables ``var_support`` does NOT report, so keying such a node's
    enclosure by ``var_support`` would collide across genuinely different boxes —
    an unsound stale bound. In that case the caller keys on the full box instead.
    """
    acc: set[int] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n.kind == "opaque":
            return None
        if n.kind == "var":
            acc.add(int(n.payload))
        else:
            stack.extend(n.children)
    return tuple(sorted(acc))


def _reachable_columns(node: CNode, model: Model) -> Optional[frozenset[int]]:
    """Every original column ``node`` can depend on, those inside ``opaque`` nodes too.

    ``var_support`` leaves an opaque node's variables out. A tangent built over that
    smaller set silently holds the missing variables at the anchor, so it cuts off
    points where they differ. ``None`` when an opaque expression has a node whose
    operands are not known.
    """
    from discopt._relax.term_classifier import _compute_var_offset, _structural_children

    acc: set[int] = set()
    stack = [node]
    hidden: list[Expression] = []
    while stack:
        n = stack.pop()
        if n.kind == "opaque":
            hidden.append(n.payload)
        elif n.kind == "var":
            acc.add(int(n.payload))
        else:
            stack.extend(n.children)
    seen: set[int] = set()
    while hidden:
        e = hidden.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        var, index = (e.base, e.index) if isinstance(e, IndexExpression) else (e, ...)
        if isinstance(var, Variable):
            cols = np.arange(int(var.size)).reshape(var.shape)[index]
            offset = _compute_var_offset(var, model)
            acc.update(offset + int(c) for c in np.asarray(cols).ravel())
            continue
        children = _structural_children(e)
        if children is None:
            return None
        hidden.extend(children)
    return frozenset(acc)


def _box_subset(lo: np.ndarray, hi: np.ndarray, plo: np.ndarray, phi: np.ndarray) -> bool:
    """True iff ``[lo, hi] ⊆ [plo, phi]`` elementwise (exact — no slack)."""
    return bool(np.all(lo >= plo) and np.all(hi <= phi))


# --------------------------------------------------------------------------- #
# The builder context — the bottom-up AVM walk state
# --------------------------------------------------------------------------- #
class _Builder:
    """Holds the growing LP + the bottom-up node walk (AVM composition)."""

    def __init__(
        self,
        model: Model,
        flat_lb: np.ndarray,
        flat_ub: np.ndarray,
        analysis: "Optional[_ModelAnalysisCache]" = None,
        track_aux_exprs: bool = False,
        keep_row_shape: bool = False,
        skip_convex_lift: bool = False,
        abort_deadline: Optional[float] = None,
        keep_tangent_shape: bool = False,
        logspace_box: "Optional[tuple[Any, Any]]" = None,
        record_lift_cols: "bool | frozenset[int]" = False,
        keep_pole_shape: bool = False,
        keep_curv_shape: bool = False,
        keep_blf_hold: bool = False,
    ):
        self.model = model
        # ``DISCOPT_KERNEL_POLE_AUX`` (producer builds only): an ``_emit_1d`` atom with
        # no sound envelope on a finite base box (its base holds a pole or a domain
        # edge, or it has no single curvature) holds its 4 row slots, so the probe and
        # real builds keep the same shape. The kernel regenerates the atom per node
        # box and emits no row on a box where none is sound. The LP is unchanged.
        self.keep_pole_shape = keep_pole_shape
        # ``DISCOPT_KERNEL_CURV_HOLD``: with ``keep_pole_shape``, a ``sin``/``cos``
        # atom whose operand box spans more than one curvature region holds too.
        self.keep_curv_shape = keep_curv_shape and keep_pole_shape
        # ``DISCOPT_KERNEL_BLF_HOLD``: with ``keep_pole_shape``, a McCormick row over a
        # non-finite factor bound holds its slot (``_emit_mccormick``).
        self.keep_blf_hold = keep_blf_hold and keep_pole_shape
        #: Row index where ``hold_pole_slots`` last held an atom's 4 slots (-1: none).
        self.pole_hold_row = -1
        # #2421: record the columns of every node ``_try_convex_lift`` would lift
        # (see ``UniformRelaxation.lift_certified_cols``).
        # ``True`` asks of every one-aux node, a set of columns only of those.
        self.record_lift_cols = record_lift_cols
        self.lift_certified_cols: set[int] = set()
        # #2421: ``w -> forms`` for a lift-certified Euclidean norm (``_norm_forms``).
        self.norm_specs: dict[int, list] = {}
        # #2421: the box ``_emit_logspace_band`` decides on (original columns), when
        # it is not the build box. See ``build_uniform_relaxation``.
        self.logspace_box = logspace_box
        # Absolute ``time.perf_counter()`` past which ``rep`` raises
        # ``RelaxationBuildAborted`` (polled every ``_ABORT_POLL_STRIDE`` calls).
        self._abort_deadline = abort_deadline
        self._abort_polls = 0
        # #1924: the ``{Variable: Interval}`` box ``_try_convex_lift`` hands the
        # curvature certificate, built once per original box rather than per
        # lift-eligible node (an O(n_vars) rebuild per node dominated the cold build
        # of 2,000-variable models). ``(lb, ub, box)``; the certificate restores
        # every entry it narrows, so the box can be shared.
        self._cbox_cache: Optional[tuple[np.ndarray, np.ndarray, dict]] = None
        # #2394: read-only arrays of the original columns' bounds, see
        # ``_orig_box_arrays``. ``None`` until first asked for.
        self._orig_box_cache: Optional[tuple[np.ndarray, np.ndarray]] = None
        # Skip the composite convex/concave OA lift (#640 Bucket 3): it lifts the
        # whole convex node to a box-dependent epigraph aux the incremental McCormick
        # patch cannot regenerate. Skipping it keeps the objective as the plain sum
        # of its atom columns (same base-LP bound; only the lazy Kelley tangents are
        # forgone), so the fast-path relaxation stays patchable and sound.
        self.skip_convex_lift = bool(skip_convex_lift)
        # Box-independent per-model analysis (canonical DAG, reconstructed exprs,
        # DCP verdicts, compiled fns, curvature certs) — computed once, read here.
        # Falls back to the model's cache when constructed standalone (tests).
        self._analysis = analysis if analysis is not None else _get_analysis_cache(model)
        # Original (flat) box in np form, for keying the box-dependent caches.
        self._flat_lb = np.asarray(flat_lb, dtype=np.float64)
        self._flat_ub = np.asarray(flat_ub, dtype=np.float64)
        self.n_orig = int(len(flat_lb))
        self.col_lb: list[float] = list(map(float, flat_lb))
        self.col_ub: list[float] = list(map(float, flat_ub))
        self.integrality: list[int] = [0] * self.n_orig
        # #2469: the rows live in a native buffer (``discopt._rust.PyRowBuffer``),
        # ``cols . vals <= rhs`` each, in emission order. ``len()``, indexing and
        # iteration give the old ``({col: coeff}, rhs)`` entries.
        self.rows = PyRowBuffer()
        # id(CNode) -> LinForm (memoized rep; CSE: shared subexpr relaxed once)
        self._rep: dict[int, LinForm] = {}
        # The column of ``base ** e``, ``e < 0``, with its range, by ``(id(base), e)``: every
        # quotient over ``base`` and ``1 / base`` itself have the one (:func:`_poles_share`).
        self.reciprocals: dict[tuple[int, float], tuple[int, tuple[float, float]]] = {}
        # The column of a sum that :meth:`pole_argument` gave one, by ``id``.
        self.argument_cols: dict[int, int] = {}
        # id(CNode) -> (lo, hi) sound interval enclosure
        self._bounds: dict[int, tuple[float, float]] = {}
        self.coverage: dict[int, tuple[str, bool]] = {}
        # Structural varmaps over ORIGINAL columns for the legacy separators
        # (populated by the builders as they lift each product/power of bare
        # originals; see UniformRelaxation for the soundness contract).
        self.bilinear_map: dict[tuple[int, int], int] = {}
        self.monomial_map: dict[tuple[int, int], int] = {}
        self.trilinear_map: dict[tuple[int, int, int], int] = {}
        self.multilinear_map: dict[tuple[int, ...], int] = {}
        self.univariate_square_map: dict[tuple[int, int], int] = {}
        # Affine squares ``(c·x_j + d)**2`` -> aux (issue #640 Bucket 3): keyed
        # ``(var, aux) -> (coeff, const)`` so the incremental McCormick patch can
        # regenerate the box-dependent envelope in closed form.
        self.affine_square_map: dict[tuple[int, int], tuple[float, float]] = {}
        # Ratio-of-products lifts ``w = (Π x_i) / (Π y_j)`` over BARE original
        # variables with integer exponents (issue #309): keyed
        # ``((num_cols_sorted...), (den_cols_sorted...)) -> aux`` with multiplicity
        # (``x**2`` contributes its column twice). Registration is EXACT — the aux
        # equals the named quotient, tied to the originals by the recursive
        # McCormick fold — so the integer-ratio partition bound can address the
        # quotient column directly. Metadata only; no rows are added here.
        self.ratio_map: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
        # Composite convex/concave lifts (issue #632 P2): each certified-convex or
        # -concave multivariate nonlinear node the engine would otherwise decompose
        # loosely is lifted to a single aux and registered here so the existing
        # ``MccormickLPRelaxer._separate_convex`` Kelley loop adds its EXACT
        # supporting tangent at the LP point each round (outer-approximation cutting
        # planes, added lazily — not pre-seeded). A tangent of a convex function is
        # a global underestimator (concave: overestimator), so no feasible point is
        # ever cut; sound by construction. Populated by ``_try_convex_lift``.
        self.composite_multivar_specs: list = []
        # Univariate facets dropped at a vertical tangent and deferred to
        # separation (#1115) — ``SingularTangentSpec`` entries the
        # ``_separate_singular_tangent`` loop consumes. Populated by ``_emit_1d``
        # only when ``singular_tangent`` is on AND ``singular_tangent_lazy`` is
        # set; empty (and the separator inert) otherwise.
        self.singular_tangent_specs: list = []
        self.singular_tangent_seen: set = set()
        # Finite-domain trig-square selector tables (issue #640 Bucket 1), populated
        # by ``_build_power`` when it hits a ``trig(int-affine)**2`` over a small
        # finite integer domain.
        self.finite_domain_trig_square_tables: list = []
        # Univariate intrinsic atoms whose argument is affine in ONE original
        # variable (``w = fname(coeff*x_i + const)``) — recorded by
        # ``_build_univariate_call`` so the piecewise-partition refinement (#640 S8
        # AMP ``disc_state`` recovery) can add per-interval secant/tangent envelopes
        # when ``x_i`` is partitioned. Entries: ``(fname, w, var_idx, coeff, const)``.
        self.univariate_atom_specs: list[tuple[str, int, int, float, float]] = []
        # Integer powers whose BASE is affine in ONE original variable
        # (``w = (coeff*x_i + const)**p``, p >= 2) — issue #1351. These cannot go in
        # ``monomial_map``, whose key ``(i, p)`` *means* the bare ``x_i**p`` (see
        # ``single_orig_col``: registering ``(2 x_i)**2`` there would claim
        # ``x_i**2`` and be unsound). Without a channel of their own the AMP
        # partition on ``x_i`` had nothing to attach to, so refinement was inert and
        # the bound stayed pinned at the root secant. Entries:
        # ``(w, var_idx, coeff, const, p)``. GRADUATED default-ON (#1351);
        # ``DISCOPT_AFFINE_POWER_PARTITION=0`` restores the legacy unrefined path.
        self.affine_power_atom_specs: list[tuple[int, int, float, float, int]] = []
        # The powers of one original variable that are factors of a product, ``b**2`` in
        # ``a*b*b`` and ``(b + 5)**-1`` in ``a/(b + 5)``, and those of any other exponent
        # than a positive integer, ``b**1.5``: ``(w, var_idx, coeff, const, e)`` (#2943).
        # Each is a column of its own, which ``monomial_map`` may not hold (its key names
        # the power's last column only).
        self.factor_power_atom_specs: list[tuple[int, int, float, float, float]] = []
        self.affine_pow_kernel_specs: list[tuple[int, int, float, float, int]] = []
        # #2421 (see ``UniformRelaxation.affine_real_pow_kernel_specs``).
        self.affine_real_pow_kernel_specs: list[tuple[int, int, float, float, float]] = []
        # #2421 (see ``UniformRelaxation.linform_uni_kernel_specs``).
        self.linform_uni_kernel_specs: list[tuple[int, dict, float, int, float, tuple]] = []
        # ``keep_pole_shape``: a McCormick product's rows when one was held.
        self.blf_held_rows: dict[int, tuple[int, ...]] = {}
        self.blf_emit_rows: dict[int, tuple[int, ...]] = {}
        self.square_emit_rows: dict[int, tuple[int, ...]] = {}
        # #2892 (see ``UniformRelaxation.atom_emit_rows``).
        self.atom_emit_rows: dict[int, tuple[int, ...]] = {}
        # #2421 (see ``UniformRelaxation.abs_kernel_specs``).
        self.abs_kernel_specs: list[tuple[int, int, float, float, int]] = []
        self.linform_square_specs: list[tuple[int, dict, float]] = []
        # #1351 defect 2: how many atoms the LAST partition-refinement pass found
        # attached to a PARTITIONED variable. ``0`` means that pass was structurally
        # inert -- refining the partition further cannot change a single row, so the
        # AMP loop can stop instead of re-solving an identical relaxation. ``None``
        # means "not applicable" (no partitions supplied).
        self.partition_refinable_atoms: Optional[int] = None
        # The atoms no partition refines to exactness yet (:func:`_unrefined_atoms`).
        self.partition_unrefined_atoms: list[tuple[tuple[int, ...], ...]] = []
        # Affine-form product envelopes emitted by ``_emit_mccormick`` — each entry
        # ``(w, dict(A.coeffs), A.const, dict(B.coeffs), B.const)`` records the
        # box-INDEPENDENT structure of a product ``w = A*B`` of two affine forms (a
        # bare bilinear x_i*x_j, or the variable × linear-form / form × form products
        # the factorable engine folds). The native-kernel producer (#764) emits a
        # ``BlfTerm`` from each so the Rust kernel regenerates the McCormick rows per
        # box; the interval bounds are recomputed there, so only the structure is kept.
        self.bilinear_linform_specs: list[tuple[int, dict, float, dict, float]] = []
        # Row indices that are never a lifted term's envelope (see
        # ``UniformRelaxation.nonenvelope_rows``).
        self.nonenvelope_rows: list[int] = []
        # Row indices built from the box (see ``UniformRelaxation.root_box_rows``).
        self.root_box_rows: list[int] = []
        self._ivbox = _interval_box(model, flat_lb, flat_ub)
        self._domain_clip = domain_clip_enabled()
        # Validation-only: aux column -> the modeling Expression whose exact value
        # that column represents (the node itself, a relaxed power, or a McCormick
        # partial product). Lets the soundness harness set every aux to its TRUE
        # value and verify no row cuts the lifted feasible point. Opt-in (each
        # entry costs a reconstruct) so the production build stays lean.
        self.track_aux_exprs = track_aux_exprs
        # #2142: keep a vacuous ``0 <= 0`` row (no columns) wherever ``add_row``
        # drops a non-finite / ``_BIG`` row and wherever ``_emit_mccormick`` skips
        # one, so the row INDEX of everything after it does not depend on how large
        # the box is. Only the native-kernel producer asks for this: it compares
        # two builds row-for-row, and the kernel drops the same rows per box (it
        # mirrors the ``_BIG`` rule). The LP is unchanged -- a vacuous row is no
        # constraint. Other skips (``_emit_1d`` declining outright, a tangent
        # whose ``f'`` fails ``_finite``) still change the row count; the producer
        # declines on that as before. Indices land in ``shape_placeholder_rows``.
        self.keep_row_shape = keep_row_shape
        self.shape_placeholder_rows: list[int] = []
        # #2421: also hold the index of an ``_emit_1d`` tangent row that
        # ``_tangent_row`` drops (the "a tangent whose ``f'`` fails ``_finite``"
        # skip above), and of all 4 rows on a degenerate base box, so a vertical
        # tangent at a box edge or a fixed base no longer shortens the build.
        # Indices go to both ``shape_placeholder_rows`` and
        # ``tangent_placeholder_rows``. Only the producer asks for it, under
        # ``DISCOPT_KERNEL_REAL_POW``; the LP is unchanged.
        self.keep_tangent_shape = keep_tangent_shape
        self.tangent_placeholder_rows: list[int] = []
        self.fixed_base_slots: dict[int, tuple[int, ...]] = {}
        self.fixed_base_cols: dict[int, tuple[int, ...]] = {}
        self.aux_expr: dict[int, object] = {}

    # -- columns / rows ----------------------------------------------------- #
    def new_aux(self, lo: float, hi: float, integ: bool = False) -> int:
        j = len(self.col_lb)
        self.col_lb.append(float(lo))
        self.col_ub.append(float(hi))
        self.integrality.append(1 if integ else 0)
        return j

    # -- structural varmap registration (for the legacy separators) --------- #
    def single_orig_col(self, lt: LinForm) -> Optional[int]:
        """Return ``i`` iff ``lt`` is EXACTLY the bare original variable ``x_i``.

        Only a coefficient-1, zero-constant, single-original-column LinForm is a
        bare original; a scaled/shifted/aux LinForm (e.g. ``2 x_i``, ``x_i+1``, an
        aux column) is rejected. This is the soundness gate for registering a lift:
        the separators treat the registered aux as the product/power of exactly the
        *named originals*, so registering ``(2 x_i)**2`` under key ``(i, 2)`` (which
        would be ``4 x_i**2``, not ``x_i**2``) MUST be refused.
        """
        if lt.const != 0.0:
            return None
        items = [(j, c) for j, c in lt.coeffs.items() if c != 0.0]
        if len(items) != 1:
            return None
        j, c = items[0]
        if c == 1.0 and 0 <= j < self.n_orig:
            return j
        return None

    def single_var_affine(self, lt: LinForm) -> Optional[tuple[int, float]]:
        """Return ``(i, c)`` iff ``lt`` is ``c * x_i`` (one original, zero const).

        Unlike :meth:`single_orig_col` this accepts any nonzero coefficient (not
        just 1), so ``2 x_i`` is recognised as ``(i, 2.0)``. Used by the product
        builder to aggregate factors that are affine multiples of a *single*
        original into a univariate power (the ``(c x_i)·x_i == c x_i**2`` class).
        """
        if lt.const != 0.0:
            return None
        items = [(j, c) for j, c in lt.coeffs.items() if c != 0.0]
        if len(items) != 1:
            return None
        j, c = items[0]
        if 0 <= j < self.n_orig:
            return (j, c)
        return None

    def affine_single_original(self, lt: LinForm) -> Optional[tuple[int, float, float]]:
        """Return ``(i, coeff, const)`` iff ``lt`` is ``coeff*x_i + const`` over ONE
        original column, with ``coeff != 0``. Unlike :meth:`single_orig_col` this
        ADMITS a scale and a shift, because the caller records the affine data
        alongside the atom instead of claiming the bare ``x_i**p`` key (#1351).
        """
        items = [(j, c) for j, c in lt.coeffs.items() if c != 0.0]
        if len(items) != 1:
            return None
        j, c = items[0]
        if not (0 <= j < self.n_orig):
            return None
        return (j, float(c), float(lt.const))

    def affine_single_column(self, lt: LinForm) -> Optional[tuple[int, float, float]]:
        """``(j, coeff, const)`` iff ``lt`` is ``coeff*x_j + const`` over ONE column,
        original OR auxiliary, with ``coeff != 0`` (#2421). An envelope over an aux
        base is sound in the kernel exactly as over an original: the node LP bounds
        the base column by the same interval the kernel builds the rows on."""
        items = [(j, c) for j, c in lt.coeffs.items() if c != 0.0]
        if len(items) != 1:
            return None
        j, c = items[0]
        return (int(j), float(c), float(lt.const))

    def register_abs_atom(self, w: int, lt: LinForm, secant_row: int) -> None:
        """#2421: record ``w = |lt|`` for the kernel's ``AffineAbs`` term when ``lt``
        is affine in one column. ``secant_row`` is the index of the secant's slot
        (the only box-dependent row of the abs hull; ``w >= +-t`` are fixed rows)."""
        aff = self.affine_single_column(lt)
        if aff is not None:
            self.abs_kernel_specs.append((w, aff[0], aff[1], aff[2], int(secant_row)))
            return
        # ``DISCOPT_KERNEL_ABS_FORM``: a form over several columns (primary's
        # ``|x40 - x42|``) is the kernel's ``Abs`` ``UniTerm``, which regenerates
        # this one secant row per box.
        coeffs = {int(j): float(c) for j, c in lt.coeffs.items() if c != 0.0}
        if coeffs:
            self.linform_uni_kernel_specs.append(
                (int(w), coeffs, float(lt.const), _KERNEL_UNI_ATOMS_ABS, 0.0, (int(secant_row),))
            )

    def register_power(self, i: int, p: int, col: int) -> None:
        """Register an aux holding ``x_i**p`` (``p`` integer >= 2) as a monomial."""
        self.monomial_map[(i, p)] = col
        if p == 2:
            self.univariate_square_map[(i, 2)] = col

    def register_product(self, cols: list[int], col: int) -> None:
        """Register an aux holding ``prod(x_c for c in cols)`` (distinct originals).

        Bilinear (2), trilinear (3) and higher-arity (>=4) distinct-variable
        products go to the map the matching separator reads; a non-distinct or
        empty ``cols`` is ignored (never mis-registered).
        """
        if len(set(cols)) != len(cols) or len(cols) < 2:
            return
        key = tuple(sorted(cols))
        if len(key) == 2:
            self.bilinear_map[(key[0], key[1])] = col
        elif len(key) == 3:
            self.trilinear_map[(key[0], key[1], key[2])] = col
        else:
            self.multilinear_map[key] = col

    def skip_row(self) -> None:
        """A row is dropped: under ``keep_row_shape`` hold its index (#2142)."""
        if self.keep_row_shape:
            self.shape_placeholder_rows.append(len(self.rows))
            self.rows.push_empty()

    def hold_pole_slots(self) -> None:
        """``DISCOPT_KERNEL_POLE_AUX``: an ``_emit_1d`` atom whose operand box holds a
        pole (or is open) emits no row here. Hold its 4 indices, so the build keeps
        the row shape of a box that avoids the pole, and mark where: the caller
        records the atom as a kernel term, which regenerates the rows per node box
        and emits none while the node's operand box still holds the pole."""
        self.pole_hold_row = len(self.rows)
        for _ in range(4):
            self.skip_tangent_row()

    def held_pole_at(self, n0: int) -> bool:
        """Did the ``_emit_1d`` call that started at row ``n0`` hold its slots?"""
        return self.keep_pole_shape and self.pole_hold_row == n0

    def skip_tangent_row(self) -> None:
        """An ``_emit_1d`` tangent is dropped: under ``keep_tangent_shape`` hold its
        index (#2421)."""
        if self.keep_tangent_shape:
            self.tangent_placeholder_rows.append(len(self.rows))
            self.shape_placeholder_rows.append(len(self.rows))
            self.rows.push_empty()

    def add_row(self, coeffs: dict[int, float], rhs: float) -> None:
        # Drop rows whose payload is not finite/usable — the interval floor stands.
        # The buffer applies the old test (rhs and every coefficient finite and
        # below ``_BIG``) and keeps only the nonzero coefficients.
        if not self.rows.push_dict(coeffs, rhs):
            self.skip_row()

    # -- box-independent analysis read-through helpers (issue #632 EP1) ------- #
    def _expr(self, node: CNode):
        """Reconstructed :class:`Expression` for ``node`` (box-independent, pinned).

        Cached on the model so a node is reconstructed once for the model's life.
        Pinning also kills the historical stale-``id()`` hazard: ``evaluate_interval``
        memoizes by ``id(expr)``, and a transient reconstruct tree could be GC'd and
        its ``id()`` reused for a DIFFERENT node — a shared memo would then return an
        unsound bound. The pinned tree keeps ``id(expr)`` stable and live.
        """
        cache = self._analysis.expr
        nid = id(node)
        e = cache.get(nid)
        if e is None:
            e = reconstruct(node, self.model, self._analysis.flat_expr)
            cache[nid] = e
        return e

    def _dcp(self, node: CNode):
        """Global DCP curvature verdict of ``node`` (box-independent; ``None`` on
        classifier failure — the same abstain the inline try/except produced)."""
        cache = self._analysis.dcp
        # #1662: the verdict depends on the flag, so it is part of the key.
        persp = _perspective_oa_active()
        key = (id(node), persp)
        v = cache.get(key, _UNSET)
        if v is not _UNSET:
            return v
        from discopt._relax.convexity import Curvature as _Curv
        from discopt._relax.convexity import classify_expr

        if dcp_exact_quadratic_enabled():
            from discopt._relax.convex_tangent_rows import exact_quadratic_curvature

            # #2487: a quadratic with a constant definite Hessian is globally convex
            # (concave) -- the DCP verdict itself -- so no rule walk is needed. The
            # walk of a dense quadratic is one long, uninterruptible pass (5.4 s on
            # ``pedigree_ex485``'s coancestry row inside a 30 s solve); this is ~0.03 s.
            # ``None`` proves nothing and falls through to the walk.
            fast = exact_quadratic_curvature(self._expr(node), self.model)
            if fast is not None:
                v = _Curv.CONVEX if fast == "convex" else _Curv.CONCAVE
                cache[key] = v
                return v
        from discopt._relax.convexity.rules import (
            _DEADLINE_KEY,
            _VISIT_COUNT_KEY,
            ConvexityBudgetExceeded,
            perspective_proof_scope,
        )

        # #1520: no broad except. ``classify_expr`` answers ``Curvature.UNKNOWN`` for
        # anything it cannot prove; its only raise is the deadline abort, armed here
        # only when this build has an abort deadline. #1757: one classification of a
        # dense objective sum is a single long walk (20 s on QPLIB_2880), so the
        # build's own per-``rep`` poll cannot see the deadline pass inside it. The
        # expiry is the build's abort, and is reported as one; no verdict is cached.
        armed: Optional[dict] = None
        if self._abort_deadline is not None:
            armed = {_DEADLINE_KEY: self._abort_deadline, _VISIT_COUNT_KEY: [0]}
        try:
            with perspective_proof_scope(persp):
                v = classify_expr(self._expr(node), self.model, armed)
        except ConvexityBudgetExceeded as exc:
            raise RelaxationBuildAborted(
                f"relaxation build passed its abort deadline in a DCP check: {exc}"
            ) from exc
        cache[key] = v
        return v

    def _compiled(self, node: CNode):
        """``(value_fn, grad_fn)`` for ``node`` (the *function of x*, box-independent),
        or ``None`` if compilation failed (the same abstain as the inline path).

        The returned fns are lazy, byte-neutral :class:`_TracedEvalFn` wrappers
        (issue #632 EP5): ``compile_expression`` (which only builds a Python DAG
        closure, no trace) stays eager so the lift/no-lift decision is byte-identical
        to before, but the expensive autodiff/DAG-walk trace is deferred to the first
        ``_separate_convex`` use and then reused (``eval_jaxpr``) for the model's life
        instead of re-linearizing on every round — see :class:`_TracedEvalFn`.
        """
        cache = self._analysis.compiled
        nid = id(node)
        v: object = cache.get(nid, _UNSET)
        if v is not _UNSET:
            return v
        import os

        # An EXPLICITLY set opt-in flag is honoured before a default. This block
        # used to sit *below* the tape arm, which made `DISCOPT_ANALYTIC_SEPGRAD=1`
        # a dead flag on every default install once the tape graduated to ON: the
        # tape answered every node, the analytic path was never constructed, and
        # nothing said so. That is the swallowed-option failure mode -- a flag the
        # user set, honoured nowhere, with no log and no error.
        #
        # Ordering the explicit flag first changes nothing for a default install
        # (the flag is default-OFF), and a node the analytic path declines still
        # falls through to the tape below, so the graduated default keeps every
        # node the analytic table cannot cover. (Before #75 that sentence ended
        # "and then to JAX"; a node neither path can lower now abstains from the
        # lift instead -- see the tape arm below.)
        if os.environ.get("DISCOPT_ANALYTIC_SEPGRAD") == "1":
            global _analytic_sepgrad_preempt_warned
            if not _analytic_sepgrad_preempt_warned:
                _analytic_sepgrad_preempt_warned = True
                logger.warning(
                    "DISCOPT_ANALYTIC_SEPGRAD=1: the analytic separation gradients "
                    "preempt the default tape path for every node they support "
                    "[analytic-sepgrad-preempts-tape]. Unset it to restore the "
                    "graduated default."
                )
            v = self._compiled_analytic(node)
            if v is not None:
                cache[nid] = v
                return v
            # fall through on any construction failure (soundness: a missing
            # analytic atom must not silently drop separation).

        # Default ON since the §5 panel (see `_compiled_tape`); `DISCOPT_SEPGRAD=jax`
        # is the opt-out and the JAX arm below is kept intact beneath it.
        # `pounce_usable` also covers POUNCE being absent or too old, which would
        # otherwise raise ModuleNotFoundError out of `try_compile` -- not an
        # `UnsupportedForTape`, so it would escape the fallback and crash.
        from discopt._tape_nlp_evaluator import pounce_usable

        if os.environ.get("DISCOPT_SEPGRAD", "tape").strip().lower() != "jax" and pounce_usable():
            v = self._compiled_tape(node)
            if v is None:
                # #75: a node the tape cannot lower ABSTAINS from the composite-
                # convex lift; it does NOT fall through to JAX. This used to be a
                # silent fall-through, and it was the last route by which a
                # default solve could still import JAX (measured at 211 modules).
                #
                # Abstaining is sound, and not by a new argument -- it is the
                # behaviour two sibling guards in `_lift` already rely on. A node
                # with non-finite bounds, and a node above the #358 conditioning
                # magnitude, both return `None` there and "stay on the sound
                # term-by-term decomposition path". The lift only ever ADDS outer-
                # approximation rows on top of that decomposition, so it "can
                # tighten, never loosen" (see `_lift`); declining it yields a
                # possibly weaker but always valid relaxation. An unlowerable node
                # now behaves exactly like an ill-conditioned one.
                #
                # Counted and warned once so the weakening is never silent: the
                # bound stays sound but may be looser, and the operator wants an
                # NlExpr lowering. Never observed to fire -- 66 in-repo instances,
                # 139 off-corpus MINLPLib instances (JAX_LEAKS=0, which is exactly
                # this path not firing), 734 lift-node compiles at 100% coverage.
                global _tape_unlowerable_nodes, _tape_unlowerable_warned
                _tape_unlowerable_nodes += 1
                if not _tape_unlowerable_warned:
                    _tape_unlowerable_warned = True
                    logger.warning(
                        "the tape could not lower this node's expression, so it abstains "
                        "from the composite-convex lift [tape-sepgrad-unlowerable]. The "
                        "bound stays sound but may be looser. Please report the model -- "
                        "the operator needs an NlExpr lowering."
                    )
            cache[nid] = v
            return v

        # Reached only when JAX separation was asked for explicitly
        # (`DISCOPT_SEPGRAD=jax`, the graduated flag's opt-out that CLAUDE.md §5
        # requires stay intact) or when POUNCE is absent/too old and there is no
        # tape to use at all. Never on a default install.
        from discopt._optional_jax import require_jax

        require_jax("JAX separation gradients (DISCOPT_SEPGRAD=jax, or POUNCE unavailable)")
        import jax
        import jax.numpy as jnp

        from discopt._relax.dag_compiler import compile_expression

        # #1520: narrowed. ``compile_expression`` refuses an operator it has no
        # lowering for with ``ValueError`` (unknown op/function/norm) or
        # ``TypeError`` (unhandled expression type); the node then abstains from the
        # lift, which only ever ADDS rows, so the relaxation stays valid. ``jax.grad``
        # and ``_TracedEvalFn`` are lazy wrappers that trace nothing here.
        try:
            f = compile_expression(self._expr(node), self.model)
        except (ValueError, TypeError):
            v = None
        else:
            grad_f = jax.grad(lambda xv: jnp.reshape(f(xv), ()))
            v = (_TracedEvalFn(f), _TracedEvalFn(grad_f))
        cache[nid] = v
        return v

    def _compiled_tape(self, node: CNode):
        """``(value_fn, grad_fn)`` for the Kelley separation tangent, from the
        POUNCE Rust AD tape — no JAX (issue #75, Stage 2).

        The cut ``d >= g(x0) + grad g(x0)·(x - x0)`` needs exactly ``g(x0)`` and
        ``grad g(x0)``, which is precisely what a tape supplies. Returns ``None``
        when the node has no tape lowering, so the caller keeps the JAX path.

        Why this and not ``_compiled_analytic``: the interval-AD engine covers 6
        of ~30 DAG operators; the tape covers all the scalar ones. Measured on the
        real call site over 734 lift-node compiles across the corpus — 100%
        coverage, 2202 points compared, max rel drift 2.08e-16 on value and
        1.90e-16 on gradient, versus the analytic path's 8.53e-14.

        **Bound-CHANGING, and deliberately gated.** Nonzero drift is enough:
        ``jax.jit`` was rejected on this exact path at ~7e-15 (see the
        ``_TracedEvalFn`` docstring) because the Kelley loop is path-dependent, so
        a different last ulp can change the cut sequence and hence the bound. The
        tape is ~40x tighter than that threshold but not bit-identical, so it
        stayed flag-gated until the CLAUDE.md §5 panel passed both bars. Default
        ON since ``a2fb90d2``; ``DISCOPT_SEPGRAD=jax`` is the opt-out.

        Unlike ``NlProblem``, ``NlExpr`` is not an ``unsendable`` pyclass, so one
        expression is safely shared across the solver's worker threads — verified,
        not assumed (``NlProblem``'s thread affinity produced a false ``infeasible``
        in Stage 3).
        """
        from discopt._nl_expr_compiler import try_compile

        expr = try_compile(self._expr(node), self.model)
        if expr is None:
            return None

        def value_fn(x, _e=expr):
            return _e.eval([float(t) for t in np.asarray(x).ravel()])

        def grad_fn(x, _e=expr):
            return np.asarray(_e.gradient([float(t) for t in np.asarray(x).ravel()]), dtype=float)

        # Marks these as accepting/returning plain numpy, so ``_separate_convex``
        # can skip importing ``jax.numpy`` purely to marshal an argument.
        value_fn.numpy_native = True  # type: ignore[attr-defined]
        grad_fn.numpy_native = True  # type: ignore[attr-defined]
        return (value_fn, grad_fn)

    @staticmethod
    def _analytic_probe_point(variables) -> "np.ndarray":
        """A finite point inside the declared box, for the analytic-atom probe.

        ``0.5 * (lb + ub)`` — the obvious choice, and the one used before #75 — is
        ``+inf`` for a half-open box and ``NaN`` for a free variable. Every atom on
        such a model then probed non-finite and was rejected as "uncovered",
        regardless of whether the interval-AD table supported it. Measured on
        ``dispatch`` (``x3`` free) that silently cost the whole model its analytic
        separation gradients.

        Half-open boxes step one unit in from the finite side; a fully free
        variable probes at the origin. The point is only used to decide whether an
        atom is *supported*, never to build a cut, so any interior point does.
        """
        pts = []
        for v in variables:
            if v.size == 0:
                continue
            lo = float(np.ravel(v.lb)[0])
            hi = float(np.ravel(v.ub)[0])
            lo_f, hi_f = np.isfinite(lo), np.isfinite(hi)
            if lo_f and hi_f:
                p = 0.5 * (lo + hi)
            elif lo_f:
                p = lo + 1.0
            elif hi_f:
                p = hi - 1.0
            else:
                p = 0.0
            pts.extend([p] * v.size)  # one entry per flat column
        return np.array(pts, dtype=np.float64)

    def _compiled_analytic(self, node: CNode):
        """F2′ spike: ``(value_fn, grad_fn)`` computed analytically over the engine's
        own factorable IR via forward-mode interval AD at a *point* box, with NO JAX.

        The separation cut ``d ≥ g(x₀) + ∇g(x₀)·(x−x₀)`` needs ``g(x₀)`` and
        ``∇g(x₀)``; ``g`` is a known factorable expression, so its gradient is the
        exact derivative of the IR — computed here by pinning every variable to its
        point value (``Interval.point``) so the AD's gradient interval collapses to
        the exact point gradient. Deterministic (no XLA float reordering) and
        JAX-free on the hot path. Returns ``None`` if the atom set isn't covered
        (caller falls back to JAX). Gated by ``DISCOPT_ANALYTIC_SEPGRAD``.
        """
        import numpy as _np

        from discopt._relax.convexity.interval import Interval as _Ivl
        from discopt._relax.convexity.interval_ad import _flat_size, interval_hessian

        expr = self._expr(node)
        model = self.model
        variables = model._variables
        # Prefix-sum flat offsets (mirrors interval_ad._offset_map).
        offs: list[int] = []
        acc = 0
        for _v in variables:
            offs.append(acc)
            acc += _v.size
        n_flat = _flat_size(model)

        # Probe once at the box midpoint so an uncovered atom (unbounded/NaN
        # gradient) is caught HERE and we fall back to JAX, rather than silently
        # emitting no cut deep in the tree.
        probe = self._analytic_probe_point(variables)

        def _box_at(xv):
            xa = _np.asarray(xv, dtype=_np.float64).ravel()
            box = {}
            for _v, off in zip(variables, offs):
                sl = xa[off : off + _v.size]
                box[_v] = _Ivl(sl.astype(_np.float64), sl.astype(_np.float64))
            return box

        def _eval(xv):
            ad = interval_hessian(expr, model, _box_at(xv))
            val = float(_np.asarray(ad.value.lo).ravel()[0])
            g = _np.asarray(ad.grad.lo, dtype=_np.float64).ravel()
            return val, g

        # Reject an atom the interval-AD table does not COVER; do not reject a
        # covered atom merely because this one probe point is out of its domain.
        #
        # The two look alike at a glance — both give a non-finite probe value —
        # but they are different failures and only the first is ours. An
        # abstention (`interval_ad._unbounded`) densifies to the exact signature
        # ``value = (-inf, +inf)``; a covered atom evaluated on a *point* box
        # yields a degenerate interval, NaN at worst (``log`` of a box that
        # straddles zero, measured on gkocis/oaer). Rejecting the second case
        # sent covered atoms to JAX for no reason.
        #
        # Accepting it is sound: the consumer already drops any cut whose value
        # or gradient is non-finite (``mccormick_lp._separate_convex``, "a
        # missing cut is always safe"), so a bad point costs a cut, never
        # correctness. The uncovered-atom guard itself is unchanged.
        # #1520: narrowed. The probe is the only call here with a documented
        # decline -- ``interval_hessian``'s ``ValueError`` (array variables or
        # leaves, multi-dim indexing, ``IntervalHessianTooLarge``) -- and the node
        # then abstains from the analytic path and falls through to the tape. The
        # rest of this method (imports, the offset map, the closures) cannot fail on
        # a valid model, so a defect in it propagates instead of reading as
        # "atom not covered".
        try:
            ad_probe = interval_hessian(expr, model, _box_at(probe))
        except ValueError:
            return None
        lo0 = float(_np.asarray(ad_probe.value.lo).ravel()[0])
        hi0 = float(_np.asarray(ad_probe.value.hi).ravel()[0])
        if _np.isneginf(lo0) and _np.isposinf(hi0):
            return None  # atom not covered by interval_ad → JAX fallback

        pg = _np.asarray(ad_probe.grad.lo, dtype=_np.float64).ravel()
        if pg.size != n_flat:
            return None  # gradient shape disagrees with the flat layout

        # One shared eval per (value_fn, grad_fn) pair: _separate_convex calls
        # value_fn(xv) then grad_fn(xv) with the SAME xv each round. Key the
        # 1-entry memo on the point's CONTENT (not id(xv) — object ids are
        # recycled after GC, so a later round could collide with a freed xv and
        # return a stale point's (value, grad)).
        _memo: dict = {}

        def _shared(xv):
            k = _np.asarray(xv, dtype=_np.float64).tobytes()
            hit = _memo.get(k)
            if hit is None:
                hit = _eval(xv)
                _memo.clear()
                _memo[k] = hit
            return hit

        def value_fn(xv):
            return _shared(xv)[0]

        def grad_fn(xv):
            return _shared(xv)[1]

        return (value_fn, grad_fn)

    def _shared_box_bytes(self) -> tuple[bytes, bytes]:
        """``(lb.tobytes(), ub.tobytes())`` of the full box, as shared objects (#2293).

        A cache key over the full box (a node whose support hides behind an
        ``opaque`` subtree, and the implied-range cache) used to carry its own
        copy of these bytes, ``2 * 8 * n`` of them per *node*. On a 14,336-row
        model that was 230 KB a key and 2.9 GB for one root build. Canonicalizing
        the bytes through a dict makes every key over the same box hold the same
        object: the keys compare and hash exactly as before (same bytes), so every
        cache hit and miss is unchanged, and the box is stored once per distinct
        box instead of once per node.

        Computed per call, as the bytes always were, rather than cached on the
        builder: ``np.asarray`` does not copy, so the box is read as it stands.
        The canonical map only drops sharing when it is cleared at its cap; keys
        already in a cache keep the objects they hold, so clearing it can never
        make two different boxes compare equal.
        """
        canon = self._analysis.box_bytes
        out = []
        for raw in (self._flat_lb.tobytes(), self._flat_ub.tobytes()):
            shared = canon.get(raw)
            if shared is None:
                if len(canon) >= _BOX_BYTES_CAP:
                    canon.clear()
                canon[raw] = shared = raw
            out.append(shared)
        return out[0], out[1]

    def _support_box_key(self, node: CNode) -> tuple:
        """Box-dependent cache key ``(id(node), lb.bytes, ub.bytes)`` restricted to
        the node's support columns (full box for opaque-hiding subtrees)."""
        sc = self._analysis.support_cols
        nid = id(node)
        cols = sc.get(nid, _UNSET)
        if cols is _UNSET:
            cols = _node_support_cols(node)
            sc[nid] = cols
        if cols is None:
            return (nid, *self._shared_box_bytes())
        elif cols:
            idx = np.asarray(cols, dtype=np.intp)
            lb, ub = self._flat_lb[idx], self._flat_ub[idx]
        else:  # no variables (e.g. a constant node): box-independent enclosure
            lb = ub = _EMPTY_BOX
        return (nid, lb.tobytes(), ub.tobytes())

    def _curvature_cert(
        self,
        node: CNode,
        idxs: list[int],
        flat_lb: np.ndarray,
        flat_ub: np.ndarray,
        cbox: dict,
    ) -> Optional[str]:
        """Interval-Hessian curvature verdict of ``node`` over the box, with monotone
        inheritance (see the module note). Matches ``_multivar_box_curvature`` exactly
        on a fresh cache; on a hit it returns a proven super-box's verdict (byte-
        identical by inclusion-monotonicity) or skips re-proving an abstained box that
        is not meaningfully smaller.
        """
        nid = id(node)
        lo = self._flat_lb[np.asarray(idxs, dtype=np.intp)]
        hi = self._flat_ub[np.asarray(idxs, dtype=np.intp)]
        # 1) Proven-box inheritance: convex/concave on a super-box holds (and re-proves
        #    with the same verdict) on every sub-box — byte-identical to a fresh call.
        for plo, phi, proven in self._analysis.hessian_certs.get(nid, ()):
            if _box_subset(lo, hi, plo, phi):
                return proven
        # 2) Abstained-box shortcut: skip re-proving when the query is a subset that is
        #    not meaningfully smaller (every width >= 0.5x the abstained width). Curvature
        #    can resolve on a >=2x-smaller box, so those are re-proven; abstaining longer
        #    is sound (only looser).
        for alo, ahi in self._analysis.hessian_abstain.get(nid, ()):
            if _box_subset(lo, hi, alo, ahi) and bool(np.all((hi - lo) >= 0.5 * (ahi - alo))):
                return None
        # 3) Prove afresh and record the outcome (support-restricted, capped) --
        #    unless the box holds a point where the Hessian is provably indefinite.
        #    Then the proof must abstain (``_certified_indefinite_at``), so ``None`` is
        #    its verdict without running it, and the abstained box is recorded as
        #    if it had run. A node that has abstained before gets its query-box
        #    midpoint tested (one point Hessian) when no stored witness covers the box;
        #    a node that never abstained is proven directly, so a convex node pays
        #    nothing. Measured on GDPlib ex_633 (hull): 321 of 375 abstaining proofs
        #    had an indefinite midpoint.
        from discopt._relax.milp_relaxation import (
            _certified_indefinite_at,
            _multivar_box_curvature,
        )

        sel = np.asarray(idxs, dtype=np.intp)
        q_lo = np.asarray(flat_lb, dtype=np.float64)[sel]
        q_hi = np.asarray(flat_ub, dtype=np.float64)[sel]
        witnessed = _DISCOPT_CURV_WITNESS and any(
            bool(np.all(q_lo <= w) and np.all(w <= q_hi))
            for w in self._analysis.hessian_witness.get(nid, ())
        )
        if (
            _DISCOPT_CURV_WITNESS
            and not witnessed
            and nid in self._analysis.hessian_abstain
            and np.all(np.isfinite(q_lo))
            and np.all(np.isfinite(q_hi))
        ):
            mid = 0.5 * q_lo + 0.5 * q_hi
            if _certified_indefinite_at(self._expr(node), self.model, idxs, mid, cbox):
                witnessed = True
                found = self._analysis.hessian_witness.setdefault(nid, [])
                found.append(mid)
                if len(found) > _CERT_LIST_CAP:
                    del found[0]
        if witnessed:
            verdict = None
        else:
            verdict = cast(
                Optional[str],
                _multivar_box_curvature(
                    self._expr(node),
                    self.model,
                    idxs,
                    flat_lb,
                    flat_ub,
                    cbox,
                    abort_deadline=self._abort_deadline,
                    indefinite_probe=_DISCOPT_CURV_WITNESS,
                ),
            )
        if verdict == "convex" or verdict == "concave":
            certs = self._analysis.hessian_certs.setdefault(nid, [])
            certs.append((lo, hi, verdict))
            if len(certs) > _CERT_LIST_CAP:
                del certs[0]
        else:
            abstained = self._analysis.hessian_abstain.setdefault(nid, [])
            abstained.append((lo, hi))
            if len(abstained) > _CERT_LIST_CAP:
                del abstained[0]
        return verdict

    # -- interval enclosure of a node over the box (AVM bound propagation) --- #
    def bounds(self, node: CNode) -> tuple[float, float]:
        cached = self._bounds.get(id(node))
        if cached is not None:
            return cached
        if node.kind == "prod":
            fast = self._var_product_bounds(node)
            if fast is not None:
                self._bounds[id(node)] = fast
                return fast
        # Cross-build cache (issue #632 EP1): keyed by (id(node), support-box bytes),
        # so branching on one variable invalidates only the enclosures of nodes that
        # depend on it. The reconstructed tree is pinned (``_expr``), which kills the
        # historical stale-``id()`` hazard the WARNING here used to describe:
        # ``evaluate_interval`` memoizes by ``id(expr)``, and a transient reconstruct
        # tree could be GC'd with its ``id()`` reused for a different node, so a shared
        # memo would return an UNSOUND, nondeterministic bound. With the pinned tree
        # ``id(expr)`` stays stable/live, and the box-keyed cache below is a pure
        # function of (node, box) — every hit is byte-identical to a fresh evaluation.
        box_cache = self._analysis.bounds_by_box
        key = self._support_box_key(node)
        hit = box_cache.get(key)
        if hit is not None:
            self._bounds[id(node)] = hit
            return hit
        enc = evaluate_interval(
            self._expr(node), self.model, self._ivbox, where_defined=self._domain_clip
        )
        enc_lo = np.asarray(enc.lo)
        enc_hi = np.asarray(enc.hi)
        if enc_lo.size != 1 or enc_hi.size != 1:
            # Every CNode is scalar by construction; an array enclosure means an
            # array-valued subexpression reached a scalar slot. Say so, instead of
            # numpy's "only 0-dimensional arrays can be converted" (#1493).
            raise ValueError(
                f"relaxation invariant violated: {node.kind} node {self._expr(node)!r} "
                f"has an array-valued interval enclosure of shape {enc_lo.shape}"
            )
        lo = float(enc_lo.reshape(()))
        hi = float(enc_hi.reshape(()))
        if not (math.isfinite(lo)):
            lo = -math.inf
        if not (math.isfinite(hi)):
            hi = math.inf
        result = (lo, hi)
        if len(box_cache) >= _BOUNDS_CACHE_CAP:
            box_cache.clear()
        box_cache[key] = result
        self._bounds[id(node)] = result
        return result

    def _var_product_bounds(self, node: CNode) -> Optional[tuple[float, float]]:
        """:meth:`bounds` of a product of plain variables, without the walk (#2469).

        ``x_i * x_j * ...`` (every factor a ``var`` at exponent 1, at most
        ``_RECONSTRUCT_FOLD_WIDTH`` of them) reconstructs to the left fold
        ``flat[i] * flat[j] * ...``, and ``evaluate_interval`` encloses that by
        reading each factor's box entry, which ``_interval_box`` builds from the
        same ``flat_lb``/``flat_ub`` as ``_flat_lb``/``_flat_ub``, and multiplying
        left to right with the 0-d ``Interval.__mul__``. This does the same
        multiplications in the same order with that product's float core, so the
        result is the same bits; ``test_2469_var_product_bounds`` checks it. It
        skips the reconstruct, the support-box key and the evaluator's walk: about
        20% of the kernel build of a model whose atoms are all bilinear terms.
        ``None`` for any other product: the general path handles it.
        """
        (exps,) = node.payload
        children = node.children
        if len(children) > _RECONSTRUCT_FOLD_WIDTH:
            return None
        for e, c in zip(exps, children):
            if e != 1.0 or c.kind != "var":
                return None
        lb, ub = self._flat_lb, self._flat_ub
        j = children[0].payload
        lo, hi = float(lb[j]), float(ub[j])
        for c in children[1:]:
            k = c.payload
            lo, hi = mul_scalar_floats(lo, hi, float(lb[k]), float(ub[k]))
        # The general path's normalization: a non-finite end is the infinite one.
        if not math.isfinite(lo):
            lo = -math.inf
        if not math.isfinite(hi):
            hi = math.inf
        return lo, hi

    def denominator_bounds(self, node: CNode) -> tuple[float, float]:
        """:meth:`bounds` of a negative power's BASE, narrowed by the linear rows.

        #2012: when the box interval of an affine base holds 0 and
        ``DISCOPT_IMPLIED_DENOMINATOR`` is on, it is intersected with the range the
        model's linear rows imply over THIS build's box. Every feasible point of the
        box satisfies those rows, so the narrowed interval still contains the base's
        value at every feasible point, which is all the envelope rows built on it
        need. The narrowed value replaces the build's own cached enclosure, so every
        consumer in this build sees the same interval.
        """
        lo, hi = self.bounds(node)
        if not (lo <= 0.0 <= hi) or node.kind != "sum" or not is_affine(node):
            return lo, hi
        if not _implied_denominator_enabled():
            return lo, hi
        from discopt._relax.poles import _LP_RANGE_MAX_SIZE, _LinearRows

        n = self.n_orig
        if max(n, len(self.model._constraints)) > _LP_RANGE_MAX_SIZE:
            return lo, hi
        key = (id(node), *self._shared_box_bytes())
        rng = self._analysis.implied_by_box.get(key)
        if rng is None:
            from discopt._relax.problem_classifier import (
                _extract_linear_coefficients_sparse,
                _NotLinearError,
            )

            rows = self._analysis.linear_rows
            if rows is None:
                rows = _LinearRows(self.model)
                self._analysis.linear_rows = rows
            if rows.n != n:
                return lo, hi
            try:
                terms, const = _extract_linear_coefficients_sparse(self._expr(node), self.model, n)
            except _NotLinearError:
                return lo, hi
            rows.lb, rows.ub = self._flat_lb, self._flat_ub
            rng = rows.safe_range(terms, const)
            if len(self._analysis.implied_by_box) >= _BOUNDS_CACHE_CAP:
                self._analysis.implied_by_box.clear()
            self._analysis.implied_by_box[key] = rng
        nlo, nhi = max(lo, rng[0]), min(hi, rng[1])
        if nlo > nhi:
            # The rows admit no point of this box (a proof of infeasibility we do
            # not act on here): keep the box interval, which is always valid.
            return lo, hi
        self._bounds[id(node)] = (nlo, nhi)
        return nlo, nhi

    def _orig_box_arrays(self, idxs) -> tuple[np.ndarray, np.ndarray]:
        """``(lb, ub)`` over the original columns, as read-only arrays.

        #2394: callers used to copy ``col_lb[:n_orig]``/``col_ub[:n_orig]`` into fresh
        arrays per node, O(n_orig) per term and quadratic over a build: 58 s of a
        404 s build on ``autocorr_bern55-41``'s 33,265-column multilinear split.
        The builder only ever tightens aux columns, so the arrays are built once and
        shared. They are rebuilt whenever an entry the caller reads (``idxs``, its
        node's support) differs from the live lists, so a future write to an
        original column costs a rebuild, never a stale bound.
        """
        c = self._orig_box_cache
        if c is not None and all(
            c[0][j] == self.col_lb[j] and c[1][j] == self.col_ub[j] for j in idxs
        ):
            return c
        lb = np.asarray(self.col_lb[: self.n_orig], dtype=np.float64)
        ub = np.asarray(self.col_ub[: self.n_orig], dtype=np.float64)
        lb.flags.writeable = False
        ub.flags.writeable = False
        self._orig_box_cache = (lb, ub)
        return lb, ub

    # -- the recursive representation walk (bottom-up) ---------------------- #
    def poll_abort(self, what: str, every: Optional[int] = None) -> None:
        """Raise :class:`RelaxationBuildAborted` once ``abort_deadline`` has passed,
        reading the clock each ``every``-th call (``_ABORT_POLL_STRIDE`` of them). Polled
        by ``rep``, by the piecewise refinement of a product (one can take 0.1 s, so
        ``every=1``) and by the RLT passes, which add rows outside it (#2492: on
        nd_netgen-3000-1-1-b-b-ns_7 the linear-equality RLT pass ran 16 s past a
        4.5 s abort deadline, which the one check before the passes could not see)."""
        if self._abort_deadline is None:
            return
        self._abort_polls += 1
        stride = _ABORT_POLL_STRIDE if every is None else every
        if self._abort_polls % stride == 0 and time.perf_counter() >= self._abort_deadline:
            raise RelaxationBuildAborted(
                f"relaxation build passed its abort deadline after "
                f"{self._abort_polls} polls ({what})"
            )

    def pole_argument(self, node: CNode) -> LinForm:
        """:meth:`rep` of the argument of a function with a pole. A sum that several such
        functions take (:func:`_met_twice`) is a column of its own: what one of them proves of
        its sign is lost to the others while no column holds it. That of one shifted variable is
        no exception: the pole of ``3 x - 0.7`` is no number, so no split of ``x`` has it at its
        end. On every box, the columns of two builds being the same."""
        form = self.rep(node)
        if (len(form.coeffs) < 2 and form.const == 0.0) or not _poles_share():
            return form
        twice = self._analysis.met_twice
        if twice is None:
            twice = self._analysis.met_twice = _met_twice(self._analysis.dag)
        if id(node) not in twice:
            return form
        t = self.argument_cols.get(id(node))
        if t is None:
            t = self.argument_cols[id(node)] = self.new_aux(*self.bounds(node))
            if self.track_aux_exprs:
                self.aux_expr[t] = self._expr(node)
            self.add_row({**form.coeffs, t: -1.0}, -form.const)
            self.add_row({**{j: -c for j, c in form.coeffs.items()}, t: 1.0}, form.const)
        return LinForm.col(t)

    def reciprocal(self, base: CNode, e: float) -> Optional[tuple[int, tuple[float, float]]]:
        """The column that holds ``base ** e`` already, with its range, if one does."""
        return self.reciprocals.get((id(base), float(e)))

    def share(self, base: CNode, e: float, w: int, bounds: tuple[float, float]) -> None:
        """``w = base ** e``, within ``bounds``, is there for whatever else has it."""
        if e < 0.0 and _poles_share():
            self.reciprocals[id(base), float(e)] = (w, bounds)

    def rep(self, node: CNode) -> LinForm:
        cached = self._rep.get(id(node))
        if cached is not None:
            return cached
        self.poll_abort("node relaxations")
        out = None if self.skip_convex_lift else self._try_convex_lift(node)
        # #2421: under ``skip_convex_lift`` the producer still asks which nodes the
        # cold build WOULD lift (an exact OA lift the native kernel does not have).
        ask_lift = out is None and self.record_lift_cols is not False and self.skip_convex_lift
        if out is None:
            out = self._rep_impl(node)
        # The certificate (a DCP walk, then an interval Hessian) only matters for a
        # node relaxed to one aux column, so it is asked for only then. It adds no
        # column or row, so asking after ``_rep_impl`` changes nothing else. Asked of
        # every node it was 6.9 s of a 12.1 s profiled spec build on
        # gastrans582_cool12 (8171 calls; ``performance-plan.md`` section 164).
        if ask_lift and out.const == 0.0 and len(out.coeffs) == 1:
            # The node is one atom's aux (``sqrt(sum of squares)``); a sum the cold
            # build lifts is relaxed term by term here, by its own terms.
            ((j, cj),) = out.coeffs.items()
            asked = self.record_lift_cols
            wanted = asked is True or (isinstance(asked, frozenset) and int(j) in asked)
            if cj == 1.0 and wanted and self._lift_certificate(node) is not None:
                self.lift_certified_cols.add(int(j))
                forms = self._norm_forms(node)
                if forms is not None:
                    self.norm_specs[int(j)] = forms
        self._rep[id(node)] = out
        return out

    def _norm_forms(self, node: CNode) -> Optional[list]:
        """#2421 (``DISCOPT_KERNEL_NORM_OA``): the forms ``u_i`` of a Euclidean norm.

        ``node`` is ``sqrt(sum_i c_i L_i**2 + c_0)``, or the same written
        ``(...)**0.5``, with every ``c_i > 0`` and ``c_0 >= 0``, ``L_i`` the
        representation of the squared operand: then the node equals ``||u||`` with
        ``u_i = sqrt(c_i) L_i`` (and ``sqrt(c_0)`` as a constant form). Anything else
        is ``None``. ``L_i`` is exact at every true lifted point (an aux column equals
        its node there), which is all the kernel's ``w >= g . u`` rows need.
        """
        is_sqrt = node.kind == "call" and node.payload == "sqrt"
        # ``(...)**0.5`` is the same node (ex8_6_2's pairwise distances).
        is_half = node.kind == "pow" and float(node.payload) == 0.5
        if not (is_sqrt or is_half) or len(node.children) != 1:
            return None
        arg = node.children[0]
        if arg.kind != "sum":
            return None
        coeffs, const = arg.payload
        if not (math.isfinite(float(const)) and float(const) >= 0.0):
            return None
        forms = []
        for c, ch in zip(coeffs, arg.children):
            c = float(c)
            if not (c > 0.0 and math.isfinite(c)):
                return None
            if ch.kind != "pow" or float(ch.payload) != 2.0 or len(ch.children) != 1:
                return None
            lf = self.rep(ch.children[0])
            r = math.sqrt(c)
            forms.append(
                ({int(k): r * float(v) for k, v in lf.coeffs.items()}, r * float(lf.const))
            )
        if float(const) > 0.0:
            forms.append(({}, math.sqrt(float(const))))
        return forms or None

    # -- composite convex/concave lift (issue #632 P2) ---------------------- #
    def _lift_eligible(self, node: CNode) -> bool:
        """Structural pre-filter: is ``node`` a multivariate nonlinear node the
        atom decomposition relaxes *loosely* (so a convex OA lift can only help)?

        Mirrors the deleted federation gate ``_should_claim_composite_multivar``:
        a composite univariate call (non-affine arg), a jointly-convex multivar
        intrinsic (``callN`` — centropy/…), a non-integer power of a non-affine
        base, or a convex/concave *sum* spanning >= 2 variables. NOT eligible: an
        affine-argument call/power (already exact via the 1-D envelope), an integer
        power (monomial/square path), a bare product (bilinear — McCormick), or an
        opaque node. The sound curvature certificate (``_try_convex_lift``) is the
        real gate; this only avoids lifting nodes the engine already handles tightly.
        """
        if node.kind in ("var", "const"):
            return False
        support = _reachable_columns(node, self.model)
        if support is None or len(support) < 2:
            return False  # univariate composites are a separate class/stage
        kind = node.kind
        if kind == "sum":
            return not is_affine(node) and not self._constant_indefinite_sum(node)
        if kind == "callN":
            return True
        if kind == "call":
            (child,) = node.children
            return not is_affine(child)
        if kind == "pow":
            p = float(node.payload)
            if p == int(p):
                return False  # integer power -> monomial/square owner
            (child,) = node.children
            return not is_affine(child)
        if kind == "prod" and _perspective_oa_active():
            # #1662: a perspective ``L * g(A/L)`` (the GDP hull row) is a product
            # the rules can prove convex inside the proof scope.
            #
            # A bare bilinear ``x_i * x_j`` (two distinct variables, unit exponents)
            # is excluded HERE rather than declined by ``_try_convex_lift``: its
            # Hessian is the constant ``[[0, 1], [1, 0]]`` (eigenvalues -1, +1) on
            # every box, so neither DCP nor the interval-Hessian certificate can
            # ever prove it, and the decline is the only possible outcome. Paying
            # for it is not free: a DCP walk plus one-to-64 interval-Hessian walks
            # per product, which on a dense QP (QPLIB_3709: 165,300 products) is
            # ~7 ms each and ran the root relaxation build to many minutes past
            # the time limit. Bound-neutral: the node falls through to McCormick
            # exactly as it did after the failed certificate.
            if len(node.children) == 2 and tuple(node.payload[0]) == (1, 1):
                if all(c.kind == "var" for c in node.children):
                    return False
                return not self._indefinite_affine_product(node)
            return True
        return False  # prod (bilinear) / opaque

    def _indefinite_affine_product(self, node: CNode) -> bool:
        """Whether the two factors of ``node`` are affine and their product has no
        curvature to prove: the bare bilinear exclusion for ``(a.x + p) * (b.x + q)``.

        Its Hessian ``a b' + b a'`` is constant, with extreme eigenvalues
        ``a.b -/+ |a||b|``: of both signs unless ``a`` and ``b`` are parallel. ``a`` and
        ``b`` are over the columns free in the box, since the product is affine in the
        fixed ones. Parallel up to rounding, or within the certificate's tolerance of a
        semidefinite matrix, stays on the proving path. The proofs that this saves took 9
        of the 11.5 s of the build for a dense quadratic objective in 200 columns.
        """
        from discopt._relax.milp_relaxation import _COMPOSITE_CURV_TOL

        a, b = map(self._free_affine, node.children)
        if a is None or b is None:
            return False
        norms = math.hypot(*a.values()) * math.hypot(*b.values())
        dot = math.fsum(c * b[j] for j, c in a.items() if j in b)
        return norms - abs(dot) > max(2.0 * _COMPOSITE_CURV_TOL, 1e-9 * norms)

    def _free_affine(self, node: CNode) -> Optional[dict[int, float]]:
        """The coefficients of an affine ``node`` over the columns free in the box."""
        if not is_affine(node):
            return None
        coeffs = self.rep(node).coeffs
        return {j: c for j, c in coeffs.items() if self.col_ub[j] > self.col_lb[j]}

    def _constant_indefinite_sum(self, node: CNode) -> bool:
        """Whether ``node`` is a quadratic sum whose curvature proof can only abstain:
        affine terms, products of two affine factors, and squares of one (#2394).

        Its Hessian is a constant matrix ``C``. A principal 2x2 minor of ``C`` with
        eigenvalues of both signs, each beyond twice the certificate tolerance, makes
        ``C`` indefinite on every box (interlacing), so neither DCP nor the
        interval-Hessian proof can succeed. This is the bare-bilinear exclusion of
        :meth:`_lift_eligible` (#1662), extended to the multilinear split's defining rows
        ``w - x*y`` (on autocorr_bern55-41 every one of the 33,209 curvature proofs of a
        build was such a row) and to a dense quadratic objective.

        Everything else stays on the proving path: any other term, a Hessian with no such
        minor (it may still be indefinite), and one too large to write out.
        """
        from discopt._relax.milp_relaxation import _COMPOSITE_CURV_TOL

        pairs: dict[tuple[int, int], float] = {}
        forms: list[tuple[dict[int, float], dict[int, float], float]] = []
        for child, coef in zip(node.children, node.payload[0]):
            if is_affine(child):
                continue
            if child.kind == "prod" and tuple(child.payload[0]) == (1, 1):
                left, right = child.children
            elif child.kind == "pow" and float(child.payload) == 2.0:
                left = right = child.children[0]
            else:
                return False
            if left.kind == "var" and right.kind == "var" and left is not right:
                i, j = int(left.payload), int(right.payload)
                if self.col_ub[i] > self.col_lb[i] and self.col_ub[j] > self.col_lb[j]:
                    key = (i, j) if i < j else (j, i)
                    pairs[key] = pairs.get(key, 0.0) + float(coef)
                continue
            a, b = self._free_affine(left), self._free_affine(right)
            if a is None or b is None:
                return False
            forms.append((a, b, float(coef)))
        tol = 2.0 * _COMPOSITE_CURV_TOL
        if not forms:  # the diagonal is zero: each entry is a minor of eigenvalues -/+ |c|
            return any(abs(c) > tol for c in pairs.values())
        cols = sorted({j for f in forms for form in f[:2] for j in form}.union(*pairs))
        if len(cols) > _MAX_HESSIAN_COLUMNS:
            return False
        at = {j: k for k, j in enumerate(cols)}
        hess = np.zeros((len(cols), len(cols)))
        for a, b, coef in forms:
            rows = np.fromiter((at[j] for j in a), dtype=np.intp, count=len(a))
            others = np.fromiter((at[j] for j in b), dtype=np.intp, count=len(b))
            hess[np.ix_(rows, others)] += coef * np.multiply.outer(
                list(a.values()), list(b.values())
            )
        for (i, j), c in pairs.items():
            hess[at[i], at[j]] += c
        hess = hess + hess.T
        diag = np.diag(hess)
        # Eigenvalues of [[p, r], [r, q]]: (p + q)/2 -/+ sqrt(((p - q)/2)**2 + r**2). Beyond
        # rounding too, for a sum of squares whose minors are 0 in exact arithmetic.
        tol = max(tol, 1e-9 * float(np.max(np.abs(hess), initial=0.0)))
        mean = (diag[:, None] + diag[None, :]) / 2.0
        radius = np.hypot((diag[:, None] - diag[None, :]) / 2.0, hess)
        return bool(np.any(radius - np.abs(mean) > tol))

    def _lift_certificate(self, node: CNode) -> "Optional[tuple]":
        """The curvature certificate ``_try_convex_lift`` lifts on: ``(curvature,
        idxs, flat_lb, flat_ub, cbox)`` when ``node`` is lift-eligible over >= 2
        original columns with a finite box and its curvature is certified (DCP, else
        the box interval-Hessian certificate); ``None`` otherwise. Adds no column or
        row."""
        if not self._lift_eligible(node):
            return None
        # #1520: no except. These are in-package modules, not optional
        # dependencies; failing to import them is a broken install, not a decline.
        from discopt._relax.convexity import Curvature
        from discopt._relax.milp_relaxation import _build_convexity_box

        support = _reachable_columns(node, self.model)
        idxs = sorted(support or ())
        if len(idxs) < 2 or any(j >= self.n_orig for j in idxs):
            return None
        flat_lb, flat_ub = self._orig_box_arrays(idxs)
        lo = flat_lb[idxs]
        hi = flat_ub[idxs]
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(hi < lo):
            return None
        # The shared arrays are read-only and replaced, never mutated, so identity
        # means equality and the O(n_orig) comparison is needed only after a rebuild.
        cached = self._cbox_cache
        if cached is not None and (
            (cached[0] is flat_lb and cached[1] is flat_ub)
            or (np.array_equal(cached[0], flat_lb) and np.array_equal(cached[1], flat_ub))
        ):
            cbox = cached[2]
        else:
            cbox = _build_convexity_box(self.model, flat_lb, flat_ub)
            self._cbox_cache = (flat_lb, flat_ub, cbox)
        # Certify curvature: global DCP first (box-independent, cached), else the
        # sound box-restricted interval-Hessian PSD/NSD certificate (monotone-inherited
        # across sub-boxes, cached; abstains -> None).
        curv = self._dcp(node)
        if curv == Curvature.CONVEX:
            curvature = "convex"
        elif curv == Curvature.CONCAVE:
            curvature = "concave"
        else:
            box_curv = self._curvature_cert(node, idxs, flat_lb, flat_ub, cbox)
            if box_curv is None:
                return None
            curvature = box_curv

        return curvature, idxs, flat_lb, flat_ub, cbox

    def _try_convex_lift(self, node: CNode) -> Optional[LinForm]:
        """Lift ``node`` to an aux and register a composite convex/concave spec if
        its curvature is CERTIFIED over the box; else return ``None``.

        Reuses the surviving, class-general detectors and the ``_separate_convex``
        spec shape (``CompositeMultivarRelaxation``) verbatim — this only *connects*
        them to the engine's decomposition. Registration is EXACT-only and sound by
        construction: the aux equals ``g`` over genuinely-original affine-free vars,
        curvature is proven (DCP or the interval-Hessian PSD certificate), and the
        supporting tangent ``_separate_convex`` adds is a global under-/over-estimator
        that never cuts a feasible point.
        """
        cert = self._lift_certificate(node)
        if cert is None:
            return None
        curvature, idxs, flat_lb, flat_ub, cbox = cert
        from discopt._relax.milp_relaxation import (
            _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE,
            CompositeMultivarRelaxation,
        )

        # Sound interval enclosure of g over the box -> finite aux column bounds.
        col_lo, col_hi = self.bounds(node)
        if (
            not (
                math.isfinite(col_lo)
                and math.isfinite(col_hi)
                and max(abs(col_lo), abs(col_hi)) <= _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE
            )
            and not _PERSPECTIVE_OA_SUPPRESSED.get()
            and convex_lift_vertex_enclosure_enabled()
        ):
            # #1678 II.7: the natural enclosure would decline the lift (loose
            # interval product, e.g. a hull row's ``[eps,1]*[0,v_ub/eps]``). Use
            # the enclosure the certified curvature implies instead.
            compiled = self._compiled(node)
            ref = (
                None
                if compiled is None
                else _curvature_enclosure(
                    compiled[0], compiled[1], idxs, flat_lb, flat_ub, curvature
                )
            )
            if ref is not None:
                col_lo = max(col_lo, ref[0]) if math.isfinite(col_lo) else ref[0]
                col_hi = min(col_hi, ref[1]) if math.isfinite(col_hi) else ref[1]
        if not (math.isfinite(col_lo) and math.isfinite(col_hi)) or col_hi < col_lo:
            return None
        # Conditioning guard (#358): a wide/ill-conditioned node whose value range
        # (hence gradient / cut coefficients) explodes fools the fast simplex into a
        # garbage bound. Abstain above the magnitude the cut builders abstain at; the
        # node then stays on the sound term-by-term decomposition path.
        if max(abs(col_lo), abs(col_hi)) > _LIFT_MAX_CROSS_TERM_ARG_MAGNITUDE:
            return None

        # Compiled value/gradient (the function of x, box-independent, cached).
        compiled = self._compiled(node)
        if compiled is None:
            return None
        f, grad_f = compiled

        # Committed to lifting. Build the node's ordinary atom decomposition FIRST
        # (all its envelope rows + product-side varmap registrations are kept), then
        # tie a single aux ``w = g`` to it so ``_separate_convex`` can add outer-
        # approximation tangents. Because the decomposition rows stay and the OA
        # cuts only ADD constraints, the lifted relaxation is at-least-as-tight as
        # the decomposition on EVERY node — the OA can tighten, never loosen (this
        # is what makes the composite-convex lift non-regressing, unlike a lift that
        # *replaces* the decomposition with the crude interval floor).
        dec = self._rep_impl(node)
        single = None
        if dec.const == 0.0:
            items = [(j, c) for j, c in dec.coeffs.items() if c != 0.0]
            if len(items) == 1 and items[0][1] == 1.0 and items[0][0] >= self.n_orig:
                single = items[0][0]
        if single is not None:
            # The decomposition already collapsed to one bare aux (call/callN/pow) —
            # register OA on it directly (its aux_expr == g is set by _rep_impl).
            w = single
        else:
            # A sum (or scaled/affine) decomposition — bind a fresh aux ``w == dec``.
            # At the lifted true point every atom aux equals its exact value, so
            # ``dec`` evaluates to ``g(x)`` exactly and both equality rows hold with
            # zero slack (soundness preserved for the feasible-point sampler).
            w = self.new_aux(col_lo, col_hi)
            if self.track_aux_exprs:
                self.aux_expr[w] = self._expr(node)
            le = {w: 1.0}
            ge = {w: -1.0}
            for j, c in dec.coeffs.items():
                le[j] = le.get(j, 0.0) - c
                ge[j] = ge.get(j, 0.0) + c
            self.add_row(le, dec.const)
            self.add_row(ge, -dec.const)
        self.composite_multivar_specs.append(
            CompositeMultivarRelaxation(
                expr_id=id(node),
                aux_col=w,
                curvature=curvature,
                lower_lines=(),
                upper_lines=(),
                idxs=tuple(idxs),
                value_fn=f,
                grad_fn=grad_f,
            )
        )
        self.coverage[id(node)] = ("composite_convex", True)
        return LinForm.col(w)

    def _rep_impl(self, node: CNode) -> LinForm:
        if node.kind == "var":
            return LinForm.col(node.payload)
        if node.kind == "const":
            return LinForm.constant(node.payload)
        if node.kind == "sum":
            coeffs, const = node.payload
            # Accumulate into ONE dict rather than chaining ``acc = acc + rep(child)``:
            # ``LinForm.__add__`` copies the growing accumulator each time, so a sum of
            # N children (e.g. a 21k-term quadratic objective, qap) was O(N^2). Folding
            # in place is O(N + total nnz) and produces the byte-identical LinForm (same
            # per-column coefficient sum, zeros dropped), so the relaxation is unchanged.
            acc_coeffs: dict[int, float] = {}
            acc_const = float(const)
            for coef, child in zip(coeffs, node.children):
                s = float(coef)
                lf = self.rep(child)
                acc_const += lf.const * s
                for j, c in lf.coeffs.items():
                    acc_coeffs[j] = acc_coeffs.get(j, 0.0) + c * s
            return LinForm({j: c for j, c in acc_coeffs.items() if c != 0.0}, acc_const)
        made = self.reciprocal(node.children[0], node.payload) if node.kind == "pow" else None
        if made is not None:
            _emit_logspace_band(self, made[0], node)
            self.coverage[id(node)] = ("power", True)
            return LinForm.col(made[0])
        # Every remaining kind is a nonlinear atom: allocate an aux with the sound
        # interval floor, then let its builder add tighter sound rows.
        lo, hi = self.bounds(node)
        w = self.new_aux(lo, hi)
        if self.track_aux_exprs:
            self.aux_expr[w] = self._expr(node)
        kind = _node_kind(node)
        env = ENVELOPE_LIBRARY[kind](self, node, w)
        for coeffs, rhs in env.rows:
            self.add_row(coeffs, rhs)
        self.coverage[id(node)] = (kind, env.tight)
        rep = LinForm.col(w)
        return rep if env.rep_scale == 1.0 else rep.scaled(env.rep_scale)


def _interval_box(model: Model, flat_lb: np.ndarray, flat_ub: np.ndarray) -> dict:
    """Build the ``{Variable: Interval}`` box for :func:`evaluate_interval`."""
    box: dict = {}
    off = 0
    for v in model._variables:
        size = int(v.size)
        shape = tuple(getattr(v, "shape", ()) or ())
        lo = np.asarray(flat_lb[off : off + size], dtype=np.float64).reshape(shape)
        hi = np.asarray(flat_ub[off : off + size], dtype=np.float64).reshape(shape)
        box[v] = Interval(lo, hi)
        off += size
    return box


# --------------------------------------------------------------------------- #
# Vertical-tangent recovery (issue #1111) — default OFF.
#
# ``_emit_1d`` places tangents at ``lo``, the midpoint and ``hi``. Where ``f`` is
# finite at an endpoint but ``f'`` DIVERGES there (a vertical tangent),
# ``_tangent_row`` returns without emitting and the facet is silently lost, leaving
# the envelope one-sided on that side (secant + aux interval floor only).
#
# Which atoms actually reach that case: ``sqrt`` at ``t = 0`` (``dom_ok`` is
# ``lo >= 0``), and ``asin``/``acos`` at ``t = +1`` (``dom_ok`` constrains only
# ``lo``, so ``hi = 1`` is admitted). Since #1510 (``_closed_edge_lo``) also
# ``asin``/``acos`` at ``t = -1`` and ``acosh`` at ``t = 1``: the closed LOWER edge
# is admitted too. ``log`` does NOT — its ``dom_ok`` is a strict inequality
# (``lo > 0``) and ``log`` itself is infinite there. (A finite-but-huge derivative
# is deliberately out of scope; see below.)
#
# Dropping the facet is SOUND but loose, and ``t = 0`` is frequently the
# interesting point rather than an
# edge case: the conical-intersection radical of issue #1111 vanishes exactly at
# the solution, so the box containing the answer is precisely the one that loses
# the facet (measured there: 1 node / 1.53 s vs 0 nodes / 0.03 s for the
# radical-free algebraic equivalent).
#
# Recovery: emit the tangent at an INTERIOR point ``lo + delta*width`` (or
# ``hi - delta*width``) instead of at the endpoint.
#
# SOUNDNESS. For ``f`` CONCAVE on ``[lo,hi]``, *every* tangent line taken at a
# point inside ``[lo,hi]`` lies on or above the graph over the whole box —
# concavity gives ``f(t) <= f(t0) + f'(t0)(t - t0)`` for all ``t`` in the box, for
# any interior ``t0`` at which ``f`` is differentiable. Convex is the mirror image.
# The curvature verdict is already PROVEN on this box by the caller, so an interior
# tangent point is exactly as valid as an endpoint one; nothing about the argument
# depends on ``t0`` being a corner.
#
# WHY THE DIFFERENTIAL TEST IS CHEAP. This path only ever ADDS a row where
# ``_emit_1d`` previously emitted none — it never modifies, reorders or removes an
# existing row. So the flag-ON polytope is a SUBSET of the flag-OFF polytope, and
# the node LP bound can only improve or stay equal. Bound monotonicity is
# structural, not an empirical claim; what the differential test still has to
# establish is that the added row does not cut a feasible point, which is the
# feasible-point sampling below.
#
# CHOOSING ``delta`` — a geometric ladder, scale-free. Walk
# ``delta = 0.5 * 8**-k`` from the smallest step outward and take the FIRST
# (i.e. the tightest, closest to the endpoint) whose ``|f'(t0)|`` is finite and
# within ``kappa`` times the box's own slope scale ``max(|secant slope|,
# |f'(mid)|)``. The cap is RELATIVE to the box, never an absolute constant, so the
# choice is invariant under rescaling ``f`` or the box. The ladder tops out at
# ``delta = 1/16`` so it can never coincide with the midpoint tangent that is
# already emitted, and it runs ONLY when an endpoint tangent was actually dropped —
# instances that never hit the singular case pay nothing.
#
# NOT IN SCOPE: an endpoint whose derivative is finite-but-huge. Moving that
# tangent inward would LOOSEN a row that exists today.
# --------------------------------------------------------------------------- #
#: Ladder depth: ``delta`` ranges over ``0.5*8**-k`` for ``k = 20 … 1``
#: (``5.5e-19 … 1/16``), smallest first.
_SINGULAR_TANGENT_LADDER = 20


@dataclasses.dataclass
class SingularTangentSpec:
    """A univariate facet dropped at a vertical tangent, deferred to separation.

    ``w = f(t)`` with ``t = sum(coeffs[j]*x[j]) + const`` over the box
    ``[lo, hi]`` in ``t``-space. ``sign`` is ``+1`` for a convex ``f`` (the
    tangent under-estimates) and ``-1`` for a concave one (it over-estimates),
    matching ``_emit_1d``'s ``sgn``. Consumed by
    ``MccormickLPRelaxer._separate_singular_tangent``, which adds the supporting
    tangent at the LP point instead of at a fixed geometric anchor (#1115).
    """

    aux_col: int
    coeffs: dict
    const: float
    lo: float
    hi: float
    f: Callable[[float], float]
    fp: Callable[[float], float]
    sign: float
    #: ``lo``-side (-1) or ``hi``-side (+1) endpoint whose derivative diverges.
    edge: int
    #: Secant slope of this box, the scale :func:`_interior_tangent_point` caps
    #: against. Carried so the separator can fall back to the #1111 ladder anchor
    #: when the LP point lands ON the singularity, where no finite tangent exists.
    slope: float


def _singular_tangent_lazy() -> bool:
    """Place the recovered facet at the LP point rather than a ladder anchor (#1115).

    Only consulted when :func:`_singular_tangent_enabled` is true; it selects
    *where* the recovered tangent goes, never *whether* the facet is recovered.
    """
    from discopt.solver_tuning import current as _tuning

    return _tuning().singular_tangent_lazy


def _singular_tangent_enabled() -> bool:
    """Whether vertical-tangent recovery is on (#1111) — ``SolverTuning`` field.

    Default OFF: with the flag unset this module emits exactly the rows it did
    before #1111 (the endpoint facet stays dropped). Read through
    :func:`discopt.solver_tuning.current` rather than ``os.environ`` so a
    programmatic ``SolverTuning(singular_tangent=True)`` is honoured and the
    setting is pinned for the duration of a solve; see that field's docstring for
    the §5 panel that failed gate 2.
    """
    from discopt.solver_tuning import current as _tuning

    return _tuning().singular_tangent


def _singular_tangent_kappa() -> float:
    """Slope cap multiplier for :func:`_interior_tangent_point` (#1111).

    A measurement knob for the §5 panel (the issue asks whether a tighter or
    looser cap is better), not a user-facing tuning parameter. Validated
    finite-and-positive by ``SolverTuning.__post_init__``, so this returns it
    unchecked — an invalid override raises there rather than being silently
    swapped for the default (§3: refuse loudly).
    """
    from discopt.solver_tuning import current as _tuning

    return _tuning().singular_tangent_kappa


def _interior_tangent_point(
    f: Callable[[float], float],
    fp: Callable[[float], float],
    lo: float,
    hi: float,
    slope: float,
    edge: int,
) -> Optional[float]:
    """Tangent point replacing a dropped vertical-tangent facet, or ``None``.

    ``edge`` is ``-1`` for the ``lo`` endpoint and ``+1`` for ``hi``. Returns the
    smallest-``delta`` ladder point whose slope is finite and within
    ``kappa * max(|slope|, |f'(mid)|)``, or ``None`` when no ladder point
    qualifies (then the facet stays dropped, exactly as before #1111).
    """
    width = hi - lo
    if not (width > 0.0):
        return None
    # Slope scale of THIS box: the secant, plus the midpoint derivative (a second
    # box-intrinsic slope, which covers a box whose secant happens to be flat).
    try:
        gm = float(fp(0.5 * (lo + hi)))
    except (ValueError, ArithmeticError):
        gm = 0.0
    scale = abs(slope)
    if math.isfinite(gm):
        scale = max(scale, abs(gm))
    if not (scale > 0.0) or not math.isfinite(scale):
        return None
    cap = _singular_tangent_kappa() * scale
    for k in range(_SINGULAR_TANGENT_LADDER, 0, -1):
        t0 = lo + (0.5 * 8.0**-k) * width if edge < 0 else hi - (0.5 * 8.0**-k) * width
        if not (lo < t0 < hi):
            continue  # delta below the box's f64 resolution -> not an interior point
        try:
            g, gp = float(f(t0)), float(fp(t0))
        except (ValueError, ArithmeticError):
            continue
        if not _finite(g, gp) or abs(gp) > cap:
            continue
        return t0
    return None


# --------------------------------------------------------------------------- #
# Shared 1-D secant/tangent emission (the composite-envelope math)
# --------------------------------------------------------------------------- #
def _var_power_odd_hull_enabled() -> bool:
    """``DISCOPT_VAR_POWER_ODD_HULL`` -- relax an odd power ``x**n`` (``n >= 3``) of an
    original variable over a box straddling 0 by the two-piece hull
    (``_emit_odd_power_hull``) in ``_relax_var_power``.

    ``_build_power`` already does this for ``x**3`` written as a power; the
    polynomial-expansion path (``_relax_var_power``) left only the interval floor,
    so the same monomial had a weaker relaxation depending on how it was reached,
    and the native kernel producer saw a probe/real row-shape mismatch (ex8_1_3: 18
    such atoms). Bound-changing (tighter, sound: each facet touches the graph and
    lies on its side over the box). Default ON since its section-5 panel; ``=0`` restores
    the interval floor.
    ``performance-plan.md`` section 123.8. Read at call time."""
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_VAR_POWER_ODD_HULL", default=True)


def _pole_envelope_enabled() -> bool:
    """#1979: ``DISCOPT_POLE_ENVELOPE`` -- one-sided 1-D envelopes at a closed-edge
    pole (``_emit_1d_at_pole``) and the one-sided enclosure of a negative power on a
    base touching 0 (``_pow_bounds``). Graduated (default ON, 2026-10-26; section 5
    bundle panel, 287 instances, 20 s: cert-clean, 463 checks, 0 false bounds; a bound
    where none on chakra, ex8_5_1..6, hhfair, 4/4 runs; launch certifies 4/4 vs 0/4;
    performance-plan section 92).
    ``=0`` opts out.
    Read at call time."""
    return os.environ.get("DISCOPT_POLE_ENVELOPE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def _pow_zero_edge_enabled() -> bool:
    """#2421: ``DISCOPT_POW_ZERO_EDGE`` -- enclose ``t**e`` for a positive
    non-integer ``e`` on a base box ``[0, hi]`` as ``[0, hi**e]`` (``_pow_bounds``).

    ``t**e`` with ``e > 0`` is defined, continuous and increasing on ``[0, inf)``, so
    ``[0, hi**e]`` (upper end outward-rounded) is its exact range there. The legacy
    branch required ``lo > 0`` for the ``exp(e*log(t))`` enclosure and returned
    ``(-inf, inf)`` at ``lo = 0``: the power's aux column was free, a product with it
    had no McCormick rows, and the native kernel declined the model for the free
    lifted column (``x**0.5 * y**1.5`` over ``x in [0, 4]``). A base that reaches
    below 0 keeps the legacy ``(-inf, inf)``: ``t**e`` is undefined there.
    Bound-changing (tighter aux bounds and new rows). Graduated to default ON on its
    section-5 panel (2026-12-04, bundled with the #2421 kernel flags); ``=0``
    restores the free aux. Read at call time."""
    return os.environ.get("DISCOPT_POW_ZERO_EDGE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _implied_denominator_enabled() -> bool:
    """#2012: ``DISCOPT_IMPLIED_DENOMINATOR`` -- bound an affine denominator by the
    range the model's linear rows imply over the build box, not by its box interval
    alone (:meth:`_Builder.denominator_bounds`).

    ``t**e`` (``e < 0``) on a base whose box interval holds 0 has no finite
    enclosure, so the relaxation has no objective bound at all and the tree stops
    at the root with ``bound_unresolved``. When the base is an affine form whose
    sign the linear rows fix (minlphi: ``x0 - x26 >= 10`` while the box gives
    ``[-69, inf)``), the pole is not in the feasible set. The range is proved by
    weak duality on the LP's duals (``poles._LinearRows.safe_range``), so a solver
    tolerance can only loosen it. Read at call time.

    **Graduated (default ON, 2026-10-27); ``=0`` opts out.** Census
    (``discopt_benchmarks/scripts/issue2012_implied_denominator_census.py``, 410
    MINLPLib instances <= 200 vars/cons + the in-repo corpus, root build at the
    declared box): a qualifying denominator exists only in 4stufen, beuster and
    minlphi -- a node box is a sub-box of the declared box, so nowhere else can the
    flag act. Panel on the 3 (``issue2012_implied_denominator_panel.py``, 60 s,
    2 reps, interleaved, bounds against ``minlplib.solu``, incumbents
    ``verify_point``-ed): 16 checks, 0 failures; minlphi feasible / no bound /
    1 node -> **optimal in 3 nodes, 1.2 s** (2/2); 4stufen identical; beuster's
    60 s bound 6,365.20 -> 6,352.06 (a search-path transient: at 180 s 10,144.414
    -> 10,144.419 with the same 31 nodes). Recorded trade-off: at 180 s beuster's
    ON run ends 7-21 s past the limit (OFF 1.7 s) inside a node-NLP batch that
    straddles the deadline; the LP ranges themselves cost 0.28 s (49 calls).
    performance-plan section 101.
    """
    return os.environ.get("DISCOPT_IMPLIED_DENOMINATOR", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def _f_or_inf(f: Callable[[float], float], t: float) -> float:
    """``f(t)``, or ``inf`` where ``f`` raises (a pole) -- for ``_emit_1d_at_pole``."""
    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            v = float(f(t))
    except (ValueError, ArithmeticError):
        return math.inf
    return v if math.isfinite(v) else math.inf


def _emit_1d_at_pole(
    ctx: "_Builder",
    w: int,
    lt: LinForm,
    lo: float,
    hi: float,
    f: Callable[[float], float],
    fp: Callable[[float], float],
    curv: Optional[str],
    flo: float,
    fhi: float,
) -> None:
    """#1979: the tangent half of ``w = f(t)``'s envelope when ``f`` has a pole at
    exactly one CLOSED edge of a finite box (``1/t`` or ``log t`` on ``[0, hi]``).

    ``_emit_1d`` declines the whole envelope there because the chord needs both
    endpoint values. But every tangent of a convex ``f`` is a global underestimator
    (and of a concave one an overestimator) wherever ``f`` is finite, so the tangent
    family stays sound on the open side of the pole; only the chord is lost. Without
    it the aux column of ``x / (y - x)`` or ``log(y - x)`` with ``y - x in [0, hi]``
    had no row at all, and ``ex8_5_*``'s root LP ran off along it. Points: the
    finite edge, the midpoint, and two points stepping toward the pole. Each row is
    relaxed outward by ``envelope_1d_slack`` over the row's OWN finite magnitudes
    (the tangent point's value and the finite edge's), never an infinite endpoint.
    """
    if curv is None or not _finite(lo, hi) or hi - lo < _MIN_WIDTH:
        return
    pole_lo = not math.isfinite(flo)
    if pole_lo == (not math.isfinite(fhi)):
        return  # both or neither endpoint is a pole: not this case
    f_fin = fhi if pole_lo else flo
    width = hi - lo
    edge_pt = hi if pole_lo else lo
    toward = (lambda r: lo + r * width) if pole_lo else (lambda r: hi - r * width)
    sign = +1.0 if curv == "convex" else -1.0
    for t0 in (edge_pt, 0.5 * (lo + hi), toward(0.1), toward(0.01)):
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                g, gp = float(f(t0)), float(fp(t0))
        except (ValueError, ArithmeticError):
            continue
        if not _finite(g, gp):
            continue
        intercept = g - gp * t0
        coeffs = {w: -sign}
        for j, c in lt.scaled(sign * gp).coeffs.items():
            coeffs[j] = coeffs.get(j, 0.0) + c
        rhs = -sign * intercept - sign * gp * lt.const
        ctx.add_row(
            coeffs, relaxed_rhs(rhs, envelope_1d_slack(gp, lo, hi, g, f_fin, lt.const, rhs))
        )


def _emit_1d(
    ctx: _Builder,
    w: int,
    lt: LinForm,
    lo: float,
    hi: float,
    f: Callable[[float], float],
    fp: Callable[[float], float],
    curv: Optional[str],
    pole: bool = False,
) -> bool:
    """:func:`_emit_1d_rows`, with the rows it wrote recorded in ``ctx.atom_emit_rows``."""
    n0 = len(ctx.rows)
    tight = _emit_1d_rows(ctx, w, lt, lo, hi, f, fp, curv, pole)
    n1 = len(ctx.rows)
    if n1 > n0:
        once = n1 == n0 + 4 and int(w) not in ctx.atom_emit_rows
        ctx.atom_emit_rows[int(w)] = tuple(range(n0, n1)) if once else ()
    return tight


def _emit_1d_rows(
    ctx: _Builder,
    w: int,
    lt: LinForm,
    lo: float,
    hi: float,
    f: Callable[[float], float],
    fp: Callable[[float], float],
    curv: Optional[str],
    pole: bool,
) -> bool:
    """Emit the sound 1-D envelope of ``w = f(t)`` with ``t = lt ∈ [lo, hi]``.

    Soundness. For ``f`` convex on ``[lo,hi]``: (over) the secant chord lies on or
    above the graph, so ``w <= chord(t)`` holds at ``w=f(t)``; (under) every
    tangent line lies on or below the graph, so ``w >= tangent(t)`` holds. The
    concave case is the mirror image. Both use exact endpoint/point evaluations of
    ``f``/``f'`` (the lines are constructed to touch the graph, hence valid). When
    ``curv is None`` no line is sound, so only the aux interval floor stands.

    Returns ``True`` iff the exact two-sided envelope was emitted (``tight``).
    """
    # ``DISCOPT_KERNEL_POLE_AUX`` (``keep_pole_shape``): an atom whose operand box
    # holds a pole emits no row here; hold its 4 slots (``hold_pole_slots``). With no
    # curvature, only a pole the caller names (``pole``: ``t**p``, ``p < 0``, over a
    # box straddling 0) or an open base qualifies: any other curvature-free box (a
    # straddling ``sin``) keeps the legacy interval floor, which the kernel claims
    # through the aux bound.
    _hold = ctx.keep_pole_shape and any(c != 0.0 for c in lt.coeffs.values())
    if curv is None:
        if _hold and (pole or not _finite(lo, hi)):
            ctx.hold_pole_slots()
        return False
    width = hi - lo
    if _hold and not _finite(lo, hi):
        # A base that is itself an open pole aux: the kernel emits no row until a
        # node box makes it finite.
        ctx.hold_pole_slots()
        return False
    if not _finite(lo, hi) or width < _MIN_WIDTH:
        # Degenerate/unbounded box: the aux interval floor is the sound relaxation.
        # #2421: under ``keep_tangent_shape`` hold the 4 rows' indices when the base
        # is a fixed variable (finite, zero width): fixed on the real box by
        # presolve, never on the producer's probe box. A constant base is
        # degenerate on every box and an unbounded one leaves the aux open, so
        # neither gets a placeholder (one on the probe box would decline).
        if _finite(lo, hi) and any(c != 0.0 for c in lt.coeffs.values()):
            _first = len(ctx.rows)
            for _ in range(4):
                ctx.skip_tangent_row()
            if len(ctx.rows) == _first + 4:
                ctx.fixed_base_slots[int(w)] = tuple(range(_first, _first + 4))
                ctx.fixed_base_cols[int(w)] = tuple(
                    sorted(int(j) for j, c in lt.coeffs.items() if c != 0.0)
                )
        return False
    try:
        # An endpoint on an open domain edge (``atanh(1.0)``) evaluates to inf;
        # the ``_finite`` check below declines it, so numpy's warning is noise.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            flo, fhi = float(f(lo)), float(f(hi))
    except (ValueError, ArithmeticError):
        # #1979: a pole at one closed edge (``0.0 ** -1`` raises rather than
        # returning inf). With the flag on, read a raising endpoint as the pole and
        # keep the tangent half; off, decline as before.
        if _hold:
            # The kernel emits no row with a pole on the box: hold the 4 slots.
            ctx.hold_pole_slots()
        elif _pole_envelope_enabled():
            _emit_1d_at_pole(ctx, w, lt, lo, hi, f, fp, curv, _f_or_inf(f, lo), _f_or_inf(f, hi))
        return False
    if not _finite(flo, fhi):
        if _hold:
            ctx.hold_pole_slots()
        elif _pole_envelope_enabled():
            _emit_1d_at_pole(ctx, w, lt, lo, hi, f, fp, curv, flo, fhi)
        return False
    slope = (fhi - flo) / width  # secant slope

    def _secant_row(sign: float) -> None:
        # sign*w <= sign*(flo + slope*(t-lo)); secant intercept a = flo - slope*lo.
        a = flo - slope * lo
        coeffs = {w: sign}
        for j, c in lt.scaled(-sign * slope).coeffs.items():
            coeffs[j] = coeffs.get(j, 0.0) + c
        rhs = sign * (a + slope * lt.const)
        # #956: relax outward. The guard is computed by the shared helper from the
        # same t-space quantities the incremental patch has, so the two engines'
        # rows stay bit-identical under `IncrementalMcCormickLP._validate`.
        ctx.add_row(
            coeffs, relaxed_rhs(rhs, envelope_1d_slack(slope, lo, hi, flo, fhi, lt.const, rhs))
        )

    def _tangent_row(t0: float, sign: float, edge: int = 0) -> None:
        # #2421: a tangent that emits no row (every early return below) holds its
        # index under ``keep_tangent_shape``; a no-op otherwise.
        n0 = len(ctx.rows)
        _tangent_row_impl(t0, sign, edge)
        if len(ctx.rows) == n0:
            ctx.skip_tangent_row()

    def _tangent_row_impl(t0: float, sign: float, edge: int = 0) -> None:
        # sign*(w - (f(t0) + f'(t0)(t - t0))) >= 0  ->  -sign*w + sign*f'(t0)*t <= ...
        # ``edge`` is -1 at ``lo``, +1 at ``hi``, 0 for an interior point.
        try:
            g, gp = float(f(t0)), float(fp(t0))
        except (ValueError, ArithmeticError):
            return
        if not _finite(g, gp):
            # #1111 (default OFF): ``f`` finite at the endpoint but ``f'`` divergent
            # is a VERTICAL TANGENT, not an evaluation failure. Re-anchor the facet
            # at an interior point instead of dropping it — sound for the same
            # reason the endpoint tangent is (see the module note above), and it
            # only ADDS a row where none was emitted. Recurse with ``edge=0`` so the
            # replacement point can never trigger a second search.
            if edge != 0 and _finite(g) and not math.isfinite(gp) and _singular_tangent_enabled():
                if _singular_tangent_lazy():
                    # #1115: defer to separation at the LP point. Registered once
                    # per aux even when BOTH endpoints are singular (asin on
                    # [-1, 1]) — the separator re-derives the tangent from the LP
                    # point each round, so a second spec would only duplicate rows.
                    if w not in ctx.singular_tangent_seen:
                        ctx.singular_tangent_seen.add(w)
                        ctx.singular_tangent_specs.append(
                            SingularTangentSpec(
                                aux_col=w,
                                coeffs=dict(lt.coeffs),
                                const=float(lt.const),
                                lo=lo,
                                hi=hi,
                                f=f,
                                fp=fp,
                                sign=sign,
                                edge=int(edge),
                                slope=float(slope),
                            )
                        )
                else:
                    t0i = _interior_tangent_point(f, fp, lo, hi, slope, edge)
                    if t0i is not None:
                        _tangent_row(t0i, sign, 0)
            return
        intercept = g - gp * t0  # tangent line: gp*t + intercept
        # sign*w >= sign*(gp*t + intercept), with t = lt (cols) + lt.const:
        #   -sign*w + sign*gp*(cols) <= -sign*intercept - sign*gp*lt.const
        coeffs = {w: -sign}
        for j, c in lt.scaled(sign * gp).coeffs.items():
            coeffs[j] = coeffs.get(j, 0.0) + c
        rhs = -sign * intercept - sign * gp * lt.const
        # #956: relax outward (see `_secant_row`).
        ctx.add_row(
            coeffs, relaxed_rhs(rhs, envelope_1d_slack(gp, lo, hi, flo, fhi, lt.const, rhs))
        )

    mid = 0.5 * (lo + hi)
    sgn = +1.0 if curv == "convex" else -1.0
    _secant_row(sgn)  # convex: w <= secant; concave: w >= secant
    for t0, edge in ((lo, -1), (mid, 0), (hi, +1)):
        _tangent_row(t0, sgn, edge)  # convex: w >= tangent; concave: w <= tangent
    return True


# --------------------------------------------------------------------------- #
# ATOM-REDUNDANCY-REVIEW (#632) — grep this tag to find the whole cluster.
#
# The gated DCP atoms below (entropy, log-sum-exp, norm, relative-entropy, xexp)
# each recognize a convex composite the *bare* factorable relaxation shatters. But
# the full solver also runs ``_try_convex_lift`` (default ON) + the ``_separate_convex``
# Kelley loop, which lifts any node whose interval-Hessian Gershgorin certificate
# proves it convex/concave — and that ALREADY closes several of these on a real solve.
# Measured node counts (full ``m.solve()``, atom ON vs OFF) on constructed interior-min
# instances:
#     log-sum-exp   103 -> 3   HELPS   (certifier abstains: wide interval Hessian)
#     xexp           33 -> 9   HELPS   (univariate: not eligible for the >=2-var lift)
#     norm            0 -> 0   REDUNDANT
#     relative-entr   0 -> 0   REDUNDANT
#     entropy         0 -> 0   REDUNDANT (as a >=2-var sum; the lift certifies it)
# So log-sum-exp and xexp earn their keep; norm/relent/entropy are (on every case
# reproducible here) redundant with the composite lift. They are kept gated-OFF and
# harmless pending a check against the real centropy ``ex6_2_*`` regression (#19),
# whose specific structure may hit a certifier-abstain case like log-sum-exp does.
# If that check comes back clean, DELETE the three REDUNDANT atoms (their detectors,
# emitters, ``_build_product``/``_build_univariate_call`` interceptions, flags, and
# tests) — each redundant site is tagged ``ATOM-REDUNDANCY-REVIEW: redundant`` below.
#
# PARTIAL FALSIFICATION (#1277, measured). The entropy row's "REDUNDANT (the lift
# certifies it)" holds only while the entropy sum is the WHOLE node. ``_try_convex_lift``
# certifies a node, so an entropy sum that shares its parent with a term of
# indefinite curvature is not certified and every term falls back to whatever
# envelope it has of its own. On the #1249 CALPHAD compound-energy model — four
# ``dm.xlogx`` terms plus the cross-sublattice bilinears in the same objective —
# the lift abstains and the root bound sat 28.84% from the optimum. The reading to
# keep is narrower than the one recorded above: the lift covers the PURE convex
# sum, not the convex part of a mixed one, so a per-atom envelope is NOT redundant
# with it in general. (The gap is now 5.45%, from the ``entropy`` entry in
# ``_UNIVARIATE_FN`` — a different spelling from this gated atom, which matches
# ``x*log(x)`` written as a ``prod``. The DELETE recommendation above is left as
# it stands: it rests on the measured node counts, which this does not touch.)
# --------------------------------------------------------------------------- #
# Log-sum-exp atom (issue #632 adjacent-atom family). ``log(sum_i exp(t_i))`` is
# CONVEX in the exp arguments ``t_i``, but the factorable path relaxes the outer
# ``log`` as a CONCAVE atom over the (separately-relaxed) exp-sum — the wrong
# curvature for the convex composite, so the underestimator (the bound side for a
# minimization) collapses to a loose floor (measured root gap ~2.7). Recognize the
# atom and emit its exact convex outer approximation: supporting-hyperplane
# (softmax-gradient) tangent cuts ``w >= LSE(t0) + sum_i softmax_i(t0)*(t_i - t0)``.
# ANY reference ``t0`` gives a sound global underestimator (tangent of a convex
# function), so a set at the box center + corners tightens toward the exact
# envelope; the aux interval bound (kept via ``tight=False``) closes the over side.
# Sound by construction. Gated ``DISCOPT_LOGSUMEXP_ATOM`` (default OFF -> the log
# path is byte-identical). Prototype scope: unit-weight ``log(sum exp(affine))``.
def _lse_terms(ctx: "_Builder", node: CNode):
    """If ``node`` is ``log(sum_i exp(t_i))`` (unit weights, no constant), return
    ``[(lt_i, lo_i, hi_i), ...]`` (each exp argument's LinForm + bounds); else None."""
    if node.kind != "call" or node.payload != "log":
        return None
    arg = node.children[0]
    if arg.kind != "sum":
        return None
    coeffs, const = arg.payload
    if not coeffs or not all(abs(float(c) - 1.0) < 1e-12 for c in coeffs):
        return None
    terms = []
    for ch in arg.children:
        if ch.kind != "call" or ch.payload != "exp":
            return None
        (targ,) = ch.children
        lo, hi = ctx.bounds(targ)
        terms.append((ctx.rep(targ), lo, hi))
    # A positive additive constant ``c`` folds in as a fixed term ``exp(log c)``,
    # so ``log(sum exp(t_i) + c)`` = LSE over the args plus ``log c`` (this is what
    # makes softplus ``log(1 + exp(x))`` = LSE(0, x) recognizable). A negative
    # constant can make the inner sum non-positive -> not a clean LSE, so bail.
    cst = float(const)
    if cst > 0.0:
        lc = math.log(cst)
        terms.append((LinForm.constant(lc), lc, lc))
    elif cst != 0.0:
        return None
    return terms if len(terms) >= 2 else None


def _lse_refs(terms: list) -> list:
    """Reference points in t-space for the softmax tangent set: box center + box
    corners (capped for many terms). Any ``t0`` yields a sound tangent."""
    n = len(terms)
    los = [lo for _, lo, _ in terms]
    his = [hi for _, _, hi in terms]
    refs = [[0.5 * (lo + hi) for _, lo, hi in terms]]
    if n <= 4:
        refs.extend(list(c) for c in itertools.product(*[(lo, hi) for _, lo, hi in terms]))
    else:
        for j in range(n):  # per-axis dominant corner: t_j at hi, rest at lo
            r = list(los)
            r[j] = his[j]
            refs.append(r)
    return refs


def _emit_lse(ctx: "_Builder", w: int, terms: list) -> bool:
    """Emit softmax-gradient tangent underestimators of ``w = log(sum_i exp(t_i))``.
    Returns True iff at least one cut was emitted (over side = the aux floor)."""
    if not all(_finite(lo, hi) for _, lo, hi in terms):
        return False
    lts = [lt for lt, _, _ in terms]
    emitted = False
    for t0 in _lse_refs(terms):
        e = [math.exp(v) for v in t0]
        z = math.fsum(e)
        if not math.isfinite(z) or z <= 0.0:
            continue
        s = [ei / z for ei in e]
        # w >= log(z) + sum_i s_i (t_i - t0_i); t_i = lt_i affine. Rearranged to
        # -w + sum_i s_i lt_i(x) <= sum_i s_i t0_i - log(z) - sum_i s_i lt_i.const.
        coeffs: dict[int, float] = {w: -1.0}
        b = -math.log(z)
        for si, lt, t0i in zip(s, lts, t0):
            for j, c in lt.coeffs.items():
                coeffs[j] = coeffs.get(j, 0.0) + si * c
            b += si * t0i - si * lt.const
        ctx.add_row(coeffs, b)
        emitted = True
    return emitted


# --------------------------------------------------------------------------- #
# ATOM-REDUNDANCY-REVIEW: redundant (norm — measured 0->0 nodes; see the cluster note above).
# Euclidean-norm atom (issue #632 adjacent-atom family). ``sqrt(sum_i t_i^2)`` is
# CONVEX, but the factorable path relaxes the outer ``sqrt`` as a CONCAVE atom over
# the square-sum — the wrong curvature, collapsing the underestimator to a loose
# floor. Recognize the atom and emit its convex OA: ``||t|| >= a . t`` for every
# unit vector ``a`` (Cauchy-Schwarz — the tangent of the norm at ``t0`` is the
# direction ``a = t0/||t0||``), plus the axis facets ``||t|| >= +/- t_i``. Sound for
# ANY direction. Gated ``DISCOPT_NORM_ATOM`` (default OFF -> the sqrt path is
# byte-identical). Prototype scope: ``sqrt(sum_i t_i^2 [+ c])``, ``c >= 0`` folding
# in as a constant coordinate ``sqrt(c)``.
def _norm_terms(ctx: "_Builder", node: CNode):
    """If ``node`` is ``sqrt(sum_i t_i^2 [+ c])`` (unit weights, ``c >= 0``), return
    ``[(lt_i, lo_i, hi_i), ...]`` for each squared base's LinForm + bounds; else
    ``None``."""
    if node.kind != "call" or node.payload != "sqrt":
        return None
    arg = node.children[0]
    if arg.kind != "sum":
        return None
    coeffs, const = arg.payload
    if not coeffs or not all(abs(float(c) - 1.0) < 1e-12 for c in coeffs):
        return None
    terms = []
    for ch in arg.children:
        if ch.kind != "pow" or float(ch.payload) != 2.0:
            return None
        (base,) = ch.children
        lo, hi = ctx.bounds(base)
        terms.append((ctx.rep(base), lo, hi))
    cst = float(const)
    if cst > 0.0:  # sqrt(sum t^2 + c) = ||(t, sqrt(c))||: a fixed coordinate.
        sc = math.sqrt(cst)
        terms.append((LinForm.constant(sc), sc, sc))
    elif cst != 0.0:
        return None
    return terms if terms else None


def _emit_norm(ctx: "_Builder", w: int, terms: list) -> bool:
    """Emit convex OA of ``w = ||t||``: axis facets ``w >= +/- t_i`` and direction
    cuts ``w >= a . t`` at box-corner directions. Returns True iff any cut emitted."""
    if not all(_finite(lo, hi) for _, lo, hi in terms):
        return False
    # ||t|| is nonnegative and box-bounded above by the farthest corner; pin the
    # aux interval so the objective floor is finite (the bound certifies) and sound.
    ctx.col_lb[w] = max(ctx.col_lb[w], 0.0)
    maxsq = math.fsum(max(abs(lo), abs(hi)) ** 2 for _, lo, hi in terms)
    ctx.col_ub[w] = min(ctx.col_ub[w], math.sqrt(maxsq))
    lts = [lt for lt, _, _ in terms]
    emitted = False
    # Axis facets: ||t|| >= |t_i|  ->  w >= t_i and w >= -t_i.
    for lt in lts:
        for sgn in (1.0, -1.0):
            coeffs: dict[int, float] = {w: -1.0}
            for j, c in lt.coeffs.items():
                coeffs[j] = coeffs.get(j, 0.0) + sgn * c
            ctx.add_row(coeffs, -sgn * lt.const)  # -w + sgn*t_i <= 0
            emitted = True
    # Direction cuts a . t <= ||t|| at the box-corner unit directions.
    for p in _lse_refs(terms):
        norm_p = math.sqrt(math.fsum(v * v for v in p))
        if norm_p < 1e-12:
            continue
        a = [v / norm_p for v in p]
        coeffs = {w: -1.0}
        b = 0.0
        for ai, lt in zip(a, lts):
            for j, c in lt.coeffs.items():
                coeffs[j] = coeffs.get(j, 0.0) + ai * c
            b += -ai * lt.const
        ctx.add_row(coeffs, b)
        emitted = True
    return emitted


# --------------------------------------------------------------------------- #
# ENVELOPE_LIBRARY builders — one per atom kind, ALL sound (blueprint §3.2)
# --------------------------------------------------------------------------- #
def _build_univariate_call(ctx: _Builder, node: CNode, w: int) -> Envelope:
    """``w = fname(t)`` for a single-argument intrinsic; ``t`` = child LinForm.

    AVM: the argument child is relaxed first (affine => its LinForm; nonlinear =>
    its own aux with sound bounds), so a composite ``f(g(x))`` is uniformly a 1-D
    atom of ``f`` over ``g``'s enclosure — exactly the composition BARON does. The
    row set is the exact secant/tangent envelope when ``f`` has definite curvature
    on the argument box, else the sound interval floor.
    """
    fname: str = node.payload
    # Log-sum-exp atom (gated): emit the convex softmax-tangent OA instead of the
    # loose concave ``log(sum exp)`` relaxation. Off by default => byte-identical.
    if fname == "log" and os.environ.get("DISCOPT_LOGSUMEXP_ATOM") == "1":
        _lse = _lse_terms(ctx, node)
        if _lse is not None and _emit_lse(ctx, w, _lse):
            # tight=False keeps the aux interval floor (over side); the tangent
            # cuts tighten the under side toward the exact convex envelope.
            return Envelope(rows=[], tight=False)
    # Euclidean-norm atom (gated): convex OA of sqrt(sum t^2) instead of the loose
    # concave sqrt(square-sum). Off by default => byte-identical.
    if fname == "sqrt" and os.environ.get("DISCOPT_NORM_ATOM") == "1":
        _nt = _norm_terms(ctx, node)
        if _nt is not None and _emit_norm(ctx, w, _nt):
            return Envelope(rows=[], tight=False)
    arg = node.children[0]
    lt = ctx.pole_argument(arg) if fname in _LOGS else ctx.rep(arg)
    lo, hi = ctx.bounds(arg)
    # Record ``w = fname(coeff*x_i + const)`` for the piecewise-partition refinement
    # (#640 S8 AMP ``disc_state`` recovery) when the argument is affine in a single
    # ORIGINAL variable. This includes intrinsics with no static single-curvature
    # envelope over the box (e.g. ``tan`` on a box straddling its inflection, or any
    # ``fname`` absent from ``_UNIVARIATE_FN``): partitioning splits the box into
    # single-curvature pieces where a sound secant/tangent envelope DOES exist.
    if fname in _PIECEWISE_UNIVARIATE_FN:
        aff = _single_orig_affine(ctx, lt)
        if aff is not None:
            v_idx, v_coeff = aff
            ctx.univariate_atom_specs.append((fname, w, v_idx, v_coeff, float(lt.const)))
    if fname == "abs":
        return _build_abs(ctx, w, lt, lo, hi)
    if fname == "sign":
        return _build_sign(ctx, w, lt, lo, hi)
    entry = _UNIVARIATE_FN.get(fname)
    if entry is None:
        entry = _registered_envelope_entry(fname)
    if entry is None:
        return Envelope(rows=[], tight=False)  # unknown intrinsic -> interval floor
    f, fp, curv_fn, dom_ok = entry
    tight = False
    if not dom_ok(lo):
        tol = math.inf if ctx._domain_clip else _closed_edge_tol(ctx, lt, fname)
        edge_lo = _closed_edge_lo(fname, lo, hi, tol)
        if edge_lo is None:
            # ``DISCOPT_KERNEL_POLE_AUX``: a kernel atom (``log``, ``sqrt``) whose
            # operand box crosses its domain edge holds its slots and is recorded;
            # the kernel's rows appear once a node box lies inside the domain.
            if (
                ctx.keep_pole_shape
                and fname in _KERNEL_UNI_ATOMS
                and any(c != 0.0 for c in lt.coeffs.values())
            ):
                n0 = len(ctx.rows)
                ctx.hold_pole_slots()
                _record_linform_uni(ctx, w, lt, _KERNEL_UNI_ATOMS[fname], 0.0, n0)
            return Envelope(rows=[], tight=False)  # arg box violates domain -> floor
        lo = edge_lo  # #1510: the closed lower domain edge
        _pin_closed_edge_aux(ctx, w, fname, lo, hi)
    n0 = len(ctx.rows)
    tight = _emit_1d(
        ctx,
        w,
        lt,
        lo,
        hi,
        f,
        fp,
        curv_fn(lo, hi),
        pole=ctx.keep_curv_shape and fname in ("sin", "cos", "tanh"),
    )
    if (tight or ctx.held_pole_at(n0)) and fname in _KERNEL_UNI_ATOMS:
        _record_linform_uni(ctx, w, lt, _KERNEL_UNI_ATOMS[fname], 0.0, n0)
    elif tight and fname == "entropy":
        # The ``x*log(x)`` the presolve rewrote to an ``entropy`` node: the same atom
        # ``_build_product`` records (``DISCOPT_KERNEL_XLOGX`` claims it).
        _record_linform_uni(ctx, w, lt, _KERNEL_UNI_ATOMS_XLOGX, 0.0, n0)
    return Envelope(rows=[], tight=tight)


#: #2421: the ``_UNIVARIATE_FN`` atoms the native kernel regenerates over an affine
#: form (``Univariate`` in ``mccormick_patch.rs``), by its atom code. ``0`` is the
#: power ``t**p`` (``_build_power`` / ``_factor_value``).
_KERNEL_UNI_ATOMS: dict[str, int] = {
    "exp": 1,
    "log": 2,
    "log10": 3,
    "log2": 4,
    "sqrt": 5,
    "sin": 7,
    "cos": 8,
    # #2420 (ported onto #2421's kernel atoms by the merge): concave on t >= 0,
    # convex on t <= 0, no verdict straddling 0 (``_curv_by_sign``).
    "tanh": 11,
    "expm1": 12,
}
#: ``coef * exp(t)`` with ``p = coef`` (the log-space band's ``w = coef*exp(s)``).
_KERNEL_UNI_ATOMS_SCALED_EXP = 6
#: ``t * ln(t)``, the entropy atom ``_build_product`` recognizes (``XLogX``).
_KERNEL_UNI_ATOMS_XLOGX = 9
#: ``|t|`` of a form over several columns: one secant row (``_build_abs``).
_KERNEL_UNI_ATOMS_ABS = 10


def _record_linform_uni(ctx: "_Builder", w: int, lt: LinForm, atom: int, p: float, n0: int) -> None:
    """#2421: record ``w = atom(lt)`` for the native kernel (``UniTerm``), once its
    ``_emit_1d`` envelope was emitted into rows ``n0 ..`` (with any tangent
    placeholders). The row indices travel with the spec: the producer claims exactly
    those rows, so a model constraint over the same columns (``exp(t) <= 5`` on the
    aux alone) is never mistaken for an envelope row. A constant base has no rows."""
    coeffs = {int(j): float(c) for j, c in lt.coeffs.items() if c != 0.0}
    if coeffs:
        rows = tuple(range(int(n0), len(ctx.rows)))
        ctx.linform_uni_kernel_specs.append((int(w), coeffs, float(lt.const), atom, float(p), rows))


#: #1510: the CLOSED lower domain edge of each atom whose ``dom_ok`` is strict there
#: although the function is finite (only its derivative diverges). ``asin``/``acos``
#: are defined on ``[-1, 1]`` and ``acosh`` on ``[1, inf)``, but ``dom_ok`` demanded
#: ``lo > -1`` / ``lo > 1`` while the mirror edge ``hi = +1`` of asin/acos was
#: already admitted -- so the box that touches the edge, the very one holding an
#: edge optimum (#1492), got only the interval floor.
_CLOSED_LOWER_EDGE: dict[str, float] = {
    "asin": -1.0,
    "acos": -1.0,
    "acosh": 1.0,
    # #1242: ``xlogx``/``entropy`` and ``sqrt`` are finite at their closed edge 0
    # (``0 ln 0 = 0``, ``sqrt 0 = 0``). ``sqrt``'s ``dom_ok`` already admits
    # ``lo = 0`` exactly; the entry here catches the OUTWARD-ROUNDED affine
    # argument (``1 - y`` over ``[0, 1]`` arrives as ``lo = -2.2e-16``), which
    # otherwise left the aux column unbounded and the root LP ``unbounded``.
    "entropy": 0.0,
    "sqrt": 0.0,
}


def _closed_edge_envelopes_enabled() -> bool:
    """``DISCOPT_CLOSED_EDGE_ENVELOPES`` (#1510) -- GRADUATED default-ON;
    ``DISCOPT_CLOSED_EDGE_ENVELOPES=0`` restores the legacy interval floor.

    Bound-changing (it adds envelope rows on boxes that used to get none), so it
    shipped behind a CLAUDE.md section-5 gate. Panel (2026-09-27, see
    ``docs/dev/flag-retirement-audit.md``): the in-repo corpus contains no
    asin/acos/acosh term (66/66 scanned) -- and MINLPLib has no inverse-trig
    instance at all -- so it is cert-clean and byte-identical there; on an 88-model
    synthetic family of closed-edge asin/acos/acosh models (1-D, affine-argument
    epigraph, 2-D coupled, MINLP) ON vs OFF: 0 unsound on either arm, 0
    certification regressions, 1 gain, nodes 878 -> 132 over the 87 models both
    arms certify, wall 32.0 s -> 22.1 s.

    Extended by #1242 to ``entropy`` (``xlogx``) and ``sqrt`` at ``lo = 0``, where
    an affine argument such as ``1 - y`` arrives outward-rounded as
    ``[-2.2e-16, 1]`` and got no envelope and a FREE aux column (root LP
    unbounded, McCormick relaxer dropped for the whole tree). Panel (2026-10-02):
    31-model synthetic family (1-D binary mixtures, ``+-sqrt(1 - y)``, 2-D coupled
    mixtures, MINLP, affine epigraph; grid oracle) ON vs OFF: 0 unsound, 0
    incorrect, 0 certification regressions, 11 gains (``feasible``/``unknown`` ->
    ``optimal``), nodes 12743 -> 215 and wall 19.6 s -> 4.8 s over the 20 models
    both arms certify (``sqrt(y) + sqrt(1 - y)`` takes more nodes: 19 -> 27,
    11 -> 31, 7 -> 7). The edge clamp now also pins the aux column of every edge
    atom (asin/acos/acosh included) to the interval image of the clamped box,
    and its tolerance scales with the argument's own rounding
    (:func:`_closed_edge_tol`): an absolute 1e-12 declined ``K - K*y`` at
    ``K >= 1e4`` and left the root LP unbounded.
    """
    return os.environ.get("DISCOPT_CLOSED_EDGE_ENVELOPES", "1").strip() != "0"


#: How far below a closed edge an argument's lower bound may ALWAYS sit and still
#: be read as that edge (#1510): interval evaluation of an affine argument rounds
#: OUTWARD, so ``asin(x - 1)`` over ``x in [0, 1]`` arrives as ``lo = -1 - ulp``.
#: This absolute floor is widened to the argument's own rounding scale by
#: :func:`_closed_edge_tol`.
_CLOSED_EDGE_TOL = 1e-12

#: Rounding budget, in units of ``eps * S``, per term of the argument's LinForm
#: (#1242 review). Interval evaluation of ``const + sum_j a_j x_j`` does one
#: multiply and one add per term; each is round-to-nearest (<= 0.5 ulp) followed
#: by one outward ``nextafter`` (1 ulp), and every intermediate has magnitude
#: <= ``S = |const| + sum_j |a_j| max(|lb_j|, |ub_j|)``, so with
#: ``ulp(x) <= eps |x|`` the enclosure's ``lo`` sits at most ``2 * 1.5 = 3`` units
#: below the exact value per term. 8 leaves a ~2.7x margin for an expression tree
#: that groups the same affine map differently (``K * (1 - y)`` vs ``K - K*y``).
_CLOSED_EDGE_ULPS_PER_TERM = 8.0

#: Column bounds at or beyond this magnitude are the LP layer's infinity sentinel;
#: an argument over such a column has no rounding scale, only the absolute floor.
_CLOSED_EDGE_BIG = 1e20


def _closed_edge_tol(ctx: _Builder, lt: LinForm, fname: str) -> float:
    """The clamp tolerance for ``fname``'s closed edge over argument ``lt``: the
    larger of the absolute floor ``_CLOSED_EDGE_TOL * max(1, |edge|)`` and the
    outward-rounding error of evaluating ``lt`` over the node box,
    ``_CLOSED_EDGE_ULPS_PER_TERM * (n_terms + 1) * eps * S`` (#1242 review: an
    absolute 1e-12 declined ``K - K*y`` at ``K = 1e4``, whose ``lo`` is
    ``-1.8e-12``, and the root LP came back unbounded again). An argument over an
    infinite or sentinel-sized column keeps the floor.
    """
    edge = _CLOSED_LOWER_EDGE.get(fname, 0.0)
    floor = _CLOSED_EDGE_TOL * max(1.0, abs(edge))
    scale = abs(float(lt.const))
    if not math.isfinite(scale):
        return floor
    for j, c in lt.coeffs.items():
        mag = max(abs(float(ctx.col_lb[j])), abs(float(ctx.col_ub[j])))
        if not math.isfinite(mag) or mag >= _CLOSED_EDGE_BIG:
            return floor
        scale += abs(float(c)) * mag
    eps = float(np.finfo(np.float64).eps)
    return max(floor, _CLOSED_EDGE_ULPS_PER_TERM * (len(lt.coeffs) + 1) * eps * scale)


def _closed_edge_lo(
    fname: str, lo: float, hi: float, tol: Optional[float] = None
) -> Optional[float]:
    """The lower end to envelope a box over when its argument starts at (or a
    rounding error below) the CLOSED lower domain edge of ``fname`` -- that edge --
    or ``None`` to keep the interval floor (#1510; ``=0`` opts out).

    Sound for the same reason ``hi = +1`` already is for asin/acos: ``f`` is finite
    and continuous at the edge and has a single proven curvature on
    ``[edge, hi]``, so the secant through ``(edge, f(edge))`` is a valid chord and
    every finite-slope tangent is a valid facet; the one facet that does not exist
    is the tangent AT the edge, whose slope is infinite, and ``_tangent_row``
    already drops a non-finite slope. Clamping an outward-rounded ``lo`` up to the
    edge removes only argument values where ``f`` is undefined, i.e. no point the
    model can take. ``tol`` is how far below the edge ``lo`` may lie: any distance
    under ``DISCOPT_DOMAIN_CLIP`` (#2942), otherwise the argument's rounding scale from
    :func:`_closed_edge_tol`, and a box that reaches further keeps the floor. ``None``
    means the absolute floor ``_CLOSED_EDGE_TOL * max(1, |edge|)``.
    """
    edge = _CLOSED_LOWER_EDGE.get(fname)
    if edge is None or not _closed_edge_envelopes_enabled():
        return None
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= edge:
        return None
    if tol is None:
        tol = _CLOSED_EDGE_TOL * max(1.0, abs(edge))
    if not (edge - tol <= lo <= edge):
        return None
    return edge


def _pin_closed_edge_aux(ctx: _Builder, w: int, fname: str, lo: float, hi: float) -> None:
    """Intersect the aux column of ``w = fname(arg)`` with the interval image of
    the CLAMPED argument box ``[edge, hi]`` (#1242).

    The column was sized from the interval enclosure of the whole node, which saw
    the outward-rounded ``lo`` below the edge and abstained (``entropy`` returns
    ``[-inf, inf]`` for ``lo < 0``). The envelope rows alone then bound the LP
    optimum but leave a free column, and the safe (Neumaier-Shcherbina) LP bound
    declines on a free column with a nonzero dual residual -- the root LP came
    back ``uncertified``, the McCormick relaxer was dropped for the whole tree,
    and the certificate fell back to first-order interval bounds. The image is
    taken with the same sound, outward-rounded interval rule, over exactly the
    argument values the model can take (``_closed_edge_lo``'s argument), so the
    intersection removes no feasible point.
    """
    from discopt._relax.convexity import interval as _iv

    rule = getattr(_iv, fname, None)
    if rule is None:
        return
    img = rule(Interval(np.array(lo), np.array(hi)))
    ilo, ihi = float(np.asarray(img.lo).reshape(())), float(np.asarray(img.hi).reshape(()))
    if math.isfinite(ilo):
        ctx.col_lb[w] = max(ctx.col_lb[w], ilo)
    if math.isfinite(ihi):
        ctx.col_ub[w] = min(ctx.col_ub[w], ihi)


def _registered_envelope_entry(fname: str):
    """``_UNIVARIATE_FN``-shaped entry for a registered domain operator (#1248 A).

    Returns ``None`` for any name that is not registered, which leaves the caller
    on its existing interval-floor path. The entry's curvature verdict is an
    interval enclosure of the atom's second derivative over the node box, so it
    is a proof on that box rather than a user assertion — see
    :mod:`discopt.operators`.
    """
    from discopt.operators import get_registered

    fn = get_registered(fname)
    if fn is None:
        return None
    try:
        entry = fn.envelope_entry()
        fn.note_use()
        return entry
    except Exception as exc:  # noqa: BLE001 - a registration that cannot be derived
        # must not break the solve; it degrades to the interval floor, loudly.
        logger.warning(
            "registered operator %r could not derive its envelope (%s: %s); relaxing it "
            "term by term instead [registered-atom-underivable].",
            fname,
            type(exc).__name__,
            exc,
        )
        return None


def _build_abs(ctx: _Builder, w: int, lt: LinForm, lo: float, hi: float) -> Envelope:
    """``w = |t|`` — convex, piecewise linear. Exact hull on the box.

    Soundness: ``|t| >= t`` and ``|t| >= -t`` everywhere (under-estimators, valid
    subgradient facets); ``|t| <= secant`` between the endpoint images (over, from
    convexity). Together they are the exact convex hull of ``{(t,|t|)}``.
    """
    # w >= t  ->  t - w <= 0
    c1 = dict(lt.coeffs)
    c1[w] = c1.get(w, 0.0) - 1.0
    ctx.add_row(c1, -lt.const)
    # w >= -t ->  -t - w <= 0
    c2 = lt.scaled(-1.0).coeffs
    c2[w] = c2.get(w, 0.0) - 1.0
    ctx.add_row(c2, lt.const)
    n0 = len(ctx.rows)
    tight = _emit_abs_secant(ctx, w, lt, lo, hi)
    if ctx.keep_row_shape and ctx.keep_tangent_shape:
        # #2421: the secant is the hull's one box-dependent row; hold its slot so the
        # probe and real builds share a layout, and let the kernel regenerate it
        # (``AffineAbs``; ``keep_tangent_shape`` is the producer's
        # ``DISCOPT_KERNEL_REAL_POW``).
        if len(ctx.rows) == n0:
            ctx.skip_row()
        ctx.register_abs_atom(w, lt, n0)
    return Envelope(rows=[], tight=tight)


def _build_sign(ctx: _Builder, w: int, lt: LinForm, lo: float, hi: float) -> Envelope:
    """``w = sign(t)`` -- the closed convex hull of its graph over ``[lo, hi]``.

    ``sign`` is discontinuous, so no secant/tangent rule applies, but its graph over
    a box is three pieces (``-1`` on ``t < 0``, ``0`` at ``t = 0``, ``1`` on
    ``t > 0``) whose hull is a polygon. The aux column's interval enclosure
    ``[sign(lo), sign(hi)]`` (``interval_eval``) supplies the horizontal sides; the
    rows below are the slanted ones, each through two points of the graph's closure:

    * ``lo < 0 < hi``: ``w >= -1 + 2t/hi`` (through ``(0,-1)``, ``(hi,1)``) and
      ``w <= 1 - 2t/lo`` (through ``(lo,-1)``, ``(0,1)``);
    * ``lo == 0 < hi``: ``w >= t/hi`` (through ``(0,0)``, ``(hi,1)``);
    * ``lo < 0 == hi``: ``w <= -t/lo`` (through ``(lo,-1)``, ``(0,0)``);
    * a sign-definite box (or ``t == 0``): the enclosure pins ``w``; no row.

    Soundness: every graph point satisfies each row on the box (each row is a chord
    of the hull and the hull contains the graph). Not finitely convergent at the
    jump: a box keeping ``0`` in its interior keeps both slanted sides, which is
    why a ``sign`` term certifies only once branching separates the regimes.
    """
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi < lo:
        return Envelope(rows=[], tight=False)
    if lo > 0.0 or hi < 0.0 or lo == hi == 0.0:
        return Envelope(rows=[], tight=True)
    if hi > 0.0:
        # w >= c0 + t/hi * s  ->  (s/hi) t - w <= -c0, with (c0, s) = (-1, 2) when
        # the box straddles 0 and (0, 1) when it starts at 0.
        c0, s = (-1.0, 2.0) if lo < 0.0 else (0.0, 1.0)
        coeffs = lt.scaled(s / hi).coeffs
        coeffs[w] = coeffs.get(w, 0.0) - 1.0
        rhs = -c0 - s * lt.const / hi
        ctx.add_row(coeffs, _sign_row_rhs(rhs, s / hi, lo, hi, lt.const))
    if lo < 0.0:
        # w <= c0 - t/lo * s  ->  w + (s/lo) t <= c0, with (c0, s) = (1, 2) when the
        # box straddles 0 and (0, 1) when it ends at 0.
        c0, s = (1.0, 2.0) if hi > 0.0 else (0.0, 1.0)
        coeffs = lt.scaled(s / lo).coeffs
        coeffs[w] = coeffs.get(w, 0.0) + 1.0
        rhs = c0 - s * lt.const / lo
        ctx.add_row(coeffs, _sign_row_rhs(rhs, s / lo, lo, hi, lt.const))
    return Envelope(rows=[], tight=True)


def _sign_row_rhs(rhs: float, slope: float, lo: float, hi: float, cst: float) -> float:
    """Right-hand side of a ``sign`` secant row, outward-guarded only when ``cst != 0``.

    With a constant (``t = form + cst``) the rhs ``c0 - s*cst/hi`` is a rounded
    product that can land inside the true envelope (``sign(x - 1e15)``); that is
    what the guard covers. Without one the rhs is the exact ``-c0`` and must stay
    exact: on a box ``[0, hi]`` the row ``w >= t/hi`` is what pins ``t <= 0`` when
    ``sign(t) == 0`` is imposed, and an absolute floor of slack lets ``t`` sit at
    ~1e-15*hi, where ``sign`` is 1, so branching never closes
    (``test_sign_envelope[equality_at_jump]`` went from optimal to unknown).
    """
    if cst == 0.0:
        return rhs
    return relaxed_rhs(rhs, envelope_1d_slack(slope, lo, hi, 1.0, 1.0, cst, rhs))


def _emit_abs_secant(ctx, w, lt, lo, hi) -> bool:
    """``|t| <= slope*t + a``, the secant of ``|t|`` over ``[lo, hi]``, outward-rounded.

    The textbook ``slope = (f(hi) - f(lo)) / (hi - lo)``, ``a = f(lo) - slope*lo``
    cancels when ``|lo| >> hi > 0``: ``slope`` rounds to exactly ``-1`` and ``a``
    to ``0``, though the true intercept is ``-2*hi*lo/(hi - lo) ~ 2*hi``. On
    ``x in [-1e15, 0.05]`` the row became ``w + x <= 0``, which with ``w >= x``
    forces ``x <= 0`` and cut off every point of ``(0, hi]``: ``maximize
    x + 0.5*|x|`` certified ``0`` against the true ``0.075``. The closed forms below
    have no cancellation (``a``'s factors share a sign), and the rhs is relaxed by
    :func:`envelope_1d_slack` like every other 1-D envelope row.
    """
    if not _finite(lo, hi) or (hi - lo) < _MIN_WIDTH:
        return False
    width = hi - lo
    if lo >= 0.0:
        slope, a = 1.0, 0.0
    elif hi <= 0.0:
        slope, a = -1.0, 0.0
    else:
        slope = (hi + lo) / width
        a = -2.0 * hi * lo / width
    # w - slope*t <= a  with  t = form + const
    coeffs = {w: 1.0}
    for j, c in lt.scaled(-slope).coeffs.items():
        coeffs[j] = coeffs.get(j, 0.0) + c
    rhs = a + slope * lt.const
    ctx.add_row(
        coeffs, relaxed_rhs(rhs, envelope_1d_slack(slope, lo, hi, abs(lo), abs(hi), lt.const, rhs))
    )
    return True


def _pow_curv(p: float, lo: float, hi: float) -> Optional[str]:
    """Sound curvature of ``t**p`` on ``[lo,hi]`` (``f'' = p(p-1) t^(p-2)``)."""
    is_int = float(p).is_integer()
    if is_int and int(p) % 2 == 0 and p > 0.0:
        return "convex"  # even POSITIVE integer power: convex on all of R
    # #1493: a NEGATIVE even power (``t**-2``, ``t**-4``) is convex on each open
    # half-line but has a pole at ``t = 0``, so it is convex on no interval that
    # contains 0 -- it is not even finite there. Reading it as "convex on all of R"
    # (the branch above, which used to admit every even integer) emitted the secant
    # ``w <= f(hi)`` between the two finite endpoint values and the endpoint
    # tangents as global underestimators; on ``[-3, 3]`` that is ``w <= 1/9``, which
    # cuts off every point of ``x**-2 == 4`` and made the root LP report the
    # feasible model infeasible. A box touching or straddling the pole has no
    # curvature verdict; the aux keeps only its (sound) interval enclosure.
    if p < 0.0 and lo <= 0.0 <= hi:
        return None
    # Sign-definite box required otherwise (the only curvature change is at t=0,
    # and non-integer p needs t>=0 anyway).
    if lo < 0.0 < hi:
        return None
    if hi <= 0.0 and not is_int:
        return None  # negative base, fractional power: not real -> floor
    # On a sign-definite box the sign of f'' is constant; read it at the midpoint.
    mid = 0.5 * (lo + hi)
    if mid == 0.0:
        mid = hi if hi != 0.0 else lo
    if mid == 0.0:
        return None
    try:
        fpp = p * (p - 1.0) * (mid ** (p - 2.0))
    except (ValueError, ArithmeticError):
        return None
    if not math.isfinite(fpp):
        return None
    if fpp > 0.0:
        return "convex"
    if fpp < 0.0:
        return "concave"
    return "convex"  # p in {0,1} degenerate (won't reach: pow collapses those)


def _pow_deriv(p: float) -> Callable[[float], float]:
    """``d/dt t**p``, with the ``t == 0`` limit evaluated instead of divided (#1118).

    ``p * (0.0 ** (p - 1.0))`` RAISES ``ZeroDivisionError`` for every ``p < 1`` — an
    ``ArithmeticError``, which ``_emit_1d._tangent_row`` catches ONE BRANCH ABOVE the
    vertical-tangent recovery. So ``x**0.5`` on a box touching 0 silently lost the
    facet that ``dm.sqrt(x)`` keeps under ``singular_tangent``: the same function,
    the same singularity, different behavior depending on how the user spelled it.
    Evaluating the limit here returns ``+inf`` instead, which is what ``_dsqrt`` and
    the other named atoms do, and control reaches the recovery unchanged.

    For ``p <= 0`` the limit is still not a vertical tangent of a *finite* ``f`` —
    ``f(0)`` itself diverges — so ``nan`` keeps ``_finite(g)`` the decliner there.
    Every ``t != 0`` value is the bare exponentiation, bit-identical to before,
    including its exceptions (an overflow at a huge base still propagates to
    ``_tangent_row``'s handler and drops the row exactly as it did).
    """

    def _dpow(t: float, _p: float = p) -> float:
        t = float(t)
        if t == 0.0 and _p < 1.0:
            return math.inf if _p > 0.0 else math.nan
        return float(_p * (t ** (_p - 1.0)))

    return _dpow


def _odd_power_tangent_point(p: int, endpoint: float, lo: float, hi: float) -> Optional[float]:
    """Tangent point of the line through ``(endpoint, endpoint**p)`` touching ``t**p``.

    Root of ``h(t) = (p-1) t^p - p·endpoint·t^(p-1) + endpoint**p`` on the side
    opposite the endpoint's sign (for the convex-envelope lower facet the endpoint is
    ``lo<0`` and the tangency is in ``(0, hi]``; the concave upper facet mirrors it in
    ``[lo, 0)``).

    Returns ``None`` ONLY when the tangency is certified to lie outside the box (=> the
    secant is the exact facet). ``h`` is strictly increasing on the search side
    (``h'(t) = p(p-1) t^(p-2) (t - endpoint)``) and ``h(0) = endpoint**p`` carries the
    sign of ``endpoint``, so the root is in the box exactly when ``h`` changes sign
    between ``0`` and the far endpoint. The bracket starts AT ``0``: it used to start at
    ``±1e-12·max(|far|, 1)``, which missed a root ``c_p·|endpoint|`` lying left of it,
    and the caller then emitted the secant -- which lies on the wrong side of the
    graph and cut feasible points (#2198, ``(1-x)**3`` with the enclosure
    ``[-2.2e-16, 1]``).

    The returned point is the bracket end on the ``h(0)`` side of the root, i.e. the
    one nearer ``0``. Both facet slopes ``p·t^(p-1)`` grow with ``|t|``, and a smaller
    slope keeps either line on its valid side, so the rounding error of the bisection
    only ever loosens the facet. When the sign test is inconclusive (``endpoint**p``
    underflows to 0) the result is ``0.0``: the slope-0 line ``w >= lo**p`` /
    ``w <= hi**p`` is valid on the whole box because ``t**p`` is monotone.
    """

    def h(t: float) -> float:
        return (p - 1) * t**p - p * endpoint * t ** (p - 1) + endpoint**p

    h0 = endpoint**p
    if h0 == 0.0:
        return 0.0  # inconclusive (underflow): the monotone bound row is the safe facet
    far = hi if endpoint < 0.0 else lo
    h_far = h(far)
    if h_far == 0.0:
        return far
    if (h_far > 0.0) == (h0 > 0.0):
        return None  # certified: no sign change on [0, far] -> tangency beyond the box
    # The root is c_p·|endpoint| with c_p in (0, 1), and h(-endpoint) = (2p-2)·|endpoint|^p
    # has the far-side sign, so narrow the bracket to the root's own scale when that
    # holds in floating point; bisection then resolves it to full relative precision.
    if abs(endpoint) < abs(far):
        h_mid = h(-endpoint)
        if h_mid == 0.0:
            return -endpoint
        if (h_mid > 0.0) != (h0 > 0.0):
            far = -endpoint
    near = 0.0  # h(near) has the sign of h0
    for _ in range(200):
        m = 0.5 * (near + far)
        if m == near or m == far:
            break
        hm = h(m)
        if hm == 0.0:
            return m
        if (hm > 0.0) == (h0 > 0.0):
            near = m
        else:
            far = m
    return near


def _emit_odd_power_hull(ctx: _Builder, w: int, lt: LinForm, lo: float, hi: float, p: int) -> bool:
    """Exact two-piece convex/concave hull of ``w = t**p`` (odd ``p>=3``) over a
    SIGN-STRADDLING box ``lo<0<hi`` — the case ``_pow_curv`` abstains on (S-shaped,
    neither convex nor concave), where the builder otherwise keeps only the interval
    floor. Two facets (Liberti & Pantelides 2003):

    * underestimator = the tangent line from ``(lo, lo^p)`` (or the secant ``lo->hi``
      if the tangency exceeds ``hi``) — a valid convex-envelope lower facet;
    * overestimator = the mirror tangent line from ``(hi, hi^p)`` (or the secant).

    Each line touches the graph and lies on the correct side everywhere on the box
    (the convex/concave-envelope construction), so no feasible ``(t, w=t^p)`` is cut.

    In exact arithmetic. In f64 the rhs ``ft0 - m*t0`` is the same cancelling
    endpoint combination #956 is about, and it cuts by an ulp of its own magnitude:
    measured on ``x**3`` over ``[-3.18e5, 1.27e6]`` at ``t = lo``, the overestimator
    facet excluded the exactly-feasible point by **128** absolute. So the rhs is
    relaxed outward by the same guard the other envelope emitters use. Unlike those,
    this one has no incremental or native counterpart to stay bit-identical with —
    ``incremental_mccormick`` declines odd powers on a straddling root box outright —
    so the guard here is unconstrained by the tri-engine rowset comparison.
    """
    if p < 3 or p % 2 == 0 or not (lo < 0.0 < hi) or not _finite(lo, hi):
        return False

    def _line(m: float, t0: float, ft0: float, under: bool) -> None:
        # under: w >= ft0 + m(t - t0);  over: w <= ft0 + m(t - t0).  t = lt.
        sign = -1.0 if under else 1.0  # sign*w on the LHS
        coeffs = {w: sign}
        for j, c in lt.scaled(-sign * m).coeffs.items():
            coeffs[j] = coeffs.get(j, 0.0) + c
        # sign*w - sign*m*(cols) <= sign*(m*t0 - ft0 + m*lt.const)*(-1)^...:
        rhs = sign * (ft0 - m * t0 + m * lt.const)
        ctx.add_row(coeffs, relaxed_rhs(rhs, envelope_1d_slack(m, lo, hi, flo, fhi, lt.const, rhs)))

    flo, fhi = lo**p, hi**p
    # Underestimator from lo.
    t_u = _odd_power_tangent_point(p, lo, lo, hi)
    # ``None`` means the tangency is CERTIFIED beyond ``hi`` (#2198): only then is the
    # secant a valid underestimator. Any other result is a tangency in ``[0, hi]``.
    if t_u is not None:
        m_u = p * t_u ** (p - 1)
        _line(m_u, lo, flo, under=True)
    else:
        m_u = (fhi - flo) / (hi - lo)
        _line(m_u, lo, flo, under=True)
    # Overestimator from hi (mirror).
    t_o = _odd_power_tangent_point(p, hi, lo, hi)
    if t_o is not None:
        m_o = p * t_o ** (p - 1)
        _line(m_o, hi, fhi, under=False)
    else:
        m_o = (fhi - flo) / (hi - lo)
        _line(m_o, hi, fhi, under=False)
    return True


def _emit_engine_equality(ctx: _Builder, coeffs: dict[int, float], rhs: float) -> None:
    """Emit the two-sided rows for ``sum_j coeffs[j]*col_j == rhs``."""
    ctx.add_row(dict(coeffs), rhs)
    ctx.add_row({j: -c for j, c in coeffs.items()}, -rhs)


def _try_finite_domain_trig_square_table(
    ctx: _Builder, node: CNode, w: int, base: CNode, base_lt: LinForm
) -> bool:
    """Emit the exact selector table for ``trig(int-affine)**2`` (#640 Bucket 1).

    Fires only when the ``sin``/``cos`` argument is affine in a SINGLE integer /
    binary original variable over a small finite domain. Builds one binary selector
    ``λ_v`` per domain value with ``Σλ_v = 1`` and the exact equality links
    ``x_i = Σ v·λ_v``, ``base = Σ trig(v)·λ_v``, ``sq(=w) = Σ trig(v)²·λ_v``. These
    reproduce the square exactly at each integer point; their continuous-``λ`` LP
    relaxation is the convex hull of those points (sound). Returns ``True`` iff the
    table was emitted (caller then treats the atom as tight and skips the loose
    generic power hull). Any structural mismatch → ``False`` (loose path stands).
    """
    fname = base.payload
    if fname not in ("sin", "cos"):
        return False
    # base_col: the single aux column that represents the trig call.
    base_items = [(j, c) for j, c in base_lt.coeffs.items() if c != 0.0]
    if len(base_items) != 1 or base_lt.const != 0.0 or base_items[0][1] != 1.0:
        return False
    base_col = base_items[0][0]
    # Argument must be affine in exactly one integer/binary ORIGINAL variable.
    arg_lt = ctx.rep(base.children[0])
    arg_items = [(j, float(c)) for j, c in arg_lt.coeffs.items() if abs(float(c)) > 1e-12]
    if len(arg_items) != 1:
        return False
    var_idx, arg_coeff = arg_items[0]
    if not (0 <= var_idx < ctx.n_orig):
        return False
    flat_lb, flat_ub = ctx._orig_box_arrays((var_idx,))
    domain = _integer_domain_values(var_idx, _flat_variable_types(ctx.model), flat_lb, flat_ub)
    if domain is None:
        return False
    domain_values = list(domain)
    if not domain_values or len(domain_values) > _MAX_FINITE_DOMAIN_TRIG_TABLE_VALUES:
        return False
    fn = np.sin if fname == "sin" else np.cos
    arg_const = float(arg_lt.const)
    trig_values: list[float] = []
    square_values: list[float] = []
    for v in domain_values:
        tv = float(fn(arg_coeff * float(v) + arg_const))
        if not math.isfinite(tv):
            return False
        trig_values.append(tv)
        square_values.append(tv * tv)

    selector_cols: list[int] = []
    if len(domain_values) > 1:
        selector_cols = [ctx.new_aux(0.0, 1.0, integ=True) for _ in domain_values]
        _emit_engine_equality(ctx, {c: 1.0 for c in selector_cols}, 1.0)  # Σλ == 1
        _emit_engine_equality(
            ctx,
            {var_idx: 1.0, **{c: -float(v) for c, v in zip(selector_cols, domain_values)}},
            0.0,
        )  # x_i == Σ v·λ
        _emit_engine_equality(
            ctx,
            {base_col: 1.0, **{c: -tv for c, tv in zip(selector_cols, trig_values)}},
            0.0,
        )  # base == Σ trig(v)·λ
        _emit_engine_equality(
            ctx,
            {w: 1.0, **{c: -sq for c, sq in zip(selector_cols, square_values)}},
            0.0,
        )  # sq(w) == Σ trig(v)²·λ
    else:
        # Degenerate single-value domain: pin base and square to the exact value.
        _emit_engine_equality(ctx, {base_col: 1.0}, trig_values[0])
        _emit_engine_equality(ctx, {w: 1.0}, square_values[0])

    ctx.finite_domain_trig_square_tables.append(
        FiniteDomainTrigSquareTable(
            func_name=fname,
            var_idx=var_idx,
            domain_values=domain_values,
            trig_values=trig_values,
            square_values=square_values,
            selector_cols=selector_cols,
            base_col=base_col,
            square_col=w,
        )
    )
    return True


def _base_is_linform_interval(ctx: _Builder, items, const: float, lo: float, hi: float) -> bool:
    """True when every column of the form is ORIGINAL and the base enclosure
    ``[lo, hi]`` equals the form's interval sum over the box (to rounding).

    That sum is what the native kernel's ``linform_interval`` recomputes per node, so
    only then are its regenerated rows the rows built here. An aux column's node
    bound is the kernel's own, and an expression whose interval evaluation is looser
    than the sum (a repeated variable) builds over a wider ``[lo, hi]``: neither is
    recorded."""
    s_lo = s_hi = float(const)
    for j, c in sorted(items):
        if not 0 <= j < ctx.n_orig:
            return False
        a, b = ctx.col_lb[j], ctx.col_ub[j]
        if c >= 0.0:
            s_lo += c * a
            s_hi += c * b
        else:
            s_lo += c * b
            s_hi += c * a
    if not (math.isfinite(s_lo) and math.isfinite(s_hi)):
        return False
    tol = 1e-12 * max(1.0, abs(s_lo), abs(s_hi))
    return abs(s_lo - lo) <= tol and abs(s_hi - hi) <= tol


def _build_power(ctx: _Builder, node: CNode, w: int) -> Envelope:
    """``w = t**p``; ``t`` = base LinForm, ``p`` = constant exponent.

    AVM: the base is relaxed first, so ``(affine)**2``, ``f(x)**2`` and ``x**p``
    are all uniformly a 1-D power atom over the base's enclosure. Exact
    secant/tangent envelope on a definite-curvature (sign-definite or even-power)
    box; interval floor on a sign-straddling odd/fractional power (loose-but-sound;
    the two-piece-hull tightening is a deferred tightness item tracked in #640).
    """
    p = float(node.payload)
    base = node.children[0]
    lt = ctx.pole_argument(base) if p < 0.0 else ctx.rep(base)
    lo, hi = ctx.denominator_bounds(base) if p < 0.0 else ctx.bounds(base)
    # Exact finite-domain trig-square selector table (#640 Bucket 1): a
    # ``sin/cos(int-affine)**2`` over a small integer domain relaxes EXACTLY via
    # one-hot selectors, superseding the loose ``(trig-envelope)**2`` double-lift.
    if (
        p == 2.0
        and base.kind == "call"
        and _try_finite_domain_trig_square_table(ctx, node, w, base, lt)
    ):
        return Envelope(rows=[], tight=True)
    curv = _pow_curv(p, lo, hi)
    f = lambda t: float(t) ** p  # noqa: E731
    fp = _pow_deriv(p)
    n0 = len(ctx.rows)
    tight = _emit_1d(ctx, w, lt, lo, hi, f, fp, curv, pole=p < 0.0 and lo <= 0.0 <= hi)
    _emitted = tuple(range(n0, n0 + 4)) if len(ctx.rows) == n0 + 4 else None
    if tight or ctx.held_pole_at(n0):
        _record_linform_uni(ctx, w, lt, 0, p, n0)
    # #2421: a non-integer or negative-integer power of an affine single-original
    # base is recorded for the native kernel, which regenerates the same 4 rows per
    # box (``EnvTerm::AffinePow`` with a real exponent). A positive integer power is
    # left out: ``x**p`` is a monomial, ``(c*x + d)**2`` an affine square, and an
    # odd power of a straddling box takes the two-piece hull below instead.
    if not float(p).is_integer() or p < 0.0:
        aff = ctx.affine_single_original(lt)
        if aff is not None:
            ctx.factor_power_atom_specs.append((w, *aff, p))
            if tight:
                ctx.affine_real_pow_kernel_specs.append((w, *aff, p))
    # Sign-straddling odd power: _pow_curv abstains (S-shaped) -> two-piece hull.
    if curv is None and float(p).is_integer():
        if _emit_odd_power_hull(ctx, w, lt, lo, hi, int(p)):
            tight = True
            # #2421: the hull is 2 rows where a sign-definite box gets ``_emit_1d``'s
            # 4. Under ``keep_tangent_shape`` hold the other 2 slots, so a base that
            # straddles 0 on the real box only keeps the probe build's row count.
            # The native kernel emits the same hull and leaves the same 2 empty.
            ctx.skip_tangent_row()
            ctx.skip_tangent_row()
            # ``DISCOPT_KERNEL_CURV_HOLD``: the hull on THIS box (the probe base
            # straddles too, as for ``(x - y)**3``): record the atom, whose kernel
            # ``UniTerm`` emits the same hull in its first 2 slots and 2 empty ones.
            if ctx.keep_curv_shape and len(ctx.rows) - n0 == 4 and int(p) >= 3:
                _record_linform_uni(ctx, w, lt, 0, p, n0)
    ctx.share(base, p, w, (ctx.col_lb[w], ctx.col_ub[w]))
    # A power of a positive product ``(∏ xⱼ)**p`` also admits the (tighter) log-space
    # signomial band directly over the original factors (additive, sound).
    if _emit_logspace_band(ctx, w, node):
        tight = True
    # Register a bare-original integer power ``x_i**p`` (p>=2) so the moment/PSD,
    # edge-concave and univariate-square separators see the lifted square/monomial.
    i = ctx.single_orig_col(lt)
    if i is not None and float(p).is_integer() and int(p) >= 2:
        ctx.register_power(i, int(p), w)
    elif p == 2.0 and tight and curv == "convex":
        # Affine square ``(c·x_j + d)**2`` (single original, not bare): register the
        # affine form so the incremental McCormick patch can regenerate its
        # box-dependent 4-row envelope (#640 Bucket 3). ``t**2`` is convex for every
        # ``t``, so it is the same secant + 3-tangent hull on any (finite) box —
        # unlike an odd/higher monomial, no root-sign gating is needed.
        items = [(j, c) for j, c in lt.coeffs.items() if c != 0.0]
        if len(items) == 1 and 0 <= items[0][0] < ctx.n_orig:
            ctx.affine_square_map[items[0][0], w] = (float(items[0][1]), float(lt.const))
        elif len(items) > 1 and _base_is_linform_interval(ctx, items, lt.const, lo, hi):
            # Several columns (``(x0 - x2)**2``). Recorded only when the base
            # enclosure the rows were built from IS the form's interval sum, the
            # enclosure the Rust kernel recomputes per box; otherwise its rows
            # would be built over a different ``[lo, hi]`` and not reproduce these.
            ctx.linform_square_specs.append((w, dict(items), float(lt.const)))
            if _emitted is not None:
                ctx.square_emit_rows[int(w)] = _emitted
    # #1351: an integer power over a base that is affine in ONE original but NOT the
    # bare ``x_i`` (``(x_i - c)**p``) gets no ``monomial_map`` entry -- that key
    # *means* ``x_i**p`` and ``single_orig_col`` rightly refuses a shifted/scaled
    # base. ``_emit_1d`` above already gave ``w`` a sound envelope over the base's
    # enclosure; recording the affine data gives ``_apply_partition_refinement`` a
    # handle to REFINE it from the partition of ``x_i``, which it otherwise cannot
    # reach -- leaving the AMP bound pinned at the root secant forever. No claim is
    # made on ``monomial_map``, so the soundness gate is untouched.
    if (
        i is None
        and float(p).is_integer()
        and int(p) >= 2
        and os.environ.get("DISCOPT_AFFINE_POWER_PARTITION", "1").strip().lower()
        not in ("0", "false", "no", "off")
    ):
        aff = ctx.affine_single_original(lt)
        if aff is not None:
            _v, _coeff, _const = aff
            ctx.affine_power_atom_specs.append((w, _v, _coeff, _const, int(p)))
    return Envelope(rows=[], tight=tight)


def _emit_mccormick(ctx: _Builder, w: int, la: LinForm, ba, lb_: LinForm, bb) -> None:
    """Emit the 4 McCormick rows for ``w = a*b`` over ``a∈ba``, ``b∈bb``.

    Soundness (McCormick 1976): the four bilinear inequalities
    ``w >= aL b + bL a - aL bL``, ``w >= aH b + bH a - aH bH``,
    ``w <= aH b + bL a - aH bL``, ``w <= aL b + bH a - aL bH`` are each valid for
    every ``(a,b)`` in the box with ``w=a*b`` (they are the convex hull of the
    bilinear graph over a box). Rows are substituted with ``a=la``, ``b=lb_``. A
    row is skipped when an endpoint is non-finite (the aux interval floor stands).
    """
    aL, aH = ba
    bL, bH = bb
    # Record the box-independent product structure for the native-kernel producer
    # (#764): w = A*B with A=la, B=lb_. Bounds are recomputed per box by the kernel.
    ctx.bilinear_linform_specs.append(
        (w, dict(la.coeffs), float(la.const), dict(lb_.coeffs), float(lb_.const))
    )
    n0 = len(ctx.rows)
    held = False
    # #2469: the 4 rows are built natively, bit-identical to the old Python loop:
    #   (coef_a, coef_b, cc, sign) = (bL, aL, -aL*bL, +1)  w >= aL*b + bL*a - aL*bL
    #                                (bH, aH, -aH*bH, +1)  w >= aH*b + bH*a - aH*bH
    #                                (bL, aH, -aH*bL, -1)  w <= aH*b + bL*a - aH*bL
    #                                (bH, aL, -aL*bH, -1)  w <= aL*b + bH*a - aL*bH
    # each as the ``<=`` row ``(-sign)*w + sign*E <= 0`` with E = coef_a*la +
    # coef_b*lb_ + cc, relaxed outward (#956) by the same guard ``_bilinear_rows``
    # and the Rust kernel use (``mccormick_patch::bilinear_linform_row_outcomes``).
    # A row whose spec is not ``_finite`` is skipped (or its kernel slot held); a
    # row whose payload fails ``add_row``'s test is dropped as ``add_row`` would.
    codes = ctx.rows.mccormick(
        int(w),
        la.coeffs,
        float(la.const),
        lb_.coeffs,
        float(lb_.const),
        float(aL),
        float(aH),
        float(bL),
        float(bH),
        outward_rounding_enabled(),
    )
    if codes is not None:
        for k, code in enumerate(codes):
            if code == 0:
                ctx.rows.push_pending(k)
            elif code == 1 and ctx.keep_blf_hold:
                # A factor bound open at a pole: the kernel's ``BlfTerm`` emits no row
                # here either, until a node box bounds the factor. Hold the slot.
                ctx.skip_tangent_row()
                held = True
            else:
                ctx.skip_row()
    if held and len(ctx.rows) - n0 == 4:
        ctx.blf_held_rows[int(w)] = tuple(range(n0, n0 + 4))
    elif len(ctx.rows) - n0 == 4:
        # The product's own 4 envelope rows, so the kernel producer can tell them
        # from a lifted model row over the same columns (``DISCOPT_KERNEL_BLF_ROWS``).
        ctx.blf_emit_rows.setdefault(int(w), tuple(range(n0, n0 + 4)))


def _factor_value(
    ctx: _Builder, base: CNode, e: float
) -> tuple[LinForm, tuple[float, float], object]:
    """Value + bounds + tracking-expr of a product factor ``base**e``.

    Relaxes the power into its own 1-D aux when ``e != 1`` (AVM). The third return
    is the modeling Expression for that factor (validation tracking only).
    """
    lb_base = ctx.pole_argument(base) if e < 0.0 else ctx.rep(base)
    bb = ctx.denominator_bounds(base) if e < 0.0 else ctx.bounds(base)
    base_expr = ctx._expr(base) if ctx.track_aux_exprs else None
    if e == 1.0:
        return lb_base, bb, base_expr
    made = ctx.reciprocal(base, e)
    if made is not None:
        return LinForm.col(made[0]), made[1], ctx.aux_expr.get(made[0])
    # Relax base**e as its own 1-D power atom into a fresh aux (AVM).
    lo, hi = _pow_bounds(bb[0], bb[1], e)
    aux = ctx.new_aux(lo, hi)
    ctx.share(base, e, aux, (lo, hi))
    factor_expr: object = None
    if ctx.track_aux_exprs and base_expr is not None:
        factor_expr = base_expr**e
        ctx.aux_expr[aux] = factor_expr
    curv = _pow_curv(e, bb[0], bb[1])
    f = lambda t: float(t) ** e  # noqa: E731
    fp = lambda t: e * (float(t) ** (e - 1.0))  # noqa: E731
    n0 = len(ctx.rows)
    # ``DISCOPT_KERNEL_CURV_HOLD``: a fractional power whose base box leaves the
    # domain (``t < 0``; primary's probe box puts one at ``[-12, 0]`` where the real
    # box has ``[0.14, 0.86]``) holds its slots too: the kernel emits no row on such
    # a box either (``t**e`` is NaN there, ``univariate_form_rows`` declines).
    _off_domain = ctx.keep_curv_shape and not float(e).is_integer() and bb[0] < 0.0
    tight = _emit_1d(
        ctx,
        aux,
        lb_base,
        bb[0],
        bb[1],
        f,
        fp,
        curv,
        pole=(e < 0.0 and bb[0] <= 0.0 <= bb[1]) or _off_domain,
    )
    if tight or ctx.held_pole_at(n0):
        _record_linform_uni(ctx, aux, lb_base, 0, float(e), n0)
    else:
        tight = _odd_power_hull_fallback(ctx, aux, lb_base, bb[0], bb[1], float(e), curv, n0)
    # #2142: a NEGATIVE integer power of an affine single-original base (the hull
    # eps-perspective's ``1/yhat``) is recorded for the native kernel, which
    # regenerates the 4-row envelope per box (``EnvTerm::AffinePow``). Positive
    # powers of a scaled/shifted base are deliberately not registered: they would
    # route further models to the kernel, which #2142 did not measure.
    if tight and float(e).is_integer() and int(e) < 0:
        aff = ctx.affine_single_original(lb_base)
        if aff is not None:
            ctx.affine_pow_kernel_specs.append((aux, aff[0], aff[1], aff[2], int(e)))
    single = ctx.affine_single_original(lb_base)
    if single is not None:
        ctx.factor_power_atom_specs.append((aux, *single, float(e)))
    # A bare-original integer power factor ``x_i**e`` is itself a lifted monomial.
    bi = ctx.single_orig_col(lb_base)
    if bi is not None and float(e).is_integer() and int(e) >= 2:
        ctx.register_power(bi, int(e), aux)
    return LinForm.col(aux), (lo, hi), factor_expr


def _poles_share() -> bool:
    """``DISCOPT_SHARED_POLES``: ``x / u``, ``y / u`` and ``1 / u`` have one column for
    ``1 / u``, and a sum ``u`` that several functions with a pole take has one for itself.
    Default ON, ``0`` gives each quotient a reciprocal of its own.

    With their own columns a relaxation satisfies ``x / u <= 0.7`` with ``u > 0`` and
    ``y / u >= 0.1`` with ``u < 0`` in one point, and no split of ``x``, ``y`` or either
    reciprocal ends that. The same switch as in Rust (``poles_share``, ``spatial_build.rs``);
    ``docs/dev/performance-plan.md`` section 281 has the measurement."""
    return os.environ.get("DISCOPT_SHARED_POLES", "1").strip() != "0"


def _pow_bounds(lo: float, hi: float, e: float) -> tuple[float, float]:
    if e < 0.0 and _pole_envelope_enabled():
        one_sided = _neg_pow_touching_zero(lo, hi, e)
        if one_sided is not None:
            return one_sided
    enc = Interval(np.asarray(float(lo)), np.asarray(float(hi)))
    from discopt._relax.convexity import interval as iv

    if float(e).is_integer():
        r = enc ** int(e)
    elif lo > 0.0:
        r = iv.exp(Interval.point(float(e)) * iv.log(enc))
    elif lo == 0.0 and e > 0.0 and hi >= 0.0 and _pow_zero_edge_enabled():
        # #2421: ``t**e`` is increasing on ``[0, hi]`` with ``0**e = 0``.
        if hi == 0.0:
            return (0.0, 0.0)
        top = iv.exp(Interval.point(float(e)) * iv.log(Interval.point(float(hi))))
        rh = float(np.asarray(top.hi))
        return (0.0, rh if math.isfinite(rh) else math.inf)
    else:
        return (-math.inf, math.inf)
    rl, rh = float(np.asarray(r.lo)), float(np.asarray(r.hi))
    if lo > 0.0 and rl < 0.0 and _pole_envelope_enabled():
        # #1981: a power of a strictly positive base is positive, exactly. The
        # outward-rounded ``exp(e*log(t))`` can step below 0 (``-5e-324`` on
        # ``launch``'s ``x**-0.1959`` over ``[5, inf)``), and that hair of sign
        # made the factor sign-indefinite, so its product with a ``[214, inf)``
        # factor enclosed ``(-inf, inf)`` and the posynomial had no row at all.
        rl = 0.0
    return (rl if math.isfinite(rl) else -math.inf, rh if math.isfinite(rh) else math.inf)


def _neg_pow_touching_zero(lo: float, hi: float, e: float) -> Optional[tuple[float, float]]:
    """#1979: ``t**e`` (``e < 0``) on a base box with 0 as exactly one CLOSED edge.

    ``t**e`` is undefined at 0, so the enclosure is the image of the half-open side:
    on ``(0, hi]`` it is ``[hi**e, +inf)`` (decreasing); on ``[lo, 0)`` it is
    ``(-inf, lo**e]`` for an odd integer ``e`` and ``[lo**e, +inf)`` for an even one
    (a non-integer ``e`` has no real value there). The finite end is rounded
    outward. ``None`` for any other box (the interval library's answer stands)."""
    integral = float(e).is_integer()

    def power(t: float) -> float:
        # Past the largest number for a ``t`` near 0. That number is still an end: the power
        # lies beyond it.
        try:
            return float(t**e)
        except OverflowError:
            return -sys.float_info.max if t < 0.0 and int(e) % 2 else sys.float_info.max

    if lo == 0.0 and hi > 0.0 and math.isfinite(hi):
        return (math.nextafter(power(hi), -math.inf), math.inf)
    if hi == 0.0 and lo < 0.0 and math.isfinite(lo) and integral:
        v = power(lo)
        if int(e) % 2 == 0:
            return (math.nextafter(v, -math.inf), math.inf)
        return (-math.inf, math.nextafter(v, math.inf))
    return None


def _odd_power_hull_fallback(
    ctx: _Builder,
    w: int,
    lt: LinForm,
    lo: float,
    hi: float,
    p: float,
    curv: Optional[str],
    n0: int,
) -> bool:
    """``DISCOPT_VAR_POWER_ODD_HULL``: the two-piece hull for an odd power ``t**p``
    (``p >= 3``) whose base box straddles 0, where ``_emit_1d`` emitted nothing.

    ``_build_power`` already gives ``x**3`` this hull; the product paths
    (``_relax_var_power``, ``_factor_value``) left only the interval floor. Hold
    the other 2 slots (the shape of a sign-definite box) and record the atom: the
    kernel's ``UniTerm`` / ``monomial_rows`` emit the same hull with the same 2
    slots empty. Returns whether the hull was emitted."""
    if not (
        curv is None
        and float(p).is_integer()
        and int(p) % 2 == 1
        and int(p) >= 3
        and len(ctx.rows) == n0
        and _var_power_odd_hull_enabled()
        and _emit_odd_power_hull(ctx, w, lt, lo, hi, int(p))
    ):
        return False
    ctx.skip_tangent_row()
    ctx.skip_tangent_row()
    if len(ctx.rows) - n0 == 4:
        _record_linform_uni(ctx, w, lt, 0, float(p), n0)
    return True


def _relax_var_power(ctx: _Builder, col: int, n: int) -> tuple[LinForm, tuple[float, float]]:
    """Relax ``x_col**n`` (``n`` integer >= 2) into a fresh aux with the tight
    secant/tangent power envelope, register it as monomial ``(col, n)`` and return
    its ``(LinForm, bounds)``.
    """
    lo0, hi0 = ctx.col_lb[col], ctx.col_ub[col]
    lo, hi = _pow_bounds(lo0, hi0, float(n))
    aux = ctx.new_aux(lo, hi)
    base_lin = LinForm.col(col)
    curv = _pow_curv(float(n), lo0, hi0)
    f = lambda t: float(t) ** n  # noqa: E731
    fp = lambda t: n * (float(t) ** (n - 1.0))  # noqa: E731
    n0 = len(ctx.rows)
    if _emit_1d(ctx, aux, base_lin, lo0, hi0, f, fp, curv) or ctx.held_pole_at(n0):
        # #2421: ``monomial_map`` keeps one aux per ``(col, n)``; a product that
        # repeats ``x**n`` makes a fresh aux each time, whose rows the native kernel
        # then claims as a ``UniTerm`` (the registered one stays a monomial term).
        _record_linform_uni(ctx, aux, base_lin, 0, float(n), n0)
    else:
        _odd_power_hull_fallback(ctx, aux, base_lin, lo0, hi0, float(n), curv, n0)
    if ctx.track_aux_exprs:
        from discopt._relax.canonical_expr import _flat_var_expr

        ctx.aux_expr[aux] = _flat_var_expr(ctx.model)[col] ** n
    ctx.factor_power_atom_specs.append((aux, col, 1.0, 0.0, float(n)))
    ctx.register_power(col, n, aux)
    return LinForm.col(aux), (lo, hi)


def _emit_scaled_equality(ctx: _Builder, w: int, lin: LinForm, scalar: float) -> None:
    """Emit ``w == scalar * lin`` as two sound ``<=`` rows (exact link, no relaxation)."""
    scaled = lin.scaled(scalar)
    # w - scalar*lin <= 0
    c1 = {w: 1.0}
    for j, c in scaled.coeffs.items():
        c1[j] = c1.get(j, 0.0) - c
    ctx.add_row(c1, scaled.const)
    # -(w - scalar*lin) <= 0
    c2 = {w: -1.0}
    for j, c in scaled.coeffs.items():
        c2[j] = c2.get(j, 0.0) + c
    ctx.add_row(c2, -scaled.const)


# --------------------------------------------------------------------------- #
# ATOM-REDUNDANCY-REVIEW: redundant on constructed cases (entropy — measured 0->0
# nodes as a >=2-var sum), BUT this atom's original driver is the centropy ex6_2_*
# regression (#19), whose structure may still need it; do NOT delete before that
# corpus check. See the cluster note above.
# Entropy atom (issue #632 centropy-tightness). ``x*log(x)`` is convex on x>0
# (``f'' = 1/x > 0``), but the factorable path shatters it into a loose bilinear
# ``x*(log x)`` over the DECOUPLED box (McCormick allows ``x=x_ub, log=log(x_lb)``
# simultaneously -> a floor far below the true convex minimum). The generic
# interval-Hessian certifier cannot recover the convexity of the factored form
# (dependency problem). So we RECOGNIZE the atom and emit its EXACT convex hull
# (tangent under + secant over) via the shared 1-D emitter — the same tight
# treatment ``exp``/``log`` already get from ``_UNIVARIATE_FN``. Sound by
# construction (a tangent of a convex function is a global underestimator; the
# secant chord is a global overestimator). ``DISCOPT_ENTROPY_ATOM``: default ON since
# 2026-10-26 (graduated with the #1982 bundle, which needs it on ``ex8_5_*``'s
# ``x log x`` over ``[0, 1]``); ``=0`` restores the product path. Recognizes
# ``t*log(t)`` for any shared affine form ``t`` (so
# ``x log x``, ``(a x) log(a x)`` and ``(a x + b) log(a x + b)`` all fire); the
# relative-entropy generalization ``x log(x/y)`` has its own gated atom below.
def _linform_eq(a: LinForm, b: LinForm) -> bool:
    """Do two LinForms represent the same affine expression (same nonzero coeffs
    and constant)? Used to recognize ``t*log(t)`` for a shared affine ``t``."""
    if abs(a.const - b.const) > 1e-12:
        return False
    ca = {j: c for j, c in a.coeffs.items() if c != 0.0}
    cb = {j: c for j, c in b.coeffs.items() if c != 0.0}
    return ca.keys() == cb.keys() and all(abs(ca[j] - cb[j]) <= 1e-12 for j in ca)


def _entropy_prod_var(ctx: "_Builder", node: CNode):
    """If ``node`` is ``t*log(t)`` for a shared AFFINE form ``t`` (unit exponents),
    return ``(lt_t, lo, hi)`` for the shared 1-D entropy envelope; else ``None``.
    Covers ``x*log(x)``, ``(a x)*log(a x)``, ``(a x + b)*log(a x + b)`` — all convex
    (``t log t`` composed with an affine ``t``). Only recognized when the base
    factor and the log argument are the *same* affine form, so it is never
    mis-applied to a genuine bilinear ``x*log(y)``."""
    if node.kind != "prod":
        return None
    (exps,) = node.payload
    if len(node.children) != 2 or not all(float(e) == 1.0 for e in exps):
        return None
    for i, ch in enumerate(node.children):
        if ch.kind == "call" and ch.payload == "log":
            other = node.children[1 - i]
            (larg,) = ch.children
            lt_o = ctx.rep(other)
            if _linform_eq(lt_o, ctx.rep(larg)):
                lo, hi = ctx.bounds(other)
                return lt_o, lo, hi
    return None


# xexp atom (issue #632 adjacent-atom family). ``t*exp(t)`` is convex on ``t >= -2``
# (``f''(t) = exp(t)(t+2) >= 0``), but the factorable path shatters it into a bilinear
# ``t * exp(t)`` (``t`` against the convex-relaxed ``exp``) -> loose (root gap ~2.3 on
# an interior-min box). Recognize the atom for a shared affine ``t`` and emit its exact
# 1-D convex envelope (tangent under + secant over). Sound on any box with ``lo >= -2``
# (fully convex there). Gated ``DISCOPT_XEXP_ATOM`` (default OFF; byte-identical off).
# On ``lo < -2`` (box spans the inflection) or an overflow-prone ``hi`` fall through to
# the sound product path.
def _xexp(t: float) -> float:
    return t * math.exp(t)


def _xexp_prime(t: float) -> float:
    return math.exp(t) * (1.0 + t)


def _xexp_prod_var(ctx: "_Builder", node: CNode):
    """If ``node`` is ``t*exp(t)`` for a shared AFFINE form ``t`` (unit exponents),
    return ``(lt_t, lo, hi)`` for the shared 1-D xexp envelope; else ``None``.
    Covers ``x*exp(x)``, ``(a x)*exp(a x)``, ``(a x + b)*exp(a x + b)``. Recognized
    only when the base factor and the exp argument are the SAME affine form, so it is
    never mis-applied to a genuine bilinear ``x*exp(y)``."""
    if node.kind != "prod":
        return None
    (exps,) = node.payload
    if len(node.children) != 2 or not all(float(e) == 1.0 for e in exps):
        return None
    for i, ch in enumerate(node.children):
        if ch.kind == "call" and ch.payload == "exp":
            other = node.children[1 - i]
            (earg,) = ch.children
            lt_o = ctx.rep(other)
            if _linform_eq(lt_o, ctx.rep(earg)):
                lo, hi = ctx.bounds(other)
                return lt_o, lo, hi
    return None


# ATOM-REDUNDANCY-REVIEW: redundant (relent — measured 0->0 nodes; see the cluster note above).
# Relative-entropy atom (issue #632 adjacent-atom family). ``x*log(x/y)`` is
# JOINTLY convex on x,y>0 (the perspective of ``x log x``), but the factorable
# path relaxes it as ``x * log(x/y)`` (a bilinear of x against the concave-relaxed
# ``log(x/y)``) -> loose. Recognize the atom and emit its joint convex OA: tangent
# planes ``w >= D0 + dD/dx (x-x0) + dD/dy (y-y0)`` with dD/dx = log(x0/y0)+1,
# dD/dy = -x0/y0. Sound for ANY (x0,y0) with x0,y0>0 (tangent of a jointly-convex
# function). Gated ``DISCOPT_RELENT_ATOM`` (default OFF; byte-identical off).
def _relent_vars(ctx: "_Builder", node: CNode):
    """If ``node`` is ``x*log(x/y)`` (unit-coeff single vars x != y), return
    ``(col_x, col_y, (lox, hix, loy, hiy))``; else ``None``."""
    if node.kind != "prod":
        return None
    (exps,) = node.payload
    if len(node.children) != 2 or not all(float(e) == 1.0 for e in exps):
        return None
    for i, ch in enumerate(node.children):
        if ch.kind == "call" and ch.payload == "log":
            other = node.children[1 - i]
            (ratio,) = ch.children
            sv = ctx.single_var_affine(ctx.rep(other))
            if sv is None or abs(sv[1] - 1.0) > 1e-12 or ratio.kind != "prod":
                return None
            colx = sv[0]
            (rexps,) = ratio.payload
            if len(ratio.children) != 2:
                return None
            num = den = None
            for rc, re in zip(ratio.children, rexps):
                svr = ctx.single_var_affine(ctx.rep(rc))
                if svr is None or abs(svr[1] - 1.0) > 1e-12:
                    return None
                if abs(float(re) - 1.0) < 1e-12:
                    num = svr[0]
                elif abs(float(re) + 1.0) < 1e-12:
                    den = svr[0]
            if num != colx or den is None or den == colx:
                return None
            lox, hix = ctx.bounds(other)
            return colx, den, (lox, hix, ctx.col_lb[den], ctx.col_ub[den])
    return None


def _emit_relent(ctx: "_Builder", w: int, colx: int, coly: int, box: tuple) -> bool:
    """Emit joint tangent-plane underestimators of ``w = x*log(x/y)``."""
    lox, hix, loy, hiy = box
    if not (lox > 0.0 and loy > 0.0 and _finite(lox, hix) and _finite(loy, hiy)):
        return False
    # Sound aux floor (interval product of x>0 and log(x/y)) so the bound certifies.
    lr, hr = math.log(lox / hiy), math.log(hix / loy)
    ctx.col_lb[w] = max(ctx.col_lb[w], min(xv * lv for xv in (lox, hix) for lv in (lr, hr)))
    ctx.col_ub[w] = min(ctx.col_ub[w], max(xv * lv for xv in (lox, hix) for lv in (lr, hr)))
    refs = [(0.5 * (lox + hix), 0.5 * (loy + hiy))]
    refs += [(a, b) for a in (lox, hix) for b in (loy, hiy)]
    emitted = False
    for x0, y0 in refs:
        d0 = x0 * math.log(x0 / y0)
        gx = math.log(x0 / y0) + 1.0
        gy = -x0 / y0
        # w >= d0 + gx(x-x0) + gy(y-y0) -> -w + gx*x + gy*y <= gx*x0 + gy*y0 - d0
        ctx.add_row({w: -1.0, colx: gx, coly: gy}, gx * x0 + gy * y0 - d0)
        emitted = True
    return emitted


def _build_product(ctx: _Builder, node: CNode, w: int) -> Envelope:
    """``w = prod_i base_i**e_i`` (all exponents positive => product/monomial).

    A product is first *canonicalized into a monomial*: every factor that is an
    affine multiple of a single original ``(c x_i)`` raised to an integer power is
    aggregated by variable into ``scalar · prod_i x_i**n_i`` (so the disguised
    univariate square ``(2 x_i)·x_i`` becomes ``2 x_i**2``, not a wide-box
    bilinear). Each aggregated ``x_i**n_i`` (n_i>=2) is relaxed by its *tight*
    secant/tangent power envelope (and registered as a monomial so the
    univariate-square / edge-concave / PSD separators fire); the ``n_i==1``
    variables and any remaining general factors are McCormick-folded pairwise —
    sound at every step. The scalar links to ``w`` by an exact equality. Without
    this aggregation, pairwise McCormick of ``(c x_i)·x_i`` over a wide box is
    hopelessly loose (st_miqp2: -221 vs -13.06).
    """
    # Entropy atom (gated): recognize ``x*log(x)`` and emit its exact convex
    # envelope instead of the loose decoupled-bilinear fold. Off by default =>
    # byte-identical. The atom has no value below 0, so a box that reaches past 0 is
    # enveloped from 0 on (#2942; ``DISCOPT_DOMAIN_CLIP=0``: falls through to the
    # product path, whose factor ``log(x)`` has no lower end there).
    if os.environ.get("DISCOPT_ENTROPY_ATOM", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    ):
        _ent = _entropy_prod_var(ctx, node)
        if _ent is not None:
            _lt, _lo, _hi = _ent
            if _lo < 0.0 < _hi and ctx._domain_clip:
                _lo = 0.0
                _pin_closed_edge_aux(ctx, w, "entropy", _lo, _hi)
            if _lo >= 0.0:
                n0 = len(ctx.rows)
                _tight = _emit_1d(ctx, w, _lt, _lo, _hi, _xlogx, _xlogx_prime, "convex")
                if _tight:
                    # #2421: the kernel's ``XLogX`` atom regenerates these rows per box.
                    _record_linform_uni(ctx, w, _lt, _KERNEL_UNI_ATOMS_XLOGX, 0.0, n0)
                return Envelope(rows=[], tight=_tight)
    # xexp atom (gated): recognize ``t*exp(t)`` on its convex region ``t>=-2`` and emit
    # the exact 1-D convex envelope. ``lo<-2`` (spans the inflection) or an overflow-prone
    # ``hi`` => fall through to the sound product path. Off by default => byte-identical.
    if os.environ.get("DISCOPT_XEXP_ATOM") == "1":
        _xe = _xexp_prod_var(ctx, node)
        if _xe is not None:
            _lt, _lo, _hi = _xe
            if _lo >= -2.0 and _hi <= 700.0:
                _tight = _emit_1d(ctx, w, _lt, _lo, _hi, _xexp, _xexp_prime, "convex")
                return Envelope(rows=[], tight=_tight)
    # Relative-entropy atom (gated): joint convex OA of x*log(x/y). Off => identical.
    if os.environ.get("DISCOPT_RELENT_ATOM") == "1":
        _re = _relent_vars(ctx, node)
        if _re is not None and _emit_relent(ctx, w, _re[0], _re[1], _re[2]):
            return Envelope(rows=[], tight=False)

    (exps,) = node.payload
    scalar = 1.0
    var_exp: dict[int, int] = {}
    general: list[tuple[CNode, float]] = []
    for child, e in zip(node.children, exps):
        ef = float(e)
        lt = ctx.rep(child)
        sv = ctx.single_var_affine(lt) if ef.is_integer() and int(ef) >= 1 else None
        if sv is not None:
            col, coef = sv
            scalar *= coef ** int(ef)
            var_exp[col] = var_exp.get(col, 0) + int(ef)
        else:
            general.append((child, ef))

    # Log-space signomial band (additive, sound): tighter than McCormick for a wide
    # positive product / any fractional exponent. Intersects with the McCormick fold.
    logspace = _emit_logspace_band(ctx, w, node)

    # Nothing aggregated (no single-variable integer factor) => the original
    # pairwise-McCormick path is exactly correct; keep it (also the sole path when
    # every factor is a general multi-variable / nonlinear form).
    if not var_exp:
        factors = [_factor_value(ctx, ch, e) for ch, e in general]
        tight = _fold_product(ctx, w, factors)
        return Envelope(rows=[], tight=tight or logspace)

    # Assemble the relaxed factor values (LinForm, bounds, tracking-expr): tight
    # power envelopes for aggregated x_i**n_i, the bare variable for n_i==1, general
    # factors as-is. The tracking-expr (validation only) is the EXACT value the
    # factor represents, so the soundness harness can lift the true point.
    flat_expr = None
    if ctx.track_aux_exprs:
        from discopt._relax.canonical_expr import _flat_var_expr

        flat_expr = _flat_var_expr(ctx.model)
    factor_vals: list[tuple[LinForm, tuple[float, float], object]] = []
    for col, n in var_exp.items():
        fe = (flat_expr[col] ** n if n >= 2 else flat_expr[col]) if flat_expr is not None else None
        if n >= 2:
            lin, bb = _relax_var_power(ctx, col, n)
            factor_vals.append((lin, bb, fe))
        else:  # n == 1
            factor_vals.append((LinForm.col(col), (ctx.col_lb[col], ctx.col_ub[col]), fe))
    for child, e in general:
        factor_vals.append(_factor_value(ctx, child, e))

    if len(factor_vals) == 1:
        # w = scalar * (single relaxed factor). Exact link; the factor already
        # carries its own (tight) envelope.
        _emit_scaled_equality(ctx, w, factor_vals[0][0], scalar)
        return Envelope(rows=[], tight=True)

    # A non-unit scalar (e.g. the ``3`` the canonical atomizer folds into a factor
    # of ``-3·x0·x1``) must NOT be folded into a factor before the McCormick chain:
    # doing so scales a factor away from its bare original, so ``_fold_product`` can
    # no longer name the partial product and the bilinear/multilinear registration
    # the RLT/PSD separators consume is lost (issue #640 Bucket 2). Instead make the
    # node aux ``w`` the PURE (unscaled) product — ``_fold_product`` folds its
    # McCormick hull into ``w`` and registers it as the exact product of originals —
    # and carry the scalar in the node's REP (``rep_scale``). SOUNDNESS /
    # bound-neutrality: McCormick is 1-homogeneous in a scaled factor, so
    # ``scalar·hull(∏xᵢ) == hull(scalar·∏xᵢ)``; the LP feasible set is identical to
    # the old scaled-factor fold, only re-expressed as ``scalar·w`` with ``w`` the
    # named product column. Reusing ``w`` (rather than a second ``w == scalar·w_pure``
    # binding aux) keeps exactly ONE lifted column per product — what the RLT/PSD
    # separators, the cut-inheritance column identities, and the feasible-point
    # samplers expect (#640 Bucket 4).
    if scalar != 1.0:
        pure_b = factor_vals[0][1]
        for k in range(1, len(factor_vals)):
            pure_b = _interval_mul(pure_b, factor_vals[k][1])
        # ``w`` was allocated with the node (scalar·product) interval; reset it to the
        # PURE product interval — ``rep_scale`` recovers the node interval.
        ctx.col_lb[w], ctx.col_ub[w] = pure_b
        if ctx.track_aux_exprs:
            pe = factor_vals[0][2]
            for k in range(1, len(factor_vals)):
                pe = (pe * factor_vals[k][2]) if pe is not None else None  # type: ignore[operator]
            if pe is not None:
                ctx.aux_expr[w] = pe  # w now holds the PURE product value
        tight = _fold_product(ctx, w, factor_vals)
        return Envelope(rows=[], tight=tight, rep_scale=scalar)
    tight = _fold_product(ctx, w, factor_vals)
    return Envelope(rows=[], tight=tight)


def _emit_logspace_band(ctx: _Builder, w: int, node: CNode) -> bool:
    """Additive log-space envelope for a positive signomial ``w = coef·∏ xᵢ^{aᵢ}``.

    For a product/power/ratio of STRICTLY-POSITIVE original variables the tightest
    factorable relaxation is not recursive McCormick (loose on wide boxes / undefined
    for fractional exponents) but the log-space lift (Tawarmalani & Sahinidis; the
    surviving H-LOG construction). Emitted here as ADDITIONAL rows on ``w`` alongside
    the McCormick fold, so the relaxation is the intersection of the two — sound, and
    at-least-as-tight as McCormick alone:

    * ``zᵢ = ln xᵢ`` — concave, exact secant/tangent band binding each ``zᵢ`` to
      ``xᵢ`` (``_emit_1d``);
    * ``s = Σ aᵢ zᵢ`` — an exact linear equality (fresh column);
    * ``w = coef·exp(s)`` — convex (``coef>0``) / concave (``coef<0``), exact
      secant/tangent band binding ``w`` to ``s``.

    Every row touches the graph, so no feasible ``(x, w=∏xᵢ^{aᵢ})`` point is cut.
    Only fires for a genuinely-loose case (>=3 factors, or any non-integer / negative
    exponent — a single bilinear/trilinear-integer product is already at its McCormick
    hull, so log-space would only add redundant columns). Returns ``True`` if emitted.
    """
    from discopt._relax.milp_relaxation import _extract_positive_product

    n_orig = ctx.n_orig
    expr = ctx._expr(node)
    # #2394: the builder's own column-bound lists, not ``n_orig``-long array copies.
    # The extractor only indexes columns below ``n_orig``; the copies cost
    # O(n_orig) per product, 42 s of a 49 s build on a 33k-column split model.
    pp = _extract_positive_product(expr, ctx.model, n_orig, ctx.col_lb, ctx.col_ub)
    if pp is None:
        return False
    (coef, coef_hi), factors = pp
    if len(factors) < 2 or not (0.0 < coef and math.isfinite(coef_hi)):
        return False
    if ctx.logspace_box is not None:
        # #2421: the band exists only where it also exists on this box (the
        # producer's real box), so a probe build and a real-box build agree on it.
        dlb, dub = ctx.logspace_box
        if _extract_positive_product(expr, ctx.model, n_orig, dlb, dub) is None:
            return False
        for i in factors:
            lo_d, hi_d = float(dlb[i]), float(dub[i])
            if not (lo_d > 1e-12 and math.isfinite(hi_d) and hi_d > lo_d * (1.0 + 1e-15)):
                return False
    items = sorted(factors.items())
    non_trivial = len(items) >= 3 or any(not float(a).is_integer() or a < 0 for _i, a in items)
    if not non_trivial:
        return False  # pure low-arity positive integer product -> McCormick is exact

    flat_expr = None
    if ctx.track_aux_exprs:
        from discopt._relax.canonical_expr import _flat_var_expr

        flat_expr = _flat_var_expr(ctx.model)

    z_cols: list[int] = []
    a_list: list[float] = []
    # #2610: every box below is outward-rounded. A coefficient that is no double goes
    # on as its lower end, and ``s`` takes up what the others would have added.
    outward = outward_rounding_enabled()
    s_rhs = 0.0
    if outward and coef != coef_hi:
        s_rhs = lib_up(math.log(div_up(coef_hi, coef)))
    s_lo = 0.0
    s_hi = s_rhs
    for i, a in items:
        lo_i, hi_i = float(ctx.col_lb[i]), float(ctx.col_ub[i])
        if not (lo_i > 1e-12 and math.isfinite(hi_i) and hi_i > lo_i * (1.0 + 1e-15)):
            return False  # strict positivity + finite width required for the ln band
        af = float(a)
        zlo, zhi = math.log(lo_i), math.log(hi_i)
        if outward:  # ``ln 1 = 0`` is exact
            zlo, zhi = zlo and lib_down(zlo), zhi and lib_up(zhi)
        z = ctx.new_aux(zlo, zhi)
        if flat_expr is not None:
            from discopt import modeling as _dm

            ctx.aux_expr[z] = _dm.log(flat_expr[i])
        n0 = len(ctx.rows)
        if _emit_1d(
            ctx, z, LinForm.col(i), lo_i, hi_i, math.log, lambda t: 1.0 / t, "concave"
        ) or ctx.held_pole_at(n0):
            _record_linform_uni(ctx, z, LinForm.col(i), _KERNEL_UNI_ATOMS["log"], 0.0, n0)
        z_cols.append(z)
        a_list.append(af)
        if outward:
            t_lo, t_hi = mul_scalar_floats(af, af, zlo, zhi)
            s_lo, s_hi = s_lo + t_lo, s_hi + t_hi
            s_lo, s_hi = s_lo and next_down(s_lo), s_hi and next_up(s_hi)
        else:
            s_lo += af * (zlo if af > 0 else zhi)
            s_hi += af * (zhi if af > 0 else zlo)

    # s == Σ aᵢ zᵢ (exact linear equality via two <= rows).
    s = ctx.new_aux(s_lo, s_hi)
    if flat_expr is not None:
        from discopt import modeling as _dm

        s_expr = None
        for z_i, af in zip(z_cols, a_list):
            # aux_expr entries are validation-only tracking Expressions (typed object);
            # scaling/adding is runtime-valid via Expression.__rmul__/__add__.
            term = af * ctx.aux_expr[z_i]  # type: ignore[operator]
            s_expr = term if s_expr is None else s_expr + term
        ctx.aux_expr[s] = s_expr
    le = {s: 1.0}
    ge = {s: -1.0}
    for z_i, af in zip(z_cols, a_list):
        le[z_i] = le.get(z_i, 0.0) - af
        ge[z_i] = ge.get(z_i, 0.0) + af
    ctx.add_row(le, s_rhs)
    ctx.add_row(ge, 0.0)

    # w == coef·exp(s): convex band if coef>0, concave if coef<0.
    def f(t: float) -> float:
        return coef * math.exp(float(t))

    n0 = len(ctx.rows)
    if _emit_1d(
        ctx, w, LinForm.col(s), s_lo, s_hi, f, f, "convex" if coef > 0 else "concave"
    ) or ctx.held_pole_at(n0):
        # #2421: ``w`` may own another envelope (its power / product rows); the
        # producer claims this one by the rows it was emitted into.
        _record_linform_uni(ctx, w, LinForm.col(s), _KERNEL_UNI_ATOMS_SCALED_EXP, float(coef), n0)
    return True


def _build_ratio(ctx: _Builder, node: CNode, w: int) -> Envelope:  # noqa: D401
    """``w = prod_i base_i**e_i`` with a negative exponent (division).

    Same recursive McCormick fold as ``product`` — a negative-exponent factor
    ``base**(-k)`` is relaxed by :func:`_factor_value` as a 1-D power atom (convex
    reciprocal on a sign-definite base), then McCormick-combined. Sign-indefinite
    denominator => that factor's bounds are unbounded => its McCormick rows are
    skipped and the aux interval floor stands (sound; no finite bound, which is an
    orthogonal bound-validity concern, not a soundness one).
    """
    logspace = _emit_logspace_band(ctx, w, node)
    (exps,) = node.payload
    _register_ratio_of_originals(ctx, node, w)
    factors = [_factor_value(ctx, ch, float(e)) for ch, e in zip(node.children, exps)]
    tight = _fold_product(ctx, w, factors)
    return Envelope(rows=[], tight=(tight and len(factors) == 2) or logspace)


def _register_ratio_of_originals(ctx: _Builder, node: CNode, w: int) -> None:
    """Register ``w = (Π x_i) / (Π y_j)`` in ``ctx.ratio_map`` when exact.

    Only a quotient of BARE original variables (coefficient exactly 1, integer
    exponents) is registered — the consumer (the integer-ratio partition bound,
    issue #309) treats the registered aux as the exact quotient of the *named*
    originals, so a scaled/affine/aux factor must be refused (same soundness gate
    as :meth:`_Builder.single_orig_col` for the product maps). Metadata only:
    no rows are emitted and no behavior changes for non-consumers.
    """
    (exps,) = node.payload
    num: list[int] = []
    den: list[int] = []
    for child, e in zip(node.children, exps):
        ef = float(e)
        if not ef.is_integer() or ef == 0.0:
            return
        # Gate on the child KIND before touching its rep: ``ctx.rep`` builds the
        # child's envelope on first call, so probing a composite child here would
        # reorder aux/row creation relative to the pre-change build (a byte-level
        # layout change on the default path). A bare original is always safe.
        if getattr(child, "kind", None) != "var":
            return
        col = ctx.single_orig_col(ctx.rep(child))
        if col is None:
            return
        (num if ef > 0 else den).extend([col] * abs(int(ef)))
    if not num or not den:
        return
    ctx.ratio_map[(tuple(sorted(num)), tuple(sorted(den)))] = w


def _fold_product(ctx: _Builder, w: int, factors: list) -> bool:
    if len(factors) < 2:
        # A product node always has >= 2 factors; guard defensively.
        return False
    acc_lin, acc_b, acc_expr = factors[0]
    # Track the ORIGINAL columns multiplied so far while every factor folded to
    # this point is a bare original ``x_i`` (exponent 1); the moment ``acc_cols``
    # goes ``None`` (a scaled/aux/power factor entered) we can no longer name the
    # partial product as a pure multilinear of originals, so no further product is
    # registered on this chain.
    c0 = ctx.single_orig_col(acc_lin)
    acc_cols: Optional[list[int]] = [c0] if c0 is not None else None
    for k in range(1, len(factors)):
        fl, fb, fe = factors[k]
        tb = _interval_mul(acc_b, fb)
        if k == len(factors) - 1:
            target = w  # last product IS the node's aux (floor bounds already set)
        else:
            target = ctx.new_aux(tb[0], tb[1])
            if ctx.track_aux_exprs:
                ctx.aux_expr[target] = acc_expr * fe
        _emit_mccormick(ctx, target, acc_lin, acc_b, fl, fb)
        fcol = ctx.single_orig_col(fl)
        if acc_cols is not None and fcol is not None and fcol not in acc_cols:
            acc_cols = acc_cols + [fcol]
            # ``target`` == prod(x_c for c in acc_cols) exactly, tied to those
            # originals by the McCormick chain — sound to register.
            ctx.register_product(acc_cols, target)
        else:
            acc_cols = None
        acc_lin, acc_b = LinForm.col(target), tb
        if ctx.track_aux_exprs:
            acc_expr = acc_expr * fe
    # "tight" only for a plain bilinear pair with finite endpoints.
    return len(factors) == 2 and _finite(*factors[0][1], *factors[1][1])


def _interval_mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """The range of a product, outward-rounded (#2610): it becomes the box of the
    product's column, which has to hold every value of the product."""
    if any(math.isnan(v) for v in (*a, *b)):
        return (-math.inf, math.inf)
    if outward_rounding_enabled():
        return mul_scalar_floats(*a, *b)
    prods = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    prods = [p for p in prods if not math.isnan(p)]
    if not prods:
        return (-math.inf, math.inf)
    return (min(prods), max(prods))


def _build_multivar(ctx: _Builder, node: CNode, w: int) -> Envelope:
    """Multivariable intrinsic ``callN`` (min / max / centropy / …).

    Soundness:
      * ``max(a_i)``: ``max >= a_i`` for each argument (valid lower facets); the
        aux upper bound caps it. These are the exact convex-hull under-estimators.
      * ``min(a_i)``: ``min <= a_i`` for each argument (valid upper facets).
      * anything else (centropy, general n-ary): the sound aux interval floor.
    """
    fname: str = node.payload
    if fname.startswith("specnorm:"):
        return _build_spectral_norm(ctx, node, w)
    args = [ctx.rep(c) for c in node.children]
    if fname == "max" and len(args) >= 2:
        for la in args:  # w >= a_i  ->  a_i - w <= 0
            coeffs = dict(la.coeffs)
            coeffs[w] = coeffs.get(w, 0.0) - 1.0
            ctx.add_row(coeffs, -la.const)
        return Envelope(rows=[], tight=True)
    if fname == "min" and len(args) >= 2:
        for la in args:  # w <= a_i  ->  w - a_i <= 0
            coeffs = la.scaled(-1.0).coeffs
            coeffs[w] = coeffs.get(w, 0.0) + 1.0
            ctx.add_row(coeffs, la.const)
        return Envelope(rows=[], tight=True)
    return Envelope(rows=[], tight=False)  # interval floor (loose-but-sound)


#: Shrink applied to every spectral-norm cut coefficient so a cut can never
#: overshoot sigma_1 through rounding in the computed singular vectors: the cut
#: ``u^T X v <= sigma_1(X)`` needs ``|u| |v| <= 1``, and dividing by the computed
#: norms times ``1 - _SPEC_CUT_PAD`` guarantees it with margin.
_SPEC_CUT_PAD = 1e-12

#: Entry cuts ``w >= +-x_ij`` are one pair per element; past this many elements
#: they stop being cheap relative to what they add (the singular-pair cuts carry
#: the bound), so only the singular-pair cuts are emitted.
_SPEC_ENTRY_CUT_MAX = 400


def _build_spectral_norm(ctx: _Builder, node: CNode, w: int) -> Envelope:
    """``w = sigma_1(X)``, the spectral norm, ``X`` the node's row-major children (#1903).

    ``sigma_1(X) = max over unit u, v of u^T X v``, so **for any unit pair the row**
    ``w >= u^T X v`` **is valid everywhere** -- linear in ``X``, box-independent.
    Emitted for every singular pair of the box centre ``C`` (exact at ``C``: the top
    pair gives ``sigma_1(C)``) and, for small matrices, for ``u = e_i, v = +-e_j``
    (``w >= |x_ij|``). As branching shrinks the box around a point, the centre cut
    becomes exact there, so the lower side converges. The upper side is the aux
    column's bound, ``sigma_1(C) + sigma_1(R)`` / ``sigma_1(max|X|)``
    (``interval_eval._matrix_norm_interval``), whose gap is ``O(sigma_1(R))``.

    Sound by construction (each row is a dual-norm inequality); checked by
    graph-point sampling in ``test_spectral_norm.py``.
    """
    m_str, n_str = str(node.payload)[len("specnorm:") :].split("x")
    m, n = int(m_str), int(n_str)
    reps = [ctx.rep(c) for c in node.children]
    los = np.empty(m * n)
    his = np.empty(m * n)
    for k, child in enumerate(node.children):
        los[k], his[k] = ctx.bounds(child)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    if np.all(np.isfinite(los)) and np.all(np.isfinite(his)):
        center = (0.5 * (los + his)).reshape(m, n)
        u_mat, _, vt = np.linalg.svd(center, full_matrices=False)
        pairs.extend((u_mat[:, k], vt[k]) for k in range(min(m, n)))
    if m * n <= _SPEC_ENTRY_CUT_MAX:
        for i in range(m):
            for j in range(n):
                for sgn in (1.0, -1.0):
                    u = np.zeros(m)
                    v = np.zeros(n)
                    u[i], v[j] = 1.0, sgn
                    pairs.append((u, v))
    for u, v in pairs:
        norm_uv = float(np.linalg.norm(u)) * float(np.linalg.norm(v))
        if not (np.isfinite(norm_uv) and norm_uv > 0.0):
            continue
        coef = np.outer(u, v).reshape(-1) * ((1.0 - _SPEC_CUT_PAD) / norm_uv)
        # sum_k coef_k * X_k - w <= 0, with X_k = reps[k].coeffs . x + reps[k].const
        row: dict[int, float] = {}
        const = 0.0
        for ck, rk in zip(coef, reps):
            if ck == 0.0:
                continue
            for j, cj in rk.coeffs.items():
                row[j] = row.get(j, 0.0) + ck * cj
            const += ck * rk.const
        row[w] = row.get(w, 0.0) - 1.0
        ctx.add_row(row, -const)
    return Envelope(rows=[], tight=False)


def _build_opaque(ctx: _Builder, node: CNode, w: int) -> Envelope:
    """Unrepresentable node (CustomCall / MatMul / array / sign-spanning).

    The aux interval floor ``lo <= w <= hi`` is a sound outer relaxation on this
    node only (never an objective-wide feasibility drop) — the blueprint's
    "uniform-by-refusal" contract (§2 last row).
    """
    return Envelope(rows=[], tight=False)


ENVELOPE_LIBRARY: dict[str, Callable[[_Builder, CNode, int], Envelope]] = {
    "univariate_call": _build_univariate_call,
    "power": _build_power,
    "product": _build_product,
    "ratio": _build_ratio,
    "multivar": _build_multivar,
    "opaque": _build_opaque,
}


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def _fix_single_var_equalities(
    model: Model, flat_lb: np.ndarray, flat_ub: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse the box of any variable pinned by a single-variable equality.

    Scans ``==`` constraints whose (normalized ``body == rhs``) body is affine in a
    SINGLE original variable, ``a*x_i + c == rhs`` ⇒ ``x_i = (rhs - c)/a``, and
    intersects ``x_i``'s box with the fixed value. This is EXACT, not a relaxation:
    the equality is already a hard model constraint, so fixing the variable removes
    no feasible point; it only lets the per-atom envelopes below see the collapsed
    box (e.g. ``tan(x)`` on ``x == 0`` relaxes to the exact ``0`` instead of the
    loose mixed-curvature interval over the declared box). The fix is applied only
    when the pinned value lies inside the current box; an out-of-box value is left
    for the equality's own LP rows to expose as infeasible (never silently widen or
    empty the box here). Returns fresh arrays; inputs are untouched.

    Cost (issue #875). This scan is ``O(sum of equality body sizes)``, NOT
    ``O(n_constraints * n_vars)``: it reads the *sparse* affine linearization, whose
    dict carries one entry per referenced variable. The dense
    ``_linearize_affine_expr`` allocates and zeroes an ``n_vars`` array per call, and
    walking that array in Python to find the single nonzero costs ``n_vars`` again —
    on ``watercontamination0202`` (106,711 vars / 107,209 rows) that was **~460 s of
    a 30 s solve budget**, 23 of 29 stack samples, for bodies with ONE leaf each.
    The pass runs before the relaxation build and before any node exists, so nothing
    downstream bounded it.
    """
    lb = np.array(flat_lb, dtype=np.float64)
    ub = np.array(flat_ub, dtype=np.float64)
    n = len(lb)
    for con in model._constraints:
        if getattr(con, "sense", None) != "==":
            continue
        try:
            terms, const = _linearize_affine_expr_sparse(con.body, model, n)
        except (ValueError, TypeError):
            continue
        # Exact zeros only: a dropped ``1e-13 y`` would make ``x + 1e-13 y == 1`` a
        # pin of ``x`` although ``y`` in ``[-1e13, 0]`` moves it by 1. And the pin
        # divides the row's residual, round-off included, by ``c``; a noise ``c``
        # (HiGHS's ``small_matrix_value`` 1e-9, ``HighsOptions.h:787``) turns that
        # round-off into the pinned value (#2362 sweep).
        nz = [(j, c) for j, c in terms.items() if c != 0.0]
        if len(nz) != 1:
            continue
        j, c = nz[0]
        if abs(c) <= 1e-9:
            continue
        # The sparse core does not range-check its keys; the dense wrapper's array
        # store did, by raising an (uncaught) IndexError. Both are unreachable for a
        # box covering the model's own flat variables, but a pin we cannot index is
        # a pin we must not apply — skip rather than write outside the box.
        if not (0 <= j < n):
            continue
        val = (float(con.rhs) - float(const)) / c
        if not math.isfinite(val):
            continue
        # Only collapse within the existing box; leave any infeasibility (val
        # outside [lb, ub]) to the equality's own rows so we never empty the box.
        if lb[j] - 1e-9 <= val <= ub[j] + 1e-9:
            new_lo = max(lb[j], val)
            new_hi = min(ub[j], val)
            # #1537: the tolerance admits a ``val`` up to 1e-9 OUTSIDE the box, and
            # then the plain intersection above is crossed (``val > ub`` gives
            # ``new_lo = val > new_hi = ub``). A crossed box is not a box: every
            # ``Interval`` over it raises, so the whole relaxation build failed.
            # The two candidates are the same pin up to roundoff -- a row-scaled
            # copy of a model computes ``(s*rhs - s*c)/(s*a)``, one ulp off the
            # unscaled ``val`` -- so collapse to their hull, which contains both
            # and is still a width-roundoff box (sound: it removes no point the
            # existing box and the pin agree on).
            if new_lo > new_hi:
                new_lo, new_hi = new_hi, new_lo
            lb[j] = new_lo
            ub[j] = new_hi
    return lb, ub


def _emit_quadratic_rlt(
    ctx: _Builder, model: Model, flat_lb: np.ndarray, flat_ub: np.ndarray
) -> None:
    """Add quadratic constraint-factor RLT rows (issue #640 Bucket 2, Phase 2).

    For each degree-2 polynomial constraint ``g {<=,==} 0`` and each variable
    ``x_m`` in its support with a finite box, multiply ``(-g)`` (which is ``>= 0``
    on the feasible region) by the bound factors ``(x_m - l_m) >= 0`` and
    ``(u_m - x_m) >= 0``. Expanding yields degree-3 monomials ``x_k x_l x_m`` which
    are lifted on demand (recursive McCormick over the registered lower-degree
    product columns) and linearized. The assembled row (single-sourced through
    ``rlt_quadratic_bound_cut_row``) is a valid inequality in the lifted space —
    it equals the non-negative product at every feasible point, so it never cuts a
    feasible point (sound, only tightens). An equality parent ``g == 0`` also gets
    the reverse row (pinning the product to zero). Selective (only constraints
    touching the model's nonlinear support) and capped (``DISCOPT_RLT_QUAD_MAX``
    new columns) so the LP does not blow up.
    """
    from discopt._relax.milp_relaxation import _quadratic_constraint_forms
    from discopt._relax.rlt_cuts import rlt_quadratic_bound_cut_row
    from discopt.solver_tuning import current as _tuning

    n_orig = ctx.n_orig
    forms = _quadratic_constraint_forms(model, n_orig)
    if not forms:
        return

    # Vars that participate in some registered nonlinear product — the RLT factor
    # is only worth forming where it touches nonlinear structure.
    nonconvex: set[int] = set()
    for a, b in ctx.bilinear_map:
        nonconvex.update((a, b))
    for i, _p in ctx.monomial_map:
        nonconvex.add(i)
    for tri in ctx.trilinear_map:
        nonconvex.update(tri)
    for multi in ctx.multilinear_map:
        nonconvex.update(multi)

    # sorted-multiset -> lifted column, seeded from the base decomposition.
    rlt_prod: dict[tuple[int, ...], int] = {}
    for (a, b), col in ctx.bilinear_map.items():
        rlt_prod[tuple(sorted((a, b)))] = col
    for (i, p), col in ctx.monomial_map.items():
        if p == 2:
            rlt_prod[(i, i)] = col
    for tri, col in ctx.trilinear_map.items():
        rlt_prod[tuple(sorted(tri))] = col

    cap = int(_tuning().rlt_quad_max)
    start_cols = len(ctx.col_lb)

    def _finite_box(c: int) -> bool:
        return _finite(ctx.col_lb[c], ctx.col_ub[c])

    def _lift_pair(cp: int, cq: int) -> int:
        bp = (ctx.col_lb[cp], ctx.col_ub[cp])
        bq = (ctx.col_lb[cq], ctx.col_ub[cq])
        tb = _interval_mul(bp, bq)
        w = ctx.new_aux(tb[0], tb[1])
        _emit_mccormick(ctx, w, LinForm.col(cp), bp, LinForm.col(cq), bq)
        return w

    def _ensure(key: tuple[int, ...]) -> Optional[int]:
        key = tuple(sorted(key))
        hit = rlt_prod.get(key)
        if hit is not None:
            return hit
        if len(key) == 1:
            return key[0]
        if len(ctx.col_lb) - start_cols >= cap:
            return None
        if len(key) == 2:
            a, b = key
            if not (_finite_box(a) and _finite_box(b)):
                return None
            w = _lift_pair(a, b)
            rlt_prod[key] = w
            ctx.register_power(a, 2, w) if a == b else ctx.register_product([a, b], w)
            return w
        if len(key) == 3:
            a, b, c = key
            pair = _ensure((a, b))
            if pair is None or len(ctx.col_lb) - start_cols >= cap or not _finite_box(c):
                return None
            w = _lift_pair(pair, c)
            rlt_prod[key] = w
            if len({a, b, c}) == 3:
                ctx.register_product([a, b, c], w)
            return w
        return None

    specs: list[tuple] = []
    for quad, lin, const, sense in forms:
        support = set(lin) | {k for k, _ in quad} | {ll for _, ll in quad}
        if not (support & nonconvex):
            continue
        for mm in sorted(support):
            ctx.poll_abort("quadratic RLT")
            if not _finite_box(mm):
                continue
            required: set[tuple[int, ...]] = set()
            for i in lin:
                required.add(tuple(sorted((i, mm))))
            for ka, kb in quad:
                required.add(tuple(sorted((ka, kb))))
                required.add(tuple(sorted((ka, kb, mm))))
            prod_map: dict[tuple[int, ...], int] = {}
            ok = True
            for req in required:
                rc = _ensure(req)
                if rc is None:
                    ok = False
                    break
                prod_map[req] = rc
            if not ok:
                continue
            specs.append((quad, lin, const, mm, ctx.col_lb[mm], ctx.col_ub[mm], sense, prod_map))

    if not specs:
        return
    n_total = len(ctx.col_lb)

    def _orig_col(i: int) -> Optional[int]:
        return i if 0 <= i < n_orig else None

    for quad, lin, const, mm, lm, um, sense, prod_map in specs:
        ctx.poll_abort("quadratic RLT")

        def _prod_col(key: tuple[int, ...], _pm: dict = prod_map) -> Optional[int]:
            return _pm.get(tuple(sorted(key)))

        for lower, bnd in ((True, lm), (False, um)):
            assembled = rlt_quadratic_bound_cut_row(
                quad, lin, const, mm, float(bnd), lower, _orig_col, _prod_col, n_total
            )
            if assembled is None:
                continue
            coeffs, rhs = assembled
            nz = np.flatnonzero(coeffs)
            # coeffs·z >= rhs  ->  -coeffs·z <= -rhs.
            ctx.add_row({int(j): -float(coeffs[j]) for j in nz}, -float(rhs))
            if sense == "==":
                ctx.add_row({int(j): float(coeffs[j]) for j in nz}, float(rhs))


def _rlt_lineq_forms_enabled() -> bool:
    """``DISCOPT_RLT_LINEQ_FORMS`` (default ON, ``=0`` opts out): the constraint-factor
    rows of :func:`_emit_linear_equality_form_rlt`. Under ``DISCOPT_RLT_LINEQ``.
    Measurement: docs/dev/performance-plan.md section 231."""
    raw = os.environ.get("DISCOPT_RLT_LINEQ_FORMS", "1").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"DISCOPT_RLT_LINEQ_FORMS={raw!r} is not recognized (0|1)")
    return raw == "1"


def _linear_equality_rows(ctx: _Builder, model: Model) -> list[tuple[dict[int, float], float]]:
    """The model's linear equalities ``a'x + c == 0`` as ``(a, c)`` over the original
    columns. A body the affine linearizer refuses (nonlinear, non-finite coefficient)
    is not a linear factor and is skipped; the quadratic pass owns those."""
    from discopt._relax.milp_relaxation import _linear_form_terms

    rows: list[tuple[dict[int, float], float]] = []
    for constraint in model._constraints:
        if constraint.sense != "==":
            continue
        form = _linear_form_terms(constraint.body, model, ctx.n_orig)
        if form is None:
            continue
        terms, const = form
        terms = {int(i): float(a) for i, a in terms.items() if a != 0.0}
        # The stored constraint is ``body == rhs`` and the linearizer describes the
        # BODY only, so the zero-form constant is ``const - rhs`` — the same shift
        # the base constraint-row loop applies. Dropping ``rhs`` here would emit
        # ``(a'x + const) x_j == 0`` for a constraint that never said that, which
        # for a nonzero rhs is a WRONG row, not merely a weak one.
        if terms:
            rows.append((terms, float(const) - float(constraint.rhs)))
    return rows


def _emit_linear_equality_rlt(ctx: _Builder, model: Model) -> None:
    """Add level-1 RLT rows from the model's *linear equality* constraints.

    For an equality body ``a'x + c == 0`` and any variable ``x_j``, the product

        ``(a'x + c) * x_j == 0``

    is an identity on the feasible region. Linearized over the lifted product
    columns it becomes ``sum_i a_i X_ij + c x_j == 0`` — the Sherali–Adams
    constraint-factor row. It holds with *equality* at every feasible point
    (``X_ij = x_i x_j`` there), so it cannot remove one: sound by construction,
    tightening only the lifted McCormick polytope where ``X`` is free to drift
    from ``x x'``.

    Two properties distinguish this family from the bound-factor RLT passes
    (:func:`_emit_quadratic_rlt` and the per-node ``rlt_constraint_bound_cut``
    separator), and they are why it is worth having as its own pass:

    * **No binary requirement.** ``_relax/rlt.py``'s exhaustive RLT-1 LP is gated
      to binary variables because its ``X_ii = x_i`` diagonal and bound-factor
      rows need them. This row needs neither, so it applies to *continuous*
      nonconvex QPs — the class where the McCormick root bound is weakest.
    * **No box data.** Every coefficient comes from the constraint, not from
      ``[l, u]``, so the row is identical at every node of the tree. It is
      therefore a box-independent *fixed* row, which is what lets it flow through
      ``spatial_producer`` into the native Rust spatial kernel unchanged — the
      bound-factor families cannot, since the kernel regenerates only the
      per-term envelope rows when it patches a node box.

    Multipliers ``x_j`` are restricted to variables that already participate in
    some registered nonlinear product: elsewhere the row would tighten nothing
    and every ``X_ij`` it names would have to be lifted from scratch. Products
    the base decomposition did not register are lifted on demand (McCormick), up
    to ``DISCOPT_RLT_LINEQ_MAX`` new columns.
    """
    from discopt.solver_tuning import current as _tuning

    n_orig = ctx.n_orig

    rows = _linear_equality_rows(ctx, model)
    if not rows:
        return

    # Multiplier candidates: original variables inside some registered product.
    multipliers: set[int] = set()
    for a, b in ctx.bilinear_map:
        multipliers.update((a, b))
    for i, _p in ctx.monomial_map:
        multipliers.add(i)
    for tri in ctx.trilinear_map:
        multipliers.update(tri)
    for multi in ctx.multilinear_map:
        multipliers.update(multi)
    multipliers = {j for j in multipliers if 0 <= j < n_orig}
    if not multipliers:
        return

    prod: dict[tuple[int, int], int] = {}
    for (a, b), col in ctx.bilinear_map.items():
        prod[(min(a, b), max(a, b))] = col
    for (i, p), col in ctx.monomial_map.items():
        if p == 2:
            prod[(i, i)] = col

    cap = int(_tuning().rlt_lineq_max)
    start_cols = len(ctx.col_lb)

    def _pair_col(i: int, j: int) -> Optional[int]:
        """Lifted column for ``x_i x_j``, lifting it if the base build had no need
        for it. ``None`` when it cannot be lifted soundly (infinite box) or the
        new-column budget is spent — the caller then drops the whole row."""
        key = (min(i, j), max(i, j))
        hit = prod.get(key)
        if hit is not None:
            return hit
        if len(ctx.col_lb) - start_cols >= cap:
            return None
        a, b = key
        ba = (ctx.col_lb[a], ctx.col_ub[a])
        bb = (ctx.col_lb[b], ctx.col_ub[b])
        if not (_finite(*ba) and _finite(*bb)):
            return None
        tb = _interval_mul(ba, bb)
        w = ctx.new_aux(tb[0], tb[1])
        _emit_mccormick(ctx, w, LinForm.col(a), ba, LinForm.col(b), bb)
        prod[key] = w
        if a == b:
            ctx.register_power(a, 2, w)
        else:
            ctx.register_product([a, b], w)
        return w

    # With no new column allowed, only a variable that has a product with every
    # variable of the row can yield one (#2896: pinene50 tried 5.6 million pairs, 13 s
    # of a 30 s solve, to find these).
    partners = _product_partners(prod) if cap <= 0 else None

    for terms, const in rows:
        ctx.poll_abort("linear-equality RLT")
        candidates = multipliers
        if partners is not None:
            candidates = multipliers & _common_partners(partners, terms)
        for j in sorted(candidates):
            ctx.poll_abort("linear-equality RLT")
            row: dict[int, float] = {}
            ok = True
            for i, coef in terms.items():
                pair_col = _pair_col(i, j)
                if pair_col is None:
                    ok = False
                    break
                row[pair_col] = row.get(pair_col, 0.0) + coef
            if not ok:
                continue
            if const != 0.0:
                row[j] = row.get(j, 0.0) + const
            row = {c: v for c, v in row.items() if v != 0.0}
            if not row:
                continue
            # ``row · z == 0`` as the two inequalities the LP layer takes.
            for r in (row, {c: -v for c, v in row.items()}):
                before = len(ctx.rows)
                ctx.add_row(r, 0.0)
                if len(ctx.rows) > before:
                    ctx.nonenvelope_rows.append(before)


def _emit_linear_equality_form_rlt(ctx: _Builder, model: Model) -> None:
    """Constraint-factor rows whose products include ``x_j`` times an affine form (#2893).

    :func:`_emit_linear_equality_rlt` needs a column for every pair ``x_i x_j`` of the
    row. A balance written over a mixer or a stock, ``y_1 + y_2 == sum_i f_i``, usually
    meets its quality variable as ``q * (sum_i f_i)``, one column ``w`` for the whole
    sum: no pair ``f_i q`` exists, and the pass emitted nothing. The row it needs is
    ``w == y_1 q + y_2 q``.

    For each equality ``a'x + c == 0`` and variable ``x_j``, a multiple of a lifted
    ``x_j * (b'x + d)`` is taken out of ``a'x`` as long as one matches; what is left must
    be products ``x_i x_j`` that have a column, or have ``x_i`` fixed by an equality of
    its own (``v x_j`` is linear). No column is added. Like the pair rows
    these are identities at every feasible point and hold in every box.
    """
    single = _existing_product_cols(ctx)
    # x_j -> [(b, d, w, s)] with ``w == s * x_j * (b'x + d)``.
    forms: dict[int, list[tuple[dict[int, float], float, int, float]]] = {}
    for w, a, a0, b, b0 in ctx.bilinear_linform_specs:
        for (one, one0), (many, many0) in (((a, a0), (b, b0)), ((b, b0), (a, a0))):
            one = {int(i): float(v) for i, v in one.items() if v != 0.0}
            many = {int(i): float(v) for i, v in many.items() if v != 0.0}
            if len(one) != 1 or one0 != 0.0:
                continue
            ((j, s),) = one.items()
            if j >= ctx.n_orig or not many:
                continue
            if len(many) == 1:
                (i,) = many
                if (min(i, j), max(i, j)) in single:
                    continue
            forms.setdefault(j, []).append((many, float(many0), int(w), s))
    if not forms:
        return
    # Longest first, so that a sum is not lost to a product with one of its terms.
    # A row needs a look only at the multipliers with a form that starts in it.
    starts: dict[int, set[int]] = {}
    for j, group in forms.items():
        group.sort(key=lambda f: -len(f[0]))
        for form, *_ in group:
            starts.setdefault(next(iter(form)), set()).add(j)

    rows = _linear_equality_rows(ctx, model)
    fixed: dict[int, float] = {}
    for terms, const in rows:
        if len(terms) == 1:
            ((i, v),) = terms.items()
            if -const / v * v == -const:
                fixed[i] = -const / v

    for terms, const in rows:
        ctx.poll_abort("linear-equality form RLT")
        for j in sorted(set().union(*(starts.get(i, ()) for i in terms))):
            left, linear, emit = dict(terms), const, False
            row: dict[int, float] = {}
            for form, form0, w, s in forms[j]:
                i0 = next(iter(form))
                if i0 not in left or not form.keys() <= left.keys():
                    continue
                t = left[i0] / form[i0]
                if any(t * v != left[i] for i, v in form.items()):
                    continue
                for i in form:
                    del left[i]
                row[w] = row.get(w, 0.0) + t / s
                linear -= t * form0
            if not row:
                continue  # the pair pass has it, or it needs a new column
            for i, v in left.items():
                col = single.get((min(i, j), max(i, j)))
                if col is not None:
                    row[col] = row.get(col, 0.0) + v
                elif i in fixed:
                    linear += v * fixed[i]
                else:
                    break
            else:
                emit = True
            if not emit:
                continue
            row[j] = row.get(j, 0.0) + linear
            row = {c: v for c, v in row.items() if v != 0.0}
            for r in (row, {c: -v for c, v in row.items()}):
                before = len(ctx.rows)
                ctx.add_row(r, 0.0)
                if len(ctx.rows) > before:
                    ctx.nonenvelope_rows.append(before)


def _existing_product_cols(ctx: _Builder) -> dict[tuple[int, int], int]:
    """``(i, j) -> column`` (``i <= j``) for every product of two originals the
    build has lifted: bilinear pairs and ``x_i**2`` squares."""
    prod: dict[tuple[int, int], int] = {}
    for (a, b), col in ctx.bilinear_map.items():
        prod[(min(a, b), max(a, b))] = col
    for (i, p), col in ctx.monomial_map.items():
        if p == 2:
            prod[(i, i)] = col
    return prod


def _product_partners(prod: Iterable[tuple[int, int]]) -> dict[int, set[int]]:
    """``i -> {j}`` over the pairs of :func:`_existing_product_cols`."""
    partners: dict[int, set[int]] = {}
    for p, q in prod:
        partners.setdefault(p, set()).add(q)
        partners.setdefault(q, set()).add(p)
    return partners


def _common_partners(partners: dict[int, set[int]], support: Iterable[int]) -> set[int]:
    """The variables that have a lifted product with every variable of ``support``."""
    common: Optional[set[int]] = None
    for i in support:
        pi = partners.get(i, set())
        common = set(pi) if common is None else common & pi
        if not common:
            return set()
    return common or set()


def _emit_linear_inequality_rlt(ctx: _Builder, model: Model) -> None:
    """Bound-factor RLT rows for the linear inequalities, over existing products only.

    For a linear inequality written as the slack ``s(x) = g + a'x >= 0`` and a
    variable ``x_j`` with finite bounds ``[l, u]``, both

        ``s(x) * (x_j - l) >= 0``   and   ``s(x) * (u - x_j) >= 0``

    hold at every point of the box that satisfies the inequality: each is a
    product of two non-negative numbers. Expanded, ``s(x) * x_j = g x_j +
    sum_i a_i x_i x_j``. Replacing every ``x_i x_j`` by its lifted column
    ``X_ij`` gives a LINEAR row, and since ``X_ij = x_i x_j`` at every feasible
    point, the row cuts none of them. This is the Sherali-Adams level-1
    constraint-factor x bound-factor product {cite:p}`Sherali1990`.

    **Existing products only.** A row is emitted only when every ``X_ij`` it needs
    is already a lifted column, the policy of SCIP's RLT separator (its
    ``maxunknownterms`` defaults to 0, {cite:p}`Bestuzheva2023`). This pass never
    adds a column. The lineq pass's on-demand lifting multiplied nous1's
    relaxation from 104 to 1,072 columns and bought no bound, which is why that
    policy is the right one here (#1944).

    **Box data.** ``l`` and ``u`` are the BUILD box's bounds, so a row is valid in
    every sub-box of the build box and possibly in no larger one. That is the
    whole reason the rows are recorded in ``ctx.root_box_rows``. The native
    kernel only ever shrinks its root box, so the producer can carry the root-box
    rows as fixed rows at every node. They are weaker there than rows rebuilt at
    the node box would be, but never invalid. Equalities are skipped: for
    ``s(x) == 0`` the bound-factor products are the lineq rows minus a multiple
    of the constraint itself, so they add nothing (that is
    :func:`_emit_linear_equality_rlt`'s family).

    Measured motivation (#1944): every RLT cut SCIP 10 applies at tln4's root is
    from this family, over existing products, and removing SCIP's RLT separator
    costs 8.3 -> 3.8 there.
    """
    from discopt._relax.milp_relaxation import _linear_form_terms

    n_orig = ctx.n_orig
    prod = _existing_product_cols(ctx)
    if not prod:
        return
    partners = _product_partners(prod)

    # Slack forms ``g + a'x >= 0``, one per finite side of each inequality.
    slacks: list[tuple[dict[int, float], float]] = []
    for constraint in model._constraints:
        if constraint.sense not in ("<=", ">="):
            continue
        form = _linear_form_terms(constraint.body, model, n_orig)
        if form is None:
            continue
        terms, const = form
        terms = {int(i): float(a) for i, a in terms.items() if a != 0.0}
        if not terms:
            continue
        # Stored as ``body <sense> rhs`` with ``body = terms.x + const``.
        rhs = float(constraint.rhs)
        if not math.isfinite(rhs):
            continue
        if constraint.sense == "<=":  # rhs - body >= 0
            slacks.append(({i: -a for i, a in terms.items()}, rhs - const))
        else:  # body - rhs >= 0
            slacks.append((terms, const - rhs))

    for a, g in slacks:
        # A multiplier needs a product with EVERY variable of the row.
        for j in sorted(_common_partners(partners, a)):
            ctx.poll_abort("linear-inequality RLT")
            lo, hi = float(ctx.col_lb[j]), float(ctx.col_ub[j])
            # s(x) * x_j as {col: coef}: g x_j + sum_i a_i X_ij.
            sx: dict[int, float] = {j: g}
            for i, ai in a.items():
                col = prod[(min(i, j), max(i, j))]
                sx[col] = sx.get(col, 0.0) + ai
            for bound, lower in ((lo, True), (hi, False)):
                if not math.isfinite(bound):
                    continue
                # lower: s*x_j - l*s >= 0  ->  -(s*x_j) + l*a'x <= -l*g
                # upper: u*s - s*x_j >= 0  ->   (s*x_j) - u*a'x <=  u*g
                row: dict[int, float] = {}
                sgn = -1.0 if lower else 1.0
                for col, v in sx.items():
                    row[col] = row.get(col, 0.0) + sgn * v
                for i, ai in a.items():
                    row[i] = row.get(i, 0.0) - sgn * bound * ai
                rhs_row = sgn * bound * g
                before = len(ctx.rows)
                ctx.add_row(row, rhs_row)
                if len(ctx.rows) > before:
                    ctx.nonenvelope_rows.append(before)
                    ctx.root_box_rows.append(before)


def _clamped_breakpoints(
    raw: "np.ndarray", lo: float, hi: float, min_intervals: int = 2
) -> Optional[list[float]]:
    """Return sorted breakpoints of ``raw`` clipped to ``[lo, hi]`` with the box
    endpoints included, or ``None`` if fewer than ``min_intervals`` usable
    intervals remain.

    The node box (``lo, hi``) may be tighter than when the AMP partition was
    created, so breakpoints outside it are dropped and the true endpoints are
    re-inserted — the partition must exactly tile ``[lo, hi]`` for the
    disaggregation identity ``x == sum_k x_hat_k`` to be exact.
    """
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi - lo <= 1e-12:
        return None
    pts = [float(p) for p in np.asarray(raw, dtype=np.float64) if lo < float(p) < hi]
    merged = sorted({lo, hi, *pts})
    # Drop near-duplicate breakpoints that would create a degenerate interval.
    dedup: list[float] = [merged[0]]
    for p in merged[1:]:
        if p - dedup[-1] > 1e-9:
            dedup.append(p)
    if dedup[-1] < hi - 1e-12:
        dedup[-1] = hi
    if len(dedup) - 1 < min_intervals:
        return None
    return dedup


#: The largest Hessian that :meth:`_Builder._constant_indefinite_sum` writes out (32 MB).
_MAX_HESSIAN_COLUMNS = 2000
_MAX_PIECEWISE_CELLS = 144  # cap on grid cells per bilinear (cost guard)


def _add_piecewise_bilinear(
    ctx: "_Builder",
    a: int,
    b: int,
    w: int,
    a_pts: list[float],
    b_pts: Optional[list[float]],
) -> None:
    """Append a sound disaggregated piecewise-McCormick relaxation of ``w == x_a *
    x_b``: 2-D grid over partitions ``a_pts`` (of ``a``) and ``b_pts`` (of ``b``)
    when both are supplied, else 1-D over ``a_pts`` with ``b`` on its full box.

    Piecewise McCormick (Nagarajan et al., CP 2016; Alpine.jl): a cell binary
    ``lam`` per (interval-of-a x interval-of-b) cell, ``sum lam == 1``,
    disaggregates ``a = sum a_hat``, ``b = sum b_hat``, ``w = sum w_hat`` with each
    ``_hat`` copy confined to its cell when active (0 otherwise), and per-cell
    McCormick on ``w_hat`` using the CELL bounds. SOUNDNESS: for the TRUE point
    ``(a, b, w = a*b)`` in cell ``c*``, ``lam_{c*}=1`` (else 0), ``a_hat_{c*}=a``,
    ``b_hat_{c*}=b``, ``w_hat_{c*}=a*b`` (else 0) satisfies every row — no feasible
    point is cut; the full-box McCormick rows on ``w`` remain, so the result is
    their intersection (never looser, strictly tighter once ``lam`` is integral).
    Refining BOTH factors is required to certify a bilinear whose two factor ranges
    are both wide (1-D refinement of one factor plateaus at ``~Δ_other/4``).
    """
    bl = float(ctx.col_lb[b])
    bu = float(ctx.col_ub[b])
    if not (math.isfinite(bl) and math.isfinite(bu)):
        return
    # Build the grid of (a-interval, b-interval) cells. 1-D degenerates to a single
    # b-"interval" spanning the full box.
    a_ivs = list(zip(a_pts[:-1], a_pts[1:]))
    b_ivs = list(zip(b_pts[:-1], b_pts[1:])) if b_pts else [(bl, bu)]
    if len(a_ivs) * len(b_ivs) > _MAX_PIECEWISE_CELLS:
        b_ivs = [(bl, bu)]  # fall back to 1-D on ``a`` to bound the column count
    cells = [(alo, ahi, blo, bhi) for (alo, ahi) in a_ivs for (blo, bhi) in b_ivs]

    lam: list[int] = []
    a_hat: list[int] = []
    b_hat: list[int] = []
    w_hat: list[int] = []
    for alo, ahi, blo, bhi in cells:
        lam.append(ctx.new_aux(0.0, 1.0, integ=True))
        a_hat.append(ctx.new_aux(min(0.0, alo), max(0.0, ahi)))
        b_hat.append(ctx.new_aux(min(0.0, blo), max(0.0, bhi)))
        corners = [alo * blo, alo * bhi, ahi * blo, ahi * bhi, 0.0]
        w_hat.append(ctx.new_aux(min(corners), max(corners)))

    def _eq(coeffs: dict[int, float], rhs: float) -> None:
        ctx.add_row(coeffs, rhs)
        ctx.add_row({j: -c for j, c in coeffs.items()}, -rhs)

    n = len(cells)
    _eq({lam[k]: 1.0 for k in range(n)}, 1.0)
    _eq({a: 1.0, **{a_hat[k]: -1.0 for k in range(n)}}, 0.0)
    _eq({b: 1.0, **{b_hat[k]: -1.0 for k in range(n)}}, 0.0)
    _eq({w: 1.0, **{w_hat[k]: -1.0 for k in range(n)}}, 0.0)
    for k, (alo, ahi, blo, bhi) in enumerate(cells):
        # alo*lam <= a_hat <= ahi*lam ;  blo*lam <= b_hat <= bhi*lam
        ctx.add_row({a_hat[k]: 1.0, lam[k]: -ahi}, 0.0)
        ctx.add_row({a_hat[k]: -1.0, lam[k]: alo}, 0.0)
        ctx.add_row({b_hat[k]: 1.0, lam[k]: -bhi}, 0.0)
        ctx.add_row({b_hat[k]: -1.0, lam[k]: blo}, 0.0)
        # Per-cell McCormick (under):
        ctx.add_row({w_hat[k]: -1.0, b_hat[k]: alo, a_hat[k]: blo, lam[k]: -alo * blo}, 0.0)
        ctx.add_row({w_hat[k]: -1.0, b_hat[k]: ahi, a_hat[k]: bhi, lam[k]: -ahi * bhi}, 0.0)
        # Per-cell McCormick (over):
        ctx.add_row({w_hat[k]: 1.0, b_hat[k]: -alo, a_hat[k]: -bhi, lam[k]: alo * bhi}, 0.0)
        ctx.add_row({w_hat[k]: 1.0, b_hat[k]: -ahi, a_hat[k]: -blo, lam[k]: ahi * blo}, 0.0)


def _affine_product_partition_enabled() -> bool:
    """``DISCOPT_AFFINE_PRODUCT_PARTITION`` (default ON, ``=0`` opts out): the partitions
    of AMP reach the products that are not of two bare variables
    (:func:`_add_piecewise_linform_product`). Read once per build.
    Measurement: performance-plan.md section 277."""
    return os.environ.get("DISCOPT_AFFINE_PRODUCT_PARTITION", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _linform_product_axes(
    ctx: "_Builder", la: dict[int, float], lb_: dict[int, float], parts: Any
) -> list[tuple[int, list[tuple[float, float]]]]:
    """The partitioned columns to grid ``w = A * B`` over, with their intervals.

    The product is exact in the limit once every column of one factor is refined, so the
    factor with the fewest columns comes first. A column that would take the grid past
    ``_MAX_PIECEWISE_CELLS`` is left on its full box. Where the partition covers the first
    factor, the other is refined only if all its columns fit too: 200 products
    ``x_i * (q_i.x)`` are 400 cells over the ``x_i`` and 28,800 over all their columns, and
    AMP had no bound from those in 20 s. An interval of an integer column shrinks to the
    integers in it, and goes if it has none.
    """

    def _partitioned(v: int) -> bool:
        return v < ctx.n_orig and v in parts

    axes: list[tuple[int, list[tuple[float, float]]]] = []
    cells = 1
    seen: set[int] = set()
    refined = False  # a factor is, in all its columns
    for form in sorted((la, lb_), key=lambda form: (not all(map(_partitioned, form)), len(form))):
        before, whole = len(axes), all(map(_partitioned, form))
        for v in sorted(form):
            if v in seen or not _partitioned(v) or form[v] == 0.0:
                continue
            seen.add(v)
            pts = _clamped_breakpoints(
                np.asarray(parts[v], dtype=np.float64),
                float(ctx.col_lb[v]),
                float(ctx.col_ub[v]),
            )
            if pts is None:
                continue
            ivs = list(zip(pts[:-1], pts[1:]))
            if ctx.integrality[v]:
                rounded = {(float(math.ceil(lo)), float(math.floor(hi))) for lo, hi in ivs}
                ivs = sorted((lo, hi) for lo, hi in rounded if lo <= hi)
            if ivs and cells * len(ivs) <= _MAX_PIECEWISE_CELLS:
                cells *= len(ivs)
                axes.append((v, ivs))
            else:
                whole = False
        if refined and not whole:
            del axes[before:]
        refined = whole
    return axes


def _add_piecewise_linform_product(
    ctx: "_Builder",
    w: int,
    la: dict[int, float],
    const_a: float,
    lb_: dict[int, float],
    const_b: float,
    axes: list[tuple[int, list[tuple[float, float]]]],
) -> None:
    """:func:`_add_piecewise_bilinear` for ``w = A(x) * B(x)`` with affine ``A`` and ``B``,
    as ``(z0 - 10) * (z1 - 10)`` or ``(x + y) * (x - y)`` (#2943).

    A cell is a box of partition intervals of the columns ``axes``. ``A`` and ``B`` take
    their ranges over the cell, rounded outward, from the interval sums of their terms.
    Each cell has a binary ``lam``, and copies of ``A``, ``B`` and ``w`` that are 0 unless
    it is the active one. SOUNDNESS is that of the bare product: at a true point the cell
    that holds it has ``lam = 1`` and copies equal to ``A(x)``, ``B(x)`` and their product,
    which satisfies every row. The rows of ``w`` over the whole box remain.
    """

    def _plus(lo: float, hi: float, c: float, jl: float, jh: float) -> tuple[float, float]:
        low, high = (jl, jh) if c >= 0.0 else (jh, jl)
        lo = _directed.add_down(lo, _directed.mul_down(c, low))
        return lo, _directed.add_up(hi, _directed.mul_up(c, high))

    def _ranges(form: dict[int, float], const: float):
        """The range of the form over each cell: the columns of no axis are summed once."""
        split = {v for v, _ in axes}
        lo = hi = const
        for j, c in form.items():
            if j not in split:
                lo, hi = _plus(lo, hi, c, float(ctx.col_lb[j]), float(ctx.col_ub[j]))
        ranges = [(lo, hi)]
        for v, intervals in axes:
            c = form.get(v, 0.0)
            ranges = [_plus(*r, c, *iv) for r in ranges for iv in intervals]
        return ranges

    grid = itertools.product(*(intervals for _, intervals in axes))
    cells = list(zip(grid, _ranges(la, const_a), _ranges(lb_, const_b)))
    if not all(_finite(*a, *b) for _, a, b in cells):
        return

    def _copies(ranges: list[tuple[float, float]]) -> list[int]:
        return [ctx.new_aux(min(0.0, lo), max(0.0, hi)) for lo, hi in ranges]

    def _eq(coeffs: dict[int, float], rhs: float) -> None:
        ctx.add_row(coeffs, rhs)
        ctx.add_row({j: -c for j, c in coeffs.items()}, -rhs)

    lam = [ctx.new_aux(0.0, 1.0, integ=True) for _ in cells]
    a_hat = _copies([a for _, a, _ in cells])
    b_hat = _copies([b for _, _, b in cells])
    w_hat = _copies([_interval_mul(a, b) for _, a, b in cells])
    _eq({k: 1.0 for k in lam}, 1.0)
    _eq({**la, **{k: -1.0 for k in a_hat}}, -const_a)
    _eq({**lb_, **{k: -1.0 for k in b_hat}}, -const_b)
    _eq({w: 1.0, **{k: -1.0 for k in w_hat}}, 0.0)
    for i, (v, _) in enumerate(axes):
        # The column itself lies in its interval of the active cell.
        ctx.add_row({v: 1.0, **{k: -ivs[i][1] for k, (ivs, _, _) in zip(lam, cells)}}, 0.0)
        ctx.add_row({v: -1.0, **{k: ivs[i][0] for k, (ivs, _, _) in zip(lam, cells)}}, 0.0)
    for k, (_, (al, ah), (bl, bh)) in enumerate(cells):
        ctx.add_row({a_hat[k]: 1.0, lam[k]: -ah}, 0.0)
        ctx.add_row({a_hat[k]: -1.0, lam[k]: al}, 0.0)
        ctx.add_row({b_hat[k]: 1.0, lam[k]: -bh}, 0.0)
        ctx.add_row({b_hat[k]: -1.0, lam[k]: bl}, 0.0)
        # McCormick on the cell. The constant is a product, rounded to the loose side.
        for ea, eb in ((al, bl), (ah, bh)):
            const = -_directed.mul_up(ea, eb)
            ctx.add_row({w_hat[k]: -1.0, b_hat[k]: ea, a_hat[k]: eb, lam[k]: const}, 0.0)
        for ea, eb in ((al, bh), (ah, bl)):
            const = _directed.mul_down(ea, eb)
            ctx.add_row({w_hat[k]: 1.0, b_hat[k]: -ea, a_hat[k]: -eb, lam[k]: const}, 0.0)


# Univariate intrinsics eligible for piecewise refinement: ``fname -> (f, f',
# curvature(arg_lo, arg_hi))``. Reuses the static-envelope table and adds ``tan``
# (absent there because it has no single-curvature envelope over a box straddling
# its inflection — the exact case piecewise splitting fixes).
# Every ``_UNIVARIATE_FN`` entry, minus its ``domain_ok`` (the partition path
# guards the domain by the PIECE's box, not the whole box's ``lo``).
#
# ``tan`` used to be listed separately here with ``_curv_by_sign(True)``, which is
# its curvature only WITHIN one branch: on a piece straddling a pole that verdict
# claims a definite curvature, and the resulting endpoint chord is not a chord of
# the graph at all (``tan`` runs to +inf and returns from -inf in between). Now
# that ``tan`` is in ``_UNIVARIATE_FN``, the splat below carries the branch-aware
# ``_curv_tan``, which abstains on exactly those pieces (issue #1277).
_PIECEWISE_UNIVARIATE_FN: dict[str, tuple[Callable, Callable, Callable]] = {
    name: (f, fp, cv) for name, (f, fp, cv, _dom) in _UNIVARIATE_FN.items()
}


def _single_orig_affine(ctx: "_Builder", lt: "LinForm") -> Optional[tuple[int, float]]:
    """Return ``(var_idx, coeff)`` iff ``lt`` is ``coeff*x_i (+ const)`` for a single
    ORIGINAL variable (any nonzero coeff, any const), else ``None``."""
    items = [(j, c) for j, c in lt.coeffs.items() if c != 0.0]
    if len(items) != 1:
        return None
    j, c = items[0]
    if 0 <= j < ctx.n_orig and math.isfinite(c) and c != 0.0:
        return (j, float(c))
    return None


#: Most inflection points one univariate atom may inject into its partition
#: (#1506). Each injected point splits a partition interval and costs one binary
#: selector plus two continuous columns and ~10 rows, so the count must be bounded
#: by something other than the box width: ``sin`` on ``[-1e9, 1e9]`` has ~6.4e8
#: inflections, which the unbounded enumeration walked in pure Python inside the
#: relaxation build, where no deadline is checked. 64 inflections is an argument
#: span of ~64*pi ~ 201. This is a COST cap, not a tightness claim: below it the
#: injected set is exactly the pre-#1506 enumeration, above it the extra pieces are
#: simply not added (sound: see ``_univariate_inflection_args``).
_MAX_INFLECTION_POINTS = 64


def _periodic_inflection_range(fname: str, alo: float, ahi: float) -> Optional[tuple[int, int]]:
    """``(k_min, k_max)`` such that the ``sin``/``cos`` inflections in ``[alo, ahi]``
    are ``start + k*pi`` for ``k_min <= k <= k_max``, or ``None`` when an endpoint
    is not finite (there are infinitely many; nothing can be enumerated).

    O(1) whatever the width, so callers can COUNT before they enumerate.
    """
    if not (math.isfinite(alo) and math.isfinite(ahi)):
        return None
    start = 0.0 if fname == "sin" else 0.5 * math.pi
    return math.ceil((alo - start) / math.pi), math.floor((ahi - start) / math.pi)


def _univariate_inflection_args(
    fname: str, alo: float, ahi: float, max_points: int = _MAX_INFLECTION_POINTS
) -> Optional[list[float]]:
    """Curvature-change (inflection) points of ``fname`` inside ``(alo, ahi)`` in
    ARGUMENT space, so each sub-interval is single-curvature.

    Returns ``None`` -- "too many to enumerate" -- when the interval is unbounded
    or holds more than ``max_points`` inflections (#1506). ``None`` is not "no
    inflections": the caller must not treat the interval as single-curvature. It
    is safe to inject nothing for such an interval, because a piece that straddles
    an inflection gets no curvature verdict and keeps only its sound interval
    floor (``_emit_piecewise_1d`` emits no rows for ``curv is None``).
    """
    out: list[float] = []
    # f'' has the sign of the argument -> inflection at 0.
    if fname in ("tan", "tanh", "atan", "asin", "asinh", "atanh", "erf", "sinh"):
        if alo < 0.0 < ahi:
            out.append(0.0)
        return out
    if fname in ("sin", "cos"):
        # sin'' = -sin (inflections at k*pi); cos'' = -cos (inflections at pi/2+k*pi).
        rng = _periodic_inflection_range(fname, alo, ahi)
        if rng is None:
            return None
        k_min, k_max = rng
        if k_max - k_min + 1 > max_points:
            return None
        start = 0.0 if fname == "sin" else 0.5 * math.pi
        for k in range(k_min, k_max + 1):
            p = start + k * math.pi
            if alo < p < ahi:
                out.append(float(p))
    return out


def _partition_inflection_args(
    fname: str, coeff: float, const: float, pts: list[float]
) -> list[float]:
    """Inflection points (ARGUMENT space) to inject into the partition ``pts`` of
    ``x`` for the atom ``fname(coeff*x + const)``, at most
    ``_MAX_INFLECTION_POINTS`` of them (#1506).

    When the whole box holds no more than the cap, every inflection is injected --
    the pre-#1506 behaviour, unchanged. Otherwise (a wide box) each partition
    interval gets its own inflections when it holds at most the cap still unspent,
    so the narrow intervals AMP refines around the incumbent become
    single-curvature while a wide interval stays one mixed-curvature piece with
    its sound interval floor. The work is O(len(pts) + cap), independent of the
    box width.
    """
    whole = _univariate_inflection_args(
        fname,
        min(coeff * pts[0] + const, coeff * pts[-1] + const),
        max(coeff * pts[0] + const, coeff * pts[-1] + const),
    )
    if whole is not None:
        return whole
    out: list[float] = []
    budget = _MAX_INFLECTION_POINTS
    for k in range(len(pts) - 1):
        a0 = coeff * pts[k] + const
        a1 = coeff * pts[k + 1] + const
        local = _univariate_inflection_args(fname, min(a0, a1), max(a0, a1), budget)
        if local is None:
            continue
        out.extend(local)
        budget -= len(local)
        if budget <= 0:
            break
    return out


def _tan_branch_safe(alo: float, ahi: float) -> bool:
    """True iff ``[alo, ahi]`` contains no ``tan`` asymptote (pi/2 + k*pi).

    O(1) in the width (#1506): an unbounded interval, or one at least ``pi`` wide,
    always contains an asymptote; a narrower one can only contain the asymptotes
    next to ``alo``, which are tested exactly as before.
    """
    margin = 1e-6
    if not (math.isfinite(alo) and math.isfinite(ahi)):
        return False
    if (ahi + margin) - (alo - margin) >= math.pi:
        return False
    k0 = math.floor((alo - 0.5 * math.pi) / math.pi)
    for k in range(k0 - 1, k0 + 3):
        asymptote = 0.5 * math.pi + k * math.pi
        if alo - margin <= asymptote <= ahi + margin:
            return False
    return True


def _emit_piecewise_1d(
    ctx: "_Builder",
    w_hat: int,
    x_hat: int,
    lam: int,
    coeff: float,
    const: float,
    alo: float,
    ahi: float,
    f: Callable[[float], float],
    fp: Callable[[float], float],
    curv: Optional[str],
) -> None:
    """Append the λ-homogenized secant/tangent envelope of ``w_hat == f(coeff*x_hat +
    const)`` valid on the active interval (arg in ``[alo, ahi]``).

    ``arg_k = coeff*x_hat + const*lam`` is the per-interval argument (== the true
    arg when ``lam == 1``, 0 when ``lam == 0``). A line ``s*arg + b`` valid on the
    interval becomes ``s*arg_k + b*lam`` so it is the true line when the interval is
    active and the trivial ``0 (>=|<=) 0`` when inactive. SOUNDNESS: on a
    curvature-certified piece each tangent is a supporting line (rigorous one-sided
    bound) and the endpoint secant a chord (rigorous opposite bound); homogenizing
    by ``lam`` keeps them exact at the true point and vacuous elsewhere.
    """
    if curv is None or ahi - alo < _MIN_WIDTH:
        return
    try:
        flo, fhi = float(f(alo)), float(f(ahi))
    except (ValueError, ArithmeticError):
        return
    if not _finite(flo, fhi):
        return
    ssl = (fhi - flo) / (ahi - alo)  # secant slope (arg space)
    sint = flo - ssl * alo  # secant intercept

    def _line(slope: float, intercept: float, sign: float) -> None:
        # sign*w_hat (<=|>=) sign*(slope*arg_k + intercept*lam):
        #   arg_k = coeff*x_hat + const*lam
        #   -> row  sign*w_hat - sign*slope*coeff*x_hat - sign*(slope*const+intercept)*lam <= 0
        if not (_finite(slope, intercept)):
            return
        # Outward guard on the ``lam`` coefficient, which carries the line's
        # constant (the rhs is 0). The intercept ``flo - ssl*alo`` cancels, and on
        # an AMP piece like [-5e8, 0.02] the rounded row cut x = 0.02 out of
        # ``max x s.t. (3x)**2 >= 0.0018`` by 3e-8. Loosening by ``slack*lam`` is
        # exactly vacuous when the piece is inactive (``lam = 0``) and the usual
        # 1-d envelope slack when it is active.
        slack = envelope_1d_slack(slope, alo, ahi, flo, fhi, const, 0.0)
        ctx.add_row(
            {
                w_hat: sign,
                x_hat: -sign * slope * coeff,
                lam: -sign * (slope * const + intercept) - slack,
            },
            0.0,
        )

    mid = 0.5 * (alo + ahi)
    sec_sign = +1.0 if curv == "convex" else -1.0  # convex: w<=secant; concave: w>=secant
    _line(ssl, sint, sec_sign)
    for t0 in (alo, mid, ahi):
        try:
            g, gp = float(f(t0)), float(fp(t0))
        except (ValueError, ArithmeticError):
            continue
        if not _finite(g, gp):
            continue
        _line(gp, g - gp * t0, -sec_sign)  # tangent: opposite side of the secant


def _add_piecewise_univariate(
    ctx: "_Builder",
    w: int,
    v: int,
    coeff: float,
    const: float,
    f: Callable[[float], float],
    fp: Callable[[float], float],
    curv_fn: Callable[[float, float], Optional[str]],
    pts: list[float],
    branch_safe: Optional[Callable[[float, float], bool]] = None,
) -> None:
    """Append a sound disaggregated piecewise envelope of ``w == f(coeff*x_v +
    const)`` over the partition ``pts`` of ``x_v`` (used for both univariate
    intrinsics and integer powers ``x_v**p``). Aborts (adds nothing) if any interval
    is not soundly relaxable (e.g. a ``tan`` piece crossing an asymptote), leaving
    the atom's existing interval floor intact.
    """
    m = len(pts) - 1
    # Sound generous column box for the disaggregated ``w_hat`` copies: the atom's
    # full-box aux range (rigorous, contains every sub-interval range) plus 0 (the
    # inactive value).
    w_lo = min(0.0, float(ctx.col_lb[w]))
    w_hi = max(0.0, float(ctx.col_ub[w]))
    if not (_finite(w_lo, w_hi)):
        return
    # Pre-check: every interval's argument box must be soundly relaxable.
    specs: list[tuple[float, float, Optional[str]]] = []
    for k in range(m):
        a0 = coeff * pts[k] + const
        a1 = coeff * pts[k + 1] + const
        alo, ahi = (a0, a1) if a0 <= a1 else (a1, a0)
        if branch_safe is not None and not branch_safe(alo, ahi):
            return  # cannot relax this atom soundly over the partition
        specs.append((alo, ahi, curv_fn(alo, ahi)))

    lam: list[int] = []
    x_hat: list[int] = []
    w_hat: list[int] = []
    for k in range(m):
        p_lo, p_hi = pts[k], pts[k + 1]
        lam.append(ctx.new_aux(0.0, 1.0, integ=True))
        x_hat.append(ctx.new_aux(min(0.0, p_lo), max(0.0, p_hi)))
        w_hat.append(ctx.new_aux(w_lo, w_hi))

    def _eq(coeffs: dict[int, float], rhs: float) -> None:
        ctx.add_row(coeffs, rhs)
        ctx.add_row({j: -c for j, c in coeffs.items()}, -rhs)

    _eq({lam[k]: 1.0 for k in range(m)}, 1.0)
    _eq({v: 1.0, **{x_hat[k]: -1.0 for k in range(m)}}, 0.0)
    _eq({w: 1.0, **{w_hat[k]: -1.0 for k in range(m)}}, 0.0)
    for k in range(m):
        p_lo, p_hi = pts[k], pts[k + 1]
        ctx.add_row({x_hat[k]: 1.0, lam[k]: -p_hi}, 0.0)  # x_hat <= p_hi*lam
        ctx.add_row({x_hat[k]: -1.0, lam[k]: p_lo}, 0.0)  # x_hat >= p_lo*lam
        alo, ahi, curv = specs[k]
        _emit_piecewise_1d(ctx, w_hat[k], x_hat[k], lam[k], coeff, const, alo, ahi, f, fp, curv)


def _unrefined_atoms(ctx: "_Builder", parts: Any) -> list[tuple[tuple[int, ...], ...]]:
    """The atoms that ``parts`` leaves short of exact in the limit, each as the sets of
    original columns that would do: all of any one set (#2943).

    AMP chooses its columns from the terms of the model as the classifier reads them. This
    is the same question asked of the relaxation, which has atoms for the terms that the
    classifier can only call nonlinear, as ``(z0 - 1000) * (z1 - 1000)``.
    """

    def _free(cols: Iterable[int]) -> Optional[tuple[int, ...]]:
        """The columns to split, of a factor that is affine in the original ones."""
        cols = tuple(sorted(cols))
        if any(j >= ctx.n_orig for j in cols):
            return None
        return tuple(j for j in cols if ctx.col_ub[j] > ctx.col_lb[j])

    products = [((a,), (b,)) for a, b in ctx.bilinear_map]
    if _affine_product_partition_enabled():
        products += [(tuple(la), tuple(lb_)) for _, la, _, lb_, _ in ctx.bilinear_linform_specs]
    powers = [(s[1],) for s in (*ctx.affine_power_atom_specs, *ctx.factor_power_atom_specs)]
    powers += [(i,) for i, _ in ctx.monomial_map]
    powers += [(s[2],) for s in ctx.univariate_atom_specs if s[0] in _PIECEWISE_UNIVARIATE_FN]
    found: dict[tuple[tuple[int, ...], ...], None] = {}
    for atom in (*products, *((c,) for c in powers)):
        choices = tuple(c for c in map(_free, atom) if c is not None)
        if choices and not any(all(j in parts for j in c) for c in choices):
            found[choices] = None
    return list(found)


def _apply_partition_refinement(ctx: "_Builder", disc_state: object) -> None:
    """Add sound piecewise structure for every atom depending on a partitioned
    variable (#640 S8 AMP ``disc_state`` recovery). No-op when no partitions.
    """
    parts = getattr(disc_state, "partitions", None)
    if disc_state is not None:
        ctx.partition_unrefined_atoms = _unrefined_atoms(ctx, parts or {})
    if not parts:
        ctx.partition_refinable_atoms = None
        return

    # #1351 defect 2. Count the atoms the three refinement loops below can actually
    # act on, i.e. those attached to a partitioned variable. A pass that finds ZERO
    # emits no piecewise rows, so the relaxation is bit-identical no matter how fine
    # the partition gets -- and the AMP loop iterating on it is provably wasted work.
    # This is a structural fact, not a heuristic: it cannot cost bound quality,
    # unlike a "stopped improving" rule (measured: nvs11's bound sat flat for SEVEN
    # rounds and then gained 43.3, so any stop-after-k with k<=7 loses real bound).
    _refinable = 0
    for _a, _b in ctx.bilinear_map:
        if _a in parts or _b in parts:
            _refinable += 1
    for _spec in ctx.univariate_atom_specs:
        if _spec[2] in parts and _spec[0] in _PIECEWISE_UNIVARIATE_FN:
            _refinable += 1
    for _i, _p in ctx.monomial_map:
        if _i in parts and isinstance(_p, int) and _p >= 2:
            _refinable += 1
    for _pspec in ctx.affine_power_atom_specs:
        if _pspec[1] in parts and _pspec[4] >= 2 and _pspec[2] != 0.0:
            _refinable += 1
    # The products that no map holds: a factor is an affine form of several columns or with
    # a constant, or a lifted column. One factor's map entry is ``bilinear_map``'s, above.
    _products = []
    if _affine_product_partition_enabled():
        _bare = set(ctx.bilinear_map.values())
        for _w, _la, _ca, _lb, _cb in ctx.bilinear_linform_specs:
            _axes = [] if _w in _bare else _linform_product_axes(ctx, _la, _lb, parts)
            if _axes:
                _products.append((_w, _la, _ca, _lb, _cb, _axes))
    _refinable += len(_products)
    # The powers, which have one curvature on each side of 0 at most.
    _factor_powers = []
    if _affine_product_partition_enabled():
        _held = set(ctx.monomial_map.values())
        for _w, _v, _k, _c, _e in ctx.factor_power_atom_specs:
            if _v in parts and _w not in _held:
                _factor_powers.append((_w, _v, _k, _c, _e))
    _refinable += len(_factor_powers)
    ctx.partition_refinable_atoms = _refinable

    def _clamped(v: int, extra: Optional[list[float]] = None) -> Optional[list[float]]:
        raw = parts.get(v)
        if raw is None:
            return None
        merged = np.asarray(raw, dtype=np.float64)
        if extra:
            merged = np.concatenate([merged, np.asarray(extra, dtype=np.float64)])
        return _clamped_breakpoints(merged, float(ctx.col_lb[v]), float(ctx.col_ub[v]))

    for (a, b), w in list(ctx.bilinear_map.items()):
        a_pts = _clamped(a)
        b_pts = _clamped(b)
        if a_pts is None and b_pts is None:
            continue
        # Refine both factors (2-D grid) when both are partitioned — required to
        # certify a bilinear with two wide factor ranges. If only one is
        # partitioned, refine that one (1-D) with the other on its full box.
        if a_pts is not None:
            _add_piecewise_bilinear(ctx, a, b, w, a_pts, b_pts)
        elif b_pts is not None:
            _add_piecewise_bilinear(ctx, b, a, w, b_pts, None)

    for _product in _products:
        ctx.poll_abort("partition refinement", every=1)
        _add_piecewise_linform_product(ctx, *_product)

    for fname, w, v, coeff, const in list(ctx.univariate_atom_specs):
        if v not in parts:
            continue
        entry = _PIECEWISE_UNIVARIATE_FN.get(fname)
        if entry is None:
            continue
        f, fp, curv_fn = entry
        # Inject the function's inflection points (mapped from arg space to x space)
        # so no sub-interval straddles a curvature change; without this a partition
        # refined only near the incumbent leaves the inflection interval loose.
        # The partition is resolved first -- ``_clamped_breakpoints`` refuses a
        # non-finite box, which ``_clamped`` below would refuse anyway -- and the
        # injection is bounded by the partition, not by the box width (#1506: an
        # unbounded argument crashed ``math.ceil(-inf)`` here and a 1e9-wide one
        # hung the build in an O(width) loop). ``min_intervals=1`` so a partition
        # that only the inflections split into >= 2 pieces is still refined, as
        # before.
        base_pts = _clamped_breakpoints(
            np.asarray(parts[v], dtype=np.float64),
            float(ctx.col_lb[v]),
            float(ctx.col_ub[v]),
            min_intervals=1,
        )
        if base_pts is None:
            continue
        infl_x = [
            (a_infl - const) / coeff
            for a_infl in _partition_inflection_args(fname, coeff, const, base_pts)
        ]
        pts = _clamped(v, infl_x)
        if pts is None:
            continue
        branch_safe = _tan_branch_safe if fname == "tan" else None
        _add_piecewise_univariate(ctx, w, v, coeff, const, f, fp, curv_fn, pts, branch_safe)

    # Integer powers ``x_v**p`` (the sphere/square terms): piecewise-refine the aux
    # so a convex square's under-estimating tangents tighten as ``x_v`` is
    # partitioned — without this a wide symmetric box (e.g. ``y**2`` on ``[-s, s]``)
    # keeps its aux pinned to the tangent at 0, decoupling the square from its base.
    for (i, p), w in list(ctx.monomial_map.items()):
        if i not in parts or not isinstance(p, int) or p < 2:
            continue
        pw = p

        def _fpow(t: float, _pw: int = pw) -> float:
            return float(t**_pw)

        def _fppow(t: float, _pw: int = pw) -> float:
            return float(_pw * t ** (_pw - 1))

        # ``x**p`` is convex for even ``p`` (all x) and for odd ``p`` on ``x >= 0``;
        # concave for odd ``p`` on ``x <= 0`` — curvature has the sign of ``x`` when
        # ``p`` is odd (inflection at 0), constant convex when ``p`` is even.
        curv_pow = _curv_const("convex") if pw % 2 == 0 else _curv_by_sign(True)
        infl_x = [0.0] if (pw % 2 == 1 and ctx.col_lb[i] < 0.0 < ctx.col_ub[i]) else []
        pts = _clamped(i, infl_x)
        if pts is None:
            continue
        _add_piecewise_univariate(ctx, w, i, 1.0, 0.0, _fpow, _fppow, curv_pow, pts)

    # Integer powers of an AFFINE base, ``w == (coeff*x_v + const)**p`` (#1351).
    # Same piecewise machinery as the bare-monomial loop above; the only difference
    # is that the argument is ``coeff*x_v + const`` rather than ``x_v``, which
    # ``_add_piecewise_univariate`` already supports (it is how the univariate
    # intrinsic atoms above are refined). Breakpoints live in x-space, so the odd-p
    # inflection at ``t = 0`` is mapped back as ``x = -const/coeff``.
    for w, v, coeff, const, p in list(ctx.affine_power_atom_specs):
        if v not in parts or not isinstance(p, int) or p < 2 or coeff == 0.0:
            continue
        pw = p

        def _fpow_a(t: float, _pw: int = pw) -> float:
            return float(t**_pw)

        def _fppow_a(t: float, _pw: int = pw) -> float:
            return float(_pw * t ** (_pw - 1))

        # ``t**p`` is convex for even ``p`` (all t); for odd ``p`` its curvature has
        # the sign of ``t``, with the inflection at ``t == 0``.
        curv_a = _curv_const("convex") if pw % 2 == 0 else _curv_by_sign(True)
        infl_a: list[float] = []
        if pw % 2 == 1:
            x_infl = -const / coeff
            if float(ctx.col_lb[v]) < x_infl < float(ctx.col_ub[v]):
                infl_a.append(x_infl)
        pts = _clamped(v, infl_a)
        if pts is None:
            continue
        _add_piecewise_univariate(ctx, w, v, coeff, const, _fpow_a, _fppow_a, curv_a, pts)

    for w, v, coeff, const, e in _factor_powers:
        # The base over the box, from the interval the partition of ``x_v`` splits.
        ends = [coeff * float(b) + const for b in (ctx.col_lb[v], ctx.col_ub[v])]
        t_lo, t_hi = min(ends), max(ends)
        whole = e.is_integer()
        if e < 0.0 and t_lo <= 0.0 <= t_hi or not whole and t_lo < 0.0:
            continue  # a pole, or no value: no piece at that end has an envelope
        inflection = [-const / coeff] if t_lo < 0.0 < t_hi else None
        pts = _clamped(v, inflection)
        if pts is None:
            continue

        def _fpow_e(t: float, _e: float = e) -> float:
            return float(t**_e)

        def _curv_e(lo: float, hi: float, _e: float = e) -> Optional[str]:
            return _pow_curv(_e, lo, hi)

        slope = _pow_deriv(e)
        _add_piecewise_univariate(ctx, w, v, coeff, const, _fpow_e, slope, _curv_e, pts)


def build_uniform_relaxation(
    model: Model,
    box: Optional[tuple[np.ndarray, np.ndarray]] = None,
    *,
    rlt_quad: bool = False,
    rlt_lineq: bool = False,
    rlt_ineq: bool = False,
    skip_separable_floor: bool = False,
    skip_convex_lift: bool = False,
    disc_state: object = None,
    build_deadline: Optional[float] = None,
    abort_deadline: Optional[float] = None,
    keep_row_shape: bool = False,
    keep_tangent_shape: bool = False,
    logspace_box: "Optional[tuple[Any, Any]]" = None,
    record_lift_cols: "bool | frozenset[int]" = False,
    keep_pole_shape: bool = False,
    keep_curv_shape: bool = False,
    keep_blf_hold: bool = False,
) -> UniformRelaxation:
    """Build the uniform factorable relaxation of ``model`` over ``box``.

    Parameters
    ----------
    model : Model
    box : optional ``(flat_lb, flat_ub)`` — the B&B node box in flat variable
        order (like ``build_milp_relaxation``'s ``bound_override``). Defaults to
        the model's declared variable bounds.
    build_deadline : float, optional
        Issue #694 anytime/incremental build. When set (a ``time.perf_counter``
        absolute time), the constraint-row loop stops adding rows once the deadline
        passes and returns the relaxation built *so far*. Default ``None`` (the
        legacy monolithic build; **byte-identical** to before). A truncated build
        is still a **valid outer relaxation**: dropping constraint rows only enlarges
        the feasible region, so its LP minimum is a valid (weaker) lower bound —
        never falsified (baron-gap-plan.md §8 "weaken but never falsify"). The
        objective is fully linearized BEFORE the loop, so ``objective_bound_valid``
        (and the box/separable objective floor) are unaffected by truncation — a
        truncated finite-box relaxation therefore still carries a finite bound (the
        #694 entry experiment: finite by 8–45 % of build on every tested structure).
        The result records ``milp._build_truncated`` / ``_build_constraints_done`` /
        ``_build_constraints_total``. Gated default-off via
        ``SolverTuning.anytime_root_build``; only ``_root_relaxation_lower_bound``
        passes a non-``None`` value today.
    abort_deadline : float, optional
        A ``time.perf_counter`` absolute time past which the build raises
        :class:`RelaxationBuildAborted` instead of finishing. Unlike
        ``build_deadline`` it also bounds the OBJECTIVE walk, which on a dense
        quadratic is the whole cost (QPLIB_3709: 165,300 products, ~28 s per
        build) and which ``build_deadline`` cannot truncate without losing the
        bound. For callers that can do without the relaxation; default ``None``
        never raises and is byte-identical to before.
    rlt_quad : bool, default False
        Enable the quadratic constraint-factor RLT pass (issue #640 Bucket 2):
        multiply each degree-2 polynomial constraint by variable bound factors,
        lifting the resulting degree-3 monomials on demand, and add the valid RLT
        product rows. Sound (only tightens); the caller gates it on the
        ``rlt_level1`` build option AND ``DISCOPT_RLT_QUAD``.
    rlt_lineq : bool, default False
        Enable the linear-equality constraint-factor RLT pass: multiply each
        linear equality by each product-participating variable and add the
        resulting ``sum_i a_i X_ij + c x_j == 0`` rows (see
        :func:`_emit_linear_equality_rlt`). Sound (an identity at every feasible
        point) and box-independent, so unlike ``rlt_quad`` its rows survive the
        native spatial kernel's per-node box patching. Callers gate it on
        ``DISCOPT_RLT_LINEQ``.
    rlt_ineq : bool, default False
        Enable the linear-inequality x bound-factor RLT pass over products the
        build already lifted (see :func:`_emit_linear_inequality_rlt`). Its rows
        carry the BUILD box, so they are valid in every sub-box of it and in no
        larger one; they are listed in ``UniformRelaxation.root_box_rows``. The
        native-kernel producer is the only caller (#1944).
    keep_row_shape : bool, default False
        #2142: hold a vacuous ``0 <= 0`` row in place of every row ``add_row``
        drops (non-finite or ``>= _BIG`` payload) and every McCormick row
        ``_emit_mccormick`` skips, recording the indices in
        ``shape_placeholder_rows``. The LP is unchanged; only row indices are.
        The native-kernel producer is the only caller: it compares two builds of
        the same model at different boxes row-for-row. Default ``False`` is
        byte-identical to before.
    keep_tangent_shape : bool, default False
        #2421: also hold a vacuous row in place of every ``_emit_1d`` tangent that
        ``_tangent_row`` drops (``f``/``f'`` not finite at the tangent point) and
        of all 4 rows on a base fixed to a point (finite, zero width),
        recording the indices in ``tangent_placeholder_rows`` and
        ``shape_placeholder_rows``. The LP is unchanged. Only the native-kernel
        producer passes it, under ``DISCOPT_KERNEL_REAL_POW``.
    logspace_box : optional ``(flat_lb, flat_ub)``
        #2421: decide the log-space signomial band (``_emit_logspace_band``) on
        this box as well as on ``box``: the band is emitted only where both have
        every factor strictly positive and of finite positive width. The native
        kernel producer passes its real box to its probe build too, so the band
        is in both builds or in neither. ``None`` (default) is the legacy rule.
    record_lift_cols : bool or frozenset of int, default False
        #2421: with ``skip_convex_lift``, record in ``lift_certified_cols`` the
        columns of every node the default build would lift (``_lift_certificate``).
        A set of columns asks for the certificate of those alone, with the same answer
        for them. The LP is unchanged.

    Returns
    -------
    UniformRelaxation
        Wraps a :class:`MilpRelaxationModel` (same output contract as
        ``build_milp_relaxation`` — ``.solve(backend="simplex")`` yields a sound LP
        lower bound via discopt's in-house Rust simplex) plus per-node coverage.
    """
    if box is None:
        flat_lb, flat_ub = flat_variable_bounds(model)
    else:
        flat_lb = np.asarray(box[0], dtype=np.float64)
        flat_ub = np.asarray(box[1], dtype=np.float64)

    # NOTE (roadmap P3): general branch-and-reduce / box tightening (FBBT/OBBT) is
    # owned by the separate branch-and-reduce workstream and arrives HERE via the
    # ``box`` (node-box) interface — a tighter box automatically yields uniformly
    # tighter envelopes below (McCormick/secant/tangent are monotone in the box).
    # The one tightening this layer DOES perform is EXACT variable fixing from
    # single-variable equality constraints (issue #640 Bucket 1): ``a*x_i == b``
    # forces ``x_i = b/a``, so relaxing over the collapsed box [b/a, b/a] is exact
    # for that variable — a sound win (the envelope of e.g. ``tan(x)`` on the fixed
    # point is the exact value) that cannot remove a feasible point, since the
    # equality is already a hard constraint of the model.
    flat_lb, flat_ub = _fix_single_var_equalities(model, flat_lb, flat_ub)

    # Box-independent analysis, computed once per model and pinned on it (issue #632
    # EP1): the canonical DAG (which pins CNodes -> stable id() keys), reconstructed
    # expressions, DCP verdicts, compiled value/grad fns, and curvature certificates.
    analysis = _get_analysis_cache(model, abort_deadline=abort_deadline)
    dag: CanonicalDAG = analysis.dag
    ctx = _Builder(
        model,
        flat_lb,
        flat_ub,
        analysis,
        skip_convex_lift=skip_convex_lift,
        abort_deadline=abort_deadline,
        keep_row_shape=keep_row_shape,
        keep_tangent_shape=keep_tangent_shape,
        logspace_box=logspace_box,
        record_lift_cols=record_lift_cols,
        keep_pole_shape=keep_pole_shape,
        keep_curv_shape=keep_curv_shape,
        keep_blf_hold=keep_blf_hold,
    )

    # Objective -> c, obj_offset (minimize convention; maximize is negated so the
    # reported LP bound is a valid lower bound on the minimize-equivalent, matching
    # build_milp_relaxation).
    sign = 1.0
    obj_lin = LinForm()
    if dag.objective is not None:
        obj_lin = ctx.rep(dag.objective)
        if model._objective is not None and model._objective.sense == ObjectiveSense.MAXIMIZE:
            sign = -1.0
            obj_lin = obj_lin.scaled(-1.0)

    # Constraints (normalized ``body sense 0``) -> rows.
    #
    # Issue #694 anytime build: when ``build_deadline`` is set, stop repping
    # constraints once the deadline passes and keep the rows built so far. The
    # objective (above) is already fully linearized, so a prefix of the constraint
    # rows is a valid weaker outer relaxation (dropping rows only enlarges the
    # feasible set -> the LP min stays a valid lower bound). The deadline is polled
    # BETWEEN whole constraints (never mid-``rep``), so no partial/invalid row is
    # ever emitted. Default ``None`` -> the whole loop runs, byte-identical.
    #
    # One row per SCALAR row, not per ``Constraint`` object (#981): an
    # array-valued body stands for several scalar equations and
    # ``dag.constraints`` now carries them expanded, with ``constraint_index``
    # naming the owning ``Constraint`` for the sense/rhs. Emitting one row per
    # ``Constraint`` here used to hand ``rep`` an array-valued node, whose
    # interval enclosure is an array — the build raised and the model lost its
    # relaxation entirely.
    n_constraints = len(dag.constraints)
    constraints_done = 0
    build_truncated = False
    for src, cnode in zip(dag.constraint_index, dag.constraints):
        con = model._constraints[src]
        if build_deadline is not None and time.perf_counter() >= build_deadline:
            build_truncated = True
            break
        lc = ctx.rep(cnode)
        sense = con.sense
        rhs_shift = float(con.rhs)
        if sense == "<=":  # body <= rhs
            ctx.add_row(lc.coeffs, rhs_shift - lc.const)
        elif sense == ">=":  # body >= rhs  -> -body <= -rhs
            ctx.add_row(lc.scaled(-1.0).coeffs, -(rhs_shift) + lc.const)
        elif sense == "==":  # body == rhs (both directions)
            ctx.add_row(lc.coeffs, rhs_shift - lc.const)
            ctx.add_row(lc.scaled(-1.0).coeffs, -(rhs_shift) + lc.const)
        constraints_done += 1

    # #1979: the affine domain rows of the model's functions (``log(t)`` needs
    # ``t >= 0``, ...): ``terms . x + const >= lo`` -> ``-terms . x <= const - lo``.
    # Implied by where the model is defined, so valid at every point it can take.
    if not build_truncated and function_domains_enabled():
        for _dterms, _dconst, _dlo in affine_domain_rows(model):
            ctx.add_row({j: -a for j, a in _dterms.items()}, _dconst - _dlo)

    # Quadratic constraint-factor RLT (issue #640 Bucket 2, gated). Runs AFTER the
    # base build so every product column the base decomposition registered is
    # available to seed the on-demand degree-3 lifting. Skipped on a truncated
    # anytime build (#694): it only *adds* rows (tightening), so skipping it when
    # the build deadline is already spent is sound (weaker, never falsified) and
    # keeps the truncation honoring the deadline.
    # The RLT passes add rows outside ``rep``, so the abort poll there cannot see
    # them; check once before they start.
    if abort_deadline is not None and time.perf_counter() >= abort_deadline:
        raise RelaxationBuildAborted("relaxation build passed its abort deadline before RLT")
    if rlt_quad and not build_truncated:
        _emit_quadratic_rlt(ctx, model, flat_lb, flat_ub)
    # Linear-equality constraint-factor RLT, gated the same way and for the same
    # reasons (adds rows only, so skipping a truncated build stays sound).
    if rlt_lineq and not build_truncated:
        _emit_linear_equality_rlt(ctx, model)
        if _rlt_lineq_forms_enabled():
            _emit_linear_equality_form_rlt(ctx, model)
    # Linear-inequality x bound-factor RLT over existing products (#1944). Adds rows
    # only, so skipping it on a truncated build stays sound for the same reason.
    if rlt_ineq and not build_truncated:
        _emit_linear_inequality_rlt(ctx, model)

    obj_offset = obj_lin.const

    # ── Plain box-interval objective floor + validity (soundness guard) ──
    # The LP optimum is a valid lower bound ONLY if the relaxed objective is
    # actually bounded below over the box. When a nonlinear atom cannot be
    # enveloped (unbounded box: McCormick rows dropped for infinite endpoints,
    # transcendental over an infinite argument, …) its aux column is a free
    # interval-floor column; if such a column carries objective cost and is
    # otherwise unconstrained, the LP is unbounded below — yet the warm-started
    # Rust simplex can mis-report a finite "optimal" (issue #15). Reporting that as
    # a bound would be a FALSE certificate. We compute a SOUND box-interval lower
    # bound on the (minimize-equivalent) objective from the column bounds; a cost
    # column that is unbounded on its cost-relevant side and appears in NO row makes
    # that lower bound -inf, and we refuse the objective bound (the solver falls
    # back to its rigorous alphaBB/interval bound) rather than trust a
    # possibly-fabricated LP value. Mirrors the federation's
    # ``objective_bound_valid=False`` on an un-relaxable / under-constrained
    # objective. NOTE: the LP feasible region ⊆ the column box, so the LP optimum is
    # always ≥ ``obj_box_lb`` — this is why the separable floor below only helps
    # (and is only added) when it STRICTLY exceeds ``obj_box_lb``.
    _row_cols: set[int] = set(np.unique(ctx.rows.triplets()[1]).tolist())
    obj_bound_valid = True
    # Which test refused the bound (None when valid): ``free_cost`` (an unbounded
    # cost column in no row), ``inf_floor`` (the box floor is -inf) or
    # ``garbage_floor`` (#248: finite and sound, but below
    # ``-_OBJ_BOX_FLOOR_GARBAGE_CAP``). The native kernel producer reads it: a wide
    # finite floor is no reason to decline a route that regenerates rows per node.
    obj_bound_refusal: Optional[str] = None
    obj_box_lb = obj_offset
    obj_box_size = abs(obj_offset)
    for j, coef in obj_lin.coeffs.items():
        edge = ctx.col_lb[j] if coef > 0 else ctx.col_ub[j]
        contrib = coef * edge
        if not math.isfinite(contrib):
            if j not in _row_cols:
                obj_bound_valid = False
                obj_bound_refusal = "free_cost"
            obj_box_lb = -math.inf
        else:
            obj_box_lb += contrib
            obj_box_size += abs(contrib)
    if not math.isfinite(obj_box_lb):
        obj_bound_valid = False
        obj_bound_refusal = obj_bound_refusal or "inf_floor"
    # #248: when the objective's box-interval floor is garbage-wide, the LP
    # objective bound is untrustworthy and must be refused so the solver falls
    # back to the rigorous alphaBB/interval bound. This is the factorable-reform
    # signature: a monomial-lift auxiliary (e.g. nvs16's x1**6 over [0, 6.4e13])
    # carries a wide box AND a negative objective coefficient, so the loose
    # McCormick rows let the LP drive it to that box edge and sink the objective
    # to a garbage-but-sound bound (~-5e11 vs true 0.703) that anchors the tree
    # and never certifies. The aux is IN the rows (not omitted), so the freed-
    # column check above doesn't catch it — the box-floor magnitude does.
    # Refusing only ever tightens (falls back to a rigorous bound), never loosens
    # below truth, so a rare false refusal costs nodes, not soundness.
    elif obj_box_lb < -_OBJ_BOX_FLOOR_GARBAGE_CAP:
        obj_bound_valid = False
        obj_bound_refusal = "garbage_floor"

    # ── Separable objective lower bound (issue #640 Bucket 1 — federation-parity) ──
    # ``sep_lb`` is a sound constant lower bound on the MINIMIZE-EQUIVALENT
    # objective, derived by separable term analysis (integer-domain enumeration for
    # cos(integer-affine), x*exp(x) >= -1/e, monotone-polynomial vertex min,
    # reciprocal / even-power enclosures). It rescues shapes the static per-atom
    # envelope leaves loose or unbounded on a wide box: an unbounded
    # x*exp(x)+cos(y)+z^3-z^2 objective, or an integer-affine cos whose continuous
    # envelope is the [-1,1] range. We add it as the single cut ``obj_lin >= sep_lb``
    # ONLY when it strictly improves ``obj_box_lb`` (i.e. it would change the LP
    # bound) — a redundant cut on a linear / already-tight objective is skipped so
    # bound-neutral relaxation consumers (e.g. the incremental-McCormick row-exact
    # validator) are untouched. SOUNDNESS: every feasible ORIGINAL point x maps to a
    # lifted point with obj_lin = objective(x) >= sep_lb, so the cut removes NO image
    # of a feasible point — only relaxation-only points where the loose envelope dips
    # below the true objective floor. The LP optimum after the cut is therefore still
    # a valid lower bound (>= before, <= true optimum), and — being a genuine LP row
    # rather than a free-column simplex quirk — it makes the objective certifiably
    # bounded, so ``obj_bound_valid`` becomes True.
    if (
        not skip_separable_floor
        and dag.objective is not None
        and model._objective is not None
        and obj_lin.coeffs
    ):
        obj_expr = model._objective.expression
        min_equiv_expr = (
            UnaryOp("neg", obj_expr)
            if model._objective.sense == ObjectiveSense.MAXIMIZE
            else obj_expr
        )
        sep_lb = _expression_lower_bound_for_lift(min_equiv_expr, model, flat_lb, flat_ub)
        if sep_lb is not None and math.isfinite(sep_lb) and sep_lb > obj_box_lb + 1e-9:
            # obj_lin >= sep_lb  <=>  -(obj_lin variable part) <= obj_lin.const - sep_lb
            ctx.add_row(obj_lin.scaled(-1.0).coeffs, obj_lin.const - sep_lb)
            obj_bound_valid = True
            obj_bound_refusal = None

    # Piecewise-McCormick partition refinement (#640 S8 — AMP `disc_state`
    # recovery). When the caller (the AMP adaptive-multivariate-partitioning loop)
    # supplies partition breakpoints, add sound piecewise structure that tightens
    # every atom depending on a partitioned variable. No-op when ``disc_state`` is
    # empty (every non-AMP caller and the root), so the base build is unchanged.
    _apply_partition_refinement(ctx, disc_state)

    # Assemble the LP.
    n_cols = len(ctx.col_lb)
    c = np.zeros(n_cols, dtype=np.float64)
    for j, coef in obj_lin.coeffs.items():
        c[j] += coef

    if ctx.rows:
        import scipy.sparse as sp

        # Taken here, not above: the separable floor may have added its cut since.
        _row_idx, _col_idx, _row_data, b = ctx.rows.triplets()
        A_ub = sp.csr_matrix(
            (_row_data, (_row_idx, _col_idx)), shape=(len(ctx.rows), n_cols), dtype=np.float64
        )
    else:
        A_ub = None
        b = None

    bounds = list(zip(ctx.col_lb, ctx.col_ub))

    # Pure LP relaxation (integrality relaxed at the root) — a sound lower bound,
    # matching the federation's root-node LP convention.
    milp = MilpRelaxationModel(
        c=c,
        A_ub=A_ub,
        b_ub=b,
        bounds=bounds,
        obj_offset=obj_offset,
        integrality=None,
        objective_bound_valid=obj_bound_valid,
    )
    # Rigorous box-interval objective floor (issue #640 Bucket 2, nvs22). A valid
    # global lower bound on the (minimize-equivalent) objective, computed from the
    # cost-column bounds alone — independent of the constraint rows and of the
    # node-solve conditioning clamp (the cost columns are never near-inf, so this
    # stays finite even when a free non-cost column drives the clamped LP to a
    # spurious "unbounded"). The node solver falls back to it to report a sound
    # bound instead of declining. ``None`` when no finite floor exists.
    # Outward by twice the most that rounding can move a sum of these products. Only here: the
    # tests above decide which rows the LP has, and they are no bounds.
    _floor_rounding = (len(obj_lin.coeffs) + 1) * 2.0**-52 * obj_box_size
    milp._objective_floor = obj_box_lb - _floor_rounding if math.isfinite(obj_box_lb) else None
    milp._objective_bound_refusal = obj_bound_refusal
    # Issue #694 anytime-build provenance (informational; the LP is sound either
    # way). ``_build_truncated`` is True when the constraint loop stopped early on
    # the ``build_deadline``; the two counters record coverage for diagnostics/tests.
    # #1351 defect 2: hand the AMP loop the structural fact it needs to stop.
    milp._partition_refinable_atoms = ctx.partition_refinable_atoms
    milp._partition_unrefined_atoms = ctx.partition_unrefined_atoms
    milp._build_truncated = build_truncated
    milp._build_constraints_done = constraints_done
    milp._build_constraints_total = n_constraints
    return UniformRelaxation(
        model=milp,
        n_orig=ctx.n_orig,
        n_aux=n_cols - ctx.n_orig,
        obj_sense_sign=sign,
        obj_offset=obj_offset,
        coverage=dict(ctx.coverage),
        bilinear_map=dict(ctx.bilinear_map),
        monomial_map=dict(ctx.monomial_map),
        trilinear_map=dict(ctx.trilinear_map),
        multilinear_map=dict(ctx.multilinear_map),
        univariate_square_map=dict(ctx.univariate_square_map),
        composite_multivar_specs=list(ctx.composite_multivar_specs),
        singular_tangent_specs=list(ctx.singular_tangent_specs),
        affine_square_map=dict(ctx.affine_square_map),
        ratio_map=dict(ctx.ratio_map),
        finite_domain_trig_square_tables=list(ctx.finite_domain_trig_square_tables),
        integrality=list(ctx.integrality),
        univariate_atom_specs=list(ctx.univariate_atom_specs),
        affine_pow_kernel_specs=list(ctx.affine_pow_kernel_specs),
        abs_kernel_specs=list(ctx.abs_kernel_specs),
        affine_real_pow_kernel_specs=list(ctx.affine_real_pow_kernel_specs),
        linform_uni_kernel_specs=list(ctx.linform_uni_kernel_specs),
        blf_held_rows=dict(ctx.blf_held_rows),
        blf_emit_rows=dict(ctx.blf_emit_rows),
        square_emit_rows=dict(ctx.square_emit_rows),
        atom_emit_rows=dict(ctx.atom_emit_rows),
        lift_certified_cols=frozenset(ctx.lift_certified_cols),
        norm_specs=dict(ctx.norm_specs),
        linform_square_specs=list(ctx.linform_square_specs),
        bilinear_linform_specs=list(ctx.bilinear_linform_specs),
        nonenvelope_rows=list(ctx.nonenvelope_rows),
        root_box_rows=list(ctx.root_box_rows),
        shape_placeholder_rows=list(ctx.shape_placeholder_rows),
        tangent_placeholder_rows=list(ctx.tangent_placeholder_rows),
        fixed_base_slots=dict(ctx.fixed_base_slots),
        fixed_base_cols=dict(ctx.fixed_base_cols),
    )


def relaxation_report(
    model: Model,
    box: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> dict:
    """Per-atom coverage census for a model (blueprint §3.6 metric 1).

    Returns ``{"fallbacks": int, "n_atoms": int, "by_kind": {kind: {"total","tight",
    "loose"}}, "tight": int, "loose": int}``. ``fallbacks`` is the number of atoms
    left with NO sound envelope — **0 by construction** (every atom carries at
    least the sound interval floor). ``loose`` atoms are sound but not yet at their
    exact envelope (deferred tightening; tracked in #640).
    """
    rel = build_uniform_relaxation(model, box)
    by_kind: dict[str, dict[str, int]] = {}
    tight = loose = 0
    for _kind, is_tight in rel.coverage.values():
        d = by_kind.setdefault(_kind, {"total": 0, "tight": 0, "loose": 0})
        d["total"] += 1
        if is_tight:
            d["tight"] += 1
            tight += 1
        else:
            d["loose"] += 1
            loose += 1
    return {
        "fallbacks": 0,
        "n_atoms": len(rel.coverage),
        "by_kind": by_kind,
        "tight": tight,
        "loose": loose,
        "n_aux": rel.n_aux,
    }
