"""Convexity of the Lagrangian at a point's own multipliers.

A nonconvex model can still have a KKT point that proves its own global optimality.
For ``min f(x)`` over ``cl <= c(x) <= cu`` and a box, and any multipliers ``lam`` that
use only finite sides (``lam_i > 0`` on ``cu_i``, ``lam_i < 0`` on ``cl_i``), weak
duality gives, for every feasible ``y``,

    f(y)  >=  L(y) = f(y) + sum_i lam_i (c_i(y) - b_i).

Nothing there needs ``f`` or ``c`` to be convex. If ``L`` is convex on the box, its
tangent at any point underestimates it, so the minimum of that tangent over the box is a
global lower bound. When the bound meets ``f`` at a feasible point, the point is optimal.
This module supplies the convexity proof for ``L``, in two parts that share one ``L``:

*Row by row* (:func:`convex_sides`). ``lam_i c_i`` is convex when ``c_i`` is affine, when
``c_i`` is convex and ``lam_i >= 0``, or when ``c_i`` is concave and ``lam_i <= 0``. An
equality ``c_i(x) = b_i`` with ``c_i`` convex describes a nonconvex set, yet it is
harmless when its multiplier is positive. Seen from the primal side, this drops the side
of each row that is not convex and drops a row of unknown curvature altogether, which
leaves a convex relaxation; a multiplier on a dropped side is set to zero.
:mod:`~discopt._relax.objective_epigraph` is the special case of one equality that
defines the objective.

*Quadratics together* (:func:`fold_charge`). The quadratic rows and a quadratic objective
contribute one constant matrix ``M(lam) = Q_f + sum_i lam_i Q_i``, which can be positive
semidefinite when no term is. At a tight solution it is usually singular, so floating
point can only show ``M >= -delta I``. The shortfall is charged against the bound:
``(y - s)' M (y - s) >= -delta |y - s|^2 >= -delta sum_j w_j^2`` for box widths ``w``.

Soundness rests on the curvature proofs, the sign rule and the eigenvalue bound, never on
the local solver: any ``lam`` gives a valid bound, and a poor one gives a loose bound.

Provenance
----------
The idea of certifying a nonconvex model this way, one row at a time and at the
multipliers of a known solution, comes from Jiawei Zhang's "Agentic Global Optimization:
Global Optimality Certificates and Improved Bounds for Nonconvex Instances of MINLPLib",
https://github.com/jiazhangstern/minlplib-open-instances, 2026 :cite:`Zhang2026Agentic`:
``programs/kktcert.py`` and the report's section "Implied convexity and duality". Its code
is MIT licensed; none of it is copied or translated here. The joint quadratic test with its
charge and the outward-rounded bound are discopt's.

The mathematics is older:

* Sufficiency of the KKT conditions when each equality has the curvature its multiplier's
  sign asks for: Bazaraa, Sherali and Shetty :cite:`Bazaraa2006`, chapter 4. Outer
  approximation relaxes nonlinear equalities by the same signs: Kocis and Grossmann
  :cite:`Kocis1987`.
* Lagrangian bounds for nonconvex programs: Falk :cite:`Falk1969`.
* A positive semidefinite Lagrangian Hessian as a global optimality condition for
  quadratic problems: Moré :cite:`More1993` for one constraint, Jeyakumar, Rubinov and Wu
  :cite:`Jeyakumar2007` for several.
* The same condition for optimal power flow: Lavaei and Low :cite:`Lavaei2012`, and
  Molzahn, Lesieutre and DeMarco :cite:`Molzahn2014`, who test it at the point a local
  solver returns, which is how :func:`fold_charge` is used.
* The shift ``delta`` is the curvature shortfall of alphaBB, Adjiman et al.
  :cite:`Adjiman1998a`; its proof is :func:`~.eigenvalue.rigorous_psd_shift`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import numpy as np

from discopt.modeling.core import Constraint, Expression, Model, ObjectiveSense

from .eigenvalue import rigorous_psd_shift
from .lattice import Curvature

#: Largest coupled block whose semidefiniteness is proved, by a dense Cholesky.
FOLD_MAX_BLOCK = 1500
#: Widest quadratic row read into a dense block.
FOLD_MAX_SUPPORT = 1500
#: ``rigorous_psd_shift`` works in floating point; a width past this overflows it.
_FOLD_MAX_WIDTH = 1e12

_U = 0.5 * float(np.finfo(np.float64).eps)

# Flat-row curvature codes.
AFFINE, CONVEX, CONCAVE, UNKNOWN = 0, 1, -1, 2

_CODE = {
    Curvature.AFFINE: AFFINE,
    Curvature.CONVEX: CONVEX,
    Curvature.CONCAVE: CONCAVE,
    Curvature.UNKNOWN: UNKNOWN,
}


class QuadraticPart(NamedTuple):
    """The degree-two part ``x[idx]' Q x[idx]`` of one expression, ``Q`` symmetric."""

    idx: np.ndarray
    Q: np.ndarray


@dataclass(frozen=True)
class LagrangianStructure:
    """What is proved about the objective (minimized) and each flat row of a model."""

    #: Curvature code of the minimized objective.
    objective: int
    #: Curvature code of every flat row.
    rows: np.ndarray
    #: The quadratic part of the minimized objective, when it is quadratic.
    objective_quad: Optional[QuadraticPart] = None
    #: The quadratic part of every flat row that is quadratic and not affine.
    row_quads: dict[int, QuadraticPart] = field(default_factory=dict)

    @property
    def can_fold(self) -> bool:
        """Whether :func:`fold_charge` can cover what the row-wise test leaves out."""
        return (self.objective != UNKNOWN or self.objective_quad is not None) and bool(
            self.row_quads
        )

    @property
    def folded(self) -> np.ndarray:
        """Mask of the flat rows :func:`fold_charge` covers."""
        mask = np.zeros(self.rows.size, dtype=bool)
        mask[list(self.row_quads)] = True
        return mask


def _curvature(expr: Expression, model: Model, cache: dict) -> int:
    from discopt._relax.tangent_rounding import is_affine_expression

    from .certificate import certify_convex
    from .rules import classify_expr

    if is_affine_expression(expr):
        return AFFINE
    curv = classify_expr(expr, model, cache)
    if curv == Curvature.UNKNOWN:
        curv = certify_convex(expr, model) or Curvature.UNKNOWN
    return _CODE[curv]


def _quadratic_part(expr: Expression, model: Model, scale: float) -> Optional[QuadraticPart]:
    from discopt._relax.quadratic_form import extract_quadratic_support, polynomial_degree_bound

    degree = polynomial_degree_bound(expr)
    if degree is None or degree > 2:
        return None
    got = extract_quadratic_support(expr, model, max_support=FOLD_MAX_SUPPORT)
    if got is None:
        return None
    support, Q, _c, _d = got  # noqa: N806
    return QuadraticPart(np.asarray(support, dtype=np.int64), scale * Q)


def analyze(
    model: Model, row_sizes: list[int], *, deadline: Optional[float] = None
) -> Optional[LagrangianStructure]:
    """The curvature of every part of ``model``, or ``None`` when neither test can work.

    ``row_sizes`` is the flat size of each constraint, in the evaluator's row order.
    Declines without solving anything when

    * the objective is neither convex nor quadratic;
    * an equality is neither of known curvature nor quadratic, since it is active at
      every feasible point and its multiplier is zero only by accident;
    * a product ``x_i x_j`` of a quadratic equality of unknown curvature has no square of
      ``x_i`` or no square of ``x_j`` anywhere in the quadratics. A semidefinite matrix
      with a zero on its diagonal is zero in that row and column. This is what rules out
      pooling models;
    * no row needs its curvature relaxed, so the model is convex and has its own route; or
    * ``deadline`` (a ``time.perf_counter()`` instant) passes.

    The rules on equalities and products only save time. Without them the row would get a
    zero multiplier and the bound would still be valid, only too loose to be worth a solve.

    The curvature proofs may use the model's linear rows and an implied box; the region
    they hold on is left on the model for ``termwise.certificate_region``, as a
    model-level classification leaves it.
    """
    from .rules import (
        _DEADLINE_KEY,
        _LINEAR_CONTEXT_KEY,
        _VISIT_COUNT_KEY,
        ConvexityBudgetExceeded,
        _recursion_headroom_need,
        _run_with_deep_recursion,
        build_linear_context,
    )
    from .termwise import clear_proof_use

    if model._objective is None or not model._constraints:
        return None
    if not all(isinstance(c, Constraint) for c in model._constraints):
        return None
    if len(row_sizes) != len(model._constraints):
        raise ValueError(f"{len(row_sizes)} row sizes for {len(model._constraints)} constraints")

    def walk() -> Optional[LagrangianStructure]:
        clear_proof_use(model)
        cache: dict = {}
        ctx = build_linear_context(model, deadline=deadline)
        if ctx is not None:
            cache[_LINEAR_CONTEXT_KEY] = ctx
        if deadline is not None:
            cache[_DEADLINE_KEY] = deadline
            cache[_VISIT_COUNT_KEY] = [0]
        assert model._objective is not None
        minimize = model._objective.sense == ObjectiveSense.MINIMIZE
        sign = 1.0 if minimize else -1.0
        obj = _curvature(model._objective.expression, model, cache)
        if not minimize and obj in (CONVEX, CONCAVE):
            obj = -obj
        if obj == CONCAVE:
            obj = UNKNOWN  # a concave objective is no help; only its quadratic part is
        obj_quad = None
        if obj != AFFINE:
            obj_quad = _quadratic_part(model._objective.expression, model, sign)
        if obj == UNKNOWN and obj_quad is None:
            return None

        codes = np.zeros(int(sum(row_sizes)), dtype=np.int8)
        quads: dict[int, QuadraticPart] = {}
        relaxed = obj == UNKNOWN
        row = 0
        for c, size in zip(model._constraints, row_sizes):
            if deadline is not None and time.perf_counter() > deadline:
                return None
            code = _curvature(c.body, model, cache)
            codes[row : row + size] = code
            if code != AFFINE:
                part = _quadratic_part(c.body, model, 1.0) if size == 1 else None
                if part is not None:
                    quads[row] = part
                elif code == UNKNOWN and c.sense == "==":
                    return None
                relaxed |= not (
                    (code == CONVEX and c.sense == "<=") or (code == CONCAVE and c.sense == ">=")
                )
            row += size
        if not relaxed:
            return None
        structure = LagrangianStructure(obj, codes, obj_quad, quads)
        equalities = [
            r
            for r, c in zip(np.cumsum([0, *row_sizes[:-1]]), model._constraints)
            if c.sense == "==" and codes[r] == UNKNOWN
        ]
        return structure if _squares_cover_products(structure, equalities) else None

    try:
        return _run_with_deep_recursion(walk, depth_need=_recursion_headroom_need(model))
    except ConvexityBudgetExceeded:
        return None


def nonconvex_quadratic(model: Model, *, deadline: Optional[float] = None) -> bool:
    """Whether :func:`analyze_quadratic` may have a structure for ``model``.

    ``False`` only where it returns ``None``. It needs no row sizes, so a linear or a convex
    quadratic model is turned away before anything is compiled for it.
    """
    from discopt._relax.quadratic_form import polynomial_degree_bound
    from discopt._relax.tangent_rounding import is_affine_expression

    from .rules import _recursion_headroom_need, _run_with_deep_recursion

    if model._objective is None or not all(isinstance(c, Constraint) for c in model._constraints):
        return False
    # A minimized objective is a ``<=`` row for this purpose, a maximized one a ``>=`` row.
    sense = "<=" if model._objective.sense == ObjectiveSense.MINIMIZE else ">="
    parts = [(model._objective.expression, sense)]
    parts += [(c.body, c.sense) for c in model._constraints]

    def walk() -> bool:
        quadratic = []
        for body, sense in parts:
            degree = polynomial_degree_bound(body)
            if degree is None or degree > 2:
                return False
            if degree == 2 and not is_affine_expression(body):
                quadratic.append((body, sense))
        if any(sense == "==" for _, sense in quadratic):
            return True
        for body, sense in quadratic:
            if deadline is not None and time.perf_counter() > deadline:
                return False
            part = _quadratic_part(body, model, 1.0 if sense == "<=" else -1.0)
            if part is None:
                return False
            if not _looks_psd(part.Q):
                return True
        return False

    return bool(_run_with_deep_recursion(walk, depth_need=_recursion_headroom_need(model)))


def analyze_quadratic(
    model: Model, row_sizes: list[int], *, deadline: Optional[float] = None
) -> Optional[LagrangianStructure]:
    """The structure of a nonconvex ``model`` that is at most quadratic throughout, or ``None``.

    ``row_sizes`` as in :func:`analyze`. No curvature is proved: every row that is not affine
    is left to :func:`fold_charge`, which covers all of them here. ``None`` also when a
    product in an equality joins a variable that is squared nowhere, or at ``deadline`` (a
    ``time.perf_counter()`` instant).
    """
    from discopt._relax.tangent_rounding import is_affine_expression

    from .rules import _recursion_headroom_need, _run_with_deep_recursion

    if model._objective is None or not all(isinstance(c, Constraint) for c in model._constraints):
        return None
    if len(row_sizes) != len(model._constraints):
        raise ValueError(f"{len(row_sizes)} row sizes for {len(model._constraints)} constraints")

    def walk() -> Optional[LagrangianStructure]:
        assert model._objective is not None
        sign = 1.0 if model._objective.sense == ObjectiveSense.MINIMIZE else -1.0
        objective, nonconvex = None, False
        if not is_affine_expression(model._objective.expression):
            objective = _quadratic_part(model._objective.expression, model, sign)
            if objective is None:
                return None
            nonconvex = not _looks_psd(objective.Q)
        quads: dict[int, QuadraticPart] = {}
        equalities = []
        row = 0
        for c, size in zip(model._constraints, row_sizes):
            if deadline is not None and time.perf_counter() > deadline:
                return None
            if not is_affine_expression(c.body):
                part = _quadratic_part(c.body, model, 1.0) if size == 1 else None
                if part is None:
                    return None
                quads[row] = part
                if c.sense == "==":
                    equalities.append(row)
                    nonconvex = True
                nonconvex = nonconvex or not _looks_psd(part.Q if c.sense == "<=" else -part.Q)
            row += size
        if not nonconvex:
            return None
        codes = np.zeros(row, dtype=np.int8)
        codes[list(quads)] = UNKNOWN
        structure = LagrangianStructure(
            AFFINE if objective is None else UNKNOWN, codes, objective, quads
        )
        return structure if _squares_cover_products(structure, equalities) else None

    return _run_with_deep_recursion(walk, depth_need=_recursion_headroom_need(model))


def _looks_psd(Q: np.ndarray) -> bool:  # noqa: N803
    """Whether ``Q`` is positive semidefinite to rounding. Steers a route, proves nothing."""
    return bool(np.linalg.eigvalsh(Q)[0] >= -1e-9 * float(np.max(np.abs(Q), initial=0.0)))


def _squares_cover_products(structure: LagrangianStructure, rows: list[int]) -> bool:
    """Whether every product in ``rows`` joins two variables that are squared somewhere."""
    parts = list(structure.row_quads.values())
    if structure.objective_quad is not None:
        parts.append(structure.objective_quad)
    squared: set[int] = set()
    for p in parts:
        squared.update(p.idx[np.diag(p.Q) != 0.0].tolist())
    for r in rows:
        p = structure.row_quads[int(r)]
        off = p.Q != 0.0
        np.fill_diagonal(off, False)
        if any(j not in squared for j in p.idx[np.any(off, axis=0)].tolist()):
            return False
    return True


def convex_sides(
    structure: LagrangianStructure, cl: np.ndarray, cu: np.ndarray, *, fold: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """``(cl, cu)`` with every side that is not convex made infinite.

    With ``fold``, the quadratic rows keep both sides: their curvature is
    :func:`fold_charge`'s to prove, whatever the sign of their multipliers.
    """
    codes = structure.rows
    if codes.shape != np.shape(cl) or codes.shape != np.shape(cu):
        raise ValueError(f"{codes.shape} row codes for bounds {np.shape(cl)}/{np.shape(cu)}")
    keep = structure.folded if fold else np.zeros(codes.size, dtype=bool)
    lo_ok = keep | (codes == AFFINE) | (codes == CONCAVE)
    hi_ok = keep | (codes == AFFINE) | (codes == CONVEX)
    return np.where(lo_ok, cl, -np.inf), np.where(hi_ok, cu, np.inf)


def fold_charge(
    structure: LagrangianStructure,
    lam: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    limit: float = np.inf,
) -> Optional[float]:
    """An upper bound on how far a tangent of the folded quadratic rises above it.

    The folded part of ``L`` is ``q(y) = y' M y + (affine)`` with ``M = Q_f + sum_i lam_i
    Q_i`` over the folded rows. For ``s`` and ``y`` in the box, ``q(y)`` is its tangent at
    ``s`` plus ``(y - s)' M (y - s)``, so the tangent of ``L`` less this charge is a valid
    underestimator. ``None`` when the charge is above ``limit``, the most the caller can
    use (one failed Cholesky factorization shows it), or a block is too large.

    ``M`` is split into the connected blocks of its pattern. A block of one entry needs
    only its sign. A larger one is scaled by the box widths ``w``: with ``D = diag(w)``
    and ``z = D^-1 (y - s)`` in ``[-1, 1]``, a proved ``lambda_min(D M D) >= -delta`` costs
    ``delta`` per variable. The scaling makes the charge independent of the units of the
    variables. When a width is not finite the block must instead be proved positive
    definite, and then costs nothing.

    ``M`` is computed in floating point from ``K`` terms, so its entries are off by at
    most ``gamma_{K+8}`` times the sum of the terms' magnitudes. The eight covers the
    products and sums that formed each ``Q_i``. That error is added to ``delta``.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n = lo.size
    parts: list[tuple[float, QuadraticPart]] = []
    if structure.objective_quad is not None:
        parts.append((1.0, structure.objective_quad))
    parts += [(float(lam[r]), p) for r, p in structure.row_quads.items() if lam[r] != 0.0]
    if not parts:
        return 0.0
    ri, ci, vv = [], [], []
    for weight, p in parts:
        i, j = np.nonzero(p.Q)
        ri.append(p.idx[i])
        ci.append(p.idx[j])
        vv.append(weight * p.Q[i, j])
    r, c, v = np.concatenate(ri), np.concatenate(ci), np.concatenate(vv)
    if not np.all(np.isfinite(v)):
        return None
    M = sp.csr_matrix((v, (r, c)), shape=(n, n))  # noqa: N806
    A = sp.csr_matrix((np.abs(v), (r, c)), shape=(n, n))  # noqa: N806
    gamma = 2.0 * (len(parts) + 8) * _U  # twice gamma_{K+8}, to cover computing A itself
    with np.errstate(invalid="ignore", over="ignore"):
        w = (np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64)) * (1.0 + 4 * _U)
    if np.any(np.isnan(w)) or np.any(w < 0.0):
        return None

    # The error bound E = gamma A of the entries of M.
    E = gamma * A  # noqa: N806
    diag, diag_err = M.diagonal(), E.diagonal()
    _, label = connected_components(A, directed=False)
    used = np.asarray(A.sum(axis=1)).ravel() > 0.0
    single = used & (np.bincount(label, minlength=n)[label] == 1)
    short = np.where(single, diag_err - diag, 0.0)
    owes = np.flatnonzero(short > 0.0)
    if np.any(w[owes] >= _FOLD_MAX_WIDTH):
        return None
    costs = (short[owes] * w[owes] ** 2 * (1.0 + 8.0 * _U)).tolist()

    coupled = np.flatnonzero(used & ~single)
    order = coupled[np.argsort(label[coupled], kind="stable")]
    for block in np.split(order, np.flatnonzero(np.diff(label[order])) + 1):
        if block.size > FOLD_MAX_BLOCK:
            return None
        if block.size == 0:
            continue
        m, e = M[block][:, block].toarray(), E[block][:, block].toarray()
        cost = _block_charge(m, e, w[block], limit)
        if cost is None:
            return None
        costs.append(cost)
    out = float(np.sum(costs)) * (1.0 + 4.0 * (len(costs) + 1) * _U)
    return out if np.isfinite(out) and out <= limit else None


def _block_charge(
    m: np.ndarray, e: np.ndarray, widths: np.ndarray, limit: float
) -> Optional[float]:
    """:func:`fold_charge` for one coupled block ``m``, whose entries are off by ``<= e``."""
    k = widths.size
    if np.all(widths < _FOLD_MAX_WIDTH):
        scaled = widths[:, None] * m * widths[None, :]
        err = widths[:, None] * e * widths[None, :] + 4.0 * _U * np.abs(scaled)
        if np.isfinite(limit):
            try:
                np.linalg.cholesky(scaled + max(limit, 0.0) / k * np.eye(k))
            except np.linalg.LinAlgError:
                return None
        delta = rigorous_psd_shift(scaled)
        if delta is None:
            return None
        err_norm = float(np.linalg.norm(err, "fro")) * (1.0 + 4.0 * k**2 * _U)
        return (delta + err_norm) * k * (1.0 + 8.0 * _U)
    # An unbounded direction: only a proof of positive definiteness will do.
    diag = np.diag(m)
    if not np.all(diag > 0.0):
        return None
    d = 1.0 / np.sqrt(diag)
    scaled = d[:, None] * m * d[None, :]
    err = d[:, None] * e * d[None, :] + 4.0 * _U * np.abs(scaled)
    margin = 0.5 * float(np.linalg.eigvalsh(0.5 * (scaled + scaled.T))[0])
    if not margin > 0.0:
        return None
    shifted = scaled - margin * np.eye(k)
    delta = rigorous_psd_shift(shifted)
    if delta is None:
        return None
    # The subtraction rounds each diagonal entry once more.
    err_norm = float(np.linalg.norm(err, "fro")) * (1.0 + 4.0 * k**2 * _U)
    err_norm += 4.0 * _U * float(np.max(np.abs(np.diag(scaled))))
    return 0.0 if delta + err_norm < margin else None


__all__ = [
    "LagrangianStructure",
    "QuadraticPart",
    "analyze",
    "convex_sides",
    "fold_charge",
]
