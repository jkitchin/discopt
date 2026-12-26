"""Convexity of the Lagrangian of a nonconvex quadratic model at given multipliers.

It can prove that a local solution is a global one.
For ``min f(x)`` over ``cl <= c(x) <= cu`` and a box, and any multipliers ``lam`` that
use only finite sides (``lam_i > 0`` on ``cu_i``, ``lam_i < 0`` on ``cl_i``), weak
duality gives, for every feasible ``y``,

    f(y)  >=  L(y) = f(y) + sum_i lam_i (c_i(y) - b_i).

Nothing there needs ``f`` or ``c`` to be convex. If ``L`` is convex on the box, its
tangent at any point underestimates it, so the minimum of that tangent over the box is a
global lower bound. When the bound meets ``f`` at a feasible point, the point is optimal.
This module supplies the convexity proof for ``L`` on a model that is at most quadratic
throughout (:func:`fold_charge`). Its rows and objective contribute one constant matrix
``M(lam) = Q_f + sum_i lam_i Q_i``, which can be positive semidefinite when no term is. At
a tight solution it is usually singular, so floating point can only show
``M >= -delta I``. The shortfall is charged against the bound:
``(y - s)' M (y - s) >= -delta |y - s|^2 >= -delta sum_j w_j^2`` for box widths ``w``.

The multipliers come from the Shor relaxation (:mod:`.shor`). Soundness rests on the sign
rule and the eigenvalue bound, never on where they come from: any ``lam`` gives a valid
bound, and a poor one gives a loose bound.

Provenance
----------
The idea of certifying a nonconvex model by a Lagrangian that is convex at known
multipliers comes from Jiawei Zhang's "Agentic Global Optimization: Global Optimality
Certificates and Improved Bounds for Nonconvex Instances of MINLPLib",
https://github.com/jiazhangstern/minlplib-open-instances, 2026 :cite:`Zhang2026Agentic`:
``programs/kktcert.py`` and the report's section "Implied convexity and duality". Its code
is MIT licensed; none of it is copied or translated here. The joint quadratic test with its
charge and the outward-rounded bound are discopt's.

The mathematics is older:

* Lagrangian bounds for nonconvex programs: Falk :cite:`Falk1969`.
* A positive semidefinite Lagrangian Hessian as a global optimality condition for
  quadratic problems: Moré :cite:`More1993` for one constraint, Jeyakumar, Rubinov and Wu
  :cite:`Jeyakumar2007` for several.
* The same condition for optimal power flow: Lavaei and Low :cite:`Lavaei2012`, and
  Molzahn, Lesieutre and DeMarco :cite:`Molzahn2014`.
* The shift ``delta`` is the curvature shortfall of alphaBB, Adjiman et al.
  :cite:`Adjiman1998a`; its proof is :func:`~.eigenvalue.rigorous_psd_shift`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np

from discopt.modeling.core import Constraint, Expression, Model, ObjectiveSense

from .eigenvalue import rigorous_psd_shift

#: Largest coupled block whose semidefiniteness is proved, by a dense Cholesky.
FOLD_MAX_BLOCK = 1500
#: Widest quadratic row read into a dense block.
FOLD_MAX_SUPPORT = 1500
#: ``rigorous_psd_shift`` works in floating point; a width past this overflows it.
_FOLD_MAX_WIDTH = 1e12

_U = 0.5 * float(np.finfo(np.float64).eps)


class QuadraticPart(NamedTuple):
    """The degree-two part ``x[idx]' Q x[idx]`` of one expression, ``Q`` symmetric."""

    idx: np.ndarray
    Q: np.ndarray


@dataclass(frozen=True)
class LagrangianStructure:
    """The quadratic parts of a model's (minimized) objective and flat rows."""

    #: ``None`` when the objective is affine.
    objective_quad: Optional[QuadraticPart]
    #: By flat row, for every row that is not affine.
    row_quads: dict[int, QuadraticPart]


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


def nonconvex_quadratic(model: Model, *, deadline: Optional[float] = None) -> bool:
    """Whether :func:`analyze_quadratic` may have a structure for ``model``.

    ``False`` only where it returns ``None``. It needs no row sizes, so a linear model, a
    convex quadratic one or one with linear rows is turned away before anything is compiled
    for it.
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
        rows = 0
        for k, (body, sense) in enumerate(parts):
            degree = polynomial_degree_bound(body)
            if degree is None or degree > 2:
                return False
            if degree == 2 and not is_affine_expression(body):
                quadratic.append((body, sense))
                rows += k > 0
        if not rows:
            return False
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

    ``row_sizes`` is the flat size of each constraint, in the evaluator's row order. ``None``
    also at ``deadline`` (a ``time.perf_counter()`` instant), and where no multipliers can
    give a useful bound, which only saves time:

    * no row is quadratic, so ``M(lam)`` is the objective's own indefinite matrix; or
    * a product ``x_i x_j`` in an equality has no square of ``x_i`` or no square of ``x_j``
      anywhere in the quadratics. A semidefinite matrix with a zero on its diagonal is zero in
      that row and column, and an equality is active at every feasible point. This is what
      rules out pooling models.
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
        if not nonconvex or not quads:
            return None
        structure = LagrangianStructure(objective, quads)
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


def fold_charge(
    structure: LagrangianStructure,
    lam: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    limit: float = np.inf,
) -> Optional[float]:
    """An upper bound on how far a tangent of the Lagrangian rises above it.

    ``L`` is ``q(y) = y' M y + (affine)`` with ``M = Q_f + sum_i lam_i Q_i``. For ``s`` and
    ``y`` in the box, ``q(y)`` is its tangent at ``s`` plus ``(y - s)' M (y - s)``, so the
    tangent of ``L`` less this charge is a valid underestimator. ``None`` when the charge is
    above ``limit``, the most the caller can use (one failed Cholesky factorization shows
    it), or a block is too large.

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
    "analyze_quadratic",
    "fold_charge",
    "nonconvex_quadratic",
]
