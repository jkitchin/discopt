"""Tangent rows of a convex model's nonlinear rows, added to its exact MILP (#2487).

Why
===
A convex model whose every nonlinear term is a product of binaries (MINLPLib's
``pedigree_*``: one PSD coancestry quadratic over 400+ binaries, ``sum b = k``) is
solved as its exact pure-MILP linearization (#187, ``binary_multilinear_reform``).
The linearization is exact on the integers, but its LP relaxation is weaker than
the model's own convex continuous relaxation: each product ``b_i b_j`` gets its own
Fortet column and the convexity of the row is lost. Measured on
``pedigree_sp_top4_250`` at 30 s: the MILP's bound is -23498.66, while the convex
relaxation alone gives -23443.40, which is what the convex LP/NLP-BB route reported
before the MILP took the model over.

The fix
=======
A tangent of a convex row at **any** point of the box is a valid linear outer
approximation of that row, so it can be added to the MILP over the original columns
(the reform shares them). At the convex relaxation's optimum ``x̂`` the tangents
carry the relaxation's whole bound: ``x̂`` satisfies the KKT conditions of the LP
"linear rows + tangents at x̂", so that LP's optimum equals the relaxation's. The
MILP's LP is then at least as strong as both relaxations, at every node, not only
in the reported number. Measured, same instance and limit, one row added: bound
-23388.60 and incumbent -23143.23 (without it: -23498.66 / -22922.12).

Validity rests only on the convexity certificate and the arithmetic, never on the
NLP solve: a poor ``x̂`` only gives a weaker tangent.

* Only rows that :func:`classify_oa_cut_convexity` certifies safe for tangent OA
  (convex body below its side, concave body above it) get a row. An ``==`` row is
  skipped, as is a row that is already affine (the MILP carries it exactly).
* ``x̂`` is clipped into the box, and a tangent anchored outside the region a
  convexity proof covers is refused (:func:`anchor_outside_proof_region`).
* Each side is widened by the round-off charge :mod:`convex_node_bound` uses
  (``ROUNDOFF_OPS * eps`` of ``|g| + |J| |x̂| + |J| width``), so floating-point error
  in ``g``, ``J`` and forming the constant cannot cut a feasible point.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional, TypeVar

import numpy as np

from discopt._relax._numeric import FLOAT_EPS, ROUNDOFF_OPS
from discopt.modeling.core import Model

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# Columns whose bound is at or past this are open sides (the tape's 1e20 sentinel).
_OPEN_SIDE = 1e19

# Tangent coefficients at or below ``max(_TINY_ABS, _TINY_REL * max|a|)`` are folded
# into the row's slack instead of written (HiGHS drops |a| <= 1e-9 on input).
# Measured on ``pedigree_ex485``: 4 such entries, 1.8e-10 to 5.5e-10, in a row whose
# largest is ~8.
_TINY_ABS = 1e-9
_TINY_REL = 1e-9


def convex_tangent_rows_enabled() -> bool:
    """``DISCOPT_BML_CONVEX_TANGENT_ROWS`` (#2487, default ON; ``=0`` opts out).

    ON, a certified-convex model solved as its exact binary-multilinear MILP also
    gets the tangents of its convex nonlinear rows at the continuous relaxation's
    optimum. Panel: ``performance-plan.md`` section 141."""
    return os.environ.get("DISCOPT_BML_CONVEX_TANGENT_ROWS", "1") != "0"


@dataclass(frozen=True)
class TangentRowsReport:
    """What :func:`add_convex_tangent_rows` did. ``rows`` is how many rows it added;
    ``reason`` says why none were added, or is empty."""

    rows: int
    reason: str = ""
    anchor_objective: Optional[float] = None
    wall: float = 0.0


def _linear_expression(model: Model, coeffs: dict[int, float], const: float):
    """``sum coeffs[j] * x_j + const`` over the model's flat columns."""
    import discopt.modeling as dm

    terms = []
    for v in model._variables:
        off = model._flat_var_offset(v)
        for j in range(v.size):
            c = coeffs.get(off + j)
            if c is None:
                continue
            leaf = v if v.shape == () else v[np.unravel_index(j, v.shape)]
            terms.append(c * leaf)
    if not terms:
        return None
    return dm.sum(terms) + const


def nonlinear_inequality_rows(model: Model) -> list[int]:
    """Indices of ``model._constraints`` that are nonlinear ``<=``/``>=`` rows: the
    only rows that can get a tangent. Structural and cheap, so a caller can skip the
    convexity classification when there are none (an unconstrained binary
    polynomial such as ``autocorr_bern*`` has none)."""
    from discopt._relax.problem_classifier import (
        _extract_linear_coefficients_sparse,
        _NotLinearError,
    )
    from discopt.modeling.core import Constraint

    n = sum(v.size for v in model._variables)
    out = []
    for i, c in enumerate(model._constraints):
        if not isinstance(c, Constraint) or c.sense not in ("<=", ">="):
            continue
        try:
            _extract_linear_coefficients_sparse(c.body, model, n)
        except _NotLinearError:
            out.append(i)
    return out


def _sample_point(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """A point inside the box: the midpoint of each finite side pair, one unit in
    from a single finite side, zero on a free column."""
    lo_f = lo > -_OPEN_SIDE
    hi_f = hi < _OPEN_SIDE
    lo = np.where(lo_f, lo, 0.0)
    hi = np.where(hi_f, hi, 0.0)
    return np.where(
        lo_f & hi_f,
        0.5 * (lo + hi),
        np.where(lo_f, lo + 1.0, np.where(hi_f, hi - 1.0, 0.0)),
    )


def _refuted_by_curvature(
    rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, sign: float, n: int
) -> bool:
    """Whether the Hessian of ``sign * g`` (lower-triangle ``rows, cols, vals``) is
    visibly not positive semidefinite: a clearly negative diagonal entry, or a
    clearly negative 2x2 principal minor ``h_ii h_jj - h_ij^2``. A convex function
    has a PSD Hessian at every point, so either one proves the row nonconvex.
    The margin is relative to the row's largest entry, so round-off cannot refute
    a convex row; a refutation is only ever used to skip work, never to prove."""
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return False
    h = sign * vals
    scale = float(np.max(np.abs(h)))
    if scale == 0.0:
        return False
    tol = 1e-8 * scale
    diag = np.zeros(n, dtype=np.float64)
    on = rows == cols
    np.add.at(diag, rows[on], h[on])
    if np.any(diag < -tol):
        return True
    off = ~on
    if not np.any(off):
        return False
    # Duplicate structure entries add (the evaluator's convention).
    key = rows[off].astype(np.int64) * n + cols[off].astype(np.int64)
    uniq, inv = np.unique(key, return_inverse=True)
    hij = np.zeros(uniq.size, dtype=np.float64)
    np.add.at(hij, inv, h[off])
    i, j = uniq // n, uniq % n
    return bool(np.any(diag[i] * diag[j] < hij * hij - tol * tol))


#: Deterministic work budget of :func:`curvature_screen`: one Hessian evaluation
#: of the model's tape per constraint row screened (#1456). A row left unscreened
#: when it runs out gets no tangent, which only forgoes the row. The measured
#: users screen 1-25 rows (``tls12``: 12, ``sonet25v5``: 25).
_SCREEN_MAX_HESSIAN_EVALS = 64


def curvature_screen(model: Model, rows: list[int]) -> list[int]:
    """The rows of ``rows`` (indices of ``model._constraints``) that a cheap
    curvature test does not refute. A row is refuted when its side's body (``g``
    for ``<=``, ``-g`` for ``>=``) shows a non-PSD Hessian at one interior point of
    the box, which proves it nonconvex. Skipping a refuted row is always sound (it only forgoes a
    tangent); the screen exists so a model whose nonlinear rows are plainly
    nonconvex (a product ``b_i b_j`` has Hessian ``[[0, 1], [1, 0]]``) does not pay
    for the dispatch convexity classification, which costs 1.5-6 s on a
    single large row (performance-plan section 141). A surviving row is not thereby
    convex; the classification still decides. At most
    ``_SCREEN_MAX_HESSIAN_EVALS`` rows are evaluated; the rest are dropped."""
    return _with_depth_headroom(model, lambda: _curvature_screen(model, rows))


def _curvature_screen(model: Model, rows: list[int]) -> list[int]:
    from discopt._tape_nlp_evaluator import make_evaluator

    if not rows:
        return []
    evaluator = make_evaluator(model)
    lb, ub = evaluator.variable_bounds
    lo = np.asarray(lb, dtype=np.float64).ravel()
    hi = np.asarray(ub, dtype=np.float64).ravel()
    n = lo.size
    x0 = _sample_point(lo, hi)
    h_rows, h_cols = evaluator.hessian_structure()
    h_rows = np.asarray(h_rows)
    h_cols = np.asarray(h_cols)
    m = sum(stop - start for start, stop, _ in evaluator.constraint_row_map())
    index = {id(c): i for i, c in enumerate(model._constraints)}
    wanted = set(rows)
    survivors: set[int] = set()
    evals = 0
    for start, stop, c in evaluator.constraint_row_map():
        i = index.get(id(c))
        if i not in wanted:
            continue
        if evals + (stop - start) > _SCREEN_MAX_HESSIAN_EVALS:
            break  # out of budget: this row and the rest get no tangent
        sign = 1.0 if c.sense == "<=" else -1.0
        refuted = False
        for r in range(start, stop):
            evals += 1
            lam = np.zeros(m, dtype=np.float64)
            lam[r] = 1.0
            vals = np.asarray(evaluator.evaluate_hessian_values(x0, 0.0, lam), dtype=np.float64)
            if _refuted_by_curvature(h_rows, h_cols, vals, sign, n):
                refuted = True
                break
        if not refuted:
            survivors.add(i)
    return [i for i in rows if i in survivors]


#: A row whose quadratic part touches more columns than this is left to the dispatch
#: classification: the exact test materialises the support's dense Hessian. The
#: largest measured, ``pedigree_ex1058``, has 1058.
_EXACT_QUADRATIC_MAX_SUPPORT = 1500

#: Deterministic work budget of :func:`exact_quadratic_convex_rows` (#1456), in
#: ``support**3`` units (the ``eigvalsh`` cost): a row that would overrun it is left
#: to the dispatch classification. ``pedigree_ex1058``'s row spends 1.2e9.
_EXACT_QUADRATIC_WORK = 4_000_000_000


def exact_quadratic_convex_rows(model: Model, rows: list[int]) -> list[int]:
    """The rows of ``rows`` proved tangent-safe by their exact, constant Hessian.

    A row whose body is exactly quadratic (``_extract_quadratic_terms`` succeeds;
    its coefficients are exact ``fsum`` sums, #1397) has a constant Hessian ``H``, so
    ``H`` (of ``g`` for ``<=``, of ``-g`` for ``>=``) positive semidefinite proves the
    side convex everywhere: no box, no proof region. ``eigvalsh`` is backward
    stable, so its smallest eigenvalue is within ``c m eps ||H||`` of the true one
    (Weyl); a row counts as proved only when the computed value clears
    ``64 m eps ||H||_F``, which bounds that error. Anything else (not quadratic, a
    support over ``_EXACT_QUADRATIC_MAX_SUPPORT`` or past ``_EXACT_QUADRATIC_WORK``,
    a singular or indefinite ``H``) is not proved here and is left to the dispatch
    classification.

    Measured (section 141): the ``pedigree_*`` coancestry rows are positive definite
    (smallest eigenvalue 0.02-0.06, margin ~1e-10) and prove in 0.06-0.25 s, where
    the dispatch classification takes 1.5-6 s and, at 30 s, hits its 6 s budget on
    ``pedigree_ex1058``, ``sim400`` and ``sp_top5_*`` (and on ``sp_top4_250`` under
    load), leaving them without a tangent."""
    return _with_depth_headroom(model, lambda: _exact_quadratic_convex_rows(model, rows))


def _exact_quadratic_convex_rows(model: Model, rows: list[int]) -> list[int]:
    n = sum(v.size for v in model._variables)
    proved = []
    work = 0
    for i in rows:
        c = model._constraints[i]
        H = _exact_quadratic_hessian(c.body, model, n)
        if H is None:
            continue  # not quadratic, or too wide: the classification decides
        cost = H.shape[0] ** 3
        if work + cost > _EXACT_QUADRATIC_WORK:
            continue
        work += cost
        if _positive_definite_with_margin(-H if c.sense == ">=" else H):
            proved.append(i)
    return proved


def _exact_quadratic_hessian(expr, model: Model, n: int) -> Optional[np.ndarray]:
    """The constant Hessian of ``expr`` on its support, or ``None``.

    ``None`` when ``expr`` is not exactly quadratic (``_extract_quadratic_terms``
    refuses it; its coefficients are exact ``fsum`` sums, #1397), has no quadratic
    part, touches more than ``_EXACT_QUADRATIC_MAX_SUPPORT`` columns, or has a
    non-finite coefficient."""
    from discopt._relax.problem_classifier import _extract_quadratic_terms, _NotQuadraticError

    try:
        terms, _, _ = _extract_quadratic_terms(expr, model, n)
    except _NotQuadraticError:
        return None
    support = sorted({j for key in terms for j in key})
    if not support or len(support) > _EXACT_QUADRATIC_MAX_SUPPORT:
        return None
    pos = {j: a for a, j in enumerate(support)}
    H = np.zeros((len(support), len(support)), dtype=np.float64)
    for (a, b), v in terms.items():
        H[pos[a], pos[b]] += v
    if not np.all(np.isfinite(H)):
        return None
    return 0.5 * (H + H.T)


def _positive_definite_with_margin(H: np.ndarray) -> bool:
    """``eigvalsh(H)``'s smallest value clears ``64 m eps ||H||_F``: backward
    stability (Weyl) puts the computed value within ``c m eps ||H||`` of the true
    one, so clearing the margin proves ``H`` positive definite."""
    margin = 64.0 * H.shape[0] * FLOAT_EPS * float(np.linalg.norm(H))
    return bool(float(np.linalg.eigvalsh(H)[0]) > margin)


def exact_quadratic_curvature(expr, model: Model) -> Optional[str]:
    """``"convex"`` / ``"concave"`` when ``expr`` is exactly quadratic and its
    constant Hessian is proved positive / negative definite, else ``None``.

    The global-curvature fast path of the relaxation build's DCP check (#2487,
    ``uniform_relax._Builder._dcp``). A quadratic with a constant definite Hessian
    is convex (concave) on all of R^n, which is exactly what the DCP verdict
    asserts, so the verdict needs no rule walk. ``None`` (not quadratic, too wide,
    semidefinite, indefinite, or inside the round-off margin) proves nothing and
    the caller runs the walk. Measured on ``pedigree_ex485``: the walk of its
    485-column coancestry row takes 1.3 s standalone and 5.4 s inside a 30 s solve,
    uninterruptibly; the extraction plus ``eigvalsh`` takes ~0.03 s."""
    # No ``_with_depth_headroom``: that sizes the whole model on every call, and the
    # extractor walks on an explicit stack (#1064), so one expression needs none.
    # The cached flat count: this runs once per DCP-checked node of a relaxation
    # build, and re-summing the variable sizes each time cost ~10 s of a 47 s build
    # on MINLPLib gams02 (8075 calls x 12688 variables, #2492).
    n = model._flat_var_count()
    H = _exact_quadratic_hessian(expr, model, n)
    if H is None:
        return None
    if _positive_definite_with_margin(H):
        return "convex"
    if _positive_definite_with_margin(-H):
        return "concave"
    return None


def add_convex_tangent_rows(
    original: Model,
    target: Model,
    *,
    nlp_solver: str,
    max_wall_time: float,
    constraint_mask: Optional[list[bool]] = None,
) -> TangentRowsReport:
    """Add to ``target`` the tangents of ``original``'s convex nonlinear rows at the
    continuous relaxation's optimum. ``target`` must share ``original``'s variables
    (the exact MILP reform does); it is modified in place.

    ``constraint_mask`` is a per-``original._constraints`` convexity certificate the
    caller already holds (the solver passes its dispatch classification, which
    runs the same certificate path and records the same proof region). Without
    one the rows are classified here by :func:`classify_oa_cut_convexity`, whose
    deadline is checked between rows: one large row can overrun it (24.6 s on
    ``pedigree_ex1058``'s 50k-term quadratic), which is why a solve passes its own.

    The convexity walks recurse one frame per node. A solve already raises the
    limit by the deepest body; a direct call (a test, a script) does not, and
    ``edgecross10-070``'s chained sums then overflow it. So the work runs with the
    same depth-sized headroom :func:`soc_rewrite.rewrite_squared_soc_rows` uses."""
    return _with_depth_headroom(
        original,
        lambda: _add_convex_tangent_rows(
            original,
            target,
            nlp_solver=nlp_solver,
            max_wall_time=max_wall_time,
            constraint_mask=constraint_mask,
        ),
    )


def _with_depth_headroom(model: Model, fn: Callable[[], _T]) -> _T:
    from discopt._relax.convexity.rules import (
        _recursion_headroom_need,
        _run_with_deep_recursion,
    )
    from discopt._relax.factorable_reform import _max_expr_node_count

    deepest = _max_expr_node_count(model)
    by_depth = min(4000 + 8 * deepest, 1_000_000) if deepest > 100 else 0
    return _run_with_deep_recursion(fn, depth_need=max(_recursion_headroom_need(model), by_depth))


def _add_convex_tangent_rows(
    original: Model,
    target: Model,
    *,
    nlp_solver: str,
    max_wall_time: float,
    constraint_mask: Optional[list[bool]],
) -> TangentRowsReport:
    from discopt._relax.convexity.rules import classify_oa_cut_convexity
    from discopt._relax.cutting_planes import anchor_outside_proof_region
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.solvers.oa import _solve_nlp_relaxation

    t0 = time.perf_counter()
    if len(target._variables) < len(original._variables) or any(
        a is not b for a, b in zip(original._variables, target._variables)
    ):
        return TangentRowsReport(0, "target does not share the original's columns")
    if max_wall_time <= 0.0:
        return TangentRowsReport(0, "no time")

    deadline = t0 + max_wall_time
    n = sum(v.size for v in original._variables)
    rows = nonlinear_inequality_rows(original)
    if not rows:
        return TangentRowsReport(0, "no nonlinear inequality row")
    if constraint_mask is None:
        constraint_mask = classify_oa_cut_convexity(original, deadline=deadline).constraint_mask
    if len(constraint_mask) != len(original._constraints):
        raise ValueError(
            f"constraint_mask has {len(constraint_mask)} entries for "
            f"{len(original._constraints)} constraints"
        )
    candidates = [original._constraints[i] for i in rows if constraint_mask[i]]
    if not candidates:
        return TangentRowsReport(0, "no certified-convex nonlinear row")

    evaluator = make_evaluator(original)
    lb, ub = evaluator.variable_bounds
    lo = np.asarray(lb, dtype=np.float64).ravel()
    hi = np.asarray(ub, dtype=np.float64).ravel()
    left = deadline - time.perf_counter()
    if left <= 0.0:
        return TangentRowsReport(0, "no time for the relaxation")
    x_hat, obj = _solve_nlp_relaxation(evaluator, lo, hi, nlp_solver, max_wall_time=left)
    if x_hat is None:
        return TangentRowsReport(
            0, "the relaxation returned no point", wall=time.perf_counter() - t0
        )
    x_hat = np.minimum(np.maximum(np.asarray(x_hat, dtype=np.float64).ravel(), lo), hi)
    if x_hat.shape != (n,) or not np.all(np.isfinite(x_hat)):
        return TangentRowsReport(0, "the relaxation point is not finite")
    if anchor_outside_proof_region(evaluator, x_hat):
        return TangentRowsReport(0, "the anchor lies outside the convexity proof region")

    g = np.asarray(evaluator.evaluate_constraints(x_hat), dtype=np.float64).ravel()
    J = evaluator.evaluate_sparse_jacobian(x_hat).tocsr()
    finite = (lo > -_OPEN_SIDE) & (hi < _OPEN_SIDE)
    width = np.where(finite, hi - lo, 0.0)
    unit = ROUNDOFF_OPS * FLOAT_EPS
    wanted = {id(c) for c in candidates}
    added = 0
    for start, stop, c in evaluator.constraint_row_map():
        if id(c) not in wanted:
            continue
        for r in range(start, stop):
            row = J.getrow(r)
            cols, vals = row.indices, row.data
            if not np.isfinite(g[r]) or not np.all(np.isfinite(vals)):
                continue
            jx = float(vals @ x_hat[cols])
            k = float(g[r]) - jx
            slack = unit * (
                abs(float(g[r]))
                + float(np.abs(vals) @ np.abs(x_hat[cols]))
                + float(np.abs(vals) @ width[cols])
            )
            # A coefficient far below the row's largest is dropped and its worst
            # case over the box moved into the slack: a MILP engine ignores such
            # entries outright (HiGHS: |a| <= 1e-9), which would silently tighten
            # the row by up to |a| * |x|. Only on a finite box side.
            big = float(np.max(np.abs(vals))) if vals.size else 0.0
            tiny = max(_TINY_ABS, _TINY_REL * big)
            coeffs = {}
            for j, a in zip(cols, vals):
                a = float(a)
                if a == 0.0:
                    continue
                if abs(a) <= tiny and finite[j]:
                    slack += abs(a) * max(abs(float(lo[j])), abs(float(hi[j])))
                    continue
                coeffs[int(j)] = a
            expr = _linear_expression(target, coeffs, k)
            if expr is None:
                continue
            # body <= 0: the tangent underestimates the convex body, so
            # J x + k <= 0 holds at every feasible point; widened by the slack.
            if c.sense == "<=":
                target.subject_to(expr <= slack, name=f"convex_tangent_{added}")
            else:
                target.subject_to(expr >= -slack, name=f"convex_tangent_{added}")
            added += 1
    wall = time.perf_counter() - t0
    logger.info("convex tangent rows: %d added at the relaxation optimum (%.2f s)", added, wall)
    return TangentRowsReport(
        added, "" if added else "no finite tangent", anchor_objective=obj, wall=wall
    )
