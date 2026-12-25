"""The tangent-plane solve before #2893, for ``DISCOPT_CONVEX_NORM_SLICES=0``.

The code of :mod:`discopt.solvers.convex_cutting_plane` as it was, unchanged: a dense LP per
iteration, no open column, at most 300 columns, and points on a segment feasible exactly.

Outer approximation of a continuous convex NLP by tangent planes.

The convex route solves one smooth NLP. ``||A x||`` has no gradient where ``A x = 0``,
and an optimum there (a robust counterpart's usual vertex) leaves an interior-point
method with nothing to converge to. The tangents of the same rows elsewhere still
describe the feasible set, so the problem is solved as a sequence of LPs instead.

Every tangent of a convex row (or of a concave ``>=`` row, or an affine one) holds on the
whole feasible set, so a nonnegative combination of them, minimized over the box, is a
lower bound whatever the LP solver did; its duals only pick the combination. Anchors are the LP
optimum and the point where the segment from it to a known feasible point enters the
feasible set (Veinott 1967; Kronqvist, Lundell and Westerlund 2016), which is also the
incumbent.

The caller must have PROVED the model convex; nothing here checks it. That includes every
equality row (``cl == cu``) being AFFINE: an equality is used from both sides, and the
tangent of a curved row holds on one side only. The convexity classifier calls a model
convex only when its equalities are affine.
"""

from __future__ import annotations

import time
from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np

_OPEN = 1e19  # discopt's open-bound threshold
_MAX_ITERS = 300
_MAX_COLUMNS = 300


class CuttingPlaneResult(NamedTuple):
    x: np.ndarray
    objective: float
    bound: float
    iterations: int


def _dense(mat: Any) -> np.ndarray:
    return np.asarray(mat.toarray() if hasattr(mat, "toarray") else mat, dtype=np.float64)


def solve_convex_by_tangents(
    evaluator: Any,
    lb: np.ndarray,
    ub: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    starts: Sequence[np.ndarray],
    closed: Callable[[float, float], bool],
    deadline: float,
    in_region: Callable[[np.ndarray], bool] = lambda _x: True,
) -> Optional[CuttingPlaneResult]:
    """Minimize over ``lb <= x <= ub, cl <= c(x) <= cu``, or ``None``.

    ``closed(objective, bound)`` is the caller's convergence test and ``deadline`` a
    :func:`time.perf_counter` instant. ``in_region`` is false where the convexity proof
    does not reach; no tangent is taken there. ``None`` unless the gap closes.
    """
    from discopt.solvers import SolveStatus
    from discopt.solvers.lp_milp_highs import solve_lp

    n, m = int(evaluator.n_variables), int(evaluator.n_constraints)
    lo, hi = np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)
    if n > _MAX_COLUMNS or not (np.all(lo > -_OPEN) and np.all(hi < _OPEN)):
        return None
    eps = float(np.finfo(np.float64).eps)
    upper, lower = np.flatnonzero(cu < _OPEN), np.flatnonzero(cl > -_OPEN)
    rng = np.random.default_rng(0)

    def rows_at(p: np.ndarray) -> np.ndarray:
        if m == 0:
            return np.zeros(0)
        return np.asarray(evaluator.evaluate_constraints(p), dtype=np.float64).ravel()

    def violation(p: np.ndarray) -> float:
        c = rows_at(p)
        if not np.all(np.isfinite(c)):
            return float(np.inf)
        return float(max(np.max(c - cu, initial=0.0), np.max(cl - c, initial=0.0)))

    # One LP row per tangent, over ``(x, t)`` with ``t`` above the objective.
    lhs: list[np.ndarray] = []
    rhs: list[float] = []

    def add(value: float, grad: np.ndarray, p: np.ndarray, side: float, t: float) -> None:
        """``value + grad . (y - p) <= side + t``, loosened by its own rounding."""
        slack = 64.0 * eps * (abs(value) + abs(side) + float(np.abs(grad) @ np.abs(p)))
        lhs.append(np.append(grad, -t))
        rhs.append(side - value + float(grad @ p) + slack)

    def linearize(p: np.ndarray) -> bool:
        """Tangents at ``p``, or right beside it where a gradient does not exist."""
        for attempt in range(4):
            q = p
            if attempt:
                step = 1e-9 * 10.0**attempt * (1.0 + np.abs(p)) * rng.uniform(-1.0, 1.0, n)
                q = np.clip(p + step, lo, hi)
            if not in_region(q):
                continue
            f = float(evaluator.evaluate_objective(q))
            g = np.asarray(evaluator.evaluate_gradient(q), dtype=np.float64).ravel()
            c = rows_at(q)
            jac = _dense(evaluator.evaluate_jacobian(q)) if m else np.zeros((0, n))
            if not (
                np.isfinite(f)
                and np.all(np.isfinite(g))
                and np.all(np.isfinite(c))
                and np.all(np.isfinite(jac))
            ):
                continue
            add(f, g, q, 0.0, 1.0)
            for i in upper:
                add(float(c[i]), jac[i], q, float(cu[i]), 0.0)
            for i in lower:
                add(-float(c[i]), -jac[i], q, -float(cl[i]), 0.0)
            return True
        return False

    def combined(a: np.ndarray, b: np.ndarray, duals: Optional[np.ndarray]) -> float:
        """The box minimum of the tangents weighted by the LP's row duals."""
        if duals is None:
            return -float(np.inf)
        y = np.maximum(-np.asarray(duals, dtype=np.float64).ravel(), 0.0)
        # ``t`` is unbounded, so the objective tangents' weights must sum to 1.
        total = float(np.sum(y[a[:, n] != 0.0]))
        if not (np.all(np.isfinite(y)) and total > 0.0):
            return -float(np.inf)
        y = y / total
        slope = y @ a[:, :n]
        at = np.where(slope > 0.0, lo, hi)
        reach = np.maximum(np.abs(lo), np.abs(hi))
        size = float(y @ np.abs(b) + (y @ np.abs(a[:, :n])) @ reach)
        # The normalized weights still sum to 1 only to rounding, which this covers too.
        return float(slope @ at - y @ b - 4.0 * (y.size + n + 4) * eps * size)

    best_x: Optional[np.ndarray] = None
    best_f = float(np.inf)
    inner: Optional[np.ndarray] = None

    def offer(p: np.ndarray) -> None:
        nonlocal best_x, best_f
        f = float(evaluator.evaluate_objective(p))
        if np.isfinite(f) and f < best_f:
            best_x, best_f = p.copy(), f

    anchored = False
    for s in (*starts, 0.5 * (lo + hi)):
        p = np.clip(np.asarray(s, dtype=np.float64), lo, hi)
        anchored = linearize(p) or anchored
        if violation(p) <= 0.0:
            offer(p)
            inner = p if inner is None else 0.5 * (inner + p)
    if not anchored:
        return None

    cost = np.append(np.zeros(n), 1.0)
    box = [*zip(lo.tolist(), hi.tolist()), (-1e20, 1e20)]
    bound = -float(np.inf)
    for it in range(1, _MAX_ITERS + 1):
        left = deadline - time.perf_counter()
        if left <= 0.0:
            return None
        res = solve_lp(cost, A_ub=np.array(lhs), b_ub=np.array(rhs), bounds=box, time_limit=left)
        if res.status != SolveStatus.OPTIMAL or res.x is None or res.objective is None:
            return None
        bound = max(bound, combined(np.array(lhs), np.array(rhs), res.dual_values))
        y = np.clip(np.asarray(res.x[:n], dtype=np.float64), lo, hi)
        moved = linearize(y)
        if violation(y) <= 1e-9:
            offer(y)
        elif inner is not None:
            a, b = 0.0, 1.0  # ``inner + a (y - inner)`` feasible, ``b`` not
            for _ in range(60):
                mid = 0.5 * (a + b)
                if violation(inner + mid * (y - inner)) <= 0.0:
                    a = mid
                else:
                    b = mid
            p = inner + a * (y - inner)
            offer(p)
            moved = linearize(p) or moved
        if best_x is not None:
            if bound > best_f + 1e-9 * (1.0 + abs(best_f)):
                return None  # a bound above a feasible point: the convexity premise failed
            if closed(best_f, min(bound, best_f)):
                return CuttingPlaneResult(best_x, best_f, min(bound, best_f), it)
        if not moved:
            return None
    return None
