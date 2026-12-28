"""Outer approximation of a continuous convex NLP by tangent planes.

The convex route solves one smooth NLP. ``||A x||`` has no gradient where ``A x = 0``,
and an optimum there (a robust counterpart's usual vertex) leaves an interior-point
method with nothing to converge to. The tangents of the same rows elsewhere still
describe the feasible set, so the problem is solved as a sequence of LPs instead.

Every tangent of a convex row (or of a concave ``>=`` row, or an affine one) holds on the
whole feasible set, so a nonnegative combination of them, minimized over the box, is a
lower bound whatever the LP solver did; its duals only pick the combination. The LP is
kept in its dual form, where a tangent is a new column, so ``PersistentLp`` continues from
the last basis instead of solving each LP afresh (#2893). Anchors are the LP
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
import scipy.sparse as sp

_OPEN = 1e19  # discopt's open-bound threshold
_LP_INF = 1e20  # the Rust LP layer's infinity
_MAX_ITERS = 300
_MAX_COLUMNS = 10_000
_FEAS_TOL = 1e-8  # a start this close to every row counts as feasible
_ROUND_TOL = 1e-12  # an equality row met but for its own rounding
_CUT_TOL = 1e-9  # a row violated by more than this gets a tangent
_EPS = float(np.finfo(np.float64).eps)


class CuttingPlaneResult(NamedTuple):
    x: np.ndarray
    objective: float
    bound: float
    iterations: int


def combined_bound(
    a: sp.csr_matrix, b: np.ndarray, is_obj: np.ndarray, weights: np.ndarray, lo, hi
) -> float:
    """The box minimum of the rows ``a x - is_obj t <= b`` weighted by ``weights >= 0``.

    ``t`` is unbounded, so the objective tangents' weights are scaled to sum to 1; the
    result is then a lower bound on ``t`` for any weights at all. A slope toward an open
    side must have a proved sign: where rounding leaves it undecided, the rows pulling
    the wrong way are scaled down, which is another valid choice of weights (#2893).
    ``-inf`` when that does not settle every open side.
    """
    y = np.maximum(np.asarray(weights, dtype=np.float64).ravel(), 0.0)
    keep = y > 0.0
    if not np.all(np.isfinite(y)) or not np.any(keep & is_obj):
        return -float(np.inf)
    a, b, y, obj = a[np.flatnonzero(keep)], b[keep], y[keep], is_obj[keep]
    pos, neg = a.maximum(0).tocsr(), (-a).maximum(0).tocsr()
    open_lo, open_hi = lo <= -_OPEN, hi >= _OPEN
    k = y.size + a.shape[1] + 4
    for _ in range(20):
        total = float(np.sum(y[obj]))
        if not total > 0.0:
            return -float(np.inf)
        y = y / total
        up, down = pos.T @ y, neg.T @ y
        slope, err = up - down, 4.0 * k * _EPS * (up + down)
        # Undecided: both signs present and the difference within its own rounding.
        bad_hi = open_hi & (down > 0.0) & (slope <= err)
        bad_lo = open_lo & (up > 0.0) & (-slope <= err)
        if not (np.any(bad_hi) or np.any(bad_lo)):
            break
        scale = np.ones(y.size)
        for bad, side, gap, against in (
            (bad_hi, neg, err - slope, down),
            (bad_lo, pos, err + slope, up),
        ):
            j = np.flatnonzero(bad)
            if j.size == 0:
                continue
            cut = np.zeros(slope.size)
            cut[j] = np.minimum(1.0, 2.0 * gap[j] / against[j])
            pull = side.copy()
            pull.data = cut[side.indices]  # each row's cut in the columns it pulls
            worst = pull.max(axis=1).toarray().ravel()
            scale = np.minimum(scale, 1.0 - worst)
        y = y * scale
    else:
        return -float(np.inf)
    used = (up + down) > 0.0
    at = np.where(slope > 0.0, lo, hi)[used]
    if np.any(np.abs(at) >= _OPEN):
        return -float(np.inf)
    # An open side's reach never enters: the slope's sign rules that side out.
    reach = np.maximum(np.where(open_lo, 0.0, np.abs(lo)), np.where(open_hi, 0.0, np.abs(hi)))
    size = float(y @ np.abs(b) + (up + down)[used] @ reach[used])
    # The normalized weights still sum to 1 only to rounding, which this covers too.
    return float(slope[used] @ at - y @ b - 4.0 * k * _EPS * size)


def _csc(cols: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = sp.csc_matrix(cols)
    return m.indptr.astype(np.int64), m.indices.astype(np.int64), m.data.astype(np.float64)


class _DualMaster:
    """``min t`` over the tangents and the box, as its dual with a column per tangent.

    An equality row is one free column. The LP is built at the first :meth:`solve`, with
    the tangents already added (4.3 s against 0.5 s on ``emfl050_5_5`` when they came as
    new columns of a box-only LP); later ones are appended to it.
    """

    def __init__(self, n: int, lo: np.ndarray, hi: np.ndarray) -> None:
        self.n = n
        finite = np.abs(np.concatenate([lo[lo > -_OPEN], hi[hi < _OPEN]]))
        # An open side gets a large stand-in so the LP is bounded. It only steers the
        # choice of tangents: ``combined_bound`` uses the true box.
        far = 10.0 * max(1.0, float(np.max(finite, initial=0.0)))
        low, high = np.where(lo <= -_OPEN, -far, lo), np.where(hi >= _OPEN, far, hi)
        self._cost = np.concatenate([-low, high])
        self._lp: Any = None
        self._pending: list[tuple[sp.csc_matrix, np.ndarray]] = []
        self._blocks: list[sp.csr_matrix] = []
        self._rhs: list[np.ndarray] = []
        self._slack: list[np.ndarray] = []
        self._obj: list[np.ndarray] = []

    def add(
        self,
        grads: sp.csr_matrix,
        rhs: np.ndarray,
        slack: np.ndarray,
        *,
        objective: bool = False,
        equality: bool = False,
    ) -> None:
        """Rows ``grads x <= rhs + slack``, less ``t`` on the left for an ``objective``;
        an ``equality`` holds within ``slack`` on both sides."""
        k = grads.shape[0]
        flag = sp.csr_matrix(np.full((1, k), 1.0 if objective else 0.0))
        cols = sp.csc_matrix(sp.vstack([grads.T, flag]))
        lower = np.full(k, -_LP_INF if equality else 0.0)
        self._cost = np.concatenate([self._cost, rhs if equality else rhs + slack])
        if self._lp is None or equality:
            if self._lp is not None:
                raise ValueError("equality rows must be added before the first solve")
            self._pending.append((cols, lower))
        else:
            self._lp.add_cols(*_csc(cols), lower, np.full(k, _LP_INF))
        self._blocks.append(grads)
        self._rhs.append(rhs)
        self._slack.append(slack)
        self._obj.append(np.full(k, objective))

    def _build(self) -> None:
        from discopt._rust import PersistentLp

        n = self.n
        eye, none = sp.identity(n), sp.csr_matrix((1, n))
        box = sp.vstack([sp.hstack([-eye, eye]), sp.hstack([none, none])])
        cols = sp.hstack([box, *(c for c, _ in self._pending)])
        lower = np.concatenate([np.zeros(2 * n), *(low for _, low in self._pending)])
        target = np.zeros(n + 1)
        target[n] = 1.0
        self._lp = PersistentLp(
            n + 1, lower.size, *_csc(cols), target, lower, np.full(lower.size, _LP_INF)
        )
        self._pending = []

    def solve(self, left: float) -> Optional[tuple[np.ndarray, float, np.ndarray]]:
        """``(x, t, tangent weights)``, or ``None`` when the LP did not finish."""
        if self._lp is None:
            self._build()
        status, y, _, _ = self._lp.solve(self._cost, time_limit_s=left)
        price = np.asarray(self._lp.dual(), dtype=np.float64)
        if status != "optimal" or price.size != self.n + 1 or not np.all(np.isfinite(price)):
            return None
        return price[: self.n], -float(price[self.n]), np.asarray(y)[2 * self.n :]

    def bound(self, weights: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
        # A negative weight (equality rows only: every other column has a zero lower
        # bound) is a positive one on the row's other side.
        flip = np.where(weights < 0.0, -1.0, 1.0)
        a = sp.csr_matrix(sp.diags(flip) @ sp.vstack(self._blocks))
        rhs = flip * np.concatenate(self._rhs) + np.concatenate(self._slack)
        return combined_bound(a, rhs, np.concatenate(self._obj), np.abs(weights), lo, hi)


def feasible_value(evaluator: Any, points: Sequence[np.ndarray], lb, ub, cl, cu) -> Optional[float]:
    """The best (minimized) objective among the ``points`` this module calls feasible."""
    best: Optional[float] = None
    for s in points:
        p = np.clip(np.asarray(s, dtype=np.float64), lb, ub)
        f = float(evaluator.evaluate_objective(p))
        c = np.asarray(evaluator.evaluate_constraints(p), dtype=np.float64).ravel()
        off = np.maximum(c - cu, cl - c)
        if np.isfinite(f) and np.all(off <= _FEAS_TOL) and (best is None or f < best):
            best = f
    return best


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
    cutoff: float = float(np.inf),
) -> Optional[CuttingPlaneResult]:
    """Minimize over ``lb <= x <= ub, cl <= c(x) <= cu``, or ``None``.

    ``closed(objective, bound)`` is the caller's convergence test and ``deadline`` a
    :func:`time.perf_counter` instant. ``in_region`` is false where the convexity proof
    does not reach; no tangent is taken there. ``None`` unless the gap closes.

    The box may leave out points with an objective above ``cutoff``: the bound returned is
    never above ``cutoff``, so it holds for them too, whether or not a feasible point has
    that value (#2893).
    """
    n, m = int(evaluator.n_variables), int(evaluator.n_constraints)
    lo, hi = np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)
    if n > _MAX_COLUMNS:
        return None
    has_up, has_lo = cu < _OPEN, cl > -_OPEN
    curved = cl != cu  # an equality is affine: one tangent is the row itself
    rng = np.random.default_rng(0)

    def rows_at(p: np.ndarray) -> np.ndarray:
        if m == 0:
            return np.zeros(0)
        return np.asarray(evaluator.evaluate_constraints(p), dtype=np.float64).ravel()

    def jacobian(p: np.ndarray) -> sp.csr_matrix:
        if m == 0:
            return sp.csr_matrix((0, n))
        sparse = getattr(evaluator, "evaluate_sparse_jacobian", None)
        return sp.csr_matrix(evaluator.evaluate_jacobian(p) if sparse is None else sparse(p))

    def excess(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far each row is above ``cu`` and below ``cl``; ``inf`` where undefined."""
        c = rows_at(p)
        c_up, c_lo = np.where(np.isfinite(c), c, np.inf), np.where(np.isfinite(c), c, -np.inf)
        return c_up - cu, cl - c_lo

    def violation(p: np.ndarray) -> float:
        above, below = excess(p)
        return float(max(np.max(above, initial=0.0), np.max(below, initial=0.0)))

    master = _DualMaster(n, lo, hi)

    def add(
        value: np.ndarray, grad: sp.csr_matrix, p: np.ndarray, side: np.ndarray, **kind: bool
    ) -> None:
        """``value + grad (y - p) <= side``, loosened by its own rounding."""
        slack = 64.0 * _EPS * (np.abs(value) + np.abs(side) + abs(grad) @ np.abs(p))
        master.add(grad, side - value + grad @ p, slack, **kind)

    def linearize(p: np.ndarray, up: np.ndarray, low: np.ndarray, objective: bool) -> bool:
        """Tangents of the selected rows at ``p``, or right beside it where a gradient
        does not exist. Whether any was added."""
        if not (objective or np.any(up) or np.any(low)):
            return False
        for attempt in range(4):
            q = p
            if attempt:
                step = 1e-9 * 10.0**attempt * (1.0 + np.abs(p)) * rng.uniform(-1.0, 1.0, n)
                q = np.clip(p + step, lo, hi)
            if not in_region(q):
                continue
            f = float(evaluator.evaluate_objective(q))
            g = np.asarray(evaluator.evaluate_gradient(q), dtype=np.float64).ravel()
            c, jac = rows_at(q), jacobian(q)
            sel = np.flatnonzero(up | low)
            if not (
                np.isfinite(f)
                and np.all(np.isfinite(g))
                and np.all(np.isfinite(c[sel]))
                and np.all(np.isfinite(jac[sel].data))
            ):
                continue
            if objective:
                add(np.array([f]), sp.csr_matrix(g[None, :]), q, np.zeros(1), objective=True)
            same = np.flatnonzero(up & low & ~curved)
            if same.size:
                add(c[same], jac[same], q, cu[same], equality=True)
            for rows, sign, side in ((up & curved, 1.0, cu), (low & curved, -1.0, -cl)):
                i = np.flatnonzero(rows)
                if i.size:
                    add(sign * c[i], sp.csr_matrix(sign * jac[i]), q, side[i])
            return True
        return False

    best_x: Optional[np.ndarray] = None
    best_f = float(np.inf)
    inner: Optional[np.ndarray] = None

    def offer(p: np.ndarray) -> None:
        nonlocal best_x, best_f
        f = float(evaluator.evaluate_objective(p))
        if np.isfinite(f) and f < best_f:
            best_x, best_f = p.copy(), f

    middle = np.where(lo <= -_OPEN, np.minimum(hi, 0.0), np.where(hi >= _OPEN, lo, 0.5 * (lo + hi)))
    anchored = False
    for s in (*starts, middle):
        p = np.clip(np.asarray(s, dtype=np.float64), lo, hi)
        if not anchored:
            anchored = linearize(p, has_up, has_lo, True)
        else:  # every row is in the LP; a later start adds what it is outside of
            above, below = excess(p)
            linearize(p, (above > _CUT_TOL) & curved, (below > _CUT_TOL) & curved, True)
        if violation(p) <= _FEAS_TOL:
            offer(p)
            inner = p if inner is None else 0.5 * (inner + p)
    if not anchored:
        return None

    bound = -float(np.inf)
    for it in range(1, _MAX_ITERS + 1):
        left = deadline - time.perf_counter()
        if left <= 0.0:
            return None
        solved = master.solve(left)
        if solved is None:
            return None
        x, t, weights = solved
        bound = max(bound, master.bound(weights, lo, hi))
        y = np.clip(x, lo, hi)
        above, below = excess(y)
        f = float(evaluator.evaluate_objective(y))
        moved = linearize(
            y,
            (above > _CUT_TOL) & curved,
            (below > _CUT_TOL) & curved,
            not f - t <= _CUT_TOL * (1.0 + abs(t)),
        )
        if violation(y) <= _CUT_TOL:
            offer(y)
        elif inner is not None:
            # No less feasible than ``inner``, but for rounding: a point that misses a row
            # by more can be better than the optimum, which the check below would refuse.
            tol = max(violation(inner), _ROUND_TOL)
            a, b = 0.0, 1.0  # ``inner + a (y - inner)`` feasible, ``b`` not
            for _ in range(60):
                mid = 0.5 * (a + b)
                if violation(inner + mid * (y - inner)) <= tol:
                    a = mid
                else:
                    b = mid
            p = inner + a * (y - inner)
            offer(p)
            # The rows that end the segment: those worst just past it.
            above, below = excess(inner + min(1.0, b + 1e-6) * (y - inner))
            moved = linearize(p, (above > tol) & curved, (below > tol) & curved, True) or moved
        if best_x is not None:
            # A bound above a feasible point: the convexity premise failed. The point may
            # miss a row by ``_FEAS_TOL`` and be better than the optimum for that reason,
            # but the two are not told apart here, so both are refused.
            if bound > best_f + 1e-9 * (1.0 + abs(best_f)):
                return None
            proved = min(bound, best_f, cutoff)
            if closed(best_f, proved):
                return CuttingPlaneResult(best_x, best_f, proved, it)
        if not moved:
            return None
    return None
