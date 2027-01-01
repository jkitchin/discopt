"""Multipliers for the Lagrangian certificate from the Shor semidefinite relaxation.

For a model whose objective and rows are all at most quadratic, every sign-correct ``lam``
with ``M(lam) = Q_f + sum_i lam_i Q_i`` positive semidefinite gives a global bound
(:mod:`~discopt._relax.convexity.lagrangian`). The multipliers of a local solution are one
choice, and they often miss: ``M`` has a negative eigenvalue at them although other
multipliers would do. The best choice is the solution of a semidefinite program, the dual
of Shor's relaxation

    min  f(x, X)   s.t.  the rows with x_i x_j replaced by X_ij,   [[1, x'], [x, X]] >= 0.

This module builds that relaxation, solves it with POUNCE's conic interior-point method,
and returns three things: the multipliers, the first moments ``x`` (where the resulting
Lagrangian has its minimum, so where its tangent should be taken) and a point recovered
from ``X`` to start a local solver from.

**Nothing here is trusted.** The numbers are floating point and may be inaccurate; the
caller takes the rigorous tangent bound at the multipliers and proves ``M(lam) >= -delta I``
itself, so a poor solve costs tightness and never validity. The solver's verdict that the
relaxation is infeasible is likewise only a suggestion of which multipliers to try.

The matrix is never formed. Only the entries ``X_ij`` that some row uses are variables, and
``X >= 0`` is imposed on the cliques of a chordal extension of their graph, which is
equivalent. A column that appears in no square or product stays a scalar.

Provenance
----------
The idea to take a certificate's multipliers from a semidefinite relaxation is from Zhang
:cite:`Zhang2026Agentic`. ``programs/pf2.py`` there builds the chordal relaxation of power
network models, recomputes the bound from its multipliers with a check that holds for any
multipliers, and settles infeasible networks the same way. This module does it for any
quadratic model. Written from the description and the literature below; no code is copied
or translated.

* The relaxation and its dual: Shor :cite:`Shor1987`; Vandenberghe and Boyd
  :cite:`Vandenberghe1996`.
* Positive semidefiniteness clique by clique: Grone, Johnson, Sá and Wolkowicz
  :cite:`Grone1984`; in semidefinite programs, Fukuda, Kojima, Murota and Nakata
  :cite:`Fukuda2001`. For optimal power flow with recovery of the voltages from the
  cliques: Jabr :cite:`Jabr2012`.
* Relaxation multipliers as a global optimality proof for power flow models: Lavaei and Low
  :cite:`Lavaei2012`.
"""

from __future__ import annotations

import heapq
import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .lagrangian import FOLD_MAX_BLOCK, LagrangianStructure, QuadraticPart

logger = logging.getLogger("discopt.solver")

#: Largest clique of the chordal extension. A cone of order ``k`` puts a dense block of
#: ``k (k + 1) / 2`` rows into the linear system.
MAX_CLIQUE = 40
#: Most entries in all those dense blocks together. ``powerflow0118r`` has 94 thousand and
#: takes 2 s; 3.4 million (``knp5-40``) did not finish in 7 s.
MAX_CONE_ENTRIES = 1_000_000
#: Interior-point iteration cap. Late iterations gain nothing the bound can use.
MAX_ITERATIONS = 60
#: Conic tolerance. On ``powerflow0118r``, 1e-8 takes three times as long and raises the
#: bound recomputed from the multipliers by 0.2 in 129,647.
TOLERANCE = 1e-5

#: The node of the homogenizing constant 1. Sorts before every column.
_ONE = -1
_SQRT2 = float(np.sqrt(2.0))


@dataclass(frozen=True)
class ShorSolution:
    """What the relaxation suggests. All of it is unverified floating point."""

    #: One multiplier per flat row, positive on the upper side and negative on the lower.
    #: When ``infeasible``, a ray: the rows alone, so weighted, are at least about 1 on the box.
    multipliers: np.ndarray
    #: First moments: the minimizer of the Lagrangian at ``multipliers``.
    support: np.ndarray
    #: A point recovered from the second moments. Optimal when the relaxation is exact.
    start: np.ndarray
    #: The solver found the relaxation infeasible, and with it the model.
    infeasible: bool
    #: The relaxation's value, about the best bound any multipliers give. ``inf`` when
    #: ``infeasible``.
    value: float


def _eliminate(
    adjacency: dict[int, set[int]],
) -> Optional[list[tuple[int, set[int]]]]:
    """Minimum-degree elimination: ``(column, later neighbours)`` in order, or ``None``.

    ``column`` with its later neighbours is a clique of a chordal extension. The constant
    goes last. ``None`` once a clique exceeds :data:`MAX_CLIQUE`. Consumes ``adjacency``.
    """

    def key(k: int) -> tuple[bool, int, int]:
        return (k == _ONE, len(adjacency[k]), k)

    heap = [key(k) for k in adjacency]
    heapq.heapify(heap)
    order: list[tuple[int, set[int]]] = []
    while heap:
        entry = heapq.heappop(heap)
        k = entry[2]
        if k not in adjacency or entry != key(k):
            continue
        later = adjacency.pop(k)
        if len(later) >= MAX_CLIQUE:
            return None
        order.append((k, later))
        for a in later:
            adjacency[a] |= later
            adjacency[a] -= {a, k}
            heapq.heappush(heap, key(a))
    return order


def _maximal_cliques(order: list[tuple[int, set[int]]]) -> list[list[int]]:
    """The cliques of ``order`` that no other one contains, each sorted."""
    position = {k: i for i, (k, _) in enumerate(order)}
    size = {k: len(later) + 1 for k, later in order}
    inside = set()
    for _, later in order:
        if later:
            parent = min(later, key=position.__getitem__)
            if len(later) == size[parent]:
                inside.add(parent)
    return [sorted(later | {k}) for k, later in order if k not in inside]


def _terms(part: QuadraticPart) -> list[tuple[int, int, float]]:
    """``(i, j, coefficient of X_ij)`` with ``i <= j``."""
    a, b = np.nonzero(np.triu(part.Q))
    idx = part.idx
    return [
        (int(min(idx[i], idx[j])), int(max(idx[i], idx[j])), float(part.Q[i, j]) * (2 - (i == j)))
        for i, j in zip(a, b)
    ]


class _Moments:
    """The variables ``x_j`` and ``X_ij``, and rows over them."""

    def __init__(self) -> None:
        self.column: dict[tuple[int, int], int] = {}

    def __call__(self, i: int, j: int) -> int:
        """The variable of entry ``(i, j)``; ``i = _ONE`` gives the first moment ``x_j``."""
        return self.column.setdefault((i, j) if i <= j else (j, i), len(self.column))

    def matrix(self, rows: list[dict[int, float]]) -> Any:
        import scipy.sparse as sp

        r = [i for i, row in enumerate(rows) for _ in row]
        c = [k for row in rows for k in row]
        v = [x for row in rows for x in row.values()]
        return sp.csc_matrix((v, (r, c)), shape=(len(rows), len(self.column)))


def shor_solution(
    structure: LagrangianStructure,
    evaluator: Any,
    lb: np.ndarray,
    ub: np.ndarray,
    cl: np.ndarray,
    cu: np.ndarray,
    *,
    size: Optional[np.ndarray] = None,
    deadline: Optional[float] = None,
) -> Optional[ShorSolution]:
    """Solve the Shor relaxation of an all-quadratic model, or ``None``.

    ``structure`` is :func:`~discopt._relax.convexity.lagrangian.analyze_quadratic`'s.
    ``None`` when the cliques are too large, when no multipliers make the Lagrangian convex
    (the relaxation is unbounded below), or when the solver returns nothing finite.

    ``size`` is the largest magnitude each column can take, when it is known: the columns
    are measured in it, since a slope the solver leaves behind costs the bound that slope
    times the column's range. ``deadline`` is a ``time.perf_counter()`` instant.
    """
    quads = {r: _terms(p) for r, p in structure.row_quads.items()}
    objective = _terms(structure.objective_quad) if structure.objective_quad is not None else []
    adjacency: dict[int, set[int]] = {_ONE: set()}
    products: set[int] = set()
    for terms in [objective, *quads.values()]:
        for i, j, _ in terms:
            adjacency.setdefault(i, set())
            adjacency.setdefault(j, set())
            if i != j:
                adjacency[i].add(j)
                adjacency[j].add(i)
                products.update((i, j))
    if len(products) > FOLD_MAX_BLOCK:
        return None

    # Every part is quadratic or affine, so its value and slope at 0 are the rest of it.
    n, zero = lb.size, np.zeros(lb.size)
    unit_of = np.ones(n)
    if size is not None:
        known = np.isfinite(size) & (size > 0.0) & (size < 1e10)
        unit_of[known] = size[known]
    from discopt import solver as _s

    jac = _s._cert_jacobian(evaluator, zero, cl.size, n)
    import scipy.sparse as sp

    jac = sp.csr_matrix(jac)
    const = np.asarray(evaluator.evaluate_constraints(zero), dtype=np.float64).ravel()
    slope = np.asarray(evaluator.evaluate_gradient(zero), dtype=np.float64).ravel()
    if not (np.all(np.isfinite(jac.data)) and np.all(np.isfinite(const + 0.0))):
        return None
    if not np.all(np.isfinite(slope)):
        return None
    jac.eliminate_zeros()
    linear = slope != 0.0
    linear[np.unique(jac.indices)] = True
    for j in adjacency:
        if j != _ONE and linear[j]:
            adjacency[_ONE].add(j)
    for j in adjacency[_ONE]:
        adjacency[j].add(_ONE)
    order = _eliminate(adjacency)
    if order is None:
        return None
    cliques = [c for c in _maximal_cliques(order) if c != [_ONE]]
    if sum((len(c) * (len(c) + 1) // 2) ** 2 for c in cliques) > MAX_CONE_ENTRIES:
        return None

    moment = _Moments()
    eq: list[dict[int, float]] = []
    eq_rhs: list[float] = []
    eq_tag: list[tuple[int, float]] = []  # (flat row or -1, its scale)
    le: list[dict[int, float]] = []
    le_rhs: list[float] = []
    le_tag: list[tuple[int, float]] = []  # the sign in the scale is the side

    def add(row: dict[int, float], low: float, high: float, tag: int) -> None:
        scale = max((abs(v) for v in row.values()), default=0.0)
        if scale == 0.0:
            return
        row = {k: v / scale for k, v in row.items()}
        if low == high:
            eq.append(row)
            eq_rhs.append(low / scale)
            eq_tag.append((tag, scale))
            return
        if high < 1e19:
            le.append(row)
            le_rhs.append(high / scale)
            le_tag.append((tag, scale))
        if low > -1e19:
            le.append({k: -v for k, v in row.items()})
            le_rhs.append(-low / scale)
            le_tag.append((tag, -scale))

    for r in range(cl.size):
        span = slice(jac.indptr[r], jac.indptr[r + 1])
        row = {
            moment(_ONE, int(j)): float(v * unit_of[j])
            for j, v in zip(jac.indices[span], jac.data[span])
        }
        for i, j, v in quads.get(r, ()):
            row[moment(i, j)] = row.get(moment(i, j), 0.0) + v * unit_of[i] * unit_of[j]
        add(row, cl[r] - const[r], cu[r] - const[r], r)
    for col in np.flatnonzero(linear):
        add({moment(_ONE, int(col)): float(unit_of[col])}, float(lb[col]), float(ub[col]), -1)
    cost: dict[int, float] = {
        moment(_ONE, int(j)): float(slope[j] * unit_of[j]) for j in np.flatnonzero(slope)
    }
    for i, j, v in objective:
        cost[moment(i, j)] = cost.get(moment(i, j), 0.0) + v * unit_of[i] * unit_of[j]

    # svec, the lower triangle column by column with off-diagonals times sqrt(2).
    cones: list[tuple[str, int]] = [("nonneg", len(le))] if le else []
    sides = len(le)
    for clique in cliques:
        for b, j in enumerate(clique):
            for i in clique[b:]:
                if i == _ONE:
                    le.append({})
                    le_rhs.append(1.0)
                else:
                    le.append({moment(j, i): -1.0 if i == j else -_SQRT2})
                    le_rhs.append(0.0)
        cones.append(("psd", len(clique)))
    c = np.zeros(len(moment.column))
    for k, v in cost.items():
        c[k] = v
    unit = float(np.max(np.abs(c), initial=0.0)) or 1.0
    h = np.asarray(le_rhs)

    remaining = None if deadline is None else deadline - time.perf_counter()
    if remaining is not None and remaining <= 0.0:
        return None
    from pounce.qp import solve_socp

    from discopt._one_thread import conic_solve

    with conic_solve():
        got = solve_socp(
            c=c / unit,
            A=moment.matrix(eq) if eq else None,
            b=np.asarray(eq_rhs) if eq else None,
            G=moment.matrix(le),
            h=h,
            cones=cones,
            tol=TOLERANCE,
            max_iter=MAX_ITERATIONS,
            time_limit=remaining,
        )
    logger.info(
        "Shor relaxation: %d moments, %d cones of order <= %d, %s after %d iterations",
        len(moment.column),
        len(cliques),
        max((len(q) for q in cliques), default=0),
        got.status,
        got.iters,
    )
    if got.status == "dual_infeasible":
        return None
    infeasible = got.status == "primal_infeasible"
    y = np.asarray(got.y, dtype=np.float64).ravel() if eq else np.zeros(0)
    z = np.maximum(np.asarray(got.z, dtype=np.float64).ravel()[:sides], 0.0)
    value = np.asarray(got.x, dtype=np.float64).ravel()
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(z)) and np.all(np.isfinite(value))):
        return None
    if infeasible:
        worth = -float(np.asarray(eq_rhs) @ y) - float(h @ np.asarray(got.z).ravel())
        if not worth > 0.0:
            return None
        unit = 1.0 / worth
    lam = np.zeros(cl.size)
    for (r, scale), v in [*zip(eq_tag, y), *zip(le_tag, z)]:
        if r >= 0:
            lam[r] += v * unit / scale
    support = np.zeros(n)
    for (i, j), k in moment.column.items():
        if i == _ONE:
            support[j] = value[k] * unit_of[j]
    support = np.clip(support, lb, ub)
    start = support.copy()
    if not infeasible:
        for j, v in _recover(order, products, moment, value).items():
            start[j] = v * unit_of[j]
    least = np.inf if infeasible else float(evaluator.evaluate_objective(zero)) + float(c @ value)
    return ShorSolution(lam, support, np.clip(start, lb, ub), infeasible, least)


def _recover(
    order: list[tuple[int, set[int]]],
    products: set[int],
    moment: _Moments,
    value: np.ndarray,
) -> dict[int, float]:
    """A point ``v`` with ``v v'`` close to ``X``, on the columns that form products.

    Such columns often enter only through squares and products, so ``v`` and ``-v`` are
    alike and the first moments average to zero; the voltages of a power network can even
    be rotated together, and ``X`` has rank two. So each connected part starts from the
    leading eigenvector of its last clique, scaled to the clique's trace, which picks one
    of the equivalent points. The other columns follow in reverse elimination order as
    their conditional means given the ones already set. The first moments, where there are
    any, decide the sign.
    """

    def entry(i: int, j: int) -> float:
        k = moment.column.get((min(i, j), max(i, j)))
        return 0.0 if k is None else float(value[k])

    def block(rows: list[int], cols: list[int]) -> np.ndarray:
        return np.array([[entry(i, j) for j in cols] for i in rows])

    todo = [(k, later - {_ONE}) for k, later in reversed(order) if k in products]
    out: dict[int, float] = {}
    part: dict[int, int] = {}
    agree: list[float] = []
    at = 0
    while at < len(todo):
        k, later = todo[at]
        at += 1
        if later:
            near = sorted(later)
            known = np.array([out[j] for j in near])
            weights = np.linalg.lstsq(block(near, near), known, rcond=1e-6)[0]
            out[k] = float((block([k], near) @ weights)[0])
            part[k] = part[near[0]]
        else:
            core = [k]
            while at < len(todo) and todo[at][1] == set(core):
                core.append(todo[at][0])
                at += 1
            gram = block(core, core)
            _, vectors = np.linalg.eigh(gram)
            lead = vectors[:, -1] * np.sqrt(max(float(np.trace(gram)), 0.0))
            for j, v in zip(core, lead):
                out[j] = float(v)
                part[j] = len(agree)
            agree.append(0.0)
    for j, v in out.items():
        agree[part[j]] += v * entry(_ONE, j)
    return {j: -v if agree[part[j]] < 0.0 else v for j, v in out.items()}


__all__ = ["ShorSolution", "shor_solution"]
