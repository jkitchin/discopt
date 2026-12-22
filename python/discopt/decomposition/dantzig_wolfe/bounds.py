"""The safe Lagrangian bound of a Dantzig-Wolfe master.

For *any* sign-correct multipliers ``pi`` of the master rows (``>=``: ``pi >= 0``,
``<=``: ``pi <= 0``, ``==``: free) and any lower bound ``z_g`` on the pricing problem
``min d_g x - sum_r sigma_r phi_r(x)`` over block class ``g``,

    L(pi) = c0 + pi b + sum_g K_g z_g + sum_s min { d_s x_s : lb_s <= x_s <= ub_s }

is a lower bound on the decomposed problem, whether or not the restricted master or the
pricing problems were solved to optimality. This is the only bound the solver reports.

The multipliers come from a floating-point LP, which does not matter: they are clipped to
the right signs and used as they are. What does matter is the arithmetic *after* that.
``d = c - A' pi`` is rounded, so pricing solves a neighbouring problem; its distance is
bounded by ``err_j = gamma (|c_j| + |A_j|' |pi|)`` per column and charged against the box
of the column. The sum is formed with ``math.fsum`` (correctly rounded) and moved down by
the rounding of its terms. Neumaier & Shcherbina (2004) derive the LP version of this.

With zero cost (``farkas=True``) the same number, when positive, proves that no point
satisfies the master rows: the convexified master, not only its restriction, is empty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from discopt.decomposition.dantzig_wolfe.problem import INF

_U = 2.0**-53
#: Relative slack for the last bits of a pricing bound. It does not make an unproven bound
#: safe; that is the oracle's job. The knapsack and route oracles enumerate, so only the
#: rounding of their sums is at stake. The MILP oracle takes bounds from the Rust engine
#: only, never from HiGHS, and charges what that engine leaves unproven itself
#: (``pricing.MILP_BOUND_SLACK``). The MINLP oracle passes on the bound ``Model.solve``
#: certifies.
PRICING_BOUND_SLACK = 1e-9


@dataclass
class PricingCost:
    """``d = c - A' pi`` as passed to pricing, and the bound lost to its rounding."""

    d: np.ndarray
    #: Subtract from the pricing bound to get a bound for the exact ``d``.
    loss: float


def clip_duals(pi: np.ndarray, sense: list[str]) -> np.ndarray:
    """``pi`` with every wrong-signed entry set to zero."""
    out = np.array(pi, dtype=np.float64)
    for i, s in enumerate(sense):
        if (s == "<=" and out[i] > 0.0) or (s == ">=" and out[i] < 0.0):
            out[i] = 0.0
    return out


def reduced_cost(c, A, pi, lb, ub) -> PricingCost:
    """Rounded reduced cost over a box, with its rounding charged to ``loss``.

    A column with an infinite side cannot be charged; its cost is moved down (``lb >= 0``)
    or up (``ub <= 0``) by the error instead, which only lowers the minimum. A free column
    with a nonzero error leaves ``loss = inf``: no bound.
    """
    At = A.T.tocsr() if hasattr(A, "tocsr") else np.asarray(A).T
    d = np.asarray(c - At @ pi, dtype=np.float64).ravel()
    mag = np.asarray(np.abs(c) + abs(At) @ np.abs(pi), dtype=np.float64).ravel()
    terms = np.diff(At.indptr) if hasattr(At, "indptr") else np.full(d.size, At.shape[1])
    err = 1.01 * _U * (terms + 3) * mag * 1.0000001
    err[(mag == 0.0) | (terms == 0)] = 0.0
    box = np.maximum(np.abs(lb), np.abs(ub))
    finite = box < INF
    loss = float(np.sum(err[finite] * box[finite])) * (1 + 1e-9)
    for j in np.flatnonzero(~finite & (err > 0.0)):
        if lb[j] >= 0.0:
            d[j] = np.nextafter(d[j] - err[j], -np.inf)
        elif ub[j] <= 0.0:
            d[j] = np.nextafter(d[j] + err[j], np.inf)
        else:
            loss = math.inf
    return PricingCost(d, loss)


def static_minimum(cost: PricingCost, lb: np.ndarray, ub: np.ndarray) -> tuple[float, int]:
    """``(min d x over the box, column that makes it -inf or -1)``."""
    terms = []
    for j, dj in enumerate(cost.d.tolist()):
        if dj == 0.0:
            continue
        at = lb[j] if dj > 0 else ub[j]
        if abs(at) >= INF:
            return -math.inf, j
        terms.append(dj * at)
    return down_sum(terms) - cost.loss, -1


def down_sum(terms) -> float:
    """A float at most the exact sum of the exact products ``terms`` were rounded from."""
    terms = [float(t) for t in terms]
    if not terms:
        return 0.0
    if any(math.isinf(t) or math.isnan(t) for t in terms):
        return -math.inf
    s = math.fsum(terms)
    slack = 2.0 * _U * math.fsum(abs(t) for t in terms)
    return math.nextafter(s - slack, -math.inf)


def repair_static(c, A, sense, duals, lb, ub, passes: int = 3) -> np.ndarray:
    """Move ``duals`` a little so that static columns with an infinite side have a finite
    minimum. A column still wrong afterwards leaves the bound at ``-inf``; never unsound,
    because any sign-correct ``pi`` gives a valid bound."""
    pi: np.ndarray = np.array(duals, dtype=np.float64)
    if A.shape[1] == 0:
        return pi
    A = A.tocsc()
    for _ in range(passes):
        cost = reduced_cost(c, A, pi, lb, ub)
        bad = [
            j
            for j in range(A.shape[1])
            if (cost.d[j] < 0 and ub[j] >= INF) or (cost.d[j] > 0 and lb[j] <= -INF)
        ]
        if not bad:
            return pi
        for j in bad:
            s, e = A.indptr[j], A.indptr[j + 1]
            if s == e:
                return pi
            dj = float(c[j] - A.data[s:e] @ pi[A.indices[s:e]])
            scale = abs(c[j]) + float(np.abs(A.data[s:e]) @ np.abs(pi[A.indices[s:e]])) + 1e-300
            free_sided = ub[j] >= INF and lb[j] <= -INF
            # Overshoot by a few ulps so the recomputed cost lands on the right side.
            over = 0.0 if free_sided else 1e-14 * scale * (1.0 if dj < 0 else -1.0)
            for t in np.argsort(-np.abs(A.data[s:e])):
                i, a = int(A.indices[s + t]), float(A.data[s + t])
                new = pi[i] + (dj - over) / a
                if (sense[i] == ">=" and new < 0) or (sense[i] == "<=" and new > 0):
                    continue
                pi[i] = new
                break
    return pi


def lagrangian_bound(
    c0: float,
    b: np.ndarray,
    pi: np.ndarray,
    block_bounds: list[tuple[int, float | None, float]],
    static_min: float,
) -> float:
    """``L(pi)`` rounded down. ``block_bounds``: ``(K, pricing bound, loss)`` per class;
    a missing pricing bound gives ``-inf``."""
    terms = [c0, static_min]
    for i in np.flatnonzero(pi):
        terms.append(float(pi[i]) * float(b[i]))
    for k, z, loss in block_bounds:
        if z is None or not math.isfinite(z) or not math.isfinite(loss):
            return -math.inf
        terms.append(k * (z - loss - PRICING_BOUND_SLACK * max(1.0, abs(z))))
    return down_sum(terms)


def farley_bound(
    c0: float,
    b: np.ndarray,
    pi: np.ndarray,
    block_bounds: list[tuple[int, float | None, float]],
    min_cost: list[float | None],
) -> float:
    """The best of ``L(t pi)`` over ``t`` in ``(0, 1]``, without pricing again.

    ``min_cost[g]`` is a lower bound ``f_g`` on the cost of every *nonzero* point of block
    class ``g``, whose zero point must be feasible and free (``None``: unknown, no bound).
    A nonzero ``x`` then satisfies

        c x - t pi A x = t (c x - pi A x) + (1 - t) c x >= t z_g + (1 - t) f_g

    and the zero point has value 0. For cutting stock (``f = 1``, one class) the maximizer
    ``t = 1 / (1 - z)`` gives Farley's (1990) bound, which does not depend on the number
    of available rolls, where ``L(pi)`` loses ``K z``. Only for masters without static
    columns.
    """
    ts = {1.0}
    parts = []
    for (k, z, loss), f in zip(block_bounds, min_cost):
        if z is None or f is None or not math.isfinite(z) or not math.isfinite(loss) or f < 0:
            return -math.inf
        z = z - 2.0 * loss - PRICING_BOUND_SLACK * max(1.0, abs(z))
        parts.append((k, z, f))
        if z < 0.0 and f > 0.0:
            ts.add(f / (f - z))
    best = -math.inf
    for t in ts:
        scaled = t * pi
        terms = [c0] + [float(scaled[i]) * float(b[i]) for i in np.flatnonzero(scaled)]
        for k, z, f in parts:
            v = min(0.0, t * z + (1.0 - t) * f)
            if v < 0.0:
                terms.append(k * (v - 8.0 * _U * (abs(z) + f)))
        best = max(best, down_sum(terms))
    return best


def round_up_integral(bound: float, step: float, offset: float, tol: float = 1e-6) -> float:
    """Smallest value ``offset + k * step`` that is at least ``bound``, less ``tol``.

    ``step`` is a common divisor of every value the objective can take. ``bound`` is
    lowered by ``tol`` first, so an LP-level overestimate cannot round over the optimum.
    """
    if not math.isfinite(bound) or step <= 0:
        return bound
    k = math.ceil((bound - offset) / step - tol)
    return max(bound, offset + k * step)


__all__ = [
    "PricingCost",
    "clip_duals",
    "down_sum",
    "farley_bound",
    "lagrangian_bound",
    "reduced_cost",
    "repair_static",
    "round_up_integral",
    "static_minimum",
]
