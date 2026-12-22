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
from fractions import Fraction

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

    A column with one infinite side has its cost moved towards that side's finite minimum
    by the error instead (down for ``ub = inf``, up for ``lb = -inf``). That only lowers
    ``d x`` where ``x`` lies on the infinite side of zero; the finite rest of the box is
    charged. Neither works for a free column: an inexact cost leaves ``loss = inf`` (no
    bound). So the cost of a free column, and of one whose sign the error decides, is
    first recomputed exactly and used as it is when it is a float: a true zero must not
    become ``-1e-16``.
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
    for j in np.flatnonzero(~finite & (err > 0.0)).tolist():
        free = lb[j] <= -INF and ub[j] >= INF
        if free or abs(d[j]) <= 2.0 * err[j]:
            exact = _exact_cost(c[j], At, pi, j)
            if exact is not None and exact == Fraction(float(exact)):
                d[j] = float(exact)
                continue
        if lb[j] > -INF:
            d[j] = np.nextafter(d[j] - err[j], -np.inf)
            # The moved cost is within 2 err and an ulp (< err) of the exact one.
            loss += 3.0 * err[j] * max(0.0, -float(lb[j]))
        elif ub[j] < INF:
            d[j] = np.nextafter(d[j] + err[j], np.inf)
            loss += 3.0 * err[j] * max(0.0, float(ub[j]))
        else:
            loss = math.inf
    return PricingCost(d, loss)


def _exact_cost(cj, At, pi, j: int) -> Fraction | None:
    """``c_j - A_j' pi`` in exact arithmetic; ``None`` when a term is not finite."""
    if hasattr(At, "indptr"):
        s, e = At.indptr[j], At.indptr[j + 1]
        rows, vals = At.indices[s:e], At.data[s:e]
    else:
        rows = np.flatnonzero(At[j])
        vals = At[j, rows]
    if not (math.isfinite(cj) and np.all(np.isfinite(pi[rows]))):
        return None
    total = Fraction(float(cj))
    for a, y in zip(vals.tolist(), pi[rows].tolist()):
        total -= Fraction(a) * Fraction(y)
    return total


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


def repair_static(
    c, A, sense, duals, lb, ub, passes: int = 3, *, mag=None, reach: float = math.inf
) -> np.ndarray:
    """Move ``duals`` a little so that columns with an infinite side have a finite
    minimum. A column still wrong afterwards leaves the bound at ``-inf``; never unsound,
    because any sign-correct ``pi`` gives a valid bound.

    ``mag = (|c|, |A|)`` overrides the magnitudes the rounding is measured against, for a
    column whose entries are themselves sums (a block ray). A column off by more than
    ``reach`` times its magnitude is left alone.
    """
    pi: np.ndarray = np.array(duals, dtype=np.float64)
    if A.shape[1] == 0:
        return pi
    A = A.tocsc()
    cabs, Aabs = (np.abs(c), abs(A)) if mag is None else (mag[0], mag[1].tocsc())
    for _ in range(passes):
        cost = reduced_cost(c, A, pi, lb, ub)
        # The rounding :func:`reduced_cost` charges, with room to spare.
        scale = cabs + np.asarray(Aabs.T @ np.abs(pi)).ravel() + 1e-300
        room = np.maximum(1e-14, 4.0 * _U * (np.diff(Aabs.indptr) + 3)) * scale
        # A ray's own cost must clear the rounding of the columns it is a sum of.
        need = 0.0 if mag is None else 0.5 * room
        up, down = ub >= INF, lb <= -INF
        wrong = (up & (cost.d < need)) | (down & (cost.d > -need))
        wrong &= (cost.d != 0.0) & (np.abs(cost.d) <= reach * scale)
        bad = np.flatnonzero(wrong).tolist()
        if not bad:
            return pi
        for j in bad:
            s, e = A.indptr[j], A.indptr[j + 1]
            if s == e:
                return pi
            dj = float(c[j] - A.data[s:e] @ pi[A.indices[s:e]])
            # Positive for ``ub = inf``, negative for ``lb = -inf``, zero for a free one.
            over = float(room[j])
            if lb[j] <= -INF:
                over = 0.0 if ub[j] >= INF else -over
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
