"""Choosing the dual prices at which to price: smoothing, box step, level bundle.

Column generation with the raw master duals (``none``) is Kelley's method: the duals of a
half-filled master jump from vertex to vertex. Every method here prices at a *separation
point* near the best known duals (the *center*, where the best Lagrangian bound was
attained) instead. The bound computed at any of these points is valid, and a round that
prices out nothing at the master's own duals ends the loop, so stabilization can change
the number of rounds and nothing else.

- ``wentges``: ``pi_sep = alpha * center + (1 - alpha) * pi_out`` (Wentges 1997), with
  ``alpha`` lowered and raised again (up to its starting value) from the sign of the
  subgradient along ``pi_out - center``, and the mis-pricing sequence
  in the spirit of Pessoa et al. (2018).
- ``in_out``: the same segment with a fixed ``alpha``; after a mis-pricing round the
  center moves to the separation point (Ben-Ameur & Neto 2007).
- ``box_step``: the master itself is penalized for leaving a box around the center (du
  Merle et al. 1999); the box shrinks to nothing before the loop may stop. The columns of
  the box are built by :class:`~discopt.decomposition.dantzig_wolfe.master.RestrictedMaster`.
- ``bundle``: the separation point is the projection of the center onto a level set of the
  cutting-plane model that the columns define, the step of the Lagrangian route's level
  bundle, disaggregated by block class.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Box:
    """Penalized box of the box-step method around ``center``."""

    center: np.ndarray
    width: np.ndarray
    eps: float


class Stabilizer:
    """State of one column-generation loop. ``center is None`` until a bound exists."""

    def __init__(self, method: str, alpha: float, box_width: float, box_penalty: float) -> None:
        self.method = method
        self.alpha0 = self.alpha = alpha
        self.box_width, self.box_eps = box_width, box_penalty
        self.center: np.ndarray | None = None
        self.best = -np.inf
        self.mispriced = 0

    def start_round(self) -> None:
        """A new master solve: forget the mis-pricing sequence."""
        self.mispriced = 0

    def separation_point(self, out: np.ndarray) -> np.ndarray:
        """Where to price, given the master duals ``out``. Returns ``out`` itself (the
        same object) when there is nothing to smooth."""
        if self.center is None or self.method in ("none", "box_step", "bundle"):
            return out
        a = self.alpha
        if self.method == "wentges":
            # Doubling, not adding, the step to the master duals bounds the sequence by
            # log2(1 / (1 - alpha)) pricings.
            a = max(0.0, 1.0 - 2.0**self.mispriced * (1.0 - self.alpha))
        elif self.mispriced >= 10:
            a = 0.0
        if a <= 0.0 or np.array_equal(self.center, out):
            return out
        return a * self.center + (1.0 - a) * out

    def observe(self, point: np.ndarray, bound: float) -> bool:
        """Record the bound at ``point``; ``True`` when it moved the center."""
        if bound > self.best:
            self.best = bound
            self.center = point.copy()
            return True
        return False

    def misprice(self, point: np.ndarray) -> None:
        """No improving column at the master duals was found from ``point``."""
        self.mispriced += 1
        if self.method == "in_out":
            self.center = point.copy()

    def adapt(self, subgradient: np.ndarray, out: np.ndarray) -> None:
        """Adjust ``alpha`` (Pessoa et al. 2018): smooth less when the bound still rises
        from the separation point towards the master duals, more when it falls."""
        if self.method != "wentges" or self.center is None or self.mispriced:
            return
        slope = float(subgradient @ (out - self.center))
        if slope > 0:
            a = self.alpha
            self.alpha = a / 1.1 if a > 0.5 else max(0.0, a - 0.1 * (1.0 - a))
        else:
            # Not above the starting weight. Uncapped it ratchets up while the master duals
            # are far off (GAP 5x100: 1066 rounds without converging, 450 with the cap).
            self.alpha = min(self.alpha0, self.alpha + 0.1 * (1.0 - self.alpha))

    def add_rows(self, k: int) -> None:
        """``k`` rows were appended to the master; zero is a valid dual for each. The
        bound at the center does not change."""
        if self.center is not None and k:
            self.center = np.concatenate([self.center, np.zeros(k)])

    def make_box(self, rows: int) -> Box | None:
        """The box to build into the master, or ``None``."""
        if self.method != "box_step" or self.center is None or self.box_eps <= 0.0:
            return None
        return Box(self.center, self.box_width * np.maximum(1.0, np.abs(self.center)), self.box_eps)

    def shrink_box(self) -> None:
        """The master converged with the box still paying: ease the penalty."""
        self.box_eps = 0.0 if self.box_eps < 1e-3 else 0.1 * self.box_eps


def level_point(
    *,
    center: np.ndarray,
    best: float,
    top: float,
    c0: float,
    b: np.ndarray,
    sense: list[str],
    K: np.ndarray,
    A: np.ndarray,
    cost: np.ndarray,
    cls: np.ndarray,
    gamma: float = 0.5,
) -> np.ndarray | None:
    """``argmin |pi - center|`` over ``{pi : model(pi) >= best + gamma (top - best)}``.

    ``model(pi) = c0 + pi b + sum_g K_g min_p (cost_p - pi A_p)`` over the columns ``p``
    of class ``g`` (``A`` has one column per point, ``cls`` its class; ``-1`` for a ray or
    a static column, whose reduced cost must stay nonnegative). ``None`` when no QP engine
    is installed or the projection fails; the caller then prices at the master duals.
    """
    from discopt.solvers import SolveStatus
    from discopt.solvers.lp_backend import get_qp_solver

    try:
        qp = get_qp_solver()
    except ImportError:
        return None
    m, G = b.size, K.size
    n = m + G
    # theta_g + pi A_p <= cost_p ; pi b + K theta >= level - c0
    T = np.zeros((A.shape[1], G))
    pts = np.flatnonzero(cls >= 0)
    T[pts, cls[pts]] = 1.0
    A_ub = np.vstack([np.hstack([A.T, T]), -np.concatenate([b, K])[None, :]])
    level = best + gamma * (top - best)
    b_ub = np.concatenate([cost, [-(level - c0)]])
    Q = np.zeros((n, n))
    Q[np.arange(m), np.arange(m)] = 2.0
    c = np.concatenate([-2.0 * center, np.zeros(G)])
    big = 1e20
    bounds = [
        (0.0, big) if s == ">=" else ((-big, 0.0) if s == "<=" else (-big, big)) for s in sense
    ] + [(-big, big)] * G
    res = qp(Q, c, A_ub=A_ub, b_ub=b_ub, bounds=bounds)
    if res.status != SolveStatus.OPTIMAL or res.x is None:
        logger.debug("level projection ended with %s; pricing at the master duals", res.status)
        return None
    return np.asarray(res.x[:m], dtype=np.float64)


__all__ = ["Box", "Stabilizer", "level_point"]
