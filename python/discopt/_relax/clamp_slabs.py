"""Clamp-and-slab cover of an open box for the native spatial kernel (#2422).

The kernel producer (:func:`discopt._relax.spatial_producer.build_spatial_kernel_spec`)
declines a box with an infinite original bound: it cannot build an envelope on an open
column. For some of those models the open box is only a technicality -- the producer
accepts the same model at any finite box, and the kernel solves it there many times
faster than the Python tree (#2422 measurement: ``elf`` 6.2 s vs 39.8 s on the same
clamped box).

Clamping the box at ``+-C`` and solving only the clamped part is unsound by itself: it
drops the region outside ``C``. This module supplies the missing half. The original box
``B`` is covered by the clamped box ``B_C`` and one *slab* per open side,

* ``{x in B : x_j >= C_j^+}`` for each column ``j`` with ``ub_j = +inf``,
* ``{x in B : x_j <= C_j^-}`` for each column ``j`` with ``lb_j = -inf``,

so ``min_B f = min(min_{B_C} f, min_s min_{slab_s} f)``. Each slab is bounded below by
the uniform relaxation LP over the slab box (a valid outer approximation; open sides
stay open in it), solved by :meth:`MilpRelaxationModel.solve`, whose ``bound`` is the
rigorous dual bound. An ``infeasible`` slab counts only with a verified Farkas ray.

The caller accepts the clamped kernel run only when every slab floor is ``>=`` the
kernel's own dual bound ``b_K``: then ``min_B f >= min(b_K, L*) = b_K``, so the
kernel's reported bound, incumbent (feasible in ``B_C`` hence in ``B``) and any
certificate between them hold for the original box unchanged. Otherwise the caller
discards the run.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

#: The clamp half-width. Measured (#2422, ``scripts/issue2422_bound_inference_probe.py
#: --mode ceiling``): every instance the producer accepts at some finite box among the
#: 50 open-box declines is accepted at ``C = 1e3``, and at that width all 27 open sides
#: of ``elf`` are pruned by one root LP each. Not a tolerance: any finite ``C`` is
#: sound, it only decides how much of the box the kernel searches.
CLAMP_HALF_WIDTH = 1e3

#: The most open sides the cover will price. Each side costs one relaxation build and
#: one LP; ``maxmineig2`` has 288 and spends 6.9 s on them, with 72 not prunable.
MAX_OPEN_SIDES = 64


def open_sides(lb: np.ndarray, ub: np.ndarray) -> list[tuple[int, str]]:
    """``(column, "lo" | "hi")`` for every infinite side of ``[lb, ub]``."""
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    lo = [(int(j), "lo") for j in np.flatnonzero(~np.isfinite(lb))]
    hi = [(int(j), "hi") for j in np.flatnonzero(~np.isfinite(ub))]
    return lo + hi


def clamped_box(
    lb: np.ndarray, ub: np.ndarray, half_width: float = CLAMP_HALF_WIDTH
) -> tuple[np.ndarray, np.ndarray]:
    """``[lb, ub]`` with every infinite side replaced by a finite one.

    An open side becomes ``+-half_width``, moved out to ``half_width`` past the other
    side when that side is already beyond it, so the clamped interval is never empty.
    """
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    lb_c = np.where(np.isfinite(lb), lb, np.minimum(-half_width, ub - half_width))
    ub_c = np.where(np.isfinite(ub), ub, np.maximum(half_width, lb_c + half_width))
    if not (np.all(np.isfinite(lb_c)) and np.all(np.isfinite(ub_c))):
        raise ValueError("clamped_box: a side is still open (both sides infinite and NaN?)")
    return lb_c, ub_c


def slab_box(
    lb: np.ndarray,
    ub: np.ndarray,
    lb_c: np.ndarray,
    ub_c: np.ndarray,
    col: int,
    side: str,
) -> tuple[np.ndarray, np.ndarray]:
    """The part of ``[lb, ub]`` beyond the clamp on ``(col, side)``.

    The slab shares the clamp face with ``[lb_c, ub_c]`` (closed on both), so the
    clamped box and the slabs together cover ``[lb, ub]``.
    """
    lo = np.array(lb, dtype=np.float64)
    hi = np.array(ub, dtype=np.float64)
    if side == "hi":
        lo[col] = ub_c[col]
    elif side == "lo":
        hi[col] = lb_c[col]
    else:
        raise ValueError(f"slab_box: side must be 'lo' or 'hi', got {side!r}")
    return lo, hi


def relaxation_floor(
    model, lb: np.ndarray, ub: np.ndarray, *, time_limit: Optional[float] = None
) -> Optional[float]:
    """Rigorous lower bound on ``model``'s objective over ``[lb, ub]``, or ``None``.

    Internal (minimised, offset-inclusive) units, i.e. ``objective_sense_sign(model)``
    times the model objective. ``+inf`` when the relaxation LP is infeasible with a
    verified Farkas certificate. ``None`` when there is no valid bound: the objective
    has no valid linear underestimator over this box, the LP ended without a certified
    verdict, or an ``infeasible`` verdict is not Farkas-certified.
    """
    from discopt._relax.uniform_relax import build_uniform_relaxation

    rel = build_uniform_relaxation(
        model,
        box=(np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)),
        skip_separable_floor=True,
        skip_convex_lift=True,
    ).model
    if not rel._objective_bound_valid:
        return None
    res = rel.solve(time_limit=time_limit, backend="simplex")
    if res.status == "infeasible":
        return float("inf") if res.farkas_certified else None
    if res.status != "optimal" or res.bound is None or not np.isfinite(res.bound):
        return None
    return float(res.bound)


def slab_floor(
    model,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    screen: Optional[float] = None,
    deadline: Optional[float] = None,
    half_width: float = CLAMP_HALF_WIDTH,
    stats=None,
) -> Optional[float]:
    """``min`` of the slab floors of ``[lb, ub]``, or ``None`` when the cover cannot help.

    ``None`` when there is no open side, more than :data:`MAX_OPEN_SIDES`, a slab with
    no rigorous floor, a floor below ``screen`` (the caller's clamped-box root floor:
    the kernel's bound can never rise past a slab below it, so the cover can never be
    accepted), or the deadline passes. Stops at the first such slab.
    """
    sides = open_sides(lb, ub)
    if not sides or len(sides) > MAX_OPEN_SIDES:
        return None
    lb_c, ub_c = clamped_box(lb, ub, half_width)
    floor = float("inf")
    for col, side in sides:
        if deadline is not None and time.perf_counter() >= deadline:
            if stats is not None:
                stats["slab_deadline"] += 1
            return None
        lo, hi = slab_box(lb, ub, lb_c, ub_c, col, side)
        left = None if deadline is None else max(0.0, deadline - time.perf_counter())
        f = relaxation_floor(model, lo, hi, time_limit=left)
        if stats is not None:
            stats["slab_lp"] += 1
        if f is None or (screen is not None and f < screen):
            if stats is not None:
                stats["slab_unprovable"] += 1
            return None
        floor = min(floor, f)
    return floor
