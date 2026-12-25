"""A finite box around the sublevel set ``{x feasible : f(x) <= U}`` (#2610).

The native spatial kernel's producer needs finite factor bounds, and a model with a
free variable often has none *in its feasible set* (``ex7_3_4``: ``|x0 - 10| <= t``
with ``t`` the free objective). Once a feasible value ``U`` is known, only the points
with ``f(x) <= U`` matter: everything else is no better than the incumbent. That set is
frequently bounded although the feasible set is not.

:func:`sublevel_box` returns a box containing every feasible ``x`` of the input box with
``f(x) <= cutoff``. If the kernel then proves a lower bound ``b`` on that box, the
input box satisfies ``min f >= min(b, cutoff)``: a point outside it has ``f > cutoff``.
The caller applies that ``min``; nothing here is a bound by itself.

Every step only removes points that are infeasible or have ``f > cutoff``:

* FBBT and the linear-subsystem LPs with the cutoff as a row, and forward propagation
  through equality-defined columns (existing passes, unchanged);
* the separable minorant ``f >= d + sum_i q_i(x_i)`` of ``separable_poly_bound``: a tail
  ``x_i >= C`` is removed when ``d + min_tail q_i + sum_{j != i} min q_j > cutoff``;
* a tail ``x_i >= C`` whose uniform-relaxation LP floor (``clamp_slabs``) exceeds the
  cutoff, or which the cutoff passes above prove empty.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from discopt._relax.clamp_slabs import MAX_OPEN_SIDES, open_sides, relaxation_floor

#: Rounds of the cheap propagation loop. It stops as soon as a round closes no side.
_MAX_ROUNDS = 6
#: Tail positions tried by the separable rule, smallest first, relative to the finite
#: end (or to 0). Any position is sound; a smaller one gives a tighter box.
_TAIL_STEPS = tuple(2.0**k for k in range(0, 41))
#: Tail positions tried by the slab rule (one relaxation LP each). 1e3 is
#: ``clamp_slabs.CLAMP_HALF_WIDTH``, the width the #2422 measurement settled on.
_SLAB_STEPS = (1e3, 1e5)
#: Slab LPs one model may cost. Of the open-box MINLPLib models, those whose box the
#: slab rule closed took at most 3; those it could not close took up to 48.
_MAX_SLAB_LPS = 12


class SublevelSetEmpty(Exception):
    """No point of the box is feasible with ``f <= cutoff``.

    With a cutoff at or above a verified feasible value this contradicts that point (up
    to its feasibility tolerance), so it is never evidence that the model is infeasible:
    the caller drops the box.
    """


def _tail(lo: float, hi: float, side: str, step: float) -> tuple[float, float, float]:
    """``(C, tail_lo, tail_hi)`` for the part of ``[lo, hi]`` beyond ``C``."""
    if side == "hi":
        c = max(step, lo + step) if math.isfinite(lo) else step
        return c, c, hi
    c = min(-step, hi - step) if math.isfinite(hi) else -step
    return c, lo, c


def _separable_pass(model, lb: np.ndarray, ub: np.ndarray, cutoff: float, negate: bool) -> int:
    """Close open sides with the separable minorant; returns how many it closed."""
    from discopt._relax._directed import add_down
    from discopt._relax.separable_poly_bound import _univariate_min, float_minorant

    st = float_minorant(model, -1.0 if negate else 1.0, lb, ub)
    if st is None:
        return 0
    const, uni = st
    mins = {i: _univariate_min(list(q), float(lb[i]), float(ub[i])) for i, q in uni.items()}
    closed = 0
    for col, side in open_sides(lb, ub):
        q = uni.get(col)
        if q is None:
            continue
        rest = float(const)
        for j, m in mins.items():
            if j != col:
                rest = add_down(rest, m) if math.isfinite(m) else -math.inf
        if not math.isfinite(rest):
            continue
        for step in _TAIL_STEPS:
            c, t_lo, t_hi = _tail(float(lb[col]), float(ub[col]), side, step)
            m = _univariate_min(list(q), t_lo, t_hi)
            if math.isfinite(m) and add_down(rest, m) > cutoff:
                if side == "hi":
                    ub[col] = c
                else:
                    lb[col] = c
                closed += 1
                break
    return closed


def _propagate(
    model, lb: np.ndarray, ub: np.ndarray, cutoff: float, negate: bool, deadline: Optional[float]
) -> tuple[np.ndarray, np.ndarray, bool]:
    """The cheap cutoff passes to a fixpoint: ``(lb, ub, empty)``."""
    from discopt._relax.obbt import bootstrap_finite_bounds, propagate_equality_defined_bounds
    from discopt._relax.root_reduce import _stage_fbbt_with_cutoff

    for _ in range(_MAX_ROUNDS):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        before = len(open_sides(lb, ub))
        lb, ub, _, empty = _stage_fbbt_with_cutoff(
            model, lb, ub, cutoff, max_iter=20, tol=1e-8, report_empty=True
        )
        if empty:
            return lb, ub, True
        if before:
            _separable_pass(model, lb, ub, cutoff, negate)
            lb, ub, _, _ = bootstrap_finite_bounds(
                model, lb, ub, deadline=deadline, incumbent_cutoff=cutoff
            )
            lb, ub, _ = propagate_equality_defined_bounds(model, lb, ub)
        if np.any(lb > ub):
            return lb, ub, bool(np.any(lb > ub + 1e-9 * np.maximum(1.0, np.abs(ub))))
        left = len(open_sides(lb, ub))
        if left == 0 or left == before:
            break
    return lb, ub, False


def _close_open_sides(
    model, lb: np.ndarray, ub: np.ndarray, cutoff: float, deadline: Optional[float], stats
) -> tuple[np.ndarray, np.ndarray]:
    """The sublevel box of one model: the cheap passes, then the slab rule per side."""
    from discopt.modeling.core import objective_sense_sign

    negate = objective_sense_sign(model) < 0
    lb, ub, empty = _propagate(model, lb, ub, cutoff, negate, deadline)
    if empty:
        raise SublevelSetEmpty
    refused: set[tuple[int, str]] = set()
    lps = 0
    while True:
        sides = [s for s in open_sides(lb, ub) if s not in refused]
        if not sides or len(sides) > MAX_OPEN_SIDES:
            return lb, ub
        for col, side in sides:
            clamp = None
            for step in _SLAB_STEPS:
                if lps >= _MAX_SLAB_LPS or (
                    deadline is not None and time.perf_counter() >= deadline
                ):
                    return lb, ub
                c, t_lo, t_hi = _tail(float(lb[col]), float(ub[col]), side, step)
                s_lb, s_ub = lb.copy(), ub.copy()
                s_lb[col], s_ub[col] = t_lo, t_hi
                s_lb, s_ub, gone = _propagate(model, s_lb, s_ub, cutoff, negate, deadline)
                if not gone:
                    left = None if deadline is None else max(0.0, deadline - time.perf_counter())
                    floor = relaxation_floor(model, s_lb, s_ub, time_limit=left)
                    lps += 1
                    if stats is not None:
                        stats["slab_lp"] += 1
                    gone = floor is not None and floor > cutoff
                if gone:
                    clamp = c
                    break
            if clamp is None:
                refused.add((col, side))
                continue
            (ub if side == "hi" else lb)[col] = clamp
            # A closed side can let the cheap passes close others, or make a refused
            # side provable: propagate and ask every open side again.
            lb, ub, empty = _propagate(model, lb, ub, cutoff, negate, deadline)
            if empty:
                raise SublevelSetEmpty
            refused.clear()
            break


def sublevel_box(
    model,
    lb: np.ndarray,
    ub: np.ndarray,
    cutoff: float,
    *,
    source=None,
    deadline: Optional[float] = None,
    stats=None,
) -> tuple[np.ndarray, np.ndarray]:
    """A box holding every feasible ``x`` in ``[lb, ub]`` with ``f(x) <= cutoff``.

    ``cutoff`` is in internal (minimised, offset-inclusive) units. ``source`` is
    ``(posed_model, n)`` when ``model`` is a reformulation whose first ``n`` columns are
    ``posed_model``'s: the posed model is asked first, because a reformulation can lose
    the structure that bounds it (``(x - 4)**2`` expanded to ``x*x - 8*x + 16`` has no
    linear floor over an open box). The box may still have open sides; the caller
    decides what to do then. Raises :class:`SublevelSetEmpty` when the set is proved
    empty.
    """
    lb = np.array(lb, dtype=np.float64)
    ub = np.array(ub, dtype=np.float64)
    if source is not None and source[0] is not model:
        posed, n = source[0], int(source[1])
        lb[:n], ub[:n] = _close_open_sides(
            posed, lb[:n].copy(), ub[:n].copy(), cutoff, deadline, stats
        )
    return _close_open_sides(model, lb, ub, cutoff, deadline, stats)
