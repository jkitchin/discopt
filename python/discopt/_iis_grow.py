"""A small infeasible set of rows, built up instead of filtered down.

The deletion filter (:mod:`discopt._iis_milp`) starts from the whole model, so its
first proofs, its confirmations and every probe cost what the whole model costs. On a
model with 10^4-10^5 rows the budget goes to those solves, and the answer is most of
the model.

:func:`grow_rows` works from the other end. It holds no rows at first, solves, adds
the rows the solution violates most, and solves again, until the rows held are
infeasible. Every column touched keeps its box and integrality throughout. It then
repeats the search inside the set it found, from other starting points, because the
first set holds many rows that were only needed along the way.

The result is a *candidate*. Its infeasibility rests on one presolve-on solve, so the
caller must prove it as it proves any other set (``_milp_iis_arrays`` does, with both
presolve configurations).
"""

from __future__ import annotations

import math
import time
from typing import Any, Optional

import numpy as np

from discopt._iis_backend import INFEASIBLE, OPTIMAL, UNBOUNDED_OR_INFEASIBLE, make_backend

_INF = 1e20

#: Rows added per round: this fraction of the rows held, at least ``_MIN_ADD``.
#: Geometric growth bounds the number of solves by O(log m) once rows accumulate.
_ADD_FRACTION = 0.25
_MIN_ADD = 50
#: A row counts as violated beyond this, relative to its scale (:func:`_row_scale`).
_VIOLATION_TOL = 1e-7
#: Searches run in all: the first over every row, the others each inside the last set.
_MAX_SEARCHES = 6
#: The shrinking searches stop once one removes less than this fraction of the rows
#: (but not before ``_MIN_SHRINKS`` of them ran: the starting point matters).
_MIN_GAIN = 0.02
_MIN_SHRINKS = 2
#: A shrinking search gets at most this many times what the first search took, and at
#: least ``_SHRINK_MIN_S``, so that one hard solve does not use up the stage. Not
#: tighter: at twice the first search's time (10 s minimum) the searches on MIPcc27
#: public model 15 were cut off just before they ended, and it kept 2949 rows.
_SHRINK_FACTOR = 5.0
_SHRINK_MIN_S = 60.0


def _row_scale(A: Any) -> np.ndarray:
    """Euclidean norm of each row (1 for an empty row), so that a violation is the
    distance from the point to the row's hyperplane."""
    s = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    return np.asarray(np.where(s > 0, s, 1.0), dtype=np.float64)


def _start(k: int, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Starting point of search ``k``: the box point nearest 0, then, alternately, a
    random integral point of the box and the upper bounds. Seeded by ``k``."""
    x = np.clip(0.0, lb, ub)
    box = (lb > -_INF) & (ub < _INF)
    if k % 2 == 1:
        w = np.random.default_rng(k).random(lb.size)
        x[box] = np.round(lb[box] + w[box] * (ub[box] - lb[box]))
    elif k:
        x[box] = ub[box]
    return np.asarray(x, dtype=np.float64)


def _search(
    A: Any,
    scale: np.ndarray,
    row_lo: np.ndarray,
    row_hi: np.ndarray,
    col_lb: np.ndarray,
    col_ub: np.ndarray,
    is_int: np.ndarray,
    pool: np.ndarray,
    x: np.ndarray,
    engine: str,
    stop: float,
) -> Optional[np.ndarray]:
    """Rows of ``pool`` that one solve found infeasible together, or ``None``: the
    point reached satisfies all of ``pool``, or a solve was not decided by ``stop``."""
    held = np.zeros(row_lo.size, dtype=bool)
    outside = np.ones(row_lo.size, dtype=bool)
    outside[pool] = False
    while time.perf_counter() < stop:
        act = A @ x
        viol = np.maximum(np.maximum(row_lo - act, act - row_hi), 0.0) / scale
        # A held row is met up to the solver's tolerance: never add it twice, so
        # every round adds a row and the loop ends.
        viol[held | outside] = 0.0
        bad = np.flatnonzero(viol > _VIOLATION_TOL)
        if bad.size == 0:
            return None
        take = max(_MIN_ADD, int(_ADD_FRACTION * np.count_nonzero(held)))
        held[bad[np.argsort(-viol[bad], kind="stable")[:take]]] = True
        rows = np.flatnonzero(held)
        sub = A[rows]
        cols = np.unique(sub.indices)
        if cols.size == 0:
            return rows  # only empty rows, and they are violated
        be = make_backend(
            engine,
            sub[:, cols],
            row_lo[rows],
            row_hi[rows],
            col_lb[cols],
            col_ub[cols],
            is_int[cols],
        )
        status = be.run("choose", stop)
        # The objective is zero, so "unbounded or infeasible" means infeasible.
        if status in (INFEASIBLE, UNBOUNDED_OR_INFEASIBLE):
            return rows
        if status != OPTIMAL:
            return None
        v = be.point()
        x = x.copy()
        x[cols] = np.where(is_int[cols], np.round(v), v)
    return None


def grow_rows(arrays: tuple, engine: str, stop: float) -> Optional[list[int]]:
    """Constraint ids whose rows, with the boxes and integralities of the columns they
    touch, a presolve-on solve proved infeasible; ``None`` if no such set was found by
    ``stop`` (a ``time.perf_counter()`` instant). A constraint of several rows is kept
    whole. ``arrays`` is as in :func:`discopt._iis_milp.milp_iis_arrays`."""
    A, row_lo, row_hi, row_groups, col_lb, col_ub, is_int = arrays
    A = A.tocsr()
    row_lo = np.where(row_lo <= -_INF, -math.inf, row_lo)
    row_hi = np.where(row_hi >= _INF, math.inf, row_hi)
    owner = np.full(row_lo.size, -1, dtype=np.int64)
    ids = sorted(row_groups)
    for k, ci in enumerate(ids):
        owner[np.asarray(row_groups[ci], dtype=np.int64)] = k
    pool = np.flatnonzero(owner >= 0)
    scale = _row_scale(A) if pool.size else np.ones(0)
    found: Optional[np.ndarray] = None
    first_s = 0.0
    for k in range(_MAX_SEARCHES):
        t0 = time.perf_counter()
        if t0 >= stop:
            break
        limit = stop
        if found is not None:
            limit = min(stop, t0 + max(_SHRINK_FACTOR * first_s, _SHRINK_MIN_S))
        rows = _search(
            A,
            scale,
            row_lo,
            row_hi,
            col_lb,
            col_ub,
            is_int,
            pool,
            _start(k, col_lb, col_ub),
            engine,
            limit,
        )
        if found is None:
            if rows is None:
                return None  # a point satisfying every row, or out of time
            found = pool = rows
            first_s = time.perf_counter() - t0
            continue
        gained = rows is not None and rows.size <= (1.0 - _MIN_GAIN) * found.size
        if rows is not None and rows.size < found.size:
            found = pool = rows
        if not gained and k >= _MIN_SHRINKS:
            break
    if found is None:
        return None
    return [ids[k] for k in np.unique(owner[found])]


def restrict(arrays: tuple, cons: list[int]) -> tuple[tuple, np.ndarray]:
    """``arrays`` with only the rows of ``cons`` and the columns they touch, and those
    columns' original indices. Constraint ids are unchanged. Whatever is infeasible in
    the result is infeasible in the original: it is a subset of its elements."""
    A, row_lo, row_hi, row_groups, col_lb, col_ub, is_int = arrays
    rows = [np.asarray(row_groups[ci], dtype=np.int64).ravel() for ci in cons]
    sizes = np.cumsum([0] + [r.size for r in rows])
    groups = {ci: np.arange(sizes[k], sizes[k + 1]) for k, ci in enumerate(cons)}
    flat = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    sub = A.tocsr()[flat]
    cols = np.unique(sub.indices).astype(np.int64)
    return (
        sub[:, cols],
        row_lo[flat],
        row_hi[flat],
        groups,
        col_lb[cols],
        col_ub[cols],
        is_int[cols],
    ), cols


def lift_key(key: tuple, cols: np.ndarray) -> tuple:
    """A certificate key of the restricted model in the original's indices."""
    if key[0] == "constraint":
        return key
    return (key[0], int(cols[key[1]]), *key[2:])


def lift_point(x: np.ndarray, cols: np.ndarray, col_lb: np.ndarray, col_ub: np.ndarray) -> Any:
    """A point of the restricted model as one of the original: every other column is
    in no kept row and sits at its box point nearest 0."""
    out = np.clip(0.0, col_lb, col_ub)
    out[cols] = x
    return out
