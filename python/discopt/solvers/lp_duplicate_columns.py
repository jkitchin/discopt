"""Exact duplicate columns of a standard-form LP, solved on one representative (#2684).

Two columns of ``A x = b, xl <= x <= xu`` are *duplicates* when they have the same
entries in the same rows and the same box. For a minimisation the cheaper one dominates:
any point that puts weight on the dearer column can move that weight onto the cheaper
one without leaving the rows and without raising the cost, **unless the cheaper column's
upper bound stops it**. So the dearer columns are fixed at their lower bound, the LP is
solved over what remains, and the answer is checked on the full LP: the lifted point is
feasible by construction, and the dual is optimal for the full LP exactly when every
fixed column prices out (``d_k = c_k - a_kᵀy >= 0``). A column that does not price out
is the upper-bound case; it goes back into the LP and the reduced LP is solved again.
Each round puts back at least one column, so the loop ends, at worst at the full LP.

Why discopt does this rather than leave it to HiGHS: HiGHS's presolve has the same
reduction (``detectParallelRowsAndCols``), and on wide LPs with many duplicate columns
it is where the whole solve goes. Measured on the OR-Library set-partitioning LPs
(highspy 1.16.1, threads=1): ``sppnw04`` (36 x 87,482) 10.3 s with presolve, 0.17 s
without, 0.44 s with only that rule switched off; removing the exact duplicates first
(87,482 -> 46,190 columns) and leaving presolve on: 0.27 s. Same picture on
``sppnw16/nw17/us03`` (13.9 / 14.7 / 24.6 s -> 1.8 / 0.45 / 0.63 s). The rule also
runs past HiGHS's ``time_limit`` (us03 with ``time_limit=3``: 5.1 s), which is how a
1M-column LP overran a 120 s limit by 70 s. HiGHS keeps a duplicate pair whose
dominance it cannot prove from *strictly* implied bounds (needed for its dual postsolve),
and every later column in that hash bucket is compared against it again. Pricing the
fixed columns afterwards needs no implied bound at all.

Nothing returned here is a certificate: :func:`~discopt.solvers.lp_milp_highs.solve_lp_std`
checks the lifted point, the NS bound of the dual and any ray against the full ``sf``,
as it does for an unreduced solve.
"""

from __future__ import annotations

import dataclasses
import os
import time
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp

from discopt.solvers.lp_std_engine import LpRaw

#: A fixed column whose reduced cost is below ``-PRICING_TOL`` goes back into the LP.
#: The dual feasibility tolerance ``solve_lp_std`` asks HiGHS for, so a fixed column is
#: held to the same test as the columns HiGHS priced itself. Not a soundness constant:
#: the NS bound over the full LP decides certification whatever this is.
PRICING_TOL = 1e-7

#: Process-wide counts, for panels that must show the reduction ran (CLAUDE.md §6):
#: ``calls`` (a presolved pass was offered to it), ``reduced`` (it found duplicates and
#: solved without them), ``lifted`` (it returned a lifted optimal answer),
#: ``priced_back`` (fixed columns put back), ``full_resolve`` (fell back to the full LP).
DUP_COLS_STATS: dict[str, int] = {
    "calls": 0,
    "reduced": 0,
    "lifted": 0,
    "priced_back": 0,
    "full_resolve": 0,
}


def enabled() -> bool:
    """``DISCOPT_LP_DUPLICATE_COLUMNS`` (default ON; ``=0`` opts out)."""
    return os.environ.get("DISCOPT_LP_DUPLICATE_COLUMNS", "1") != "0"


def _mix(h: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser, elementwise on ``uint64`` (wrapping arithmetic)."""
    with np.errstate(over="ignore"):
        h = h ^ (h >> np.uint64(30))
        h = h * np.uint64(0xBF58476D1CE4E5B9)
        h = h ^ (h >> np.uint64(27))
        h = h * np.uint64(0x94D049BB133111EB)
        h = h ^ (h >> np.uint64(31))
    return h


def duplicate_columns(sf: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(dup, rep)``: the columns of ``sf`` to fix at their lower bound, and for each
    the column it duplicates.

    ``rep[k]`` has exactly the same entries (row indices and values, bit for bit) and
    the same ``xl``/``xu`` as ``dup[k]``, a cost no higher, and is never itself in
    ``dup``. Only columns with at least one entry and a finite lower bound below the
    read-back limit take part: fixing at ``-inf`` is not a point, and a sentinel-sized
    bound would put ~1e20 into the shifted right-hand side.
    """
    from discopt.solvers.lp_milp_highs import READBACK_LIMIT

    A = sf.A
    n = sf.n
    if n < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    indptr = np.asarray(A.indptr, dtype=np.int64)
    nnz = np.diff(indptr)
    xl = np.asarray(sf.xl, dtype=np.float64)
    xu = np.asarray(sf.xu, dtype=np.float64)
    eligible = (nnz > 0) & np.isfinite(xl) & (np.abs(xl) < READBACK_LIMIT)
    if np.count_nonzero(eligible) < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)

    # An order-independent hash of each column's (row, value) entries, then mixed with
    # its length and box. Collisions are harmless: every pair is compared exactly below.
    vbits = np.ascontiguousarray(A.data, dtype=np.float64).view(np.uint64)
    rows = np.asarray(A.indices, dtype=np.uint64)
    with np.errstate(over="ignore"):
        eh = _mix(_mix(rows + np.uint64(0x9E3779B97F4A7C15)) ^ vbits)
        cs = np.zeros(eh.size + 1, dtype=np.uint64)
        np.cumsum(eh, dtype=np.uint64, out=cs[1:])
        h = cs[indptr[1:]] - cs[indptr[:-1]]
        h = _mix(h ^ _mix(nnz.astype(np.uint64)))
        h = _mix(h ^ np.ascontiguousarray(xl).view(np.uint64))
        h = _mix(h ^ np.ascontiguousarray(xu).view(np.uint64))

    cand = np.flatnonzero(eligible)
    c = np.asarray(sf.c, dtype=np.float64)
    # Within one hash value, cheapest first and lowest index on a tie: the head of each
    # run is the representative the others are compared with.
    order = cand[np.lexsort((cand, c[cand], h[cand]))]
    hs = h[order]
    head_pos = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
    run_len = np.diff(np.r_[head_pos, hs.size])
    member = np.flatnonzero(np.repeat(run_len, run_len) > 1)
    if member.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    head_of = np.repeat(order[head_pos], run_len)
    j = order[member]
    r = head_of[member]
    pair = j != r
    j, r = j[pair], r[pair]

    # Exact comparison: same length, same box, then entry by entry.
    ok = (nnz[j] == nnz[r]) & (xl[j] == xl[r]) & (xu[j] == xu[r])
    j, r = j[ok], r[ok]
    if j.size:
        # np.repeat counts must be np.intp, int32 on wasm32 (#2295).
        lens = nnz[j].astype(np.intp, copy=False)
        offs = np.arange(int(lens.sum()), dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
        pj = np.repeat(indptr[j], lens) + offs
        pr = np.repeat(indptr[r], lens) + offs
        same = (A.indices[pj] == A.indices[pr]) & (vbits[pj] == vbits[pr])
        bad = np.zeros(j.size, dtype=bool)
        np.logical_or.at(bad, np.repeat(np.arange(j.size), lens), ~same)
        j, r = j[~bad], r[~bad]
    return j.astype(np.int64), r.astype(np.int64)


def _reduced(sf: Any, active: np.ndarray) -> Any:
    """``sf`` over the ``active`` columns, the others fixed at their lower bound."""
    fixed = np.flatnonzero(~active)
    b = np.asarray(sf.b, dtype=np.float64)
    obj_const = float(sf.obj_const)
    if fixed.size:
        xf = sf.xl[fixed]
        nz = xf != 0.0
        if nz.any():
            b = b - sf.A[:, fixed[nz]] @ xf[nz]
            obj_const += float(sf.c[fixed[nz]] @ xf[nz])
    return dataclasses.replace(
        sf,
        c=np.ascontiguousarray(sf.c[active]),
        A=sp.csc_matrix(sf.A[:, active]),
        b=b,
        xl=np.ascontiguousarray(sf.xl[active]),
        xu=np.ascontiguousarray(sf.xu[active]),
        obj_const=obj_const,
        int_idx=np.zeros(0, dtype=np.int64),
    )


def solve(
    eng: Any,
    sf: Any,
    *,
    time_limit: Optional[float],
    presolve: Optional[bool],
    tight_tolerances: bool,
    stats: dict[str, float],
) -> LpRaw:
    """``eng.solve(sf, ...)``, run on ``sf`` without its dominated duplicate columns.

    Returns an :class:`LpRaw` for the FULL ``sf``. Only an ``optimal`` reduced answer is
    lifted, and only once every fixed column prices out. Any other reduced status
    (infeasible, unbounded, undecided, a pass error) re-solves the full ``sf``: fixing
    columns can make a feasible LP infeasible when a representative's upper bound
    binds. A time or iteration limit, or an engine run error, is returned as is; the
    caller then does what it does for an unreduced run (for a run error, a
    presolve-free solve of the full ``sf``). Anything returned for a non-optimal
    status describes the reduced LP and carries no point.
    """
    t0 = time.perf_counter()

    def rem() -> Optional[float]:
        return None if time_limit is None else float(time_limit) - (time.perf_counter() - t0)

    def full() -> LpRaw:
        out: LpRaw = eng.solve(
            sf, time_limit=rem(), presolve=presolve, tight_tolerances=tight_tolerances
        )
        return out

    DUP_COLS_STATS["calls"] += 1
    dup, _rep = duplicate_columns(sf)
    if dup.size == 0:
        return full()
    DUP_COLS_STATS["reduced"] += 1
    stats["lp/dup_cols_found"] = float(dup.size)
    active = np.ones(sf.n, dtype=bool)
    active[dup] = False
    iters = 0.0
    rounds = 0
    while True:
        left = rem()
        if left is not None and left <= 0.0:
            return LpRaw("time_limit", "dup_cols:time_limit", iters=iters)
        rounds += 1
        red = _reduced(sf, active)
        raw: LpRaw = eng.solve(
            red, time_limit=rem(), presolve=presolve, tight_tolerances=tight_tolerances
        )
        iters += raw.iters
        stats["lp/dup_cols_rounds"] = float(rounds)
        if raw.status in ("time_limit", "iteration_limit") or raw.run_error:
            # A run error is not a verdict on the LP (#2187): ``solve_lp_std``'s next
            # step is a presolve-free solve of the FULL ``sf``, which this skips.
            raw.iters = iters
            return raw
        if raw.status != "optimal" or raw.pass_error:
            stats["lp/dup_cols_full_resolve"] = 1.0
            DUP_COLS_STATS["full_resolve"] += 1
            out = full()
            out.iters += iters
            return out
        assert raw.x is not None and raw.y is not None
        fixed = np.flatnonzero(~active)
        y = np.asarray(raw.y, dtype=np.float64)
        d_fixed = sf.c[fixed] - sf.A[:, fixed].T @ y
        back = fixed[d_fixed < -PRICING_TOL]
        if back.size == 0:
            x = np.array(sf.xl, dtype=np.float64)
            x[active] = raw.x
            rc = np.empty(sf.n, dtype=np.float64)
            rc[fixed] = d_fixed
            rc[active] = sf.c[active] - sf.A[:, active].T @ y if raw.rc is None else raw.rc
            stats["lp/dup_cols_fixed"] = float(fixed.size)
            DUP_COLS_STATS["lifted"] += 1
            return LpRaw(
                "optimal",
                raw.name,
                x=x,
                y=y,
                rc=rc,
                iters=iters,
                pass_warning=raw.pass_warning,
                version=raw.version,
            )
        stats["lp/dup_cols_priced_back"] = stats.get("lp/dup_cols_priced_back", 0.0) + back.size
        DUP_COLS_STATS["priced_back"] += int(back.size)
        active[back] = True
