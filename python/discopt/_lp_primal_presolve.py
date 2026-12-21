"""Primal-only presolve of an LP for bound probing (#2595).

The LP is ``rl <= A x <= ru, lo <= x <= hi``. Every reduction here keeps the
projection of the feasible set on every column, so the minimum and maximum of any
column over the reduced LP equal those over the original, whatever the objective.
That is what OBBT needs, and what a general presolve does not give: HiGHS's presolve
also makes dual reductions (dual fixing, dominated columns) that hold only for the
objective it was run with, and highspy does not expose which columns survive.

Reductions, repeated until a pass changes nothing:

* a column with ``lo == hi`` (within :data:`FIX_TOL`) is substituted by its value;
* an empty row is dropped (or proves the LP empty);
* a singleton row becomes a bound on its column;
* a row that holds for every point of the box is dropped;
* a doubleton equality ``a x + b y = c`` eliminates ``y = (c - a x) / b``: ``y``'s
  bounds become bounds on ``x`` and ``y`` is replaced in its other rows. The pivot
  ``|b|`` is at least ``1e-3 |a|``, so one substitution scales an error by at most
  ``1e3``.

Every original column ``j`` then is ``x_j = a[j] * xr[k[j]] + b[j]`` for a column
``k[j]`` of the reduced LP, or the constant ``b[j]`` when ``k[j] == -1``.

Measured on the gastrans582_cool12 kernel node LP at the FBBT box (15311 x 5243, 38788
nonzeros): 10362 x 3110 (25382) in 0.18 s; the minimum and maximum of 120 sampled
columns agreed with the original LP's to a relative 1e-9 (240 HiGHS solves), and the
same probes took 2.45 s of LP time against 4.48 s (``performance-plan.md`` section
184.8). Used by the LP dive's OBBT (``_lp_dive._obbt_round_reduced``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp

#: Relative width below which a column is taken as fixed at its midpoint.
FIX_TOL = 1e-10
#: Relative slack beyond which a row or a box is reported empty.
EMPTY_TOL = 1e-9
#: Smallest pivot of a doubleton elimination, relative to the other coefficient.
PIVOT_MIN = 1e-3


@dataclass
class ReducedLP:
    """The reduced LP and the map of every original column onto it."""

    A: sp.csc_matrix
    row_lo: np.ndarray
    row_hi: np.ndarray
    col_lo: np.ndarray
    col_hi: np.ndarray
    #: Reduced column of each original column, ``-1`` for a constant.
    k: np.ndarray
    #: ``x_j = a[j] * xr[k[j]] + b[j]``.
    a: np.ndarray
    b: np.ndarray
    stats: dict


def presolve(
    A: sp.spmatrix,
    row_lo: np.ndarray,
    row_hi: np.ndarray,
    col_lo: np.ndarray,
    col_hi: np.ndarray,
    max_passes: int = 20,
    deadline: Optional[float] = None,
) -> Optional[ReducedLP]:
    """The primal presolve of the LP; ``None`` when a reduction finds it empty or the
    ``deadline`` (``time.perf_counter()``) passes, so the caller uses the original.

    Infinite sides are ``-inf``/``+inf`` (not a sentinel).
    """
    A = sp.csr_matrix(A)
    m, n = A.shape
    rl = np.array(row_lo, dtype=np.float64)
    ru = np.array(row_hi, dtype=np.float64)
    lo = np.array(col_lo, dtype=np.float64)
    hi = np.array(col_hi, dtype=np.float64)
    ip, ix, dv = A.indptr, A.indices.tolist(), A.data.tolist()
    rows: list[dict] = []
    for i in range(m):
        r = {j: c for j, c in zip(ix[ip[i] : ip[i + 1]], dv[ip[i] : ip[i + 1]]) if c != 0.0}
        rows.append(r)
    cols: list[set] = [set() for _ in range(n)]
    for i, r in enumerate(rows):
        for j in r:
            cols[j].add(i)
    alive_r = np.ones(m, dtype=bool)
    alive_c = np.ones(n, dtype=bool)
    ref = np.arange(n)
    fa = np.ones(n)
    fb = np.zeros(n)
    fixed = np.zeros(n, dtype=bool)
    st = {"fixed": 0, "empty": 0, "singleton": 0, "redundant": 0, "doubleton": 0, "passes": 0}

    def drop_row(i: int) -> None:
        for j in rows[i]:
            cols[j].discard(i)
        rows[i] = {}
        alive_r[i] = False

    def fix(j: int, v: float) -> None:
        for i in cols[j]:
            c = rows[i].pop(j)
            rl[i] -= c * v
            ru[i] -= c * v
        cols[j] = set()
        alive_c[j] = False
        fixed[j] = True
        fa[j] = 0.0
        fb[j] = v
        st["fixed"] += 1

    def narrow(j: int, a: float, b: float) -> bool:
        """Intersect ``j``'s bounds with ``[a, b]``; fix it when they meet. ``False``
        when the bounds cross by more than :data:`EMPTY_TOL`."""
        if a > lo[j]:
            lo[j] = a
        if b < hi[j]:
            hi[j] = b
        scale = 1.0 + abs(lo[j]) + abs(hi[j])
        w = hi[j] - lo[j]
        if not w >= -EMPTY_TOL * scale:
            return False
        if w <= FIX_TOL * scale and np.isfinite(lo[j]) and np.isfinite(hi[j]):
            fix(j, 0.5 * (lo[j] + hi[j]))
        return True

    for j in range(n):
        if not narrow(j, -np.inf, np.inf):
            return None

    for p in range(max_passes):
        st["passes"] = p + 1
        changed = False
        for i in range(m):
            if deadline is not None and (i & 1023) == 0 and time.perf_counter() >= deadline:
                return None
            if not alive_r[i]:
                continue
            r = rows[i]
            lo_i, hi_i = rl[i], ru[i]
            if not r:
                if lo_i > EMPTY_TOL * (1.0 + abs(lo_i)) or hi_i < -EMPTY_TOL * (1.0 + abs(hi_i)):
                    return None
                alive_r[i] = False
                st["empty"] += 1
                changed = True
                continue
            if len(r) == 1:
                ((j, c),) = r.items()
                a, b = (lo_i / c, hi_i / c) if c > 0 else (hi_i / c, lo_i / c)
                drop_row(i)
                st["singleton"] += 1
                changed = True
                if not alive_c[j]:
                    continue
                if not narrow(j, a, b):
                    return None
                continue
            amin = amax = 0.0
            for j, c in r.items():
                if c > 0:
                    amin += c * lo[j]
                    amax += c * hi[j]
                else:
                    amin += c * hi[j]
                    amax += c * lo[j]
            tol_lo = EMPTY_TOL * (1.0 + abs(lo_i)) if np.isfinite(lo_i) else 0.0
            tol_hi = EMPTY_TOL * (1.0 + abs(hi_i)) if np.isfinite(hi_i) else 0.0
            if amin > hi_i + tol_hi or amax < lo_i - tol_lo:
                return None
            if amax <= hi_i and amin >= lo_i:
                drop_row(i)
                st["redundant"] += 1
                changed = True
                continue
            if len(r) == 2 and lo_i == hi_i:
                (j1, c1), (j2, c2) = r.items()
                if len(cols[j1]) <= len(cols[j2]):
                    y, b, x, a = j1, c1, j2, c2
                else:
                    y, b, x, a = j2, c2, j1, c1
                if abs(b) < PIVOT_MIN * abs(a):
                    y, b, x, a = x, a, y, b
                    if abs(b) < PIVOT_MIN * abs(a):
                        continue
                c0 = hi_i
                e1, e2 = c0 - b * lo[y], c0 - b * hi[y]
                s_lo, s_hi = min(e1, e2), max(e1, e2)
                xl, xu = (s_lo / a, s_hi / a) if a > 0 else (s_hi / a, s_lo / a)
                drop_row(i)
                for k in cols[y]:
                    d = rows[k].pop(y)
                    rl[k] -= d * c0 / b
                    ru[k] -= d * c0 / b
                    v = rows[k].get(x, 0.0) - d * a / b
                    if v == 0.0:
                        rows[k].pop(x, None)
                        cols[x].discard(k)
                    else:
                        rows[k][x] = v
                        cols[x].add(k)
                cols[y] = set()
                alive_c[y] = False
                ref[y] = x
                fa[y] = -a / b
                fb[y] = c0 / b
                st["doubleton"] += 1
                changed = True
                if not narrow(x, xl, xu):
                    return None
        if not changed:
            break

    kept = np.flatnonzero(alive_c)
    new_idx = -np.ones(n, dtype=np.int64)
    new_idx[kept] = np.arange(kept.size)
    K = -np.ones(n, dtype=np.int64)
    Am = np.zeros(n)
    Bm = np.zeros(n)
    done = np.zeros(n, dtype=bool)
    for j0 in range(n):
        if done[j0]:
            continue
        chain = []
        j = j0
        while not done[j] and not fixed[j] and ref[j] != j:
            chain.append(j)
            j = int(ref[j])
        if not done[j]:
            if fixed[j]:
                K[j], Am[j], Bm[j] = -1, 0.0, fb[j]
            else:
                K[j], Am[j], Bm[j] = new_idx[j], 1.0, 0.0
            done[j] = True
        k, a, b = int(K[j]), float(Am[j]), float(Bm[j])
        for t in reversed(chain):
            a, b = fa[t] * a, fa[t] * b + fb[t]
            if k < 0:
                a = 0.0
            K[t], Am[t], Bm[t], done[t] = k, a, b, True
    rk = np.flatnonzero(alive_r)
    R: list[int] = []
    C: list[int] = []
    V: list[float] = []
    for t, i in enumerate(rk.tolist()):
        for j, c in rows[i].items():
            R.append(t)
            C.append(int(new_idx[j]))
            V.append(c)
    Ar = sp.csc_matrix((V, (R, C)), shape=(rk.size, kept.size))
    Ar.sum_duplicates()
    Ar.sort_indices()
    st["rows"], st["cols"], st["nnz"] = int(rk.size), int(kept.size), int(Ar.nnz)
    return ReducedLP(Ar, rl[rk], ru[rk], lo[kept], hi[kept], K, Am, Bm, st)
