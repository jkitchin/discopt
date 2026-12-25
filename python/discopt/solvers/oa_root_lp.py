"""Cutting-plane rounds on the OA master's root LP relaxation (#2895).

The LP/NLP branch-and-bound route builds its master from the tangents at one point, the
continuous optimum, and separates the rest at tree nodes, two rounds per node. When the
model has many separately cut terms the first tree then starts far below the continuous
bound the terms imply: on ``squfl025-040`` at 110.7 of an optimum of 197.3, where
Kelley's loop :cite:p:`Kelley1960` on the same LP converges to 190.6 in 4 s. Every node
repeats part of that work. SCIP and HiGHS both separate the root LP to convergence
before they branch.

:func:`run_root_lp_rounds` is that loop on the in-house simplex: solve, ask the route's
separator for rows the optimum violates, append them, and re-solve dual-warm from the
previous basis. It proves nothing by itself and returns no bound to the caller's
certificate; the rows are the route's own valid cuts.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import scipy.sparse as sp

#: Open sides in the Rust LP layer.
_RUST_INF = 1e20
#: A round that raises the LP value by less than this, relative, is a stall.
_STALL_GAIN = 1e-4

SparseRow = tuple[np.ndarray, np.ndarray, float]


@dataclass
class RootLpResult:
    """What the loop did. ``x`` is the last LP optimum, or ``None`` if none was found."""

    x: Optional[np.ndarray] = None
    first_value: Optional[float] = None
    last_value: Optional[float] = None
    rounds: int = 0
    rows: int = 0
    exit: str = "rounds"
    wall_s: float = 0.0
    values: list[float] = field(default_factory=list)

    @property
    def gain(self) -> float:
        """Relative rise of the LP value over the loop."""
        if self.first_value is None or self.last_value is None:
            return 0.0
        return (self.last_value - self.first_value) / max(1.0, abs(self.last_value))


class _GrowingLp:
    """``min c.x, A_ub x <= b_ub, A_eq x == b_eq`` with rows appended between solves."""

    def __init__(self, master: Any) -> None:
        self.n = len(master.c)
        self.c = np.asarray(master.c, dtype=np.float64)
        parts, rhs, slack_ub = [], [], []
        for A, b, hi in (
            (master.A_ub, master.b_ub, _RUST_INF),
            (master.A_eq, master.b_eq, 0.0),
        ):
            if A is not None and b is not None and A.shape[0]:
                parts.append(sp.csr_matrix(A))
                rhs.append(np.asarray(b, dtype=np.float64))
                slack_ub.append(np.full(A.shape[0], hi))
        self.A = sp.vstack(parts).tocsr() if parts else sp.csr_matrix((0, self.n))
        self.b = np.concatenate(rhs) if rhs else np.zeros(0)
        self.slack_ub = np.concatenate(slack_ub) if slack_ub else np.zeros(0)
        lo = [-_RUST_INF if a is None else float(a) for a, _ in master.bounds]
        hi_ = [_RUST_INF if b is None else float(b) for _, b in master.bounds]
        self.lb = np.clip(np.asarray(lo), -_RUST_INF, _RUST_INF)
        self.ub = np.clip(np.asarray(hi_), -_RUST_INF, _RUST_INF)
        self.basis: Optional[tuple[np.ndarray, np.ndarray]] = None

    def append(self, rows: list[SparseRow]) -> None:
        ptr = np.cumsum([0] + [len(cols) for cols, _, _ in rows])
        block = sp.csr_matrix(
            (
                np.concatenate([vals for _, vals, _ in rows]),
                np.concatenate([cols for cols, _, _ in rows]),
                ptr,
            ),
            shape=(len(rows), self.n),
        )
        self.A = sp.vstack([self.A, block]).tocsr()
        self.b = np.concatenate([self.b, [rhs for _, _, rhs in rows]])
        self.slack_ub = np.concatenate([self.slack_ub, np.full(len(rows), _RUST_INF)])

    def solve(self, time_limit_s: Optional[float]) -> tuple[str, np.ndarray, float]:
        from discopt import _timing
        from discopt._rust import solve_lp_warm_csc_py

        m = self.A.shape[0]
        n_tot = self.n + m
        full = sp.hstack([self.A, sp.identity(m, format="csr")]).tocsc()
        with _timing.charge("rust"):
            status, x, obj, _it, cs, bv, _dual, _ray = solve_lp_warm_csc_py(
                np.concatenate([self.c, np.zeros(m)]),
                m,
                n_tot,
                np.asarray(full.indptr, dtype=np.int64),
                np.asarray(full.indices, dtype=np.int64),
                np.asarray(full.data, dtype=np.float64),
                np.ascontiguousarray(self.b),
                np.concatenate([self.lb, np.zeros(m)]),
                np.concatenate([self.ub, self.slack_ub]),
                None if self.basis is None else self.basis[0],
                None if self.basis is None else self.basis[1],
                time_limit_s=time_limit_s,
                cold_dual=self.basis is None,
                milp_members=True,
            )
        bv = np.asarray(bv, dtype=np.int64)
        self.basis = (
            (np.asarray(cs, dtype=np.int8), bv) if status == "optimal" and bv.size == m else None
        )
        return str(status), np.asarray(x, dtype=np.float64)[: self.n], float(obj)


def argument_ranges(
    master: Any, args: sp.csr_matrix, const: np.ndarray, *, deadline: Optional[float] = None
) -> tuple[np.ndarray, np.ndarray]:
    """``min`` and ``max`` of ``args @ x + const`` over ``master``'s LP relaxation, one row
    at a time; infinite where an LP was unbounded, failed or did not run. For placing
    tangents only: the values carry no certificate."""
    k = args.shape[0]
    lo, hi = np.full(k, -np.inf), np.full(k, np.inf)
    lp = _GrowingLp(master)
    for i in range(k):
        row = np.zeros(lp.n)
        entry = args.getrow(i)
        row[entry.indices] = entry.data
        for sense, side in ((1.0, lo), (-1.0, hi)):
            left = None if deadline is None else deadline - time.perf_counter()
            if left is not None and left <= 0.0:
                return lo, hi
            # From the previous optimum's basis: only the objective changes. Cold, 160 such
            # LPs took 15 of ``rsyn0830m04m``'s 30 s; warm, an eleventh of that.
            lp.c = sense * row
            status, _x, value = lp.solve(left)
            if status == "optimal" and math.isfinite(value):
                side[i] = sense * value + const[i]
    return lo, hi


def run_root_lp_rounds(
    master: Any,
    separate: Callable[[np.ndarray], list[SparseRow]],
    *,
    max_rounds: int,
    max_stalls: int,
    deadline: Optional[float] = None,
) -> RootLpResult:
    """Kelley's loop on ``master``'s LP relaxation.

    ``separate(x)`` returns ``(columns, values, rhs)`` rows ``x`` violates and remembers
    them itself; ``master`` is not modified. Stops when nothing is violated, after
    ``max_stalls`` rounds in a row without progress, after ``max_rounds``, at
    ``deadline`` (``time.perf_counter``), or when the LP does not solve.
    """
    t0 = time.perf_counter()
    out = RootLpResult()
    lp = _GrowingLp(master)
    stalls = 0
    for _ in range(max_rounds):
        left = None if deadline is None else deadline - time.perf_counter()
        if left is not None and left <= 0.0:
            out.exit = "deadline"
            break
        status, x, value = lp.solve(left)
        if status != "optimal" or not math.isfinite(value):
            out.exit = status
            break
        out.rounds += 1
        out.values.append(value)
        out.x = x
        if out.first_value is None:
            out.first_value = value
        elif value - (out.last_value or 0.0) <= _STALL_GAIN * max(1.0, abs(value)):
            stalls += 1
        else:
            stalls = 0
        out.last_value = value if out.last_value is None else max(out.last_value, value)
        if stalls >= max_stalls:
            out.exit = "stalled"
            break
        rows = separate(x)
        if not rows:
            out.exit = "converged"
            break
        out.rows += len(rows)
        lp.append(rows)
    out.wall_s = time.perf_counter() - t0
    return out
