"""Locks rounding: fix the integers by their locks, propagating every row (#2492).

SCIP's ``locks`` heuristic (``heur_locks.c``; idea, not code) fixes the integer
columns one at a time, most-locked first, each at the bound its rows lock less, and
propagates after every fixing; the fixed assignment then goes to a sub-NLP (in
SCIP, ``subnlp`` runs at the solution the heuristic hands over). On MINLPLib
gabriel09 SCIP's first point comes this way.

discopt already has a lock *point* (``_early_primal.lock_point``: every column at
its less-locked bound, no propagation) and clique / shift dives over the *linear*
rows (``fix_and_propagate_rows``). On gabriel09 all of those satisfy the linear rows
and leave a sub-NLP that fails (``SolveStatus.ERROR``) on the nonlinear ones. Here
the propagation after each fixing is discopt's Rust FBBT over every row, nonlinear
ones included (``undercover._SeedBoxPropagator``, seeded per fixing), so a fixing
that the nonlinear rows rule out is flipped before the next is made.

Measured (scratch prototype, fresh process, ``time_limit`` 30 s): gabriel09, 755
free integers fixed with one flip in 0.8 s, the sub-NLP then reaches a verified point
(1.0 s once the NLP setup is warm; the first NLP solve of a process pays ~9 s of
setup, which an in-solve call has already paid). The same fixing did not give a
point on nuclear14b/25a, gams02, transswitch0039r or three gastrans582 instances.

Lock counts: in a linear row ``cl <= a x <= cu`` a finite ``cu`` locks the direction
that raises ``a x``, a finite ``cl`` the one that lowers it (SCIP's
``SCIPaddVarLocks`` for linear constraints); a column the row holds nonlinearly is
locked both ways (the conservative rule; SCIP derives nonlinear locks from
monotonicity, which this does not attempt).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.sparse as sp

__all__ = ["LocksFixing", "lock_counts", "locks_fixing", "locks_tie_up_enabled"]


def locks_tie_up_enabled() -> bool:
    """``DISCOPT_LOCKS_TIE_UP`` (default ON since its section 5 panel, #2492): a column
    with as many up as down locks is fixed at its upper bound first instead of its
    lower; ``=0`` restores the old tie-down rule.

    SCIP breaks such a tie up with probability ``heuristics/locks/roundupprobability``
    = 0.67. That random rule, seeded 0-3, gives no point on MINLPLib transswitch0039r
    (sub-NLP ERROR on all four); rounding every tie up gives a verified point there
    (section 151 of ``docs/dev/performance-plan.md``). The line binaries there have
    40 up and 40 down locks in SCIP and tie in discopt too. Panel and verdict:
    ``docs/dev/flag-retirement-audit.md``.
    """
    val = os.environ.get("DISCOPT_LOCKS_TIE_UP", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def lock_counts(model, evaluator, lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(down_locks, up_locks)`` per column, counted over the evaluator's rows.

    Linear coefficients are read off the Jacobian at the box midpoint (constants for
    a linear entry); a column in a row's nonlinear part counts one lock each way.
    """
    from discopt._relax.sparsity import _collect_nonlinear_columns
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    n = lb.shape[0]
    down = np.zeros(n, dtype=np.int64)
    up = np.zeros(n, dtype=np.int64)
    if int(evaluator.n_constraints) == 0:
        return down, up
    both = np.isfinite(lb) & np.isfinite(ub)
    mid = np.zeros_like(lb)
    mid[both] = 0.5 * (lb[both] + ub[both])
    mid = np.clip(mid, lb, ub)
    jac = evaluator.evaluate_sparse_jacobian(mid)
    jac = jac.tocsr() if sp.issparse(jac) else sp.csr_matrix(np.asarray(jac, dtype=np.float64))
    cl, cu = (np.asarray(v, dtype=np.float64) for v in _infer_constraint_bounds(evaluator))
    for start, stop, con in evaluator.constraint_row_map():
        nonlin: set[int] = set()
        _collect_nonlinear_columns(con.body, model, nonlin)
        for r in range(start, stop):
            has_up = bool(cu[r] < 1e20)
            has_lo = bool(cl[r] > -1e20)
            cols = jac.indices[jac.indptr[r] : jac.indptr[r + 1]]
            vals = jac.data[jac.indptr[r] : jac.indptr[r + 1]]
            seen: set[int] = set()
            for j, a in zip(cols.tolist(), vals.tolist()):
                seen.add(j)
                if j in nonlin:
                    down[j] += 1
                    up[j] += 1
                elif a > 0.0:
                    up[j] += has_up
                    down[j] += has_lo
                elif a < 0.0:
                    down[j] += has_up
                    up[j] += has_lo
            # A structural nonlinear column whose Jacobian entry is zero at ``mid``.
            for j in nonlin - seen:
                down[j] += 1
                up[j] += 1
    return down, up


@dataclass
class LocksFixing:
    """The outcome of :func:`locks_fixing`."""

    #: ``"fixed"``, ``"refuted"`` (both values of one column refuted by propagation),
    #: ``"time limit"`` or ``"no propagation"`` (no Rust repr for the model).
    status: str
    lb: Optional[np.ndarray] = None
    ub: Optional[np.ndarray] = None
    fixed: int = 0
    #: Fixings whose first value propagation refuted and whose other value it kept.
    flipped: int = 0
    propagations: int = 0
    #: Columns fixed (or tried) with as many up as down locks.
    ties: int = 0
    wall: float = 0.0
    order: list = field(default_factory=list)


def _fix_value(lo: float, hi: float, prefer_up: bool) -> tuple[float, float]:
    """``(first, second)`` values for an integer column with box ``[lo, hi]``: the
    preferred bound first; an infinite bound is replaced by the integer nearest 0
    inside the box."""
    zero = float(np.ceil(lo)) if lo > 0.0 else float(np.floor(hi)) if hi < 0.0 else 0.0
    a = hi if np.isfinite(hi) else zero
    b = lo if np.isfinite(lo) else zero
    return (a, b) if prefer_up else (b, a)


def locks_fixing(
    model,
    evaluator,
    lb: np.ndarray,
    ub: np.ndarray,
    is_int: np.ndarray,
    deadline: Optional[float] = None,
) -> LocksFixing:
    """Fix every free integer column, most-locked first, at its less-locked bound,
    propagating every row after each fixing; a refuted fixing is flipped to the other
    bound, and a column refuted both ways ends the fixing (``"refuted"``).

    The returned box is a subset of ``[lb, ub]`` that FBBT did not prove empty, with
    every integer column fixed; it is not a proof that a point exists in it.
    """
    from discopt._relax.undercover import _SeedBoxPropagator

    t0 = time.perf_counter()
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    is_int = np.asarray(is_int, dtype=bool)
    prop = _SeedBoxPropagator(model, lb, ub, is_int)
    if not prop.usable:
        return LocksFixing("no propagation", wall=time.perf_counter() - t0)
    if not prop.start(deadline):
        return LocksFixing("refuted", wall=time.perf_counter() - t0, propagations=prop.calls)
    down, up = lock_counts(model, evaluator, prop.lb, prop.ub)
    cols = np.flatnonzero(is_int & (prop.ub > prop.lb))
    # Most locks first (SCIP's order), ties by column index (deterministic).
    order = cols[np.lexsort((cols, -(down[cols] + up[cols])))]
    out = LocksFixing("fixed", order=order.tolist())
    tie_up = locks_tie_up_enabled()
    for j in order.tolist():
        if deadline is not None and time.perf_counter() > deadline:
            out.status = "time limit"
            break
        if prop.lb[j] == prop.ub[j]:
            continue
        # Toward the side with fewer locks (rounding up breaks up-locked rows); a tie
        # goes up unless ``DISCOPT_LOCKS_TIE_UP=0``.
        tie = bool(up[j] == down[j])
        out.ties += tie
        prefer_up = bool(up[j] < down[j]) or (tie and tie_up)
        first, second = _fix_value(float(prop.lb[j]), float(prop.ub[j]), prefer_up)
        if prop.trial(j, first, deadline):
            out.fixed += 1
            continue
        if second != first and prop.trial(j, second, deadline):
            out.fixed += 1
            out.flipped += 1
            continue
        out.status = "refuted"
        break
    out.lb, out.ub = prop.lb.copy(), prop.ub.copy()
    if out.status == "fixed" and not np.all(out.lb[is_int] == out.ub[is_int]):
        # An integer column left with width (an infinite box the fixing could not pin).
        out.status = "refuted"
    out.propagations = prop.calls
    out.wall = time.perf_counter() - t0
    return out
