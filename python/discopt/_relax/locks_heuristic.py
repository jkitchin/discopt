"""The locks heuristic: fix the binaries by their rounding locks, propagate, complete
with a sub-NLP (#2492, class A).

Derived work of SCIP's ``src/scip/heur_locks.c`` (SCIP Optimization Suite 10.0.2,
Copyright (c) 2002-2026 Zuse Institute Berlin (ZIB), Apache License 2.0; see
``THIRD_PARTY_NOTICES.md``). The fixing order, the value rule and SCIP's default
parameter values were written after reading that file; no code was copied. The fixing
loop itself is Rust (``discopt_core::presolve::nl_dive::lock_fixings``).

What is SCIP's:

* binaries in descending order of their total lock count (up plus down locks);
* each fixed to the side with fewer locks; on a tie, to 1 when its objective
  coefficient is at most 0 (minimization), else up with probability
  :data:`ROUND_UP_PROBABILITY` from a generator seeded :data:`RANDOM_SEED`;
* propagation only after a fixing that has locks in its direction; a fixing the
  propagation refutes is undone and flipped once, and a refuted flip ends the run;
* the run is completed only when it fixed at least :data:`MIN_FIXING_RATE` of the
  integer columns that were free at its start.

How it differs:

* **Locks of a nonlinear row.** SCIP's constraint handlers report locks from each
  row's monotonicity. Here a column's locks come from the sign of its Jacobian
  entry at three points of the box: a row whose entry has one sign at all three
  locks one direction per finite side, as a linear row does, and any other nonzero
  entry locks both. A mistaken sign only changes the order and the value chosen;
  every point is verified on the model before it is returned.
* **Propagation.** SCIP propagates ``maxproprounds`` (2) rounds of its domain
  propagators; here the Rust worklist FBBT runs over every row (nonlinear ones
  included) to its fixpoint or row-visit cap.
* **Completion.** SCIP solves the LP over the remaining columns and hands its
  solution to its sub-NLP heuristic; there is no final sub-MIP here. The sub-NLP
  (:func:`discopt._relax.primal_heuristics.subnlp`) runs on the propagated box, from
  its clipped midpoint, with every integer fixed there.
* **Locks are static.** SCIP updates the locks of the rows a fixing made redundant
  (``updatelocks``); here they are computed once.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

#: SCIP's ``heuristics/locks/roundupprobability``.
ROUND_UP_PROBABILITY = 0.67
#: SCIP's ``heuristics/locks/minfixingrate``.
MIN_FIXING_RATE = 0.65
#: SCIP's ``DEFAULT_RANDSEED``.
RANDOM_SEED = 73
#: Fractions of each column's (clamped) box at which the Jacobian sign is sampled.
_SAMPLE_FRACTIONS = (0.2, 0.5, 0.8)
#: Box clamp for the sample points: an infinite side is replaced by this magnitude.
_SAMPLE_CLAMP = 1e4
#: Row bounds at or beyond this magnitude are treated as absent (the evaluator's
#: infinite-bound convention, as in the Rust LP layer).
_INF_ROW = 1e19


def _sample_box(lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.where(np.isfinite(lb), lb, np.minimum(ub, 0.0) - 1.0)
    hi = np.where(np.isfinite(ub), ub, np.maximum(lb, 0.0) + 1.0)
    return np.maximum(lo, -_SAMPLE_CLAMP), np.minimum(hi, _SAMPLE_CLAMP)


def rounding_locks(
    evaluator, lb: np.ndarray, ub: np.ndarray, cl: np.ndarray, cu: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(up, down)``: per column, how many rows lock rounding it up / down.

    A row locks a column's up direction when raising the column can violate the row:
    the entry is positive and the row has an upper side, or negative and it has a
    lower side. An entry whose sign is not the same at every sample point locks
    both directions on each finite side.
    """
    n = lb.size
    up = np.zeros(n, dtype=np.int64)
    down = np.zeros(n, dtype=np.int64)
    rows, cols = evaluator.jacobian_structure()
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size == 0:
        return up, down
    lo, hi = _sample_box(lb, ub)
    vals = np.array(
        [
            np.asarray(evaluator.evaluate_jacobian_values(lo + f * (hi - lo)), dtype=np.float64)
            for f in _SAMPLE_FRACTIONS
        ]
    )
    pos = np.all(vals > 0.0, axis=0)
    neg = np.all(vals < 0.0, axis=0)
    mixed = np.any(vals != 0.0, axis=0) & ~pos & ~neg
    has_hi = np.isfinite(cu[rows]) & (cu[rows] < _INF_ROW)
    has_lo = np.isfinite(cl[rows]) & (cl[rows] > -_INF_ROW)
    either = mixed & (has_hi | has_lo)
    np.add.at(up, cols, (pos & has_hi) | (neg & has_lo) | either)
    np.add.at(down, cols, (pos & has_lo) | (neg & has_hi) | either)
    return up, down


def fixing_plan(
    up: np.ndarray,
    down: np.ndarray,
    obj_grad: np.ndarray,
    candidates: np.ndarray,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SCIP's order and values for the binary columns ``candidates``:
    ``(cols, values, propagate)``. ``obj_grad`` is the minimization objective's
    gradient (its coefficient for a linear objective), used on a lock tie."""
    rng = np.random.default_rng(seed)
    total = up + down
    order = candidates[np.argsort(-total[candidates], kind="stable")]
    values = np.empty(order.size, dtype=np.float64)
    prop = np.empty(order.size, dtype=bool)
    for k, j in enumerate(order):
        if down[j] > up[j]:
            v = 1.0
        elif down[j] < up[j]:
            v = 0.0
        elif obj_grad[j] <= 0.0:
            v = 1.0
        else:
            v = 1.0 if rng.random() < ROUND_UP_PROBABILITY else 0.0
        values[k] = v
        prop[k] = (up[j] if v > 0.5 else down[j]) > 0
    return order, values, prop


def locks(
    model,
    *,
    evaluator,
    backend,
    deadline: Optional[float],
    stats: dict,
    seed: int = RANDOM_SEED,
) -> Optional[tuple[np.ndarray, float]]:
    """One run of the locks heuristic: ``(x, objective)`` from the completion sub-NLP,
    or ``None``. ``stats`` gets ``stop`` (why it ended) and the fixing counters.

    Declines (``stop`` ``"no_repr"``/``"no_binary"``/``"no_jacobian"``) on a model
    without a bound-free Rust repr in its own column space, without a scalar binary
    column, or whose evaluator has no Jacobian.
    """
    from discopt._lp_dive import _block_sizes, _ms_left
    from discopt._relax import primal_heuristics as ph
    from discopt._repr_cache import box_query_model_repr, repr_in_model_space
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    t0 = time.perf_counter()
    rep = box_query_model_repr(model)
    if rep is None or not repr_in_model_space(model, rep):
        stats["stop"] = "no_repr"
        return None
    if not hasattr(evaluator, "evaluate_jacobian_values"):
        stats["stop"] = "no_jacobian"
        return None
    int_mask = np.asarray(ph._get_integer_mask(model), dtype=bool)
    lb, ub = ph._get_variable_bounds(model)
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    sizes = _block_sizes(model)
    # One flat column per block when every block is a scalar; otherwise only the
    # scalar blocks are fixed (the Rust loop fixes whole blocks).
    if sizes is None:
        block_of = np.arange(lb.size)
        scalar = np.ones(lb.size, dtype=bool)
    else:
        block_of = np.repeat(np.arange(sizes.size), sizes)
        scalar = np.repeat(sizes == 1, sizes)
    binary = int_mask & scalar & (lb > -0.5) & (ub < 1.5) & (ub - lb > 0.5)
    if not binary.any():
        stats["stop"] = "no_binary"
        return None
    cl, cu = (np.asarray(a, dtype=np.float64) for a in _infer_constraint_bounds(evaluator))
    up, down = rounding_locks(evaluator, lb, ub, cl, cu)
    slo, shi = _sample_box(lb, ub)
    grad = np.asarray(evaluator.evaluate_gradient(0.5 * (slo + shi)), dtype=np.float64)
    cols, values, prop = fixing_plan(up, down, grad, np.flatnonzero(binary), seed)
    stats["locks_s"] = time.perf_counter() - t0
    stats["candidates"] = int(cols.size)

    if sizes is None:
        blo, bhi = lb, ub
    else:
        starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
        blo = np.minimum.reduceat(lb, starts)
        bhi = np.maximum.reduceat(ub, starts)
    ms = _ms_left(deadline)
    box, st = rep.lock_fixings(
        np.ascontiguousarray(blo),
        np.ascontiguousarray(bhi),
        [int(block_of[j]) for j in cols],
        [float(v) for v in values],
        [bool(p) for p in prop],
        ms,
    )
    stats.update({f"fix_{k}": v for k, v in dict(st).items()})
    stats["fix_s"] = time.perf_counter() - t0 - stats["locks_s"]
    if box is None:
        stats["stop"] = "timed_out" if st.get("timed_out") else "cutoff"
        return None
    if sizes is None:
        lo = np.maximum(lb, np.asarray(box[0], dtype=np.float64))
        hi = np.minimum(ub, np.asarray(box[1], dtype=np.float64))
    else:
        lo = np.maximum(lb, np.repeat(np.asarray(box[0], dtype=np.float64), sizes))
        hi = np.minimum(ub, np.repeat(np.asarray(box[1], dtype=np.float64), sizes))
    if bool(np.any(lo > hi)):
        stats["stop"] = "cutoff"
        return None
    free0 = int(np.count_nonzero(int_mask & (ub - lb > 0.5)))
    free1 = int(np.count_nonzero(int_mask & (hi - lo > 0.5)))
    stats["free_integers"] = free1
    if free1 > free0 * (1.0 - MIN_FIXING_RATE):
        stats["stop"] = "fixing_rate"
        return None
    if deadline is not None and time.perf_counter() >= deadline:
        stats["stop"] = "time_limit"
        return None
    x0 = 0.5 * (np.where(np.isfinite(lo), lo, 0.0) + np.where(np.isfinite(hi), hi, 0.0))
    x0 = np.clip(x0, lo, hi)
    x0[int_mask] = np.clip(np.round(x0[int_mask]), lo[int_mask], hi[int_mask])
    outcome: dict[str, Any] = {}
    budget = None if deadline is None else max(0.0, deadline - time.perf_counter())
    with model.saved_bounds():
        _set_box(model, lo, hi)
        out = ph.subnlp(
            model,
            x0,
            backend=backend,
            evaluator=evaluator,
            time_budget=budget,
            bound_refutation=True,
            outcome=outcome,
        )
    stats["subnlp"] = str(outcome.get("refuted") or outcome.get("nlp_status"))
    if out is None or out[0] is None:
        stats["stop"] = "subnlp"
        return None
    stats["stop"] = "found"
    return np.asarray(out[0], dtype=np.float64), float(out[1])


def _set_box(model, lo: np.ndarray, hi: np.ndarray) -> None:
    """Narrow every variable block of ``model`` to ``[lo, hi]`` (flat), inside
    ``model.saved_bounds()``."""
    off = 0
    for v in model._variables:
        sz = int(v.size)
        s = slice(off, off + sz)
        shape = np.shape(v.lb)
        v.lb = np.maximum(lo[s], np.asarray(v.lb, dtype=np.float64).reshape(-1)).reshape(shape)
        v.ub = np.minimum(hi[s], np.asarray(v.ub, dtype=np.float64).reshape(-1)).reshape(shape)
        off += sz
