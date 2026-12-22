"""LP-guided dive with backtracking, for :func:`discopt.heuristics.lp_dive` (#2491).

The route SCIP takes to a first point on the gastrans582 class (root OBBT, an LP tree,
a sub-solve heuristic), as one primal heuristic:

1. **FBBT** on the declared box (Rust worklist propagation).
2. **OBBT** on the McCormick LP over the columns that appear in nonlinear terms: one
   filtered, warm-started round, split statically over ``threads`` LP models (both
   engines release the GIL during a solve).
3. **Dive.** Depth first from the OBBT box. At every node the box is propagated and
   the McCormick LP is rebuilt on it and solved, warm-started from the parent's
   basis. A refutation backtracks. Otherwise three children are pushed: the
   far side and the near side of the most fractional free integer, and on top a child
   that fixes every free integer the LP has integral. After :data:`_JUMP_NODES`
   nodes the dive continues from the shallowest open node, and returns to the rest of
   the stack later.
4. **Completion.** When the LP point is integral on every free integer, those values
   are fixed on the FBBT box (not the OBBT box), the box is propagated, and the
   continuous NLP is solved there.

The LPs are solved on HiGHS where ``highspy`` is installed and on discopt's own Rust
simplex where it is not; ``DISCOPT_LP_DIVE_ENGINE`` picks one (:func:`lp_engine`, #2676).

The OBBT and node boxes only steer the search. The completion NLP is posed on the
FBBT box with the integers fixed, and the caller's gate verifies every returned
point on the declared model. No bound is published.

Measured on gastrans582_cool12 (``performance-plan.md`` sections 147.8-147.11):
- a verified point after 41-51 node LPs, plus a 625-LP OBBT round;
- the OBBT round is required: from a 5 s or 10 s partial OBBT box, or the FBBT box,
  the dive finds nothing;
- per-node rebuilt LPs are required: a root relaxation with bound changes thrashes.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Optional

import numpy as np
import scipy.sparse as _sp

from discopt._optional_highs import run_highs

logger = logging.getLogger(__name__)

_INF = 1e20
#: Relative margin by which an OBBT bound is relaxed before it is applied. The OBBT box
#: only steers the dive, so the margin keeps LP round-off from cutting a feasible
#: point out of the steering box. It is not a soundness device.
_OBBT_MARGIN = 1e-6
_INT_TOL = 1e-6
#: Seconds one node LP may take before it is dropped as stalled (section 147.13).
_NODE_LP_CAP = 2.0
#: Nodes the dive searches from one start before it moves to the shallowest open node
#: (#2796). Depth-first search under a wrong early decision does not come back in the
#: time there is: over 21 gastrans582 dives of 25 s, each run with and without this from
#: the same OBBT box, those that found a point nearly all had it within 100 nodes and the
#: others ran 100-430 nodes without one. 12 found a point without the jump and 18 with
#: it, no dive losing its point (section 203).
_JUMP_NODES = 60


def _stopped(stop: Optional[threading.Event]) -> bool:
    return stop is not None and stop.is_set()


def _block_sizes(model) -> Optional[np.ndarray]:
    """Entries per variable block, or ``None`` when every block is a scalar."""
    sizes = np.asarray([int(np.size(v.lb)) for v in model._variables], dtype=np.int64)
    return None if bool(np.all(sizes == 1)) else sizes


def _propagate(rep, sizes: Optional[np.ndarray], lb, ub, ms: Optional[int]):
    """``rep.propagate_box`` on a flat (one entry per scalar column) box.

    The Rust repr keeps one interval per variable BLOCK, so an array variable is one
    interval there; a flat box handed in as is raised ``propagate_box: lb/ub must have
    N entries`` (#2633 review: an SOS1 set over an array variable). The flat box is
    reduced to each block's hull, propagated, and each entry intersected with its
    block's result: a valid outer box, since the block interval contains every entry's.
    Returns ``(lb, ub)`` or ``None`` when propagation (or that intersection) is empty.
    """
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    if sizes is None:
        r = rep.propagate_box(lb, ub, ms)
        return None if r is None else (np.asarray(r[0], float), np.asarray(r[1], float))
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    r = rep.propagate_box(np.minimum.reduceat(lb, starts), np.maximum.reduceat(ub, starts), ms)
    if r is None:
        return None
    lo = np.maximum(lb, np.repeat(np.asarray(r[0], float), sizes))
    hi = np.minimum(ub, np.repeat(np.asarray(r[1], float), sizes))
    return None if bool(np.any(lo > hi)) else (lo, hi)


def _ms_left(deadline: Optional[float]) -> Optional[int]:
    """``propagate_box``'s ``time_limit_ms`` for a ``perf_counter`` ``deadline``.

    The DAG FBBT has no time limit of its own, and one call on a gastrans582_mild11
    refuter box ran 7.85-9.55 s before proving the box empty (#2491), which put the
    refuter about 8 s past its share. At least 1 ms, so a call at the deadline still
    returns a box (the input, propagated a little), never a refusal.
    """
    if deadline is None:
        return None
    return max(1, int((deadline - time.perf_counter()) * 1000.0))


def _milp_arrays(milp, n: int, highspy):
    """``(A csr, b_ub, c, col_lo, col_hi)`` of a relaxation, HiGHS infinities
    (``inf`` when ``highspy`` is :data:`RUST`)."""
    import scipy.sparse as sp

    inf = np.inf if highspy == RUST else highspy.kHighsInf
    A = sp.csr_matrix(milp._A_ub)
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in milp._bounds], float)
    hi = np.array([b[1] if b[1] is not None else np.inf for b in milp._bounds], float)
    lo[lo <= -_INF] = -inf
    hi[hi >= _INF] = inf
    return A, np.asarray(milp._b_ub, float), np.asarray(milp._c, float), lo, hi


def _highs_lp(A, b_ub, c, lo, hi, highspy):
    lp = highspy.HighsLp()
    lp.num_col_ = A.shape[1]
    lp.num_row_ = A.shape[0]
    lp.col_cost_ = c
    lp.col_lower_ = lo
    lp.col_upper_ = hi
    lp.row_lower_ = np.full(A.shape[0], -highspy.kHighsInf)
    lp.row_upper_ = b_ub
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    return lp


def _new_highs(highspy):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    # No ``threads``: HiGHS's scheduler is process-wide, so ``threads=1`` after any
    # earlier HiGHS solve (the phase's oa_rounding MILP, a pure-MILP solve) makes
    # every ``run`` return kError with status kNotset, and each node LP was dropped
    # as "unknown" (#2491). The node LPs are simplex solves, serial either way.
    return h


#: The value of a node LP's ``highspy`` argument that selects the Rust engine.
RUST = "rust"


def lp_engine() -> str:
    """The dive's LP engine, ``"highs"`` or ``"rust"`` (#2676), read at call time from
    ``DISCOPT_LP_DIVE_ENGINE``; unset, HiGHS where ``highspy`` is installed and the Rust
    simplex where it is not.

    The dive's LPs only steer a heuristic whose points are verified on the declared
    model; nothing it computes is published as a bound, so no certificate depends on
    the choice.

    The Rust engine used to find none of the gastrans582 points (0 in 9 runs), so the
    dive declined without ``highspy``. Three measured causes, all on that family's
    15311 x 5243 node LP: the stateless binding rescaled and factorized twice per OBBT
    probe (27-44 ms of fixed cost; 1-6 ms on ``PersistentLp``); the OBBT round skipped the
    LP presolve HiGHS's round had; and a parent basis made singular by the child's
    envelope coefficients sent the node LP to the two-phase cold primal, which ran to
    the 2 s cap (now the cold dual, under 0.2 s). What was left (#2796) was the child
    with another number of envelope rows, which lost its parent's basis and was solved
    cold (:func:`_carry_statuses`).

    On the 23 gastrans instances at 30 s, 2 repetitions, ``Model.solve`` certified 29 of
    46 without ``highspy`` and 21 of 46 with it (``performance-plan.md`` section 203).
    That compares the installations, not this choice alone: other parts of the solve use
    ``highspy`` too. HiGHS stays the default where it is installed until a panel that
    changes only this variable shows the Rust engine level or ahead.
    """
    from discopt._optional_highs import highs_available

    raw = os.environ.get("DISCOPT_LP_DIVE_ENGINE", "").strip().lower()
    if not raw:
        return "highs" if highs_available() else RUST
    if raw not in ("highs", RUST):
        raise ValueError(f"DISCOPT_LP_DIVE_ENGINE={raw!r}: expected 'highs' or 'rust'")
    return raw


def lp_engine_arg():
    """The node LPs' ``highspy`` argument for :func:`lp_engine`: the ``highspy``
    module, or :data:`RUST`. HiGHS without ``highspy`` raises
    :class:`~discopt._optional_highs.MissingHighsError`."""
    if lp_engine() == RUST:
        return RUST
    from discopt._optional_highs import require_highspy

    return require_highspy("the lp_dive heuristic")


class _RustLp:
    """``min c x  s.t.  row_lo <= A x <= row_hi,  col_lo <= x <= col_hi`` in the
    standard form of ``discopt._rust.PersistentLp`` (#2676): one logical column per
    row (:mod:`discopt._relax.std_form`), row ``r``'s logical is column ``n + r``.

    A row with a finite upper side is ``a x + s = row_hi`` with ``s`` in
    ``[0, row_hi - row_lo]`` (a ranged or ``<=`` row); one with only a lower side is
    ``a x - s = row_lo``, ``s >= 0``. Infinities become the engine's ``1e20``
    sentinel. A row or column whose lower side exceeds its upper side makes the LP
    infeasible as stated, and it is reported so without a solve.
    """

    def __init__(self, A_csc, row_lo, row_hi, c, col_lo, col_hi) -> None:
        m, n = A_csc.shape
        row_lo = np.asarray(row_lo, dtype=np.float64)
        row_hi = np.asarray(row_hi, dtype=np.float64)
        #: One key per row naming it across boxes (:meth:`_KernelNodeLP.rust_lp`).
        self.row_keys: Optional[np.ndarray] = None
        #: The LP as stated, for :func:`_reduce_for_obbt`.
        self.stated = (A_csc, row_lo, row_hi, col_lo, col_hi)
        has_hi = row_hi < _INF
        has_lo = row_lo > -_INF
        coef = np.where(has_hi | ~has_lo, 1.0, -1.0)
        rhs = np.where(has_hi, row_hi, np.where(has_lo, row_lo, 0.0))
        s_lo = np.where(has_hi | has_lo, 0.0, -_INF)
        s_hi = np.where(has_hi & has_lo, row_hi - row_lo, _INF)
        col_lo = np.maximum(np.asarray(col_lo, dtype=np.float64), -_INF)
        col_hi = np.minimum(np.asarray(col_hi, dtype=np.float64), _INF)
        self.n, self.m = int(n), int(m)
        self.empty = bool(np.any(s_hi < 0.0) or np.any(col_lo > col_hi))
        nnz = int(A_csc.indptr[-1])
        self.indptr = np.ascontiguousarray(
            np.concatenate((A_csc.indptr, nnz + np.arange(1, m + 1))), dtype=np.int64
        )
        self.indices = np.ascontiguousarray(
            np.concatenate((A_csc.indices[:nnz], np.arange(m))), dtype=np.int64
        )
        self.data = np.ascontiguousarray(np.concatenate((A_csc.data[:nnz], coef)), dtype=np.float64)
        self.b = np.ascontiguousarray(rhs, dtype=np.float64)
        self.lo = np.ascontiguousarray(np.concatenate((col_lo, s_lo)), dtype=np.float64)
        self.hi = np.ascontiguousarray(np.concatenate((col_hi, s_hi)), dtype=np.float64)
        self.c = np.asarray(c, dtype=np.float64)

    def open(self):
        """A new ``PersistentLp`` over this LP (one per thread: a solve mutates it)."""
        from discopt._rust import PersistentLp

        return PersistentLp(
            self.m, self.n + self.m, self.indptr, self.indices, self.data, self.b, self.lo, self.hi
        )

    def solve(self, basis, time_limit_s: float):
        """``(status, x, obj, basis)``: ``status`` ``"optimal"``, ``"infeasible"`` or
        the engine's other status (``iter_limit`` at the time limit, ``numerical``,
        ``unbounded``); ``x`` (structural columns) and ``basis`` only at
        ``"optimal"`` and ``"near_optimal"`` (a point that misses the LP by rounding,
        good for steering only). ``basis`` is a ``(col_status, basic_vars)`` pair of this LP's
        shape, else ignored (a cold solve); with ``basic_vars`` ``None`` it may mark any
        number of columns basic, and the engine completes it to a basis (#2796)."""
        if self.empty:
            return "infeasible", None, None, None
        p = self.open()
        if basis is not None:
            if basis[1] is None:
                p.set_start_statuses(basis[0])
            else:
                p.set_basis(*basis)
        st, x, obj, _ = p.solve(
            np.concatenate((self.c, np.zeros(self.m))), max(0.0, float(time_limit_s))
        )
        if st not in ("optimal", "near_optimal"):
            return st, None, None, None
        return st, x[: self.n], float(obj), p.basis()


class _HighsProbe:
    """One thread's HiGHS model of an OBBT round: the LP re-solved for each cost."""

    def __init__(self, hs, lp) -> None:
        self.hs = hs
        self.h = _new_highs(hs)
        self.h.passModel(lp)
        self.idx = np.arange(int(lp.num_col_), dtype=np.int32)

    def minimize(self, cost: np.ndarray, left: float):
        """``(status, objective, x)``: ``"optimal"``, ``"infeasible"`` or ``"other"``."""
        hs, h = self.hs, self.h
        h.changeColsCost(self.idx.size, self.idx, cost)
        # Offset from the accumulated run time (see ``_NodeLP.solve``): with
        # ``time_limit = left`` every probe after this thread's total passed
        # ``left`` ended at once and was skipped.
        h.setOptionValue("time_limit", h.getRunTime() + float(left))
        run_highs(h)  # #2766
        st = h.getModelStatus()
        if st == hs.HighsModelStatus.kInfeasible:
            return "infeasible", None, None
        if st != hs.HighsModelStatus.kOptimal:
            return "other", None, None
        x = np.asarray(h.getSolution().col_value)
        return "optimal", h.getInfo().objective_function_value, x


class _RustProbe:
    """:class:`_HighsProbe` on the Rust engine: a ``PersistentLp`` keeps the scaled
    matrix, the basis and its factorization from one cost to the next (#2676)."""

    def __init__(self, rlp: _RustLp) -> None:
        self.n = rlp.n
        self.p = None if rlp.empty else rlp.open()
        self.c = np.zeros(rlp.n + rlp.m)

    def minimize(self, cost: np.ndarray, left: float):
        if self.p is None:
            return "infeasible", None, None
        self.c[: self.n] = cost
        # Capped as a node LP is: about one probe in 700 on gastrans582 is numerically
        # hard for this engine (2-10 s against a 4 ms median), and a skipped probe costs
        # one bound where an uncapped one cost the rest of the round.
        st, x, obj, _ = self.p.solve(self.c, min(float(left), _NODE_LP_CAP))
        if st == "optimal":
            return st, float(obj), x[: self.n]
        return ("infeasible" if st == "infeasible" else "other"), None, None


class _NodeLP:
    """The McCormick LP of a box on one LP model: one relaxer, rebuilt per box.

    The Python engine: boxes are over the model's columns, propagation is the model's
    FBBT, and every box is relaxed by ``build_uniform_relaxation`` (0.3-0.6 s per node
    on gastrans, section 147.9). :class:`_KernelNodeLP` is the fast engine.

    ``highspy`` is the ``highspy`` module (the LPs are solved on HiGHS) or
    :data:`RUST` (on discopt's Rust simplex, #2676; ``self.highspy`` is then
    ``None``). ``self.lp_arg`` keeps the argument for engines built from this one.
    """

    engine = "python"
    #: HiGHS statuses other than optimal / infeasible, by name (a dropped node).
    other_status: dict

    def __init__(self, model, highspy) -> None:
        from discopt._relax.mccormick_lp import MccormickLPRelaxer
        from discopt._repr_cache import readonly_model_repr

        self._set_lp_engine(highspy)
        self.rel = MccormickLPRelaxer(model, build_incremental=False)
        self.rep = readonly_model_repr(model)
        self.sizes = _block_sizes(model)
        self.other_status = {}

    def _set_lp_engine(self, highspy) -> None:
        self.lp_arg = highspy
        # ``Any``: the ``highspy`` module (untyped) or ``None`` on the Rust engine.
        self.highspy: Any = None if highspy == RUST else highspy
        self.lp_engine = RUST if self.highspy is None else "highs"
        self.h: Any = None if self.highspy is None else _new_highs(highspy)

    def _relaxation(self, lb: np.ndarray, ub: np.ndarray):
        from discopt._relax.uniform_relax import build_uniform_relaxation

        milp = build_uniform_relaxation(self.rel._model, (lb, ub)).model
        return _milp_arrays(milp, lb.size, self.lp_arg)

    def lp(self, lb: np.ndarray, ub: np.ndarray):
        """``(HighsLp, n_lp_cols)`` of the relaxation over the box (HiGHS engine)."""
        A, b, c, lo, hi = self._relaxation(lb, ub)
        return _highs_lp(A, b, c, lo, hi, self.highspy), A.shape[1]

    def rust_lp(self, lb: np.ndarray, ub: np.ndarray) -> _RustLp:
        """The relaxation over the box for the Rust engine."""
        A, b, c, lo, hi = self._relaxation(lb, ub)
        return _RustLp(A.tocsc(), np.full(b.size, -np.inf), b, c, lo, hi)

    def propagate(self, lb: np.ndarray, ub: np.ndarray, deadline: Optional[float] = None):
        return _propagate(self.rep, self.sizes, lb, ub, _ms_left(deadline))

    def solve(self, lb, ub, basis, deadline: float):
        """``(status, x, basis)``; status ``"infeasible"``, ``"optimal"`` or
        ``"unknown"`` (anything else the engine ends with, the time limit included)."""
        if self.highspy is None:
            return self._solve_rust(lb, ub, basis, deadline)
        hs = self.highspy
        lp, ncol = self.lp(lb, ub)
        h = self.h
        h.clearModel()
        h.passModel(lp)
        if (
            basis is not None
            and len(basis.col_status) == ncol
            and len(basis.row_status) == lp.num_row_
        ):
            h.setBasis(basis)
        left = deadline - time.perf_counter()
        if left <= 0.0:
            return "unknown", None, None
        # HiGHS's ``time_limit`` is compared with its run time accumulated over every
        # ``run`` of this object (``clearModel`` does not reset it), so the limit is
        # an offset from the current total. A node LP solves in 0.04-0.13 s warm or
        # cold on gastrans; a stalled one is capped rather than allowed the rest.
        h.setOptionValue("time_limit", h.getRunTime() + min(float(left), _NODE_LP_CAP))
        run_highs(h)  # #2766: charged to the ``highs`` timing bucket
        st = h.getModelStatus()
        if st == hs.HighsModelStatus.kInfeasible:
            return "infeasible", None, None
        if st != hs.HighsModelStatus.kOptimal:
            key = str(st).rsplit(".", 1)[-1]
            self.other_status[key] = self.other_status.get(key, 0) + 1
            return "unknown", None, None
        return "optimal", np.asarray(h.getSolution().col_value)[: lb.size], h.getBasis()

    def _solve_rust(self, lb, ub, basis, deadline: float):
        """:meth:`solve` on the Rust engine: the same node cap, warm-started from
        ``basis``, the parent's ``((col_status, basic_vars), row_keys)``. A box on which a
        term emits another number of rows gets the parent's statuses row by row
        (:func:`_carry_statuses`).

        A ``near_optimal`` point is returned as ``"optimal"``: the box propagation left
        is consistent only to rounding, and HiGHS solves the same LP to its 1e-7. The
        search only branches from the point and hands it to the NLP as a start; nothing
        is refuted by it. Counted in ``other_status``."""
        rlp = self.rust_lp(lb, ub)
        start = None
        if basis is not None:
            (start, keys), new = basis, rlp.row_keys
            if keys is not None and new is not None and not np.array_equal(keys, new):
                start = (_carry_statuses(start[0], keys, new), None)
        left = deadline - time.perf_counter()
        if left <= 0.0:
            return "unknown", None, None
        st, x, _obj, b2 = rlp.solve(start, min(float(left), _NODE_LP_CAP))
        if st == "infeasible":
            return "infeasible", None, None
        if st != "optimal":
            self.other_status[st] = self.other_status.get(st, 0) + 1
        if st not in ("optimal", "near_optimal"):
            return "unknown", None, None
        return "optimal", x[: lb.size], (b2, rlp.row_keys)


def _carry_statuses(status: np.ndarray, keys: np.ndarray, new_keys: np.ndarray) -> np.ndarray:
    """``status`` (structural columns, then one logical per row) of an LP whose rows are
    ``keys``, for one with the same columns and rows ``new_keys`` (both increasing): a
    row in both keeps its logical's status, a new row's logical is basic (1).

    The number of basic columns need not be the new row count, since a dropped row can
    have been tight; ``PersistentLp.set_start_statuses`` completes the set.

    Why (#2796): the kernel's envelope of a term has a box-dependent number of rows. On
    gastrans582 it changed between parent and child at about a quarter to a third of the
    dive's nodes, and each of those LPs was solved cold (about 2,500 pivots, 0.1 s, some
    to the 2 s cap) where the others took about 15 pivots.
    """
    n = status.size - keys.size
    pos = np.searchsorted(keys, new_keys)
    hit = np.minimum(pos, keys.size - 1)
    found = keys[hit] == new_keys if keys.size else np.zeros(new_keys.size, dtype=bool)
    logical = np.ones(new_keys.size, dtype=status.dtype)
    logical[found] = status[n + hit[found]]
    return np.concatenate((status[:n], logical))


def _equality_pairs(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """``(keep, partner)`` over the spec's fixed rows: ``keep[i]`` is False for a row
    that is the exact negation (same columns, coefficients negated bit for bit) of an
    earlier kept row ``j``, and then ``partner[j] = i``; otherwise ``partner`` is -1.

    Row ``j`` and its partner state ``a x <= b_j`` and ``-a x <= b_i``, so the pair is
    the ranged row ``-b_i <= a x <= b_j``: the same set, whatever the two right-hand
    sides are (an empty range is an infeasible LP either way).
    """
    ptr = np.asarray(spec.get("fixed_row_ptr", (0,)), dtype=np.int64)
    cols = np.asarray(spec.get("fixed_cols", ()), dtype=np.int64)
    coeffs = np.asarray(spec.get("fixed_coeffs", ()), dtype=np.float64)
    nf = max(int(ptr.size) - 1, 0)
    keep = np.ones(nf, dtype=bool)
    partner = np.full(nf, -1, dtype=np.int64)
    first: dict[tuple[bytes, bytes], int] = {}
    for r in range(nf):
        s, e = int(ptr[r]), int(ptr[r + 1])
        if s == e:
            continue
        order = np.argsort(cols[s:e], kind="stable")
        c = cols[s:e][order].tobytes()
        v = coeffs[s:e][order]
        j = first.get((c, (-v).tobytes()))
        if j is not None and partner[j] < 0:
            keep[r] = False
            partner[j] = r
            continue
        first.setdefault((c, v.tobytes()), r)
    return keep, partner


class _KernelNodeLP(_NodeLP):
    """The native spatial kernel's node relaxation, solved on HiGHS.

    Boxes are over the kernel's lifted columns (original, then auxiliary). The
    producer's spec is decoded once into ``discopt._rust.SpatialNodeLp``; per box,
    ``propagate`` is the kernel's lifted FBBT fixpoint and ``assemble`` regenerates
    the box-dependent envelope rows and aux bounds in closed form. On gastrans582
    that is 5-7 ms for 16,923 rows, against 0.3-0.6 s for the Python build, and the
    warm HiGHS re-solve of a child is 0.03 s (section 147.13).

    The kernel's LP omits the convex-lift and separable-floor rows the default
    build adds (the producer's ``_build``), so it can be looser. It only steers the
    dive; nothing here publishes a bound.
    """

    engine = "kernel"

    def __init__(self, model, highspy, spec: dict) -> None:
        import inspect

        from discopt import _rust

        keys = set(inspect.signature(_rust.SpatialNodeLp).parameters)
        self.k = _rust.SpatialNodeLp(**{k: v for k, v in spec.items() if k in keys})
        from discopt._repr_cache import readonly_model_repr

        self.rep = readonly_model_repr(model)
        self.sizes = _block_sizes(model)
        self.spec = spec
        self.n_orig = int(spec["n_orig"])
        self.c = np.asarray(spec["c"], dtype=np.float64)
        self.lo0 = np.asarray(spec["global_lo"], dtype=np.float64)
        self.hi0 = np.asarray(spec["global_hi"], dtype=np.float64)
        self._set_lp_engine(highspy)
        self.other_status = {}
        self._fixed_keep, self._fixed_partner = _equality_pairs(spec)
        self._row_map: Optional[tuple] = None

    def lp(self, lb: np.ndarray, ub: np.ndarray):
        """The node LP on HiGHS, each fixed equality stated once as a ranged row.

        The kernel states a linear equality as two fixed rows, ``a x <= b`` and
        ``-a x <= -b``. Here the second is dropped and the first gets
        ``row_lower = b``: the same feasible set in 1,612 fewer rows on
        gastrans582_cool12 (16,923). With the greedy order in :func:`obbt_round` it cut
        two OBBT rounds there from 21.3 s to 9.2 s in one interleaved run, every bound
        within 2e-7 (``performance-plan.md`` section 164). Fixed rows do not depend on the box, so
        the row map is the same at every node and a parent's basis stays usable.
        """
        hs = self.highspy
        n, cp, ri, vv, row_lower, b, lo, hi, _ = self._lp_arrays(lb, ub)
        lp = hs.HighsLp()
        lp.num_col_ = n
        lp.num_row_ = int(b.size)
        lp.col_cost_ = self.c
        lp.col_lower_ = np.where(lo <= -_INF, -hs.kHighsInf, lo)
        lp.col_upper_ = np.where(hi >= _INF, hs.kHighsInf, hi)
        lp.row_lower_ = row_lower
        lp.row_upper_ = b
        lp.a_matrix_.format_ = hs.MatrixFormat.kColwise
        lp.a_matrix_.start_ = cp
        lp.a_matrix_.index_ = ri
        lp.a_matrix_.value_ = vv
        return lp, n

    def rust_lp(self, lb: np.ndarray, ub: np.ndarray) -> _RustLp:
        """The node LP of :meth:`lp` (each fixed equality one ranged row) for the
        Rust engine."""
        import scipy.sparse as sp

        n, cp, ri, vv, row_lower, b, lo, hi, keys = self._lp_arrays(lb, ub)
        A = sp.csc_matrix((vv, ri, cp), shape=(int(b.size), n))
        rlp = _RustLp(A, row_lower, b, self.c, lo, hi)
        rlp.row_keys = keys
        return rlp

    def _lp_arrays(self, lb: np.ndarray, ub: np.ndarray):
        """``(n, col_ptr, row_idx, vals, row_lower, row_upper, col_lo, col_hi,
        row_keys)`` of
        the node LP: CSC with each fixed equality pair one ranged row, ``-inf`` for
        a missing row lower side, the kernel's column bounds as assembled."""
        cp, ri, vv, b, lo, hi, keys = self.k.assemble(lb, ub)
        n = int(self.k.n_cols)
        # The row map depends only on the LP's sparsity pattern, which ``assemble``
        # keeps from box to box; it is rebuilt only when the pattern changes (2.1 of
        # a 19.3 ms refuter node on a presolved gastrans582 assignment, #2595).
        cache = self._row_map
        if (
            cache is None
            or cache[0].size != cp.size
            or cache[1].size != ri.size
            or cache[5] != b.size
            or not np.array_equal(cache[0], cp)
            or not np.array_equal(cache[1], ri)
        ):
            keep, partner = self._fixed_keep, self._fixed_partner
            nf = keep.size
            row_keep = np.ones(b.size, dtype=bool)
            row_keep[:nf] = keep
            new_row = np.cumsum(row_keep) - 1
            ent = row_keep[ri]
            col_of = np.repeat(np.arange(n), np.diff(cp))
            cp_new = np.concatenate(([0], np.cumsum(np.bincount(col_of[ent], minlength=n))))
            ri_new = new_row[ri[ent]]
            paired = np.flatnonzero(partner >= 0)
            cache = (
                cp.copy(),
                ri.copy(),
                ent,
                cp_new.astype(np.int32),
                ri_new.astype(np.int32),
                b.size,
                row_keep,
                paired,
                partner[paired],
            )
            self._row_map = cache
        _, _, ent, cp, ri, _, row_keep, paired, partner_of = cache
        vv = vv[ent]
        row_lower = np.full(b.size, -np.inf)
        row_lower[paired] = -b[partner_of]
        row_lower = row_lower[row_keep]
        b = b[row_keep]
        return n, cp, ri, vv, row_lower, b, lo, hi, keys[row_keep]

    def operand_columns(self) -> np.ndarray:
        """Original columns that are operands of a lifted term (the OBBT targets)."""
        s = self.spec
        parts = [
            np.asarray(s.get(k, ()), dtype=np.int64).ravel()
            for k in ("term_i", "term_j", "blf_a_cols", "blf_b_cols", "uni_cols")
            if s.get(k) is not None
        ]
        c = np.unique(np.concatenate(parts)) if parts else np.zeros(0, np.int64)
        return c[(c >= 0) & (c < self.n_orig)]

    def propagate(self, lb: np.ndarray, ub: np.ndarray, deadline: Optional[float] = None):
        """The model's DAG FBBT on the original columns, then the kernel's lifted FBBT.

        The DAG pass sees the original expressions (the square and ``abs`` rules of
        section 147.2), which the lifted rows lose. Measured with kernel steering on the
        10 feasible gastrans at 120 s (section 147.13): 7 found in 31.8-45.8 s with it,
        5 in 34.6-108.3 s without (warm31_95: 43 nodes against 1,250).
        """
        n0 = self.n_orig
        rr = _propagate(self.rep, self.sizes, lb[:n0], ub[:n0], _ms_left(deadline))
        if rr is None:
            return None
        lb, ub = lb.copy(), ub.copy()
        lb[:n0] = np.maximum(lb[:n0], np.asarray(rr[0], float))
        ub[:n0] = np.minimum(ub[:n0], np.asarray(rr[1], float))
        live, lo, hi = self.k.propagate(lb, ub)
        if not live:
            return None
        return np.asarray(lo, float), np.asarray(hi, float)


def refute_box(
    node_lp: "_KernelNodeLP",
    lo: np.ndarray,
    hi: np.ndarray,
    deadline: float,
    max_nodes: int,
    tol: float = 1e-6,
) -> tuple[str, Optional[np.ndarray], int]:
    """Spatial branch and bound over the lifted box ``(lo, hi)``, for one integer
    assignment (its integers fixed in the box): ``(verdict, x, nodes)``.

    ``"refuted"``: every leaf's propagation or LP is infeasible, so the box holds no
    feasible point (the kernel's relaxation is a valid outer approximation; a node
    LP that ends without a status makes the verdict ``"open"``, never
    ``"refuted"``). ``"tight"``: an LP point at which every lifted term's McCormick
    gap is at most ``tol``, returned as ``x`` (lifted) for the NLP to start from.
    ``"open"``: the node or time cap came first.

    Depth first, on the column the kernel's tree would branch (``SpatialNodeLp.branch``)
    but split at the box midpoint, warm-started from the parent's basis, with the
    engine's propagation (DAG FBBT, then the kernel's lifted FBBT) at every node.

    Measured on 4 gastrans582_cool14_95 assignments SCIP proves infeasible in 13-17
    nodes (section 147.13), from the bound-propagated box, 300-node cap: at the LP
    point 0 of 4 refuted; at the midpoint 4 in 220-282 nodes; at the midpoint with
    the DAG FBBT 3 in 103-143 nodes (6-8 s). On gastrans582_cool12 the dive's 3
    assignments are refuted in 12 nodes, under 1 s each.
    """
    root_w = np.maximum(node_lp.hi0 - node_lp.lo0, 1e-12)
    stack: list = [(lo, hi, None)]
    nodes = 0
    complete = True
    while stack:
        if nodes >= max_nodes or time.perf_counter() >= deadline:
            return "open", None, nodes
        lo_, hi_, basis = stack.pop()
        pr = node_lp.propagate(lo_, hi_, deadline)
        if pr is None:
            continue
        lo_, hi_ = pr
        st, x, b2 = node_lp.solve(lo_, hi_, basis, deadline)
        nodes += 1
        if st == "infeasible":
            continue
        if st != "optimal":
            complete = False
            continue
        gap, col, _ = node_lp.k.branch(x, lo_, hi_, root_w)
        if gap <= tol:
            return "tight", x, nodes
        if col < 0:
            complete = False
            continue
        at = 0.5 * (lo_[col] + hi_[col])
        dn_hi = hi_.copy()
        dn_hi[col] = at
        up_lo = lo_.copy()
        up_lo[col] = at
        down, up = (lo_, dn_hi, b2), (up_lo, hi_, b2)
        stack.append(up)
        stack.append(down)
    return ("refuted" if complete else "open"), None, nodes


class _ReducedKernelNodeLP(_KernelNodeLP):
    """The kernel's node LP over a spec presolved for one integer assignment.

    The presolve fixes, eliminates and renumbers columns, so propagation is the
    kernel's lifted FBBT on the reduced spec alone. The model's DAG FBBT was carried
    across (box mapped through the presolve's ``keep``, fixings and eliminations) and
    measured on the 9 captured gastrans582 assignments: no node saved on cool12 (260
    against 246 without) and about twice the time elsewhere (cold17_95: 91 nodes in
    6.8 s against 58 in 1.3 s), so it is not done (performance-plan section 165).
    """

    def __init__(self, highspy, spec: dict) -> None:
        import inspect

        from discopt import _rust

        keys = set(inspect.signature(_rust.SpatialNodeLp).parameters)
        self.k = _rust.SpatialNodeLp(**{k: v for k, v in spec.items() if k in keys})
        self.rep = None
        self.spec = spec
        self.n_orig = int(spec["n_orig"])
        self.c = np.asarray(spec["c"], dtype=np.float64)
        self.lo0 = np.asarray(spec["global_lo"], dtype=np.float64)
        self.hi0 = np.asarray(spec["global_hi"], dtype=np.float64)
        self._set_lp_engine(highspy)
        self.other_status = {}
        self._fixed_keep, self._fixed_partner = _equality_pairs(spec)
        self._row_map = None

    def propagate(self, lb: np.ndarray, ub: np.ndarray, deadline: Optional[float] = None):
        live, lo, hi = self.k.propagate(lb, ub)
        if not live:
            return None
        return np.asarray(lo, float), np.asarray(hi, float)


#: Node cap of a refutation on a presolved assignment spec. Its node costs 18-20 ms
#: against 45-50 ms on the full spec, so the full spec's 60 nodes buy about 150
#: here; 250 refutes 7 of the 9 captured gastrans582 assignments (the full spec at
#: 60: 4 of 9; performance-plan section 165). The refutation's time share bounds it
#: as before.
_REDUCED_REFUTE_NODES = 250

#: Nodes of the full-spec refutation tried before an assignment is presolved. The
#: presolve costs 0.3-0.4 s per assignment, while an easy assignment dies in 2-4
#: nodes on the full spec: on gastrans582_cold17_95 all 18 dive assignments were
#: refuted in at most 4 full-spec nodes (4.4 s in all), against 7.4 s through the
#: presolve (performance-plan section 165). Only survivors are presolved.
_QUICK_REFUTE_NODES = 5


def _assignment_presolve_enabled() -> bool:
    """``DISCOPT_LP_DIVE_ASSIGNMENT_PRESOLVE``: refute each integer assignment on
    the kernel spec presolved for its box (default ON; ``=0`` refutes on the full
    spec). Not a solver-math switch: the refuter only decides which assignments the
    dive's completion NLP is spent on, and the dive's points are verified on the
    declared model."""
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_LP_DIVE_ASSIGNMENT_PRESOLVE", default=True)


#: The values :func:`strict_flag` reads as ON and as OFF.
_FLAG_ON = ("", "1", "true", "yes", "on")
_FLAG_OFF = ("0", "false", "no", "off")

#: The #2595 dive flags, all default ON; :func:`check_dive_flags` reads each once.
DIVE_FLAGS = (
    "DISCOPT_LP_DIVE_PROCESS",
    "DISCOPT_LP_DIVE_OBBT_PRESOLVE",
    "DISCOPT_LP_DIVE_ASSIGNMENT_OBBT",
    "DISCOPT_LP_DIVE_FEASIBILITY_WINDOW",
)


def strict_flag(name: str) -> bool:
    """A default-ON flag: unset or ``1/true/yes/on`` is ON, ``0/false/no/off`` is OFF,
    and any other value raises ``ValueError`` (``=O`` used to read as ON; #2769 made
    its two flags refuse such a value, and these follow it)."""
    raw = os.environ.get(name, "1").strip().lower()
    if raw in _FLAG_ON:
        return True
    if raw in _FLAG_OFF:
        return False
    raise ValueError(
        f"{name}={raw!r} is not recognized (expected 1/true/yes/on or 0/false/no/off). "
        "Refusing rather than silently picking an arm."
    )


def check_dive_flags() -> None:
    """Read every #2595 dive flag, so a value :func:`strict_flag` refuses raises in the
    solve's own process when a dive is about to start, not inside the dive, whose
    exceptions are logged and dropped (and, for the process dive, raised in the child)."""
    for name in DIVE_FLAGS:
        strict_flag(name)


def _assignment_obbt_enabled() -> bool:
    """``DISCOPT_LP_DIVE_ASSIGNMENT_OBBT``: one OBBT round on each presolved
    assignment spec before its refutation branches (default ON; ``=0`` branches at
    once, as before #2595's branching comparison). Not a solver-math switch: like
    the assignment presolve, it only decides which assignments the dive's completion
    NLP is spent on, and the dive's points are verified on the declared model.

    Why (performance-plan section 192.10): SCIP refutes gastrans582_freezing30_95's
    assignments at the root, and with its root OBBT off needs 292 nodes. On the 43
    assignments the dive handed the refuter on six gastrans582 instances, the round
    (1.0-1.7 s) refuted all 40 that SCIP proves infeasible, against 35 without it
    (1000-node cap), and left the 3 feasible ones open."""
    return strict_flag("DISCOPT_LP_DIVE_ASSIGNMENT_OBBT")


def _assignment_obbt(
    eng: "_KernelNodeLP",
    lo: np.ndarray,
    hi: np.ndarray,
    deadline: float,
    threads: int,
    stats: dict,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """One OBBT round over ``eng``'s operand columns on ``(lo, hi)``, then its
    propagation: the tightened box, or ``None`` when the node LP is infeasible or
    the propagation empties the box (either proves the box holds no point: the
    kernel's relaxation is a valid outer approximation). Half of the time left goes
    to the round; bounds it proved before that are kept."""
    t = time.perf_counter()
    cols = eng.operand_columns()
    cols = cols[(hi[cols] - lo[cols]) > 1e-6]
    if cols.size:
        obbt_deadline = t + 0.5 * max(deadline - t, 0.0)
        rstats: dict = {}
        ob = obbt_round(eng, lo, hi, cols, obbt_deadline, threads, rstats, None)
        stats["assignment_obbt_lps"] = stats.get("assignment_obbt_lps", 0) + rstats.get(
            "obbt_lps", 0
        )
        if ob is None:
            stats["assignment_obbt_s"] = stats.get("assignment_obbt_s", 0.0) + (
                time.perf_counter() - t
            )
            return None
        lo, hi = ob
    pr = eng.propagate(lo, hi, deadline)
    stats["assignment_obbt_s"] = stats.get("assignment_obbt_s", 0.0) + (time.perf_counter() - t)
    if pr is None:
        return None
    return np.asarray(pr[0], dtype=np.float64), np.asarray(pr[1], dtype=np.float64)


def refute_assignment(
    refuter: "_KernelNodeLP",
    lo: np.ndarray,
    hi: np.ndarray,
    deadline: float,
    max_nodes: int,
    stats: Optional[dict] = None,
    threads: int = 1,
) -> tuple[str, int]:
    """:func:`refute_box` for one integer assignment's box ``(lo, hi)`` (lifted,
    integers fixed): ``(verdict, nodes)``.

    With the integers fixed, much of the lifted problem is fixed, implied or a copy
    of something else. So the spec is first presolved with ``(lo, hi)`` as its
    global box (:func:`~discopt._relax.spatial_presolve.presolve_spec`: fixings,
    doubleton aggregation, duplicate terms and products merged, rows the box implies
    dropped) and refuted there. Every reduction is exact on the box and on every box
    inside it, so the reduced problem has a point exactly when the box does. On the
    gastrans582 assignments of #2595 (performance-plan section 165) the node LP went
    from 5243 x 15371 to about 2050 x 6150 and a node from 45-50 ms to 18-20 ms;
    cold17's assignment was refuted in 19 nodes (SCIP: 19), against 63.

    The full spec gets :data:`_QUICK_REFUTE_NODES` nodes first, and only an
    assignment still open after them is presolved: most die in a few nodes, and the
    presolve costs 0.3-0.4 s each.

    When the presolve returns nothing (declined, nothing to remove, its deadline, or
    an inconsistency), the full spec is refuted as before: an inconsistency found by
    the presolve is not taken as a proof here.

    On the presolved spec, one OBBT round (``threads`` HiGHS threads) runs before
    the branching (:func:`_assignment_obbt_enabled`).
    """
    stats = {} if stats is None else stats
    if _assignment_presolve_enabled() and type(refuter) is _KernelNodeLP:
        from discopt._relax.spatial_presolve import presolve_spec

        quick = min(max_nodes, _QUICK_REFUTE_NODES)
        verdict, _, n0 = refute_box(refuter, lo, hi, deadline, quick)
        if verdict != "open" or n0 < quick or time.perf_counter() >= deadline:
            stats["assignment_quick"] = stats.get("assignment_quick", 0) + 1
            return verdict, n0

        pr = refuter.k.propagate(lo, hi)
        if not pr[0]:
            return "refuted", 0
        sp = {k: v for k, v in refuter.spec.items() if not k.startswith("meta_")}
        sp["global_lo"] = np.asarray(pr[1], dtype=np.float64)
        sp["global_hi"] = np.asarray(pr[2], dtype=np.float64)
        why: list = []
        t = time.perf_counter()
        out = presolve_spec(
            sp,
            deadline=deadline,
            merge_duplicates=True,
            drop_implied_rows=True,
            why=why,
        )
        stats["assignment_presolve_s"] = stats.get("assignment_presolve_s", 0.0) + (
            time.perf_counter() - t
        )
        if out is not None:
            stats["assignment_presolved"] = stats.get("assignment_presolved", 0) + 1
            eng = _ReducedKernelNodeLP(refuter.lp_arg, out[0])
            cap = max(max_nodes, _REDUCED_REFUTE_NODES)
            rlo, rhi = eng.lo0.copy(), eng.hi0.copy()
            if _assignment_obbt_enabled():
                box = _assignment_obbt(eng, rlo, rhi, deadline, threads, stats)
                if box is None:
                    stats["assignment_obbt_refuted"] = stats.get("assignment_obbt_refuted", 0) + 1
                    return "refuted", n0
                rlo, rhi = box
            verdict, _, n = refute_box(eng, rlo, rhi, deadline, cap)
            return verdict, n0 + n
        key = f"assignment_presolve_{why[0] if why else 'none'}"
        stats[key] = stats.get(key, 0) + 1
        verdict, _, n = refute_box(refuter, lo, hi, deadline, max(max_nodes - n0, 0))
        return verdict, n0 + n
    verdict, _, n = refute_box(refuter, lo, hi, deadline, max_nodes)
    return verdict, n


def _kernel_engine_enabled() -> bool:
    """``DISCOPT_LP_DIVE_KERNEL``: relax the dive's nodes with the native kernel's
    closed-form patcher when its producer takes the model (default ON; ``=0`` keeps
    the Python build on every node). Not a solver-math switch: the dive's LP only
    steers a heuristic whose points are verified on the declared model."""
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_LP_DIVE_KERNEL", default=True)


def _steer_with_kernel() -> bool:
    """Whether the kernel's LP steers the dive (default) or only refutes
    (``DISCOPT_LP_DIVE_STEER=python``: the full Python build steers, 0.3-0.6 s a node).

    Both relaxations are equally tight on gastrans (60 of 60 random objectives agree,
    section 147.13); what made Python steering look better was its propagation. With
    the DAG FBBT in the kernel engine, at 120 s on the 10 feasible gastrans: kernel
    steering 7 found in 31.8-45.8 s, Python steering 8 in 43-67 s. The Python route is
    kept as the documented alternative: it found freezing30_95, which the kernel route
    did not, at about 1.4 times the wall."""
    import os

    return os.environ.get("DISCOPT_LP_DIVE_STEER", "kernel").strip().lower() != "python"


def make_node_lp(
    model,
    highspy,
    flb: np.ndarray,
    fub: np.ndarray,
    stats: dict,
    deadline: Optional[float] = None,
) -> Optional[_NodeLP]:
    """The kernel engine when its producer takes ``model`` at the FBBT box, else the
    Python engine. ``stats["engine"]`` records which, and why not the kernel.
    ``highspy`` is the ``highspy`` module or :data:`RUST` (:func:`lp_engine_arg`).

    ``deadline`` bounds the producer's relaxation builds (#2491): on
    routingdelay_bigm the spec took 51.2 s inside a 20 s ``lp_dive``. Past it the
    producer declines and the dive, which checks the same deadline, stops.

    ``None`` when ``deadline`` has passed before the Python engine is built (#2492):
    the dive could not use it, and on pedigree_ex1058 building it took 0.52 s past
    the dive's deadline, after the kernel spec build had reached it."""
    if _kernel_engine_enabled():
        from discopt._relax.spatial_producer import build_spatial_kernel_spec

        t = time.perf_counter()
        spec = build_spatial_kernel_spec(model, bounds=(flb, fub), deadline=deadline)
        stats["spec_s"] = round(time.perf_counter() - t, 3)
        if spec is not None:
            stats["engine"] = "kernel"
            return _KernelNodeLP(model, highspy, spec)
        stats["engine_note"] = (
            "the kernel spec build reached the deadline"
            if deadline is not None and time.perf_counter() >= deadline
            else "the kernel producer declined the model"
        )
    if deadline is not None and time.perf_counter() >= deadline:
        stats["engine_note"] = stats.get("engine_note", "") or "the deadline passed"
        return None
    stats["engine"] = "python"
    return _NodeLP(model, highspy)


def nonlinear_columns(model, rel) -> np.ndarray:
    """Flat columns that appear in a nonlinear term of the relaxer's inventory."""
    from discopt._relax.obbt import _flat_indices

    cols: set[int] = set()
    terms = rel._terms
    for a, b in terms.bilinear:
        cols.update((int(a), int(b)))
    for a, _p in terms.monomial:
        cols.add(int(a))
    for trio in terms.trilinear:
        cols.update(int(j) for j in trio)
    for group in terms.multilinear:
        cols.update(int(j) for j in group)
    for expr in terms.general_nl:
        cols.update(int(j) for j in _flat_indices(expr, model))
    return np.array(sorted(cols), dtype=np.int64)


def _obbt_presolve_enabled() -> bool:
    """``DISCOPT_LP_DIVE_OBBT_PRESOLVE`` (#2595), read at call time. Default ON;
    ``=0`` probes the unreduced LP.

    Probe the OBBT round's LP (HiGHS engine) after a primal-only presolve
    (:mod:`discopt._lp_primal_presolve`): the same minimum and maximum of every column,
    on a smaller LP, and one probe for every original column the presolve maps onto the
    same reduced column. On the gastrans582 kernel node LP: 15311 x 5243 -> about
    10300 x 3100 in 0.17-0.21 s, probes 730 -> 469 and 783 -> 523 per round, the two
    rounds 4.2 + 5.8 s -> 2.2 + 3.4 s, the same boxes. Not solver math: the dive's boxes
    only steer a heuristic whose points are verified on the declared model. Graduated on
    its CLAUDE.md section 5 panel (``performance-plan.md`` section 192.8,
    ``docs/dev/flag-retirement-audit.md``).
    """
    return strict_flag("DISCOPT_LP_DIVE_OBBT_PRESOLVE")


def _run_shares(work, threads: int) -> None:
    """``work(k)`` for each ``k < threads``, on a thread each; one after the other where
    the interpreter cannot start a thread. Pyodide cannot, and it has no ``highspy``
    either, so the dive reaches this there since the Rust engine is its default (#2676)."""
    from discopt.solver import _os_threads_available

    if not _os_threads_available():
        for k in range(threads):
            work(k)
        return
    workers = [threading.Thread(target=work, args=(k,)) for k in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()


def _highs_stated(lp, hs):
    """``(A, row_lo, row_hi, col_lo, col_hi)`` of a HiGHS LP, ``inf`` for infinity."""
    inf = hs.kHighsInf
    n, m = int(lp.num_col_), int(lp.num_row_)
    parts = (
        np.asarray(lp.a_matrix_.value_, dtype=np.float64),
        np.asarray(lp.a_matrix_.index_, dtype=np.int64),
        np.asarray(lp.a_matrix_.start_, dtype=np.int64),
    )
    # The kernel engine passes its matrix column-wise, the Python engine row-wise.
    if lp.a_matrix_.format_ == hs.MatrixFormat.kRowwise:
        A = _sp.csr_matrix(parts, shape=(m, n))
    else:
        A = _sp.csc_matrix(parts, shape=(m, n))
    return A, *(
        _open_sides(v, inf) for v in (lp.row_lower_, lp.row_upper_, lp.col_lower_, lp.col_upper_)
    )


def _open_sides(v, inf: float) -> np.ndarray:
    """``v`` with every entry at or past ``inf`` in magnitude infinite."""
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= -inf, -np.inf, np.where(v >= inf, np.inf, v))


def _reduce_for_obbt(stated, deadline: float, stats: dict):
    """The primal presolve of the LP ``stated`` (``(A, row_lo, row_hi, col_lo,
    col_hi)``), or ``None`` (the caller probes the LP as it is) when it finds the LP
    empty or runs past a quarter of what is left."""
    from discopt._lp_primal_presolve import presolve

    t = time.perf_counter()
    budget = time.perf_counter() + 0.25 * max(0.0, deadline - time.perf_counter())
    A, row_lo, row_hi, col_lo, col_hi = stated
    red = presolve(A, row_lo, row_hi, col_lo, col_hi, deadline=budget)
    stats["obbt_presolve_s"] = round(time.perf_counter() - t, 3)
    if red is None:
        stats["obbt_presolve_declined"] = 1
        return None
    stats["obbt_presolve_rows"] = red.stats["rows"]
    stats["obbt_presolve_cols"] = red.stats["cols"]
    return red


def _obbt_round_reduced(
    hs, red, lb, ub, cols, deadline, threads, stats, stop
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """:func:`obbt_round` on the reduced LP ``red`` (``_lp_primal_presolve.ReducedLP``).

    Every probed original column ``j`` is ``a[j] * xr[k[j]] + b[j]``: its minimum and
    maximum are those of reduced column ``k[j]``, mapped. The probes run over the
    distinct reduced columns, split statically over ``threads`` LP models (HiGHS, or
    the Rust engine's when ``hs`` is ``None``), with the
    greedy order and the filtering of :func:`obbt_round` in reduced space; a reduced
    column's own bounds (implied by the LP) stand where no probe ran.
    """
    Ar = red.A
    nr = int(Ar.shape[1])
    if hs is None:
        rlp = _RustLp(
            _sp.csc_matrix(Ar), red.row_lo, red.row_hi, np.zeros(nr), red.col_lo, red.col_hi
        )
    else:
        inf = hs.kHighsInf
        lp = hs.HighsLp()
        lp.num_col_ = nr
        lp.num_row_ = int(Ar.shape[0])
        lp.col_cost_ = np.zeros(nr)
        lp.col_lower_ = np.where(np.isfinite(red.col_lo), red.col_lo, -inf)
        lp.col_upper_ = np.where(np.isfinite(red.col_hi), red.col_hi, inf)
        lp.row_lower_ = np.where(np.isfinite(red.row_lo), red.row_lo, -inf)
        lp.row_upper_ = np.where(np.isfinite(red.row_hi), red.row_hi, inf)
        lp.a_matrix_.format_ = hs.MatrixFormat.kColwise
        lp.a_matrix_.start_ = Ar.indptr.astype(np.int32)
        lp.a_matrix_.index_ = Ar.indices.astype(np.int32)
        lp.a_matrix_.value_ = Ar.data
    cols = np.asarray(cols, dtype=np.int64)
    kj = red.k[cols]
    ks = np.unique(kj[kj >= 0])
    rlo = red.col_lo.copy()
    rhi = red.col_hi.copy()
    infeasible = [False]
    counts = [0] * threads
    unsolved = [0] * threads

    def work(t: int) -> None:
        probe = _RustProbe(rlp) if hs is None else _HighsProbe(hs, lp)
        mine = ks[t::threads]
        todo = np.ones((2, mine.size), dtype=bool)
        cost = np.zeros(nr)
        x: Optional[np.ndarray] = None
        while todo.any():
            if infeasible[0] or (stop is not None and stop.is_set()):
                return
            if x is None:
                side, pos = np.argwhere(todo)[0]
            else:
                lo_m = np.maximum(rlo[mine], -_INF)
                hi_m = np.minimum(rhi[mine], _INF)
                xm = x[mine]
                w = np.maximum(hi_m - lo_m, 1e-9)
                d = np.stack(((xm - lo_m) / w, (hi_m - xm) / w))
                d[~todo] = np.inf
                side, pos = np.unravel_index(int(np.argmin(d)), d.shape)
            todo[side, pos] = False
            k = int(mine[pos])
            sense = 1.0 if side == 0 else -1.0
            left = deadline - time.perf_counter()
            if left <= 0.0:
                return
            cost[:] = 0.0
            cost[k] = sense
            st, obj, xs = probe.minimize(cost, left)
            counts[t] += 1
            if st == "infeasible":
                infeasible[0] = True
                return
            if st != "optimal":
                unsolved[t] += 1
                continue
            x = xs
            v = sense * obj
            if sense > 0:
                rlo[k] = max(rlo[k], v)
            else:
                rhi[k] = min(rhi[k], v)
            xm = x[mine]
            todo[0] &= ~(xm <= rlo[mine] + 1e-9)
            todo[1] &= ~(xm >= rhi[mine] - 1e-9)

    _run_shares(work, threads)
    stats["obbt_lps"] = int(sum(counts))
    stats["obbt_unsolved"] = int(sum(unsolved))
    stats["obbt_probe_targets"] = int(ks.size)
    if infeasible[0]:
        return None
    nl, nu = lb.copy(), ub.copy()
    a = red.a[cols]
    b = red.b[cols]
    const = kj < 0
    if np.any(const):
        cj, cb = cols[const], b[const]
        pad = _OBBT_MARGIN * (1.0 + np.abs(cb))
        nl[cj] = np.maximum(nl[cj], cb - pad)
        nu[cj] = np.minimum(nu[cj], cb + pad)
    var = ~const
    if np.any(var):
        vj, va, vb, vk = cols[var], a[var], b[var], kj[var]
        r_lo, r_hi = rlo[vk], rhi[vk]
        with np.errstate(invalid="ignore"):
            m_lo = np.where(va > 0, va * r_lo, va * r_hi) + vb
            m_hi = np.where(va > 0, va * r_hi, va * r_lo) + vb
        # The same pad as the unreduced round, on the mapped value: the presolve's
        # maps reproduce a column's extremes to a relative 1e-9 (section 192.8), well
        # inside it. A larger pad here was enough to move the dive (192.8).
        for vals, lower in ((m_lo, True), (m_hi, False)):
            ok = np.isfinite(vals)
            pad = _OBBT_MARGIN * (1.0 + np.abs(vals))
            tgt = vj[ok]
            if lower:
                nl[tgt] = np.maximum(nl[tgt], (vals - pad)[ok])
            else:
                nu[tgt] = np.minimum(nu[tgt], (vals + pad)[ok])
    return np.minimum(nl, nu), np.maximum(nl, nu)


def obbt_round(
    node_lp: _NodeLP,
    lb: np.ndarray,
    ub: np.ndarray,
    cols: np.ndarray,
    deadline: float,
    threads: int,
    stats: dict,
    stop: Optional[threading.Event] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """One filtered OBBT round over ``cols``; ``None`` if the LP is infeasible.

    ``stop``, when set, ends the round as the deadline does: each thread stops before
    its next LP, and the bounds proved so far are returned.

    Columns are split statically (``cols[k::threads]``), each thread on its own LP
    model, and each thread filters only by its own LP points, so the result does not
    depend on thread timing, only on how far each thread got by ``deadline``.
    """
    hs = node_lp.highspy
    if hs is None:
        rlp = node_lp.rust_lp(lb, ub)
        N = rlp.n
    else:
        lp, N = node_lp.lp(lb, ub)
    if _obbt_presolve_enabled():
        stated = rlp.stated if hs is None else _highs_stated(lp, hs)
        red = _reduce_for_obbt(stated, deadline, stats)
        if red is not None:
            return _obbt_round_reduced(hs, red, lb, ub, cols, deadline, threads, stats, stop)
    nl, nu = lb.copy(), ub.copy()
    infeasible = [False]
    counts = [0] * threads
    unsolved = [0] * threads

    def work(k: int) -> None:
        probe = _RustProbe(rlp) if hs is None else _HighsProbe(hs, lp)
        mine = np.asarray(cols[k::threads], dtype=np.int64)
        # Open bounds of this thread's columns: [0] the lower, [1] the upper.
        todo = np.ones((2, mine.size), dtype=bool)
        cost = np.zeros(N)
        x: Optional[np.ndarray] = None
        while todo.any():
            if infeasible[0] or (stop is not None and stop.is_set()):
                return
            # Greedy order (Gleixner et al. 2017, SCIP's ``prop/obbt``): next, the
            # open bound nearest the last LP point, relative to the column's width, so
            # the warm start is close to the new optimum. Before the first LP point,
            # the first open bound.
            if x is None:
                side, pos = np.argwhere(todo)[0]
            else:
                xm = x[mine]
                w = np.maximum(nu[mine] - nl[mine], 1e-9)
                d = np.stack(((xm - nl[mine]) / w, (nu[mine] - xm) / w))
                d[~todo] = np.inf
                side, pos = np.unravel_index(int(np.argmin(d)), d.shape)
            todo[side, pos] = False
            j = int(mine[pos])
            sense = 1.0 if side == 0 else -1.0
            left = deadline - time.perf_counter()
            if left <= 0.0:
                return
            cost[:] = 0.0
            cost[j] = sense
            st, obj, xs = probe.minimize(cost, left)
            counts[k] += 1
            if st == "infeasible":
                infeasible[0] = True
                return
            if st != "optimal":
                unsolved[k] += 1
                continue
            v = sense * obj
            pad = _OBBT_MARGIN * (1.0 + abs(v))
            if sense > 0:
                nl[j] = max(nl[j], v - pad)
            else:
                nu[j] = min(nu[j], v + pad)
            # Filtering: a column at its bound in this LP point cannot move
            # that bound further.
            x = xs[: lb.size]
            xm = x[mine]
            todo[0] &= ~(xm <= nl[mine] + 1e-9)
            todo[1] &= ~(xm >= nu[mine] - 1e-9)

    _run_shares(work, threads)
    stats["obbt_lps"] = int(sum(counts))
    stats["obbt_unsolved"] = int(sum(unsolved))
    if infeasible[0]:
        return None
    return np.minimum(nl, nu), np.maximum(nl, nu)


def _branch_integral(stack, lo, hi, basis, ints, free, v) -> None:
    """Keep the rest of an integral node's box after its assignment ``v`` failed.

    Dropping the node would discard every other assignment in its box: on
    gastrans582_warm15_95 that emptied the tree ("search exhausted") although the
    reference point lies in the OBBT box and its assignment passes the LP guard
    (section 147.12). Split the first free integer ``j`` at ``v_j`` into ``< v_j``,
    ``> v_j`` and ``= v_j``; the three children cover the box, and the one that moves
    ``j`` off ``v_j`` is explored first, so the next leaf is a different assignment.
    """
    k = np.flatnonzero(free)
    if not k.size:
        return
    j, vj = int(ints[k[0]]), float(v[k[0]])
    eq_l, eq_u = lo.copy(), hi.copy()
    eq_l[j] = eq_u[j] = vj
    stack.append((eq_l, eq_u, basis))
    if lo[j] <= vj - 1.0:
        dn = hi.copy()
        dn[j] = vj - 1.0
        stack.append((lo, dn, basis))
    if hi[j] >= vj + 1.0:
        up = lo.copy()
        up[j] = vj + 1.0
        stack.append((up, hi, basis))


class _Tree:
    """The dive's open nodes, expanded depth first by several workers.

    Each worker dives in its own subtree: it takes the newest node it opened, and when
    it has none, the oldest node of another worker, the alternative nearest the root.
    After :data:`_JUMP_NODES` nodes of its own it leaves its subtree for such a node too.
    With all workers on one stack they crowd into the subtree the serial search is in:
    on gastrans582_warm15_95 that took 2.7 times the nodes and no assignment.

    The calling thread is a worker too, and the only one that takes integer assignments
    (refutation, then the completion NLP), which go before any node: so the evaluator
    and the caller's callbacks stay on one thread, and with one worker the order is that
    of the serial depth-first search.
    """

    def __init__(self, nodes: list, workers: int, max_nodes: int, deadline: float, stop) -> None:
        self.open: list[list] = [nodes] + [[] for _ in range(workers - 1)]
        self.assignments: list = []
        self.cv = threading.Condition()
        self.max_nodes, self.deadline, self.stop = max_nodes, deadline, stop
        self.nodes = self.refuted = self.dropped = self.completions = 0
        self.jumps = 0
        self.since_jump = [0] * workers  # nodes each worker solved since it last jumped
        self.busy = 0
        self.done = False
        self.error: Optional[BaseException] = None

    def push(self, w: int, children: list, nodes=0, refuted=0, dropped=0, assignment=None) -> None:
        """Record one step's outcome and its children, which worker ``w`` dives into (the
        last first)."""
        with self.cv:
            self.nodes += nodes
            self.since_jump[w] += nodes
            self.refuted += refuted
            self.dropped += dropped
            self.open[w].extend(children)
            if assignment is not None:
                self.assignments.append(assignment)
            self.cv.notify_all()

    def unfinished(self) -> bool:
        return bool(any(self.open) or self.assignments)

    def _over(self) -> bool:
        return (
            self.done
            or self.nodes >= self.max_nodes
            or time.perf_counter() >= self.deadline
            or _stopped(self.stop)
        )

    def _take(self, w: int):
        """``(node, assignment)``, one of them ``None``; both at the end of the search."""
        with self.cv:
            while True:
                # One left at the deadline stays open: taken, it would count as tried.
                late = time.perf_counter() >= self.deadline or _stopped(self.stop)
                if w == 0 and self.assignments and not (self.done or late):
                    self.busy += 1
                    return None, self.assignments.pop()
                if self._over() or not (self.unfinished() or self.busy):
                    self.cv.notify_all()
                    return None, None
                if self.since_jump[w] >= _JUMP_NODES and sum(map(len, self.open)) > 1:
                    self.since_jump[w] = 0
                    self.jumps += 1
                    self.busy += 1
                    return max(self.open, key=len).pop(0), None
                if self.open[w]:
                    self.busy += 1
                    return self.open[w].pop(), None
                other = max(self.open, key=len)
                if other:
                    self.busy += 1
                    return other.pop(0), None
                # A timeout only for the deadline and the stop event, which notify nobody.
                self.cv.wait(0.05)

    def _work(self, w: int, expand, try_assignment) -> Optional[np.ndarray]:
        while True:
            node, assignment = self._take(w)
            if node is None and assignment is None:
                return None
            try:
                if node is not None:
                    expand(w, node)
                else:
                    pt = try_assignment(assignment)
                    if pt is not None:
                        self.finish()
                        return np.asarray(pt)
            finally:
                with self.cv:
                    self.busy -= 1
                    self.cv.notify_all()

    def finish(self, error: Optional[BaseException] = None) -> None:
        with self.cv:
            self.done = True
            self.error = self.error or error
            self.cv.notify_all()

    def search(self, expand, try_assignment) -> Optional[np.ndarray]:
        """The first point ``try_assignment`` returns, or ``None`` when the tree, the
        nodes or the time run out. A helper's exception is raised here."""
        from discopt.solver import _os_threads_available

        def helper(w: int) -> None:
            try:
                self._work(w, expand, None)
            except BaseException as e:  # re-raised below, on the calling thread
                self.finish(e)

        helpers = []
        if _os_threads_available():
            helpers = [
                threading.Thread(target=helper, args=(w,), daemon=True)
                for w in range(1, len(self.open))
            ]
        for h in helpers:
            h.start()
        try:
            pt = self._work(0, expand, try_assignment)
        finally:
            self.finish()
            for h in helpers:
                h.join()
        if self.error is not None:
            raise self.error
        return pt


def search(
    model,
    deadline: float,
    complete: Callable[[np.ndarray, np.ndarray, np.ndarray], Optional[np.ndarray]],
    *,
    threads: int = 4,
    obbt_share: float = 0.35,
    obbt_rounds: int = 2,
    max_nodes: int = 10_000,
    stats: Optional[dict] = None,
    refute_nodes: int = 60,
    refute_share: float = 0.25,
    stop: Optional[threading.Event] = None,
    tree_threads: int = 1,
) -> Optional[np.ndarray]:
    """Run FBBT, OBBT and the dive; return the first point ``complete`` accepts.

    ``complete(lb, ub, x_lp)`` is handed the FBBT box with the integers fixed and
    propagated, and the node's LP point; it returns a verified point or ``None``.
    ``stop``, when set, ends the search at its next OBBT LP or node, with
    ``stats["reason"] = "stopped"``; a call already running (the spec build, one
    refutation, one completion) finishes first.

    ``threads`` runs OBBT and the refuter's OBBT. ``tree_threads`` nodes are expanded at
    once where the kernel's node LP is solved by the Rust engine (see :class:`_Tree`);
    elsewhere, and with 1, the search is the serial depth-first one.
    """
    from discopt._repr_cache import readonly_model_repr
    from discopt.heuristics import _box, _int_mask

    highspy = lp_engine_arg()
    stats = {} if stats is None else stats
    stats["lp_engine"] = RUST if highspy == RUST else "highs"
    t0 = time.perf_counter()
    rep = readonly_model_repr(model)
    lb0, ub0 = _box(model)
    lb0 = np.asarray(lb0, dtype=np.float64)
    ub0 = np.asarray(ub0, dtype=np.float64)
    sizes = _block_sizes(model)
    r = _propagate(rep, sizes, lb0, ub0, _ms_left(deadline))
    if r is None:
        stats["reason"] = "FBBT proves the box empty"
        return None
    flb, fub = np.asarray(r[0], float), np.asarray(r[1], float)
    im = _int_mask(model)
    ints = np.flatnonzero(im)
    if ints.size == 0:
        stats["reason"] = "no integer columns"
        return None

    eng = make_node_lp(model, highspy, flb, fub, stats, deadline=deadline)
    if eng is None:
        stats["reason"] = "time limit"
        return None
    refuter: Optional[_KernelNodeLP] = eng if isinstance(eng, _KernelNodeLP) else None
    if refuter is not None and not _steer_with_kernel():
        node_lp: _NodeLP = _NodeLP(model, highspy)
    else:
        node_lp = eng
    stats["steer"] = node_lp.engine
    n0 = flb.size
    if isinstance(node_lp, _KernelNodeLP):
        # Boxes are over the lifted columns; the original ones are the first n0.
        cols = node_lp.operand_columns()
        pr = node_lp.propagate(node_lp.lo0.copy(), node_lp.hi0.copy(), deadline)
        if pr is None:
            stats["reason"] = "the kernel's FBBT proves the box empty"
            return None
        lb, ub = pr
    else:
        n_rel = sum(int(v.size) for v in node_lp.rel._model._variables)
        if n_rel != n0:
            stats["reason"] = f"relaxer has {n_rel} columns, model {n0}"
            return None
        cols = nonlinear_columns(model, node_lp.rel)
        lb, ub = flb, fub
    stats["setup_s"] = round(time.perf_counter() - t0, 3)

    # OBBT over the nonlinear continuous columns, under its share of what is left.
    cols = cols[(cols < n0)]
    cols = cols[~im[cols] & (fub[cols] - flb[cols] > 1e-6)]
    stats["obbt_cols"] = int(cols.size)
    left = deadline - time.perf_counter()
    t1 = time.perf_counter()
    obbt_deadline = t1 + obbt_share * max(left, 0.0)
    stats["obbt_lps"] = 0
    for rd in range(obbt_rounds):
        if not cols.size or time.perf_counter() >= obbt_deadline or _stopped(stop):
            break
        rstats: dict = {}
        ob = obbt_round(node_lp, lb, ub, cols, obbt_deadline, threads, rstats, stop)
        stats["obbt_lps"] += rstats.get("obbt_lps", 0)
        stats["obbt_unsolved"] = stats.get("obbt_unsolved", 0) + rstats.get("obbt_unsolved", 0)
        if ob is None:
            stats["reason"] = "the root LP is infeasible"
            return None
        rr = node_lp.propagate(ob[0], ob[1], deadline)
        if rr is None:
            stats["obbt_box_refuted_by_fbbt"] = True
            break
        lb, ub = rr
        stats["obbt_rounds"] = rd + 1
    stats["obbt_s"] = round(time.perf_counter() - t1, 3)
    cont = ~im
    w = (ub - lb)[:n0]
    stats["box_logvol"] = round(float(np.sum(np.log(np.clip(w, 1e-9, 1e6)[cont]))), 1)

    # Only on the Rust engine: several ``Highs`` node LPs at once in one process ended in
    # a segmentation fault, and the Python engine's relaxer is one mutable object.
    parallel = isinstance(node_lp, _KernelNodeLP) and highspy == RUST
    workers = max(1, int(tree_threads)) if parallel else 1
    stats["tree_threads"] = workers
    run = _Tree([(lb, ub, None)], workers, max_nodes, deadline, stop)

    def branch_rest(w, lo, hi, basis, free, v, refuted=1) -> None:
        children: list = []
        _branch_integral(children, lo, hi, basis, ints, free, v)
        run.push(w, children, refuted=refuted)

    def expand(w: int, node: tuple) -> None:
        """One node: propagate, solve its LP, and push its children, or the integer
        assignment its LP point rounds to."""
        lo, hi, basis = node
        rr = node_lp.propagate(lo, hi, deadline)
        if rr is None:
            run.push(w, [], refuted=1)
            return
        lo, hi = rr
        st, x, basis2 = node_lp.solve(lo, hi, basis, deadline)
        if st != "optimal":
            # Unless proved empty, the subtree is dropped, so the search is no longer
            # exhaustive.
            bad = st == "infeasible"
            run.push(w, [], nodes=1, refuted=int(bad), dropped=int(not bad))
            return
        xi = x[ints]
        frac = np.abs(xi - np.round(xi))
        free = (hi[ints] - lo[ints]) > 0.5
        if not np.any(free & (frac > _INT_TOL)):
            v = np.clip(np.round(xi), lo[ints], hi[ints])
            run.push(w, [], nodes=1, assignment=(w, lo, hi, basis2, x, free, v))
            return
        j = int(ints[int(np.argmax(np.where(free, frac, -1.0)))])
        xj = float(x[j])
        down_u = hi.copy()
        down_u[j] = np.floor(xj)
        up_l = lo.copy()
        up_l[j] = np.ceil(xj)
        down = (lo, down_u, basis2)
        up = (up_l, hi, basis2)
        near, far = (down, up) if xj - np.floor(xj) < 0.5 else (up, down)
        children = [far, near]
        batch = free & (frac <= _INT_TOL)
        if np.any(batch):
            bl, bu = lo.copy(), hi.copy()
            vals = np.round(xi[batch])
            bl[ints[batch]] = vals
            bu[ints[batch]] = vals
            children.append((bl, bu, basis2))
        run.push(w, children, nodes=1)

    def try_assignment(a: tuple) -> Optional[np.ndarray]:
        """Refute one integer assignment, or complete it by NLP: the verified point,
        or ``None`` with the rest of its node's box pushed."""
        w, lo, hi, basis, x, free, v = a
        fl, fu = flb.copy(), fub.copy()
        fl[ints] = v
        fu[ints] = v
        rc = _propagate(rep, sizes, fl, fu, _ms_left(deadline))
        if rc is None:
            branch_rest(w, lo, hi, basis, free, v)
            return None
        # Refute the assignment on the steering box before paying for an NLP: the
        # node box with the integers fixed, propagated, and its LP rebuilt. On
        # gastrans this refuted all 6 assignments SCIP proves infeasible, at
        # 0.25-1.6 s each, and passed the feasible one; the NLP spent up to
        # 3 x nlp_cap failing on each (section 147.12).
        sl, su = lo.copy(), hi.copy()
        sl[ints] = v
        su[ints] = v
        rs = node_lp.propagate(sl, su, deadline)
        if rs is None:
            branch_rest(w, lo, hi, basis, free, v)
            return None
        if refuter is not None:
            # Refute by spatial branch and bound on the kernel's relaxation
            # before paying for an NLP (up to 3 x ``nlp_cap`` per failure).
            if refuter is node_lp:
                ra, rb = rs
            else:
                ra, rb = refuter.lo0.copy(), refuter.hi0.copy()
                ra[:n0] = np.maximum(ra[:n0], rs[0][:n0])
                rb[:n0] = np.minimum(rb[:n0], rs[1][:n0])
            left = deadline - time.perf_counter()
            verdict, rn = refute_assignment(
                refuter,
                ra,
                rb,
                time.perf_counter() + refute_share * max(left, 0.0),
                refute_nodes,
                stats,
                threads=threads,
            )
            stats["refute_nodes"] = stats.get("refute_nodes", 0) + rn
            dead = verdict == "refuted"
        else:
            dead = node_lp.solve(rs[0], rs[1], None, deadline)[0] == "infeasible"
        if dead:
            stats["assignments_refuted"] = stats.get("assignments_refuted", 0) + 1
            branch_rest(w, lo, hi, basis, free, v)
            return None
        run.completions += 1
        pt = complete(np.asarray(rc[0], float), np.asarray(rc[1], float), x[:n0])
        if pt is None:
            branch_rest(w, lo, hi, basis, free, v, refuted=0)
        return pt

    pt = run.search(expand, try_assignment)
    stats.update(nodes=run.nodes, refuted=run.refuted, completions=run.completions)
    if run.jumps:
        stats["jumps"] = run.jumps
    if pt is not None:
        return pt
    dropped = run.dropped
    stats["dropped"] = dropped
    if node_lp.other_status:
        stats["lp_other_status"] = dict(node_lp.other_status)
    if _stopped(stop) and run.unfinished():
        stats["reason"] = "stopped"
    if "reason" not in stats:
        if time.perf_counter() >= deadline:
            stats["reason"] = "time limit"
        elif run.nodes >= max_nodes:
            stats["reason"] = "node limit"
        elif dropped:
            stats["reason"] = f"tree done, {dropped} unsolved node LPs dropped"
        else:
            stats["reason"] = "search exhausted"
    return None
