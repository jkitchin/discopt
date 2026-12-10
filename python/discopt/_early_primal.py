"""Cheap root primal heuristics, run before the solve's setup phases (#2471).

On the 233 MINLPLib instances where discopt found no feasible point in 30 s and SCIP
10 did, SCIP's first point came from a cheap root heuristic (``feaspump``,
``clique``, ``trivial``, ``shiftandpropagate``, ...) at a median 1.7 s. discopt's
own finders run after the setup phases (root presolve, convexity classification,
relaxation builds), which on many of those instances use the whole budget first
(#2469). This module runs a small set of cheap, bounded heuristics *before* those
phases, from :meth:`Model.solve`, on the declared model:

1. the trivial points (zero, lower bounds, upper bounds;
   :func:`~discopt._relax.primal_heuristics.trivial_points`) and a lock point (each
   column at the bound its linear rows lock less);
2. Feasibility Jump (:func:`discopt._rust.feasibility_jump_rows`, the HiGHS port the
   MILP driver runs) over the model's linear rows;
3. a clique dive and a shift-and-propagate dive
   (:func:`discopt._rust.fix_and_propagate_rows`) over the same rows;
4. when no candidate is feasible as it stands, a sub-NLP polish
   (:func:`~discopt._relax.primal_heuristics.subnlp`: integers fixed, continuous
   part re-solved) of the candidates in turn, until one verifies.

The rows are the model's linear rows plus, since #2493, every row whose quadratic
terms all multiply two binary columns, linearized exactly (:func:`linear_rows`);
other nonlinear rows enter through the verification and the polish. Also since
#2493, the model's declared starting point (``Model._initial_point``, a ``.nl``
file's ``x`` segment) is the first candidate (:func:`start_point`). Every point is a
candidate: it becomes the :class:`EarlySeed` only when the caller's verifier
(``verify_point`` on the declared model) accepts it.

When nothing above verifies, a last resort (#2493): HiGHS's first incumbent of the
MILP over the same rows (:func:`milp_point`), verified and polished like the others.

#2493, measured at 30 s on the four instances it names: telecomsp_metro (all 3528
nonlinear rows are binary products; the pass saw only its 1550 linear rows) gets a
Feasibility Jump point over the linearized rows, arki0011's own starting point is
feasible at the best known objective, and crudeoil_lee2_09 gets the MILP point in
1.7 s. gabriel02 is still missed. The §5 panel is in
``docs/dev/minlp-primal-heuristics-plan.md`` ("#2493").

The seed is published on a context variable for the rest of the solve. Three
consumers read it, each the way the #2436 trivial point is read, so a seed never
displaces a point the solve finds on its own:

* the native kernel's seed takes it when its own seed search finds nothing better
  (an integer model then skips the capped unseeded trial);
* the Python tree injects it at the end of the root when no root heuristic found a
  point (an incumbent injected earlier turns the root finders into budget-gated
  improvers, the #2436 lesson);
* :meth:`Model.solve` adopts it when the route returns no incumbent at all, with the
  checks of the #1440 declined-incumbent adoption.

Measured (entry experiment, standalone, 15 s per instance): on 181 of the 233 named
in #2469, items 1-4 found a verified point on 76. The in-solve §5 panel is in
``docs/dev/minlp-primal-heuristics-plan.md`` ("#2471").

Switch: ``Model.solve(heuristics={"early_primal": ...})`` /
``DISCOPT_HEUR_EARLY_PRIMAL``; default ON since that panel, ``off`` opts out. It does not
run under ``deterministic`` (its candidates and polish are wall-budgeted, #912).
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

import numpy as np

from discopt import _heuristic_ledger
from discopt.constants import DEFAULT_VARIABLE_BOUND

logger = logging.getLogger(__name__)

#: The heuristic key (``solver_tuning.HEURISTIC_KEYS``) and ledger name.
KEY = "early_primal"

#: Wall budget of the pass: this fraction of the time limit, clamped to
#: ``[_BUDGET_MIN_S, _BUDGET_MAX_S]``. SCIP's first point on the 233 came at a median
#: 1.7 s; the pass at 30 s gets 3 s.
_BUDGET_FRAC = 0.1
_BUDGET_MIN_S = 0.5
_BUDGET_MAX_S = 5.0
#: Per-call caps inside the pass.
_FJ_CAP_S = 1.0
_DIVE_CAP_S = 1.0
_SUBNLP_CAP_S = 2.0
#: Share of the time left that the last-resort MILP (:func:`milp_point`) may use;
#: the rest is kept for polishing its point.
_MILP_SHARE = 0.75

#: Polish order when no raw candidate verifies: the dives first (their integer part
#: satisfies every linear row), then Feasibility Jump, then the trivial points.
#: The model's declared starting point (#2493) goes last: it is polished only when
#: every point the heuristics built has failed.
_POLISH_ORDER = ("clique", "shift", "fj", "lock", "zero", "lower", "upper", "start")


def budget_seconds(time_limit: float) -> float:
    """The pass's wall budget for a solve with ``time_limit``."""
    tl = float(time_limit)
    if not math.isfinite(tl):
        return _BUDGET_MAX_S
    return min(_BUDGET_MAX_S, max(_BUDGET_MIN_S, _BUDGET_FRAC * max(tl, 0.0)))


@dataclass(frozen=True)
class EarlySeed:
    """A verified feasible point of the declared model found by :func:`run`."""

    #: Flat over the declared variables (``model._variables`` at solve entry).
    x: np.ndarray
    #: Objective in the model's own sense.
    objective: float
    #: The candidate it came from (``"clique"``, ``"fj+subnlp"``, ...).
    source: str
    #: Wall of the pass, seconds.
    wall: float
    #: Declared variable names, in order (to map ``x`` back to a result).
    names: tuple = field(default=())


_SEED: ContextVar[Optional[EarlySeed]] = ContextVar("discopt_early_primal_seed", default=None)

#: Per-process counters (tests and panels read them).
STATS: dict[str, float] = {
    "runs": 0,
    "seeds": 0,
    "kernel_seeded": 0,
    "tree_injected": 0,
    "result_adopted": 0,
}


def current_seed() -> Optional[EarlySeed]:
    """The active solve's early seed, or ``None``."""
    return _SEED.get()


@contextmanager
def seed_scope(seed: Optional[EarlySeed]) -> Iterator[None]:
    """Publish ``seed`` for the block. A nested solve sees ``None`` unless it publishes
    its own (its model is a different one)."""
    token = _SEED.set(seed)
    try:
        yield
    finally:
        _SEED.reset(token)


@contextmanager
def hidden() -> Iterator[None]:
    """Hide the seed for the block (a nested solve on another model)."""
    with seed_scope(None):
        yield


# --------------------------------------------------------------------- rows
@dataclass
class LinearRows:
    """The model's linear rows ``lo <= A x <= up`` over its flat columns."""

    A: Any  # scipy.sparse.csr_matrix
    lo: np.ndarray
    up: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    int_mask: np.ndarray
    #: Linear part of the objective, minimisation sense (zero when not available).
    c: np.ndarray
    n: int
    #: Rows of the model (linear or not).
    m_all: int
    #: Whether the row scan stopped at the deadline (``A`` then holds a prefix).
    truncated: bool = False
    #: Whether the objective is linear (``c`` is then all of it).
    obj_linear: bool = False
    #: Auxiliary columns after the model's ``n`` (#2493): one per distinct product
    #: ``x_i * x_j`` in a linearized row (a binary times a binary or bounded
    #: column). ``A``, ``lb``, ``ub``, ``int_mask`` and ``c`` cover ``n + n_aux``
    #: columns; a point of the model is the first ``n`` entries.
    n_aux: int = 0
    #: Rows of the model that are linear as written (``None``: every row of ``A``).
    #: ``A`` also holds the linearized binary-product rows and their product rows.
    m_lin: Optional[int] = None
    #: Model rows linearized exactly as products with a binary factor (#2493).
    m_binprod: int = 0

    @property
    def nint(self) -> int:
        return int(self.int_mask.sum())

    @property
    def n_linear(self) -> int:
        """Rows of the model that are linear as written."""
        return int(self.A.shape[0]) if self.m_lin is None else int(self.m_lin)


def _as_inf(a: np.ndarray) -> np.ndarray:
    """``DEFAULT_VARIABLE_BOUND`` (and the LP layer's 1e20) as ``f64`` infinities."""
    a = np.asarray(a, dtype=np.float64).copy()
    a[a <= -DEFAULT_VARIABLE_BOUND] = -np.inf
    a[a >= DEFAULT_VARIABLE_BOUND] = np.inf
    return a


def linear_rows(model, deadline: Optional[float] = None) -> Optional[LinearRows]:
    """The linear rows of ``model`` read off its Rust repr, or ``None`` when the repr's
    columns do not match the declared flat columns.

    A row whose quadratic terms each multiply a binary column by a binary or a
    bounded column is linearized exactly and joins the rows (#2493). Each distinct
    product ``x_i * x_j`` (``i != j``) becomes an auxiliary column ``y``:

    * two binaries: ``y`` in ``[0, 1]`` with ``y <= x_i``, ``y <= x_j`` and
      ``y >= x_i + x_j - 1``;
    * a binary ``z`` times a column ``x`` in a finite ``[L, U]`` (integer or
      continuous): ``y`` in ``[min(L, 0), max(U, 0)]`` with ``L z <= y <= U z`` and
      ``x - U (1 - z) <= y <= x - L (1 - z)``;

    and ``x_i * x_i`` of a binary is ``x_i``. At a binary point these rows force
    ``y = x_i x_j``, so a point whose binary entries are integral satisfies the
    linearized row exactly when it satisfies the model's row. A row with any other
    quadratic term (two non-binary columns, an unbounded factor, the square of a
    non-binary column) is left out. SCIP's nonlinear constraint handler does the same
    reformulation in presolve by default (``constraints/nonlinear/reformbinprods``,
    ``cons_nonlinear.c``, which also covers a binary times a bounded expression);
    here it only widens the rows the heuristics below read, and every candidate is
    still judged on the declared model.
    """
    import scipy.sparse as sp

    from discopt._repr_cache import readonly_model_repr
    from discopt.modeling.core import VarType

    if not model._variables:
        # A variable-free model (#1385) has no point to find.
        return None
    try:
        rep = readonly_model_repr(model)
    except Exception as exc:  # noqa: BLE001 -- the arena tape's refusal, same reasons
        # A model with no Rust repr (an opaque ``CustomCall``, an ndarray subscript,
        # an operator the core IR does not carry) reports it with several exception
        # types; ``_arena_tape.prepare_arena_tape`` records why an allowlist was wrong.
        # Not swallowed (§7): the solve path calls ``model_to_repr`` again, unguarded,
        # wherever it needs one, so a genuine defect still surfaces there. Only this
        # speculative pass declines. ``Exception``, not ``BaseException``: a pyo3
        # ``PanicException`` keeps propagating.
        logger.debug(
            "early primal: declined; model_to_repr refused: %s: %s", type(exc).__name__, exc
        )
        return None
    n = int(rep.n_vars)
    sizes = [int(np.prod(v.shape)) if v.shape else 1 for v in model._variables]
    if n != sum(sizes):
        logger.info("early primal: repr has %d columns, model %d; declined", n, sum(sizes))
        return None
    lb = np.concatenate([np.asarray(v.lb, dtype=np.float64).ravel() for v in model._variables])
    ub = np.concatenate([np.asarray(v.ub, dtype=np.float64).ravel() for v in model._variables])
    int_mask = np.concatenate(
        [
            np.full(sz, v.var_type != VarType.CONTINUOUS, dtype=bool)
            for v, sz in zip(model._variables, sizes)
        ]
    )
    # Binary columns: integer with a box inside [0, 1]. Bounded columns: a finite
    # box, the other factor a product with a binary column may have.
    binary = int_mask & (lb >= 0.0) & (ub <= 1.0)
    bounded = (lb > -DEFAULT_VARIABLE_BOUND) & (ub < DEFAULT_VARIABLE_BOUND)
    m_all = int(rep.n_constraints)
    indptr = [0]
    cols: list = []
    vals: list = []
    lo: list = []
    up: list = []
    # Binary-product rows: per row, its linear part and its quadratic terms.
    bp_lin_cols: list = []
    bp_lin_vals: list = []
    bp_q: list = []  # (qi, qj, qv) arrays per row
    bp_lo: list = []
    bp_up: list = []
    truncated = False
    for i in range(m_all):
        if deadline is not None and (i & 255) == 0 and time.perf_counter() >= deadline:
            truncated = True
            break
        if not rep.is_constraint_linear(i):
            continue
        form = rep.constraint_quadratic_form(i)
        if form is None or len(form[0]) != 0:
            continue
        rhs = float(rep.constraint_rhs(i)) - float(form[5])
        if not math.isfinite(rhs):
            continue
        cols.extend(form[3])
        vals.extend(form[4])
        indptr.append(len(cols))
        sense = rep.constraint_sense(i)
        lo.append(rhs if sense in (">=", "==") else -np.inf)
        up.append(rhs if sense in ("<=", "==") else np.inf)
    if binary.any() and not truncated:
        # Second pass, after the linear rows so it can never cut them short: the
        # binary-product rows. Their forms are read for every quadratic row (there is
        # no cheaper way to learn a row's columns), so the pass stops at half of the
        # time left and keeps the rows it has read; a subset of rows is still sound,
        # since every candidate is verified on the declared model.
        bp_deadline = None
        if deadline is not None:
            now = time.perf_counter()
            bp_deadline = now + 0.5 * max(0.0, deadline - now)
        for i in range(m_all):
            if bp_deadline is not None and (i & 63) == 0 and time.perf_counter() >= bp_deadline:
                break
            if rep.is_constraint_linear(i) or not rep.is_constraint_quadratic(i):
                continue
            form = rep.constraint_quadratic_form(i)
            if form is None or len(form[0]) == 0:
                continue
            qi = np.asarray(form[0], dtype=np.int64)
            qj = np.asarray(form[1], dtype=np.int64)
            if not _products_linearizable(qi, qj, binary, bounded):
                continue
            rhs = float(rep.constraint_rhs(i)) - float(form[5])
            if not math.isfinite(rhs):
                continue
            sense = rep.constraint_sense(i)
            bp_lin_cols.append(np.asarray(form[3], dtype=np.int64))
            bp_lin_vals.append(np.asarray(form[4], dtype=np.float64))
            bp_q.append((qi, qj, np.asarray(form[2], dtype=np.float64)))
            bp_lo.append(rhs if sense in (">=", "==") else -np.inf)
            bp_up.append(rhs if sense in ("<=", "==") else np.inf)
    m_lin = len(lo)
    A = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float64), np.asarray(cols, dtype=np.int64), indptr),
        shape=(m_lin, n),
    )
    n_aux = 0
    aux_lb = aux_ub = np.zeros(0)
    if bp_q:
        A, aux_lb, aux_ub, prod_lo, prod_up = _append_binary_products(
            A, n, bp_lin_cols, bp_lin_vals, bp_q, binary, lb, ub
        )
        n_aux = int(aux_lb.shape[0])
        lo.extend(bp_lo)
        up.extend(bp_up)
        lo.extend(prod_lo.tolist())
        up.extend(prod_up.tolist())
    A.sum_duplicates()
    A.eliminate_zeros()
    c = np.zeros(n)
    q = rep.objective_quadratic_form(1_000_000)
    if q is not None:
        np.add.at(c, np.asarray(q[3], dtype=np.int64), np.asarray(q[4], dtype=np.float64))
    obj_linear = q is not None and len(q[0]) == 0
    if rep.objective_sense != "minimize":
        c = -c
    lb_f = _as_inf(lb)
    ub_f = _as_inf(ub)
    if n_aux:
        lb_f = np.concatenate([lb_f, aux_lb])
        ub_f = np.concatenate([ub_f, aux_ub])
        int_mask = np.concatenate([int_mask, np.zeros(n_aux, dtype=bool)])
        c = np.concatenate([c, np.zeros(n_aux)])
    return LinearRows(
        A,
        np.asarray(lo, dtype=np.float64),
        np.asarray(up, dtype=np.float64),
        lb_f,
        ub_f,
        int_mask,
        c,
        n,
        m_all,
        truncated,
        obj_linear,
        n_aux=n_aux,
        m_lin=m_lin,
        m_binprod=len(bp_q),
    )


def _products_linearizable(qi, qj, binary, bounded) -> bool:
    """Whether every quadratic term ``x_i * x_j`` of a row has an exact linearization
    over the row's columns: ``x_i * x_i`` of a binary column, or a product of two
    distinct columns of which one is binary and the other bounded (#2493)."""
    diag = qi == qj
    if not binary[qi[diag]].all():
        return False
    a, b = qi[~diag], qj[~diag]
    return bool(((binary[a] & bounded[b]) | (binary[b] & bounded[a])).all())


def _append_binary_products(A, n: int, lin_cols, lin_vals, quads, binary, lb, ub):
    """``A`` (the linear rows over ``n`` columns) with the product rows appended:
    each linearized model row, then the rows that tie each auxiliary column to its
    product. Returns ``(A, aux_lb, aux_ub, row_lo, row_up)`` for the auxiliary columns
    and the tie rows. See :func:`linear_rows`; every term passed
    :func:`_products_linearizable`."""
    import scipy.sparse as sp

    m_bp = len(quads)
    row_q = np.concatenate([np.full(len(q[0]), t, dtype=np.int64) for t, q in enumerate(quads)])
    qi = np.concatenate([q[0] for q in quads])
    qj = np.concatenate([q[1] for q in quads])
    qv = np.concatenate([q[2] for q in quads])
    # Keys are ``i <= j`` (``QuadForm::to_coo``); normalise anyway.
    a = np.minimum(qi, qj)
    b = np.maximum(qi, qj)
    diag = a == b
    off = ~diag
    pairs, aux_of = np.unique(a[off] * n + b[off], return_inverse=True)
    n_aux = int(pairs.shape[0])
    pa = pairs // n
    pb = pairs % n
    row_l = np.concatenate([np.full(len(c), t, dtype=np.int64) for t, c in enumerate(lin_cols)])
    rows = np.concatenate([row_l, row_q[diag], row_q[off]])
    cols = np.concatenate([np.concatenate(lin_cols), a[diag], n + aux_of])
    vals = np.concatenate([np.concatenate(lin_vals), qv[diag], qv[off]])
    B = sp.csr_matrix((vals, (rows, cols)), shape=(m_bp, n + n_aux))
    k = np.arange(n_aux, dtype=np.int64)
    y = n + k
    bb = binary[pa] & binary[pb]
    # Binary x binary: y - x_i <= 0, y - x_j <= 0, y - x_i - x_j >= -1, y in [0, 1].
    kb = k[bb]
    # Binary z times a bounded column x in [L, U] (the other pair member): y in
    # [min(L, 0), max(U, 0)] with y - L z >= 0, y - U z <= 0, y - x - U z >= -U and
    # y - x - L z <= -L. At z = 0 they force y = 0 (x anywhere in [L, U]), at z = 1
    # y = x: exact at a binary z.
    kc = k[~bb]
    zc = np.where(binary[pa[~bb]], pa[~bb], pb[~bb])
    xc = np.where(binary[pa[~bb]], pb[~bb], pa[~bb])
    L = lb[xc].astype(np.float64)
    U = ub[xc].astype(np.float64)
    nb, nc = kb.shape[0], kc.shape[0]
    r_b = 3 * np.arange(nb, dtype=np.int64)
    r_c = 3 * nb + 4 * np.arange(nc, dtype=np.int64)
    one_b, one_c = np.ones(nb), np.ones(nc)
    mc_rows = np.concatenate(
        [r_b, r_b, r_b + 1, r_b + 1, r_b + 2, r_b + 2, r_b + 2]
        + [r_c, r_c, r_c + 1, r_c + 1, r_c + 2, r_c + 2, r_c + 2, r_c + 3, r_c + 3, r_c + 3]
    )
    mc_cols = np.concatenate(
        [y[kb], pa[kb], y[kb], pb[kb], y[kb], pa[kb], pb[kb]]
        + [y[kc], zc, y[kc], zc, y[kc], xc, zc, y[kc], xc, zc]
    )
    mc_vals = np.concatenate(
        [one_b, -one_b, one_b, -one_b, one_b, -one_b, -one_b]
        + [one_c, -L, one_c, -U, one_c, -one_c, -U, one_c, -one_c, -L]
    )
    m_tie = 3 * nb + 4 * nc
    M = sp.csr_matrix((mc_vals, (mc_rows, mc_cols)), shape=(m_tie, n + n_aux))
    row_lo = np.empty(m_tie)
    row_up = np.empty(m_tie)
    row_lo[: 3 * nb] = np.tile([-np.inf, -np.inf, -1.0], nb)
    row_up[: 3 * nb] = np.tile([0.0, 0.0, np.inf], nb)
    tail_lo = np.stack([np.zeros(nc), np.full(nc, -np.inf), -U, np.full(nc, -np.inf)], axis=1)
    tail_up = np.stack([np.full(nc, np.inf), np.zeros(nc), np.full(nc, np.inf), -L], axis=1)
    row_lo[3 * nb :] = tail_lo.ravel()
    row_up[3 * nb :] = tail_up.ravel()
    aux_lb = np.zeros(n_aux)
    aux_ub = np.ones(n_aux)
    aux_lb[kc] = np.minimum(L, 0.0)
    aux_ub[kc] = np.maximum(U, 0.0)
    A = sp.csr_matrix(sp.hstack([A, sp.csr_matrix((A.shape[0], n_aux))]))
    return sp.csr_matrix(sp.vstack([A, B, M])), aux_lb, aux_ub, row_lo, row_up


# ---------------------------------------------------------------- candidates
def clip_round(x: np.ndarray, r: LinearRows) -> np.ndarray:
    """``x`` clipped to the box, integers rounded into it, non-finite entries 0.

    ``x`` covers the model's ``n`` columns or all ``n + n_aux`` of ``r``."""
    x = np.asarray(x, dtype=np.float64)
    k = x.shape[0]
    lb, ub = r.lb[:k], r.ub[:k]
    x = np.minimum(np.maximum(x, lb), ub)
    im = r.int_mask[:k]
    if im.any():
        xi = np.round(x[im])
        x[im] = np.minimum(np.maximum(xi, np.ceil(lb[im] - 1e-9)), np.floor(ub[im] + 1e-9))
    x[~np.isfinite(x)] = 0.0
    return x


def lock_point(r: LinearRows) -> np.ndarray:
    """Each column at the bound its linear rows lock less (SCIP ``trivial``'s lock
    solution). Moving ``x_j`` down can violate a row with ``a_ij > 0`` and a finite
    lower side, or ``a_ij < 0`` and a finite upper side (a *down-lock*); up-locks are
    the mirror. A column goes to its lower bound unless it has more down-locks than
    up-locks, ties by the objective's sign; an infinite bound falls back to the other.
    """
    A = r.A
    pos = (A > 0).astype(np.float64)
    neg = (A < 0).astype(np.float64)
    flo = np.isfinite(r.lo).astype(np.float64)
    fup = np.isfinite(r.up).astype(np.float64)
    down = np.asarray(pos.T @ flo + neg.T @ fup).ravel()
    upl = np.asarray(pos.T @ fup + neg.T @ flo).ravel()
    go_low = (upl > down) | ((upl == down) & (r.c >= 0))
    x = np.where(go_low, r.lb, r.ub)
    x = np.where(np.isfinite(x), x, np.where(go_low, r.ub, r.lb))
    return clip_round(np.where(np.isfinite(x), x, 0.0), r)


def start_point(model, r: LinearRows) -> Optional[np.ndarray]:
    """The model's declared starting point (``Model._initial_point``: a ``.nl`` file's
    ``x`` segment, or :meth:`Model.set_initial_point`) over its ``n`` columns, clipped
    and rounded into the box, or ``None`` when it declares none (#2493).

    Elements it gives no value for take 0 before the clip. SCIP is handed the same
    point as a solution to try (its first point on arki0011, at 0.0 s, came from
    "other solutions"); here it is one more candidate, judged on the declared model.
    """
    given = getattr(model, "_initial_point", None)
    if not given:
        return None
    x = np.zeros(r.n)
    k = 0
    for v in model._variables:
        sz = int(np.prod(v.shape)) if v.shape else 1
        for e in range(sz):
            val = given.get((v.name, e))
            if val is not None:
                x[k + e] = float(val)
        k += sz
    return clip_round(x, r)


def _csr_args(r: LinearRows) -> tuple:
    A = r.A
    return (
        A.indptr.astype(np.int64),
        A.indices.astype(np.int64),
        A.data.astype(np.float64),
        r.lo,
        r.up,
        r.lb,
        r.ub,
        np.ascontiguousarray(r.c),
        np.ascontiguousarray(r.int_mask),
    )


def candidates(r: LinearRows, deadline: float) -> Iterator[tuple[str, np.ndarray]]:
    """``(name, point)`` candidates, cheapest first, until ``deadline``. Every point
    covers the model's ``n`` columns (auxiliary columns of ``r`` are dropped)."""
    from discopt import _rust
    from discopt._relax.primal_heuristics import trivial_points

    n = r.n
    for name, x in zip(
        ("zero", "lower", "upper"), trivial_points(r.lb[:n], r.ub[:n], r.int_mask[:n])
    ):
        yield name, x
    lock = lock_point(r)
    yield "lock", lock[:n]
    if r.A.shape[0] == 0:
        return
    args = _csr_args(r)
    left = deadline - time.perf_counter()
    if left > 0.0:
        out = _rust.feasibility_jump_rows(*args, start=None, time_limit=min(_FJ_CAP_S, left))
        if out is not None:
            yield "fj", clip_round(np.asarray(out[0])[:n], r)
    if not r.nint:
        return
    for mode in ("clique", "shift"):
        left = deadline - time.perf_counter()
        if left <= 0.0:
            return
        x, _stats = _rust.fix_and_propagate_rows(
            *args, mode, start=lock, time_limit=min(_DIVE_CAP_S, left)
        )
        if x is not None:
            yield mode, clip_round(np.asarray(x)[:n], r)


def _highs_available() -> bool:
    from discopt._optional_highs import highs_available

    return highs_available()


def milp_point(r: LinearRows, deadline: float) -> Optional[np.ndarray]:
    """The first feasible point HiGHS finds for ``r``'s rows with their integrality,
    minimising the objective's linear part, over the model's ``n`` columns; ``None``
    when it finds none by ``deadline`` (#2493).

    ``mip_max_improving_sols = 1`` stops HiGHS at its first incumbent, which its own
    presolve and heuristics usually reach long before the MILP is solved. On
    crudeoil_lee2_09 that point (1.4 s standalone) verifies as is on the declared
    model, while Feasibility Jump and both dives find nothing over the same rows. The
    objective matters: with a zero objective the first point violated a nonlinear row.
    """
    from discopt._optional_highs import require_highspy

    left = deadline - time.perf_counter()
    if left <= 0.0:
        return None
    highspy = require_highspy("the early primal pass's MILP candidate")
    inf = highspy.kHighsInf
    A = r.A.tocsc()
    n_cols = int(A.shape[1])
    lp = highspy.HighsLp()
    lp.num_col_ = n_cols
    lp.num_row_ = int(A.shape[0])
    lp.col_cost_ = np.ascontiguousarray(r.c, dtype=np.float64)
    lp.col_lower_ = np.where(np.isfinite(r.lb), r.lb, -inf)
    lp.col_upper_ = np.where(np.isfinite(r.ub), r.ub, inf)
    lp.row_lower_ = np.where(np.isfinite(r.lo), r.lo, -inf)
    lp.row_upper_ = np.where(np.isfinite(r.up), r.up, inf)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    lp.integrality_ = [
        highspy.HighsVarType.kInteger if b else highspy.HighsVarType.kContinuous for b in r.int_mask
    ]
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(lp)
    h.setOptionValue("mip_max_improving_sols", 1)
    # HiGHS's ``time_limit`` counts from the object's creation, so the set-up above is
    # charged to it.
    h.setOptionValue("time_limit", max(1e-3, deadline - time.perf_counter() + h.getRunTime()))
    h.run()
    if h.getInfo().primal_solution_status != 2:  # kSolutionStatusFeasible
        return None
    x = np.asarray(h.getSolution().col_value, dtype=np.float64)
    if x.shape[0] != n_cols:
        return None
    return clip_round(x[: r.n], r)


# --------------------------------------------------------------------- pass
Verify = Callable[[np.ndarray], tuple[bool, Optional[float]]]


@_heuristic_ledger.attributed(KEY)
def run(
    model,
    *,
    deadline: float,
    evaluator=None,
    verify: Optional[Verify] = None,
    maximize: bool = False,
) -> Optional[EarlySeed]:
    """The pass: the best verified candidate as an :class:`EarlySeed`, or ``None``.

    ``verify(x)`` judges a flat point of the declared model and returns
    ``(ok, objective)``; ``evaluator`` is the declared model's NLP evaluator, used by
    the polish. ``Model.solve`` passes its pre-solve snapshot of both. Without them
    (a model outside the snapshot's scope) the pass builds a tape evaluator and
    judges with :func:`~discopt.validation.feasibility.verify_point` on it, but only
    after deciding to run: it declines, before building anything, on a model whose
    rows and objective are all linear (an LP/MILP: its engine runs its own trivial
    points and Feasibility Jump) and on a continuous model with no nonlinear row
    (routed to a direct LP/QP solve). Stops at ``deadline`` (``time.perf_counter()``),
    up to one sub-NLP's cap past it. A polish NLP whose first KKT factorization
    cannot fit its cap is not started (#2476, ``discopt.solvers._factor_budget``;
    telecomsp_metro: it had run 9.9 s under a 1 s cap).
    """
    t0 = time.perf_counter()
    STATS["runs"] += 1
    if model._variables:
        from discopt._relax.problem_classifier import ProblemClass, classify_problem

        # The LP/MILP/QP decline, decided the way the solve routes the model. The
        # row scan below cannot read an array-valued linear row, so on its own it
        # took the NN big-M oracles of ``test_nn_lp_bigm`` (vectorized affine rows)
        # for MINLPs and polished them with sub-NLPs: 0.75 s of failed NLPs on a
        # model the MILP route solves in 0.4 s. ``classify_problem`` is memoised on
        # the model's structure; ``Model.solve`` classifies before it sets
        # ``deadline``, so this is a cache hit there and costs the budget nothing.
        if classify_problem(model) in (ProblemClass.LP, ProblemClass.QP, ProblemClass.MILP):
            logger.debug("early primal: declined on an LP / QP / MILP")
            return None
    r = linear_rows(model, deadline=deadline)
    if r is None:
        return None
    all_rows_linear = not r.truncated and r.n_linear == r.m_all
    if all_rows_linear and (r.obj_linear or not r.nint):
        logger.debug("early primal: declined on a linear / continuous-quadratic model")
        return None
    if verify is None:
        from discopt._tape_nlp_evaluator import make_evaluator
        from discopt.validation.feasibility import verify_point

        evaluator = make_evaluator(model)
        if time.perf_counter() >= deadline:
            # The build is not interruptible; on a large model it can take the whole
            # budget (telecomsp_metro standalone: 3.0 s of a 3 s budget).
            logger.debug("early primal: evaluator build used the budget")
            return None
        _ev = evaluator

        def verify(x: np.ndarray) -> tuple[bool, Optional[float]]:
            vr = verify_point(model, x, with_objective=True, evaluator=_ev)
            return bool(vr.ok), vr.objective

    sign = -1.0 if maximize else 1.0
    best: Optional[tuple[float, np.ndarray, str]] = None
    pool: dict[str, np.ndarray] = {}
    x_start = start_point(model, r)
    pairs = candidates(r, deadline)
    if x_start is not None:
        # First: one verification, and the point the model's author supplied.
        pairs = itertools.chain((("start", x_start),), pairs)
    for name, x in pairs:
        pool[name] = x
        ok, obj = verify(x)
        if ok and obj is not None and math.isfinite(float(obj)):
            if best is None or sign * float(obj) < sign * best[0]:
                best = (float(obj), x, name)
        if time.perf_counter() >= deadline:
            break
    from discopt._relax.primal_heuristics import subnlp
    from discopt.solvers.nlp_backend import available_backends

    if best is None and evaluator is not None:
        # A minimal install may have no NLP backend (CI's AMP-coverage lane had
        # neither POUNCE nor cyipopt); ``subnlp`` would raise ``ImportError`` and take
        # the solve down with it. The candidates above need none, so only the polish
        # is skipped.
        polish_order = _POLISH_ORDER if available_backends() else ()
        if not polish_order:
            logger.debug("early primal: no NLP backend; polish skipped")
        for name in polish_order:
            x0 = pool.get(name)
            left = deadline - time.perf_counter()
            if x0 is None or left <= 0.05:
                continue
            # ``bound_refutation``: the budget also bounds subnlp's node-FBBT
            # refutation, as for the native kernel's seed (#2431); without it that
            # pass ran 78 s of nonlinear tightening inside a 3 s budget on ``waste``.
            # The refutation and the NLP each run up to ``time_budget``, so one call
            # gets half of what is left (``waste``: 1.9 s FBBT + 2.0 s NLP on a 2 s
            # budget carried the pass 1.7 s past its deadline).
            out = subnlp(
                model,
                x0,
                evaluator=evaluator,
                time_budget=0.5 * min(_SUBNLP_CAP_S, left),
                bound_refutation=True,
            )
            if out is None:
                continue
            xp = np.asarray(out[0], dtype=np.float64).ravel()
            if xp.shape[0] != r.n:
                continue
            ok, obj = verify(xp)
            if ok and obj is not None and math.isfinite(float(obj)):
                best = (float(obj), xp, name + "+subnlp")
                break
    if best is None and r.nint and r.A.shape[0] and _highs_available():
        # Last resort, so the candidates and polishes above run exactly as before
        # wherever they find a point: a MILP over the same rows, stopped at its first
        # incumbent (#2493), then polished like the others when it does not verify.
        now = time.perf_counter()
        left = deadline - now
        if left > 0.05:
            xm = milp_point(r, now + _MILP_SHARE * left)
            if xm is not None:
                ok, obj = verify(xm)
                if ok and obj is not None and math.isfinite(float(obj)):
                    best = (float(obj), xm, "milp")
                elif evaluator is not None and available_backends():
                    left = deadline - time.perf_counter()
                    if left > 0.05:
                        out = subnlp(
                            model,
                            xm,
                            evaluator=evaluator,
                            time_budget=0.5 * min(_SUBNLP_CAP_S, left),
                            bound_refutation=True,
                        )
                        if out is not None:
                            xp = np.asarray(out[0], dtype=np.float64).ravel()
                            if xp.shape[0] == r.n:
                                ok, obj = verify(xp)
                                if ok and obj is not None and math.isfinite(float(obj)):
                                    best = (float(obj), xp, "milp+subnlp")
    wall = time.perf_counter() - t0
    if best is None:
        logger.info("early primal: no verified point in %.2f s", wall)
        return None
    STATS["seeds"] += 1
    led = _heuristic_ledger.current()
    if led is not None:
        # The first feasible point of the solve, at the time it was verified (the
        # adoption or injection that uses it may come much later).
        led.mark_feasible()
    logger.info("early primal: %s point verified, obj=%.6g, %.2f s", best[2], best[0], wall)
    names = tuple(v.name for v in model._variables)
    return EarlySeed(best[1].copy(), best[0], best[2], wall, names)


def seed_as_result_x(seed: EarlySeed, model) -> Optional[dict]:
    """``seed.x`` as a ``SolveResult.x`` dict over ``model``'s declared variables, or
    ``None`` when the variables changed since the seed was found."""
    if tuple(v.name for v in model._variables) != seed.names:
        return None
    out: dict = {}
    k = 0
    for v in model._variables:
        sz = int(np.prod(v.shape)) if v.shape else 1
        vals = seed.x[k : k + sz]
        out[v.name] = vals.reshape(v.shape).copy() if v.shape else np.asarray(vals[0])
        k += sz
    return out
