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

The rows are the model's LINEAR rows only; nonlinear rows enter through the
verification and the polish. Every point is a candidate: it becomes the
:class:`EarlySeed` only when the caller's verifier (``verify_point`` on the declared
model) accepts it.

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

#: Polish order when no raw candidate verifies: the dives first (their integer part
#: satisfies every linear row), then Feasibility Jump, then the trivial points.
_POLISH_ORDER = ("clique", "shift", "fj", "lock", "zero", "lower", "upper")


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

    @property
    def nint(self) -> int:
        return int(self.int_mask.sum())


def _as_inf(a: np.ndarray) -> np.ndarray:
    """``DEFAULT_VARIABLE_BOUND`` (and the LP layer's 1e20) as ``f64`` infinities."""
    a = np.asarray(a, dtype=np.float64).copy()
    a[a <= -DEFAULT_VARIABLE_BOUND] = -np.inf
    a[a >= DEFAULT_VARIABLE_BOUND] = np.inf
    return a


def linear_rows(model, deadline: Optional[float] = None) -> Optional[LinearRows]:
    """The linear rows of ``model`` read off its Rust repr, or ``None`` when the repr's
    columns do not match the declared flat columns."""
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
    m_all = int(rep.n_constraints)
    indptr = [0]
    cols: list = []
    vals: list = []
    lo: list = []
    up: list = []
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
    A = sp.csr_matrix(
        (np.asarray(vals, dtype=np.float64), np.asarray(cols, dtype=np.int64), indptr),
        shape=(len(lo), n),
    )
    A.sum_duplicates()
    A.eliminate_zeros()
    c = np.zeros(n)
    q = rep.objective_quadratic_form(1_000_000)
    if q is not None:
        np.add.at(c, np.asarray(q[3], dtype=np.int64), np.asarray(q[4], dtype=np.float64))
    obj_linear = q is not None and len(q[0]) == 0
    if rep.objective_sense != "minimize":
        c = -c
    return LinearRows(
        A,
        np.asarray(lo, dtype=np.float64),
        np.asarray(up, dtype=np.float64),
        _as_inf(lb),
        _as_inf(ub),
        int_mask,
        c,
        n,
        m_all,
        truncated,
        obj_linear,
    )


# ---------------------------------------------------------------- candidates
def clip_round(x: np.ndarray, r: LinearRows) -> np.ndarray:
    """``x`` clipped to the box, integers rounded into it, non-finite entries 0."""
    x = np.minimum(np.maximum(np.asarray(x, dtype=np.float64), r.lb), r.ub)
    im = r.int_mask
    if im.any():
        xi = np.round(x[im])
        x[im] = np.minimum(np.maximum(xi, np.ceil(r.lb[im] - 1e-9)), np.floor(r.ub[im] + 1e-9))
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
    """``(name, point)`` candidates, cheapest first, until ``deadline``."""
    from discopt import _rust
    from discopt._relax.primal_heuristics import trivial_points

    for name, x in zip(("zero", "lower", "upper"), trivial_points(r.lb, r.ub, r.int_mask)):
        yield name, x
    lock = lock_point(r)
    yield "lock", lock
    if r.A.shape[0] == 0:
        return
    args = _csr_args(r)
    left = deadline - time.perf_counter()
    if left > 0.0:
        out = _rust.feasibility_jump_rows(*args, start=None, time_limit=min(_FJ_CAP_S, left))
        if out is not None:
            yield "fj", clip_round(np.asarray(out[0]), r)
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
            yield mode, clip_round(np.asarray(x), r)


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
    all_rows_linear = not r.truncated and r.A.shape[0] == r.m_all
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
    for name, x in candidates(r, deadline):
        pool[name] = x
        ok, obj = verify(x)
        if ok and obj is not None and math.isfinite(float(obj)):
            if best is None or sign * float(obj) < sign * best[0]:
                best = (float(obj), x, name)
        if time.perf_counter() >= deadline:
            break
    if best is None and evaluator is not None:
        from discopt._relax.primal_heuristics import subnlp
        from discopt.solvers.nlp_backend import available_backends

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
