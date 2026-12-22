"""NLP diving (#2441 item 4): SCIP's ``heur_nlpdiving.c`` on discopt's NLP backend.

Derived from SCIP 10.0.2 ``src/scip/heur_nlpdiving.c`` (Copyright 2002-2026
Zuse Institute Berlin, Apache License 2.0; see ``THIRD_PARTY_NOTICES.md``). This is
an independent Python port of its dive loop, not a translation of its data
structures: SCIP's probing tree is a stack of boxes here, its domain propagation
is discopt's Rust interval FBBT, its probing LP is discopt's McCormick LP on the
Rust simplex, and its NLP is the model's NLP on discopt's NLP backend.

The dive, as SCIP runs it with its default parameters:

* Start from a feasible solution of the NLP relaxation. While some integer column
  is fractional in it, open a probing node (``divedepth += 1``), choose a column
  and a direction, and tighten one bound (``lb = ceil`` or ``ub = floor``).
* **Propagate** after every bound change (``SCIPpropagateProbing``). A refuted box
  is a cutoff.
* **Variable selection** (``varselrule 'd'``, *double* diving): every unfixed
  integer is scored from both the NLP point and the McCormick LP point of the
  current box (re-solved after each bound change). It falls back to ``'f'``
  (fractionality) when the LP is not available. Unroundable columns (one a row
  locks in both directions) are preferred, then binaries (non-binaries' score
  x1000), then columns of a minimal cover of the nonlinear terms
  (``prefercover``, non-cover x1000; the cover is Undercover's,
  :mod:`discopt._relax.undercover`).
* **Not every step solves the NLP.** It is re-solved when
  ``lastnlpsolvedepth < divedepth - fixquot * nnlpcands`` (``fixquot = 0.2``: a
  fifth of the fractional columns are rounded between solves), when propagation
  fixed every fractional column, and after a backtrack. A feasible solve resets the
  backtrack point; an infeasible one is a cutoff.
* **Backtracking** (``backtrack = TRUE``), one level only: the dive remembers one
  bound change (the first after an NLP solve, renewed halfway to the next one).
  On a cutoff it returns to the box before that change and takes the other side of
  it, once (``backtracked``); a second cutoff ends the dive. Backtracking past
  more than one step halves ``fixquot``.
* **Roundable shortcut.** When the chosen column is trivially roundable (no row
  locks it in some direction) and no backtrack point is held, the NLP point is
  rounded (``SCIProundSol``) and offered.
* **Termination**: no fractional column left (success), a cutoff with no
  backtrack left, an NLP error, or the depth rule
  ``nfeasnlps < maxfeasnlps (10) or nnlpcands <= startnnlpcands - divedepth/2
  or (nfeasnlps < maxdivedepth and NLP iterations < budget and objval <
  searchbound)``.

Where this differs from SCIP, and why:

* **Locks** are read structurally: a column a row holds nonlinearly is locked
  both ways (SCIP's nonlinear handler derives monotone locks); a column in a
  linear row is locked in the direction(s) the row's finite sides forbid. More
  locks only means fewer roundable shortcuts, never an unverified point.
* **The probing LP** is solved cold on the Rust simplex, not warm with a 100-pivot
  cap; it is SCIP's diving LP only in the point it returns.
* **The cover** is computed whenever the model is algebraic (Undercover's
  analysis), SCIP's only when its memory/time estimate allows.
* **The sub-MIP** (``solvesubmip``) is off in SCIP's defaults and not ported.
* **The randomized tie at frac == 0.01** uses numpy's generator, seeded.
* **The NLP iteration budget** counts the backend's iterations
  (``NLPResult.iterations``), as SCIP counts Ipopt's; its first-call value
  ``maxnlpiterabs + (1 + 10) * maxnlpiterrel`` = 310 is the default.

Soundness: nothing here is trusted. Every point leaves as a candidate the caller
verifies against the original model; the LP, the propagation and the NLP only
steer. Model bounds are restored on exit (``Model.saved_bounds``).
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import scipy.sparse as sp

from discopt._heuristic_ledger import attributed
from discopt._openmp_guard import OpenMPRuntimeConflictError
from discopt.modeling.core import Model

#: SCIP's defaults (``heur_nlpdiving.c``).
MAX_FEAS_NLPS = 10
FIX_QUOT = 0.2
MAX_NLP_ITER_ABS = 200
MAX_NLP_ITER_REL = 10
MIN_NLP_ITER = 10
#: Pivot cap of a warm-started probing LP (``SCIPsolveProbingLP(scip, 100, ...)``).
PROBING_LP_ITER = 100
#: First-call NLP iteration budget: ``maxnlpiterabs + (1 + 10*(0+1)/(0+1)) * maxnlpiterrel``.
MAX_NLP_ITERATIONS = MAX_NLP_ITER_ABS + (1 + 10) * MAX_NLP_ITER_REL
#: ``maxdiveubquot`` (with an incumbent) and ``maxdiveubquotnosol``.
MAX_DIVE_UB_QUOT = 0.8
#: ``SCIP_PROBINGSCORE_PENALTYRATIO``: 1:2 chance of penalising a frac of exactly 0.01.
_PENALTY_RATIO = 2
_INT_TOL = 1e-6  # SCIP's feastol, for integrality of a solution value
_EPS = 1e-9  # SCIP's epsilon, for comparisons of values


@dataclass
class DiveStats:
    """What one dive did."""

    #: The NLP relaxation's first point was feasible.
    started: bool = False
    #: Size of the cover the selection prefers (``None``: none computed).
    cover_size: Optional[int] = None
    #: Whether the McCormick LP was built ('d' rule available).
    lp_built: bool = False
    steps: int = 0
    max_depth: int = 0
    nlp_solves: int = 0
    feasible_nlps: int = 0
    nlp_iterations: int = 0
    lp_solves: int = 0
    propagations: int = 0
    #: Cutoffs by source.
    cutoffs: dict = field(default_factory=lambda: {"propagation": 0, "lp": 0, "nlp": 0})
    backtracks: int = 0
    #: Steps whose selection fell back from 'd' to 'f' (no optimal LP).
    fractional_fallbacks: int = 0
    roundings_tried: int = 0
    #: Fixed-integer NLP solves on an integral NLP point before it is offered.
    polish_nlps: int = 0
    yielded: int = 0
    stop: str = ""
    #: One entry per bound change, ``(depth, column, lb, ub, event)`` with ``[lb, ub]``
    #: the side imposed on the column and event ``"ok"`` or ``"refuted"`` (by
    #: propagation); and one per backtrack, ``(target depth, column whose other side
    #: is tried next, nan, nan, "backtrack")``.
    trace: list = field(default_factory=list)


def _free_integer_columns(is_int: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    return np.flatnonzero(is_int & (ub - lb > 0.5))


def _locks(
    model: Model, evaluator, lb: np.ndarray, ub: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(may_round_down, may_round_up)`` per column, from the rows' structure.

    A column a row holds nonlinearly is locked both ways. In a linear row
    ``cl <= a x <= cu`` a finite ``cu`` locks the direction that raises ``a x``,
    a finite ``cl`` the one that lowers it. Linear coefficients are read off the
    Jacobian at the box midpoint (they are constants).
    """
    from discopt._relax.sparsity import _collect_nonlinear_columns
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    n = lb.shape[0]
    down = np.zeros(n, dtype=bool)  # locked downwards
    up = np.zeros(n, dtype=bool)
    if int(evaluator.n_constraints) == 0:
        return ~down, ~up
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
            cols = jac.indices[jac.indptr[r] : jac.indptr[r + 1]]
            vals = jac.data[jac.indptr[r] : jac.indptr[r + 1]]
            has_up = cu[r] < 1e20
            has_lo = cl[r] > -1e20
            for j, a in zip(cols.tolist(), vals.tolist()):
                if j in nonlin:
                    down[j] = up[j] = True
                    continue
                if a > 0.0:
                    up[j] |= has_up
                    down[j] |= has_lo
                elif a < 0.0:
                    down[j] |= has_up
                    up[j] |= has_lo
        for j in nonlin:  # a structural nonlinear column with a zero entry at mid
            down[j] = up[j] = True
    return ~down, ~up


def _write_box(model: Model, lb: np.ndarray, ub: np.ndarray) -> None:
    off = 0
    for v in model._variables:
        sz = int(v.size)
        shape = np.shape(v.lb)
        v.lb = np.asarray(lb[off : off + sz], dtype=np.float64).reshape(shape).copy()
        v.ub = np.asarray(ub[off : off + sz], dtype=np.float64).reshape(shape).copy()
        off += sz


def _feas_floor(v: float) -> float:
    return float(math.floor(v + _INT_TOL))


def _feas_ceil(v: float) -> float:
    return float(math.ceil(v - _INT_TOL))


@dataclass
class _Choice:
    col: int
    boundval: float
    roundup: bool
    mayround: bool


def _choose_double(
    cands: np.ndarray,
    x_nlp: np.ndarray,
    x_lp: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    binary: np.ndarray,
    may_down: np.ndarray,
    may_up: np.ndarray,
    in_cover: Optional[np.ndarray],
    rng: np.random.Generator,
) -> Optional[_Choice]:
    """SCIP's ``chooseDoubleVar`` over the unfixed integer columns ``cands``."""
    best: Optional[_Choice] = None
    bestfrac = math.inf
    bestmayround = True
    for j in cands.tolist():
        lpsol = float(min(max(x_lp[j], lb[j]), ub[j]))
        nlpsol = float(x_nlp[j])
        if nlpsol < lb[j] - _EPS or nlpsol > ub[j] + _EPS:
            continue
        mayround = bool(may_down[j] or may_up[j])
        if mayround and not bestmayround:
            continue
        if abs(lpsol - nlpsol) <= _INT_TOL and abs(lpsol - round(lpsol)) <= _INT_TOL:
            continue
        lpf, nlpf = _feas_floor(lpsol), _feas_floor(nlpsol)
        lpc, nlpc = _feas_ceil(lpsol), _feas_ceil(nlpsol)
        floorval, ceilval = min(lpf, nlpf), max(lpc, nlpc)
        if binary[j] or ceilval - floorval < 1.5:
            frac = 0.33 * (lpsol - floorval) + 0.67 * (nlpsol - floorval)
            if frac < 0.5:
                roundup, boundval = False, min(lpf, nlpf)
            else:
                roundup, frac, boundval = True, 1.0 - frac, max(nlpc, lpc)
        else:
            mid = 0.5 * (nlpsol + lpsol)
            roundup = nlpsol > lpsol
            frac = abs(nlpsol - lpsol)
            boundval = _feas_ceil(mid) if roundup else _feas_floor(mid)
        if abs(frac - 0.01) <= _EPS:
            if int(rng.integers(0, _PENALTY_RATIO + 1)) == 0:
                frac += 10.0
        elif frac < 0.01:
            frac += 10.0
        if not binary[j]:
            frac *= 1000.0
        if in_cover is not None and not in_cover[j]:
            frac *= 1000.0
        # SCIP sets ``bestcandmayround = FALSE`` for every new best, roundable or not.
        if frac < bestfrac or (bestmayround and not mayround):
            best = _Choice(j, boundval, roundup, False)
            bestfrac = frac
            bestmayround = False
    if best is None:
        return None
    best.boundval += -0.5 if best.roundup else 0.5
    return best


def _choose_fractional(
    cands: np.ndarray,
    x_nlp: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    binary: np.ndarray,
    may_down: np.ndarray,
    may_up: np.ndarray,
    obj_grad: np.ndarray,
    in_cover: Optional[np.ndarray],
    rng: np.random.Generator,
) -> Optional[_Choice]:
    """SCIP's ``chooseFracVar`` over the NLP-fractional columns ``cands``."""
    best: Optional[_Choice] = None
    bestobjgain = math.inf
    bestfrac = math.inf
    bestmrd = bestmru = True
    for j in cands.tolist():
        sol = float(x_nlp[j])
        if sol < lb[j] - _EPS or sol > ub[j] + _EPS:
            continue
        mrd, mru = bool(may_down[j]), bool(may_up[j])
        frac = sol - math.floor(sol)
        obj = float(obj_grad[j])
        if mrd or mru:
            if not (bestmrd or bestmru):
                continue
            if mrd and mru:
                if abs(frac - 0.5) <= _EPS:
                    roundup = int(rng.integers(0, 2)) == 0
                else:
                    roundup = frac > 0.5
            else:
                roundup = mrd
            if roundup:
                frac = 1.0 - frac
                objgain = frac * obj
            else:
                objgain = -frac * obj
            if abs(frac - 0.01) <= _EPS:
                if int(rng.integers(0, _PENALTY_RATIO + 1)) == 0:
                    objgain *= 1000.0
            elif frac < 0.01:
                objgain *= 1000.0
            if not binary[j]:
                objgain *= 1000.0
            if in_cover is not None and not in_cover[j]:
                objgain *= 1000.0
            if objgain < bestobjgain - _EPS or (
                abs(objgain - bestobjgain) <= _EPS and frac < bestfrac
            ):
                best = _Choice(j, sol, roundup, True)
                bestobjgain, bestfrac = objgain, frac
                bestmrd, bestmru = mrd, mru
        else:
            if abs(frac - 0.5) <= _EPS:
                roundup = int(rng.integers(0, 2)) == 0
            else:
                roundup = frac >= 0.5
            if roundup:
                frac = 1.0 - frac
            if abs(frac - 0.01) <= _EPS:
                if int(rng.integers(0, _PENALTY_RATIO + 1)) == 0:
                    frac += 10.0
            elif frac < 0.01:
                frac += 10.0
            if not binary[j]:
                frac *= 1000.0
            if in_cover is not None and not in_cover[j]:
                frac *= 1000.0
            if bestmrd or bestmru or frac < bestfrac:
                best = _Choice(j, sol, roundup, False)
                bestfrac = frac
                bestmrd = bestmru = False
    if best is not None:
        best.mayround = bestmrd or bestmru
    return best


def _round_solution(
    x: np.ndarray,
    cands: np.ndarray,
    may_down: np.ndarray,
    may_up: np.ndarray,
    obj_grad: np.ndarray,
) -> Optional[np.ndarray]:
    """SCIP's ``SCIProundSol``: round every fractional column in a direction no
    row locks (the objective's cheaper one when both are free); ``None`` when
    some fractional column is locked both ways."""
    out = x.copy()
    for j in cands.tolist():
        v = float(out[j])
        if may_down[j] and may_up[j]:
            out[j] = math.floor(v) if obj_grad[j] >= 0.0 else math.ceil(v)
        elif may_down[j]:
            out[j] = math.floor(v)
        elif may_up[j]:
            out[j] = math.ceil(v)
        else:
            return None
    return out


def nlp_diving(
    model: Model,
    deadline: float,
    *,
    evaluator=None,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    x_start: Optional[np.ndarray] = None,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    var_select: str = "double",
    prefer_cover: bool = True,
    backtrack: bool = True,
    max_feas_nlps: int = MAX_FEAS_NLPS,
    fix_quot: float = FIX_QUOT,
    max_nlp_iterations: int = MAX_NLP_ITERATIONS,
    incumbent_obj: Optional[float] = None,
    lower_bound: Optional[float] = None,
    seed: int = 97,
    stats: Optional[DiveStats] = None,
) -> Iterator[np.ndarray]:
    """One NLP dive from ``x_start`` (default: the NLP relaxation's solution).

    Yields candidate points, unverified: a rounded NLP point when the roundable
    shortcut applies, and the dive's last NLP point when no integer is fractional
    in it. ``lb``/``ub`` narrow the evaluator's box (the dive's root). ``var_select``
    is ``"double"`` (SCIP's default) or ``"fractional"``. ``incumbent_obj`` and
    ``lower_bound`` (minimisation sense) set SCIP's search bound
    ``lower + 0.8 (incumbent - lower)``; without both it is infinite, as in SCIP
    with no solution. Stops at ``deadline`` (absolute ``perf_counter``).
    """
    from discopt._relax import primal_heuristics as ph
    from discopt._relax.undercover import (
        CoverTimeLimit,
        _BoxPropagator,
        compute_cover,
        cover_requirements,
    )
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds
    from discopt.validation.feasibility import model_integer_mask

    if var_select not in ("double", "fractional"):
        raise ValueError(f"var_select must be 'double' or 'fractional', got {var_select!r}")
    st = stats if stats is not None else DiveStats()
    ev = evaluator if evaluator is not None else ph.cached_evaluator(model)
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")
    e_lb, e_ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    lb0 = e_lb if lb is None else np.maximum(np.asarray(lb, dtype=np.float64), e_lb)
    ub0 = e_ub if ub is None else np.minimum(np.asarray(ub, dtype=np.float64), e_ub)
    n = lb0.shape[0]
    is_int = np.asarray(model_integer_mask(model), dtype=bool)[:n]
    lb0 = lb0.copy()
    ub0 = ub0.copy()
    lb0[is_int] = np.ceil(lb0[is_int] - 1e-9)
    ub0[is_int] = np.floor(ub0[is_int] + 1e-9)
    if _free_integer_columns(is_int, lb0, ub0).size == 0:
        st.stop = "no free integer column"
        return
    binary = is_int & (lb0 >= -1e-9) & (ub0 <= 1.0 + 1e-9)
    rng = np.random.default_rng(seed)
    cl, cu = (np.asarray(v, dtype=np.float64) for v in _infer_constraint_bounds(ev))

    def left() -> float:
        return deadline - time.perf_counter()

    may_down, may_up = _locks(model, ev, lb0, ub0)

    in_cover: Optional[np.ndarray] = None
    if prefer_cover:
        try:
            clauses = cover_requirements(model)
        except (TypeError, ValueError):
            clauses = []
        if clauses:
            cost = np.where(lb0 == ub0, 0.0, 1.0)
            t = left()
            try:
                cov = compute_cover(
                    clauses,
                    n,
                    free_cost=cost,
                    time_limit=max(1e-3, t) if math.isfinite(t) else None,
                )
            except CoverTimeLimit:
                cov = None  # the cover only orders the dive; it dives without one
            if cov is not None:
                in_cover = np.zeros(n, dtype=bool)
                in_cover[list(cov.columns)] = True
                st.cover_size = len(cov.columns)

    # The probing LP: the McCormick relaxation over the root box, its structural
    # column bounds narrowed to the dive's box at each solve (still a relaxation).
    lp = None
    if var_select == "double":
        lp = _ProbingLP.build(model, lb0, ub0, deadline)
        st.lp_built = lp is not None

    with model.saved_bounds():
        prop = _BoxPropagator(model, lb0, ub0, is_int)
        st.propagations += 1
        if not prop.start(deadline):
            st.stop = "root box refuted by propagation"
            return

        def solve_nlp(x0: np.ndarray, iters_left: int) -> Optional[np.ndarray]:
            """The NLP over the committed box; its point when feasible, else ``None``."""
            _write_box(model, prop.lb, prop.ub)
            opts: dict[str, Any] = ph._heuristic_nlp_options(nlp_options)
            opts["max_iter"] = int(max(iters_left, MIN_NLP_ITER))
            t = left()
            if math.isfinite(t):
                opts["max_wall_time"] = max(1e-3, min(t, float(opts.get("max_wall_time", t))))
            st.nlp_solves += 1
            res = backend(ev, np.clip(x0, prop.lb, prop.ub), options=opts)
            st.nlp_iterations += int(getattr(res, "iterations", 0) or 0)
            x = getattr(res, "x", None)
            if x is None:
                return None
            x = np.asarray(x, dtype=np.float64)
            if x.shape != (n,) or not np.all(np.isfinite(x)):
                return None
            # SCIP's ``nlpsolstat <= FEASIBLE``: the point satisfies the rows and the box.
            if np.any(x < prop.lb - 1e-6) or np.any(x > prop.ub + 1e-6):
                return None
            if not ph._check_constraint_feasibility(ev, x, cl=cl, cu=cu):
                return None
            return x

        # The NLP relaxation's point (SCIP: solve it unless solved already).
        x_nlp: Optional[np.ndarray] = None
        if x_start is not None:
            xs = np.asarray(x_start, dtype=np.float64)[:n]
            if (
                np.all(np.isfinite(xs))
                and np.all(xs >= prop.lb - 1e-6)
                and np.all(xs <= prop.ub + 1e-6)
                and ph._check_constraint_feasibility(ev, xs, cl=cl, cu=cu)
            ):
                x_nlp = xs.copy()
        if x_nlp is None:
            if left() <= 0.0:
                st.stop = "deadline"
                return
            x0 = (
                np.asarray(x_start, dtype=np.float64)[:n]
                if x_start is not None
                else np.clip(
                    0.5 * (np.clip(prop.lb, -1e4, 1e4) + np.clip(prop.ub, -1e4, 1e4)),
                    prop.lb,
                    prop.ub,
                )
            )
            x_nlp = solve_nlp(x0, max_nlp_iterations)
            if x_nlp is None:
                st.stop = "NLP relaxation infeasible or failed"
                return
        st.started = True
        x_first = x_nlp.copy()  # SCIP's ``nlpstart 's'``: the backtrack warm start

        def frac_cands(x: np.ndarray) -> np.ndarray:
            free = _free_integer_columns(is_int, prop.lb, prop.ub)
            if free.size == 0:
                return free
            v = x[free]
            fr = np.abs(v - np.round(v)) > _INT_TOL
            # Values outside the box (within the NLP's tolerance) count as at the bound.
            inside = (v >= prop.lb[free]) & (v <= prop.ub[free])
            out: np.ndarray = free[fr & inside]
            return out

        def at_integers(x: np.ndarray) -> np.ndarray:
            out = x.copy()
            out[is_int] = np.clip(np.round(out[is_int]), prop.lb[is_int], prop.ub[is_int])
            return out

        def offer_integral(x: np.ndarray) -> Iterator[np.ndarray]:
            """An integral NLP point, as SCIP's ``SCIPtrySol`` would take it. SCIP
            keeps the NLP's values (integral within its feastol); discopt's gate
            snaps the integers, which can move a row with large terms past its
            tolerance (nvs01: 6.4e-6 on an equality whose terms are ~1.6e4). So the
            integers are fixed at their rounded values and the continuous columns
            re-solved first (``subnlp``); the snapped point is offered only when that fails."""
            snapped = at_integers(x)
            t = left()
            if t > 0.0:
                _write_box(model, prop.lb, prop.ub)
                st.polish_nlps += 1
                pol = ph.subnlp(
                    model,
                    snapped,
                    evaluator=ev,
                    backend=backend,
                    nlp_options=nlp_options,
                    time_budget=t if math.isfinite(t) else None,
                )
                if pol is not None and pol[0] is not None:
                    st.yielded += 1
                    yield np.asarray(pol[0], dtype=np.float64)
                    # Not the snapped point too: on nvs05 it is 3e-9 cheaper, so a
                    # best-objective consumer would take it, and SCIP's absolute
                    # check rejects it (an equality off by 2.9e-5).
                    return
            st.yielded += 1
            yield snapped

        cands = frac_cands(x_nlp)
        if cands.size == 0:
            st.stop = "NLP relaxation integral"
            yield from offer_integral(x_nlp)
            return

        def obj_grad(x: np.ndarray) -> np.ndarray:
            g = np.asarray(ev.evaluate_gradient(x), dtype=np.float64)
            return g if np.all(np.isfinite(g)) else np.zeros(n)

        x_lp: Optional[np.ndarray] = None
        lp_obj = -math.inf
        if lp is not None:
            st.lp_solves += 1
            sol = lp.solve(prop.lb, prop.ub, left())
            if sol is not None:
                x_lp, lp_obj = sol
        searchbound = math.inf
        if incumbent_obj is not None and lower_bound is not None:
            if math.isfinite(incumbent_obj) and math.isfinite(lower_bound):
                searchbound = lower_bound + MAX_DIVE_UB_QUOT * (incumbent_obj - lower_bound)

        n_free0 = int(_free_integer_columns(is_int, lb0, ub0).size)
        maxdivedepth = 10 * n_free0
        boxes: dict[int, tuple[np.ndarray, np.ndarray]] = {0: (prop.lb.copy(), prop.ub.copy())}
        divedepth = 0
        lastnlpsolvedepth = 0
        backtrackdepth = -1
        bt_col = -1
        bt_val = 0.0
        bt_roundup = False
        nfeasnlps = 1
        startn = int(cands.size)
        cutoff = False
        nlp_error = False
        nlp_ok = True  # SCIP's ``nlpsolstat <= FEASIBLE or UNKNOWN``
        quot = float(fix_quot)
        nlp_branch_cands = int(cands.size)

        while (
            not nlp_error
            and not cutoff
            and nlp_ok
            and cands.size > 0
            and (
                nfeasnlps < max_feas_nlps
                or cands.size <= startn - divedepth // 2
                or (
                    nfeasnlps < maxdivedepth
                    and st.nlp_iterations < max_nlp_iterations
                    and (lp_obj if x_lp is not None else -math.inf) < searchbound
                )
            )
        ):
            if left() <= 0.0:
                st.stop = "deadline"
                return
            divedepth += 1
            st.steps += 1
            st.max_depth = max(st.max_depth, divedepth)

            if x_lp is not None:
                free = _free_integer_columns(is_int, prop.lb, prop.ub)
                choice = _choose_double(
                    free, x_nlp, x_lp, prop.lb, prop.ub, binary, may_down, may_up, in_cover, rng
                )
            else:
                if var_select == "double":
                    st.fractional_fallbacks += 1
                choice = _choose_fractional(
                    cands,
                    x_nlp,
                    prop.lb,
                    prop.ub,
                    binary,
                    may_down,
                    may_up,
                    obj_grad(x_nlp),
                    in_cover,
                    rng,
                )

            if (choice is None or choice.mayround) and backtrackdepth == -1:
                rounded = _round_solution(x_nlp, cands, may_down, may_up, obj_grad(x_nlp))
                if rounded is not None:
                    st.roundings_tried += 1
                    st.yielded += 1
                    yield rounded
            if choice is None:
                st.stop = "no candidate inside the box"
                break

            backtracked = False
            nlp_solved_ok = False
            while True:  # SCIP's ``do { ... } while( backtracked )``
                if backtracked and backtrackdepth > 0:
                    col, val, roundup = bt_col, bt_val, bt_roundup
                    if prop.lb[col] >= prop.ub[col] - 0.5:
                        cutoff = True
                        break
                    if val < prop.lb[col] - _INT_TOL or val > prop.ub[col] + _INT_TOL:
                        break
                    lo, hi = (
                        (_feas_ceil(val), prop.ub[col])
                        if roundup
                        else (prop.lb[col], _feas_floor(val))
                    )
                    backtrackdepth = -1
                else:
                    col, val = choice.col, choice.boundval
                    if prop.lb[col] >= prop.ub[col] - 0.5:
                        cutoff = True
                        break
                    if val < prop.lb[col] - _INT_TOL or val > prop.ub[col] + _INT_TOL:
                        break
                    up = choice.roundup == (not backtracked)
                    if up:
                        lo, hi = _feas_ceil(val), prop.ub[col]
                    else:
                        lo, hi = prop.lb[col], _feas_floor(val)
                    half = int(min(quot * cands.size, nlp_branch_cands) / 2.0)
                    if backtrackdepth == -1 or divedepth - lastnlpsolvedepth == half:
                        backtrackdepth, bt_col, bt_val, bt_roundup = divedepth, col, val, not up
                st.propagations += 1
                ok = prop.trial_bounds(col, lo, hi, deadline)
                st.trace.append((divedepth, col, float(lo), float(hi), "ok" if ok else "refuted"))
                cutoff = not ok
                if cutoff:
                    st.cutoffs["propagation"] += 1
                if not cutoff and lp is not None and x_lp is not None:
                    st.lp_solves += 1
                    sol = lp.solve(prop.lb, prop.ub, left())
                    if sol is None:
                        if lp.last_infeasible:
                            cutoff = True
                            st.cutoffs["lp"] += 1
                        else:
                            x_lp = None  # not optimal: 'f' from here
                            nlp_branch_cands = 0
                    else:
                        x_lp, lp_obj = sol
                        free = _free_integer_columns(is_int, prop.lb, prop.ub)
                        nlp_branch_cands = int(
                            np.count_nonzero(np.abs(x_lp[free] - np.round(x_lp[free])) > _INT_TOL)
                        )
                solvenlp = backtracked
                if not solvenlp and not cutoff:
                    solvenlp = lastnlpsolvedepth < divedepth - quot * cands.size
                    if not solvenlp:
                        v = x_nlp[cands]
                        solvenlp = bool(
                            np.all((v < prop.lb[cands] - _EPS) | (v > prop.ub[cands] + _EPS))
                        )
                nlp_solved_ok = False
                if not cutoff and solvenlp:
                    if left() <= 0.0:
                        st.stop = "deadline"
                        return
                    start = x_first if backtracked else x_nlp
                    try:
                        x_new = solve_nlp(start, max_nlp_iterations - st.nlp_iterations)
                    except OpenMPRuntimeConflictError:
                        raise  # #2205: the refusal must reach the caller, not end the dive
                    except BaseException as exc:  # a backend panic ends the dive
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        nlp_error = True
                        st.stop = f"NLP error: {type(exc).__name__}"
                        break
                    if x_new is None:
                        cutoff = True
                        st.cutoffs["nlp"] += 1
                    else:
                        x_nlp = x_new
                        lastnlpsolvedepth = divedepth
                        backtrackdepth = -1
                        nfeasnlps += 1
                        st.feasible_nlps += 1
                        nlp_solved_ok = True
                if not cutoff:
                    boxes[divedepth] = (prop.lb.copy(), prop.ub.copy())
                if cutoff and not backtracked and backtrack:
                    st.backtracks += 1
                    retry_col = choice.col if backtrackdepth == -1 else bt_col
                    if backtrackdepth == -1:
                        target = divedepth - 1
                    else:
                        target = backtrackdepth - 1
                        divedepth = backtrackdepth
                        quot *= 0.5
                    blb, bub = boxes[target]
                    prop.reset(blb, bub)
                    for d in [d for d in boxes if d > target]:
                        del boxes[d]
                    st.trace.append((target, retry_col, math.nan, math.nan, "backtrack"))
                    backtracked = True
                    continue
                break
            nlp_ok = not cutoff
            if nlp_solved_ok:
                cands = frac_cands(x_nlp)

        if nlp_error:
            return
        if cutoff:
            st.stop = st.stop or "cutoff"
            return
        if cands.size == 0 and nlp_ok:
            st.stop = "integral"
            yield from offer_integral(x_nlp)
            return
        st.stop = st.stop or "depth/iteration limit"


class _ProbingLP:
    """The McCormick LP of the model over a root box, solved with its structural
    columns narrowed to the dive's box: SCIP's probing LP.

    The standard form ``[A | I] z = b`` (one slack per row) is built once. The first
    solve is cold (SCIP's node LP); each later one starts the Rust dual simplex from
    the previous optimal basis, only the bounds having changed, and is capped at
    :data:`PROBING_LP_ITER` pivots (``SCIPsolveProbingLP(scip, 100, ...)``). A capped
    or numerically failed solve is not optimal, and the selection falls back to the
    fractional rule from there, as SCIP's does. Measured on p_ball_30b_5p_3d_h
    (#2431 set): the cold solves cost 0.50 s each.
    """

    def __init__(self, c, A, b, bounds, n):
        from discopt.solvers.lp_simplex import _LP_INF, _finite_box

        self.n = n
        n_cols = len(bounds)
        m = A.shape[0]
        self.m = m
        self.n_cols = n_cols
        a_std = sp.hstack([A.tocsr(), sp.identity(m, format="csr")], format="csc").tocsc()
        a_std.sort_indices()
        self.indptr = np.ascontiguousarray(a_std.indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(a_std.indices, dtype=np.int64)
        self.data = np.ascontiguousarray(a_std.data, dtype=np.float64)
        self.c = np.ascontiguousarray(
            np.concatenate([np.asarray(c, dtype=np.float64), np.zeros(m)])
        )
        self.b = np.ascontiguousarray(np.asarray(b, dtype=np.float64))
        lo = np.array([np.nan if lo is None else lo for lo, _ in bounds], dtype=np.float64)
        hi = np.array([np.nan if hi is None else hi for _, hi in bounds], dtype=np.float64)
        self.lb0, self.ub0 = _finite_box(lo, hi)
        self.inf = _LP_INF
        self.basis: Optional[tuple[Any, Any]] = None
        self.last_infeasible = False
        self.warm_solves = 0

    @classmethod
    def build(cls, model: Model, lb: np.ndarray, ub: np.ndarray, deadline: float):
        from discopt._relax.canonical_expr import RelaxationBuildAborted
        from discopt._relax.discretization import DiscretizationState
        from discopt._relax.milp_relaxation import build_milp_relaxation
        from discopt._relax.term_classifier import classify_nonlinear_terms

        try:
            relax, _varmap = build_milp_relaxation(
                model,
                classify_nonlinear_terms(model),
                DiscretizationState(),
                bound_override=(lb, ub),
                build_deadline=deadline,
                abort_deadline=deadline,
            )
        except RelaxationBuildAborted:
            return None
        bounds = list(relax._bounds)
        if len(bounds) < lb.shape[0]:
            return None
        A = relax._A_ub
        A = sp.csr_matrix(A) if A is not None else sp.csr_matrix((0, len(bounds)))
        b = np.asarray(relax._b_ub, dtype=np.float64) if relax._b_ub is not None else np.zeros(0)
        c = np.asarray(relax._c, dtype=np.float64)
        return cls(c, A, b, bounds, lb.shape[0])

    def solve(
        self, lb: np.ndarray, ub: np.ndarray, time_left: float
    ) -> Optional[tuple[np.ndarray, float]]:
        from discopt._rust import solve_lp_warm_csc_py

        self.last_infeasible = False
        if math.isfinite(time_left) and time_left <= 0.0:
            return None
        s_lb = self.lb0.copy()
        s_ub = self.ub0.copy()
        s_lb[: self.n] = np.maximum(s_lb[: self.n], np.where(np.isfinite(lb), lb, -self.inf))
        s_ub[: self.n] = np.minimum(s_ub[: self.n], np.where(np.isfinite(ub), ub, self.inf))
        lb_std = np.ascontiguousarray(np.concatenate([s_lb, np.zeros(self.m)]))
        ub_std = np.ascontiguousarray(np.concatenate([s_ub, np.full(self.m, self.inf)]))
        kw: dict[str, Any] = {}
        if math.isfinite(time_left):
            kw["time_limit_s"] = max(1e-3, float(time_left))
        warm = self.basis is not None
        if warm:
            kw["max_iter"] = PROBING_LP_ITER
            self.warm_solves += 1
        status, x_full, obj, _it, cs, bv, _dual, _ray = solve_lp_warm_csc_py(
            self.c,
            self.m,
            self.n_cols + self.m,
            self.indptr,
            self.indices,
            self.data,
            self.b,
            lb_std,
            ub_std,
            self.basis[0] if self.basis is not None else None,
            self.basis[1] if self.basis is not None else None,
            **kw,
        )
        if status == "infeasible":
            self.last_infeasible = True
            return None
        if status != "optimal" or x_full is None:
            return None
        self.basis = (cs, bv)
        x = np.asarray(x_full, dtype=np.float64)[: self.n]
        return x, float(obj)


@attributed("nlp_diving", declined=list)
def nlp_diving_candidates(
    evaluator,
    x: np.ndarray,
    *,
    model: Model,
    lift=None,
    backend=None,
    time_budget: Optional[float] = None,
    deadline: Optional[float] = None,
    nlp_options: Optional[dict] = None,
) -> list[np.ndarray]:
    """In-solve NLP dive (#2441 item 4): candidate points, unverified.

    ``x`` is the NLP relaxation's solution; ``evaluator`` and ``model`` are the
    source model's. ``lift=(lift_evaluator, lift_x)`` is for a solve on a
    factorable lift whose first ``len(x)`` columns are the source model: each
    candidate's aux columns are recomputed from their defining rows, and one whose
    completion fails is dropped (as for the nonconvex pump). Inside a solve it runs
    only when the ``nlp_diving`` heuristic is on (ON by default since its §5 panel);
    the caller verifies.

    It stops at ``deadline`` (the solve's) or after ``time_budget`` seconds,
    whichever is first. Its work is bounded by counts as well: SCIP's NLP iteration
    budget (:data:`MAX_NLP_ITERATIONS`) and depth rule.
    """
    from discopt._relax.primal_heuristics import complete_dependent_columns

    stop = math.inf if deadline is None else float(deadline)
    if time_budget is not None:
        stop = min(stop, time.perf_counter() + max(1e-3, float(time_budget)))
    cands = list(
        nlp_diving(
            model,
            stop,
            evaluator=evaluator,
            backend=backend,
            nlp_options=nlp_options,
            x_start=x,
        )
    )
    if lift is None:
        return cands
    lift_ev, lift_x = lift
    lifted = []
    for cand in cands:
        full = np.asarray(lift_x, dtype=np.float64)[: lift_ev.n_variables].copy()
        n = cand.shape[0]
        full[:n] = cand
        pt = complete_dependent_columns(lift_ev, full, np.arange(full.shape[0]) >= n)
        if pt is not None:
            lifted.append(pt)
    return lifted
