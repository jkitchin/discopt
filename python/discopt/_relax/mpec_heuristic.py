"""MPEC heuristic for binary MINLP (#2441 item 5): SCIP's ``heur_mpec.c`` on discopt's NLP.

Derived from SCIP 10.0.2 ``src/scip/heur_mpec.c`` (Copyright 2002-2026 Zuse Institute
Berlin, Apache License 2.0; see ``THIRD_PARTY_NOTICES.md``), which implements
:cite:t:`Schewe2019`. This is an independent Python port of its loop, not a
translation of its data structures: SCIP's NLPI problem is the model's NLP evaluator
wrapped with the regularization rows (:class:`_ScholtesEvaluator`), its NLP solver is
discopt's NLP backend, and its sub-NLP heuristic is
:func:`discopt._relax.primal_heuristics.subnlp`.

A binary ``z in {0, 1}`` is the complementarity constraint ``z (1 - z) = 0`` with
``z in [0, 1]``. That MPEC violates every standard constraint qualification, so it is
relaxed as Scholtes does, ``z (1 - z) <= theta``, and a sequence of these regularized
NLPs is solved with ``theta`` driven to 0. With SCIP's default parameters:

* Every non-fixed binary column gets the row ``z - z^2 <= theta``, ``theta = 0.125``
  at first (below 1/4, so the row already splits ``[0, 1]`` in two). With an
  incumbent, the objective is also bounded by SCIP's cutoff
  ``(1 - minimprove) UB + minimprove LB`` (``minimprove = 0.01``).
* The NLP is solved from the start point with SCIP's tightened tolerances (feasibility
  and optimality tolerances divided by 10) and an iteration cap of 500 per solve.
* **Feasible, binaries integral** (within 1e-6): the point is offered; stop.
* **Feasible, binaries fractional**: the next start is this point, ``theta *= 0.5``,
  and any binaries fixed by the step below are released.
* **Infeasible, every regularization row satisfied**: stop (the model's own rows are
  what failed).
* **Infeasible, some regularization row violated**: first re-initialize, setting every
  binary's start value to the *opposite* of its rounding (``z >= 0.5`` starts at 0);
  if that solve fails too, fix each violating binary at the opposite of its rounding;
  if that fails as well, stop. The opposite value is deliberate (SCIP's
  ``heur_mpec.h``, after :cite:t:`Schewe2019` §3.1): an NLP solver that could not
  push ``z`` to the nearer end suggests the far end is where a solution lies.
* **Sub-NLP**: once the largest binary violation ``min(z, 1 - z)`` is at most 1e-3
  (or the cost budget is spent), the point's binaries are rounded and fixed and the
  continuous columns re-solved, once per call. A point found there ends the loop.
* **Stopping**: 100 iterations, an NLP the backend could not solve (no point, or a
  point neither optimal nor feasible to the tolerance), or the NLP cost budget
  ``1e8`` spent, charged ``iterations * cost_per_iteration * n_binaries`` per solve.
  ``cost_per_iteration`` is SCIP's estimate: per row, its linear columns plus three
  times the size of its nonlinear expression.

Where this differs from SCIP, and why:

* **The start point** is the NLP relaxation's solution (the caller's ``x_start``),
  not SCIP's LP solution: discopt's native seed holds the former.
* **An integral NLP point is not offered as is.** SCIP's ``SCIPtrySol`` keeps the
  NLP's values (integral within its feastol); discopt's gate snaps the integers, which
  can move a row with large terms past its tolerance (item 4 measured this on nvs01).
  So the binaries are fixed at their rounded values and the continuous columns
  re-solved first; the snapped point is offered only when that fails.
* **The NLP status** is mapped from the backend's: optimal is SCIP's ``LOCOPT``, a
  locally infeasible verdict (Ipopt code 2) is ``LOCINFEASIBLE``, and any other point
  is ``FEASIBLE`` when its largest violation (rows and box) is within the tolerance,
  else ``UNKNOWN`` -- SCIP's ``nlpi_ipopt.cpp`` ``check_feasibility`` rule.
* **Run conditions.** SCIP calls it every 50 depths from the root
  (``HEUR_FREQ = 50``), when the gap left is at least 5% and fewer than 10
  consecutive calls failed. discopt calls it once, in the native kernel's seed, with
  no incumbent (gap infinite, no failed call yet), so those conditions always hold.
  It declines models with a free general integer, with no free binary, or with SOS
  constraints, as SCIP does.
* **The cost estimate** counts each row's affine part on discopt's expression DAG
  (one per variable occurrence) and three per node of each maximal non-affine
  subtree, the subtree read in SCIP's canonical form (n-ary sums carrying their
  coefficients and constants; see :func:`_tree_size`). The objective is a row when
  nonlinear (SCIP reformulates a nonlinear objective as one).

Soundness: nothing here is trusted. Every point leaves as a candidate the caller
verifies against the original model; the regularized NLPs only steer. The model is
not modified (the box of the regularized NLP lives in the wrapper).
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from discopt._heuristic_ledger import attributed
from discopt._relax._numeric import row_bound_excess
from discopt.modeling.core import Model

#: SCIP's defaults (``heur_mpec.c`` lines 73-81).
INIT_THETA = 0.125
SIGMA = 0.5
MAX_ITER = 100
MAX_NLP_ITER = 500
MIN_GAP_LEFT = 0.05
SUBNLP_TRIGGER = 1e-3
MAX_NLP_COST = 1e8
MIN_IMPROVE = 0.01
MAX_N_UNSUCC = 10
#: SCIP's ``feastol`` (1e-6) and ``dualfeastol`` (1e-7), both divided by 10 for the
#: regularized NLPs (``nlpparam.feastol /= 10.0; nlpparam.opttol /= 10.0``).
NLP_FEASTOL = 1e-7
NLP_OPTTOL = 1e-8
#: ``nlpi_ipopt.cpp``: ``constr_viol_tol = FEASTOLFACTOR * feastol``.
_FEASTOLFACTOR = 0.9
#: ``SCIPisFeasIntegral`` (SCIP's feastol) and ``SCIPisLE`` (SCIP's epsilon).
_INT_TOL = 1e-6
_EPS = 1e-9
#: ``SCIPsumepsilon``, subtracted from the incumbent for the cutoff.
_SUM_EPS = 1e-6
#: Ipopt ``Infeasible_Problem_Detected`` (``LOCAL_INFEASIBILITY``).
_IPOPT_LOCALLY_INFEASIBLE = 2
#: Cap on the expression-size walk of the cost estimate (a heavily shared DAG
#: counted as a tree can be exponential; SCIP's recursion would be too).
_MAX_EXPR_NODES = 10_000_000


@dataclass
class MpecStats:
    """What one call of the MPEC heuristic did."""

    #: Binary columns regularized (SCIP's ``nbinvars``).
    n_binaries: int = 0
    #: SCIP's ``nlpcostperiter`` and what was left of ``maxnlpcost`` at the end.
    cost_per_iteration: float = 0.0
    cost_left: float = MAX_NLP_COST
    iterations: int = 0
    nlp_solves: int = 0
    nlp_iterations: int = 0
    reinits: int = 0
    fixings: int = 0
    unfixings: int = 0
    subnlp_calls: int = 0
    polish_nlps: int = 0
    yielded: int = 0
    #: ``theta`` of the last regularized NLP solved.
    theta: float = INIT_THETA
    #: Whether an objective cutoff row was posed (an incumbent was given).
    cutoff: Optional[float] = None
    stop: str = ""
    #: One entry per iteration: ``(theta, solstat, max binary violation, max
    #: regularization violation, event)``; ``solstat`` is ``"locopt"``,
    #: ``"feasible"``, ``"infeasible"`` or ``"unknown"`` and ``event`` what the loop
    #: did next (``"found"``, ``"shrink"``, ``"reinit"``, ``"fix"``, ``"stop"``).
    trace: list = field(default_factory=list)
    #: Columns fixed by each ``"fix"`` event, with the value each was fixed at.
    fixed: list = field(default_factory=list)


def _is_affine_scalar_factor(e, model) -> bool:
    from discopt._relax.sparsity import _variable_indices_iterative

    return not _variable_indices_iterative(e, model)


def _tree_size(expr, model, budget: list) -> int:
    """SCIP's ``getExprSize`` on discopt's DAG: nodes of ``expr`` counted as a tree
    (shared subtrees once per occurrence), stopping once ``budget[0]`` is spent.

    Counted in SCIP's canonical form, where a sum is one n-ary node carrying its
    coefficients and constant: constants are not nodes, a ``+``/``-`` chain is one
    node, and a negation or a product/quotient by a variable-free factor is folded
    into the coefficient. Counting discopt's binary tree literally doubled the
    estimate on p_ball_30b_5p_3d_h (130 against SCIP's ~66 per perspective row),
    which spent the budget after 3 regularized NLPs where SCIP's first call found
    a point."""
    from discopt.modeling.core import BinaryOp, Constant, Parameter, UnaryOp
    from discopt.serialize import _children

    n = 0
    stack = [(expr, False)]  # (node, parent is a sum node)
    while stack and budget[0] > 0:
        e, in_sum = stack.pop()
        budget[0] -= 1
        if isinstance(e, (Constant, Parameter)):
            continue
        if isinstance(e, BinaryOp) and e.op in ("+", "-"):
            n += 0 if in_sum else 1
            stack.extend((c, True) for c in (e.left, e.right))
            continue
        if isinstance(e, UnaryOp) and e.op == "neg":
            stack.append((e.operand, in_sum))
            continue
        if isinstance(e, BinaryOp) and e.op in ("*", "/"):
            if _is_affine_scalar_factor(e.right, model):
                stack.append((e.left, in_sum))
                continue
            if e.op == "*" and _is_affine_scalar_factor(e.left, model):
                stack.append((e.right, in_sum))
                continue
        n += 1
        stack.extend((c, False) for c in _children(e))
    return n


def _row_cost(expr, model, budget: list) -> float:
    """SCIP's per-row ``nlpcostperiter`` term on discopt's DAG: one per variable
    reached through an affine path, three per node of each maximal non-affine subtree."""
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        IndexExpression,
        Parameter,
        SumExpression,
        SumOverExpression,
        UnaryOp,
        Variable,
    )

    cost = 0.0
    stack = [expr]
    while stack:
        e = stack.pop()
        if isinstance(e, (Constant, Parameter)):
            continue
        if isinstance(e, Variable):
            cost += float(e.size)
            continue
        if isinstance(e, IndexExpression) and isinstance(e.base, Variable):
            cost += 1.0
            continue
        if isinstance(e, BinaryOp) and e.op in ("+", "-"):
            stack.extend((e.left, e.right))
            continue
        if isinstance(e, BinaryOp) and e.op == "*":
            if _is_affine_scalar_factor(e.left, model):
                stack.append(e.right)
                continue
            if _is_affine_scalar_factor(e.right, model):
                stack.append(e.left)
                continue
        if isinstance(e, BinaryOp) and e.op == "/" and _is_affine_scalar_factor(e.right, model):
            stack.append(e.left)
            continue
        if isinstance(e, UnaryOp) and e.op == "neg":
            stack.append(e.operand)
            continue
        if isinstance(e, SumExpression):
            stack.append(e.operand)
            continue
        if isinstance(e, SumOverExpression):
            stack.extend(e.terms)
            continue
        cost += 3.0 * _tree_size(e, model, budget)
    return cost


def nlp_cost_per_iteration(model: Model) -> float:
    """SCIP's ``nlpcostperiter`` for ``model`` (see the module docstring)."""
    from discopt.modeling.core import Constraint
    from discopt.modeling.core import Variable as _Var

    budget = [_MAX_EXPR_NODES]
    cost = 0.0
    for con in model._constraints:
        if isinstance(con, Constraint):
            cost += _row_cost(con.body, model, budget)
    obj = getattr(model, "_objective", None)
    if obj is not None:
        from discopt._relax.sparsity import _collect_nonlinear_columns

        nonlin: set[int] = set()
        try:
            _collect_nonlinear_columns(obj.expression, model, nonlin)
        except TypeError:
            nonlin = {0}
        if nonlin and not isinstance(obj.expression, _Var):
            cost += _row_cost(obj.expression, model, budget)
    return cost


def _cutoff(incumbent_obj: Optional[float], lower_bound: Optional[float]) -> Optional[float]:
    """SCIP's ``createNLP`` cutoff (minimisation sense) for ``minimprove = 0.01``."""
    if incumbent_obj is None or not math.isfinite(incumbent_obj):
        return None
    ub = float(incumbent_obj)
    if lower_bound is not None and math.isfinite(lower_bound):
        c = (1.0 - MIN_IMPROVE) * ub + MIN_IMPROVE * float(lower_bound)
    elif ub >= 0.0:
        c = (1.0 - MIN_IMPROVE) * ub
    else:
        c = (1.0 + MIN_IMPROVE) * ub
    return min(ub - _SUM_EPS, c)


class _ScholtesEvaluator:
    """The model's NLP plus Scholtes's rows ``z - z^2 <= theta`` (and a cutoff row).

    Rows are ``[model rows, objective (with a cutoff), z_k - z_k^2 for each binary]``;
    the bounds go to the backend through ``constraint_bounds`` (:meth:`bounds`). Every
    model-row call is the wrapped evaluator's; the regularization rows' Jacobian is
    ``1 - 2 z_k`` and their Hessian ``-2`` on the diagonal. The objective row's Hessian
    is the objective's, so the Lagrangian Hessian is the wrapped one's with the
    objective factor raised by that row's multiplier, on the same structure plus any
    missing diagonal entry of a binary. The box lives here (``lb``/``ub``), so fixing
    a binary does not touch the model.
    """

    def __init__(self, evaluator, bin_idx: np.ndarray, cutoff: Optional[float], obj_cols):
        self._ev = evaluator
        self._bin = np.asarray(bin_idx, dtype=np.int64)
        self._m = int(evaluator.n_constraints)
        self._n = int(evaluator.n_variables)
        self.cutoff = cutoff
        self._nc = 1 if cutoff is not None else 0
        lb, ub = evaluator.variable_bounds
        self.lb = np.asarray(lb, dtype=np.float64).copy()
        self.ub = np.asarray(ub, dtype=np.float64).copy()
        self.theta = INIT_THETA
        self._obj_cols = (
            np.arange(self._n, dtype=np.int64)
            if obj_cols is None
            else np.asarray(sorted(obj_cols), dtype=np.int64)
        )
        self._sparse = bool(
            hasattr(evaluator, "has_sparse_structure") and evaluator.has_sparse_structure()
        )
        if self._sparse:
            jr, jc = evaluator.jacobian_structure()
            jr = np.asarray(jr, dtype=np.int64)
            jc = np.asarray(jc, dtype=np.int64)
            rows = [jr]
            cols = [jc]
            if self._nc:
                rows.append(np.full(self._obj_cols.shape[0], self._m, dtype=np.int64))
                cols.append(self._obj_cols)
            rows.append(self._m + self._nc + np.arange(self._bin.shape[0], dtype=np.int64))
            cols.append(self._bin)
            self._jac = (np.concatenate(rows), np.concatenate(cols))
            hr, hc = evaluator.hessian_structure()
            hr = np.asarray(hr, dtype=np.int64)
            hc = np.asarray(hc, dtype=np.int64)
            diag_at = {int(r): k for k, (r, c) in enumerate(zip(hr, hc)) if r == c}
            extra = [int(j) for j in self._bin if int(j) not in diag_at]
            self._n_hbase = hr.shape[0]
            self._hess = (
                np.concatenate([hr, np.asarray(extra, dtype=np.int64)]),
                np.concatenate([hc, np.asarray(extra, dtype=np.int64)]),
            )
            pos = dict(diag_at)
            for k, j in enumerate(extra):
                pos[j] = self._n_hbase + k
            self._diag_pos = np.asarray([pos[int(j)] for j in self._bin], dtype=np.int64)

    def __getattr__(self, name: str) -> Any:
        # Objective, timing bucket and anything else are the wrapped evaluator's.
        return getattr(self._ev, name)

    # -- shape / bounds ---------------------------------------------------------
    @property
    def n_variables(self) -> int:
        return self._n

    @property
    def n_constraints(self) -> int:
        return self._m + self._nc + int(self._bin.shape[0])

    @property
    def variable_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lb, self.ub

    def bounds(self, cl: np.ndarray, cu: np.ndarray) -> list[tuple[float, float]]:
        """``constraint_bounds`` for the backend: the model rows' ``(cl, cu)``, the
        cutoff and ``(-inf, theta]`` on every regularization row."""
        nb = int(self._bin.shape[0])
        lo = np.concatenate([cl, np.full(self._nc, -np.inf), np.full(nb, -np.inf)])
        hi = np.concatenate(
            [cu, np.full(self._nc, float(self.cutoff or 0.0)), np.full(nb, self.theta)]
        )
        return list(zip(lo.tolist(), hi.tolist()))

    def has_sparse_structure(self) -> bool:
        return self._sparse

    # -- rows -------------------------------------------------------------------
    def evaluate_constraints(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        parts = [np.asarray(self._ev.evaluate_constraints(x), dtype=np.float64).reshape(-1)]
        if self._nc:
            parts.append(np.array([self._ev.evaluate_objective(x)], dtype=np.float64))
        z = x[self._bin]
        parts.append(z - z * z)
        return np.concatenate(parts)

    def jacobian_structure(self) -> tuple[np.ndarray, np.ndarray]:
        return self._jac

    def sparsity_pattern(self):
        return self._jac

    def evaluate_jacobian_values(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        parts = [np.asarray(self._ev.evaluate_jacobian_values(x), dtype=np.float64).reshape(-1)]
        if self._nc:
            g = np.asarray(self._ev.evaluate_gradient(x), dtype=np.float64)
            parts.append(g[self._obj_cols])
        parts.append(1.0 - 2.0 * x[self._bin])
        return np.concatenate(parts)

    def evaluate_jacobian(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        nb = int(self._bin.shape[0])
        out = np.zeros((self.n_constraints, self._n), dtype=np.float64)
        if self._m:
            out[: self._m] = np.asarray(self._ev.evaluate_jacobian(x), dtype=np.float64)
        if self._nc:
            out[self._m] = np.asarray(self._ev.evaluate_gradient(x), dtype=np.float64)
        out[self._m + self._nc + np.arange(nb), self._bin] = 1.0 - 2.0 * x[self._bin]
        return out

    def hessian_structure(self) -> tuple[np.ndarray, np.ndarray]:
        return self._hess

    def _split(self, obj_factor: float, lambda_: np.ndarray) -> tuple[float, np.ndarray, Any]:
        lam = np.asarray(lambda_, dtype=np.float64).reshape(-1)
        f = float(obj_factor) + (float(lam[self._m]) if self._nc else 0.0)
        return f, lam[: self._m], lam[self._m + self._nc :]

    def evaluate_hessian_values(
        self, x: np.ndarray, obj_factor: float, lambda_: np.ndarray
    ) -> np.ndarray:
        f, lam_m, lam_r = self._split(obj_factor, lambda_)
        base = np.asarray(self._ev.evaluate_hessian_values(x, f, lam_m), dtype=np.float64)
        out = np.zeros(self._hess[0].shape[0], dtype=np.float64)
        out[: self._n_hbase] = base
        np.add.at(out, self._diag_pos, -2.0 * lam_r)
        return out

    def evaluate_lagrangian_hessian(
        self, x: np.ndarray, obj_factor: float, lambda_: np.ndarray
    ) -> np.ndarray:
        f, lam_m, lam_r = self._split(obj_factor, lambda_)
        full = np.asarray(
            self._ev.evaluate_lagrangian_hessian(x, f, lam_m), dtype=np.float64
        ).copy()
        full[self._bin, self._bin] += -2.0 * lam_r
        return full


def mpec(
    model: Model,
    deadline: float,
    *,
    evaluator=None,
    backend: Optional[Callable] = None,
    nlp_options: Optional[dict] = None,
    x_start: Optional[np.ndarray] = None,
    init_theta: float = INIT_THETA,
    sigma: float = SIGMA,
    max_iter: int = MAX_ITER,
    max_nlp_iter: int = MAX_NLP_ITER,
    subnlp_trigger: float = SUBNLP_TRIGGER,
    max_nlp_cost: float = MAX_NLP_COST,
    incumbent_obj: Optional[float] = None,
    lower_bound: Optional[float] = None,
    stats: Optional[MpecStats] = None,
) -> Iterator[np.ndarray]:
    """One call of SCIP's MPEC heuristic from ``x_start`` (default the box midpoint).

    Yields candidate points, unverified: the sub-NLP's point, and the point of the
    first regularized NLP whose binaries are integral (after a fixed-binary re-solve).
    ``incumbent_obj`` / ``lower_bound`` (minimisation sense, as the evaluator's
    objective) set SCIP's cutoff row; without an incumbent there is none. Stops at
    ``deadline`` (absolute ``perf_counter``). ``stats.stop`` says why it ended; a
    model it does not apply to ends with ``stop`` starting ``"declined: "``.
    """
    from discopt._relax import primal_heuristics as ph
    from discopt.modeling.core import _SOSConstraint
    from discopt.solvers import SolveStatus
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds
    from discopt.validation.feasibility import model_integer_mask, verify_point

    if not 0.0 < init_theta <= 0.25:
        raise ValueError(f"init_theta must be in (0, 0.25], got {init_theta!r}")
    if not 0.0 < sigma < 1.0:
        raise ValueError(f"sigma must be in (0, 1), got {sigma!r}")
    st = stats if stats is not None else MpecStats()
    ev = evaluator if evaluator is not None else ph.cached_evaluator(model)
    if backend is None:
        from discopt.solvers.nlp_backend import get_nlp_solver

        backend = get_nlp_solver("auto")
    lb0, ub0 = (np.asarray(v, dtype=np.float64).copy() for v in ev.variable_bounds)
    n = lb0.shape[0]
    is_int = np.asarray(model_integer_mask(model), dtype=bool)[:n]
    lb0[is_int] = np.ceil(lb0[is_int] - 1e-9)
    ub0[is_int] = np.floor(ub0[is_int] + 1e-9)
    free = is_int & (ub0 - lb0 > 0.5)
    binary = free & (lb0 >= -1e-9) & (ub0 <= 1.0 + 1e-9)
    # ``heurExecMpec``: no general integers, some binaries, no SOS constraints.
    if np.any(free & ~binary):
        st.stop = "declined: the model has a free general integer column"
        return
    bin_idx = np.flatnonzero(binary)
    st.n_binaries = int(bin_idx.size)
    if bin_idx.size == 0:
        st.stop = "declined: no free binary column"
        return
    if any(isinstance(c, _SOSConstraint) for c in model._constraints):
        st.stop = "declined: the model has SOS constraints"
        return

    def left() -> float:
        return deadline - time.perf_counter()

    cl, cu = (np.asarray(v, dtype=np.float64) for v in _infer_constraint_bounds(ev))
    cutoff = _cutoff(incumbent_obj, lower_bound)
    st.cutoff = cutoff
    obj_cols = None
    if cutoff is not None and model._objective is not None:
        from discopt._relax.sparsity import _variable_indices_iterative

        try:
            obj_cols = _variable_indices_iterative(model._objective.expression, model)
        except TypeError:
            obj_cols = None  # every column: a superset is exact, only slower
    reg = _ScholtesEvaluator(ev, bin_idx, cutoff, obj_cols)
    reg.lb[:] = lb0
    reg.ub[:] = ub0

    st.cost_per_iteration = cost_per_iter = nlp_cost_per_iteration(model)
    cost_left = float(max_nlp_cost)
    st.cost_left = cost_left

    if x_start is not None:
        initguess = np.asarray(x_start, dtype=np.float64)[:n].copy()
    else:
        lo = np.clip(lb0, -1e4, 1e4)
        hi = np.clip(ub0, -1e4, 1e4)
        initguess = 0.5 * (lo + hi)
    initguess = np.where(np.isfinite(initguess), initguess, 0.0)
    initguess = np.clip(initguess, lb0, ub0)

    def solve(x0: np.ndarray):
        """One regularized NLP: ``(solstat, x, iterations)``; ``x`` is ``None`` on an
        error (SCIP's ``solstat > LOCINFEASIBLE``: no primal values)."""
        opts: dict[str, Any] = ph._heuristic_nlp_options(nlp_options)
        opts["max_iter"] = int(max_nlp_iter)
        # ``nlpi_ipopt.cpp``: constr_viol_tol = 0.9 feastol, dual/compl_inf_tol = opttol.
        opts.setdefault("constr_viol_tol", _FEASTOLFACTOR * NLP_FEASTOL)
        opts.setdefault("dual_inf_tol", NLP_OPTTOL)
        opts.setdefault("compl_inf_tol", NLP_OPTTOL)
        t = left()
        if math.isfinite(t):
            opts["max_wall_time"] = max(1e-3, min(t, float(opts.get("max_wall_time", t))))
        st.nlp_solves += 1
        res = backend(
            reg, np.clip(x0, reg.lb, reg.ub), constraint_bounds=reg.bounds(cl, cu), options=opts
        )
        iters = int(getattr(res, "iterations", 0) or 0)
        st.nlp_iterations += iters
        x = getattr(res, "x", None)
        if x is None:
            return "error", None, iters
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (n,) or not np.all(np.isfinite(x)):
            return "error", None, iters
        if getattr(res, "status", None) == SolveStatus.OPTIMAL:
            return "locopt", x, iters
        if getattr(res, "raw_status", None) == _IPOPT_LOCALLY_INFEASIBLE:
            return "infeasible", x, iters
        # ``check_feasibility``: FEASIBLE when the largest violation is within feastol.
        g = reg.evaluate_constraints(x)
        rlo, rhi = (np.asarray(v, dtype=np.float64) for v in zip(*reg.bounds(cl, cu)))
        viol = max(
            float(np.max(row_bound_excess(g, rlo, rhi), initial=0.0)),
            float(np.max(np.maximum(reg.lb - x, x - reg.ub), initial=0.0)),
        )
        return ("feasible" if viol <= NLP_FEASTOL else "unknown"), x, iters

    def accepted(x: np.ndarray) -> bool:
        """SCIP's ``stored``: feasible, and improving on the incumbent when one is given."""
        vr = verify_point(model, x, with_objective=incumbent_obj is not None)
        if not vr.ok:
            return False
        if incumbent_obj is None:
            return True
        obj = vr.objective
        if obj is None or not math.isfinite(obj):
            return False
        # ``verify_point`` reports model units; the incumbent is minimisation sense.
        from discopt.modeling.core import ObjectiveSense

        if model._objective is not None and model._objective.sense == ObjectiveSense.MAXIMIZE:
            obj = -obj
        return obj < incumbent_obj

    def rounded(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        out[bin_idx] = np.clip(np.round(out[bin_idx]), lb0[bin_idx], ub0[bin_idx])
        return out

    def run_subnlp(ref: np.ndarray) -> Optional[np.ndarray]:
        t = left()
        if t <= 0.0:
            return None
        out = ph.subnlp(
            model,
            ref,
            evaluator=ev,
            backend=backend,
            nlp_options=nlp_options,
            time_budget=t if math.isfinite(t) else None,
            # The node-FBBT refutation inside stays within the time left too (#2431);
            # without it waterno2_18's sub-NLP ran ~95 s past a 30 s limit.
            bound_refutation=True,
        )
        if out is None or out[0] is None:
            return None
        return np.asarray(out[0], dtype=np.float64)

    theta = float(init_theta)
    reinit = True
    fixed = False
    subnlp_called = False
    subnlp_ref: Optional[np.ndarray] = None
    i = 0
    while i < int(max_iter) and cost_left > 0.0:
        if left() <= 0.0:
            st.stop = "deadline"
            break
        st.iterations += 1
        reg.theta = theta
        st.theta = theta
        solstat, primal, iters = solve(initguess)
        if primal is None:
            st.trace.append((theta, "error", math.nan, math.nan, "stop"))
            st.stop = "NLP error"
            break
        cost_left -= iters * cost_per_iter * bin_idx.size
        st.cost_left = cost_left
        z = primal[bin_idx]
        binaryfeasible = bool(np.all(np.abs(z - np.round(z)) <= _INT_TOL))
        regularfeasible = bool(np.all(z - z * z <= theta + _EPS))
        maxviolreg = float(np.max(z - z * z - theta, initial=0.0))
        maxviolbin = float(np.max(np.minimum(z, 1.0 - z), initial=0.0))
        feasible = solstat in ("locopt", "feasible")
        if solstat == "unknown":
            st.trace.append((theta, solstat, maxviolbin, maxviolreg, "stop"))
            st.stop = "NLP neither solved nor feasible"
            break

        # Sub-NLP once the binaries are nearly integral (or the budget is spent).
        if not subnlp_called and (maxviolbin <= subnlp_trigger + _EPS or cost_left <= 0.0):
            subnlp_ref = rounded(primal)
            st.subnlp_calls += 1
            pt = run_subnlp(subnlp_ref)
            if pt is not None:
                st.yielded += 1
                yield pt
                if accepted(pt):
                    st.trace.append((theta, solstat, maxviolbin, maxviolreg, "found"))
                    st.stop = "sub-NLP found a point"
                    break
            subnlp_called = True

        if feasible and binaryfeasible:
            st.trace.append((theta, solstat, maxviolbin, maxviolreg, "found"))
            snapped = rounded(primal)
            # The sub-NLP above already re-solved this rounding: do not repeat it.
            if subnlp_ref is None or not np.array_equal(subnlp_ref[bin_idx], snapped[bin_idx]):
                st.polish_nlps += 1
                pt = run_subnlp(snapped)
                if pt is not None:
                    st.yielded += 1
                    yield pt
                    st.stop = "binaries integral"
                    break
            st.yielded += 1
            yield snapped
            st.stop = "binaries integral"
            break
        if feasible:
            st.trace.append((theta, solstat, maxviolbin, maxviolreg, "shrink"))
            initguess = primal.copy()
            reinit = True
            theta *= float(sigma)
            if fixed:
                reg.lb[bin_idx] = lb0[bin_idx]
                reg.ub[bin_idx] = ub0[bin_idx]
                fixed = False
                st.unfixings += 1
        elif regularfeasible:
            st.trace.append((theta, solstat, maxviolbin, maxviolreg, "stop"))
            st.stop = "NLP infeasible with the regularization satisfied"
            break
        else:
            if fixed:
                st.trace.append((theta, solstat, maxviolbin, maxviolreg, "stop"))
                st.stop = "fixing did not resolve the infeasibility"
                break
            if not reinit:
                viol = z - z * z > theta + 1e-6  # ``!SCIPisFeasLE(z - z^2, theta)``
                cols = bin_idx[viol]
                vals = np.where(primal[cols] >= 0.5, 0.0, 1.0)
                reg.lb[cols] = vals
                reg.ub[cols] = vals
                fixed = True
                st.fixings += 1
                st.fixed.append(list(zip(cols.tolist(), vals.tolist())))
                st.trace.append((theta, solstat, maxviolbin, maxviolreg, "fix"))
            else:
                initguess = initguess.copy()
                initguess[bin_idx] = np.where(primal[bin_idx] >= 0.5, 0.0, 1.0)
                reinit = False
                st.reinits += 1
                st.trace.append((theta, solstat, maxviolbin, maxviolreg, "reinit"))
        i += 1
    else:
        if not st.stop:
            st.stop = "NLP cost budget spent" if cost_left <= 0.0 else "iteration limit"


@attributed("mpec", declined=list)
def mpec_candidates(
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
    """In-solve MPEC heuristic (#2441 item 5): candidate points, unverified.

    ``x`` is the NLP relaxation's solution; ``evaluator`` and ``model`` are the source
    model's. ``lift=(lift_evaluator, lift_x)`` is for a solve on a factorable lift whose
    first ``len(x)`` columns are the source model: each candidate's aux columns are
    recomputed from their defining rows, and one whose completion fails is dropped (as
    for the nonconvex pump). Inside a solve it runs only when the ``mpec`` heuristic is
    on; the caller verifies.

    It stops at ``deadline`` (the solve's) or after ``time_budget`` seconds, whichever
    is first. Its work is bounded by counts as well: SCIP's iteration cap and NLP cost
    budget.
    """
    from discopt._relax.primal_heuristics import complete_dependent_columns

    stop = math.inf if deadline is None else float(deadline)
    if time_budget is not None:
        stop = min(stop, time.perf_counter() + max(1e-3, float(time_budget)))
    cands = list(
        mpec(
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
        k = cand.shape[0]
        full[:k] = cand
        pt = complete_dependent_columns(lift_ev, full, np.arange(full.shape[0]) >= k)
        if pt is not None:
            lifted.append(pt)
    return lifted
