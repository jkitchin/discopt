"""
NLP solver wrapper using pounce (pure-Rust Ipopt port).

Mirrors :mod:`discopt.solvers.nlp_ipopt` exactly. ``pounce.Problem`` is
shape-compatible with ``cyipopt.Problem`` (same constructor signature,
same ``add_option`` method, same ``(x, info)`` return from ``solve``,
same Ipopt status codes), so the callback adapter and bound inference
from the cyipopt backend are reused unchanged.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import math
import os
import time
from typing import TYPE_CHECKING, Any, Iterator, Optional, Sequence, cast

import numpy as np

from discopt import _timing
from discopt._one_thread import factor_options
from discopt._relax._numeric import row_bound_excess
from discopt.modeling.core import Model
from discopt.solver_tuning import subsolve_wall_options
from discopt.solvers import (
    NLPResult,
    PounceOptionError,
    SolveStatus,
    _factor_budget,
    pending_option_refusal,
    record_option_refusal,
)
from discopt.solvers import _nlp_stall_stop as _stall
from discopt.solvers._dense_rows import tree_options
from discopt.solvers._nlp_feasible_stop import OPTION as _FEASIBLE_STOP_OPTION
from discopt.solvers._nlp_feasible_stop import FeasibleStopCallbacks
from discopt.solvers._nlp_hard_stop import (
    USER_REQUESTED_STOP,
    HardStopCallbacks,
    armed_deadline,
    expired_result,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    # #75: importing this at module scope pulls jax on every solve, because
    # ``nlp_backend`` imports this module to probe for POUNCE. It is only ever
    # used as an annotation here (this module has ``from __future__ import
    # annotations``), so it costs nothing at runtime.
    from discopt._relax.nlp_evaluator import NLPEvaluator
from discopt.solvers.nlp_ipopt import (
    _IPOPT_STATUS_MAP,
    _infer_constraint_bounds,
    _IpoptCallbacks,
)

try:
    import pounce as _pounce  # noqa: F401

    POUNCE_AVAILABLE = True
except ImportError:
    POUNCE_AVAILABLE = False

_logger = logging.getLogger(__name__)

#: Option keys this process has already warned about (see the ``add_option``
#: loop in :func:`solve_nlp`). Module-level so the warning is once per key per
#: process rather than once per solve.
_WARNED_REJECTED_OPTIONS: set[str] = set()


def _run_solve(
    problem, x0: np.ndarray, warm_start: Optional[object], solve_report: bool = False
) -> tuple[np.ndarray, dict, Optional[dict]]:
    """Call ``pounce.Problem.solve``, with or without a warm start.

    ``x0`` still wins over ``warm_start.x`` inside pounce, and the caller has
    already clipped it into the box this NLP is solved on, so both are passed:
    the point from the box in force now, the multipliers and barrier parameter
    from the previous solve.

    Returns ``(x, info, report)``; ``report`` is POUNCE's structured solve report
    when ``solve_report`` is set (#1534), else ``None``.
    """
    kwargs = {"warm_start": warm_start} if warm_start is not None else {}
    with _timing.charge("pounce"):
        if solve_report:
            from discopt.solvers._pounce_report import solve_with_report

            return solve_with_report(problem, x0.astype(np.float64), **kwargs)
        x, info = problem.solve(x0.astype(np.float64), **kwargs)
        return x, info, None


def _kkt_from_info(info: dict) -> Optional[dict[str, float]]:
    """Terminal KKT residuals from POUNCE's ``info``, or ``None`` if absent.

    The four names #1247 specifies map to POUNCE's ``final_*`` entries, which are
    measured on the solver's internally **scaled** problem — that is what its own
    convergence test runs on, and what ``kkt_error`` means there. The
    ``*_unscaled`` entries beside them are the same residuals in the model's own
    units, which is what a certificate stated in problem units (a CALPHAD
    tangent-plane bound, say) must be built from. Both are reported rather than
    one silently standing in for the other; ``barrier_parameter`` is POUNCE's
    terminal ``mu``, which is what a subsequent warm start seeds ``mu_init``
    with.

    Missing entries are omitted rather than filled with a sentinel, so a consumer
    reading a key it did not get sees ``KeyError``/``None`` instead of a number
    the solver never reported.
    """
    mapping = {
        "primal_infeasibility": "final_constr_viol",
        "dual_infeasibility": "final_dual_inf",
        "complementarity": "final_compl",
        "kkt_error": "final_kkt_error",
        "primal_infeasibility_unscaled": "final_unscaled_constr_viol",
        "dual_infeasibility_unscaled": "final_unscaled_dual_inf",
        "complementarity_unscaled": "final_unscaled_compl",
        "kkt_error_unscaled": "final_unscaled_kkt_error",
        "barrier_parameter": "mu",
    }
    out: dict[str, float] = {}
    for name, key in mapping.items():
        val = info.get(key)
        if val is None:
            continue
        try:
            out[name] = float(val)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            continue
    return out or None


def _linear_solver_from_info(info: dict) -> Optional[dict]:
    """What the backend reports about its linear solver, or ``None`` (#1370).

    POUNCE reports the block-structured factorization under ``linear_solver``
    (``blocks``, ``n_blocks``, ``border_dim``) once pounce#955 ships; 0.12.0, the
    current pin, reports no such key at all. Absent is carried as ``None`` rather
    than as an empty dict that a caller could read as "the block path ran and
    found nothing" — the same rule ``_kkt_from_info`` follows for a residual the
    solver never reported.
    """
    raw = info.get("linear_solver")
    if raw is None:
        return None
    if isinstance(raw, dict):
        return dict(raw)
    return {"report": raw}


#: Ipopt/POUNCE ``Invalid_Option``: an option VALUE (or a name/value pairing)
#: the solver refused at solve time. pounce-solver 0.12.0 returns it in
#: ``info["status"]`` with ``status_msg="Invalid_Option"`` and writes the reason
#: only to the process's stderr (fd 2) -- ``info`` carries no message text.
_INVALID_OPTION = -12


class _ProbeProblem:
    """``min (x - 1)^2`` on ``[-1, 3]``: the smallest problem an option can refuse."""

    def objective(self, x):
        return float((x[0] - 1.0) ** 2)

    def gradient(self, x):
        return np.array([2.0 * (x[0] - 1.0)])

    def constraints(self, x):
        return np.zeros(0)

    def jacobian(self, x):
        return np.zeros(0)

    def jacobianstructure(self):
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))

    def hessianstructure(self):
        return (np.array([0], dtype=np.int64), np.array([0], dtype=np.int64))

    def hessian(self, x, lagrange, obj_factor):
        return np.array([2.0 * obj_factor])


def _probe_one_option(key: str, value: object) -> tuple[bool, str]:
    """Solve :class:`_ProbeProblem` under ``{key: value}`` alone.

    Returns ``(refused, text)``: whether POUNCE refused it as ``Invalid_Option``
    (or ``OPTION_INVALID``), and what it wrote to stdout/stderr while doing so --
    the only place pounce 0.12.0 puts the reason. Any other exception propagates.
    """
    import os
    import sys
    import tempfile

    import pounce

    problem = pounce.Problem(
        n=1,
        m=0,
        problem_obj=_ProbeProblem(),
        lb=[-1.0],
        ub=[3.0],
        cl=[],
        cu=[],
    )
    if isinstance(value, (np.floating, float)):
        value = float(value)
    elif isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        value = int(value)
    with tempfile.TemporaryFile(mode="w+b") as sink:
        # #1590 review N4: flush Python's buffers first, so nothing already
        # written lands in the sink instead of on the caller's terminal.
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [os.dup(1), os.dup(2)]
        refused = False
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                problem.add_option(key, value)
                _x, info = problem.solve(np.array([0.0]))
                refused = int(info.get("status", 0)) == _INVALID_OPTION
            except (TypeError, ValueError, RuntimeError) as exc:
                text = str(exc)
                if "OPTION_INVALID" not in text and "Unknown option" not in text:
                    raise
                refused = True
        finally:
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])
        sink.seek(0)
        captured = sink.read().decode("utf-8", errors="replace")
    return refused, captured.strip()


def _invalid_option_error(opts: dict) -> PounceOptionError:
    """The ``ValueError`` for a solve POUNCE stopped with ``Invalid_Option`` (#1585).

    Before #1585 the code fell through the status map to ``status="error"`` with
    no reason, and the caller saw a downstream note ("objective differs by nan")
    instead of the refused option. discopt's own option validation raises; a
    refusal by the solver is the same event and now raises the same way.

    pounce 0.12.0 does not say *which* option it refused (``info`` has only the
    status code; the reason goes to fd 2), so each key is re-tried alone on a
    one-variable problem and the ones that reproduce the refusal are named, with
    the text POUNCE printed for them.
    """
    offenders: list[str] = []
    texts: list[str] = []
    for key, value in opts.items():
        refused, text = _probe_one_option(key, value)
        if refused:
            offenders.append(key)
            if text:
                texts.append(f"{key}: {text}")
    if offenders:
        detail = f"the offending option(s): {offenders}"
        if texts:
            detail += ". POUNCE says: " + " | ".join(texts)
    else:
        detail = (
            "no single option reproduces the refusal on its own, so it is a "
            f"combination of {sorted(opts)}; POUNCE printed its reason to stderr"
        )
    return PounceOptionError(
        f"POUNCE rejected a solver option (Invalid_Option, status {_INVALID_OPTION}): "
        f"{detail}. Options reaching the NLP backend on this solve: {sorted(opts)}. "
        "Fix or drop the offending key (Model.solve(pounce_options={...}))."
    )


#: Ipopt's ``Not_Enough_Degrees_Of_Freedom``: fewer free columns than equality
#: rows once the fixed columns are removed, refused before iteration 0.
_NOT_ENOUGH_DEGREES_OF_FREEDOM = -10

#: Largest violation (absolute, in the row's own units) at which a row whose
#: columns are all fixed is accepted as satisfied and dropped by the retry in
#: :func:`solve_nlp`. The NLP-BB exit gate's absolute tolerance; a row violated
#: by more is kept, and the refusal stands.
_CONSTANT_ROW_TOL = 1e-6


#: Half-width of the slab :func:`_slab_row_bounds` puts around an equality row,
#: relative to ``max(1, |rhs|)``. Under the ``1e-6`` the feasibility checks allow.
_DOF_SLAB_TOL = 5e-7


_DOF_SLAB_SCOPE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "discopt_dof_slab_scope", default=False
)
_DOF_SLAB_MAX_ITER: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "discopt_dof_slab_max_iter", default=None
)


@contextlib.contextmanager
def dof_slab_scope(enabled: bool = True, max_iter: Optional[int] = None) -> Iterator[None]:
    """Let the NLPs solved inside retry a degrees-of-freedom refusal with slabs (#2894).

    Opt-in per caller because the slab problem is stiff. On the 14 MINLPLib pooling
    models it applies to, a solve that starts from a feasible point (undercover's
    polish) can pay; from elsewhere it mostly ran to its cap and found nothing, and
    with every NLP opted in ``pooling_adhya4stp`` went from 2.8 s to 16.5 s.

    ``max_iter`` replaces the iteration limit of the slab re-solve only. A limit set
    for the caller's ordinary NLPs is too short for it (``undercover``'s
    ``_SLAB_NLP_MAX_ITER``); ``max_wall_time`` still applies.
    """
    token = _DOF_SLAB_SCOPE.set(enabled)
    token_iter = _DOF_SLAB_MAX_ITER.set(max_iter)
    try:
        yield
    finally:
        _DOF_SLAB_MAX_ITER.reset(token_iter)
        _DOF_SLAB_SCOPE.reset(token)


def _dof_slab_enabled() -> bool:
    """Inside :func:`dof_slab_scope`, unless ``DISCOPT_NLP_DOF_SLAB=0`` (default ON)."""
    if not _DOF_SLAB_SCOPE.get():
        return False
    return os.environ.get("DISCOPT_NLP_DOF_SLAB", "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
        "",
    )


def _slab_row_bounds(cl, cu) -> tuple[np.ndarray, np.ndarray]:
    """Row bounds with every equality ``g = t`` widened to ``|g - t| <= delta`` (#2894).

    Ipopt refuses an NLP with more equality rows than free columns before iteration
    0, although redundant equalities are consistent: a pooling ``stp`` formulation
    states 1040 of rank 816 on 832 columns, and every local NLP on it failed. Ranged
    rows get slacks, so they are not counted.

    The slab problem is a relaxation: its feasible set contains the original one, so
    an infeasibility verdict carries over, a convex node's optimal value is still a
    lower bound, and its point meets each equality to ``delta``. Dropping dependent
    rows instead was measured and is worse: a row dependent at one point need not be
    implied at the solution (``pooling_adhya4stp`` ended 11 off a dropped row).
    """
    cl = np.asarray(cl, dtype=np.float64)
    cu = np.asarray(cu, dtype=np.float64)
    eq = np.isfinite(cl) & (cl == cu)
    delta = np.where(eq, _DOF_SLAB_TOL * np.maximum(1.0, np.abs(np.where(eq, cl, 0.0))), 0.0)
    return cl - delta, cu + delta


class _RowSubsetCallbacks:
    """POUNCE callbacks restricted to the rows ``keep`` of ``base`` (#1917).

    The rows left out depend only on fixed columns: they are constants, with no
    gradient in any free column. The Lagrangian Hessian gives each of them a zero
    multiplier, which is what removing a constant row means.
    """

    def __init__(self, base, keep: np.ndarray, m: int) -> None:
        self._base = base
        self._keep = keep
        self._m = m
        rows, cols = base.jacobianstructure()
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        new_index = np.full(m, -1, dtype=np.int64)
        new_index[keep] = np.arange(keep.size, dtype=np.int64)
        self._jac_mask = new_index[rows] >= 0
        self._jac_structure = (new_index[rows[self._jac_mask]], cols[self._jac_mask])

    def objective(self, x):
        return self._base.objective(x)

    def gradient(self, x):
        return self._base.gradient(x)

    def constraints(self, x):
        return np.asarray(self._base.constraints(x), dtype=np.float64)[self._keep]

    def jacobianstructure(self):
        return self._jac_structure

    def jacobian(self, x):
        return np.asarray(self._base.jacobian(x), dtype=np.float64)[self._jac_mask]

    def hessianstructure(self):
        return self._base.hessianstructure()

    def hessian(self, x, lagrange, obj_factor):
        full = np.zeros(self._m, dtype=np.float64)
        full[self._keep] = lagrange
        return self._base.hessian(x, full, obj_factor)


def _constant_row_retry(callbacks, lb, ub, cl, cu, x0):
    """``(keep, callbacks)`` for a re-solve after ``Not_Enough_Degrees_Of_Freedom``.

    A row whose structural columns are all fixed (``lb == ub``) is a constant, but
    Ipopt counts it against the free columns all the same. A model whose fixings
    leave more such rows than free columns is refused before iteration 0. Measured
    on a GDPlib ``small_batch`` configuration subproblem (``gdp_method="enumerate"``,
    #1917), which fixes indicators and disjunct-local parameters by equality rows:
    42 equality rows, 37 columns, 30 of them fixed. All 12 feasible configurations
    came back ERROR, so enumerate returned ``unknown``.

    Each such row holds or fails at the fixed point alone. If every one holds
    within :data:`_CONSTANT_ROW_TOL`, what is left is the same NLP, and it is
    re-solved without them. If any fails, ``keep`` is ``None``: the refusal stands,
    since this path never declares anything infeasible. ``None`` alone means there is
    no such row, and the equality slab (:func:`_slab_row_bounds`) may still apply.
    """
    m = int(np.asarray(cl).size)
    if m == 0:
        return None
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    fixed = lb == ub
    if not fixed.any():
        return None
    rows, cols = callbacks.jacobianstructure()
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    touches_free = np.zeros(m, dtype=bool)
    touches_free[rows[~fixed[cols]]] = True
    constant = ~touches_free
    if not constant.any():
        return None
    point = np.where(fixed, lb, np.clip(np.asarray(x0, dtype=np.float64), lb, ub))
    g = np.asarray(callbacks.constraints(point), dtype=np.float64)[constant]
    lo = np.asarray(cl, dtype=np.float64)[constant]
    hi = np.asarray(cu, dtype=np.float64)[constant]
    if not np.all(np.isfinite(g)) or np.any(row_bound_excess(g, lo, hi) > _CONSTANT_ROW_TOL):
        return None, callbacks
    keep = np.flatnonzero(touches_free)
    return keep, _RowSubsetCallbacks(callbacks, keep, m)


def _wall_budget(opts: dict, hard_stop: Optional[float]) -> Optional[float]:
    """The seconds this solve may run: its ``max_wall_time``, cut by an armed hard stop."""
    budget: Optional[float] = None
    cap = opts.get("max_wall_time")
    if cap is not None and math.isfinite(float(cap)) and float(cap) > 0.0:
        budget = float(cap)
    if hard_stop is not None:
        left = hard_stop - time.perf_counter()
        budget = left if budget is None else min(budget, left)
    return budget


def _decline_unaffordable(
    callbacks, lb, ub, cl, cu, x0: np.ndarray, opts: dict, hard_stop: Optional[float]
) -> Optional[NLPResult]:
    """``TIME_LIMIT`` without solving when one factorization cannot fit (#2476).

    ``None`` means go ahead: no budget, the dense bound fits it, or FERAL's
    estimate does. When the estimate ran and the solve goes ahead, the time it
    took is taken off ``opts["max_wall_time"]`` (``opts`` is ``solve_nlp``'s own
    copy), so the analysis and the solve together stay inside the caller's cap.
    """
    t0 = time.perf_counter()
    budget = _wall_budget(opts, hard_stop)
    if budget is None:
        return None
    pred = _factor_budget.predict(callbacks, lb, ub, cl, cu, budget)
    if pred is None:
        return None
    # The analysis spent wall time. An armed hard stop counts it by itself; the
    # ``max_wall_time`` POUNCE will be given is cut by it here.
    spent = time.perf_counter() - t0
    cap = opts.get("max_wall_time")
    cap_left: Optional[float] = None
    if cap is not None and math.isfinite(float(cap)) and float(cap) > 0.0:
        cap_left = float(cap) - spent
    budget = cap_left
    if hard_stop is not None:
        left = hard_stop - time.perf_counter()
        budget = left if budget is None else min(budget, left)
    if budget is None:  # unreachable: ``_wall_budget`` found one above from these two
        return None
    if budget > 0.0 and pred["seconds"] <= budget:
        if cap_left is not None:
            opts["max_wall_time"] = cap_left
        return None
    _factor_budget.STATS["declined"] += 1
    _logger.info(
        "pounce: NLP not started, its first KKT factorization cannot fit the %.3g s "
        "budget: KKT order %d, %d nonzeros, FERAL predicts %.3g flops = %.3g s at "
        "%.3g flops/s (#2476) [nlp-factor-budget]",
        budget,
        pred["dim"],
        pred["nnz"],
        pred["factor_flops"],
        pred["seconds"],
        pred["rate"],
    )
    # NaN, deliberately, where POUNCE's own iteration-0 ``TIME_LIMIT`` reports ``f``
    # at its (bound-pushed) start: nothing was evaluated here, and a ``TIME_LIMIT``
    # objective is no verified value. #2143's ``expired_result`` does the same.
    return NLPResult(
        status=SolveStatus.TIME_LIMIT,
        x=np.asarray(x0, dtype=np.float64).copy(),
        objective=float("nan"),
        iterations=0,
        wall_time=time.perf_counter() - t0,
        raw_status=None,
    )


def solve_nlp(
    evaluator: NLPEvaluator,
    x0: np.ndarray,
    constraint_bounds: Optional[list[tuple[float, float]]] = None,
    options: Optional[dict] = None,
    kkt_schur_block: Optional[Sequence[int]] = None,
    ordering: Optional[Sequence[int]] = None,
    block_structure: Optional[tuple[Sequence[int], Sequence[int]]] = None,
    warm_start: Optional[object] = None,
    solve_report: bool = False,
    problem_scaling: Optional[tuple[float, Optional[np.ndarray]]] = None,
) -> NLPResult:
    """Solve an NLP using pounce with the NLPEvaluator callbacks.

    Same signature and semantics as :func:`discopt.solvers.nlp_ipopt.solve_nlp`,
    plus two optional structure-aware passthroughs to the underlying
    ``pounce.Problem`` (see pounce#180).

    Args:
        kkt_schur_block: Optional sequence of **KKT-space indices** (``0..dim``,
            block order ``x, slack, eq-dual, ineq-dual``) identifying a
            block-triangular / Schur partition of the KKT system. Handed to
            ``pounce.Problem.set_kkt_schur_block`` before solving; pounce falls
            back to the full-space path transparently when the partition is
            unsuitable, so the solution is unchanged and only factorization time
            differs (Parker, Garcia & Bent, arXiv:2602.17968). Honored only on
            the default FERAL + exact-Hessian path.

        ordering: Optional sequence of KKT-space indices giving a custom
            factorization ordering, handed to ``pounce.Problem.set_ordering``.
            Correctness-safe for the same reason as ``kkt_schur_block``.

        block_structure: Optional ``(var_blocks, con_blocks)`` in
            **NLP index space** — one block id per column and one per row,
            negative for the shared border — handed to
            ``pounce.Problem.set_block_structure``,
            which maps the declaration onto the KKT layout itself (which columns
            survived fixing, how rows split into equalities and inequalities) and
            factorizes the blocks in parallel over a shared border (#1370,
            pounce#955). Unlike ``kkt_schur_block``, which takes KKT-space
            indices a modelling layer cannot reliably produce, this is the space
            the model knows; build it with
            :func:`discopt.block_structure.resolve_block_structure` rather than by
            hand, so the labels are checked against the emitted problem's own
            sparsity. Correctness-safe in the same sense as the two above: the
            factorization changes, the solution does not.

        warm_start: Optional ``pounce.WarmStart`` carrying a previous solve's
            primal point, constraint and bound multipliers, and barrier
            parameter (#1247). Handed to ``pounce.Problem.solve``, which derives
            the warm-start options (``warm_start_init_point``, ``mu_init``, the
            bound pushes) from it. Convergence-affecting only: where the solver
            starts cannot change what it certifies at termination — though on a
            *nonconvex* NLP it can change which local stationary point is
            reached.

        solve_report: When ``True``, attach POUNCE's structured
            ``pounce.solve-report/v1`` document (iteration trajectory,
            restoration statistics, timing) as ``NLPResult.solve_report``
            (#1534). Off by default: the single-NLP route asks for it, the
            thousands of node solves inside a branch-and-bound do not.

        problem_scaling: Optional ``(obj_scaling, x_scaling)`` handed to
            ``pounce.Problem.set_problem_scaling`` with
            ``nlp_scaling_method="user-scaling"`` (#1620 B-04). ``x_scaling`` is
            one positive factor per column (``None`` for none); POUNCE reports
            the point, objective and multipliers back in the caller's units.
            Passing it with a different ``nlp_scaling_method`` raises.
    """
    # #2584: once POUNCE has refused an option on this solve, the solve refuses
    # (``option_refusal_scope``). Every later NLP re-raises at once rather than
    # solving -- or re-probing each option -- on a solve that is already lost.
    _prior = pending_option_refusal()
    if _prior is not None:
        raise _prior
    if not POUNCE_AVAILABLE:
        raise ImportError(
            "pounce is required for this backend. Install it with:\n"
            "  pip install -e /path/to/pounce/python\n"
            "Or pick a different NLP backend (e.g. 'cyipopt')."
        )

    import pounce

    opts = dict(options) if options else {}
    opts.setdefault("print_level", 0)
    # #2491: a discopt key, not a POUNCE option (``_nlp_feasible_stop``).
    feasible_stop = opts.pop(_FEASIBLE_STOP_OPTION, None)
    # #2120: under ``deterministic`` a per-solve ``max_wall_time`` is a role-2 cap
    # (POUNCE times it in Rust, beyond any Python-side guard); swap it for the
    # role-1 remainder. A no-op otherwise.
    subsolve_wall_options(opts)
    # NEITHER of the two shared POUNCE requests is seeded here, and both omissions
    # are measured rather than assumed (#945):
    #
    # `bound_relax_factor = 0` is requested by the call sites whose returned POINT
    # is the product (`solver._solve_continuous`, `oa._solve_nlp_attempt`,
    # `gdpopt_loa._solve_nlp_subproblem`) — see `solvers.pounce_incumbent_options`.
    # Backend-wide it also reaches Benders and GBD recourse, whose product is the
    # MULTIPLIERS, and a degenerate feasible set has no finite multiplier without
    # Ipopt's relaxation (#940: two correctness-lane tests, 1.6s -> 79s; #946).
    #
    # `constr_viol_tol = 1e-8` is a backend-wide default for the matrix-form
    # backends but is deliberately NOT routed here. Measured on nvs05 at a 20 s
    # budget, 4 arms interleaved, 3 reps, ZERO within-arm spread
    # (scratchpad/issue945/nvs05_attribution.py):
    #
    #     print_level only           objective  8.731956987   bound 3.542469244
    #     + constr_viol_tol=1e-8     objective 12.589492574   bound 3.513753544
    #     + incumbent options only    objective  8.731956987   bound 3.542469244
    #
    # so it costs a 31%-worse incumbent AND a looser bound, entirely on its own.
    # The incumbent it displaces is genuinely feasible — worst row violation
    # 1.8e-12, box 0, integrality 0 (nvs05_feasibility.py) — so this is a real
    # solution lost, not a false one rejected, which is what I had assumed and had
    # to retract. Against that: it fixes nothing here. The out-of-box defect #945 is
    # about is `bound_relax_factor`'s, and the arm above shows constr_viol_tol alone
    # does not touch it (mindtpy_cq stays at 2.9999000025 either way). Sound but not
    # helpful stays out (CLAUDE.md §5). Route it here only with a measurement
    # showing a benefit that outweighs nvs05.

    n = evaluator.n_variables
    m = evaluator.n_constraints
    lb, ub = evaluator.variable_bounds
    # Snap tiny floating-point bound inversions (lb just above ub) so POUNCE's
    # IPM does not reject the problem as Invalid_Problem_Definition. These arise
    # from relaxation / bound-tightening rounding (e.g. an AMP integer-fixed
    # subproblem whose continuous bounds were tightened to lb=ub+1e-11); the
    # mirror of the same guard on the LP path (lp_pounce._snap_inverted_bounds).
    from discopt.solvers.lp_pounce import _snap_inverted_bounds

    lb, ub = _snap_inverted_bounds(
        np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)
    )

    if constraint_bounds is not None:
        cl = np.array([b[0] for b in constraint_bounds], dtype=np.float64)
        cu = np.array([b[1] for b in constraint_bounds], dtype=np.float64)
    elif m > 0:
        cl, cu = _infer_constraint_bounds(evaluator)
    else:
        cl = np.empty(0, dtype=np.float64)
        cu = np.empty(0, dtype=np.float64)

    callbacks: Any = _IpoptCallbacks(evaluator)
    # A primal heuristic or a nonconvex node armed the stall stop (``_nlp_stall_stop``).
    if m > 0 and _stall.armed():
        callbacks = _stall.StallStopCallbacks(callbacks, cl, cu)
    # #2143: a primal heuristic armed the solve's deadline as a hard stop
    # (``_nlp_hard_stop``). Past it, start nothing; before it, end the solve from
    # the per-iteration hook once it passes. Unarmed: unchanged.
    hard_stop = armed_deadline()
    if hard_stop is not None:
        if time.perf_counter() >= hard_stop:
            return expired_result(x0)
        callbacks = HardStopCallbacks(callbacks, hard_stop)
    # #2491: the heuristics-first phase's completion NLPs stop at their first
    # row-feasible iterate (``_nlp_feasible_stop``); the caller verifies it.
    stop_cb: Optional[FeasibleStopCallbacks] = None
    if feasible_stop is not None:
        tol, after_s = feasible_stop
        callbacks = stop_cb = FeasibleStopCallbacks(callbacks, cl, cu, lb, ub, tol, after_s)

    # #2476: POUNCE cannot stop inside a factorization, and checks its wall cap only
    # between them, so a solve whose FIRST factorization alone outlasts the budget
    # overruns by that whole factorization (telecomsp_metro: 9.9 s under a 1 s cap).
    # Predict it from the KKT pattern and return the outcome POUNCE would reach --
    # ``TIME_LIMIT`` with no step taken -- without starting. See ``_factor_budget``.
    # Skipped when a structure passthrough changes how POUNCE factors.
    if (
        kkt_schur_block is None
        and ordering is None
        and block_structure is None
        and _factor_budget.enabled()
    ):
        declined = _decline_unaffordable(callbacks, lb, ub, cl, cu, x0, opts, hard_stop)
        if declined is not None:
            return declined
    opts.update(tree_options(n, m, lambda: callbacks.jacobianstructure()[1], opts))
    opts.update(factor_options(n, m, opts))

    def _solve_with(obj_, m_, cl_, cu_, schur_, ordering_, blocks_, ws_):
        # One POUNCE solve of ``obj_`` (``m_`` rows). Factored out so the
        # degrees-of-freedom retry below reuses the option, scaling and
        # passthrough handling unchanged (#1917).
        problem = pounce.Problem(
            n=n,
            m=m_,
            problem_obj=obj_,
            lb=lb,
            ub=ub,
            cl=cl_,
            cu=cu_,
        )

        for key, value in opts.items():
            try:
                if isinstance(value, (np.floating, float)):
                    problem.add_option(key, float(value))
                elif isinstance(value, (np.integer, int)):
                    problem.add_option(key, int(value))
                else:
                    problem.add_option(key, value)
            except (TypeError, ValueError, RuntimeError) as exc:
                # #1247: a rejected option used to vanish at DEBUG, so a misspelled
                # or unsupported key silently did nothing — the caller believed it
                # was solving under an option the solver never saw. Warn, once per
                # key per process so a backend-wide default that this pounce build
                # does not know cannot turn into per-solve spam.
                if key not in _WARNED_REJECTED_OPTIONS:
                    _WARNED_REJECTED_OPTIONS.add(key)
                    _logger.warning(
                        "pounce rejected the option %r (value %r): %s: %s. It is NOT in effect "
                        "for this solve [pounce-option-rejected].",
                        key,
                        value,
                        type(exc).__name__,
                        exc,
                    )

        # #1620 B-04: user scaling, ``(obj_scaling, x_scaling)`` in this NLP's own
        # units (``x_scaling`` one positive factor per column, or ``None``). POUNCE
        # applies it only under ``nlp_scaling_method="user-scaling"``; a different
        # method passed alongside it would leave the factors silently unused, so that
        # combination is refused.
        if problem_scaling is not None:
            obj_s, x_s = problem_scaling
            method = opts.get("nlp_scaling_method", "user-scaling")
            if method != "user-scaling":
                raise ValueError(
                    f"user problem scaling was passed together with nlp_scaling_method="
                    f"{method!r}; POUNCE applies the factors only under "
                    "nlp_scaling_method='user-scaling'. Drop one of the two."
                )
            if x_s is not None and np.shape(x_s) != (n,):
                raise ValueError(
                    f"variable scaling has shape {np.shape(x_s)}, but this NLP has {n} columns"
                )
            problem.add_option("nlp_scaling_method", "user-scaling")
            problem.set_problem_scaling(
                float(obj_s),
                None if x_s is None else np.asarray(x_s, dtype=np.float64),
                None,
            )

        # Structure-aware KKT passthroughs (pounce#180). Both are correctness-safe:
        # pounce transparently falls back to the full-space path when the partition
        # or ordering is unsuitable, so only factorization time changes. Guarded so
        # an older pounce without these methods degrades gracefully to the
        # full-space solve rather than raising.
        if schur_ is not None:
            block = [int(i) for i in schur_]
            if hasattr(problem, "set_kkt_schur_block"):
                try:
                    problem.set_kkt_schur_block(block)
                except (TypeError, ValueError, RuntimeError):
                    _logger.debug("pounce rejected kkt_schur_block, using full space")
            else:
                _logger.debug("pounce has no set_kkt_schur_block; ignoring passthrough")
        if ordering_ is not None:
            order = [int(i) for i in ordering_]
            if hasattr(problem, "set_ordering"):
                try:
                    problem.set_ordering(order)
                except (TypeError, ValueError, RuntimeError):
                    _logger.debug("pounce rejected ordering, using default")
            else:
                _logger.debug("pounce has no set_ordering; ignoring passthrough")
        if blocks_ is not None:
            var_blocks, con_blocks = blocks_
            vb = [int(b) for b in var_blocks]
            cb = [int(b) for b in con_blocks]
            if len(vb) != n or len(cb) != m_:
                # Not pounce's fallback territory: a length mismatch means the labels
                # were built against a different problem than the one being solved,
                # and a partition that is merely in-range names the wrong columns.
                raise ValueError(
                    f"block_structure has {len(vb)} variable and {len(cb)} constraint labels, "
                    f"but this NLP has {n} columns and {m_} rows. Build the labels from the "
                    "evaluator that serves the solve (discopt.block_structure."
                    "resolve_block_structure)."
                )
            if hasattr(problem, "set_block_structure"):
                try:
                    problem.set_block_structure(vb, cb)
                except (TypeError, ValueError, RuntimeError):
                    _logger.debug("pounce rejected block_structure, using full space")
            else:
                # pounce-solver 0.12.0, the current pin, has no such method: the
                # block-structured KKT path is pounce#955 and unreleased. Degrade to
                # the full-space solve rather than raising (#394's pattern).
                _logger.debug("pounce has no set_block_structure; ignoring passthrough")

        # #1615 B-08: pounce derives ``mu_init`` from the warm start's captured barrier
        # parameter and that derived value overrides ``options["mu_init"]``, so an
        # explicit ``mu_init`` was silently discarded whenever a warm start was given.
        # ``WarmStart.mu_init`` is pounce's own explicit-override field; route the
        # caller's value through it. (Under pounce's default
        # ``warm_start_recentering="residual"`` it is a floor the solver may raise.)
        if ws_ is not None and "mu_init" in opts:
            import dataclasses

            ws_ = dataclasses.replace(cast(Any, ws_), mu_init=float(opts["mu_init"]))

        t0 = time.perf_counter()
        try:
            x, info, report = _run_solve(problem, x0, ws_, solve_report)
        except RuntimeError as exc:
            # #1247: pounce validates option NAMES at solve time, not at
            # ``add_option`` time, so a misspelled key reaches here as a raw Rust
            # ``OPTION_INVALID`` out of the middle of the solver. Name the option and
            # where it came from instead. The solve still fails — an option the
            # caller asked for that the solver will not honour is a refusal, not
            # something to drop and carry on with (CLAUDE.md §3).
            msg = str(exc)
            if "OPTION_INVALID" in msg or "Unknown option" in msg:
                raise record_option_refusal(
                    PounceOptionError(
                        f"POUNCE rejected a solver option: {msg.splitlines()[0]}. Options "
                        f"reaching the NLP backend on this solve: {sorted(opts)}. Fix or drop "
                        "the offending key (Model.solve(ipopt_options={...}))."
                    )
                ) from exc
            raise
        wall_time = time.perf_counter() - t0
        _factor_budget.record(_linear_solver_from_info(info))
        return x, info, report, wall_time

    x, info, report, wall_time = _solve_with(
        callbacks, m, cl, cu, kkt_schur_block, ordering, block_structure, warm_start
    )
    status_code = info.get("status", -100)
    if status_code == _NOT_ENOUGH_DEGREES_OF_FREEDOM:
        # Two re-solves, each only while the refusal stands: without the rows whose
        # columns are all fixed (#1917, the same NLP), then with every equality left
        # as a narrow slab (#2894).
        keep = np.arange(m)
        dof_retry = _constant_row_retry(callbacks, lb, ub, cl, cu, x0)
        attempts: list[tuple[np.ndarray, np.ndarray, Optional[int]]] = []
        refused = dof_retry is not None and dof_retry[0] is None
        if dof_retry is not None and dof_retry[0] is not None:
            keep, sub = dof_retry
            if hard_stop is not None:
                sub = HardStopCallbacks(sub, hard_stop)
            callbacks = sub
            attempts.append((cl[keep], cu[keep], None))
        if not refused and _dof_slab_enabled():
            attempts.append((*_slab_row_bounds(cl[keep], cu[keep]), _DOF_SLAB_MAX_ITER.get()))
        blocks_kept = None
        if block_structure is not None:
            blocks_kept = (block_structure[0], [block_structure[1][int(i)] for i in keep])
        for cl_try, cu_try, iter_try in attempts:
            if status_code != _NOT_ENOUGH_DEGREES_OF_FREEDOM:
                break
            if hard_stop is not None and time.perf_counter() >= hard_stop:
                return expired_result(x0)
            if iter_try is not None:
                opts = {**opts, "max_iter": iter_try}
            # The KKT-space hints and the warm start describe the original rows;
            # neither is valid for the changed ones, and both are optional.
            x, info, report, retry_wall = _solve_with(
                callbacks, int(keep.size), cl_try, cu_try, None, None, blocks_kept, None
            )
            wall_time += retry_wall
            status_code = info.get("status", -100)
        mult = info.get("mult_g", None)
        if mult is not None and keep.size < m and len(mult) == keep.size:
            full = np.zeros(m, dtype=np.float64)
            full[keep] = np.asarray(mult, dtype=np.float64)
            info = dict(info)
            info["mult_g"] = full

    if status_code == _INVALID_OPTION:
        # #1585: a refused option VALUE stops the solve before iteration 0. It is
        # the caller's error, not a solver outcome -- raise with the reason.
        raise record_option_refusal(_invalid_option_error(opts))
    status = _IPOPT_STATUS_MAP.get(status_code, SolveStatus.ERROR)
    if status_code == USER_REQUESTED_STOP and getattr(callbacks, "fired", False):
        status = SolveStatus.TIME_LIMIT
    stopped_feasible = False
    if (
        status_code == USER_REQUESTED_STOP
        and stop_cb is not None
        and stop_cb.x_feasible is not None
        and stop_cb is callbacks
    ):
        # The point the stop checked, not POUNCE's last iterate (the same point
        # unless a later trial was evaluated). Status stays the user stop's.
        x = stop_cb.x_feasible
        stopped_feasible = True

    # (The interim cyipopt-retry-on-UNBOUNDED guard was removed once pounce#258 fixed
    # the actual root cause. jit1's B&B nodes converged to the node optimum and then
    # returned Ipopt status 3 "Search_Direction_Becomes_Too_Small", which this file's
    # _IPOPT_STATUS_MAP mis-mapped to UNBOUNDED — the false verdict the guard papered
    # over. pounce#258 makes the strict certificate reachable under strong objective
    # scaling, and the code-3 mis-map is fixed in nlp_ipopt._IPOPT_STATUS_MAP. Verified
    # post-#258: jit1's 26 node solves all return OPTIMAL, jit1 solves to 173982.61 on
    # pure POUNCE with no retry.)

    multipliers = info.get("mult_g", None)
    if multipliers is not None and len(multipliers) == 0:
        multipliers = None
    mult_x_L = info.get("mult_x_L", None)
    if mult_x_L is not None and len(mult_x_L) == 0:
        mult_x_L = None
    mult_x_U = info.get("mult_x_U", None)
    if mult_x_U is not None and len(mult_x_U) == 0:
        mult_x_U = None

    return NLPResult(
        status=status,
        x=np.asarray(x),
        objective=float(info.get("obj_val", np.nan)),
        kkt=_kkt_from_info(info),
        linear_solver=_linear_solver_from_info(info),
        solve_report=report,
        multipliers=np.asarray(multipliers) if multipliers is not None else None,
        bound_multipliers_lower=np.asarray(mult_x_L) if mult_x_L is not None else None,
        bound_multipliers_upper=np.asarray(mult_x_U) if mult_x_U is not None else None,
        iterations=int(info.get("iter_count", 0)),
        wall_time=wall_time,
        raw_status=int(status_code),
        stopped_feasible=stopped_feasible,
    )


def solve_nlp_from_model(
    model: Model,
    x0: Optional[np.ndarray] = None,
    options: Optional[dict] = None,
    kkt_schur_block: Optional[Sequence[int]] = None,
    ordering: Optional[Sequence[int]] = None,
    block_structure: object = "auto",
) -> NLPResult:
    """Convenience: create an NLPEvaluator from a model and solve with POUNCE.

    Same signature and semantics as
    :func:`discopt.solvers.nlp_ipopt.solve_nlp_from_model`.

    ``kkt_schur_block`` and ``ordering`` are optional structure-aware
    passthroughs to :func:`solve_nlp` (see its docstring for the full contract
    and how to construct the KKT-space indices by hand). Both are
    correctness-safe: pounce falls back to the full-space path transparently, so
    the solution is unchanged and only factorization time differs. They require a
    pounce build exposing ``Problem.set_kkt_schur_block`` / ``set_ordering``
    (absent in pounce-solver 0.7.0, the current pin); until then they are silently
    no-ops.

    Args:
        model: A Model with objective and constraints set.
        x0: Initial point (n,). If None, uses midpoint of bounds clipped to [-100, 100].
        options: POUNCE/Ipopt options dict.
        kkt_schur_block: Optional Schur/block-triangular KKT partition (see above).
        ordering: Optional custom KKT-space factorization ordering (see above).
        block_structure: ``"auto"`` (the default) resolves the model's own
            declaration — :meth:`Model.set_block` /
            :meth:`Model.set_constraint_block` — against the evaluator that
            serves this solve, and passes the labels on; a model that declares
            nothing is solved exactly as before. An explicit
            ``(var_blocks, con_blocks)`` pair is validated against the same
            evaluator and then passed; ``None`` skips the feature entirely. An
            inconsistent declaration raises
            :class:`~discopt.block_structure.BlockStructureError` rather than
            being downgraded to a full-space solve: it means the model says
            something about itself that is not true.

    Returns:
        NLPResult with solution.
    """
    from discopt._block_eval import maybe_wrap_evaluator
    from discopt._tape_nlp_evaluator import make_evaluator

    evaluator = make_evaluator(model)
    # Block structure is resolved against the evaluator BEFORE the compressed
    # wrapper goes on, and the wrapper delegates both structures anyway, so the
    # two features see the same index space either way (#1370 A and B).
    labels: Optional[tuple[Sequence[int], Sequence[int]]] = None
    if isinstance(block_structure, str):
        if block_structure != "auto":
            raise ValueError(
                f"block_structure={block_structure!r}; pass 'auto', None, or an explicit "
                "(var_blocks, con_blocks) pair."
            )
        from discopt.block_structure import block_structure_for_model

        resolved = block_structure_for_model(model, evaluator)
        labels = resolved.as_pair() if resolved is not None else None
    elif block_structure is not None:
        from discopt.block_structure import validate_block_labels

        if not isinstance(block_structure, tuple) or len(block_structure) != 2:
            raise ValueError(
                f"block_structure must be a (var_blocks, con_blocks) pair, 'auto', or None; "
                f"got {type(block_structure).__name__}."
            )
        labels = validate_block_labels(
            (block_structure[0], block_structure[1]), evaluator
        ).as_pair()

    if x0 is None:
        lb, ub = evaluator.variable_bounds
        lb_clipped = np.clip(lb, -100.0, 100.0)
        ub_clipped = np.clip(ub, -100.0, 100.0)
        x0 = 0.5 * (lb_clipped + ub_clipped)

    evaluator = maybe_wrap_evaluator(model, evaluator)

    return solve_nlp(
        evaluator,
        x0,
        options=options,
        kkt_schur_block=kkt_schur_block,
        ordering=ordering,
        block_structure=labels,
    )
