"""Primal heuristics as standalone functions (#2441 step 0).

Each function takes a :class:`~discopt.Model` and returns a
:class:`HeuristicResult`, without running a branch-and-bound solve::

    from discopt import heuristics

    h = heuristics.fractional_diving(m, time_limit=10)
    if h.status == "found":          # h.verified is True whenever status is "found"
        r = m.solve(initial_solution=h.x)

Common signature::

    heuristic(model, *, start=None, incumbent=None, time_limit=None,
              deterministic=False, seed=0, **options) -> HeuristicResult

``start`` is the point the heuristic works from (for most of them, a relaxation
point). When it is omitted, the NLP relaxation (integrality dropped) is solved from
the box midpoint and its solution is used; if that solve fails, the clipped midpoint
is; a solve stopped on its time or iteration limit gives its last iterate instead
(#2492, ``DISCOPT_HEUR_START_ITERATE=0`` opts out). ``incumbent`` is a feasible point for
the improvement heuristics (RINS, local branching); they decline without one. Both
accept a flat array, a dict keyed by :class:`~discopt.modeling.core.Variable` or by
variable name, a :class:`HeuristicResult`, or a :class:`~discopt.SolveResult`, so
results compose: RINS from a diving point, a sub-NLP from a pump point. ``options``
pass through to the underlying implementation (``discopt._relax.primal_heuristics``
for the NLP heuristics, ``discopt._rust`` for the MILP ones).

Soundness: the underlying functions verify their own points, but nothing they
return is trusted here. A point is reported ``found`` only when
:func:`discopt.validation.feasibility.verify_point` accepts it on the model as the
caller declared it (bounds, integrality, every row, declared logic). A point that
fails is reported ``not_found`` with the verifier's reason, never ``found``. No
function here changes the model: bounds a heuristic tightens while it runs are
restored before it returns.

Inside :meth:`Model.solve` the heuristics a solve runs are switched with
``heuristics={key: False | True | "auto"}`` (keys: :data:`SOLVE_KEYS`) and
reported in ``result.solver_stats["heuristics"]``. Not every function here runs
inside a solve: ``linear_shift_repair``, ``nlp_diving``, ``mpec`` and
``objective_diving`` are standalone only, and their solve keys are retired
(:data:`discopt.solver_tuning.RETIRED_HEURISTIC_KEYS`; passing one raises).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, cast

import numpy as np

from discopt.solver_tuning import HEURISTIC_KEYS
from discopt.solvers import SolveStatus
from discopt.solvers._nlp_feasible_stop import completion_options

__all__ = [
    "HeuristicResult",
    "SOLVE_KEYS",
    "alns",
    "available",
    "crossover",
    "dins",
    "consensus_multistart",
    "continuous_multistart",
    "feasibility_jump",
    "feasibility_nlp",
    "feasibility_pump",
    "fractional_diving",
    "gins",
    "integer_local_search",
    "integer_neighborhood",
    "linear_rounding",
    "local_branching",
    "locks",
    "mpec",
    "nlp_diving",
    "nonconvex_pump",
    "objective_diving",
    "rens",
    "rins",
    "round_and_fix",
    "subnlp",
    "trivial_points",
    "early_primal",
]

#: The keys ``Model.solve(heuristics=...)`` accepts (``SolverTuning.heur_<key>``).
SOLVE_KEYS: tuple[str, ...] = HEURISTIC_KEYS

#: The statuses a :class:`HeuristicResult` can carry.
STATUSES = ("found", "not_found", "infeasible_proven", "time_limit", "declined")


@dataclass
class HeuristicResult:
    """What a standalone heuristic returned.

    Attributes
    ----------
    heuristic : str
        The function's name.
    status : str
        ``"found"`` (a verified point), ``"not_found"``, ``"infeasible_proven"``
        (only where the heuristic proves it; none of the current ones does),
        ``"time_limit"`` (stopped by ``time_limit`` with nothing verified), or
        ``"declined"`` (not applicable to this model or these inputs; ``reason``
        says why).
    x : dict or None
        The point keyed by :class:`~discopt.modeling.core.Variable`, each value an
        array of the variable's shape; pass it as ``Model.solve(initial_solution=)``.
        ``None`` unless ``status == "found"``.
    x_flat : numpy.ndarray or None
        The same point in the model's flat variable order.
    objective : float or None
        The point's objective in model units (a maximisation is not negated).
    verified : bool
        ``verify_point`` accepted ``x_flat`` on the declared model. Always ``True``
        when ``status == "found"`` and ``False`` otherwise.
    reason : str
        Why the status is not ``"found"`` (for a rejected point, the verifier's
        reason).
    stats : dict
        ``wall`` (seconds), ``start`` (where the start point came from), and
        heuristic-specific counters (NLP/MILP solves, effort, candidates, ...).
    """

    heuristic: str
    status: str
    x: Optional[dict] = None
    x_flat: Optional[np.ndarray] = None
    objective: Optional[float] = None
    verified: bool = False
    reason: str = ""
    stats: dict = field(default_factory=dict)

    @property
    def x_by_name(self) -> Optional[dict[str, np.ndarray]]:
        """``x`` keyed by variable name (the layout of ``SolveResult.x``)."""
        if self.x is None:
            return None
        return {v.name: val for v, val in self.x.items()}

    def __bool__(self) -> bool:
        return self.status == "found"


# --------------------------------------------------------------------------- utils
def _n_vars(model) -> int:
    return int(sum(v.size for v in model._variables))


def _box(model) -> tuple[np.ndarray, np.ndarray]:
    from discopt._relax.primal_heuristics import _get_variable_bounds

    lb, ub = _get_variable_bounds(model)
    return np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)


def _int_mask(model) -> np.ndarray:
    from discopt.validation.feasibility import model_integer_mask

    return np.asarray(model_integer_mask(model), dtype=bool)


def _to_flat(model, point: Any, what: str) -> np.ndarray:
    """``point`` (array, Variable/name dict, HeuristicResult, SolveResult) -> flat."""
    from discopt.modeling.core import SolveResult, _refuse_not_real

    from_solve = isinstance(point, SolveResult)  # may carry a solve's own columns
    if isinstance(point, HeuristicResult):
        if point.x_flat is None:
            raise ValueError(f"{what}: the HeuristicResult has no point (status {point.status})")
        point = point.x_flat
    elif isinstance(point, SolveResult):
        if not point.x:
            raise ValueError(f"{what}: the SolveResult has no point (status {point.status})")
        point = point.x
    n = _n_vars(model)
    if isinstance(point, dict):
        by_name = {(k if isinstance(k, str) else k.name): v for k, v in point.items()}
        unknown = sorted(set(by_name) - {v.name for v in model._variables})
        if unknown and not from_solve:
            raise ValueError(f"{what} names variables the model does not have: {unknown}")
        parts = []
        for v in model._variables:
            if v.name not in by_name:
                raise ValueError(f"{what} has no value for variable {v.name!r}")
            _refuse_not_real(by_name[v.name], f"{what}[{v.name!r}]")
            arr = np.asarray(by_name[v.name], dtype=np.float64).reshape(-1)
            if arr.size != v.size:
                raise ValueError(f"{what}[{v.name!r}] has {arr.size} values, expected {v.size}")
            parts.append(arr)
        flat = np.concatenate(parts) if parts else np.zeros(0)
    else:
        _refuse_not_real(point, what)
        flat = np.asarray(point, dtype=np.float64).reshape(-1)
    if flat.size != n:
        raise ValueError(f"{what} has {flat.size} entries, the model has {n} variable slots")
    return flat.copy()


def _count_option(where: str, options: dict, name: str, default: int) -> int:
    """Pop a count option (an integer >= 1), refusing anything else.

    ``int(...)`` alone truncated ``2.7``, accepted ``True`` and ``"5"``, and let zero
    and negative counts through as "one unit of work".
    """
    value = options.pop(name, default)
    ok = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not ok or value < 1:
        raise ValueError(f"{where}: {name} must be a positive integer, got {value!r}")
    return int(value)


def _real_option(where: str, options: dict, name: str, default: float) -> float:
    """Pop a real option that must be finite and nonnegative, refusing anything else.

    ``float(...)`` alone read ``True`` as 1 and ``"0.1"`` as 0.1, and a NaN or a
    negative value went on to compare as if no limit had been given.
    """
    value = options.pop(name, default)
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if not ok or not np.isfinite(value) or value < 0:
        raise ValueError(f"{where}: {name} must be a finite number >= 0, got {value!r}")
    return float(value)


def _known_options(where: str, options: dict, known: Any) -> dict:
    """Pop the ``known`` options that were given, refusing a NaN (it compares ``False``
    with everything, so a limit set to it was silently no limit)."""
    out = {k: options.pop(k) for k in known if k in options}
    for k, v in out.items():
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            raise ValueError(f"{where}: {k} must not be NaN")
    return out


def _to_dict(model, flat: np.ndarray) -> dict:
    out, off = {}, 0
    for v in model._variables:
        out[v] = flat[off : off + v.size].reshape(v.shape).copy()
        off += v.size
    return out


def _clipped_midpoint(model) -> np.ndarray:
    """The box midpoint where both bounds are finite, else 0 clipped into the box."""
    lb, ub = _box(model)
    both = np.isfinite(lb) & np.isfinite(ub)
    mid = np.where(both, 0.5 * (np.where(both, lb, 0.0) + np.where(both, ub, 0.0)), 0.0)
    return np.clip(mid, lb, ub)


def _deadline(time_limit: Optional[float]) -> Optional[float]:
    if time_limit is None:
        return None
    tl = float(time_limit)
    if not tl >= 0.0:
        raise ValueError(f"time_limit must be >= 0, got {time_limit!r}")
    return time.perf_counter() + tl


def _evaluator(model):
    from discopt._tape_nlp_evaluator import make_evaluator

    return make_evaluator(model)


def _backend(options: dict) -> Callable:
    from discopt._relax.primal_heuristics import _resolve_backend

    return _resolve_backend(options.pop("backend", None))


def _relaxation_start(model, evaluator, backend, deadline) -> tuple[np.ndarray, str]:
    """The NLP relaxation's solution from the box midpoint, else the midpoint.

    A midpoint where a row or the objective is undefined is first moved to a point
    where they are (``_finite_start``), and that point is the fallback too (#2491).
    Measured, phase alone at ``time_limit=30``, 3 runs per arm interleaved: elec200
    found by ``feasibility_nlp`` from this start in 3.7-3.8 s in 3 of 3, not found in
    18.4 s in 3 of 3 from the midpoint, where its relaxation NLP iterates without
    converging. Only retrying after a failure at the start did not recover it.
    """
    from discopt._relax.primal_heuristics import _finite_start, _is_nlp_feasible

    x0 = _finite_start(evaluator, _clipped_midpoint(model))
    opts: dict = {"print_level": 0}
    if deadline is not None:
        left = deadline - time.perf_counter()
        if left <= 0.0:
            return x0, "midpoint"
        opts["max_wall_time"] = max(left, 1e-3)
    res = backend(evaluator, x0, options=opts)
    if res is not None and _is_nlp_feasible(res) and np.all(np.isfinite(res.x)):
        return np.asarray(res.x, dtype=np.float64).copy(), "nlp_relaxation"
    if (
        _start_iterate_enabled()
        and res is not None
        and res.status in _ITERATE_STATUSES
        and res.x is not None
        and np.asarray(res.x).shape == x0.shape
        and np.all(np.isfinite(res.x))
    ):
        lb, ub = _box(model)
        return np.clip(np.asarray(res.x, dtype=np.float64), lb, ub), "nlp_relaxation_iterate"
    return x0, "midpoint"


def _start_iterate_enabled() -> bool:
    """``DISCOPT_HEUR_START_ITERATE`` (#2492), read at call time. Default ON; ``=0``
    opts out.

    When the NLP relaxation that :func:`_relaxation_start` solves stops on its time
    or iteration limit, start the heuristic from the interior-point iterate it
    stopped at (clipped into the box) instead of the clipped box midpoint. It is
    only a start: every heuristic verifies its point on the declared model.
    Entry experiment (the 22 #2492 instances whose relaxation did not finish within
    the heuristics-first phase's 2.25 s share at ``time_limit=30``, each heuristic
    at 3 s from the iterate vs from the midpoint): subnlp found 3 vs 0
    (chp_shorttermplan2b, deb8, gams02), linear_rounding 2 vs 0, undercover 1 vs 0,
    and nothing found from the midpoint was lost. Graduated on its section 5 panel
    (``docs/dev/flag-retirement-audit.md``)."""
    return os.environ.get("DISCOPT_HEUR_START_ITERATE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


#: Statuses whose iterate :func:`_relaxation_start` keeps under
#: ``DISCOPT_HEUR_START_ITERATE``: a solve stopped by its own limit, still moving.
#: Not ``ERROR`` (local infeasibility, a failed step: on transswitch0039r its
#: iterate was no better than the midpoint) and not ``INFEASIBLE``.
_ITERATE_STATUSES = (SolveStatus.TIME_LIMIT, SolveStatus.ITERATION_LIMIT)


def _finish(
    model,
    name: str,
    x: Optional[np.ndarray],
    t0: float,
    stats: dict,
    deadline: Optional[float],
    reason_if_none: str = "the heuristic returned no point",
) -> HeuristicResult:
    """Verify ``x`` on the declared model and build the result (the shared gate)."""
    from discopt.validation.feasibility import verify_point

    stats = {**stats, "wall": time.perf_counter() - t0}
    if x is None:
        timed_out = deadline is not None and time.perf_counter() >= deadline
        return HeuristicResult(
            name,
            "time_limit" if timed_out else "not_found",
            reason="time limit reached" if timed_out else reason_if_none,
            stats=stats,
        )
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    if flat.size != _n_vars(model):
        return HeuristicResult(
            name,
            "not_found",
            reason=f"returned point has {flat.size} entries, expected {_n_vars(model)}",
            stats=stats,
        )
    t_verify = time.perf_counter()
    vr = verify_point(model, flat, with_objective=True)
    stats["verify_wall"] = time.perf_counter() - t_verify
    if not vr.ok or vr.objective is None or not np.isfinite(vr.objective):
        return HeuristicResult(
            name,
            "not_found",
            reason=f"rejected by verify_point: {vr.reason or 'objective not finite'}",
            stats={**stats, "rejected_by_verify_point": 1},
        )
    from discopt.validation.feasibility import snap_integers

    flat = snap_integers(model, flat) + 0.0  # + 0.0 turns -0.0 into 0.0
    return HeuristicResult(
        name,
        "found",
        x=_to_dict(model, flat),
        x_flat=flat,
        objective=float(vr.objective),
        verified=True,
        stats=stats,
    )


class _StartSpentBudget(Exception):
    """Raised by :meth:`_Run.x0` when preparing the start used the whole
    ``time_limit`` (#2504); carries the ``time_limit`` result to return."""

    def __init__(self, result: "HeuristicResult") -> None:
        super().__init__(result.reason)
        self.result = result


class _Run:
    """Shared prologue of an NLP-based heuristic: clock, evaluator, backend, start."""

    def __init__(self, model, name, start, time_limit, deterministic, options, need_start=True):
        if deterministic:
            from discopt import solver_tuning

            self._tok = solver_tuning.set_current(
                solver_tuning.current().replace(deterministic=True)
            )
        else:
            self._tok = None
        self.model, self.name = model, name
        self.t0 = time.perf_counter()
        self.deadline = _deadline(time_limit)
        # The heuristics read the rows in ``_constraints``: without those of
        # ``add_linear_constraints`` they proposed points that the check refuses.
        model._materialize_builder_linear_rows()
        self.options = dict(options)
        self.evaluator = _evaluator(model)
        self.backend = _backend(self.options)
        self.stats: dict = {}
        self.start: Optional[np.ndarray] = None
        self._start_spent_budget = False
        if need_start:
            if start is not None:
                self.start = _to_flat(model, start, "start")
                self.stats["start"] = "given"
            else:
                self.start, self.stats["start"] = _relaxation_start(
                    model, self.evaluator, self.backend, self.deadline
                )
                # #2504: the start this prologue prepared used the whole time_limit.
                self._start_spent_budget = (
                    self.deadline is not None and time.perf_counter() >= self.deadline
                )

    def x0(self) -> np.ndarray:
        """The start point (only for heuristics built with ``need_start``).

        #2504: raises :class:`_StartSpentBudget` when preparing the start (the NLP
        relaxation :func:`_relaxation_start` solves) used the whole ``time_limit``.
        The heuristic then never starts, and :func:`_start_budget_guard` reports
        ``time_limit``. Before this, the heuristic began after its deadline and ran
        on: on watercontamination0303 at ``time_limit=10`` the relaxation returned
        at 10.4 s, and ``round_and_fix`` (whose round 0 is not deadline-gated) and
        ``integer_local_search`` each ran about 1 s more, to 11.4-11.5 s, and found
        nothing. A start the caller passes (every call the heuristics-first phase of
        ``Model.solve`` makes) is never refused here.
        """
        if self._start_spent_budget:
            self.close()
            raise _StartSpentBudget(
                HeuristicResult(
                    self.name,
                    "time_limit",
                    reason="time limit reached preparing the start point "
                    "(the NLP relaxation used the whole time_limit)",
                    stats={
                        **self.stats,
                        "start_spent_budget": 1,
                        "wall": time.perf_counter() - self.t0,
                    },
                )
            )
        if self.start is None:
            raise RuntimeError(f"{self.name}: no start point was prepared")
        return self.start

    def remaining(self) -> Optional[float]:
        if self.deadline is None:
            return None
        return max(0.0, float(self.deadline) - time.perf_counter())

    def finish(self, x, reason_if_none="the heuristic returned no point") -> HeuristicResult:
        try:
            return _finish(
                self.model, self.name, x, self.t0, self.stats, self.deadline, reason_if_none
            )
        finally:
            self.close()

    def unbuilt(self, reason: str) -> HeuristicResult:
        """The heuristic's relaxation was not built: ``time_limit`` when the deadline
        cut the build, else ``declined``. A cut build is a heuristic that ran out of
        time; reported as ``declined``, the heuristics-first phase's second pass, which
        reruns only heuristics that stopped on time, never gave it more (#2535:
        crudeoil_lee4_08's pump, whose build its first-pass cap aborted)."""
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            return self.timed_out(reason)
        return self.declined(reason)

    def timed_out(self, reason: str) -> HeuristicResult:
        """``time_limit``: a step of the heuristic stopped at its share of the deadline
        before the heuristic had anything (the second pass reruns it, #2535)."""
        self.close()
        return HeuristicResult(
            self.name,
            "time_limit",
            reason=f"time limit reached ({reason})",
            stats={**self.stats, "wall": time.perf_counter() - self.t0},
        )

    def declined(self, reason: str) -> HeuristicResult:
        self.close()
        return HeuristicResult(
            self.name,
            "declined",
            reason=reason,
            stats={**self.stats, "wall": time.perf_counter() - self.t0},
        )

    def close(self) -> None:
        if self._tok is not None:
            from discopt import solver_tuning

            solver_tuning.reset_current(self._tok)
            self._tok = None


def _point(out) -> Optional[np.ndarray]:
    """``(x, obj)`` or ``x`` or ``None`` -> ``x`` or ``None``."""
    if out is None:
        return None
    if isinstance(out, tuple):
        return np.asarray(out[0], dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


# ------------------------------------------------------------------ NLP heuristics
def subnlp(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Round the integers of ``start``, fix them, and solve the remaining NLP.

    Wraps :func:`discopt._relax.primal_heuristics.subnlp` (SCIP's ``subnlp``
    heuristic in spirit). ``incumbent`` and ``seed`` are unused.
    """
    run = _Run(model, "subnlp", start, time_limit, deterministic, options)
    from discopt._relax import primal_heuristics as ph

    # #2469: ``time_limit`` bounds the node-FBBT refutation too. Without
    # ``bound_refutation`` that pass runs to the solve's deadline, of which a
    # standalone call has none: on densitymod a ``time_limit=8`` call ran 93 s in it.
    # A caller's explicit ``bound_refutation`` option still wins.
    run.options.setdefault("bound_refutation", run.deadline is not None)
    # ``ph.subnlp`` reads ``time_budget <= 0`` as "no cap" (the NLP's and the
    # refutation's), so a call whose start used the whole limit ran unbounded.
    left = run.remaining()
    if left is not None and left <= 0.0:
        return run.finish(None)
    out = ph.subnlp(
        model,
        run.x0(),
        backend=run.backend,
        evaluator=run.evaluator,
        # ``left``, not a fresh ``run.remaining()``: that can come back 0.0, which
        # ``ph.subnlp`` reads as "no cap".
        time_budget=left,
        **run.options,
    )
    return run.finish(_point(out))


def _block_box(model, lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-block hull of a flat box (the Rust repr keeps one interval per block)."""
    from discopt._relax.model_utils import block_hulls

    return block_hulls(lb, ub, np.array([v.size for v in model._variables], dtype=np.int64))


def _opaque_functions_reason(model) -> Optional[str]:
    """Why a heuristic over the Rust form of *model* declines, or ``None``.

    The Rust expression graph has no node for a ``dm.custom`` / ``dm.external`` function, so
    the conversion raises. That is a property of the model and not a failure: it used to be
    logged as one on every solve of such a model (#3001)."""
    from discopt.solver import _opaque_function_names

    names = _opaque_function_names(model)
    return f"{names[0]} is opaque: it has no Rust form" if names else None


def nl_dive(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    max_leaves: int = 8,
    k: int = 6,
    dive_share: float = 0.25,
    **options,
) -> HeuristicResult:
    """Nonlinear fix-and-propagate dive, then a sub-NLP on each leaf (#2491).

    The dive (Rust ``presolve/nl_dive.rs``, ``PyModelRepr.nl_dive``) fixes the scalar
    integer blocks one at a time, propagating every fixing through all rows with
    worklist FBBT: it probes ``k`` free columns both ways, applies a value whose
    alternative propagation refutes, branches fail-first on the least constraining
    value, and backtracks chronologically. It returns up to ``max_leaves`` boxes in
    which every scalar integer is fixed, within ``dive_share`` of the time limit. Each
    leaf's continuous problem is solved from the leaf box's clipped midpoint (a
    limited-memory Hessian, then the default NLP options: :func:`_nl_dive_attempts`),
    and the first point the
    shared :func:`_finish` gate verifies on the declared model is returned. A leaf is
    a candidate only; nothing here is a bound. ``start``, ``incumbent`` and ``seed``
    are unused.
    """
    run = _Run(model, "nl_dive", start, time_limit, deterministic, options, need_start=False)
    if (why := _opaque_functions_reason(model)) is not None:
        return run.declined(why)
    from discopt._relax.primal_heuristics import _is_nlp_feasible
    from discopt._repr_cache import readonly_model_repr

    lb, ub = _box(model)
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    blo, bhi = _block_box(model, lb, ub)
    left = run.remaining()
    dive_ms = None if left is None else max(1, int(1000.0 * dive_share * left))
    leaves, dstats = readonly_model_repr(model).nl_dive(
        blo, bhi, None, k, 100_000, max_leaves, dive_ms
    )
    run.stats.update({f"dive_{key}": val for key, val in dict(dstats).items()})
    run.stats["leaves"] = len(leaves)
    # Under ``deterministic`` each leaf NLP's ``max_wall_time`` is swapped for the
    # role-1 remainder (#2120), which inside the solve's heuristics-first phase is the
    # PHASE's deadline: on heatexch_gen3 one leaf NLP took a 3.4 s call to 6.8 s, the
    # whole phase, and ``linear_rounding`` -- which finds that instance's point in
    # 2.7 s -- never ran. ``time_limit`` is this call's own role-1 budget, so the
    # remainder the leaf NLPs see is narrowed to it (never widened).
    from discopt.solver_tuning import ROLE1_DEADLINE

    outer = ROLE1_DEADLINE.get()
    narrowed = run.deadline
    if outer is not None and (narrowed is None or outer < narrowed):
        narrowed = outer
    role1_tok = ROLE1_DEADLINE.set(narrowed)
    try:
        found = _nl_dive_leaves(model, run, leaves, lb, ub, _is_nlp_feasible)
    finally:
        ROLE1_DEADLINE.reset(role1_tok)
    if found is None and not leaves and bool(dict(dstats).get("timed_out", False)):
        # The dive's share of the time ran out before it reached a leaf: the
        # search was cut short, not exhausted, so this is a time limit. The
        # heuristics-first phase's second pass reruns a heuristic that ended at
        # its time limit with a larger cap (#2491): on primary, after the
        # pre-phase, a 0.49 s dive ended with 0 leaves and was reported
        # ``not_found``, so the 1.1 s dive that finds its point never ran.
        run.close()
        return HeuristicResult(
            "nl_dive",
            "time_limit",
            reason="the dive's time share ran out before any leaf",
            stats={**run.stats, "wall": time.perf_counter() - run.t0},
        )
    return run.finish(found, reason_if_none=f"no verified point on {len(leaves)} dive leaves")


def _nlp_point_usable(out) -> bool:
    """A converged NLP, or one stopped at its first row-feasible iterate inside the
    heuristics-first phase (#2491, ``solvers._nlp_feasible_stop``, held to 1e-7
    absolute there). Either point is then verified by ``_finish``."""
    from discopt._relax.primal_heuristics import _is_nlp_feasible

    return _is_nlp_feasible(out) or bool(getattr(out, "stopped_feasible", False))


def _nl_dive_attempts() -> tuple[dict[str, Any], dict[str, Any]]:
    """The leaf NLP's two attempts, in order (#2491): a limited-memory Hessian first,
    then the backend's defaults (``DISCOPT_NL_DIVE_LBFGS_FIRST``, default ON; ``=0``
    restores defaults-first). The first attempt gets half the time left.

    A leaf is a fixed-integer completion: what is wanted is a feasible point, and the
    exact Hessian's iterations on such boxes are the slow ones. Measured: deb9's leaf
    0 converges in 1.47 s (333 iterations) limited-memory and 5.04 s (827) exact;
    elec200 4.6 s against 17 s; the gastrans relaxed NLP 11 of 11 against 3 of 11;
    crudeoil_lee4_08's pump assignment 6.0 s against 42 s (iteration limit)."""
    lbfgs: dict[str, Any] = {"hessian_approximation": "limited-memory"}
    if os.environ.get("DISCOPT_NL_DIVE_LBFGS_FIRST", "1").strip().lower() in ("0", "off", "false"):
        return {}, lbfgs
    return lbfgs, {}


def _nl_dive_leaves(model, run, leaves, lb, ub, _is_nlp_feasible) -> Optional[np.ndarray]:
    """Solve the NLP on each dive leaf in turn; the first verified point, else None."""
    found = None
    for li, (llo, lhi) in enumerate(leaves):
        llo = np.asarray(llo, dtype=np.float64)
        lhi = np.asarray(lhi, dtype=np.float64)
        sizes = [int(np.size(v.lb)) for v in model._variables]
        flo = np.maximum(lb, np.repeat(llo, sizes))
        fhi = np.minimum(ub, np.repeat(lhi, sizes))
        if np.any(flo > fhi):
            continue
        with model.saved_bounds():
            off = 0
            for v, kk in zip(model._variables, sizes):
                shape = np.shape(v.lb)
                v.lb = flo[off : off + kk].reshape(shape)
                v.ub = fhi[off : off + kk].reshape(shape)
                off += kk
            evaluator = _evaluator(model)
            x0 = _clipped_midpoint(model)
            attempts = _nl_dive_attempts()
            for ai, extra in enumerate(attempts):
                left = run.remaining()
                if left is not None and left <= 0.05:
                    break
                opts: dict[str, Any] = completion_options({**extra})
                if left is not None:
                    last = ai == len(attempts) - 1
                    opts["max_wall_time"] = float(left if last else 0.5 * left)
                out = run.backend(evaluator, x0, options=opts)
                # Only a converged leaf NLP may be offered (#2491): an Ipopt iterate
                # cut off by ``max_wall_time`` can clear the scale-aware gate in
                # ``_finish`` with absolute residuals near 1e-4 (measured on
                # parabol5_2_3: 3.9e-5 at a 21 s limit, 0 when it converged), and
                # the flag panel's independent 1e-5 check rejects such a point.
                # A solve stopped at its first row-feasible iterate (#2491) is held
                # to 1e-7 absolute there, and ``_finish`` verifies it below.
                if out is None or not _nlp_point_usable(out):
                    run.stats["unconverged"] = run.stats.get("unconverged", 0) + 1
                    continue
                x = out.x
                res = _finish(model, "nl_dive", np.asarray(x), run.t0, {}, None)
                if res.status == "found":
                    found = np.asarray(x, dtype=np.float64)
                    run.stats["leaf"] = li
                    break
        if found is not None:
            break
        if run.remaining() is not None and run.remaining() <= 0.05:
            break
    return found


class _ZeroObjective:
    """``evaluator`` with its objective replaced by ``0``: the rows, their Jacobian
    and their Hessian unchanged, the objective's value, gradient and Hessian
    contribution zero. :func:`feasibility_nlp`'s NLP; every other member is the
    wrapped evaluator's (its bounds, structures and ``timing_bucket``)."""

    def __init__(self, evaluator) -> None:
        self._ev = evaluator

    def __getattr__(self, name):
        return getattr(self._ev, name)

    def evaluate_objective(self, x) -> float:
        return 0.0

    def evaluate_gradient(self, x) -> np.ndarray:
        return np.zeros(self._ev.n_variables, dtype=np.float64)

    def evaluate_hessian(self, x) -> np.ndarray:
        n = self._ev.n_variables
        return np.zeros((n, n), dtype=np.float64)

    def evaluate_hessian_values(self, x, obj_factor, lagrange):
        return self._ev.evaluate_hessian_values(x, 0.0, lagrange)

    def evaluate_lagrangian_hessian(self, x, obj_factor, lagrange):
        return self._ev.evaluate_lagrangian_hessian(x, 0.0, lagrange)


def feasibility_nlp(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """The model's rows solved as an NLP with the objective dropped (#2491).

    The integers of ``start`` (default: the box's clipped midpoint) are rounded and
    fixed, as :func:`subnlp` fixes them, and the NLP ``min 0`` over the model's
    rows is solved from ``start``: the backend's defaults with half the time, then
    a limited-memory Hessian with the rest. Only a converged NLP point is offered,
    and it must pass the shared :func:`_finish` gate on the declared model, which
    also evaluates its objective. ``incumbent`` and ``seed`` are unused.

    A first point needs feasibility, not optimality, and the objective can be what
    stops an NLP from reaching one. Measured on #2491's no-point instances from the
    clipped midpoint: parabol5_2_2/2_3 (40,401 columns, linear objective) converge
    in 13 iterations and 3.6-3.8 s, where the optimising NLP takes 41 iterations
    and about 10 s; on elec200 (points on a sphere, Coulomb energy) the objective is
    singular at the midpoint, where it puts every point at the origin, and the
    feasibility NLP converges in 0.09 s.
    """
    run = _Run(
        model, "feasibility_nlp", start, time_limit, deterministic, options, need_start=False
    )

    if run.options:
        run.close()
        raise TypeError(f"feasibility_nlp: unknown options {sorted(run.options)}")
    x0 = _clipped_midpoint(model) if start is None else _to_flat(model, start, "start")
    run.stats["start"] = "midpoint" if start is None else "given"
    lb, ub = _box(model)
    x0 = np.clip(np.asarray(x0, dtype=np.float64), lb, ub)
    ints = _int_mask(model)
    if ints.any():
        x0[ints] = np.clip(np.round(x0[ints]), np.ceil(lb[ints]), np.floor(ub[ints]))
        if np.any(x0[ints] < lb[ints]) or np.any(x0[ints] > ub[ints]):
            return run.declined("an integer column's box holds no integer")
    found = None
    with model.saved_bounds():
        if ints.any():
            off = 0
            for v in model._variables:
                k = int(np.size(v.lb))
                sl = slice(off, off + k)
                if ints[sl].any():
                    shape = np.shape(v.lb)
                    fixed = x0[sl].reshape(shape)
                    v.lb = fixed
                    v.ub = fixed
                off += k
        evaluator = _ZeroObjective(_evaluator(model))
        for k, extra in enumerate(({}, {"hessian_approximation": "limited-memory"})):
            left = run.remaining()
            if left is not None and left <= 0.05:
                break
            opts: dict[str, Any] = completion_options(dict(extra))
            if left is not None:
                opts["max_wall_time"] = float(left if k else 0.5 * left)
            out = run.backend(evaluator, x0, options=opts)
            run.stats[f"nlp_{k}"] = str(getattr(out, "status", None))
            # Only a converged NLP point is offered (nl_dive's rule): an iterate cut
            # off by ``max_wall_time`` can pass the scale-aware gate with residuals
            # an independent 1e-5 check rejects.
            if out is not None and _nlp_point_usable(out):
                found = np.asarray(out.x, dtype=np.float64)
                break
        polished = None
        if found is not None and _feasibility_polish_enabled():
            polished = _polish(run, _evaluator(model), found)
    if polished is not None and found is not None:
        better = _better_of(model, run, found, polished)
        if better is not None:
            return better
    return run.finish(found, reason_if_none="the feasibility NLP did not converge")


def _feasibility_polish_enabled() -> bool:
    """``DISCOPT_FEASIBILITY_NLP_POLISH`` (#2491, default ON; ``0`` opts out).

    Whether :func:`feasibility_nlp` re-solves its point with the model's objective,
    in what is left of its time. Its NLP drops the objective, so its point is only
    feasible, and on a model whose tree adds nothing the phase's first point is the
    answer. Measured on elec200 (no valid bound: its objective has a pole in the
    box): the feasibility point's objective is 20017.5 (20660 from the midpoint);
    from it the objective NLP with a limited-memory Hessian converges in 4.0 s to a
    verified 18439.0, the point nl_dive finds when the feasibility NLP fails. With
    the exact Hessian (every pair of points couples) it reached its 20 s limit
    without a usable point.
    """
    return os.environ.get("DISCOPT_FEASIBILITY_NLP_POLISH", "1").strip().lower() not in (
        "0",
        "off",
        "false",
    )


def _polish(run: "_Run", evaluator, x: np.ndarray) -> Optional[np.ndarray]:
    """The objective NLP from the feasible point ``x`` with a limited-memory Hessian,
    under what is left of ``run``'s time; its point if it converged, else ``None``.
    No completion stop: ``x`` already meets the rows, so the stop would end it at once."""
    left = run.remaining()
    if left is not None and left <= 0.05:
        return None
    opts: dict[str, Any] = {"hessian_approximation": "limited-memory"}
    if left is not None:
        opts["max_wall_time"] = float(left)
    out = run.backend(evaluator, x, options=opts)
    run.stats["polish"] = str(getattr(out, "status", None))
    if out is None or not _nlp_point_usable(out):
        return None
    return np.asarray(out.x, dtype=np.float64)


def _better_of(
    model, run: "_Run", found: np.ndarray, polished: np.ndarray
) -> Optional[HeuristicResult]:
    """The polished point's result when it passes the shared gate and its objective
    is no worse than ``found``'s; ``None`` otherwise (``found`` is then finished)."""
    from discopt.modeling.core import objective_sense_sign
    from discopt.validation.feasibility import verify_point

    res = _finish(model, run.name, polished, run.t0, run.stats, run.deadline)
    if res.status != "found" or res.objective is None:
        return None
    base = verify_point(model, np.asarray(found, dtype=np.float64), with_objective=True)
    if base.ok and base.objective is not None and np.isfinite(base.objective):
        sign = float(objective_sense_sign(model))
        if sign * (res.objective - base.objective) > 0.0:
            run.stats["polish_kept"] = False
            return None
    run.stats["polish_kept"] = True
    res.stats["polish_kept"] = True
    run.close()
    return res


def _set_flat_bounds(model, sizes: list, lo: np.ndarray, hi: np.ndarray) -> None:
    """Write the flat box ``(lo, hi)`` onto ``model``'s variables (callers hold
    ``model.saved_bounds()``)."""
    off = 0
    for v, kk in zip(model._variables, sizes):
        shape = np.shape(v.lb)
        v.lb = lo[off : off + kk].reshape(shape)
        v.ub = hi[off : off + kk].reshape(shape)
        off += kk


#: Substitution sweeps of :func:`_reduced_nlp` (it saturates in 2-3 on gastrans582).
_REDUCED_NLP_SWEEPS = 8


def _reduced_nlp(model, sizes: list, lo: np.ndarray, hi: np.ndarray, stats: dict):
    """The continuous NLP of ``model`` over the box ``(lo, hi)`` (integers fixed in
    it), substituted: ``(reduced_model, chain)``, or ``None`` to solve ``model``
    itself.

    ``ModelRepr.substitute`` with ``bound_fixed`` (a column the box fixes becomes a
    constant) and ``nonlinear_affine`` (a doubleton equality's column is mapped
    affinely even inside a nonlinear term, as SCIP's ``SCIPaggregateVars`` does; it
    widens interval enclosures, which this model never computes). Both are exact: a
    point of the reduced model lifts through ``chain.postsolve`` to a point of the
    box, and the caller verifies the lifted point on the declared model, so a
    reduction that were not exact here could only lose a point, never pass a wrong
    one. On gastrans582_cool12 an assignment's NLP went from 2186 columns to 492 and
    a successful completion from 2.6-4.1 s to 0.5-0.8 s (performance-plan section
    164). ``DISCOPT_LP_DIVE_REDUCED_NLP=0`` solves ``model`` itself.
    """
    from discopt.solver_tuning import _env_flag

    if not _env_flag("DISCOPT_LP_DIVE_REDUCED_NLP", default=True):
        return None
    from discopt._rust import model_to_repr
    from discopt.modeling.core import model_from_repr

    t = time.perf_counter()
    with model.saved_bounds():
        _set_flat_bounds(model, sizes, lo, hi)
        rep = model_to_repr(model, getattr(model, "_builder", None))
    if list(rep.var_names()) != [v.name for v in model._variables]:
        stats["reduced_nlp_declined"] = stats.get("reduced_nlp_declined", 0) + 1
        return None
    red_rep, chain = rep.substitute(_REDUCED_NLP_SWEEPS, nonlinear_affine=True, bound_fixed=True)
    if chain.refused is not None or chain.variables_eliminated == 0:
        stats["reduced_nlp_declined"] = stats.get("reduced_nlp_declined", 0) + 1
        return None
    if int(red_rep.n_vars) == 0:
        # Nothing left to solve for; the NLP on ``model`` finds the one point.
        stats["reduced_nlp_declined"] = stats.get("reduced_nlp_declined", 0) + 1
        return None
    red = model_from_repr(red_rep, model.name, allow_generated_names=True)
    stats["reduced_nlp"] = stats.get("reduced_nlp", 0) + 1
    stats["reduced_nlp_s"] = stats.get("reduced_nlp_s", 0.0) + (time.perf_counter() - t)
    stats["reduced_nlp_cols"] = int(sum(int(np.size(v.lb)) for v in red._variables))
    return red, chain


def lp_dive(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    threads: int = 4,
    obbt_share: float = 0.35,
    obbt_rounds: int = 2,
    nlp_cap: float = 10.0,
    stop=None,
    **options,
) -> HeuristicResult:
    """LP-guided dive with backtracking, after FBBT and one OBBT round (#2491).

    See :mod:`discopt._lp_dive`. Each integral node LP point is completed by
    fixing its integers on the FBBT box, propagating, and solving the continuous
    NLP. Three attempts, each capped at ``nlp_cap`` seconds: a limited-memory
    Hessian, ``mu_strategy=adaptive``, then the backend's defaults. On
    gastrans582_cool12 the defaults reached TIME_LIMIT from all four starts tried
    on an assignment SCIP completes in 0.6 s; the other two options found a point
    from three or four of them (``performance-plan.md`` section 147.11). The point
    must pass the shared :func:`_finish` gate. ``start``, ``incumbent`` and
    ``seed`` are unused. ``stop`` (a ``threading.Event``), when set, ends the search
    at its next OBBT LP, node or completion attempt (:func:`discopt._lp_dive.search`);
    the solve sets it when the dive runs beside the heuristics-first phase and the
    phase found a point first.

    A model with disjunctive, indicator or logical constraints is dived on its big-M
    lowering (the node LP is built from algebraic rows only); the declared variables
    are a prefix of the lowering's, so the point is cut back to them and verified on
    the declared model with its logic.
    """
    from discopt.validation.feasibility import has_declared_logic

    if has_declared_logic(model):
        return _lp_dive_lowered(
            model,
            start=start,
            incumbent=incumbent,
            time_limit=time_limit,
            deterministic=deterministic,
            seed=seed,
            threads=threads,
            obbt_share=obbt_share,
            obbt_rounds=obbt_rounds,
            nlp_cap=nlp_cap,
            stop=stop,
            **options,
        )
    run = _Run(model, "lp_dive", start, time_limit, deterministic, options, need_start=False)
    if (why := _opaque_functions_reason(model)) is not None:
        return run.declined(why)
    from discopt import _lp_dive
    from discopt._optional_highs import highs_available
    from discopt._relax.primal_heuristics import _is_nlp_feasible

    # #2676: without ``highspy`` the dive runs on the Rust simplex unless HiGHS was asked
    # for by name.
    if _lp_dive.lp_engine() == "highs" and not highs_available():
        return run.declined(
            "highspy is not installed (DISCOPT_LP_DIVE_ENGINE=rust runs the dive on the "
            "Rust simplex)"
        )
    if run.deadline is None:
        return run.declined("lp_dive needs a time_limit (its OBBT share is a fraction of it)")
    sizes = [int(np.size(v.lb)) for v in model._variables]
    attempts: tuple[dict[str, Any], ...] = (
        {"hessian_approximation": "limited-memory"},
        {"mu_strategy": "adaptive"},
        {},
    )

    # The verdict on the point ``search`` returns, reused as the result: verifying
    # it a second time at the end ran after the deadline on a late find.
    verified: list[HeuristicResult] = []
    # Seconds one ``verify_point`` takes on the declared model, measured, and kept
    # back from each completion NLP's cap so a point found at the cap is verified
    # before the deadline. On gastrans582_mild11 at 30 s an NLP that ran to its cap
    # returned at 30.25 s and its verification ended at 30.46 s (#2491).
    reserve: list[float] = []

    def _verify(x: np.ndarray) -> HeuristicResult:
        t = time.perf_counter()
        res = _finish(model, "lp_dive", x, run.t0, {}, None)
        took = time.perf_counter() - t
        reserve[:] = [max(reserve[0], took) if reserve else took]
        return res

    def complete(lo: np.ndarray, hi: np.ndarray, x_lp: np.ndarray) -> Optional[np.ndarray]:
        if not reserve:
            _verify(_clipped_midpoint(model))  # measures the reserve; the verdict is unused
        # The assignment's NLP, reduced once for all three attempts.
        reduced: list = []
        for extra in attempts:
            if stop is not None and stop.is_set():
                return None
            if float(run.remaining() or 0.0) - reserve[0] <= 0.05:
                return None
            if not reduced:
                reduced.append(_reduced_nlp(model, sizes, lo, hi, run.stats))
            with model.saved_bounds():
                red = reduced[0]
                if red is None:
                    _set_flat_bounds(model, sizes, lo, hi)
                    target = model
                else:
                    target = red[0]
                evaluator = _evaluator(target)
                x0 = _clipped_midpoint(target)
                if red is None:
                    x0 = np.clip(x0, lo, hi)
                # Read after the evaluator is built (0.05 s on gastrans582_cool12,
                # which a cap read before it overran by).
                left = float(run.remaining() or 0.0) - reserve[0]
                if left <= 0.05:
                    return None
                opts = {**extra, "max_wall_time": float(min(nlp_cap, left))}
                out = run.backend(evaluator, x0, options=opts)
            if out is None or not _is_nlp_feasible(out):
                run.stats["unconverged"] = run.stats.get("unconverged", 0) + 1
                continue
            x_out = np.asarray(out.x, dtype=np.float64)
            if red is not None:
                x_out = np.asarray(red[1].postsolve(x_out.tolist()), dtype=np.float64)
            # On the declared model (the bounds are restored above): the shared gate.
            res = _verify(x_out)
            if res.status == "found":
                verified[:] = [res]
                return x_out
        return None

    # Under ``deterministic`` a sub-solve's wall cap becomes the role-1 remainder
    # (#2120); narrow that remainder to this call's own deadline, as nl_dive does.
    from discopt.solver_tuning import ROLE1_DEADLINE

    outer = ROLE1_DEADLINE.get()
    narrowed = run.deadline if outer is None else min(outer, run.deadline)
    tok = ROLE1_DEADLINE.set(narrowed)
    try:
        found = _lp_dive.search(
            model,
            float(run.deadline),
            complete,
            threads=max(1, int(threads)),
            tree_threads=1 if deterministic else max(1, int(threads)),
            obbt_share=float(obbt_share),
            obbt_rounds=int(obbt_rounds),
            stats=run.stats,
            stop=stop,
        )
    finally:
        ROLE1_DEADLINE.reset(tok)
    if reserve:
        run.stats["verify_reserve_s"] = round(reserve[0], 3)
    if found is not None and verified:
        run.close()
        res = verified[0]
        res.stats = {**run.stats, "wall": time.perf_counter() - run.t0}
        return res
    return run.finish(found, reason_if_none=str(run.stats.get("reason", "no point")))


def _lp_dive_lowered(model, *, time_limit: Optional[float], **kwargs) -> HeuristicResult:
    """:func:`lp_dive` on the big-M lowering of a model that declares logic.

    The node LP (``MccormickLPRelaxer``) reads algebraic rows only and raised
    ``AttributeError`` on a ``_DisjunctiveConstraint``; inside a solve the
    heuristics-first phase logged that and lost the dive on every GDP model (#2614).
    The lowering is the solver's own ``gdp.bigm`` on a clone, so ``model`` is not
    changed; its time counts against ``time_limit``. A lowering that refuses raises,
    as it would for the solve.
    """
    import discopt.transformations as dt

    t0 = time.perf_counter()
    low = dt.create_using("gdp.bigm", model)
    n = _n_vars(model)
    if [v.name for v in low._variables[: len(model._variables)]] != [
        v.name for v in model._variables
    ]:
        raise AssertionError("gdp.bigm lowering reordered the declared variables")
    left = None if time_limit is None else float(time_limit) - (time.perf_counter() - t0)
    if left is not None and left <= 0.0:
        return _finish(model, "lp_dive", None, t0, {"lowered": "big-m"}, t0)
    r = lp_dive(low, time_limit=left, **kwargs)
    stats = {**r.stats, "lowered": "big-m"}
    if r.status != "found":
        return HeuristicResult("lp_dive", r.status, reason=r.reason, stats=stats)
    assert r.x_flat is not None
    return _finish(model, "lp_dive", r.x_flat[:n], t0, stats, None)


def _diving(mode: str, model, start, time_limit, deterministic, options) -> HeuristicResult:
    run = _Run(model, f"{mode}_diving", start, time_limit, deterministic, options)
    from discopt._relax import primal_heuristics as ph

    if not _int_mask(model).any():
        return run.declined("the model has no integer variables to dive on")
    out = ph.diving(
        model,
        run.x0(),
        mode=mode,
        backend=run.backend,
        evaluator=run.evaluator,
        deadline=run.deadline,
        **run.options,
    )
    return run.finish(_point(out))


def fractional_diving(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """NLP diving that fixes the most fractional integer of ``start`` each step.

    Wraps :func:`discopt._relax.primal_heuristics.diving` with
    ``mode="fractional"``. Declines on a model without integers.
    """
    return _diving("fractional", model, start, time_limit, deterministic, options)


def objective_diving(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """NLP diving that rounds toward the objective-preferred neighbour.

    Wraps :func:`discopt._relax.primal_heuristics.diving` with
    ``mode="objective"``. Declines on a model without integers.
    """
    return _diving("objective", model, start, time_limit, deterministic, options)


def rins(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """RINS: fix the integers on which ``incumbent`` and ``start`` agree; solve the rest.

    Wraps :func:`discopt._relax.primal_heuristics.rins`. Declines without an
    ``incumbent`` or on a model without integers.
    """
    run = _Run(model, "rins", start, time_limit, deterministic, options)
    if incumbent is None:
        return run.declined("RINS needs an incumbent (pass incumbent=)")
    if not _int_mask(model).any():
        return run.declined("the model has no integer variables")
    from discopt._relax import primal_heuristics as ph

    x_inc = _to_flat(model, incumbent, "incumbent")
    out = ph.rins(
        model,
        x_inc,
        run.x0(),
        backend=run.backend,
        evaluator=run.evaluator,
        deadline=run.deadline,
        **run.options,
    )
    return run.finish(_point(out))


def local_branching(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Local branching: search the ``k``-Hamming ball of ``incumbent``'s binaries.

    Wraps :func:`discopt._relax.primal_heuristics.local_branching` (``k`` and the
    sub-MIP limits pass through ``options``). Declines without an ``incumbent``
    or on a model without binaries. ``start`` and ``seed`` are unused.
    """
    run = _Run(model, "local_branching", start, time_limit, deterministic, options, False)
    if incumbent is None:
        return run.declined("local branching needs an incumbent (pass incumbent=)")
    if not _int_mask(model).any():
        return run.declined("the model has no integer variables")
    from discopt._relax import primal_heuristics as ph

    out = ph.local_branching(
        model,
        _to_flat(model, incumbent, "incumbent"),
        backend=run.backend,
        evaluator=run.evaluator,
        deadline=run.deadline,
        **run.options,
    )
    return run.finish(_point(out), "no improving point in the neighbourhood")


def round_and_fix(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Round, fix and re-solve from ``start`` (``max_rounds`` in options).

    Wraps :func:`discopt._relax.primal_heuristics.round_and_fix`, which rounds
    the integers, fixes them, re-solves the NLP and perturbs and repeats on
    failure. Named ``feasibility_pump`` until #2441 item 3; the projection pump of
    D'Ambrosio et al. (2010) is :func:`nonconvex_pump`.
    """
    run = _Run(model, "round_and_fix", start, time_limit, deterministic, options)
    from discopt._relax import primal_heuristics as ph

    pump_stats: dict = {}
    out = ph.round_and_fix(
        model,
        run.x0(),
        backend=run.backend,
        evaluator=run.evaluator,
        deadline=run.deadline,
        stats=pump_stats,
        **run.options,
    )
    run.stats.update(pump_stats)
    return run.finish(_point(out))


def feasibility_pump(model, **kwargs) -> HeuristicResult:
    """Deprecated alias of :func:`round_and_fix` (renamed by #2441 item 3)."""
    import warnings

    warnings.warn(
        "discopt.heuristics.feasibility_pump is deprecated; use round_and_fix "
        "(or nonconvex_pump for the D'Ambrosio et al. projection pump)",
        DeprecationWarning,
        stacklevel=2,
    )
    return round_and_fix(model, **kwargs)


def integer_local_search(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Integer local search (moves of one or two integers, sub-NLP per move).

    Wraps :func:`discopt._relax.primal_heuristics.integer_local_search`, started
    from ``incumbent`` when given, else ``start``. Declines on a model without
    integers.
    """
    run = _Run(model, "integer_local_search", start, time_limit, deterministic, options)
    if not _int_mask(model).any():
        return run.declined("the model has no integer variables")
    from discopt._relax import primal_heuristics as ph

    x0 = run.x0() if incumbent is None else _to_flat(model, incumbent, "incumbent")
    ils_stats: dict = {}
    kwargs = dict(run.options)
    rem = run.remaining()
    if rem is not None:
        kwargs.setdefault("time_budget", rem)
    out = ph.integer_local_search(
        model,
        x0,
        backend=run.backend,
        evaluator=run.evaluator,
        deadline=run.deadline,
        seed=seed,
        stats=ils_stats,
        **kwargs,
    )
    run.stats.update(ils_stats)
    return run.finish(_point(out))


def continuous_multistart(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Stratified multistart of the NLP over a model with no integer variables.

    Wraps :func:`discopt._relax.primal_heuristics.continuous_multistart`
    (``n_starts`` in options). Declines on a model with integers. ``start`` is
    unused (the starts are sampled from the box with ``seed``).
    """
    run = _Run(model, "continuous_multistart", start, time_limit, deterministic, options, False)
    if _int_mask(model).any():
        return run.declined("continuous_multistart is for models without integer variables")
    from discopt._relax import primal_heuristics as ph

    out = ph.continuous_multistart(
        model,
        seed=seed,
        backend=run.backend,
        evaluator=run.evaluator,
        deadline=run.deadline,
        **run.options,
    )
    return run.finish(_point(out))


# ----------------------------------------------------------------- MILP heuristics
def _row_form(model):
    """``(row_ptr, row_idx, row_val, lo, up, l, u, c, is_int)`` of a linear model.

    Read from the NLP evaluator: for a linear model the Jacobian is the constant
    constraint matrix and ``g(0)`` the row offsets. Returns ``(None, reason)``
    for a model that is not an LP/MILP.
    """
    import scipy.sparse as sp

    from discopt._relax.problem_classifier import ProblemClass, classify_problem
    from discopt.solver import _infer_constraint_bounds

    pc = classify_problem(model)
    if pc not in (ProblemClass.LP, ProblemClass.MILP):
        return None, (
            f"the model is {pc.value.upper()}, not a MILP; the Rust MILP heuristics "
            "run on linear models only"
        )
    ev = _evaluator(model)
    n = _n_vars(model)
    lb, ub = _box(model)
    x0 = np.zeros(n)
    # The evaluator's objective is in minimisation sense (a maximisation is
    # negated), which is the sense Feasibility Jump minimises.
    c = np.asarray(ev.evaluate_gradient(x0), dtype=np.float64).reshape(-1)
    m = int(ev.n_constraints)
    if m:
        cl, cu = _infer_constraint_bounds(model, ev)
        g0 = np.asarray(ev.evaluate_constraints(x0), dtype=np.float64).reshape(-1)
        A = None
        if getattr(ev, "sparse_jacobian_is_exact", False) is True:
            # #2709: the tape's CSR, not a dense (m, n) scatter converted back.
            js = ev.evaluate_sparse_jacobian(x0)
            if sp.issparse(js):
                A = sp.csr_matrix(js, dtype=np.float64)
                A.sum_duplicates()
        if A is None:
            A = sp.csr_matrix(np.asarray(ev.evaluate_jacobian(x0), dtype=np.float64).reshape(m, n))
        lo = np.asarray(cl, dtype=np.float64) - g0
        up = np.asarray(cu, dtype=np.float64) - g0
    else:
        A = sp.csr_matrix((0, n))
        lo = up = np.zeros(0)
    A.eliminate_zeros()
    big = 1e20  # the LP layer's infinity sentinel, mapped to f64 infinities
    lo = np.where(lo <= -big, -np.inf, lo)
    up = np.where(up >= big, np.inf, up)
    lb = np.where(lb <= -big, -np.inf, lb)
    ub = np.where(ub >= big, np.inf, ub)
    return (
        A.indptr.astype(np.int64),
        A.indices.astype(np.int64),
        A.data.astype(np.float64),
        lo,
        up,
        lb,
        ub,
        c,
        _int_mask(model),
    ), ""


def _maximize(model) -> bool:
    from discopt.modeling.core import ObjectiveSense

    return model._objective is not None and model._objective.sense == ObjectiveSense.MAXIMIZE


def feasibility_jump(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Feasibility Jump (Luteberget & Sartor 2023) on a linear model.

    The Rust translation of HiGHS's implementation that the MILP driver runs
    before its root LP (``crates/discopt-core/src/bnb/feas_jump.rs``), started
    from ``incumbent`` (else ``start``, else each column's bound, as HiGHS does).
    Declines on a model that is not an LP/MILP. Deterministic by construction;
    ``seed`` is unused (HiGHS's fixed seed is replayed).
    """
    t0 = time.perf_counter()
    deadline = _deadline(time_limit)
    if options:
        raise TypeError(f"feasibility_jump got unexpected options {sorted(options)}")
    rows, why = _row_form(model)
    if rows is None:
        return HeuristicResult(
            "feasibility_jump", "declined", reason=why, stats={"wall": time.perf_counter() - t0}
        )
    from discopt import _rust

    rp, ri, rv, lo, up, lb, ub, c, is_int = rows
    x0 = incumbent if incumbent is not None else start
    x0f = None if x0 is None else _to_flat(model, x0, "start")
    out = _rust.feasibility_jump_rows(
        rp,
        ri,
        rv,
        lo,
        up,
        lb,
        ub,
        np.ascontiguousarray(c),
        np.ascontiguousarray(is_int),
        start=x0f,
        time_limit=None if deadline is None else max(0.0, deadline - time.perf_counter()),
    )
    stats: dict[str, Any] = {"start": "given" if x0f is not None else "bounds"}
    if out is not None:
        stats["effort"] = int(out[1])
    return _finish(model, "feasibility_jump", None if out is None else out[0], t0, stats, deadline)


def trivial_points(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """HiGHS's trivial points (zero, lower, upper, lock point) on a pure-integer model.

    The MILP driver's pre-root ``trivialHeuristics`` translation. Returns the
    best verified candidate. Declines on a model that is not a pure-integer
    MILP. ``start``, ``incumbent`` and ``seed`` are unused.
    """
    t0 = time.perf_counter()
    if options:
        raise TypeError(f"trivial_points got unexpected options {sorted(options)}")
    rows, why = _row_form(model)
    if rows is None:
        return HeuristicResult(
            "trivial_points", "declined", reason=why, stats={"wall": time.perf_counter() - t0}
        )
    if not rows[-1].all():
        return HeuristicResult(
            "trivial_points",
            "declined",
            reason="trivial points apply to pure-integer models only",
            stats={"wall": time.perf_counter() - t0},
        )
    from discopt import _rust

    cands = _rust.trivial_points_rows(*rows[:-1], np.ascontiguousarray(rows[-1]))
    best: Optional[HeuristicResult] = None
    rejected = 0
    sign = -1.0 if _maximize(model) else 1.0
    for cand in cands:
        r = _finish(model, "trivial_points", cand, t0, {}, None)
        if r.status != "found":
            rejected += 1
            continue
        if best is None or sign * r.objective < sign * best.objective:  # type: ignore[operator]
            best = r
    stats = {"candidates": len(cands), "rejected": rejected, "wall": time.perf_counter() - t0}
    if best is None:
        return HeuristicResult(
            "trivial_points",
            "not_found",
            reason="no trivial point is feasible" if cands else "no trivial point applies",
            stats=stats,
        )
    best.stats = stats
    return best


# ---------------------------------------------------------------- repair heuristics
def linear_shift_repair(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Repair ``start`` by shifting variables that enter its violated rows linearly.

    SCIP's ``proposeFeasibleSolution`` (``cons_nonlinear.c``), the repair behind its
    ``trysol`` heuristic: integers are snapped, then for each violated row a
    column that enters that row affinely, and every other row only on a side with
    no finite bound, moves by exactly the amount that closes the row
    (:func:`discopt._relax.primal_heuristics.linear_shift`; the arithmetic runs in
    Rust). No NLP is solved, so it is cheap; it succeeds only when every violated
    row has such a column. ``stats`` reports ``rows_violated``,
    ``rows_repaired``, ``shifts`` and the largest row violation before and after.

    ``start`` is the point to repair, typically a candidate another heuristic or a
    rounding rejected; without one the rounded NLP relaxation point is used.
    ``incumbent``, ``seed`` and ``time_limit`` are unused (one pass, no search).
    Option ``feastol`` (default ``1e-9``) is the kernel's row tolerance; the result
    is still judged by ``verify_point``.
    """
    feastol = _real_option("linear_shift_repair", options, "feastol", 1e-9)
    run = _Run(model, "linear_shift_repair", start, time_limit, deterministic, options)
    from discopt._relax import primal_heuristics as ph

    if run.options:
        run.close()
        raise TypeError(f"linear_shift_repair: unknown options {sorted(run.options)}")
    sh = ph.linear_shift(run.evaluator, run.x0(), model=model, feastol=feastol)
    if sh is None:
        return run.declined("the model has no rows, or the start point is not finite")
    run.stats.update(
        rows_violated=sh.rows_violated,
        rows_repaired=sh.rows_repaired,
        shifts=sh.shifts,
        max_violation_before=sh.max_violation_before,
        max_violation_after=sh.max_violation_after,
    )
    if not sh.complete:
        return run.finish(
            None,
            f"{sh.rows_violated - sh.rows_repaired} violated row(s) have no column that can shift",
        )
    return run.finish(sh.x)


def undercover(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Fix a smallest cover of the nonlinear variables and solve the sub-MIP left.

    SCIP's ``undercover`` heuristic (Berthold and Gleixner 2014): a covering MIP
    picks the fewest variables whose fixing makes every row and the objective
    affine in the rest; the cover is fixed at ``start`` (without one, the NLP
    relaxation point), integers rounded, and the remaining problem, now an exact
    MILP, is solved on discopt's Rust MILP engine. If that fixing leaves the
    sub-MIP infeasible, the cover is fixed at ``incumbent`` instead, when one is
    given (SCIP's fixing alternatives). The sub-MIP's integers then seed a
    sub-NLP with every continuous column free (``post_nlp``, default ``True``); the
    better verified point is returned. ``seed`` is unused.

    ``stats``: ``cover_size``, ``cover_candidates`` (columns in some nonlinear
    term), ``n_columns``, ``fixing`` (which alternative worked), ``sub_mips`` (per
    alternative: status, free columns, rows), and the sub-MIP / post-NLP
    objectives. Options: ``post_nlp``, ``max_nodes`` (the sub-MIP's node cap),
    ``backend`` (the NLP backend), ``lp_reference`` (#2492): ``"first"`` tries the
    optimum of the LP over the linear rows before ``start``, ``"only"`` tries it
    alone (no start is computed, so no NLP relaxation is solved), ``"off"`` never;
    the default follows ``DISCOPT_UNDERCOVER_LP_REF`` (``"first"`` when it is on).
    """
    from discopt._relax.undercover import run_undercover, undercover_lp_ref_enabled

    lp_mode = options.pop("lp_reference", None)
    if lp_mode is None:
        lp_mode = "first" if undercover_lp_ref_enabled() else "off"
    if lp_mode not in ("first", "only", "off"):
        raise ValueError(f"undercover: lp_reference must be first, only or off, got {lp_mode!r}")
    max_nodes = _count_option("undercover", options, "max_nodes", 1_000_000)
    run = _Run(
        model, "undercover", start, time_limit, deterministic, options, need_start=lp_mode != "only"
    )
    post_nlp = bool(run.options.pop("post_nlp", True))
    if run.options:
        run.close()
        raise TypeError(f"undercover: unknown options {sorted(run.options)}")
    refs = [] if lp_mode == "only" else [(str(run.stats.get("start", "start")), run.x0())]
    if incumbent is not None:
        refs.append(("incumbent", _to_flat(model, incumbent, "incumbent")))
    out = run_undercover(
        model,
        run.evaluator,
        refs,
        backend=run.backend,
        time_budget=run.remaining(),
        post_nlp=post_nlp,
        max_nodes=max_nodes,
        lp_reference=lp_mode != "off",
        dof_slab=True,
    )
    run.stats.update(out.stats)
    if "declined" in out.stats:
        return run.declined(str(out.stats["declined"]))
    if "time_limit" in out.stats:
        return run.timed_out(str(out.stats["time_limit"]))
    if not out.candidates:
        return run.finish(None, "no fixing alternative left a feasible sub-MIP")
    try:
        res = None
        for k, cand in enumerate(out.candidates):
            res = _finish(model, "undercover", cand, run.t0, run.stats, run.deadline)
            if res.status == "found":
                res.stats["point"] = "post_nlp" if k == 0 and len(out.candidates) > 1 else "sub_mip"
                return res
        assert res is not None
        return res
    finally:
        run.close()


def nonconvex_pump(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """The nonconvex feasibility pump of D'Ambrosio et al. (2010).

    Alternates a MILP projection (L1-nearest point of the McCormick relaxation with
    the integers integral, visited binary assignments cut off by no-good cuts, on
    the pure-MILP engine ``DISCOPT_LP_ENGINE`` selects) with an NLP projection
    (L2-nearest point of the model's rows to that MILP point, integers relaxed, on
    the NLP backend). Each MILP point's integers are fixed and the continuous columns
    solved (fix-and-solve); the pump stops at the first verified point, at an integral NLP
    point, when no binary assignment is left, or after ``max_iterations`` (default
    :data:`discopt._relax.nonconvex_pump.MAX_ITERATIONS`). ``start`` is the first
    NLP point (default the NLP relaxation's); ``seed`` drives the perturbation of
    general integers on a cycle. ``incumbent`` is unused.

    ``stats``: ``iterations``, ``milp_solves``, ``nlp_projections``, ``subnlps``,
    ``no_good_cuts``, ``cycles``, ``perturbations``, ``restarts``, ``stop`` and
    ``trace`` (per iteration: the L1 distance of the MILP point to the NLP point,
    the L2 distance back, and the event that restarted the pump, if any).
    """
    from discopt._relax.nonconvex_pump import MAX_ITERATIONS, PumpStats
    from discopt._relax.nonconvex_pump import nonconvex_pump as _pump

    max_iterations = _count_option("nonconvex_pump", options, "max_iterations", MAX_ITERATIONS)
    run = _Run(model, "nonconvex_pump", start, time_limit, deterministic, options)
    if run.options:
        run.close()
        raise TypeError(f"nonconvex_pump: unknown options {sorted(run.options)}")
    st = PumpStats()
    deadline = run.deadline if run.deadline is not None else float("inf")
    x = None
    try:
        for cand in _pump(
            model,
            deadline,
            evaluator=run.evaluator,
            backend=run.backend,
            x_start=run.x0(),
            max_iterations=max_iterations,
            seed=seed,
            stats=st,
        ):
            x = cand
    finally:
        run.stats.update(
            iterations=st.iterations,
            milp_solves=st.milp_solves,
            nlp_projections=st.nlp_projections,
            subnlps=st.subnlps,
            no_good_cuts=st.no_good_cuts,
            cycles=st.cycles,
            perturbations=st.perturbations,
            restarts=st.restarts,
            stop=st.stop,
            trace=list(st.trace),
        )
    if not st.built and x is None:
        return run.unbuilt(st.stop or "the relaxation could not be built")
    return run.finish(x, f"no point ({st.stop})")


def lp_feasibility_pump(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """The LP feasibility pump on the McCormick relaxation (#2436, #2492).

    Projects onto the uniform McCormick LP relaxation in the L1 distance to a
    rounding of its integer columns, re-rounds, and completes a rounding with a
    fixed-integer sub-NLP (:func:`discopt._relax.lp_feasibility_pump.lp_feasibility_pump`;
    its rounding loop is chosen by ``DISCOPT_LP_PUMP_CYCLE_LOOP``). The first candidate
    that verifies on the model is returned. Needs no NLP start: ``start`` and
    ``incumbent`` are unused. Declines on a model with no integer column, and on one
    with an SOS, logical, indicator or disjunctive constraint. ``seed``
    drives the cycle perturbations; ``max_rounds`` (default
    :data:`~discopt._relax.lp_feasibility_pump.MAX_ROUNDS`) bounds the projections,
    so a call with no ``time_limit`` ends.

    ``stats``: the pump's counters (``built``, ``rounds``, ``subnlps``, ``yielded``,
    ``restarts``, ...) and ``candidates_rejected``.
    """
    from discopt._relax.lp_feasibility_pump import MAX_ROUNDS
    from discopt._relax.lp_feasibility_pump import lp_feasibility_pump as _pump
    from discopt.validation.feasibility import verify_point

    max_rounds = _count_option("lp_feasibility_pump", options, "max_rounds", MAX_ROUNDS)
    run = _Run(
        model, "lp_feasibility_pump", start, time_limit, deterministic, options, need_start=False
    )
    if run.options:
        run.close()
        raise TypeError(f"lp_feasibility_pump: unknown options {sorted(run.options)}")
    im = _int_mask(model)
    if not im.any():
        return run.declined("the model has no integer column to round")
    lb, ub = _box(model)
    st: dict = {}
    rejected = 0
    x = None
    try:
        for cand in _pump(
            model,
            lb,
            ub,
            im,
            run.deadline if run.deadline is not None else float("inf"),
            evaluator=run.evaluator,
            backend=run.backend,
            seed=seed,
            max_rounds=max_rounds,
            stats=st,
        ):
            if verify_point(model, cand).ok:
                x = cand
                break
            rejected += 1
    finally:
        run.stats.update(st)
        run.stats["candidates_rejected"] = rejected
    if st.get("stop"):
        return run.declined(st["stop"])
    if not st.get("built"):
        return run.unbuilt("the relaxation could not be built in the time limit")
    return run.finish(x)


def locks(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """SCIP's locks heuristic over the binaries, then a sub-NLP (#2492).

    Fixes the binary columns in descending order of their rounding locks, each to
    the side with fewer locks, propagating with the Rust worklist FBBT and flipping a
    refuted fixing once; completes the propagated box with :func:`subnlp` from its
    midpoint. A port of SCIP's ``heur_locks.c``
    (:mod:`discopt._relax.locks_heuristic`, whose docstring lists the changes).
    Needs no NLP start: ``start`` and ``incumbent`` are unused. ``seed`` is added to
    SCIP's seed (73) for the tie-breaking draw. Declines on a model with no scalar
    binary column or no bound-free Rust repr.

    ``stats``: ``stop`` (``found``, ``cutoff``, ``fixing_rate``, ``subnlp``, ...),
    the fixing loop's counters (``fix_*``), ``locks_s``, ``fix_s`` and ``subnlp``.
    """
    run = _Run(model, "locks", start, time_limit, deterministic, options, need_start=False)
    from discopt._relax import locks_heuristic as lh

    if run.options:
        run.close()
        raise TypeError(f"locks: unknown options {sorted(run.options)}")
    if (why := _opaque_functions_reason(model)) is not None:
        return run.declined(why)
    st: dict = {}
    try:
        out = lh.locks(
            model,
            evaluator=run.evaluator,
            backend=run.backend,
            deadline=run.deadline,
            stats=st,
            seed=lh.RANDOM_SEED + int(seed),
        )
    finally:
        run.stats.update(st)
    if st.get("stop") in ("no_repr", "no_binary", "no_jacobian"):
        return run.declined(f"locks: {st['stop']}")
    return run.finish(_point(out), f"no point ({st.get('stop', 'none')})")


def linear_rounding(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Round ``start`` onto the model's linear rows with a MILP, then sub-NLP (#2469).

    The integer point of every linear row of the model nearest ``start`` in L1 over
    the integer columns (a node-capped MILP on discopt's Rust engine, at most 40% of
    ``time_limit``), its integers fixed in :func:`subnlp`, started from the
    continuous values of ``start`` and then from the MILP's. Unlike rounding ``start``
    column by column it keeps assignment and cardinality rows satisfied. Wraps
    :func:`discopt._relax.primal_heuristics.linear_rounding`. Declines on a model
    with no integer column. ``incumbent`` and ``seed`` are unused.

    ``stats``: ``milp_wall``, ``start`` (which start produced the point), the
    sub-NLP outcome per start and ``stop``.
    """
    run = _Run(model, "linear_rounding", start, time_limit, deterministic, options)
    from discopt._relax import primal_heuristics as ph

    if run.options:
        run.close()
        raise TypeError(f"linear_rounding: unknown options {sorted(run.options)}")
    if not _int_mask(model).any():
        return run.declined("the model has no integer column to round")
    left = run.remaining()
    if left is not None and left <= 0.0:
        return run.finish(None)
    st: dict = {}
    out = ph.linear_rounding(
        model,
        run.x0(),
        backend=run.backend,
        evaluator=run.evaluator,
        deadline=run.deadline,
        stats=st,
    )
    run.stats.update(st)
    return run.finish(_point(out), f"no point ({st.get('stop', 'none')})")


def oa_rounding(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """:func:`linear_rounding` with the nonlinear rows linearized into its MILP (#2491).

    Up to three rounds: a MILP over the linear rows, the declared SOS1 sets and
    elastic first-order cuts of the nonlinear rows (at ``start``, then at each
    round's MILP point), its integers completed by :func:`subnlp`. Wraps
    :func:`discopt._relax.primal_heuristics.oa_rounding`. Declines on a model with
    neither an integer column nor a bounded SOS1 set, and on one with neither a
    nonlinear row nor an SOS1 set. ``incumbent`` and ``seed`` are unused.

    ``stats``: ``nonlinear_rows``, ``sos1_sets``, ``milp_<k>_wall`` and
    ``subnlp_<k>`` per round, ``round`` (which produced the point) and ``stop``.
    """
    run = _Run(model, "oa_rounding", start, time_limit, deterministic, options)
    from discopt._relax import primal_heuristics as ph

    if run.options:
        run.close()
        raise TypeError(f"oa_rounding: unknown options {sorted(run.options)}")
    left = run.remaining()
    if left is not None and left <= 0.0:
        return run.finish(None)
    st: dict = {}
    out = ph.oa_rounding(
        model,
        run.x0(),
        backend=run.backend,
        evaluator=run.evaluator,
        deadline=run.deadline,
        stats=st,
    )
    run.stats.update(st)
    if out is None and "declined" in st:
        return run.declined(st["declined"])
    return run.finish(_point(out), f"no point ({st.get('stop', 'none')})")


#: SCIP's ``heuristics/rens/minfixingrate`` (``heur_rens.c``, default 0.5): RENS runs
#: only when at least this share of the integer columns is integral in the
#: relaxation, so the neighbourhood is a real restriction.
RENS_MINFIXINGRATE = 0.5
#: An integer column of the relaxation point within this of an integer counts as
#: integral (SCIP's ``SCIPisFeasIntegral``, feasibility tolerance 1e-6).
_RENS_INTEGRAL_TOL = 1e-6


def rens(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """RENS, the relaxation's rounding neighbourhood, searched by linear rounding (#2493).

    RENS (Berthold 2014, "RENS -- the optimal rounding"; SCIP's ``heur_rens.c``)
    fixes every integer column that is integral in the relaxation point ``start``
    (default: the NLP relaxation's solution) and restricts each fractional one to
    ``{floor, ceil}``. It declines when fewer than :data:`RENS_MINFIXINGRATE` of the
    integer columns would be fixed (SCIP's ``minfixingrate``).

    Where this differs from SCIP: SCIP solves the neighbourhood as a sub-MIP. Here the
    neighbourhood is searched by :func:`linear_rounding` (the integer point of the
    linear rows nearest ``start``, then a sub-NLP with those integers fixed) inside the
    restricted box. A full sub-MINLP was measured and is too slow for a first point:
    on gabriel02 discopt's own solve of the neighbourhood found none at 3, 6 or 10 s
    (it reached 30.87 by 30 s), while linear rounding inside it finds a verified point
    in under 1 s. On the full box the same linear rounding finds nothing there: the
    fixings rule out the nearest roundings that violate the bilinear rows.

    ``start`` must be a relaxation solution for the neighbourhood to mean anything;
    the heuristics-first phase passes its shared start only when it is one. The
    model's box is restored before the point goes through the shared verification
    gate on the declared model. ``incumbent`` and ``seed`` are unused.
    ``stats``: ``fixing_rate``, ``fixed``, ``restricted``, and the linear-rounding
    stats.
    """
    run = _Run(model, "rens", start, time_limit, deterministic, options)
    from discopt._relax import primal_heuristics as ph

    if run.options:
        run.close()
        raise TypeError(f"rens: unknown options {sorted(run.options)}")
    int_mask = _int_mask(model)
    if not int_mask.any():
        return run.declined("the model has no integer column")
    if run.stats.get("start") == "midpoint":
        # The relaxation failed and ``_Run`` fell back to the clipped midpoint:
        # "integral in the relaxation" would mean whatever happens to be integral
        # there. The heuristics-first phase applies the same guard
        # (``solver._HEUR_FIRST_NEEDS_RELAXATION``).
        return run.declined("no relaxation solution to round (the NLP relaxation failed)")
    x = np.asarray(run.x0(), dtype=np.float64)
    idx = np.flatnonzero(int_mask)
    frac = np.abs(x[idx] - np.round(x[idx])) > _RENS_INTEGRAL_TOL
    rate = 1.0 - float(frac.mean())
    run.stats.update(fixing_rate=rate, fixed=int((~frac).sum()), restricted=int(frac.sum()))
    if rate < RENS_MINFIXINGRATE:
        return run.declined(
            f"fixing rate {rate:.2f} below SCIP's minfixingrate {RENS_MINFIXINGRATE}"
        )
    left = run.remaining()
    if left is not None and left <= 0.0:
        return run.finish(None)
    lb, ub = (np.asarray(v, dtype=np.float64).copy() for v in ph._get_variable_bounds(model))
    xi = x[idx]
    new_lo = np.where(frac, np.floor(xi), np.round(xi))
    new_hi = np.where(frac, np.ceil(xi), np.round(xi))
    lb[idx] = np.clip(new_lo, lb[idx], ub[idx])
    ub[idx] = np.clip(new_hi, lb[idx], ub[idx])
    st: dict = {}
    from discopt._relax.nlp_diving import _write_box

    with model.saved_bounds():
        _write_box(model, lb, ub)
        out = ph.linear_rounding(
            model,
            x,
            backend=run.backend,
            evaluator=run.evaluator,
            deadline=run.deadline,
            stats=st,
        )
    run.stats.update(st)
    return run.finish(_point(out), f"no point ({st.get('stop', 'none')})")


def nlp_diving(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """NLP diving, ported from SCIP's ``heur_nlpdiving.c`` (#2441 item 4).

    Dives from ``start`` (default the NLP relaxation's solution): each step tightens
    one integer column's bound (SCIP's *double* rule: scored on the NLP point and the
    McCormick LP point of the current box, unroundable columns, binaries and columns
    of a minimal nonlinear cover first), propagates the box with discopt's Rust
    FBBT, and re-solves the NLP once a fifth of the fractional columns have been
    rounded. A cutoff (refuted box, infeasible LP or NLP) backtracks one level, once.
    Every point the dive offers (a rounded NLP point, the last integral one) goes
    through the shared verification gate; the best verified one is returned.
    ``incumbent`` is unused (SCIP's search bound needs the dual bound too);
    ``seed`` drives the tie-break at a fractionality of exactly 0.01.

    Options (SCIP's names): ``var_select`` (``"double"``, the default, or
    ``"fractional"``), ``prefer_cover``, ``backtrack``, ``max_feas_nlps``,
    ``fix_quot``, ``max_nlp_iterations``. ``stats``: ``steps``, ``max_depth``,
    ``nlp_solves``, ``feasible_nlps``, ``nlp_iterations``, ``lp_solves``,
    ``propagations``, ``cutoffs`` (by source), ``backtracks``,
    ``fractional_fallbacks``, ``roundings_tried``, ``candidates``, ``cover_size``,
    ``lp_built``, ``stop`` and ``trace`` (one entry per bound change).
    """
    from discopt._relax.nlp_diving import DiveStats
    from discopt._relax.nlp_diving import nlp_diving as _dive

    known = (
        "var_select",
        "prefer_cover",
        "backtrack",
        "max_feas_nlps",
        "fix_quot",
        "max_nlp_iterations",
    )
    kw = _known_options("nlp_diving", options, known)
    run = _Run(model, "nlp_diving", start, time_limit, deterministic, options)
    if run.options:
        run.close()
        raise TypeError(f"nlp_diving: unknown options {sorted(run.options)}")
    st = DiveStats()
    deadline = run.deadline if run.deadline is not None else float("inf")
    cands: list[np.ndarray] = []
    try:
        for cand in _dive(
            model,
            deadline,
            evaluator=run.evaluator,
            backend=run.backend,
            x_start=run.x0(),
            seed=97 + int(seed),
            stats=st,
            **kw,
        ):
            cands.append(cand)
    finally:
        run.stats.update(
            steps=st.steps,
            max_depth=st.max_depth,
            nlp_solves=st.nlp_solves,
            feasible_nlps=st.feasible_nlps,
            nlp_iterations=st.nlp_iterations,
            lp_solves=st.lp_solves,
            propagations=st.propagations,
            cutoffs=dict(st.cutoffs),
            backtracks=st.backtracks,
            fractional_fallbacks=st.fractional_fallbacks,
            roundings_tried=st.roundings_tried,
            polish_nlps=st.polish_nlps,
            candidates=len(cands),
            cover_size=st.cover_size,
            lp_built=st.lp_built,
            stop=st.stop,
            trace=list(st.trace),
        )
    if st.stop == "no free integer column":
        return run.declined("no free integer column")
    try:
        best: Optional[HeuristicResult] = None
        sign = -1.0 if _maximize(model) else 1.0
        for cand in cands:
            res = _finish(model, "nlp_diving", cand, run.t0, run.stats, run.deadline)
            if res.status != "found" or res.objective is None:
                continue
            if best is None or sign * res.objective < sign * best.objective:  # type: ignore[operator]
                best = res
        if best is not None:
            return best
        return _finish(
            model,
            "nlp_diving",
            cands[-1] if cands else None,
            run.t0,
            run.stats,
            run.deadline,
            f"no point ({st.stop})",
        )
    finally:
        run.close()


# ------------------------------------------------------- LNS: DINS, GINS, crossover, ALNS
def _lns_pool(model, incumbent, pool) -> tuple[list, list[str]]:
    """Verify ``incumbent`` and ``pool``; best first, internal (minimisation) objectives.

    Points the verifier rejects are dropped (their reasons are returned); a rejected
    ``incumbent`` raises, since every LNS heuristic improves a feasible point.
    """
    from discopt._relax.lns import PoolSolution
    from discopt.validation.feasibility import verify_point

    sign = -1.0 if _maximize(model) else 1.0
    out: list = []
    dropped: list[str] = []
    x_inc = _to_flat(model, incumbent, "incumbent")
    vr = verify_point(model, x_inc, with_objective=True)
    if not vr.ok or vr.objective is None or not np.isfinite(vr.objective):
        raise ValueError(f"incumbent is not feasible: {vr.reason or 'objective not finite'}")
    out.append(PoolSolution(x=x_inc, obj=sign * float(vr.objective), source="incumbent"))
    for k, p in enumerate(pool or ()):
        x = _to_flat(model, p, f"pool[{k}]")
        vr = verify_point(model, x, with_objective=True)
        if not vr.ok or vr.objective is None or not np.isfinite(vr.objective):
            dropped.append(f"pool[{k}]: {vr.reason or 'objective not finite'}")
            continue
        out.append(PoolSolution(x=x, obj=sign * float(vr.objective), source=f"pool[{k}]"))
    out.sort(key=lambda q: q.obj)
    return out, dropped


def _lns_verified_obj(model, x) -> Optional[float]:
    """The internal objective of ``x`` when ``verify_point`` accepts it, else ``None``."""
    from discopt.validation.feasibility import verify_point

    vr = verify_point(model, np.asarray(x, dtype=np.float64), with_objective=True)
    if not vr.ok or vr.objective is None or not np.isfinite(vr.objective):
        return None
    return (-1.0 if _maximize(model) else 1.0) * float(vr.objective)


def _lns_common(
    name, model, start, incumbent, time_limit, deterministic, options, known
) -> tuple[_Run, Any, Any, Any, int, float, dict]:
    """Shared prologue of the LNS wrappers: run, verified pool, options split."""
    pool_arg = options.pop("pool", None)
    lower_bound = options.pop("lower_bound", None)
    root = options.pop("root", None)
    max_nodes = _count_option(name, options, "max_nodes", 5000)
    minimprove = _real_option(name, options, "minimprove", 0.01)
    if lower_bound is not None and (
        isinstance(lower_bound, (bool, str, bytes)) or np.isnan(float(lower_bound))
    ):
        raise ValueError(f"{name}: lower_bound must be a number, got {lower_bound!r}")
    kw = _known_options(name, options, known)
    run = _Run(model, name, start, time_limit, deterministic, options, need_start=False)
    if run.options:
        run.close()
        raise TypeError(f"{name}: unknown options {sorted(run.options)}")
    return run, pool_arg, lower_bound, root, max_nodes, minimprove, kw


def _lns_solve_one(run, nb, cutoff, max_nodes) -> tuple[Optional[np.ndarray], dict]:
    from discopt._relax.lns import solve_neighborhood

    left = run.remaining()
    tl = 3600.0 if left is None else left
    sub = solve_neighborhood(run.model, nb, cutoff=cutoff, time_limit=tl, max_nodes=max_nodes)
    return sub.x, {"sub_status": sub.status, "sub_nodes": sub.nodes, "sub_wall": sub.wall}


def _lns_lower_bound(model, lower_bound) -> Optional[float]:
    if lower_bound is None:
        return None
    return (-1.0 if _maximize(model) else 1.0) * float(lower_bound)


def _lns_start(run, start, root):
    """The relaxation point (``start``) and the root point (``root``, default ``start``)."""
    if start is not None:
        x_lp = _to_flat(run.model, start, "start")
        run.stats["start"] = "given"
    else:
        x_lp, run.stats["start"] = _relaxation_start(
            run.model, run.evaluator, run.backend, run.deadline
        )
    x_root = x_lp if root is None else _to_flat(run.model, root, "root")
    return x_lp, x_root


def dins(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """DINS, ported from SCIP's ``heur_dins.c`` (Ghosh 2007; #2441 item 7).

    Fixes the binaries on which ``incumbent``, ``start`` (the node's relaxation
    point; default the NLP relaxation) and ``root`` (the root relaxation point;
    default ``start``) agree, and on which the first ``solnum`` ``pool`` points agree
    too; re-bounds each general integer to ``[inc, 2 start - inc]`` (fixed when that
    is narrower than one); adds a Hamming row of radius ``neighborhood_size`` when
    more binaries stay free; and solves the sub-MINLP left with an objective cutoff
    asking for ``minimprove`` of the gap to ``lower_bound`` (model units).

    Options: ``pool`` (feasible points, any order), ``root``, ``lower_bound``,
    ``max_nodes`` (5000), ``minimprove`` (0.01), ``neighborhood_size`` (18),
    ``solnum`` (5), ``min_fixing_rate`` (0.3). ``seed`` is unused. Declines without
    an incumbent, without integers, or when the fixing rate is below the minimum.
    """
    from discopt._relax import lns

    run, pool_arg, lb, root, max_nodes, mi, kw = _lns_common(
        "dins",
        model,
        start,
        incumbent,
        time_limit,
        deterministic,
        options,
        ("neighborhood_size", "solnum", "min_fixing_rate"),
    )
    if incumbent is None:
        return run.declined("DINS needs an incumbent (pass incumbent=)")
    if not _int_mask(model).any():
        return run.declined("the model has no integer variables")
    try:
        pool, dropped = _lns_pool(model, incumbent, pool_arg)
        x_lp, x_root = _lns_start(run, start, root)
        cols = lns.Columns.of(model)
        nb, why = lns.dins_neighborhood(
            cols,
            pool[0].x,
            x_lp,
            x_root,
            pool=[p.x for p in pool],
            nsols_found=len(pool),
            **kw,
        )
        run.stats.update(pool=len(pool), pool_dropped=dropped)
        if nb is None:
            return run.declined(why)
        run.stats.update(
            fixing_rate=nb.fixing_rate,
            n_fixed=nb.n_fixed,
            n_rebounded=nb.n_rebounded,
            hamming=nb.hamming is not None,
        )
        cutoff = lns.cutoff_value(pool[0].obj, _lns_lower_bound(model, lb), mi)
        x, st = _lns_solve_one(run, nb, cutoff, max_nodes)
        run.stats.update(st)
    except BaseException:
        run.close()
        raise
    return run.finish(x, "no improving point in the neighbourhood")


def gins(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """GINS, ported from SCIP's ``heur_gins.c`` (#2441 item 7).

    Picks a centre column among a few random ones by its *potential* (the
    objective's first-order change from ``root`` to ``incumbent`` over the centre's
    neighbourhood), fixes every integer column further than ``max_distance`` from
    it in the variable-constraint graph to ``incumbent``, and solves the sub-MINLP
    left with an objective cutoff. With ``rolling`` (SCIP's default) it moves the
    centre outward and solves again after each improvement, until the horizon has
    covered ``0.4`` of the integer columns. ``root`` defaults to ``start`` (default:
    the NLP relaxation).

    Options: ``pool``, ``root``, ``lower_bound``, ``max_nodes`` (5000),
    ``minimprove`` (0.01), ``max_distance`` (3), ``min_fixing_rate`` (0.66),
    ``rolling`` (True). ``seed`` offsets SCIP's random seed (71).
    """
    from discopt._relax import lns

    run, pool_arg, lb, root, max_nodes, mi, kw = _lns_common(
        "gins",
        model,
        start,
        incumbent,
        time_limit,
        deterministic,
        options,
        ("max_distance", "min_fixing_rate", "rolling"),
    )
    rolling_on = bool(kw.pop("rolling", True))
    if incumbent is None:
        return run.declined("GINS needs an incumbent (pass incumbent=)")
    if not _int_mask(model).any():
        return run.declined("the model has no integer variables")
    best: Optional[np.ndarray] = None
    try:
        pool, dropped = _lns_pool(model, incumbent, pool_arg)
        x_lp, x_root = _lns_start(run, start, root)
        cols = lns.Columns.of(model)
        graph = lns.VariableGraph.of(model, run.evaluator)
        state = lns.GinsState(rng=np.random.default_rng(lns.GINS_RANDSEED + int(seed)))
        x_inc, inc = pool[0].x, pool[0].obj
        rh = None
        subs: list[dict] = []
        lbi = _lns_lower_bound(model, lb)
        while True:
            grad = np.asarray(run.evaluator.evaluate_gradient(x_inc), dtype=np.float64)
            nb, why, rh = lns.gins_neighborhood(
                graph, cols, x_inc, x_root, grad, state=state, rolling=rh, **kw
            )
            if nb is None:
                if not subs:
                    return run.declined(why)
                break
            cutoff = lns.cutoff_value(inc, lbi, mi)
            x, st = _lns_solve_one(run, nb, cutoff, max_nodes)
            st["fixing_rate"] = nb.fixing_rate
            subs.append(st)
            obj = _lns_verified_obj(model, x) if x is not None else None
            if obj is None or not obj < inc:
                break
            best, x_inc, inc = x, x, obj
            left = run.remaining()
            if not rolling_on or rh is None or not rh.run_again(cols.n_int):
                break
            if left is not None and left <= 0.0:
                break
        run.stats.update(pool=len(pool), pool_dropped=dropped, sub_solves=subs)
    except BaseException:
        run.close()
        raise
    return run.finish(best, "no improving point in the neighbourhood")


def crossover(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Crossover, ported from SCIP's ``heur_crossover.c`` (Rothberg 2007; #2441 item 7).

    Fixes the integer columns on which ``nusedsols`` (3) feasible points agree (the
    best three of ``incumbent`` + ``pool``) and solves the sub-MINLP left with an
    objective cutoff. Declines with fewer than ``nusedsols`` distinct feasible points
    or when they agree on less than ``min_fixing_rate`` (0.666) of the integers.

    Options: ``pool`` (required in practice), ``lower_bound``, ``max_nodes`` (5000),
    ``minimprove`` (0.01), ``nusedsols`` (3), ``min_fixing_rate``,
    ``randomization`` (True). ``start`` and ``seed`` are unused.
    """
    from discopt._relax import lns

    run, pool_arg, lb, _root, max_nodes, mi, kw = _lns_common(
        "crossover",
        model,
        start,
        incumbent,
        time_limit,
        deterministic,
        options,
        ("nusedsols", "min_fixing_rate", "randomization"),
    )
    if incumbent is None:
        return run.declined("crossover needs an incumbent (pass incumbent=)")
    if not _int_mask(model).any():
        return run.declined("the model has no integer variables")
    try:
        pool, dropped = _lns_pool(model, incumbent, pool_arg)
        cols = lns.Columns.of(model)
        nb, why, sel = lns.crossover_neighborhood(cols, pool, **kw)
        run.stats.update(pool=len(pool), pool_dropped=dropped, selected=sel)
        if nb is None:
            return run.declined(why)
        run.stats.update(fixing_rate=nb.fixing_rate, n_fixed=nb.n_fixed)
        cutoff = lns.cutoff_value(pool[0].obj, _lns_lower_bound(model, lb), mi)
        x, st = _lns_solve_one(run, nb, cutoff, max_nodes)
        run.stats.update(st)
    except BaseException:
        run.close()
        raise
    return run.finish(x, "no improving point in the neighbourhood")


def integer_neighborhood(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Search integer assignments near ``incumbent``, never trying one twice.

    Alternates a linearized MILP in a growing distance ball, with every visited
    assignment excluded, and one-integer changes and binary exchanges ranked by the
    fixed-integer NLP's reduced costs
    (:mod:`discopt._relax.integer_neighborhood`). Each assignment is completed by one
    sub-NLP. Stops at ``max_work`` units (default 500; one MILP or one assignment
    each), at ``time_limit``, or when nothing new is left to try. ``Model.solve`` does
    not run it; use it on a solve that stopped on its time limit::

        r = m.solve(time_limit=30)
        h = heuristics.integer_neighborhood(m, incumbent=r, time_limit=30)
        if h.status == "found":
            r = m.solve(time_limit=30, initial_solution=h.x)

    See ``docs/notebooks/integer_neighborhood.ipynb``.

    ``start`` and ``seed`` are unused. Declines without an incumbent or integers.
    ``stats`` holds the work done and the counts of MILPs, sub-NLPs, verified
    completions, improvements, revisits and distinct assignments.
    """
    max_work = _count_option("integer_neighborhood", options, "max_work", 500)
    run = _Run(
        model, "integer_neighborhood", None, time_limit, deterministic, options, need_start=False
    )
    if run.options:
        run.close()
        raise TypeError(f"integer_neighborhood: unknown options {sorted(run.options)}")
    if incumbent is None:
        return run.declined("the integer neighbourhood search needs an incumbent (incumbent=)")
    if not _int_mask(model).any():
        return run.declined("the model has no integer variables")
    from discopt._relax.integer_neighborhood import IntegerNeighborhoodSearch

    try:
        pool, _ = _lns_pool(model, incumbent, None)
        search = IntegerNeighborhoodSearch(
            model, run.evaluator, backend=run.backend, deterministic=deterministic
        )
        if search.declined:
            return run.declined("the model is too large for the linearized MILP")
        got, used = search.run(
            pool[0].x,
            pool[0].obj,
            verify=lambda x: _lns_verified_obj(model, x),
            work=max_work,
            deadline=float("inf") if run.deadline is None else run.deadline,
        )
        run.stats.update(search.stats, work=used, assignments=len(search.seen))
    except BaseException:
        run.close()
        raise
    return run.finish(None if got is None else got[0], "no better assignment nearby")


def alns(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Adaptive LNS, ported from SCIP's ``heur_alns.c`` (Hendel 2022; #2441 item 7).

    Runs ``calls`` (default 6) ALNS steps: a bandit picks an arm (RENS, RINS, local
    branching, crossover, DINS, GINS), its fixings are completed or trimmed to the
    arm's adaptive target fixing rate, the sub-MINLP is solved with an objective
    cutoff, and the reward (verified improvement, closed gap, effort) updates the
    bandit. An improvement becomes the incumbent of the next step.

    Options: ``pool``, ``root``, ``lower_bound``, ``minimprove`` (0.01), ``calls``,
    ``arms`` (a subset of the six), ``bandit`` (``"i"`` Exp.3-IX, the default;
    ``"e"`` Exp.3, ``"u"`` UCB, ``"g"`` epsilon-greedy), ``step_time`` (wall per
    sub-solve; default an equal share of what is left). ``seed`` offsets SCIP's 113.
    ``stats["steps"]`` lists each step's arm, status, reward and fixing rate.
    """
    from discopt._relax import lns

    calls = _count_option("alns", options, "calls", 6)
    run, pool_arg, lb, root, _max_nodes, mi, kw = _lns_common(
        "alns",
        model,
        start,
        incumbent,
        time_limit,
        deterministic,
        options,
        ("arms", "bandit", "step_time"),
    )
    if incumbent is None:
        return run.declined("ALNS needs an incumbent (pass incumbent=)")
    if not _int_mask(model).any():
        return run.declined("the model has no integer variables")
    best: Optional[np.ndarray] = None
    try:
        pool, dropped = _lns_pool(model, incumbent, pool_arg)
        x_lp, x_root = _lns_start(run, start, root)
        cols = lns.Columns.of(model)
        al = lns.Alns(
            kw.get("arms", lns.ALNS_ARMS),
            bandit=kw.get("bandit", "i"),
            seed=lns.ALNS_SEED + int(seed),
        )
        al.minimprove = mi
        ctx = lns.LnsContext(
            model=model,
            cols=cols,
            pool=pool,
            x_lp=x_lp,
            x_root=x_root,
            lower_bound=_lns_lower_bound(model, lb),
            nodes=0,
            graph=lns.VariableGraph.of(model, run.evaluator),
            nsols_found=len(pool),
        )
        steps: list[dict] = []
        for k in range(calls):
            left = run.remaining()
            if left is not None and left <= 0.0:
                break
            ctx.obj_grad = np.asarray(run.evaluator.evaluate_gradient(ctx.x_inc), dtype=np.float64)
            share = kw.get("step_time")
            tl = (
                float(share)
                if share is not None
                else (3600.0 if left is None else left / max(calls - k, 1))
            )
            if left is not None:
                tl = min(tl, left)
            stp = al.step(ctx, time_limit=tl, is_better=lambda x: _lns_verified_obj(model, x))
            rec: dict = {
                "arm": stp.arm,
                "status": stp.status,
                "reward": stp.reward,
                "improved": stp.improved,
            }
            if stp.reason:
                rec["reason"] = stp.reason
            if stp.nb is not None:
                rec["fixing_rate"] = stp.nb.fixing_rate
            if stp.sub is not None:
                rec["nodes"] = stp.sub.nodes
            steps.append(rec)
            if stp.improved and stp.sub is not None and stp.sub.x is not None:
                obj = _lns_verified_obj(model, stp.sub.x)
                if obj is not None:
                    best = stp.sub.x
                    pool.insert(0, lns.PoolSolution(x=best, obj=obj, source=f"alns:{stp.arm}"))
            if stp.nb is None and stp.sub is None:
                break
        run.stats.update(
            pool=len(pool),
            pool_dropped=dropped,
            steps=steps,
            bandit_probabilities=al.bandit.probabilities().tolist(),
        )
    except BaseException:
        run.close()
        raise
    return run.finish(best, "no improving point in any neighbourhood")


def mpec(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """The MPEC heuristic for binary MINLP, ported from SCIP's ``heur_mpec.c`` (#2441 item 5).

    Each binary ``z`` becomes a continuous ``z in [0, 1]`` with Scholtes's
    regularization ``z (1 - z) <= theta`` of the complementarity ``z (1 - z) = 0``
    (Schewe and Schmidt 2019). Regularized NLPs are solved from ``start`` (default the
    NLP relaxation's solution) with ``theta = 0.125`` halved after every feasible solve;
    a failed solve re-starts the binaries at the opposite of their rounding, then fixes
    the violating ones there, then gives up. Once the binaries are within 1e-3 of
    integral their rounding is fixed and the continuous columns re-solved (sub-NLP).
    Every point goes through the shared verification gate; the best verified one is
    returned. ``incumbent`` sets SCIP's objective cutoff (1% better than it). Declines a
    model with a free general integer, with no free binary, or with SOS constraints.
    ``seed`` is unused (the method is deterministic).

    Options (SCIP's names): ``init_theta``, ``sigma``, ``max_iter``, ``max_nlp_iter``,
    ``subnlp_trigger``, ``max_nlp_cost``. ``stats``: ``n_binaries``, ``iterations``,
    ``nlp_solves``, ``nlp_iterations``, ``reinits``, ``fixings``, ``unfixings``,
    ``subnlp_calls``, ``polish_nlps``, ``candidates``, ``theta`` (the last one solved),
    ``cost_per_iteration``, ``cost_left``, ``cutoff``, ``stop`` and ``trace`` (per
    iteration: theta, NLP status, largest binary and regularization violation, event).
    """
    from discopt._relax.mpec_heuristic import MpecStats
    from discopt._relax.mpec_heuristic import mpec as _mpec

    known = (
        "init_theta",
        "sigma",
        "max_iter",
        "max_nlp_iter",
        "subnlp_trigger",
        "max_nlp_cost",
    )
    kw = _known_options("mpec", options, known)
    run = _Run(model, "mpec", start, time_limit, deterministic, options)
    if run.options:
        run.close()
        raise TypeError(f"mpec: unknown options {sorted(run.options)}")
    inc_obj = None
    if incumbent is not None:
        from discopt.validation.feasibility import verify_point

        vr = verify_point(model, _to_flat(model, incumbent, "incumbent"), with_objective=True)
        if vr.ok and vr.objective is not None and np.isfinite(vr.objective):
            inc_obj = -float(vr.objective) if _maximize(model) else float(vr.objective)
    st = MpecStats()
    deadline = run.deadline if run.deadline is not None else float("inf")
    cands: list[np.ndarray] = []
    try:
        for cand in _mpec(
            model,
            deadline,
            evaluator=run.evaluator,
            backend=run.backend,
            x_start=run.x0(),
            incumbent_obj=inc_obj,
            stats=st,
            **kw,
        ):
            cands.append(cand)
    finally:
        run.stats.update(
            n_binaries=st.n_binaries,
            iterations=st.iterations,
            nlp_solves=st.nlp_solves,
            nlp_iterations=st.nlp_iterations,
            reinits=st.reinits,
            fixings=st.fixings,
            unfixings=st.unfixings,
            subnlp_calls=st.subnlp_calls,
            polish_nlps=st.polish_nlps,
            candidates=len(cands),
            theta=st.theta,
            cost_per_iteration=st.cost_per_iteration,
            cost_left=st.cost_left,
            cutoff=st.cutoff,
            stop=st.stop,
            trace=list(st.trace),
        )
    if st.stop.startswith("declined: "):
        return run.declined(st.stop[len("declined: ") :])
    try:
        best: Optional[HeuristicResult] = None
        sign = -1.0 if _maximize(model) else 1.0
        for cand in cands:
            res = _finish(model, "mpec", cand, run.t0, run.stats, run.deadline)
            if res.status != "found" or res.objective is None:
                continue
            if best is None or sign * res.objective < sign * best.objective:  # type: ignore[operator]
                best = res
        if best is not None:
            return best
        return _finish(
            model,
            "mpec",
            cands[-1] if cands else None,
            run.t0,
            run.stats,
            run.deadline,
            f"no point ({st.stop})",
        )
    finally:
        run.close()


def consensus_multistart(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """Constraint-consensus multistart, ported from SCIP's ``heur_multistart.c``
    (#2441 item 6).

    Samples ``n_rnd_points`` (100) points in the box (FBBT-tightened first; columns
    with an infinite bound sampled within ``max_bound_size``), moves each toward
    feasibility with constraint-consensus steps (Chinneck 2004: every violated row
    proposes the Newton step onto its linearisation, the proposals are averaged),
    keeps the points whose remaining violation is not far below the geometric mean,
    clusters them greedily (relative distance ``max_rel_dist``, at most
    ``max_n_cluster`` clusters) and solves one sub-NLP from each cluster's mean.
    Every point goes through the shared verification gate; the best verified one is
    returned. Like SCIP (``only_nlps``) it declines a model with integer variables
    unless ``only_nlps=False``. ``incumbent`` enables SCIP's sampling filter (keep a
    point only when its objective is within 0.95 of the incumbent's); ``start`` is
    unused; ``seed`` offsets SCIP's random seed 131.

    Options (SCIP's names): ``n_rnd_points``, ``max_bound_size``, ``max_iter``,
    ``min_impr_fac``, ``min_impr_iter``, ``max_rel_dist``, ``grad_limit``,
    ``max_n_cluster``, ``only_nlps``, and ``propagate``. ``stats``: ``sampled``,
    ``draws``, ``improved``, ``consensus_steps``, ``grad_cost``,
    ``feasible_before_consensus``, ``feasible_after_consensus``, ``useful``,
    ``clusters``, ``cluster_sizes``, ``nlp_solves``, ``candidates`` and ``stop``.
    """
    from discopt._relax.consensus_multistart import RANDSEED, MultistartStats
    from discopt._relax.consensus_multistart import consensus_multistart as _cms

    known = (
        "n_rnd_points",
        "max_bound_size",
        "max_iter",
        "min_impr_fac",
        "min_impr_iter",
        "max_rel_dist",
        "grad_limit",
        "max_n_cluster",
        "only_nlps",
        "propagate",
    )
    kw = _known_options("consensus_multistart", options, known)
    run = _Run(model, "consensus_multistart", start, time_limit, deterministic, options, False)
    if run.options:
        run.close()
        raise TypeError(f"consensus_multistart: unknown options {sorted(run.options)}")
    if kw.get("only_nlps", True) and _int_mask(model).any():
        return run.declined("consensus_multistart is for models without integer variables")
    inc_obj = None
    if incumbent is not None:
        inc_obj = float(run.evaluator.evaluate_objective(_to_flat(model, incumbent, "incumbent")))
    st = MultistartStats()
    deadline = run.deadline if run.deadline is not None else float("inf")
    cands: list[np.ndarray] = []
    try:
        for cand in _cms(
            model,
            deadline,
            evaluator=run.evaluator,
            backend=run.backend,
            incumbent_obj=inc_obj,
            seed=RANDSEED + int(seed),
            stats=st,
            **kw,
        ):
            cands.append(cand)
    finally:
        run.stats.update(
            sampled=st.sampled,
            draws=st.draws,
            improved=st.improved,
            consensus_steps=st.consensus_steps,
            grad_cost=st.grad_cost,
            feasible_before_consensus=sum(1 for f in st.minfeas_before if f >= -1e-6),
            feasible_after_consensus=st.feasible_after_consensus,
            useful=st.useful,
            clusters=st.clusters,
            cluster_sizes=list(st.cluster_sizes),
            nlp_solves=st.nlp_solves,
            candidates=len(cands),
            stop=st.stop,
        )
    sign = -1.0 if _maximize(model) else 1.0
    try:
        best: Optional[HeuristicResult] = None
        best_obj = 0.0
        for cand in cands:
            res = _finish(model, "consensus_multistart", cand, run.t0, run.stats, run.deadline)
            if res.status != "found" or res.objective is None:
                continue
            if best is None or sign * res.objective < sign * best_obj:
                best, best_obj = res, float(res.objective)
        if best is not None:
            return best
        return _finish(
            model,
            "consensus_multistart",
            cands[-1] if cands else None,
            run.t0,
            run.stats,
            run.deadline,
            f"no point ({st.stop})",
        )
    finally:
        run.close()


# ------------------------------------------------------------ early root pass
def early_primal(
    model,
    *,
    start=None,
    incumbent=None,
    time_limit: Optional[float] = None,
    deterministic: bool = False,
    seed: int = 0,
    **options,
) -> HeuristicResult:
    """The cheap root pass ``Model.solve`` runs before its setup phases (#2471).

    Trivial and lock points, Feasibility Jump, and the clique and
    shift-and-propagate fix-and-propagate dives over the model's linear rows, each
    candidate polished by a sub-NLP with the integers fixed when it does not verify
    as is. Declines on a model whose rows are all linear and whose objective is
    linear or has no integer column (the LP/MILP/QP routes have their own
    heuristics). ``time_limit`` defaults to the pass's in-solve budget for a 30 s
    solve. ``start``, ``incumbent`` and ``seed`` are unused.

    ``deterministic`` is accepted for the shared signature and has no effect: the
    pass's candidates and polish are bounded by its wall budget, so its result can
    depend on machine speed. ``Model.solve(deterministic=True)`` does not run it.
    """
    from discopt import _early_primal as _ep

    t0 = time.perf_counter()
    if options:
        raise TypeError(f"early_primal got unexpected options {sorted(options)}")
    tl = _ep.budget_seconds(30.0) if time_limit is None else float(time_limit)
    deadline = cast(float, _deadline(tl))
    out = _ep.run(model, deadline=deadline, maximize=_maximize(model))
    stats = {} if out is None else {"source": out.source}
    return _finish(
        model,
        "early_primal",
        None if out is None else out.x,
        t0,
        stats,
        deadline,
        reason_if_none="no candidate verified (or the model's rows and objective are linear)",
    )


_REGISTRY: dict[str, Callable[..., HeuristicResult]] = {
    "subnlp": subnlp,
    "fractional_diving": fractional_diving,
    "objective_diving": objective_diving,
    "rins": rins,
    "local_branching": local_branching,
    "round_and_fix": round_and_fix,
    "integer_local_search": integer_local_search,
    "integer_neighborhood": integer_neighborhood,
    "continuous_multistart": continuous_multistart,
    "feasibility_jump": feasibility_jump,
    "trivial_points": trivial_points,
    "linear_shift_repair": linear_shift_repair,
    "undercover": undercover,
    "nonconvex_pump": nonconvex_pump,
    "linear_rounding": linear_rounding,
    "oa_rounding": oa_rounding,
    "lp_feasibility_pump": lp_feasibility_pump,
    "locks": locks,
    "rens": rens,
    "nlp_diving": nlp_diving,
    "dins": dins,
    "gins": gins,
    "crossover": crossover,
    "alns": alns,
    "mpec": mpec,
    "consensus_multistart": consensus_multistart,
    "early_primal": early_primal,
    "nl_dive": nl_dive,
    "lp_dive": lp_dive,
    "feasibility_nlp": feasibility_nlp,
}


def _restoring_tuning(fn: Callable[..., HeuristicResult]) -> Callable[..., HeuristicResult]:
    """``fn`` with the ambient :class:`~discopt.solver_tuning.SolverTuning` restored
    when it returns or raises.

    ``_Run`` publishes ``deterministic=True`` for a deterministic call and resets it
    in ``finish``/``close``; a heuristic that raised in between left it published for
    the rest of the process (#2469: the heuristics-first phase catches a heuristic's
    exception and goes on, and every later solve in that process then ran with
    ``deterministic=True``).
    """
    import functools

    from discopt import solver_tuning

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> HeuristicResult:
        token = solver_tuning._current.set(solver_tuning._current.get())
        try:
            return fn(*args, **kwargs)
        finally:
            solver_tuning._current.reset(token)

    return wrapper


def _standalone_deadline(fn: Callable[..., HeuristicResult]) -> Callable[..., HeuristicResult]:
    """``fn`` with its ``time_limit`` standing in for the solve deadline it lacks (#2504).

    Inside ``solve_model`` the passes a heuristic reaches stop at the solve's
    deadline: node FBBT's nonlinear pass and the other pre-solve passes read
    ``model._solve_deadline``, and every primal-heuristic NLP is stopped at the
    role-1 deadline (:mod:`discopt.solvers._nlp_hard_stop`). A standalone call has
    neither, so those passes ran unbounded whatever ``time_limit`` said. Measured on
    watercontamination0202 at ``time_limit=10``: ``integer_local_search`` returned
    after 46 s, 38 s of it in one node-FBBT pass inside the repair ``subnlp``.

    A call outside a solve (no role-1 deadline is live) with a ``time_limit`` is its
    own solve: for the call's duration ``model._solve_deadline`` is the call's
    deadline and the NLP hard stop is armed at it. Both are restored on return or
    raise. A call inside a solve is passed through untouched, so the solve's own
    deadlines, and the default path, are unchanged. A pass stopped early yields a
    looser box (#2431), never an unsound one, and a stopped NLP yields no point.
    """
    import functools

    from discopt.solver_tuning import ROLE1_DEADLINE
    from discopt.solvers._nlp_hard_stop import NLP_HARD_DEADLINE

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> HeuristicResult:
        time_limit = kwargs.get("time_limit")
        if time_limit is None or ROLE1_DEADLINE.get() is not None:
            return fn(*args, **kwargs)
        model = args[0] if args else kwargs["model"]
        deadline = _deadline(time_limit)
        assert deadline is not None  # time_limit is not None here
        had = "_solve_deadline" in model.__dict__
        prev = model.__dict__.get("_solve_deadline")
        model._solve_deadline = deadline
        armed = NLP_HARD_DEADLINE.get()
        stop = NLP_HARD_DEADLINE.set(deadline if armed is None else min(armed, deadline))
        try:
            return fn(*args, **kwargs)
        finally:
            NLP_HARD_DEADLINE.reset(stop)
            if had:
                model._solve_deadline = prev
            else:
                model.__dict__.pop("_solve_deadline", None)

    return wrapper


def _start_budget_guard(fn: Callable[..., HeuristicResult]) -> Callable[..., HeuristicResult]:
    """``fn`` returning the ``time_limit`` result :meth:`_Run.x0` raised when the
    start it prepared used the whole ``time_limit`` (#2504)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> HeuristicResult:
        try:
            return fn(*args, **kwargs)
        except _StartSpentBudget as stop:
            return stop.result

    return wrapper


for _name, _fn in list(_REGISTRY.items()):
    _REGISTRY[_name] = globals()[_name] = _restoring_tuning(
        _standalone_deadline(_start_budget_guard(_fn))
    )
del _name, _fn


def available() -> dict[str, Callable[..., HeuristicResult]]:
    """Name -> function for every standalone heuristic in this module."""
    return dict(_REGISTRY)
