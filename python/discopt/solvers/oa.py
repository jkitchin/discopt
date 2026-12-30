"""General-purpose Outer Approximation (OA) solver for MINLP.

Implements the Duran-Grossmann (1986) / Fletcher-Leyffer (1994) algorithm
with extensions for feasibility cuts, equality relaxation, and ECP mode.

Decomposes MINLP into alternating NLP subproblems (with fixed integers)
and MILP master problems (with accumulated linearization cuts).

The convex-case OA guarantee applies when the minimization objective is
convex, nonlinear inequalities are written in their convex orientation, and
equalities are affine. Nonlinear equalities such as process equations make the
model nonconvex for OA purposes; equality relaxation is a robustness heuristic
and must not be read as restoring the convex-case convergence guarantee.

References:
    Duran & Grossmann, Math. Prog. 36, 1986. DOI: 10.1007/BF02592064
    Fletcher & Leyffer, Math. Prog. 66, 1994. DOI: 10.1007/BF01581153
    Viswanathan & Grossmann, C&CE 14(7), 1990. DOI: 10.1016/0098-1354(90)87085-4
    Westerlund & Pettersson, C&CE 19(S1), 1995. DOI: 10.1016/0098-1354(95)00164-W
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
import math
import os
import time
import warnings
from collections import Counter, OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional, Union, cast

import numpy as np
import scipy.sparse as sp

from discopt import _setup_clock
from discopt._openmp_guard import OpenMPRuntimeConflictError
from discopt._relax._numeric import row_bound_excess
from discopt._relax.separable_rows import SeparableRowEpigraph, separable_rows_enabled
from discopt._structure_memo import structure_memo
from discopt._work_budget import WorkBudget
from discopt.modeling.core import (
    Constant,
    Constraint,
    Model,
    ObjectiveSense,
    SolveResult,
    VarType,
)
from discopt.solvers import pounce_incumbent_options, pounce_option_defaults
from discopt.solvers._gap import (
    GAP_ABS_TOL,
    bound_inversion_tolerance,
    master_gap_tolerance,
    optimality_gap,
    requested_abs_gap,
    requested_abs_gap_scope,
)
from discopt.solvers._gap import (
    reported_gap as _reported_gap,
)
from discopt.solvers.mip_nlp_candidates import FixedNLPCandidate, FixedNLPCandidateManager
from discopt.solvers.mip_nlp_options import (
    FP_OPTION_KEYS,
    GOA_AMP_ONLY_OPTION_KEYS,
    GOA_AMP_OPTION_DEFAULTS,
    MIPNLPShotConfig,
)

if TYPE_CHECKING:
    from discopt._relax.nlp_evaluator import NLPEvaluator
    from discopt._relax.separable_epigraph import SeparableEpigraph
    from discopt._relax.soc_outer import SocOuterBlock
    from discopt.solvers import MILPResult, SolveStatus

logger = logging.getLogger(__name__)

#: While OA holds no incumbent, the fraction of the remaining budget the master
#: MILP is allowed to consume (#1062). OA's product with no incumbent is nothing
#: at all, and the master is entitled to stop at its own time limit and still
#: return a perfectly good integer assignment — but the fixed-integer NLP that
#: turns that assignment into an incumbent runs *after* the candidate loop's
#: ``elapsed >= time_limit`` check. Handing the master 100% of the budget
#: therefore makes OA discard the answer it is holding. Measured on ``rsyn0840m``
#: at 60 s: master 60.34 s (100% of the solve), fixed-NLP calls 0, obj None —
#: against ``rsyn0805m`` on the same route, whose master takes 0.14 s and which
#: reaches a proved optimum in 1.2 s.
_MASTER_NO_INCUMBENT_BUDGET_FRAC = 0.9


def _master_time_budget(
    remaining: float,
    *,
    has_incumbent: bool,
    checkin_remaining: Optional[float] = None,
) -> float:
    """Time limit for one master MILP solve, reserving room for the fixed NLP.

    Once an incumbent exists OA has something to return, so the master may use
    everything that is left. Until then it may not, or a master that exhausts
    the budget leaves OA reporting ``status=unknown, obj=None`` while a usable
    integer assignment sits in ``master_result.x``.

    The reserve is a *fraction* rather than a constant so it never starves as
    the budget shrinks, and it is a no-op whenever the master finishes early —
    which is the common case. Stopping the master early costs only master
    optimality, not soundness: a MILP master truncated at its time limit still
    yields a valid dual bound for a relaxation of the MINLP.

    ``checkin_remaining`` is the caller's *soft* deadline: seconds from now by
    which the OA loop must return control to the top of the iteration, where the
    ``termination_hook`` runs. Without it a caller that budgets OA by progress
    cannot act, because the budget it granted is exactly what the first master
    expands to fill -- measured on ``rsyn0840m`` at a 60 s route budget, the
    master ran to ~55 s and the hook's second call arrived too late to leave the
    caller's fallback anything to work with (#1066). This is not the per-iteration
    master cap falsified in ``docs/dev/performance-plan.md`` §22.2: that one
    shrank *every* master to force more rounds and produced weaker bounds; this
    truncates at most the one master that would cross the caller's deadline.
    """
    budget = remaining
    if not has_incumbent and math.isfinite(remaining) and remaining > 0.0:
        budget = remaining * _MASTER_NO_INCUMBENT_BUDGET_FRAC
    if (
        checkin_remaining is not None
        and math.isfinite(checkin_remaining)
        and checkin_remaining > 0.0
    ):
        budget = min(budget, float(checkin_remaining))
    return budget


_INIT_STRATEGIES = frozenset({"rNLP", "initial_binary", "max_binary", "fp"})
_REGULARIZATION_MODES = {
    "level_l1": "level_L1",
    "level_l2": "level_L2",
    "level_linfinity": "level_L_infinity",
    "level_l_infinity": "level_L_infinity",
    "level_linf": "level_L_infinity",
    "level_l_inf": "level_L_infinity",
    "grad_lag": "grad_lag",
    "hess_lag": "hess_lag",
    "hess_only_lag": "hess_only_lag",
    "sqp_lag": "sqp_lag",
}
_DERIVATIVE_REGULARIZATION_MODES = frozenset({"grad_lag", "hess_lag", "hess_only_lag", "sqp_lag"})
_HESSIAN_REGULARIZATION_MODES = frozenset({"hess_lag", "hess_only_lag"})
_QP_REGULARIZATION_MODES = frozenset({"level_L2", "hess_lag", "hess_only_lag", "sqp_lag"})
_LINEAR_REGULARIZATION_MODES = frozenset({"level_L1", "level_L_infinity", "grad_lag"})
_FEASIBILITY_NORMS = {
    "l1": "L1",
    "l2": "L2",
    "linfinity": "L_infinity",
    "l_infinity": "L_infinity",
    "l-inf": "L_infinity",
    "l_inf": "L_infinity",
}
_START_BOUND_CLIP = 1e8
_CUT_SOURCE_ORDER = (
    "oa",
    "ecp",
    "initial_poa",
    "relaxation_phase",
    "objective",
    "objective_rootsearch",
    "reduction",
    "esh",
    "feasibility",
    "integer",
    "external",
)
_INITIAL_POA_PHASES = frozenset({"auto", "initial"})
_PERIODIC_RELAXATION_PHASES = frozenset({"periodic"})
_SHOT_MASTER_FEATURE_BACKEND = "gurobi"


def _highs_master_confirm_on_demand_enabled() -> bool:
    """``DISCOPT_OA_MASTER_CONFIRM_ON_DEMAND`` opt-out (default ON, #1658).

    The HiGHS master's bound is held against a second, presolve-free HiGHS solve
    before it may be certified (#1634). OA certifies a master bound only when it
    closes the gap, and between closes the bound is progress telemetry. With
    this on, the main loop asks for that cross-solve only on a master whose
    bound would close the gap or close at least half of the remaining certified
    gap (:func:`_master_bound_confirmed`); every other master's bound is recorded
    as heuristic, never certified. Certificates are therefore exactly as
    guarded as before, and the published bound at a non-converged exit is
    within a factor of two (in gap) of the best bound HiGHS reported.

    Measured on the n=20 cardinality-constrained portfolio of #1658 (OA called
    directly, ``time_limit=60``): the cross-solves were 11.0 of 22.0 s of master
    time on the perspective model (51 masters) and 30.1 of 58.3 s on big-M (61
    masters, uncertified at 60 s). ``=0`` cross-checks every master again.
    """
    return os.environ.get("DISCOPT_OA_MASTER_CONFIRM_ON_DEMAND", "1").strip() != "0"


def _master_bound_confirmed(master_result) -> bool:
    """False only for a master whose #1634 cross-solve was skipped on request.

    A backend that never runs the cross-solve (the in-house engine, Gurobi) is
    not marked and reads True, which is what it read before #1658.
    """
    diag = (getattr(master_result, "callback_stats", None) or {}).get("presolve_cross_check")
    return not (isinstance(diag, dict) and diag.get("confirmed") is False)


def _normalize_optional_hook(name: str, hook: Any) -> Any:
    if hook is not None and not callable(hook):
        raise ValueError(f"{name} must be callable or None, got {type(hook).__name__}.")
    return hook


def _validate_hook_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}.")
    return bool(value)


def _finite_hook_float(name: str, value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}.") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def _external_hook_items(value: Any, *, hook_name: str, item_name: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [value]
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(
            f"{hook_name} must return None or an iterable of {item_name} payloads."
        ) from exc


def _validate_external_primal_candidates(
    value: Any,
    *,
    n_vars: int,
    hook_name: str = "external_primal_candidate_hook",
) -> list[dict[str, object]]:
    if value is None:
        return []
    items: list[Any]
    if isinstance(value, Mapping):
        items = [value]
    else:
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            items = _external_hook_items(value, hook_name=hook_name, item_name="candidate")
        else:
            if arr.ndim == 1 and arr.size == 0:
                return []
            if arr.ndim == 1:
                items = [arr]
            elif arr.ndim == 2:
                items = [row for row in arr]
            else:
                raise ValueError(
                    f"{hook_name} returned candidate array with {arr.ndim} dimensions; "
                    "expected a 1-D point or 2-D point matrix."
                )

    out: list[dict[str, object]] = []
    for idx, item in enumerate(items):
        if isinstance(item, Mapping):
            if "point" not in item:
                raise ValueError(f"{hook_name} candidate {idx} must include a 'point' entry.")
            raw_point = item["point"]
            objective = item.get("objective")
            provider = item.get("provider")
            nlp_source = item.get("nlp_source", "active")
        else:
            raw_point = item
            objective = None
            provider = None
            nlp_source = "active"

        point = np.asarray(raw_point, dtype=np.float64).reshape(-1)
        if point.shape != (int(n_vars),):
            raise ValueError(
                f"{hook_name} candidate {idx} point has length {point.size}; "
                f"expected {int(n_vars)}."
            )
        if not np.all(np.isfinite(point)):
            raise ValueError(f"{hook_name} candidate {idx} point must contain only finite values.")
        payload: dict[str, object] = {
            "point": point.copy(),
            "source": "external",
            "nlp_source": str(nlp_source),
        }
        if objective is not None:
            payload["objective"] = _finite_hook_float(
                f"{hook_name} candidate {idx} objective",
                objective,
            )
        if provider is not None:
            payload["provider"] = str(provider)
        out.append(payload)
    return out


def _validate_external_hyperplanes(
    value: Any,
    *,
    n_vars: int,
    hook_name: str = "external_hyperplane_hook",
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for idx, item in enumerate(
        _external_hook_items(value, hook_name=hook_name, item_name="hyperplane")
    ):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"{hook_name} hyperplane {idx} must be a dict with coefficients and rhs."
            )
        coeffs_raw = item.get("coefficients", item.get("coeffs"))
        if coeffs_raw is None:
            raise ValueError(
                f"{hook_name} hyperplane {idx} must include 'coefficients' or 'coeffs'."
            )
        if "rhs" not in item:
            raise ValueError(f"{hook_name} hyperplane {idx} must include 'rhs'.")
        coeffs = np.asarray(coeffs_raw, dtype=np.float64).reshape(-1)
        if coeffs.shape != (int(n_vars),):
            raise ValueError(
                f"{hook_name} hyperplane {idx} has {coeffs.size} coefficients; "
                f"expected {int(n_vars)}."
            )
        if not np.all(np.isfinite(coeffs)):
            raise ValueError(
                f"{hook_name} hyperplane {idx} coefficients must contain only finite values."
            )
        if np.linalg.norm(coeffs) < 1e-12:
            raise ValueError(f"{hook_name} hyperplane {idx} coefficients must be nonzero.")
        rhs = _finite_hook_float(f"{hook_name} hyperplane {idx} rhs", item["rhs"])
        support = None
        if item.get("supporting_point") is not None:
            support = np.asarray(item["supporting_point"], dtype=np.float64).reshape(-1)
            if support.shape != (int(n_vars),):
                raise ValueError(
                    f"{hook_name} hyperplane {idx} supporting_point has length "
                    f"{support.size}; expected {int(n_vars)}."
                )
            if not np.all(np.isfinite(support)):
                raise ValueError(
                    f"{hook_name} hyperplane {idx} supporting_point must contain "
                    "only finite values."
                )
        constraint_id = item.get("constraint_id")
        if constraint_id is not None:
            constraint_id = int(constraint_id)
            if constraint_id < 0:
                raise ValueError(f"{hook_name} hyperplane {idx} constraint_id must be nonnegative.")
        objective_id = item.get("objective_id")
        violation = item.get("violation")
        payload: dict[str, object] = {
            "coefficients": coeffs.copy(),
            "rhs": rhs,
            "relaxable": _validate_hook_bool(
                f"{hook_name} hyperplane {idx} relaxable",
                item.get("relaxable", True),
            ),
            "global_valid": _validate_hook_bool(
                f"{hook_name} hyperplane {idx} global_valid",
                item.get("global_valid", True),
            ),
            "local_valid": _validate_hook_bool(
                f"{hook_name} hyperplane {idx} local_valid",
                item.get("local_valid", True),
            ),
            "supporting_point": None if support is None else support.copy(),
            "violation": (
                None
                if violation is None
                else _finite_hook_float(f"{hook_name} hyperplane {idx} violation", violation)
            ),
            "constraint_id": constraint_id,
            "objective_id": None if objective_id is None else str(objective_id),
        }
        out.append(payload)
    return out


def _validate_external_dual_bound(
    value: Any,
    *,
    hook_name: str = "external_dual_bound_hook",
) -> Optional[dict[str, object]]:
    if value is None:
        return None
    if isinstance(value, Mapping):
        if "bound" not in value:
            raise ValueError(f"{hook_name} must return a number or a dict with a 'bound' entry.")
        bound = value["bound"]
        global_valid = value.get("global_valid", True)
        provider = value.get("provider")
    else:
        bound = value
        global_valid = True
        provider = None
    payload: dict[str, object] = {
        "bound": _finite_hook_float(f"{hook_name} bound", bound),
        "global_valid": _validate_hook_bool(f"{hook_name} global_valid", global_valid),
    }
    if provider is not None:
        payload["provider"] = str(provider)
    return payload


def _validate_external_termination(
    value: Any,
    *,
    hook_name: str = "termination_hook",
) -> bool:
    return _validate_hook_bool(f"{hook_name} return value", value)


def _float_tuple(values) -> tuple[float, ...]:
    """The row as a tuple of Python floats.

    ``ndarray.tolist()`` is the same conversion the element-wise ``float(v)``
    generator did -- a ``float64`` becomes a Python ``float``, with identical
    value, equality and hash -- but it runs in C over the whole buffer instead of
    building one generator frame per element. That matters because this is the
    per-cut cost of the provenance ledger, paid on the FULL master width for every
    row: profiled on ``squfl020-150`` (3020 columns) at a 60 s limit, the
    generator alone was 159.5 M calls and 11.5 s, and ``add_row`` 20.8 s
    cumulative -- 31% of the solve spent recording cuts rather than generating
    them. The values are unchanged, so this is bound-neutral by construction
    (CLAUDE.md §5): same coefficients, same dedup keys, same tree.
    """
    return tuple(np.asarray(values, dtype=np.float64).reshape(-1).tolist())


@dataclass(frozen=True, eq=False)
class MIPNLPCutRecord:
    """Structured provenance for one generated MIP-NLP master cut.

    The row is kept by its nonzeros (``coef_idx``/``coef_val`` over ``width``
    columns) and the supporting point as an array (#2387). Until then both were
    tuples of Python floats over the full master width: on squfl030-100persp
    (6400 columns, ~7400 support cuts) that is ~95 M float objects for rows with
    3-4 nonzeros each. :attr:`coefficients` and :attr:`supporting_point` still
    return the dense tuples, built on demand, and :attr:`dedup_key` compares equal
    exactly when the dense ``(coefficients, rhs)`` keys did: the same width, the
    same nonzero columns and values (a ``-0.0`` entry is a zero in both).
    """

    source: str
    global_valid: bool
    local_valid: bool
    point: Optional[np.ndarray]
    violation: Optional[float]
    constraint_id: Optional[int]
    objective_id: Optional[str]
    coef_idx: np.ndarray
    coef_val: np.ndarray
    width: int
    rhs: float
    dedup_key: tuple

    @property
    def coefficients(self) -> tuple[float, ...]:
        """The row as a dense tuple of Python floats (built on demand)."""
        return _float_tuple(self.row().toarray())

    @property
    def supporting_point(self) -> Optional[tuple[float, ...]]:
        """The supporting point as a tuple of Python floats, or ``None``."""
        return None if self.point is None else _float_tuple(self.point)

    def row(self) -> "_SparseRow":
        """The row as a :class:`_SparseRow` (no densification)."""
        return _SparseRow(self.coef_idx, self.coef_val, self.width)

    @classmethod
    def from_row(
        cls,
        source: str,
        coeffs,
        rhs: float,
        *,
        global_valid: bool,
        local_valid: bool = True,
        supporting_point=None,
        violation: Optional[float] = None,
        constraint_id: Optional[int] = None,
        objective_id: Optional[str] = None,
    ) -> "MIPNLPCutRecord":
        cols, vals, width = _row_nonzeros(coeffs)
        cols = np.array(cols, dtype=np.intp, copy=True)
        vals = np.array(vals, dtype=np.float64, copy=True)
        rhs_float = float(rhs)
        if supporting_point is None:
            point = None
        elif (
            isinstance(supporting_point, np.ndarray)
            and supporting_point.dtype == np.float64
            and supporting_point.ndim == 1
            and not supporting_point.flags.writeable
            and supporting_point.flags.owndata
        ):
            # #2387: a frozen point (``_frozen_point``) is shared by every row
            # linearized at it. The copy below existed so a caller mutating its
            # array afterwards could not rewrite the record; an array that owns its
            # read-only buffer has no writable view to do that through.
            point = supporting_point
        else:
            point = np.array(supporting_point, dtype=np.float64, copy=True).reshape(-1)
        if violation is not None:
            violation_float: Optional[float] = float(violation)
        elif point is None or point.size != width:
            violation_float = None
        else:
            # The dense dot, as before, so the value is bit-identical.
            dense = np.zeros(width, dtype=np.float64)
            dense[cols] = vals
            violation_float = max(0.0, float(np.dot(dense, point)) - rhs_float)
        return cls(
            source=str(source),
            global_valid=bool(global_valid),
            local_valid=bool(local_valid),
            point=point,
            violation=violation_float,
            constraint_id=constraint_id,
            objective_id=objective_id,
            coef_idx=cols,
            coef_val=vals,
            width=int(width),
            rhs=rhs_float,
            dedup_key=(int(width), _float_tuple(cols), _float_tuple(vals), rhs_float),
        )


@dataclass
class MIPNLPCutProvenance:
    """Deduplicated provenance ledger for MIP-NLP master cuts."""

    records: list[MIPNLPCutRecord] = field(default_factory=list)
    _dedup_keys: set[tuple] = field(default_factory=set)

    def add(self, record: MIPNLPCutRecord) -> bool:
        if record.dedup_key in self._dedup_keys:
            return False
        self._dedup_keys.add(record.dedup_key)
        self.records.append(record)
        return True

    def add_row(
        self,
        source: str,
        coeffs,
        rhs: float,
        *,
        global_valid: bool,
        local_valid: bool = True,
        supporting_point=None,
        violation: Optional[float] = None,
        constraint_id: Optional[int] = None,
        objective_id: Optional[str] = None,
    ) -> bool:
        return self.add(
            MIPNLPCutRecord.from_row(
                source,
                coeffs,
                rhs,
                global_valid=global_valid,
                local_valid=local_valid,
                supporting_point=supporting_point,
                violation=violation,
                constraint_id=constraint_id,
                objective_id=objective_id,
            )
        )

    def source_counts(self) -> dict[str, int]:
        counts = Counter(record.source for record in self.records)
        out = {source: int(counts.get(source, 0)) for source in _CUT_SOURCE_ORDER}
        for source, count in sorted(counts.items()):
            out.setdefault(str(source), int(count))
        return out

    def remove_source(self, source: str) -> int:
        """Drop records for an inactive cut source and rebuild dedup state."""
        keep: list[MIPNLPCutRecord] = []
        removed = 0
        for record in self.records:
            if record.source == source:
                removed += 1
            else:
                keep.append(record)
        if removed:
            self.records = keep
            self._dedup_keys = {record.dedup_key for record in keep}
        return removed


def _normalize_init_strategy(init_strategy: str) -> str:
    """Normalize and validate the MindtPy-style initialization strategy."""
    if not isinstance(init_strategy, str):
        raise ValueError(f"init_strategy must be a string, got {type(init_strategy).__name__}.")
    key = init_strategy.strip().lower().replace("-", "_")
    if key == "rnlp":
        return "rNLP"
    if key in {"initial_binary", "max_binary", "fp"}:
        return key
    raise ValueError(
        f"Unknown init_strategy={init_strategy!r}. Choose one of: "
        + ", ".join(sorted(_INIT_STRATEGIES))
        + "."
    )


def _normalize_feasibility_norm(feasibility_norm: str) -> str:
    """Normalize and validate the MindtPy-style feasibility norm."""
    if not isinstance(feasibility_norm, str):
        raise ValueError(
            f"feasibility_norm must be a string, got {type(feasibility_norm).__name__}."
        )
    key = feasibility_norm.strip().lower().replace(" ", "_")
    normalized = _FEASIBILITY_NORMS.get(key)
    if normalized is not None:
        return normalized
    raise ValueError(
        f"Unknown feasibility_norm={feasibility_norm!r}. Choose one of: L1, L2, L_infinity."
    )


def _normalize_regularization(add_regularization: Optional[str]) -> Optional[str]:
    """Normalize and validate the supported regularized-OA modes."""
    if add_regularization is None:
        return None
    if not isinstance(add_regularization, str):
        raise ValueError(
            f"add_regularization must be a string or None, got {type(add_regularization).__name__}."
        )
    key = add_regularization.strip().lower().replace(" ", "_").replace("-", "_")
    normalized = _REGULARIZATION_MODES.get(key)
    if normalized is not None:
        return normalized
    raise ValueError(
        "Unknown add_regularization="
        f"{add_regularization!r}. Choose one of: grad_lag, hess_lag, hess_only_lag, "
        "level_L1, level_L2, level_L_infinity, sqp_lag."
    )


def _normalize_positive_float(name: str, value: float) -> float:
    """Validate a strictly positive finite float option."""
    out = float(value)
    if not np.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    return out


def _normalize_open_unit_float(name: str, value: float) -> float:
    """Validate a finite float in the open interval ``(0, 1)``."""
    out = float(value)
    if not np.isfinite(out) or out <= 0 or out >= 1:
        raise ValueError(
            f"{name} must be a finite number in the open interval (0, 1), got {value!r}."
        )
    return out


def _normalize_nonnegative_float(name: str, value: float) -> float:
    """Validate a finite nonnegative float option."""
    out = float(value)
    if not np.isfinite(out) or out < 0:
        raise ValueError(f"{name} must be a finite nonnegative number, got {value!r}.")
    return out


def _normalize_optional_positive_int(name: str, value: Optional[int]) -> Optional[int]:
    """Validate a positive integer option, allowing None to disable it."""
    if value is None:
        return None
    out = int(value)
    if out <= 0:
        raise ValueError(f"{name} must be a positive integer or None, got {value!r}.")
    return out


def _normalize_positive_int(name: str, value: int) -> int:
    """Validate a positive integer option."""
    out = int(value)
    if out <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return out


def _fp_iteration_count(
    max_iterations: int,
    fp_iteration_limit: Optional[int],
    *,
    default_cap: Optional[int] = None,
) -> int:
    """Resolve the FP loop count from explicit and legacy iteration controls."""
    if fp_iteration_limit is not None:
        return _normalize_positive_int("fp_iteration_limit", fp_iteration_limit)
    limit = int(max_iterations) if int(max_iterations) > 0 else 1
    if default_cap is not None:
        limit = min(limit, int(default_cap))
    return max(1, limit)


def _require_solution_pool_backend(milp_solver: str) -> None:
    if not isinstance(milp_solver, str) or milp_solver.strip().lower() != "gurobi":
        raise RuntimeError(
            "OA solution_pool=True requires milp_solver='gurobi' because only "
            "the Gurobi backend currently exposes a MIP solution pool."
        )


def _qp_regularization_backend_error(add_regularization: str) -> RuntimeError:
    return RuntimeError(
        f"OA {add_regularization} regularization requires a QP/MIQP-capable backend "
        "for integer regularized masters. Choose a linear regularization mode such "
        "as add_regularization='level_L1', 'level_L_infinity', or 'grad_lag'."
    )


def _qp_regularization_solve_error(add_regularization: str) -> RuntimeError:
    return RuntimeError(
        f"OA {add_regularization} regularized master was rejected by the QP/MIQP "
        "backend. The regularization Hessian may be nonconvex or indefinite; "
        "use a convex test model, add_regularization='sqp_lag' for a proximal "
        "QP, or a linear derivative mode such as add_regularization='grad_lag'."
    )


def _l2_regularization_backend_error() -> RuntimeError:
    return _qp_regularization_backend_error("level_L2")


def _require_qp_regularization_backend(add_regularization: str) -> None:
    """Raise when the active QP backend cannot solve mixed-integer QPs."""
    try:
        from discopt.solvers.lp_backend import get_qp_solver

        solve_qp = get_qp_solver()
    except ImportError as exc:
        raise _qp_regularization_backend_error(add_regularization) from exc
    if getattr(solve_qp, "__module__", "").endswith("qp_pounce"):
        raise _qp_regularization_backend_error(add_regularization)


def _require_l2_regularization_backend() -> None:
    _require_qp_regularization_backend("level_L2")


def _default_nlp_start(lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Return the existing deterministic midpoint NLP start."""
    lb_clip = np.clip(np.asarray(lb, dtype=np.float64), -_START_BOUND_CLIP, _START_BOUND_CLIP)
    ub_clip = np.clip(np.asarray(ub, dtype=np.float64), -_START_BOUND_CLIP, _START_BOUND_CLIP)
    return np.asarray(0.5 * (lb_clip + ub_clip), dtype=np.float64)


def _round_integral_to_bounds(value: float, lb: float, ub: float) -> float:
    """Round half-up, then clamp to the nearest integer-compatible bounds."""
    rounded = float(np.floor(float(value) + 0.5))
    lo = float(np.ceil(lb))
    hi = float(np.floor(ub))
    if lo <= hi:
        return float(np.clip(rounded, lo, hi))
    return float(np.clip(rounded, lb, ub))


def _max_integral_seed(lb: float, ub: float, fallback: float) -> float:
    """Largest practical integer seed; fallback handles effectively unbounded uppers."""
    hi = float(np.floor(ub))
    lo = float(np.ceil(lb))
    if lo <= hi and np.isfinite(hi) and abs(hi) <= _START_BOUND_CLIP:
        return hi
    return _round_integral_to_bounds(fallback, lb, ub)


def _build_initial_strategy_point(
    decomp: _DecomposedProblem,
    init_strategy: str,
    initial_point: Optional[np.ndarray],
) -> np.ndarray:
    """Build the deterministic fixed-integer seed for non-rNLP strategies.

    ``initial_binary`` starts from the user/model start when supplied and rounds
    discrete variables half-up after bound clamping. ``max_binary`` activates
    binary variables at their largest feasible value; for general integers it
    uses the largest practical finite upper-bound value, falling back to the
    rounded clipped midpoint when the upper bound is effectively unbounded.
    """
    x_seed = _default_nlp_start(decomp.lb, decomp.ub)
    if initial_point is not None:
        x0 = np.asarray(initial_point, dtype=np.float64)
        if x0.shape != (decomp.n_vars,):
            raise ValueError(
                f"initial_point has shape {x0.shape}; expected ({decomp.n_vars},) "
                "for MIP-NLP initialization."
            )
        x_seed = np.clip(x0, decomp.lb, decomp.ub)

    if init_strategy == "initial_binary":
        for idx in decomp.int_indices:
            x_seed[idx] = _round_integral_to_bounds(x_seed[idx], decomp.lb[idx], decomp.ub[idx])
        return x_seed

    if init_strategy == "max_binary":
        midpoint = _default_nlp_start(decomp.lb, decomp.ub)
        for idx in decomp.binary_indices:
            x_seed[idx] = _max_integral_seed(decomp.lb[idx], decomp.ub[idx], fallback=1.0)
        for idx in decomp.general_integer_indices:
            x_seed[idx] = _max_integral_seed(
                decomp.lb[idx],
                decomp.ub[idx],
                fallback=midpoint[idx],
            )
        return x_seed

    raise ValueError(
        f"Internal error: non-rNLP initializer received init_strategy={init_strategy!r}."
    )


# ── Configuration ──────────────────────────────────────────────


@dataclass
class OAConfig:
    """Configuration for the OA solver."""

    time_limit: float = 3600.0
    gap_tolerance: float = 1e-4
    max_iterations: int = 100
    nlp_solver: str = "ipm"
    equality_relaxation: bool = False
    ecp_mode: bool = False
    feasibility_cuts: bool = True
    heuristic_nonconvex: bool = False
    add_slack: bool = False
    max_slack: float = 1000.0
    oa_penalty_factor: float = 1000.0
    add_no_good_cuts: bool = False
    feasibility_norm: str = "L_infinity"
    add_regularization: Optional[str] = None
    level_coef: float = 0.5
    stalling_limit: Optional[int] = None
    cycling_check: bool = False
    log_iterations: bool = True


@dataclass(frozen=True)
class _FPConfig:
    """Normalized feasibility-pump option bundle."""

    feasibility_norm: str
    main_norm: str
    add_no_good_cuts: bool
    iteration_limit: Optional[int]
    projzerotol: float
    mipgap: Optional[float]
    discrete_only: bool


def _normalize_fp_config(
    *,
    feasibility_norm: str,
    add_no_good_cuts: bool,
    fp_iteration_limit: Optional[int] = None,
    fp_cutoffdecr: float = 0.0,
    fp_projcuts: Optional[bool] = None,
    fp_transfercuts: bool = False,
    fp_projzerotol: float = 0.0,
    fp_mipgap: Optional[float] = None,
    fp_discrete_only: bool = True,
    fp_main_norm: Optional[str] = None,
    fp_norm_constraint: bool = False,
    fp_norm_constraint_coef: float = 1.0,
) -> _FPConfig:
    """Normalize supported MindtPy-style FP controls and reject unsupported ones."""
    normalized_feasibility_norm = _normalize_feasibility_norm(feasibility_norm)
    normalized_main_norm = _normalize_feasibility_norm(
        normalized_feasibility_norm if fp_main_norm is None else fp_main_norm
    )
    iteration_limit = _normalize_optional_positive_int("fp_iteration_limit", fp_iteration_limit)
    projection_cuts = bool(add_no_good_cuts if fp_projcuts is None else fp_projcuts)
    projzerotol = _normalize_nonnegative_float("fp_projzerotol", fp_projzerotol)
    mipgap = None if fp_mipgap is None else _normalize_nonnegative_float("fp_mipgap", fp_mipgap)
    discrete_only = bool(fp_discrete_only)

    cutoffdecr = _normalize_nonnegative_float("fp_cutoffdecr", fp_cutoffdecr)
    if cutoffdecr > 0.0:
        raise ValueError(
            "Unsupported feasibility-pump option fp_cutoffdecr: discopt does not "
            "currently add improving-objective cutoff constraints during FP. Use "
            "fp_cutoffdecr=0.0."
        )
    if bool(fp_transfercuts):
        raise ValueError(
            "Unsupported feasibility-pump option fp_transfercuts=True: FP projection "
            "cuts are not transferred into OA/GOA master problems. Use "
            "fp_transfercuts=False."
        )
    if bool(fp_norm_constraint):
        raise ValueError(
            "Unsupported feasibility-pump option fp_norm_constraint=True: discopt "
            "does not currently add monotonic norm constraints to FP-NLP subproblems. "
            "Use fp_norm_constraint=False."
        )
    norm_coef = _normalize_positive_float("fp_norm_constraint_coef", fp_norm_constraint_coef)
    if norm_coef != 1.0:
        raise ValueError(
            "Unsupported feasibility-pump option fp_norm_constraint_coef: this option "
            "has no effect unless fp_norm_constraint=True, which discopt does not "
            "currently support. Use fp_norm_constraint_coef=1.0."
        )

    return _FPConfig(
        feasibility_norm=normalized_feasibility_norm,
        main_norm=normalized_main_norm,
        add_no_good_cuts=projection_cuts,
        iteration_limit=iteration_limit,
        projzerotol=projzerotol,
        mipgap=mipgap,
        discrete_only=discrete_only,
    )


@dataclass
class _FeasibilityPumpResult:
    """Best point produced by the MIP-NLP feasibility pump."""

    best_x: Optional[np.ndarray]
    best_obj: Optional[float]
    best_near_x: Optional[np.ndarray]
    best_near_merit: float
    iterations: int = 0
    mip_count: int = 0


@dataclass
class _NLPAttempt:
    """Internal NLP solve result with derivative data retained when available."""

    x: Optional[np.ndarray]
    objective: Optional[float]
    multipliers: Optional[np.ndarray]
    status: Optional[object] = None
    #: The subsolver's own terminal code (``NLPResult.raw_status``), kept because
    #: ``status`` collapses several distinct Ipopt outcomes onto ``ERROR`` and the
    #: collapse is not reversible. Diagnosing #1141 needed exactly this
    #: distinction: 401 fixed-NLP solves behind one OA separator returned 281
    #: successes, 60 ``Infeasible_Problem_Detected`` and 57
    #: ``Error_In_Step_Computation``, and the callback trace recorded all 118
    #: failures identically as "failed". A genuinely infeasible integer assignment
    #: and a subsolver that fell over are different problems with different fixes.
    raw_status: Optional[int] = None
    #: The point the subsolver exited at, even when the attempt was NOT accepted.
    #: Never an incumbent candidate and never used as one -- ``x`` is the accepted
    #: point and stays ``None`` on a failure. This is for *verifying* a failure
    #: verdict (e.g. re-measuring the constraint violation at the exit point of an
    #: "infeasible" solve) rather than for using it.
    raw_x: Optional[np.ndarray] = None


@dataclass
class _DerivativeRegularizationData:
    """Lagrangian derivative data used by derivative-based ROA modes."""

    target: np.ndarray
    gradient: np.ndarray
    hessian: Optional[np.ndarray] = None


@dataclass
class _MasterMILPData:
    """Matrix data for an OA-style MILP master."""

    c: np.ndarray
    #: CSR since the #2064 review (rows assembled sparse); ``None`` when empty.
    A_ub: Optional[sp.csr_matrix]
    b_ub: Optional[np.ndarray]
    A_eq: Optional[sp.csr_matrix]
    b_eq: Optional[np.ndarray]
    bounds: list[tuple[float, float]]
    integrality: np.ndarray
    use_objective_epigraph: bool
    slack_index: Optional[int]
    integer_binary_expansion: Optional["_IntegerBinaryExpansion"] = None
    integer_binary_start: Optional[int] = None
    #: #1066: first column of the disaggregated perspective epigraph block, one
    #: column per term in ``perspective_terms``. ``None`` means the master
    #: carries the single aggregate epigraph and nothing else.
    perspective_start: Optional[int] = None
    perspective_terms: tuple[tuple[int, int, float], ...] = ()
    #: #2021 §3: first column of the disaggregated split-row epigraph block
    #: (``_PerspectiveRowEpigraph``), or ``None`` when the master has none.
    perspective_row_start: Optional[int] = None
    perspective_row_epigraph: Optional["_PerspectiveRowEpigraph | SeparableRowEpigraph"] = None
    #: #2059: first column of the norm-ball outer-approximation block
    #: (:class:`~discopt._relax.soc_outer.SocOuterBlock`), or ``None``.
    soc_outer_start: Optional[int] = None
    soc_outer: Optional["SocOuterBlock"] = None
    #: #2895: first column of the per-term epigraph block
    #: (:class:`~discopt._relax.separable_epigraph.SeparableEpigraph`), or ``None``.
    separable_start: Optional[int] = None
    separable: Optional["SeparableEpigraph"] = None


@dataclass(frozen=True)
class _IntegerBinaryVariable:
    """Binary expansion metadata for one original general-integer variable."""

    index: int
    lower: int
    upper: int
    bit_start: int
    bit_count: int


@dataclass(frozen=True)
class _IntegerBinaryExpansion:
    """Logical binary tail used by OA master no-good cuts.

    Stored cut rows use ``[original variables, eta-slot, expansion bits]``. The
    eta slot disambiguates expanded rows from legacy objective-epigraph rows.
    """

    n_vars: int
    variables: tuple[_IntegerBinaryVariable, ...]
    bit_count: int

    @property
    def logical_width(self) -> int:
        return self.n_vars + 1 + self.bit_count

    @property
    def logical_binary_indices(self) -> list[int]:
        return [self.n_vars + 1 + idx for idx in range(self.bit_count)]

    def bit_values_for_point(self, point) -> np.ndarray:
        x = np.asarray(point, dtype=np.float64).ravel()
        values = np.zeros(self.bit_count, dtype=np.float64)
        for spec in self.variables:
            if spec.bit_count <= 0:
                continue
            val = _round_integral_to_bounds(x[spec.index], spec.lower, spec.upper)
            offset = int(round(val)) - spec.lower
            for bit in range(spec.bit_count):
                values[spec.bit_start + bit] = 1.0 if (offset & (1 << bit)) else 0.0
        return values

    def logical_point(self, point) -> np.ndarray:
        x = np.asarray(point, dtype=np.float64).ravel()
        if self.bit_count <= 0:
            return cast(np.ndarray, x[: self.n_vars].copy())
        return cast(
            np.ndarray,
            np.concatenate([x[: self.n_vars], np.array([0.0]), self.bit_values_for_point(x)]),
        )


def _build_integer_binary_expansion(
    decomp: "_DecomposedProblem",
    *,
    enabled: bool,
) -> Optional[_IntegerBinaryExpansion]:
    """Return binary expansion metadata for bounded general-integer variables."""
    if not enabled or not decomp.general_integer_indices:
        return None

    variables: list[_IntegerBinaryVariable] = []
    bit_start = 0
    for idx in decomp.general_integer_indices:
        raw_lb = float(decomp.lb[idx])
        raw_ub = float(decomp.ub[idx])
        if (
            not np.isfinite(raw_lb)
            or not np.isfinite(raw_ub)
            or abs(raw_lb) >= _START_BOUND_CLIP
            or abs(raw_ub) >= _START_BOUND_CLIP
        ):
            raise ValueError(
                "integer_to_binary=True requires finite practical bounds for every "
                f"general-integer variable; variable index {idx} has bounds "
                f"({raw_lb}, {raw_ub})."
            )
        lower = int(np.ceil(raw_lb))
        upper = int(np.floor(raw_ub))
        if lower > upper:
            raise ValueError(
                "integer_to_binary=True found no integer value inside bounds for "
                f"general-integer variable index {idx}: ({raw_lb}, {raw_ub})."
            )
        domain_width = upper - lower
        bit_count = int(domain_width).bit_length()
        variables.append(
            _IntegerBinaryVariable(
                index=int(idx),
                lower=lower,
                upper=upper,
                bit_start=bit_start,
                bit_count=bit_count,
            )
        )
        bit_start += bit_count

    return _IntegerBinaryExpansion(
        n_vars=int(decomp.n_vars),
        variables=tuple(variables),
        bit_count=int(bit_start),
    )


def _warn_integer_to_binary_noop(
    solver_name: str,
    *,
    integer_to_binary: bool,
    add_no_good_cuts: bool,
) -> None:
    if integer_to_binary and not add_no_good_cuts:
        logger.warning(
            "%s: integer_to_binary=True ignored because add_no_good_cuts=False; "
            "integer-to-binary expansion is only used for no-good cuts.",
            solver_name,
        )


def _stored_row_uses_integer_binary_expansion(
    row: np.ndarray,
    n_vars: int,
    integer_binary_expansion: Optional[_IntegerBinaryExpansion],
) -> bool:
    return (
        integer_binary_expansion is not None
        and integer_binary_expansion.bit_count > 0
        and len(row) == n_vars + 1 + integer_binary_expansion.bit_count
    )


class _SparseRow:
    """One stored linear row kept by its nonzeros (#2064 review).

    The master builders used to receive and emit full-width ``np.ndarray`` rows, so
    a model with ``m`` linear rows and ``n`` columns cost ``8 m n`` bytes before any
    solver ran (20,000 x 20,000 is 3.2 GB) whatever its sparsity. ``idx``/``val``
    are the sorted nonzero columns and their values; ``n`` is the full width.

    ``__array__`` and ``__len__`` keep the row usable wherever a dense vector was
    read (``np.asarray(row)``, ``len(row)``), with identical values; the master
    builders read ``idx``/``val`` directly and never densify it.
    """

    __slots__ = ("idx", "val", "n")

    def __init__(self, idx: np.ndarray, val: np.ndarray, n: int) -> None:
        self.idx = np.asarray(idx, dtype=np.intp)
        self.val = np.asarray(val, dtype=np.float64)
        self.n = int(n)

    @classmethod
    def from_dense(cls, row) -> "_SparseRow":
        v = np.asarray(row, dtype=np.float64).ravel()
        nz = np.flatnonzero(v)
        return cls(nz, v[nz].copy(), v.size)

    @classmethod
    def from_terms(cls, terms: dict[int, float], n: int) -> "_SparseRow":
        """The row ``from_dense`` builds from the scattered ``{column: value}`` terms,
        without the ``n``-long vector (#2895)."""
        idx = np.fromiter(terms.keys(), dtype=np.intp, count=len(terms))
        val = np.fromiter(terms.values(), dtype=np.float64, count=len(terms))
        order = np.argsort(idx)
        order = order[val[order] != 0.0]
        return cls(idx[order], val[order], n)

    def toarray(self) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        out[self.idx] = self.val
        return out

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        out = self.toarray()
        return out if dtype is None else out.astype(dtype)

    def __len__(self) -> int:
        return self.n

    def __neg__(self) -> "_SparseRow":
        return _SparseRow(self.idx, -self.val, self.n)


def _row_nonzeros(row) -> tuple[np.ndarray, np.ndarray, int]:
    """``(columns, values, length)`` of a stored row, dense or :class:`_SparseRow`."""
    if isinstance(row, _SparseRow):
        return row.idx, row.val, row.n
    raw = np.asarray(row, dtype=np.float64).ravel()
    nz = np.flatnonzero(raw)
    return nz.astype(np.intp), raw[nz], raw.size


def _master_row_entries(
    row,
    *,
    n_vars: int,
    n_master: int,
    use_objective_epigraph: bool,
    slack_index: Optional[int],
    relaxable: bool,
    integer_binary_expansion: Optional[_IntegerBinaryExpansion] = None,
    integer_binary_start: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A stored OA row in the master's column layout, as ``(columns, values)``.

    The single definition of the layout (``_stored_row_to_master_layout`` scatters
    it): columns are unique, and no value is zero.
    """
    cols, vals, length = _row_nonzeros(row)
    if (
        integer_binary_expansion is not None
        and integer_binary_expansion.bit_count > 0
        and length == n_vars + 1 + integer_binary_expansion.bit_count
    ):
        if integer_binary_start is None:
            raise ValueError("integer-binary cut row requires expansion columns in master")
        keep = cols < n_vars
        if use_objective_epigraph:
            keep |= cols == n_vars
        bits = cols > n_vars
        out_cols = np.concatenate(
            [cols[keep], integer_binary_start + (cols[bits] - (n_vars + 1))]
        ).astype(np.intp)
        out_vals = np.concatenate([vals[keep], vals[bits]])
    else:
        if not (use_objective_epigraph and length == n_vars) and length > n_master:
            raise ValueError(
                f"OA cut has {length} coefficients but master has {n_master} variables"
            )
        out_cols, out_vals = cols, vals
    if slack_index is not None:
        # The dense layout wrote the slack entry over whatever was there.
        other = out_cols != slack_index
        out_cols, out_vals = out_cols[other], out_vals[other]
        if relaxable:
            out_cols = np.append(out_cols, np.intp(slack_index))
            out_vals = np.append(out_vals, -1.0)
    return out_cols, out_vals


def _stored_row_to_master_layout(
    row,
    *,
    n_vars: int,
    n_master: int,
    use_objective_epigraph: bool,
    slack_index: Optional[int],
    relaxable: bool,
    integer_binary_expansion: Optional[_IntegerBinaryExpansion] = None,
    integer_binary_start: Optional[int] = None,
) -> np.ndarray:
    """Copy a stored OA row into the active MILP master column layout (dense)."""
    out = np.zeros(n_master, dtype=np.float64)
    cols, vals = _master_row_entries(
        row,
        n_vars=n_vars,
        n_master=n_master,
        use_objective_epigraph=use_objective_epigraph,
        slack_index=slack_index,
        relaxable=relaxable,
        integer_binary_expansion=integer_binary_expansion,
        integer_binary_start=integer_binary_start,
    )
    out[cols] = vals
    return out


class _MasterRows:
    """Rows of a master MILP collected sparse and emitted as canonical CSR (#2064).

    Replaces the ``list[np.ndarray]`` + ``np.array(rows)`` the builders used: a dense
    row handed to :meth:`append` is reduced to its nonzeros on arrival, and
    :meth:`append_entries` takes ``(columns, values)`` directly. Rows keep their
    order, explicit zeros are dropped, and indices are sorted, so the CSR is what
    every backend's own ``sp.csr_matrix(dense)`` would have produced from the old
    dense stack.
    """

    def __init__(self) -> None:
        self._cols: list[np.ndarray] = []
        self._vals: list[np.ndarray] = []

    def append(self, row) -> None:
        cols, vals, _ = _row_nonzeros(row)
        self.append_entries(cols, vals)

    def append_entries(self, cols, vals) -> None:
        cols = np.asarray(cols, dtype=np.intp)
        vals = np.asarray(vals, dtype=np.float64)
        keep = vals != 0.0
        self._cols.append(cols[keep])
        self._vals.append(vals[keep])

    def __len__(self) -> int:
        return len(self._cols)

    def to_csr(self, n_cols: int) -> Optional[sp.csr_matrix]:
        if not self._cols:
            return None
        lengths = np.fromiter((c.size for c in self._cols), dtype=np.intp, count=len(self._cols))
        indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.intp)
        indices = np.concatenate(self._cols) if indptr[-1] else np.zeros(0, dtype=np.intp)
        data = np.concatenate(self._vals) if indptr[-1] else np.zeros(0, dtype=np.float64)
        if indices.size and (indices.min() < 0 or indices.max() >= n_cols):
            raise ValueError(f"master row entry outside the {n_cols} master columns")
        out = sp.csr_matrix((data, indices, indptr), shape=(len(self._cols), n_cols))
        out.sum_duplicates()
        out.sort_indices()
        return out


def _append_integer_binary_link_rows(
    a_eq_rows: "_MasterRows",
    b_eq_vals: list[float],
    *,
    n_master: int,
    integer_binary_expansion: Optional[_IntegerBinaryExpansion],
    integer_binary_start: Optional[int],
) -> None:
    if (
        integer_binary_expansion is None
        or integer_binary_expansion.bit_count <= 0
        or integer_binary_start is None
    ):
        return
    for spec in integer_binary_expansion.variables:
        if spec.bit_count <= 0:
            continue
        bit_cols = integer_binary_start + spec.bit_start + np.arange(spec.bit_count)
        if bit_cols.size and int(bit_cols[-1]) >= n_master:
            raise ValueError("integer-binary link row exceeds the master's columns")
        a_eq_rows.append_entries(
            np.concatenate([[spec.index], bit_cols]),
            np.concatenate([[1.0], [-float(1 << bit) for bit in range(spec.bit_count)]]),
        )
        b_eq_vals.append(float(spec.lower))


@dataclass
class _ShotMIPSolutionLimitState:
    """Small state machine for SHOT-style early MIP incumbent limits."""

    strategy: str
    capacity: int
    backend: str
    current_limit: Optional[int] = None
    updates: int = 0
    last_update_reason: Optional[str] = None

    def __post_init__(self) -> None:
        self.capacity = max(1, int(self.capacity))
        if self.strategy in {"auto", "adaptive"}:
            self.current_limit = 1
            self.last_update_reason = "initial"
        elif self.strategy == "static":
            self.current_limit = self.capacity
            self.last_update_reason = "static"
        else:
            self.current_limit = None
            self.last_update_reason = "disabled"

    @property
    def enabled(self) -> bool:
        return self.strategy in {"auto", "adaptive", "static"}

    @property
    def supported(self) -> bool:
        return self.backend == _SHOT_MASTER_FEATURE_BACKEND

    @property
    def requested_limit(self) -> Optional[int]:
        if not self.enabled or not self.supported or self.current_limit is None:
            return None
        return max(1, int(self.current_limit))

    @property
    def degraded_reason(self) -> Optional[str]:
        if self.enabled and not self.supported:
            return "mip_solution_limit_strategy requires milp_solver='gurobi'"
        return None

    def as_trace_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "enabled": bool(self.enabled),
            "supported": bool(self.supported),
            "limit": self.requested_limit,
            "raw_limit": self.current_limit,
            "capacity": int(self.capacity),
            "updates": int(self.updates),
            "last_update_reason": self.last_update_reason,
            "degraded_reason": self.degraded_reason,
        }

    def observe_iteration(
        self,
        *,
        incumbent_improved: bool,
        cuts_added: int,
        master_status: str,
    ) -> dict[str, object]:
        before = self.current_limit
        reason = "unchanged"
        if self.strategy in {"auto", "adaptive"}:
            if incumbent_improved:
                self.current_limit = 1
                reason = "incumbent_improved"
            elif master_status in {"optimal", "iteration_limit", "time_limit"} and cuts_added <= 0:
                self.current_limit = min(self.capacity, max(1, int(self.current_limit or 1) + 1))
                reason = "no_new_cuts"
            else:
                reason = "cuts_added"
        elif self.strategy == "static":
            self.current_limit = self.capacity
            reason = "static"
        elif self.strategy == "force_optimal":
            self.current_limit = None
            reason = "force_optimal"
        else:
            self.current_limit = None
            reason = "disabled"

        if before != self.current_limit:
            self.updates += 1
        self.last_update_reason = reason
        out = self.as_trace_dict()
        out["previous_raw_limit"] = before
        out["update_reason"] = reason
        return out


def _shot_master_feature_supported(milp_solver: str) -> bool:
    return str(milp_solver).lower() == _SHOT_MASTER_FEATURE_BACKEND


def _extend_master_mip_start(
    master: _MasterMILPData,
    *,
    n_vars: int,
    mip_start,
    mip_start_objective: Optional[float],
) -> Optional[np.ndarray]:
    if mip_start is None:
        return None
    start = np.asarray(mip_start, dtype=np.float64).ravel()
    if start.size < n_vars:
        return None
    full = np.zeros(len(master.c), dtype=np.float64)
    for idx in range(n_vars):
        lo, hi = master.bounds[idx]
        full[idx] = min(max(float(start[idx]), float(lo)), float(hi))
    next_index = n_vars
    if master.use_objective_epigraph:
        if mip_start_objective is None or not np.isfinite(float(mip_start_objective)):
            return None
        eta_value = float(mip_start_objective)
        if master.perspective_start is not None:
            # eta carries the residual objective in a disaggregated master, so a
            # start that put the whole objective here would violate the very
            # epigraph rows it is meant to satisfy.
            term_values = np.array(
                [q * start[xc] * start[xc] for xc, _yc, q in master.perspective_terms],
                dtype=np.float64,
            )
            eta_value -= float(term_values.sum())
            for k, value in enumerate(term_values):
                lo_k, hi_k = master.bounds[master.perspective_start + k]
                full[master.perspective_start + k] = min(
                    max(float(value), float(lo_k)), float(hi_k)
                )
        lo, hi = master.bounds[next_index]
        full[next_index] = min(max(eta_value, float(lo)), float(hi))
    if master.slack_index is not None:
        lo, hi = master.bounds[master.slack_index]
        full[master.slack_index] = min(max(0.0, float(lo)), float(hi))
    if master.perspective_row_start is not None and master.perspective_row_epigraph is not None:
        # ``s_i = d_i w_i**2`` satisfies every pooled row at a feasible start; a
        # zero there would violate the per-coordinate rows.
        b = master.perspective_row_start
        vals = master.perspective_row_epigraph.start_values(start[:n_vars])
        full[b : b + vals.size] = vals
    if master.soc_outer_start is not None and master.soc_outer is not None:
        # The exact lift of a feasible start; zeros there would violate the block.
        b = master.soc_outer_start
        vals = master.soc_outer.start_values(start[:n_vars])
        full[b : b + vals.size] = vals
    if master.separable_start is not None and master.separable is not None:
        b = master.separable_start
        vals = master.separable.start_values(start[:n_vars])
        full[b : b + vals.size] = vals
    if (
        master.integer_binary_expansion is not None
        and master.integer_binary_expansion.bit_count > 0
        and master.integer_binary_start is not None
    ):
        bits = master.integer_binary_expansion.bit_values_for_point(start[:n_vars])
        full[
            master.integer_binary_start : master.integer_binary_start
            + master.integer_binary_expansion.bit_count
        ] = bits
    return full


# ── Problem Decomposition ─────────────────────────────────────


@dataclass
class _DecomposedProblem:
    """Pre-processed model split into linear and nonlinear parts."""

    evaluator: "NLPEvaluator"
    n_vars: int
    n_cons: int
    lb: np.ndarray
    ub: np.ndarray
    int_indices: list[int]
    binary_indices: list[int]
    general_integer_indices: list[int]
    integrality: np.ndarray
    #: :class:`_SparseRow` per linear row (#2064 review); dense rows are still
    #: accepted by every master builder.
    linear_A_rows: list[Any]
    linear_b_rows: list[float]
    linear_senses: list[str]
    nonlinear_indices: list[int]
    constraint_senses: list[str]
    obj_coeffs: Optional[tuple] = None
    obj_is_linear: bool = False
    oa_objective_is_convex: bool = True
    oa_constraint_mask: Optional[list[bool]] = None
    #: Rows OA may linearize: convex AND not already carried exactly by the
    #: master. ``oa_constraint_mask`` remains the pure convexity certificate the
    #: no-good-cut soundness gates read (:func:`_assignment_proven_infeasible`);
    #: this is the strictly smaller cut-eligibility mask. See
    #: :func:`_oa_cut_eligible_mask` for why the two must not be the same list.
    oa_cut_mask: Optional[list[bool]] = None
    master_bound_valid: bool = True
    model: Optional[Model] = None
    # A ``model._constraints`` entry that is not a :class:`Constraint` has no
    # evaluator row, so it cannot appear in the per-row mask; it still blocks the
    # convexity certificate (#1297).
    oa_has_unclassified_constraints: bool = False


def _oa_cut_eligible_mask(
    convex_mask: Optional[list[bool]], nonlinear_indices: list[int], n_rows: int
) -> Optional[list[bool]]:
    """Restrict OA constraint cuts to rows the master does NOT already carry exactly.

    ``_decompose_model`` splits every evaluator row in two: a row whose
    coefficients :func:`_extract_body_coeffs` recovers symbolically goes into
    ``linear_A_rows`` and enters the master *exactly*; everything else goes into
    ``nonlinear_indices``. An affine row is convex, so the convexity mask marks
    it true and :func:`_add_oa_cuts` used to linearize it as well — re-deriving a
    row the master already had, from ``g(x_bar)`` and ``J(x_bar)`` in floating
    point.

    That re-derivation is not exact. Measured on ``bchoco07`` (2026-09-20): all
    97 rows classified convex were affine rows already in the master, every cut's
    coefficient vector came back bit-identical (``max|dA| = 0.0``), and the
    right-hand side of constraint 95 came back **2.747e-07** away from the
    symbolic one. ``_add_oa_cuts`` appends a ``==`` row in both directions, so
    the master then held ``a.x <= b`` together with ``a.x >= b + 2.7e-07``:
    infeasible by construction. The master MILP reported infeasible at node 1 of
    iteration 0, with zero NLP subproblems run, and ``solve_oa`` published that
    as ``status="infeasible"`` — a false infeasibility certificate (CLAUDE.md
    §1) on a model SCIP could not prove infeasible in 19570 nodes. ``bchoco08``
    was the same defect; on ``bchoco06`` the duplicates merely accumulated, 5740
    cuts that moved the bound not at all.

    Skipping them is bound-neutral in exact arithmetic: the skipped cut *is* the
    row already present. The three instances above kept their bound to the digit
    with the cut count at 0.

    The result is deliberately a SEPARATE list from ``convex_mask``, which stays
    the pure convexity certificate. :func:`_assignment_proven_infeasible` admits
    a no-good cut only when ``all(constraint_convex_mask)`` holds, so folding
    "already exact in the master" into that mask would silently disable the
    proven-infeasible path on every model that has an affine row.
    """
    if convex_mask is None:
        return None
    nonlinear = set(int(i) for i in nonlinear_indices)
    return [bool(convex_mask[i]) and i in nonlinear for i in range(n_rows)]


@dataclass(frozen=True)
class _OARows:
    """Per-evaluator-row OA inputs; see :func:`_oa_rows`."""

    senses: list[str]
    convex_mask: list[bool]
    has_unclassified: bool


def _oa_rows(
    evaluator, model: Model, constraint_mask: list[bool], classify: bool = True
) -> _OARows:
    """Expand a per-``model._constraints`` convexity mask to evaluator rows (#1297).

    OA cut generation indexes senses and the convexity mask by evaluator row, and
    an array-valued ``Constraint`` is one object but several rows. Indexing them
    per object desynchronised every row after the first vector constraint and ran
    ``convex_mask[k]`` past its end (IndexError), so no OA decomposition ran on
    such a model. The evaluator's own row map (#908) is the correspondence; it
    also covers the #840 builder rows ``model._constraints`` does not hold, which
    are classified here (``classify=False``: marked not convex instead).
    ``has_unclassified`` records a ``model._constraints`` entry that is not a
    :class:`Constraint`: it has no row, but ``constraint_mask`` marked it nonconvex
    and a convexity certificate must still refuse.
    """
    from discopt._relax.convexity import classify_constraint

    if len(constraint_mask) != len(model._constraints):
        raise ValueError(
            f"constraint_mask has {len(constraint_mask)} entries for "
            f"{len(model._constraints)} model constraints"
        )
    mask_by_con = {
        id(c): bool(is_cvx)
        for c, is_cvx in zip(model._constraints, constraint_mask)
        if isinstance(c, Constraint)
    }
    senses: list[str] = []
    convex_mask: list[bool] = []
    for start, stop, c in evaluator.constraint_row_map():
        is_cvx = mask_by_con.get(id(c))
        if is_cvx is None:
            is_cvx = bool(classify_constraint(c, model)) if classify else False
        senses.extend([c.sense] * (stop - start))
        convex_mask.extend([is_cvx] * (stop - start))
    if len(convex_mask) != evaluator.n_constraints:
        raise RuntimeError(
            f"OA row map covers {len(convex_mask)} rows; "
            f"the evaluator has {evaluator.n_constraints}"
        )
    return _OARows(
        senses=senses,
        convex_mask=convex_mask,
        has_unclassified=any(not isinstance(c, Constraint) for c in model._constraints),
    )


def _entries_of_constants(model: Model) -> int:
    seen = {id(leaf): leaf for leaf in model._iter_owned_leaves(constants=True)}
    return sum(leaf.value.size for leaf in seen.values() if isinstance(leaf, Constant))


def _checkpoint(model: Model, phase: str) -> None:
    """:func:`discopt._setup_clock.checkpoint` for a step that polls nothing. Once the time
    is over it counts the entries of the model's matrices, which are the work here."""
    _setup_clock.checkpoint(phase)
    left = _setup_clock.remaining()
    if left is not None and left <= 0.0:
        _setup_clock.poll(structure_memo(model, "entries of constants", _entries_of_constants))


def _decompose_model(model: Model, *, classify_convexity: bool = True) -> _DecomposedProblem:
    """Separate model into linear/nonlinear constraints, identify integers.

    ``classify_convexity=False`` skips the OA convexity classification and marks
    every row and the objective not convex, the conservative verdict (no OA cut
    rests on it). For a caller that only solves the relaxation from ``evaluator``,
    ``lb`` and ``ub``, which do not depend on it: the #2588 hull pass, where the
    classification (an LP per affine operand) took about 200 s of a 30 s solve on
    routingdelay_bigm and was redone on every separation round.
    """
    from discopt._relax.convexity import OACutConvexity, classify_oa_cut_convexity
    from discopt._relax.gdp_reformulate import _extract_body_coeffs, _extract_body_terms
    from discopt._relax.tangent_rounding import exact_affine_objective, exact_affine_rows
    from discopt._tape_nlp_evaluator import make_evaluator

    # #1063: go through the canonical funnel, NOT ``NLPEvaluator(model)``.
    # ``_relax/nlp_evaluator`` imports jax at module scope, so constructing it
    # directly puts JAX in ``sys.modules`` and pays a cold XLA compile — measured
    # at 3m0.5s for ``jit_concat_constraints`` on squfl015-060 against a 60 s
    # budget, i.e. the OA path could not return at all. ``make_evaluator`` hands
    # back the tape evaluator (default-ON since #75) and only falls back to JAX
    # when the model is not tape-representable.
    _checkpoint(model, "the evaluator build")
    evaluator = make_evaluator(model)
    # #1064: the perspective strengthening of the objective epigraph cut needs
    # the model's ``q*x**2``-over-semicontinuous-``x`` structure, which is a
    # property of the model and not of any node, so it is read once here and
    # carried on the evaluator -- ``_add_oa_cuts`` is reached from a dozen call
    # sites and receives the evaluator but not the model. ``_BoundsProxy``
    # forwards unknown attributes to the evaluator it wraps, so a bounds-scoped
    # copy sees the same table. See ``_relax.perspective.perspective_objective_terms``.
    #
    # #2694: ``make_evaluator`` may hand back a CACHED evaluator, reused across
    # solves of the same model after its bounds change. Every perspective
    # attribute is therefore assigned on EVERY decomposition -- empty / None
    # when its switch is off -- never left over from an earlier one. A term
    # detected while ``x.lb = 0`` (so ``y = 0`` pinned ``x = 0``) and kept after
    # ``x.lb = -2`` strengthened the tangent by ``1 - y`` that no longer holds,
    # and OA certified 0 on a minimum of -1. The master-scoped epigraphs are
    # cleared here too; ``solve_lp_nlp_bb`` sets them for its own master.
    if _perspective_oa_terms_enabled():
        from discopt._relax.perspective import perspective_objective_terms

        evaluator._perspective_oa_terms = perspective_objective_terms(model)
    else:
        evaluator._perspective_oa_terms = []
    # #2021 §3: the diagonal-perspective split of a coupled quadratic ``<=`` row,
    # carried the same way for the same reason (a model property the cut sites
    # cannot see). Keyed by EVALUATOR row, which is what a cut's id names.
    if _perspective_row_cut_enabled():
        from discopt._relax.perspective import perspective_row_terms

        evaluator._perspective_row_terms = _PerspectiveRowState(
            perspective_row_terms(model, evaluator.constraint_row_map())
        )
    else:
        evaluator._perspective_row_terms = None
    evaluator._perspective_epigraph = None
    evaluator._perspective_row_epigraph = None
    _checkpoint(model, "the convexity classification")
    if classify_convexity:
        oa_convexity = classify_oa_cut_convexity(model)
    else:
        oa_convexity = OACutConvexity(
            objective_is_convex=False, constraint_mask=[False] * len(model._constraints)
        )
    n_vars = evaluator.n_variables
    n_cons = evaluator.n_constraints
    lb, ub = evaluator.variable_bounds

    # Identify integer/binary variable indices
    int_indices = []
    binary_indices = []
    general_integer_indices = []
    offset = 0
    for v in model._variables:
        if v.var_type == VarType.BINARY:
            for i in range(v.size):
                idx = offset + i
                int_indices.append(idx)
                binary_indices.append(idx)
        elif v.var_type == VarType.INTEGER:
            for i in range(v.size):
                idx = offset + i
                int_indices.append(idx)
                general_integer_indices.append(idx)
        offset += v.size

    integrality = np.zeros(n_vars, dtype=np.int32)
    for idx in int_indices:
        integrality[idx] = 1

    # Classify constraints as linear or nonlinear
    linear_A_rows = []
    linear_b_rows = []
    linear_senses = []
    nonlinear_indices: list[int] = []

    # #1297: the senses, the nonlinear row list and the OA convexity mask are all
    # consumed per *evaluator row*, and an array-valued ``Constraint`` is one
    # object but several rows. Indexing them per object desynchronised every row
    # after the first vector constraint and ran ``convex_mask[k]`` past its end
    # (IndexError), so the convex OA route was never taken on such models. Expand
    # them over the evaluator's own row map (#908), which also covers the #840
    # builder rows ``model._constraints`` does not hold.
    _checkpoint(model, "reading the rows for the master problem")
    rows = _oa_rows(evaluator, model, oa_convexity.constraint_mask, classify=classify_convexity)
    exact_rows: dict[int, tuple[_SparseRow, float]] = {}
    for start, stop, c in evaluator.constraint_row_map():
        # #1039: single-gate on the extractor, which answers with the row
        # itself. See the companion comment in ``gdpopt_loa`` — the previous
        # ``_is_linear`` pre-gate under-reported on ``SumOverExpression`` and
        # pushed a genuinely linear row into the nonlinear set.
        terms = _extract_body_terms(c.body, model, n_vars) if stop - start == 1 else None
        if terms is not None:
            # #2064 review: stored by its nonzeros, not at full width. #2895: nor is a
            # full-width vector built on the way, which cost O(rows * columns).
            exact_rows[start] = (_SparseRow.from_terms(terms[0], n_vars), terms[1])
    # #2788: the extractor reads one scalar row and declines a reduction
    # (``dm.sum(x)``) or an array-valued body, so those affine rows used to be
    # linearized at a point like nonlinear ones. Where their terms cancel, the
    # rebuilt side is wrong by far more than a tolerance (a certified 1 on a
    # maximum of 2), so every affine row goes to the master itself.
    for r, (cols, vals, const) in exact_affine_rows(evaluator, skip=set(exact_rows)).items():
        exact_rows[r] = (_SparseRow(cols, vals, n_vars), const)
    for start, stop, c in evaluator.constraint_row_map():
        for r in range(start, stop):
            if r not in exact_rows:
                nonlinear_indices.append(r)
                continue
            row, off = exact_rows[r]
            linear_A_rows.append(row)
            linear_b_rows.append(-off)
            linear_senses.append(c.sense)

    # Check if objective is linear
    raw_obj = model._objective
    obj_coeffs = (
        _extract_body_coeffs(raw_obj.expression, model, n_vars) if raw_obj is not None else None
    )
    obj_is_linear = obj_coeffs is not None
    # The NLPEvaluator works in minimization convention: it negates a MAXIMIZE
    # objective, so the NLP subproblems and the epigraph objective OA cuts all
    # optimize ``-f``. Put the *linear* master objective in the same convention.
    # Without this the master MILP minimizes ``+f`` while the subproblems maximize
    # it, and OA converges to — and certifies as optimal — a wrong point
    # (e.g. syn05m: returned -831 as "optimal" vs the true maximum 837.73).
    if obj_coeffs is not None and raw_obj is not None and raw_obj.sense == ObjectiveSense.MAXIMIZE:
        _c_vec, _c_off = obj_coeffs
        obj_coeffs = (-_c_vec, -_c_off)
    if obj_coeffs is None and raw_obj is not None:
        # #2788: ``dm.sum(c * x)`` and other affine forms the extractor declines.
        # Already in the evaluator's minimization convention.
        obj_coeffs = exact_affine_objective(evaluator, raw_obj.expression)
        obj_is_linear = obj_coeffs is not None

    lb, ub = _round_single_integer_rows(
        lb, ub, linear_A_rows, linear_b_rows, linear_senses, integrality
    )
    return _DecomposedProblem(
        evaluator=evaluator,
        n_vars=n_vars,
        n_cons=n_cons,
        lb=lb,
        ub=ub,
        int_indices=int_indices,
        binary_indices=binary_indices,
        general_integer_indices=general_integer_indices,
        integrality=integrality,
        linear_A_rows=linear_A_rows,
        linear_b_rows=linear_b_rows,
        linear_senses=linear_senses,
        nonlinear_indices=nonlinear_indices,
        constraint_senses=rows.senses,
        obj_coeffs=obj_coeffs,
        obj_is_linear=obj_is_linear,
        oa_objective_is_convex=oa_convexity.objective_is_convex,
        oa_constraint_mask=rows.convex_mask,
        oa_cut_mask=_oa_cut_eligible_mask(
            rows.convex_mask, nonlinear_indices, evaluator.n_constraints
        ),
        master_bound_valid=(obj_is_linear or oa_convexity.objective_is_convex),
        model=model,
        oa_has_unclassified_constraints=rows.has_unclassified,
    )


# ── Bounds Proxy ──────────────────────────────────────────────


class _BoundsProxy:
    """Wraps an NLPEvaluator with overridden variable bounds.

    Forwards all attribute access to the underlying evaluator except
    for variable_bounds which returns the overridden bounds.
    """

    def __init__(self, evaluator, new_lb, new_ub):
        self._eval = evaluator
        self._lb = np.asarray(new_lb, dtype=np.float64)
        self._ub = np.asarray(new_ub, dtype=np.float64)

    def __getattr__(self, name):
        # Forward anything not found on self to the underlying evaluator
        return getattr(self._eval, name)

    @property
    def variable_bounds(self):
        return self._lb, self._ub


# ── NLP Subproblem Solvers ────────────────────────────────────


def _is_primal_feasible(evaluator, x, tol: float = 1e-4) -> bool:
    """Return True if x satisfies all constraints within tol."""
    if evaluator.n_constraints == 0:
        return True
    try:
        from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

        cl, cu = _infer_constraint_bounds(evaluator._model)
        cons = np.asarray(evaluator.evaluate_constraints(x))
        return bool(np.all(row_bound_excess(cons, cl, cu) <= tol))
    except Exception:
        return False


#: Smallest wall budget handed to a subsolve. A budget of zero (or a negative
#: one, once the deadline has already passed) is not "run instantly" to POUNCE
#: -- it is an option value the backend may reject, which silently restores the
#: UNBOUNDED behaviour this floor exists to prevent. Call sites that can skip
#: the subsolve entirely check the deadline themselves; this floor only keeps a
#: subsolve that *must* run from being handed a degenerate limit.
_NLP_WALL_FLOOR_S = 0.1


#: POUNCE's (and Ipopt's) default convergence tolerance ``tol``.
_NLP_DEFAULT_TOL = 1e-8

#: Smallest objective magnitude :func:`_nlp_scaled_tol` scales ``tol`` by, so the
#: tightest tolerance it asks for is ``1e-10``. Measured: ``tol=1e-10`` certified
#: both probe models cleanly; a blanket ``1e-12`` returned one
#: ``Search_Direction_Becomes_Too_Small`` (raw status 3) on the first.
_NLP_TOL_SCALE_FLOOR = 1e-2


def _nlp_scaled_tol(evaluator, x0) -> Optional[float]:
    """Convergence ``tol`` for a fixed-integer NLP whose point becomes OA's
    incumbent, or ``None`` to keep the solver default.

    POUNCE's (and Ipopt's) convergence tests are absolute, so below unit
    objective scale a ``Solve_Succeeded`` point can sit far from the optimum in
    OA's units. Measured on a seeded ``dm.sum`` Markowitz model (``n=10, K=3,
    seed=3``, optimum 2.9462641e-3): the fixed NLP returned status 0 at
    2.9469633e-3, 7e-7 above the exact QP optimum (HiGHS) -- 70% of OA's
    ``1e-6`` closing window -- and the cuts taken at that point held the master
    1.04e-6 below it. The master then re-proposed the visited assignment 50
    times and OA ended ``stalling`` (61 MILPs). With ``tol`` scaled to the
    objective: ``optimal`` at the exact optimum in 11 MILPs. This is the units
    defect :func:`~discopt.solvers._gap.master_gap_tolerance` fixes for the
    master (#1352), on the NLP side.

    ``tol = 1e-8 * max(|f(x0)|, 1e-2)`` for ``|f(x0)| < 1``: never looser than the
    default and never tighter than ``1e-10``, and every unit-scale solve is
    exactly unchanged. (POUNCE 0.12's ``obj_scaling_factor`` is not used: on the
    #1352 issue model's fixed-assignment NLP it returned status 0 at 2.0860e-3
    against an optimum of 2.0154e-3, above its own start point. That did not
    reproduce on a free 3-variable QP.) Soundness does not depend on this: OA's
    cuts are valid at any point and its bound comes from the master.
    ``DISCOPT_OA_NLP_SCALED_TOL=0`` is the opt-out.
    """
    if os.environ.get("DISCOPT_OA_NLP_SCALED_TOL", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    f0 = abs(float(evaluator.evaluate_objective(x0)))
    if not np.isfinite(f0) or f0 >= 1.0:
        return None
    return _NLP_DEFAULT_TOL * max(f0, _NLP_TOL_SCALE_FLOOR)


#: Ceiling on a row-equilibration factor. A row whose gradient nearly vanishes
#: at the start point would otherwise be scaled by ``1/tiny``.
_NLP_ROW_SCALE_CLAMP = 1e8

#: A row bound at or beyond this magnitude is the ``1e20`` infinity sentinel.
_NLP_INF_BOUND = 1e19


def _nlp_row_equilibration_enabled() -> bool:
    """``DISCOPT_OA_NLP_ROW_EQUILIBRATE``: row-equilibrate the fixed-integer NLP.

    Default-ON; ``=0`` restores the unscaled subsolve. See
    :class:`_RowEquilibratedEvaluator` for the measurement.
    """
    return os.environ.get("DISCOPT_OA_NLP_ROW_EQUILIBRATE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _jacobian_row_abs_max(evaluator, x: np.ndarray) -> np.ndarray:
    """``np.max(np.abs(J), axis=1, initial=0.0)`` of the Jacobian at ``x`` (#2709).

    Read off the CSR when the evaluator declares ``sparse_jacobian_is_exact``
    instead of the dense ``(m, n)`` scatter. Same values as the dense reduction: a
    NaN entry makes its row NaN (``np.maximum`` propagates it, as ``np.max`` does),
    an empty row is 0, and an entry that is not stored is a zero, which cannot
    raise a maximum of absolute values above ``initial=0``.
    """
    import scipy.sparse as sp

    if getattr(evaluator, "sparse_jacobian_is_exact", False) is True:
        jac = evaluator.evaluate_sparse_jacobian(x)
        if sp.issparse(jac):
            csr = sp.csr_matrix(jac, dtype=np.float64)
            csr.sum_duplicates()
            out = np.zeros(csr.shape[0], dtype=np.float64)
            nonempty = np.flatnonzero(np.diff(csr.indptr) > 0)
            if nonempty.size:
                out[nonempty] = np.maximum(
                    0.0, np.maximum.reduceat(np.abs(csr.data), csr.indptr[nonempty])
                )
            return out
    jac = np.asarray(evaluator.evaluate_jacobian(x), dtype=np.float64)
    return np.max(np.abs(jac), axis=1, initial=0.0)


def _jacobian_row_inf_norms(evaluator, x0: np.ndarray, m: int) -> Optional[np.ndarray]:
    """``max_j |dg_i/dx_j(x0)|`` per row, or ``None`` when the Jacobian has not ``m`` rows.

    An evaluator with a sparse structure is read through it (#1768): the tape
    evaluator's ``evaluate_jacobian`` is dense, and at the 100k-link COPS chain
    (100,004 x 200,002) that is a 149 GiB allocation. The triplets are summed
    into CSR first, so a repeated ``(row, col)`` gives the same norm the dense
    matrix would.
    """
    has_sparse = getattr(evaluator, "has_sparse_structure", None)
    if callable(has_sparse) and has_sparse():
        import scipy.sparse as sp

        rows, cols = evaluator.jacobian_structure()
        vals = np.asarray(evaluator.evaluate_jacobian_values(x0), dtype=np.float64)
        J = sp.coo_matrix(
            (vals, (np.asarray(rows), np.asarray(cols))),
            shape=(m, int(evaluator.n_variables)),
        ).tocsr()
        return np.asarray(abs(J).max(axis=1).todense(), dtype=np.float64).ravel()
    Jd = evaluator.evaluate_jacobian(x0)
    Jd = Jd.toarray() if hasattr(Jd, "toarray") else np.asarray(Jd, dtype=np.float64)
    if Jd.shape[0] != m:
        return None
    return np.abs(Jd).max(axis=1) if Jd.size else np.zeros(m)


class _RowEquilibratedEvaluator:
    """An NLP evaluator whose constraint row ``i`` is ``s_i * g_i(x)``.

    ``s_i = 1 / max_j |dg_i/dx_j(x0)|``, fixed at the start point and clamped to
    ``[1, C]`` with ``C =`` :data:`_NLP_ROW_SCALE_CLAMP`; a row with a zero or
    non-finite gradient keeps ``s_i = 1``. Rows are only ever scaled UP. That is
    the half POUNCE lacks (below), and it only tightens a row's tolerance in its
    original units: a scaled-down row's ``tol`` would loosen by its norm, and the
    point would then fail ``verify_point`` in the original units. Measured: the
    two-sided version (``[1/C, C]``) lost the certificate of ``portfol_roundlot``
    unscaled on the route panel (``feasible`` at 20 s against ``optimal`` in
    13.0 s); one-sided, it certifies in 13.0 s again. Only the subsolver sees this
    evaluator: the objective, ``_is_primal_feasible`` and the exit gate's
    ``verify_point`` all judge the returned point against the ORIGINAL rows.

    Why (#1537). POUNCE's gradient-based scaling (Ipopt's default) only scales a
    row DOWN, when its gradient exceeds ``nlp_scaling_max_gradient``; a row whose
    coefficients are ``1e-6`` is passed through as it is, and the multiplier it
    needs is ``~1e6`` times larger than its neighbours'. Measured on ``flay03m``
    with each row multiplied by ``10**U(-6, 6)``, ``solver="mip-nlp"``, T=30: the
    fixed NLP returned ``OPTIMAL`` 6 times and ``ITERATION_LIMIT`` 133 times, and
    raising ``max_iter`` from 200 to 3000 still left 12 of 19 at the limit -- a
    conditioning failure, not a budget one. Equilibrated: 226 of 226 ``OPTIMAL``
    and no candidate refused by the exit gate. On the default convex route the
    same instance certifies in 9 MILPs (10/10 NLPs optimal, bound 48.98979484
    against an optimum of 48.98979486), where it had certified only on macOS
    after refusing 7 unconverged candidates, and fell back uncertified on Linux.

    Row bounds are ``0``/``+-inf`` for every row OA builds (``body - rhs``), so
    scaling a row leaves its bounds unchanged; :meth:`wrap` refuses (returns
    ``None``) when a finite row bound is non-zero rather than scale a row and not
    its bound. Multipliers come back in scaled units: with ``g' = s * g`` the
    Lagrangian term ``lam' * g'`` is ``(s * lam') * g``, so
    :meth:`unscale_multipliers` returns ``s * lam'``.
    """

    def __init__(self, evaluator, scales: np.ndarray) -> None:
        self._ev = evaluator
        self._s = scales
        self._jac_rows: Optional[np.ndarray] = None

    @classmethod
    def wrap(cls, evaluator, x0: np.ndarray) -> Optional["_RowEquilibratedEvaluator"]:
        m = int(getattr(evaluator, "n_constraints", 0) or 0)
        if m == 0:
            return None
        from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

        cl, cu = _infer_constraint_bounds(evaluator)
        # ``-1e20``/``1e20`` is the infinite-bound sentinel, not a finite bound.
        for b in (cl, cu):
            finite = np.isfinite(b) & (np.abs(b) < _NLP_INF_BOUND)
            if np.any(b[finite] != 0.0):
                return None
        norms = _jacobian_row_inf_norms(evaluator, np.asarray(x0, dtype=np.float64), m)
        if norms is None:
            return None
        ok = np.isfinite(norms) & (norms > 0.0)
        scales = np.ones(m)
        scales[ok] = np.clip(1.0 / norms[ok], 1.0, _NLP_ROW_SCALE_CLAMP)
        if np.all(scales == 1.0):
            return None
        return cls(evaluator, scales)

    def __getattr__(self, name):
        return getattr(self._ev, name)

    def unscale_multipliers(self, lam):
        if lam is None:
            return None
        lam = np.asarray(lam, dtype=np.float64)
        return self._s * lam if lam.shape == self._s.shape else lam

    def evaluate_constraints(self, x):
        return self._s * np.asarray(self._ev.evaluate_constraints(x), dtype=np.float64)

    def evaluate_jacobian(self, x):
        J = self._ev.evaluate_jacobian(x)
        if hasattr(J, "multiply"):
            return J.multiply(self._s[:, None]).tocsr()
        return self._s[:, None] * np.asarray(J, dtype=np.float64)

    def evaluate_sparse_jacobian(self, x):
        # Defined here, not forwarded (#2387 review): ``__getattr__`` would hand out
        # the inner evaluator's UNSCALED rows, and ``sparse_jacobian_is_exact`` with
        # them, so a reader pairing them with :meth:`evaluate_constraints` mixes
        # scaled values with unscaled gradients. Same per-entry product as
        # :meth:`evaluate_jacobian`, so the declaration still holds.
        import scipy.sparse as sp

        J = self._ev.evaluate_sparse_jacobian(x)
        if not sp.issparse(J):
            return self._s[:, None] * np.asarray(J, dtype=np.float64)
        return sp.csr_matrix(J).multiply(self._s[:, None]).tocsr()

    def evaluate_jacobian_values(self, x):
        if self._jac_rows is None:
            self._jac_rows = np.asarray(self._ev.jacobian_structure()[0], dtype=np.int64)
        return np.asarray(self._ev.evaluate_jacobian_values(x)) * self._s[self._jac_rows]

    def evaluate_lagrangian_hessian(self, x, obj_factor, lagrange):
        return self._ev.evaluate_lagrangian_hessian(x, obj_factor, self._s * np.asarray(lagrange))

    def evaluate_hessian_values(self, x, obj_factor, lagrange):
        return self._ev.evaluate_hessian_values(x, obj_factor, self._s * np.asarray(lagrange))


def _time_left(t_start: float, time_limit: float) -> float:
    """Unfloored seconds left before ``t_start + time_limit`` (negative once past)."""
    return float(time_limit) - (time.perf_counter() - float(t_start))


def _remaining_wall(t_start: float, time_limit: float) -> float:
    """Seconds left before ``t_start + time_limit``, floored at ``_NLP_WALL_FLOOR_S``.

    The single source of the MIP-NLP deadline contract (#1105): every subsolve
    launched inside a time-limited MIP-NLP region takes its wall budget from
    here, so ``time_limit`` covers the whole run rather than each phase
    separately. Before this existed the fixed-NLP, feasibility-restoration and
    initialization NLPs ran with no budget at all -- on ``kondili_recipe_pr46``
    a single feasibility subproblem launched at t=22 s ran 69.85 s against a
    60 s limit, and the solve returned at 92.4 s (1.54x).
    """
    return max(_time_left(t_start, time_limit), _NLP_WALL_FLOOR_S)


def _solve_nlp_attempt(
    evaluator,
    lb,
    ub,
    nlp_solver: str,
    max_iter: int = 200,
    x0=None,
    max_wall_time: Optional[float] = None,
    scale_tol: bool = False,
) -> _NLPAttempt:
    """Solve an NLP with given bounds, retaining solver multipliers.

    ``scale_tol`` applies :func:`_nlp_scaled_tol`; the fixed-integer
    subproblem (whose point is OA's incumbent) passes it.

    ``max_wall_time`` is the subsolve's share of the caller's deadline, in
    seconds. Measured on POUNCE 0.10 (``scratchpad/issue1105/probe_maxwall.py``,
    400-var nonconvex NLP): unbounded 25.72 s, ``max_wall_time=0.5`` -> 0.517 s,
    ``max_wall_time=2.0`` -> 2.073 s, both returning ``TIME_LIMIT``. Leaving it
    ``None`` keeps the historical unbounded behaviour for callers with no
    deadline of their own.
    """
    if x0 is None:
        x0 = _default_nlp_start(lb, ub)
    else:
        x0 = np.asarray(x0, dtype=np.float64)
        if x0.shape != (evaluator.n_variables,):
            raise ValueError(
                f"NLP initial point has shape {x0.shape}; expected ({evaluator.n_variables},)."
            )
        x0 = np.clip(x0, lb, ub)

    try:
        if nlp_solver == "ipopt":
            from discopt.solvers.nlp_ipopt import solve_nlp
        else:
            from discopt.solvers.nlp_pounce import solve_nlp

        # This point becomes OA's incumbent and its reported objective, so it takes
        # the incumbent options (#945). Without them the fixed-NLP subproblem returns
        # a point outside its declared box and OA certifies a super-optimal incumbent.
        opts = pounce_option_defaults()
        opts.update(pounce_incumbent_options())
        opts.update({"max_iter": max_iter})
        if scale_tol:
            tol = _nlp_scaled_tol(evaluator, x0)
            if tol is not None:
                opts["tol"] = tol
        if max_wall_time is not None:
            opts["max_wall_time"] = max(float(max_wall_time), _NLP_WALL_FLOOR_S)
        # The incumbent-producing subsolve sees equilibrated rows (#1537); every
        # judgement of the returned point below stays on the original evaluator.
        scaled = (
            _RowEquilibratedEvaluator.wrap(evaluator, x0)
            if scale_tol and _nlp_row_equilibration_enabled()
            else None
        )
        nlp_ev: Any = scaled if scaled is not None else evaluator
        result = solve_nlp(nlp_ev, x0, options=opts)
        if scaled is not None and getattr(result, "multipliers", None) is not None:
            result.multipliers = scaled.unscale_multipliers(result.multipliers)

        from discopt.solvers import SolveStatus

        if result.status == SolveStatus.OPTIMAL:
            return _NLPAttempt(
                x=result.x,
                objective=float(evaluator.evaluate_objective(result.x)),
                multipliers=result.multipliers,
                status=result.status,
                raw_status=getattr(result, "raw_status", None),
            )

        # Accept iteration- and time-limited results if the solution is primal
        # feasible. The IPM may not certify dual convergence (code 4: stalled)
        # yet still find a valid primal point, which is sufficient for OA
        # linearization cuts. ``TIME_LIMIT`` joined this set with #1105: once a
        # subsolve carries a wall budget, stopping on the clock is the ordinary
        # outcome, and dropping a feasible point purely because the clock (not
        # the iteration counter) stopped it would lose incumbents the unbounded
        # code path used to find. The point is screened by
        # ``_is_primal_feasible`` either way, so nothing infeasible is admitted.
        if (
            result.status in (SolveStatus.ITERATION_LIMIT, SolveStatus.TIME_LIMIT)
            and result.x is not None
        ):
            if _is_primal_feasible(evaluator, result.x):
                return _NLPAttempt(
                    x=result.x,
                    objective=float(evaluator.evaluate_objective(result.x)),
                    multipliers=result.multipliers,
                    status=result.status,
                    # Carried on the ACCEPTED path too (#1141): without it a
                    # restoration that converged and one that merely stopped at the
                    # iteration limit both record ``raw=None``, and the outcome
                    # tally cannot tell them apart — the exact ambiguity this
                    # field exists to remove.
                    raw_status=getattr(result, "raw_status", None),
                )
        # Not accepted as a usable point — but WHY is not thrown away (#1141).
        # ``status``/``raw_status`` ride along on the empty attempt so the caller
        # (and the callback trace) can tell "this assignment is infeasible" from
        # "the subsolver fell over", which the single empty attempt could not.
        return _NLPAttempt(
            x=None,
            objective=None,
            multipliers=None,
            status=result.status,
            raw_status=getattr(result, "raw_status", None),
            raw_x=None if result.x is None else np.asarray(result.x, dtype=np.float64),
        )
    except OpenMPRuntimeConflictError:
        # #2205: an NLP backend that cannot load here refuses the solve; it is
        # not a heuristic failure to log and step past.
        raise
    except Exception as exc:  # noqa: BLE001 - an empty attempt is handled by the caller
        # Capability-disabling: no NLP point means no OA linearization from this
        # node, which reads as "OA cuts don't help" rather than as a failure.
        logger.debug("OA NLP subproblem raised: %s: %s", type(exc).__name__, exc)
    return _NLPAttempt(x=None, objective=None, multipliers=None)


def _solve_nlp(
    evaluator,
    lb,
    ub,
    nlp_solver: str,
    max_iter: int = 200,
    x0=None,
    max_wall_time: Optional[float] = None,
):
    """Solve an NLP with given bounds. Returns (x, obj) or (None, None)."""
    attempt = _solve_nlp_attempt(
        evaluator, lb, ub, nlp_solver, max_iter=max_iter, x0=x0, max_wall_time=max_wall_time
    )
    return attempt.x, attempt.objective


def _maybe_return_nlp_attempt(attempt: _NLPAttempt, return_attempt: bool):
    if return_attempt:
        return attempt
    return attempt.x, attempt.objective


def _fixed_nlp_status_label(attempt: _NLPAttempt) -> str:
    """Name a fixed-NLP subproblem outcome for the callback trace (#1141).

    ``"feasible"`` when the attempt produced a usable point. Otherwise the
    subsolver's own verdict, so the record distinguishes the outcomes that used to
    collapse into one ``"failed"``:

    * ``"infeasible_local"`` — Ipopt/POUNCE code 2, restoration converged to a
      local minimizer of the constraint violation. On a **convex** subproblem that
      is a genuine infeasibility proof; on a nonconvex one it proves nothing, which
      is why it is labelled ``local`` here and is NOT mapped to
      :attr:`SolveStatus.INFEASIBLE` upstream (see
      :data:`discopt.solvers.nlp_ipopt.IPOPT_LOCALLY_INFEASIBLE`). Nothing in this
      driver prunes on the label; it is a diagnostic.
    * ``"failed:<code>"`` — any other terminal code, named rather than erased.
    * ``"failed"`` — the subsolver raised, so there is no code to report.
    """
    if attempt.x is not None:
        return "feasible"
    raw = attempt.raw_status
    if raw is None:
        return "failed"
    from discopt.solvers.nlp_ipopt import IPOPT_LOCALLY_INFEASIBLE

    if int(raw) == IPOPT_LOCALLY_INFEASIBLE:
        return "infeasible_local"
    return f"failed:{int(raw)}"


def _coerce_nlp_attempt(result) -> _NLPAttempt:
    if isinstance(result, _NLPAttempt):
        return result
    if isinstance(result, tuple) and len(result) >= 2:
        return _NLPAttempt(x=result[0], objective=result[1], multipliers=None)
    raise TypeError(f"Expected _NLPAttempt or (x, objective), got {type(result).__name__}.")


def _root_relaxation_start(model, initial_point, decomp):
    """The start of the root relaxation solve: the caller's point, else the
    warm start a pre-solve pass left on the model (``bigm_hull.RELAXATION_HINT``,
    #2588), else None. A hint of the wrong shape (a lifted or lowered model) is
    ignored. Only the interior point method's start changes, never the problem."""
    if initial_point is not None:
        return initial_point
    hint = getattr(model, "_relaxation_warm_start", None)
    if hint is None:
        return None
    hint = np.asarray(hint, dtype=np.float64).ravel()
    if hint.shape != np.shape(decomp.lb) or not np.all(np.isfinite(hint)):
        return None
    return np.clip(hint, decomp.lb, decomp.ub)


def _solve_nlp_relaxation(
    evaluator,
    lb,
    ub,
    nlp_solver: str,
    initial_point=None,
    return_attempt: bool = False,
    max_wall_time: Optional[float] = None,
):
    """Solve the continuous NLP relaxation (all integers relaxed)."""
    attempt = _solve_nlp_attempt(
        evaluator, lb, ub, nlp_solver, x0=initial_point, max_wall_time=max_wall_time
    )
    return _maybe_return_nlp_attempt(attempt, return_attempt)


def _solve_nlp_subproblem(
    evaluator,
    lb,
    ub,
    int_indices,
    x_master,
    nlp_solver,
    initial_point=None,
    return_attempt: bool = False,
    max_wall_time: Optional[float] = None,
):
    """Fix integers at master values and solve NLP subproblem."""
    sub_lb = lb.copy()
    sub_ub = ub.copy()
    for idx in int_indices:
        val = _round_integral_to_bounds(x_master[idx], lb[idx], ub[idx])
        sub_lb[idx] = val
        sub_ub[idx] = val

    proxy = _BoundsProxy(evaluator, sub_lb, sub_ub)
    attempt = _solve_nlp_attempt(
        proxy,
        sub_lb,
        sub_ub,
        nlp_solver,
        x0=initial_point,
        max_wall_time=max_wall_time,
        scale_tol=True,
    )
    return _maybe_return_nlp_attempt(attempt, return_attempt)


#: Optional ``_solve_nlp_subproblem`` keywords, in the order they are dropped
#: when the bound implementation does not accept them (a stub or an older
#: signature). Richest first: losing the wall budget only costs the deadline
#: contract, losing ``return_attempt`` costs the status, losing
#: ``initial_point`` costs the warm start.
_FIXED_NLP_OPTIONAL_KWARGS = ("max_wall_time", "return_attempt", "initial_point")


def _solve_fixed_nlp_subproblem_attempt(
    evaluator,
    lb,
    ub,
    int_indices,
    x_master,
    nlp_solver,
    *,
    initial_point=None,
    max_wall_time: Optional[float] = None,
) -> _NLPAttempt:
    """Call the fixed-NLP helper and retain status when the implementation supports it.

    Degrades one keyword at a time rather than all-or-nothing: a
    ``_solve_nlp_subproblem`` that predates any of these keywords still runs,
    and a ``TypeError`` that does not name one of the *remaining* optional
    keywords is a real error and propagates.
    """
    args = (evaluator, lb, ub, int_indices, x_master, nlp_solver)
    optional: dict[str, Any] = {"initial_point": initial_point, "return_attempt": True}
    if max_wall_time is not None:
        optional["max_wall_time"] = float(max_wall_time)
    for dropped in range(len(_FIXED_NLP_OPTIONAL_KWARGS) + 1):
        skip = _FIXED_NLP_OPTIONAL_KWARGS[:dropped]
        kwargs = {name: value for name, value in optional.items() if name not in skip}
        try:
            result = _solve_nlp_subproblem(*args, **kwargs)
            break
        except TypeError as exc:
            remaining = _FIXED_NLP_OPTIONAL_KWARGS[dropped:]
            if not any(name in str(exc) for name in remaining):
                raise
    return _coerce_nlp_attempt(result)


def _infeasible_nogood_enabled() -> bool:
    """``DISCOPT_OA_INFEASIBLE_NOGOOD``: exclude an integer assignment the fixed NLP
    *proved* infeasible, even when ``add_no_good_cuts`` is off.

    Default-OFF. It adds rows to the master, so it changes the master's dual bound
    (CLAUDE.md §5 regime 2). ``=1`` turns it on.

    **§5 state: kept as a documented opt-out — already REJECTED as a default,
    deliberately.** ``docs/dev/performance-plan.md`` §25.7 is titled "REJECTED as a
    default: ``DISCOPT_OA_INFEASIBLE_NOGOOD``", and §25's verdict table records
    **"stays OFF"**. This docstring previously said only "until a corpus panel
    clears both bars", which read as a stalled graduation and put the flag on
    #1388's retirement list; the decision had in fact been taken and written down.

    *Why it is not the default.* An OA cut excludes the *point* it is taken at, not
    the *assignment* — with a linear objective and no epigraph nothing stops the
    master returning the same integers at a different continuous point (§25 measured
    7 of 172 assignments re-proposed, one six times). The exclusion mechanism is a
    no-good cut, and it is sound **exactly when** the assignment is *proven*
    infeasible — which is why the naive form (mapping an Ipopt code-2 return to
    ``INFEASIBLE``) was rejected: a local NLP failure is not a proof.

    *What would change it:* a route that establishes proven infeasibility of the
    assignment, not of the point. See §25.7 before re-opening this.
    """
    return os.environ.get("DISCOPT_OA_INFEASIBLE_NOGOOD", "0") not in (
        "0",
        "",
        "false",
        "False",
    )


def _assignment_proven_infeasible(
    attempt: _NLPAttempt,
    evaluator,
    constraint_convex_mask: Optional[list[bool]],
    tol: float = 1e-6,
) -> bool:
    """Is the fixed-integer subproblem PROVEN infeasible, not merely unsolved?

    A no-good cut deletes an integer assignment from the master permanently, so it
    is sound only against a proof. "The NLP did not return a point" is not one:
    #1141 measured 401 fixed-NLP solves behind one separator returning 281
    successes, 60 ``Infeasible_Problem_Detected`` and **57**
    ``Error_In_Step_Computation`` — and excluding an assignment on the strength of
    a step-computation failure would delete a subtree that may hold the optimum.

    Two conditions, both required:

    * the subsolver's own verdict is
      :data:`~discopt.solvers.nlp_ipopt.IPOPT_LOCALLY_INFEASIBLE` (Ipopt code 2:
      restoration converged to a local minimizer of the constraint violation, with
      the violation still positive), and
    * **every** constraint of the model defines a convex feasible set
      (``constraint_convex_mask`` all true). Fixing the integers narrows the box,
      which preserves convexity, so the subproblem's feasible set is convex — and
      on a convex set the violation measure is convex, so a *local* minimizer of it
      is a *global* one and a positive value is a genuine emptiness proof. Without
      that certificate code 2 says only that the algorithm got stuck, which proves
      nothing (see ``IPOPT_LOCALLY_INFEASIBLE``).

    Plus one independent check that costs one evaluation: the point the subsolver
    exited at must still violate a constraint by more than ``tol``. A code 2
    reported from an essentially feasible point is a solver artefact, not a proof,
    and this is the cheapest way to refuse it without trusting the code alone.
    """
    from discopt.solvers.nlp_ipopt import IPOPT_LOCALLY_INFEASIBLE

    if attempt.raw_status is None or int(attempt.raw_status) != IPOPT_LOCALLY_INFEASIBLE:
        return False
    if not constraint_convex_mask or not all(constraint_convex_mask):
        return False
    if attempt.raw_x is None:
        return False
    violations, _signs = _constraint_violation_data(evaluator, attempt.raw_x)
    return bool(violations.size and float(np.max(violations)) > tol)


def _assignment_exactly_infeasible(model, decomp, x_master) -> bool:
    """Whether the master point's integer assignment is PROVED infeasible for
    ``model`` by exact rational interval arithmetic (#2773), on the model's own
    bounds with the integer columns fixed at their rounding. ``False`` when the
    layouts disagree or no row is rational enough to decide it -- never a guess.
    """
    from discopt.validation.exact import assignment_proven_infeasible

    if decomp.model is not None and decomp.model is not model:
        return False
    n = int(decomp.n_vars)
    x = np.asarray(x_master, dtype=np.float64).reshape(-1)
    is_int = np.asarray(decomp.integrality, dtype=bool).reshape(-1)
    lb = np.asarray(decomp.lb, dtype=np.float64).reshape(-1)
    ub = np.asarray(decomp.ub, dtype=np.float64).reshape(-1)
    if x.size < n or is_int.size != n or lb.size != n or ub.size != n:
        return False
    if sum(int(v.size) for v in model._variables) != n:
        return False
    return assignment_proven_infeasible(model, x[:n], lb, ub, is_int)


def _fixed_subproblem_rigorously_infeasible(
    evaluator,
    lb,
    ub,
    int_indices,
    x_master,
    tol: float = 1e-6,
) -> bool:
    """Return true only when the fixed-integer NLP is provably infeasible.

    A local NLP failure is not enough to justify excluding the integer
    assignment. This check certifies infeasibility only for the all-fixed case,
    where evaluating the single remaining point is a complete feasibility test.
    """
    sub_lb = lb.copy()
    sub_ub = ub.copy()
    for idx in int_indices:
        val = _round_integral_to_bounds(x_master[idx], lb[idx], ub[idx])
        sub_lb[idx] = val
        sub_ub[idx] = val

    if not np.all(sub_lb >= sub_ub - 1e-12):
        return False

    if evaluator.n_constraints == 0:
        return False

    try:
        from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

        cl, cu = _infer_constraint_bounds(evaluator)
        x_point = np.array(
            [0.5 * (sub_lb[i] + sub_ub[i]) for i in range(evaluator.n_variables)],
            dtype=np.float64,
        )
        cons = np.asarray(evaluator.evaluate_constraints(x_point), dtype=np.float64)
        if not np.all(np.isfinite(cons)):
            return False
        return bool(np.any(row_bound_excess(cons, cl, cu) > tol))
    except Exception:
        return False


def _regularization_requires_derivatives(add_regularization: Optional[str]) -> bool:
    return add_regularization in _DERIVATIVE_REGULARIZATION_MODES


def _constraint_multipliers_for_regularization(
    decomp: _DecomposedProblem,
    add_regularization: str,
    multipliers: Optional[np.ndarray],
) -> np.ndarray:
    if multipliers is None:
        if decomp.n_cons == 0:
            return np.empty(0, dtype=np.float64)
        raise RuntimeError(
            f"OA {add_regularization} regularization requires NLP dual multipliers, "
            "but the selected NLP backend did not return constraint duals."
        )
    lam = np.asarray(multipliers, dtype=np.float64).reshape(-1)
    if lam.shape != (decomp.n_cons,):
        raise RuntimeError(
            f"OA {add_regularization} regularization received {lam.size} NLP dual "
            f"multipliers for {decomp.n_cons} constraint rows."
        )
    return lam


def _build_derivative_regularization_data(
    decomp: _DecomposedProblem,
    add_regularization: str,
    x_star: np.ndarray,
    multipliers: Optional[np.ndarray],
) -> _DerivativeRegularizationData:
    """Build Lagrangian gradient/Hessian data for derivative ROA modes."""
    x = np.asarray(x_star, dtype=np.float64)
    if x.shape != (decomp.n_vars,):
        raise ValueError(
            f"regularization reference point has shape {x.shape}; expected ({decomp.n_vars},)."
        )

    lam = _constraint_multipliers_for_regularization(decomp, add_regularization, multipliers)
    try:
        grad = np.asarray(decomp.evaluator.evaluate_gradient(x), dtype=np.float64).reshape(-1)
        if decomp.n_cons:
            jac = np.asarray(decomp.evaluator.evaluate_jacobian(x), dtype=np.float64)
            grad = grad + jac.T @ lam
    except Exception as exc:
        raise RuntimeError(
            f"OA {add_regularization} regularization requires NLP gradient and Jacobian "
            "access for the Lagrangian."
        ) from exc
    if grad.shape != (decomp.n_vars,):
        raise RuntimeError(
            f"OA {add_regularization} regularization produced a Lagrangian gradient "
            f"with shape {grad.shape}; expected ({decomp.n_vars},)."
        )

    # A fixed-integer NLP is already first-order stationary in continuous
    # variables up to bound multipliers. Match MindtPy's intent by using the
    # reduced Lagrangian gradient to guide only discrete moves.
    if decomp.int_indices:
        reduced_grad = np.zeros_like(grad)
        reduced_grad[np.asarray(decomp.int_indices, dtype=np.intp)] = grad[decomp.int_indices]
        grad = reduced_grad

    hess = None
    if add_regularization in _HESSIAN_REGULARIZATION_MODES:
        try:
            hess = np.asarray(
                decomp.evaluator.evaluate_lagrangian_hessian(x, 1.0, lam),
                dtype=np.float64,
            )
        except Exception as exc:
            raise RuntimeError(
                f"OA {add_regularization} regularization requires NLP Hessian access "
                "for the Lagrangian."
            ) from exc
        if hess.shape != (decomp.n_vars, decomp.n_vars):
            raise RuntimeError(
                f"OA {add_regularization} regularization received a Lagrangian Hessian "
                f"with shape {hess.shape}; expected ({decomp.n_vars}, {decomp.n_vars})."
            )
        hess = 0.5 * (hess + hess.T)

    return _DerivativeRegularizationData(target=x.copy(), gradient=grad, hessian=hess)


def _constraint_violation_data(evaluator, x) -> tuple[np.ndarray, np.ndarray]:
    """Return nonnegative row violations and active derivative signs."""
    if evaluator.n_constraints == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    vals = np.asarray(evaluator.evaluate_constraints(x), dtype=np.float64)
    cl, cu = _infer_constraint_bounds(evaluator)
    lower = np.zeros_like(vals)
    upper = np.zeros_like(vals)

    finite_lb = cl > -1e19
    finite_ub = cu < 1e19
    lower[finite_lb] = np.maximum(cl[finite_lb] - vals[finite_lb], 0.0)
    upper[finite_ub] = np.maximum(vals[finite_ub] - cu[finite_ub], 0.0)

    use_upper = upper >= lower
    violations = np.where(use_upper, upper, lower)
    signs = np.where(violations > 0, np.where(use_upper, 1.0, -1.0), 0.0)
    return violations, signs


def _constraint_violation_merit(evaluator, x, feasibility_norm: str) -> float:
    """Compute the selected feasibility violation merit at ``x``."""
    violations, _signs = _constraint_violation_data(evaluator, x)
    if violations.size == 0:
        return 0.0
    if feasibility_norm == "L1":
        return float(np.sum(violations))
    if feasibility_norm == "L2":
        return float(np.dot(violations, violations))
    return float(np.max(violations))


class _FeasibilityEvaluator:
    """Bounds-only NLP evaluator that minimizes constraint violation merit."""

    def __init__(self, evaluator, lb, ub, feasibility_norm: str):
        self._eval = evaluator
        self._lb = np.asarray(lb, dtype=np.float64)
        self._ub = np.asarray(ub, dtype=np.float64)
        self._feasibility_norm = feasibility_norm

    @property
    def n_variables(self):
        return self._eval.n_variables

    @property
    def n_constraints(self):
        return 0

    @property
    def timing_bucket(self):
        """Forward the wrapped evaluator's layer (issue #74).

        Same reason as ``solver.py``'s cut-augmented proxy: this class
        enumerates its members explicitly rather than delegating through
        ``__getattr__``, so an attribute on the wrapped evaluator does not reach
        ``nlp_ipopt``'s ``_charge_evaluator`` on its own. Without this, every OA
        feasibility subproblem falls to the "undeclared" arm, which both logs a
        warning aimed at *external* duck-typed evaluators and leaves the
        derivative-callback time charged to the enclosing region -- the layer
        profile over-reports that layer by exactly the restoration cost.
        """
        return self._eval.timing_bucket

    @property
    def variable_bounds(self):
        return self._lb, self._ub

    def evaluate_objective(self, x):
        return _constraint_violation_merit(self._eval, x, self._feasibility_norm)

    def evaluate_gradient(self, x):
        violations, signs = _constraint_violation_data(self._eval, x)
        if violations.size == 0 or np.all(violations <= 0):
            return np.zeros(self.n_variables, dtype=np.float64)

        try:
            jac = np.asarray(self._eval.evaluate_jacobian(x), dtype=np.float64)
        except Exception:
            return np.zeros(self.n_variables, dtype=np.float64)

        if self._feasibility_norm == "L1":
            weights = signs
        elif self._feasibility_norm == "L2":
            weights = 2.0 * violations * signs
        else:
            weights = np.zeros_like(violations)
            weights[int(np.argmax(violations))] = signs[int(np.argmax(violations))]
        return np.asarray(weights @ jac, dtype=np.float64)

    def evaluate_hessian(self, x):
        return np.zeros((self.n_variables, self.n_variables), dtype=np.float64)

    def evaluate_lagrangian_hessian(self, x, obj_factor, lagrange):
        return np.zeros((self.n_variables, self.n_variables), dtype=np.float64)

    def evaluate_constraints(self, x):
        return np.empty(0, dtype=np.float64)

    def evaluate_jacobian(self, x):
        return np.empty((0, self.n_variables), dtype=np.float64)


def _elastic_restoration_enabled() -> bool:
    """``DISCOPT_OA_ELASTIC_RESTORATION``: pose the OA feasibility subproblem as a
    constrained elastic NLP instead of an unconstrained violation merit.

    Default-**ON** since the #1141 graduation panel; ``=0`` is the opt-out. It
    changes which point the feasibility cut is built at, hence the master's rows and
    its dual bound — CLAUDE.md §5 regime 2 — so it shipped default-OFF until that
    panel. Over the 119 vendored MINLPLib instances it is **outcome-neutral**:
    0 soundness violations, certificates 23/23, 0 bounds moved, wall −1.5 %, and on
    all 7 rows where it actually runs the status, objective and wall are unchanged
    while ``Error_In_Step_Computation`` failures turn into convergences
    (``m3`` 313 -> 0, ``clay0303hfsg`` 46 -> 0). It pays on the class the issue is
    about: 2.3x on ``meanvarx`` (the one real corpus row of that class, same
    certificate) and 5–8x on reconstructions of ``portfol_classical050_1``.

    Applies **only on a model whose constraints are all certified convex** (the
    caller passes the mask). That gate is not a tuning knob, it is the condition
    under which the elastic subproblem means anything: on a convex feasible set it
    is a convex NLP, so its solution is the *global* minimum-violation point and
    the restoration actually certifies something. On a nonconvex model it is one
    more local solve — and, measured, a more expensive one. Every corpus row where
    the elastic form was slower was nonconvex and produced no incumbent in either
    arm (`bchoco06/07/08`, `beuster`, `heatexch_gen2`: +3.6 to +14.1 s each,
    `constraints_convex=False`, `incumbent=False`); every convex row was neutral or
    faster. See ``docs/dev/performance-plan.md`` §25.
    """
    return os.environ.get("DISCOPT_OA_ELASTIC_RESTORATION", "1") not in (
        "0",
        "",
        "false",
        "False",
    )


def _unresolved_configs_block_certificate() -> bool:
    """Does an NLP-unresolved integer configuration withhold OA's certified bound?

    No, by default. C-35 stopped treating a non-rigorous fixed-NLP failure as an
    infeasibility proof: such a configuration gets **no** no-good cut, only OA and
    feasibility linearizations of convex rows, which are valid everywhere. The
    master is therefore still a relaxation over that configuration, and
    ``certified_LB`` is promoted only from sources that are (a valid master with no
    local cut, the continuous NLP, convex bounding, a global-valid external bound).
    A certified bound that meets the incumbent thus already proves that no
    unresolved configuration can beat it. C-35 additionally withheld the bound and
    the ``optimal`` status whenever any configuration was unresolved; that second
    guard proves nothing the bound does not, and it cost every certificate on a
    class where the fixed NLP fails on the infeasible assignments.

    Measured on ``tls2`` (#1537): OA closes ``LB = UB = 5.3`` in 0.34 s, but 5 of its
    6 fixed NLPs end in ``error`` on infeasible assignments, so the route returned
    ``feasible`` and handed the instance to the spatial fallback, which spent
    ~25 s re-proving it -- at every row-scale span, and past the budget at span 3
    and 6. The C-35 witnesses (``test_c35_oa_nogood_nlp_failure.py``) still refuse
    to certify, because there the master's bound at the failed configuration stays
    below the incumbent.

    Not the default only as an opt-out: ``DISCOPT_OA_UNRESOLVED_BLOCKS_CERT=1``
    restores the C-35 downgrade for A/B. The no-incumbent exit is unchanged either
    way -- it still never reports a certified ``infeasible`` over an unresolved
    configuration.
    """
    return os.environ.get("DISCOPT_OA_UNRESOLVED_BLOCKS_CERT", "0") not in (
        "0",
        "",
        "false",
        "False",
    )


class _ElasticFeasibilityEvaluator:
    """The OA feasibility subproblem as a *constrained* elastic NLP (#1141).

    :class:`_FeasibilityEvaluator` poses restoration as an **unconstrained**
    minimization of a violation merit, and reports a **zero** Hessian for it. That
    is not a modelling nicety — it is the reason restoration never converges. With
    no constraints, an interior-point method's KKT matrix is ``σ_f ∇²f + Σ``, and
    ``σ_f ∇²f`` is identically zero here; away from the variable bounds ``Σ`` is
    tiny too, so the matrix is numerically singular, inertia correction runs out,
    and the solve exits ``Error_In_Step_Computation``. #1141 measured exactly that
    on ``portfol_classical050_1``: **0 of 60** restorations converged, 57 of them
    with code −3, and switching the merit norm (L1 / L2 / L∞) changed nothing —
    because the norm is not what is zero, the Hessian is.

    This is the textbook elastic formulation instead (Fletcher & Leyffer 1994;
    what BONMIN and SHOT solve), over ``z = [x | u]``::

        min  ‖u‖   s.t.   cl ≤ g(x) ± u ≤ cu,   u ≥ 0,   integers fixed

    with one slack per constraint row for ``L1``/``L2`` and a single shared slack
    for ``L_infinity``. Three properties matter:

    * it is **smooth** — the ``max``/``abs`` of the merit moves into the
      constraints, where an IPM handles it natively;
    * it has **real constraints and a real Hessian** — the ``x`` block is the
      original problem's Lagrangian Hessian and the ``u`` block is ``2I`` (L2) or
      structurally carried by the constraint Jacobian (L1/L∞), so the KKT system
      is the one the solver was designed for rather than a bordered zero;
    * its start is **feasible by construction** — ``u`` is initialised to the
      violation at the master point, so the IPM begins inside its own feasible
      set and any progress it makes strictly reduces the violation.

    The point handed back is the ``x`` block. Soundness is unchanged either way:
    the caller only uses the point to *linearize at*, and an OA cut taken at any
    point is a supporting hyperplane of a convex constraint.
    """

    def __init__(self, evaluator, lb, ub, feasibility_norm: str):
        from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

        self._eval = evaluator
        self._lb = np.asarray(lb, dtype=np.float64)
        self._ub = np.asarray(ub, dtype=np.float64)
        self._norm = feasibility_norm
        self._n = int(evaluator.n_variables)
        cl, cu = _infer_constraint_bounds(evaluator)
        self._cl = np.asarray(cl, dtype=np.float64)
        self._cu = np.asarray(cu, dtype=np.float64)
        # One elastic row per FINITE constraint bound. An equality contributes
        # both, which is what makes ``|g| <= u`` come out of a formulation that
        # only ever writes ``<=``.
        rows: list[tuple[int, int]] = []  # (original row, +1 upper / -1 lower)
        for i in range(self._cl.shape[0]):
            if self._cu[i] < 1e19:
                rows.append((i, +1))
            if self._cl[i] > -1e19:
                rows.append((i, -1))
        self._rows = rows
        # Slack layout: one per original row, or a single shared one for L∞.
        self._shared = feasibility_norm not in ("L1", "L2")
        self._k = 1 if self._shared else self._cl.shape[0]
        self._row_orig = np.array([i for i, _ in rows], dtype=np.int64)
        self._row_side = np.array([float(sd) for _, sd in rows], dtype=np.float64)
        self._row_slack = (
            np.zeros(len(rows), dtype=np.int64) if self._shared else self._row_orig.copy()
        )
        # #2470: the sparse protocol when the wrapped evaluator has it. The dense
        # Hessian and Jacobian below are (n+k)^2 and rows x (n+k) doubles: on
        # ``squfl030-100persp`` the restoration NLP reached 9.5 GB and ran 287 s
        # against a 30 s limit (its wall check is per iteration, and one iteration
        # outlived it), where the problem's own NLPs run in 0.8 GB.
        self._sparse = bool(
            hasattr(evaluator, "has_sparse_structure") and evaluator.has_sparse_structure()
        )
        if self._sparse:
            jr, jc = (np.asarray(a, dtype=np.int64) for a in evaluator.jacobian_structure())
            order = np.argsort(jr, kind="stable")
            starts = np.searchsorted(jr[order], np.arange(self._cl.shape[0] + 1))
            src, e_rows, e_cols = [], [], []
            for r, i in enumerate(self._row_orig):
                pos = order[starts[i] : starts[i + 1]]
                src.append(pos)
                e_rows.append(np.full(pos.shape[0], r, dtype=np.int64))
                e_cols.append(jc[pos])
            n_rows = len(rows)
            self._jac_src = np.concatenate(src) if src else np.zeros(0, dtype=np.int64)
            self._jac = (
                np.concatenate(e_rows + [np.arange(n_rows, dtype=np.int64)]),
                np.concatenate(e_cols + [self._n + self._row_slack]),
            )
            hr, hc = (np.asarray(a, dtype=np.int64) for a in evaluator.hessian_structure())
            self._n_hbase = int(hr.shape[0])
            if feasibility_norm == "L2":
                u_idx = np.arange(self._n, self._n + self._k, dtype=np.int64)
                self._hess = (np.concatenate([hr, u_idx]), np.concatenate([hc, u_idx]))
            else:
                self._hess = (hr, hc)

    # -- layout ----------------------------------------------------------------
    @property
    def n_variables(self) -> int:
        return self._n + self._k

    @property
    def n_constraints(self) -> int:
        return len(self._rows)

    @property
    def timing_bucket(self):
        """Forward the wrapped evaluator's layer (issue #74). See
        :class:`_FeasibilityEvaluator.timing_bucket` for why this is explicit."""
        return self._eval.timing_bucket

    @property
    def variable_bounds(self):
        return (
            np.concatenate([self._lb, np.zeros(self._k)]),
            np.concatenate([self._ub, np.full(self._k, 1e20)]),
        )

    def constraint_bounds(self) -> list[tuple[float, float]]:
        """Row bounds for the elastic rows, in this evaluator's own row order."""
        out: list[tuple[float, float]] = []
        for i, side in self._rows:
            if side > 0:
                out.append((-1e20, float(self._cu[i])))
            else:
                out.append((float(self._cl[i]), 1e20))
        return out

    def _slack_of(self, i: int) -> int:
        return 0 if self._shared else i

    def start_point(self, x0: np.ndarray) -> np.ndarray:
        """``[x0 | violation(x0)]`` — elastic-feasible by construction."""
        violations, _signs = _constraint_violation_data(self._eval, x0)
        if self._shared:
            u = np.array([float(np.max(violations)) if violations.size else 0.0])
        else:
            u = np.asarray(violations, dtype=np.float64).copy()
        return np.concatenate([np.asarray(x0, dtype=np.float64), np.maximum(u, 0.0)])

    # -- sparse protocol (only when the wrapped evaluator has it) ----------------
    def has_sparse_structure(self) -> bool:
        return self._sparse

    def jacobian_structure(self) -> tuple[np.ndarray, np.ndarray]:
        return self._jac

    def evaluate_jacobian_values(self, z):
        x = np.asarray(z, dtype=np.float64)[: self._n]
        base = np.asarray(self._eval.evaluate_jacobian_values(x), dtype=np.float64).ravel()
        return np.concatenate([base[self._jac_src], -self._row_side])

    def hessian_structure(self) -> tuple[np.ndarray, np.ndarray]:
        return self._hess

    def _original_multipliers(self, lagrange) -> np.ndarray:
        # Both sides write ``+g_i``, so a row's multiplier accumulates with the
        # same sign whichever bound it came from.
        lam = np.asarray(lagrange, dtype=np.float64).ravel()[: self._row_orig.shape[0]]
        lam_orig = np.zeros(self._cl.shape[0], dtype=np.float64)
        np.add.at(lam_orig, self._row_orig[: lam.shape[0]], lam)
        return lam_orig

    def evaluate_hessian_values(self, z, obj_factor, lagrange):
        x = np.asarray(z, dtype=np.float64)[: self._n]
        # ``obj_factor = 0`` for the x block: the elastic objective touches only u.
        base = np.asarray(
            self._eval.evaluate_hessian_values(x, 0.0, self._original_multipliers(lagrange)),
            dtype=np.float64,
        ).ravel()
        if self._norm != "L2":
            return base
        return np.concatenate([base, np.full(self._k, 2.0 * float(obj_factor))])

    # -- objective -------------------------------------------------------------
    def evaluate_objective(self, z):
        u = np.asarray(z, dtype=np.float64)[self._n :]
        if self._norm == "L2":
            return float(np.dot(u, u))
        return float(np.sum(u))

    def evaluate_gradient(self, z):
        g = np.zeros(self.n_variables, dtype=np.float64)
        if self._norm == "L2":
            g[self._n :] = 2.0 * np.asarray(z, dtype=np.float64)[self._n :]
        else:
            g[self._n :] = 1.0
        return g

    def evaluate_hessian(self, z):
        h = np.zeros((self.n_variables, self.n_variables), dtype=np.float64)
        if self._norm == "L2":
            idx = np.arange(self._n, self.n_variables)
            h[idx, idx] = 2.0
        return h

    def evaluate_lagrangian_hessian(self, z, obj_factor, lagrange):
        h = np.zeros((self.n_variables, self.n_variables), dtype=np.float64)
        if self._norm == "L2":
            idx = np.arange(self._n, self.n_variables)
            h[idx, idx] = 2.0 * float(obj_factor)
        x = np.asarray(z, dtype=np.float64)[: self._n]
        lam = np.asarray(lagrange, dtype=np.float64).ravel()
        # Both sides write ``+g_i``, so a row's multiplier accumulates with the
        # same sign whichever bound it came from.
        lam_orig = np.zeros(self._cl.shape[0], dtype=np.float64)
        for r, (i, _side) in enumerate(self._rows):
            if r < lam.shape[0]:
                lam_orig[i] += lam[r]
        # ``obj_factor = 0``: the elastic objective touches only the ``u`` block,
        # which is filled above; the ``x`` block is purely the constraints'.
        hx = np.asarray(self._eval.evaluate_lagrangian_hessian(x, 0.0, lam_orig), dtype=np.float64)
        h[: self._n, : self._n] = hx
        return h

    # -- constraints -----------------------------------------------------------
    def evaluate_constraints(self, z):
        z = np.asarray(z, dtype=np.float64)
        x, u = z[: self._n], z[self._n :]
        g = np.asarray(self._eval.evaluate_constraints(x), dtype=np.float64)
        return g[self._row_orig] - self._row_side * u[self._row_slack]

    def evaluate_jacobian(self, z):
        z = np.asarray(z, dtype=np.float64)
        x = z[: self._n]
        jg = np.asarray(self._eval.evaluate_jacobian(x), dtype=np.float64)
        j = np.zeros((len(self._rows), self.n_variables), dtype=np.float64)
        for r, (i, side) in enumerate(self._rows):
            j[r, : self._n] = jg[i]
            j[r, self._n + self._slack_of(i)] = -float(side)
        return j


def _solve_feasibility_subproblem(
    evaluator,
    lb,
    ub,
    int_indices,
    x_master,
    nlp_solver,
    feasibility_norm,
    max_wall_time: Optional[float] = None,
    constraint_convex_mask: Optional[list[bool]] = None,
):
    """Solve feasibility problem with fixed integers.

    Minimizes the selected violation norm over the continuous variables with
    the master integer assignment fixed. If that bounded feasibility NLP cannot
    improve the master point, return the clipped master point so OA can still
    generate cuts deterministically.
    """
    sub_lb = lb.copy()
    sub_ub = ub.copy()
    for idx in int_indices:
        val = _round_integral_to_bounds(x_master[idx], lb[idx], ub[idx])
        sub_lb[idx] = val
        sub_ub[idx] = val

    x0 = np.clip(x_master[: evaluator.n_variables], sub_lb, sub_ub)
    best_x = x0
    best_merit = _constraint_violation_merit(evaluator, x0, feasibility_norm)

    try:
        if (
            _elastic_restoration_enabled()
            and evaluator.n_constraints > 0
            and bool(constraint_convex_mask)
            and all(constraint_convex_mask or ())
        ):
            x_feas = _solve_elastic_restoration(
                evaluator, sub_lb, sub_ub, x0, feasibility_norm, max_wall_time
            )
        else:
            proxy = _FeasibilityEvaluator(evaluator, sub_lb, sub_ub, feasibility_norm)
            # ``_solve_nlp_attempt`` rather than ``_solve_nlp``: the two differ only
            # in whether the subsolver's verdict survives, and #1141's whole
            # diagnosis turned on that verdict. Restoration falls back to the
            # clipped master point on failure, so a run where it NEVER converges
            # looks, from the outside, exactly like one where it always did.
            attempt = _solve_nlp_attempt(
                proxy, sub_lb, sub_ub, nlp_solver, x0=x0, max_wall_time=max_wall_time
            )
            raw = attempt.raw_status
            _RESTORATION_OUTCOMES[("merit", "ok" if raw in (0, 1) else f"raw={raw}")] += 1
            x_feas = attempt.x
        if x_feas is not None:
            candidate = np.clip(np.asarray(x_feas, dtype=np.float64), sub_lb, sub_ub)
            candidate_merit = _constraint_violation_merit(evaluator, candidate, feasibility_norm)
            if candidate_merit <= best_merit + 1e-9:
                best_x = candidate
    except Exception as exc:  # noqa: BLE001 - falls back to the clipped master point
        logger.debug(
            "OA feasibility restoration failed, keeping the clipped master point: %s: %s",
            type(exc).__name__,
            exc,
        )

    return best_x


#: Restoration outcomes of the LAST solve, by subsolver status label. Read by the
#: callback trace and by the panels; reset per ``solve_lp_nlp_bb`` call.
#:
#: #1141's diagnosis needed this and had to add it by hand: the shipped code
#: swallowed the restoration's outcome entirely (it falls back to the clipped
#: master point either way), so "restoration converged 0 of 60 times" was
#: invisible from the outside and the loop reported cuts as if they had been
#: built at a converged point.
_RESTORATION_OUTCOMES: Counter = Counter()


def _solve_elastic_restoration(
    evaluator,
    sub_lb,
    sub_ub,
    x0,
    feasibility_norm: str,
    max_wall_time: Optional[float],
):
    """Solve the elastic feasibility subproblem; return the ``x`` block or ``None``.

    Records the subsolver's own status in :data:`_RESTORATION_OUTCOMES` so a run
    that never converges says so instead of looking like one that did.
    """
    from discopt.solvers.nlp_pounce import solve_nlp

    proxy = _ElasticFeasibilityEvaluator(evaluator, sub_lb, sub_ub, feasibility_norm)
    if proxy.n_constraints == 0:
        return None
    opts = pounce_option_defaults()
    opts.update({"max_iter": 200})
    if max_wall_time is not None:
        opts["max_wall_time"] = max(float(max_wall_time), _NLP_WALL_FLOOR_S)
    result = solve_nlp(
        # ``solve_nlp`` is annotated against the concrete ``NLPEvaluator`` but
        # consumes it structurally (``_IpoptCallbacks`` calls the same seven
        # methods on whatever it is given) -- which is exactly how the sibling
        # ``_FeasibilityEvaluator`` reaches it, via the untyped ``_solve_nlp``
        # helper. The cast records that this class satisfies the same duck-typed
        # contract rather than widening it.
        cast(Any, proxy),
        proxy.start_point(x0),
        constraint_bounds=proxy.constraint_bounds(),
        options=opts,
    )
    raw = getattr(result, "raw_status", None)
    _RESTORATION_OUTCOMES[("elastic", "ok" if raw in (0, 1) else f"raw={raw}")] += 1
    if result.x is None:
        return None
    return np.asarray(result.x, dtype=np.float64)[: evaluator.n_variables]


def _is_integer_feasible(decomp: _DecomposedProblem, x: np.ndarray, tol: float = 1e-5) -> bool:
    """Return True when all discrete coordinates are integral within tolerance."""
    return all(abs(float(x[idx]) - round(float(x[idx]))) <= tol for idx in decomp.int_indices)


def _snap_integer_assignment(decomp: _DecomposedProblem, x: np.ndarray) -> np.ndarray:
    """Clip a point to bounds and round discrete variables to valid integer values."""
    snapped = np.clip(np.asarray(x, dtype=np.float64), decomp.lb, decomp.ub)
    for idx in decomp.int_indices:
        snapped[idx] = _round_integral_to_bounds(snapped[idx], decomp.lb[idx], decomp.ub[idx])
    return snapped


def _integer_assignment_key(decomp: _DecomposedProblem, x: np.ndarray) -> tuple[float, ...]:
    """Return a stable rounded assignment key for the model's discrete variables."""
    return tuple(
        _round_integral_to_bounds(float(x[idx]), decomp.lb[idx], decomp.ub[idx])
        for idx in decomp.int_indices
    )


def _append_binary_no_good_projection_cut(
    decomp: _DecomposedProblem,
    assignment: tuple[float, ...],
    n_master: int,
    a_rows: "_MasterRows",
    b_rows: list[float],
) -> bool:
    """Append a binary assignment exclusion cut to the projection MILP."""
    if decomp.general_integer_indices or not decomp.binary_indices:
        # General-integer assignment exclusion needs an orthogonality cut or
        # auxiliary encoding. Keep this projection cut binary-only for now; the
        # pump still detects repeats and returns the best feasible point found.
        return False

    assignment_by_index = dict(zip(decomp.int_indices, assignment))
    cols = np.asarray(sorted(set(decomp.binary_indices)), dtype=np.intp)
    if cols.size and int(cols[-1]) >= n_master:
        raise ValueError("binary no-good row exceeds the projection MILP's columns")
    vals = np.array([1.0 if assignment_by_index[i] >= 0.5 else -1.0 for i in cols.tolist()])
    a_rows.append_entries(cols, vals)
    b_rows.append(float(np.count_nonzero(vals > 0.0) - 1))
    return True


def _solve_integer_projection_mip(
    decomp: _DecomposedProblem,
    target: np.ndarray,
    seen_assignments: set[tuple[float, ...]],
    projection_norm: str,
    time_limit: float,
    gap_tolerance: float,
    discrete_only: bool = True,
    projzerotol: float = 0.0,
    milp_solver: str = "auto",
) -> Optional[np.ndarray]:
    """Project the current point to a new integer assignment with a small MILP.

    The projection objective is L1 for ``L1`` and as a MILP-compatible surrogate
    for ``L2``. The fixed-integer feasibility NLP still scores candidates with
    the requested L2 merit. ``L_infinity`` uses one shared deviation variable.
    By default the distance is computed over discrete variables only, matching
    discopt's original FP semantics; ``discrete_only=False`` also penalizes
    continuous-variable movement in the projection MILP.
    """
    try:
        from discopt.solvers import SolveStatus
        from discopt.solvers.lp_backend import get_milp_solver

        solve_milp = get_milp_solver(backend=milp_solver)
    except ImportError:
        return None

    target = np.clip(np.asarray(target, dtype=np.float64), decomp.lb, decomp.ub)
    if projzerotol > 0.0:
        zeroable = (np.abs(target) <= projzerotol) & (decomp.lb <= 0.0) & (decomp.ub >= 0.0)
        target = target.copy()
        target[zeroable] = 0.0
    n_vars = decomp.n_vars
    distance_indices = list(decomp.int_indices if discrete_only else range(n_vars))
    if not distance_indices:
        return _snap_integer_assignment(decomp, target)
    use_linf = projection_norm == "L_infinity"

    a_ub_rows = _MasterRows()
    b_ub_vals: list[float] = []
    a_eq_rows = _MasterRows()
    b_eq_vals: list[float] = []

    if use_linf:
        deviation_index = n_vars
        n_master = n_vars + 1
        c = np.zeros(n_master, dtype=np.float64)
        c[deviation_index] = 1.0
        bounds = list(zip(decomp.lb.tolist(), decomp.ub.tolist()))
        bounds.append((0.0, 1e20))

        for idx in distance_indices:
            a_ub_rows.append_entries([idx, deviation_index], [1.0, -1.0])
            b_ub_vals.append(float(target[idx]))
            a_ub_rows.append_entries([idx, deviation_index], [-1.0, -1.0])
            b_ub_vals.append(float(-target[idx]))
    else:
        n_dev = len(distance_indices)
        n_master = n_vars + n_dev
        c = np.zeros(n_master, dtype=np.float64)
        bounds = list(zip(decomp.lb.tolist(), decomp.ub.tolist()))
        for j, idx in enumerate(distance_indices):
            dev_idx = n_vars + j
            c[dev_idx] = 1.0
            width = max(float(decomp.ub[idx] - decomp.lb[idx]), 1.0)
            bounds.append((0.0, width))

            a_ub_rows.append_entries([idx, dev_idx], [1.0, -1.0])
            b_ub_vals.append(float(target[idx]))
            a_ub_rows.append_entries([idx, dev_idx], [-1.0, -1.0])
            b_ub_vals.append(float(-target[idx]))

    for row, rhs, sense in zip(
        decomp.linear_A_rows,
        decomp.linear_b_rows,
        decomp.linear_senses,
    ):
        cols, vals, length = _row_nonzeros(row)
        if length != n_vars:
            raise ValueError(f"linear row has {length} coefficients, expected {n_vars}")
        if sense == "<=":
            a_ub_rows.append_entries(cols, vals)
            b_ub_vals.append(rhs)
        elif sense == ">=":
            a_ub_rows.append_entries(cols, -vals)
            b_ub_vals.append(-rhs)
        elif sense == "==":
            a_eq_rows.append_entries(cols, vals)
            b_eq_vals.append(rhs)

    for assignment in seen_assignments:
        _append_binary_no_good_projection_cut(decomp, assignment, n_master, a_ub_rows, b_ub_vals)

    integrality = np.zeros(n_master, dtype=np.int32)
    integrality[:n_vars] = decomp.integrality
    result = solve_milp(
        c=c,
        A_ub=a_ub_rows.to_csr(n_master),
        b_ub=np.asarray(b_ub_vals, dtype=np.float64) if b_ub_vals else None,
        A_eq=a_eq_rows.to_csr(n_master),
        b_eq=np.asarray(b_eq_vals, dtype=np.float64) if b_eq_vals else None,
        bounds=bounds,
        integrality=integrality,
        time_limit=max(float(time_limit), 0.0),
        gap_tolerance=gap_tolerance,
    )
    if result.status not in (SolveStatus.OPTIMAL, SolveStatus.ITERATION_LIMIT):
        return None
    if result.x is None:
        return None
    return _snap_integer_assignment(decomp, result.x[:n_vars])


def _run_feasibility_pump(
    model: Model,
    decomp: _DecomposedProblem,
    *,
    nlp_solver: str,
    initial_point: Optional[np.ndarray],
    time_limit: float,
    gap_tolerance: float,
    max_iterations: int,
    feasibility_norm: str,
    add_no_good_cuts: bool,
    fp_main_norm: Optional[str] = None,
    fp_mipgap: Optional[float] = None,
    fp_discrete_only: bool = True,
    fp_projzerotol: float = 0.0,
    milp_solver: str = "auto",
) -> _FeasibilityPumpResult:
    """Run a bounded MindtPy-style feasibility pump."""
    t_start = time.perf_counter()
    feasibility_norm = _normalize_feasibility_norm(feasibility_norm)
    projection_norm = _normalize_feasibility_norm(
        feasibility_norm if fp_main_norm is None else fp_main_norm
    )
    projection_gap = (
        float(gap_tolerance)
        if fp_mipgap is None
        else _normalize_nonnegative_float("fp_mipgap", fp_mipgap)
    )
    projzerotol = _normalize_nonnegative_float("fp_projzerotol", fp_projzerotol)
    evaluator = decomp.evaluator
    x_relax, obj_relax = _solve_nlp_relaxation(
        evaluator,
        decomp.lb,
        decomp.ub,
        nlp_solver,
        initial_point=initial_point,
        max_wall_time=_remaining_wall(t_start, time_limit),
    )
    if x_relax is None:
        current = _default_nlp_start(decomp.lb, decomp.ub)
    else:
        current = np.clip(np.asarray(x_relax, dtype=np.float64), decomp.lb, decomp.ub)

    best_x: Optional[np.ndarray] = None
    best_obj: Optional[float] = None
    best_near_x: Optional[np.ndarray] = current.copy()
    best_near_merit = _constraint_violation_merit(evaluator, current, feasibility_norm)

    def consider(point: np.ndarray, objective: Optional[float] = None) -> bool:
        nonlocal best_x, best_obj, best_near_x, best_near_merit
        x = np.clip(np.asarray(point, dtype=np.float64), decomp.lb, decomp.ub)
        merit = _constraint_violation_merit(evaluator, x, feasibility_norm)
        if merit < best_near_merit - 1e-9:
            best_near_merit = merit
            best_near_x = x.copy()
        if not _is_integer_feasible(decomp, x):
            return False
        if not _is_primal_feasible(evaluator, x):
            return False
        obj = float(evaluator.evaluate_objective(x)) if objective is None else float(objective)
        if best_obj is None or obj < best_obj:
            best_x = x.copy()
            best_obj = obj
        return True

    if x_relax is not None and consider(current, obj_relax):
        return _FeasibilityPumpResult(
            best_x=best_x,
            best_obj=best_obj,
            best_near_x=best_near_x,
            best_near_merit=best_near_merit,
        )

    seen_assignments: set[tuple[float, ...]] = set()
    iterations = 0
    mip_count = 0
    max_rounds = max(1, int(max_iterations))

    for iteration in range(max_rounds):
        if time.perf_counter() - t_start >= time_limit:
            break
        remaining = max(0.0, time_limit - (time.perf_counter() - t_start))
        projected = None
        if add_no_good_cuts:
            projected = _solve_integer_projection_mip(
                decomp,
                current,
                seen_assignments,
                projection_norm,
                remaining,
                projection_gap,
                discrete_only=bool(fp_discrete_only),
                projzerotol=projzerotol,
                milp_solver=milp_solver,
            )
            mip_count += 1
        if projected is None:
            projected = _snap_integer_assignment(decomp, current)

        assignment = _integer_assignment_key(decomp, projected)
        if assignment in seen_assignments:
            break
        seen_assignments.add(assignment)

        x_nlp, obj_nlp = _solve_nlp_subproblem(
            evaluator,
            decomp.lb,
            decomp.ub,
            decomp.int_indices,
            projected,
            nlp_solver,
            initial_point=projected,
            max_wall_time=_remaining_wall(t_start, time_limit),
        )
        iterations = iteration + 1
        if x_nlp is not None:
            current = x_nlp
            if consider(x_nlp, obj_nlp) and not add_no_good_cuts:
                break
            continue

        x_feas = _solve_feasibility_subproblem(
            evaluator,
            decomp.lb,
            decomp.ub,
            decomp.int_indices,
            projected,
            nlp_solver,
            feasibility_norm,
            max_wall_time=_remaining_wall(t_start, time_limit),
            constraint_convex_mask=decomp.oa_constraint_mask,
        )
        if x_feas is not None:
            current = x_feas
            if consider(x_feas) and not add_no_good_cuts:
                break
        else:
            current = projected

    return _FeasibilityPumpResult(
        best_x=best_x,
        best_obj=best_obj,
        best_near_x=best_near_x,
        best_near_merit=best_near_merit,
        iterations=iterations,
        mip_count=mip_count,
    )


# ── Cut Generation ────────────────────────────────────────────


def _constraint_cut_global_valid(
    constraint_convex_mask,
    constraint_id: Optional[int],
    original_sense: str,
    equality_relaxation: bool,
) -> bool:
    if equality_relaxation and original_sense == "==":
        return False
    if constraint_convex_mask is None or constraint_id is None:
        return True
    return bool(constraint_convex_mask[constraint_id])


def _append_master_cut(
    oa_A_rows,
    oa_b_rows,
    coeffs,
    rhs,
    oa_cut_relaxable=None,
    relaxable=True,
    cut_provenance: Optional[MIPNLPCutProvenance] = None,
    source: Optional[str] = None,
    global_valid: bool = True,
    local_valid: bool = True,
    supporting_point=None,
    violation: Optional[float] = None,
    constraint_id: Optional[int] = None,
    objective_id: Optional[str] = None,
):
    """Append a master cut and optional slack-relaxability metadata.

    The row is stored as a :class:`_SparseRow` (#2387): the master builders read
    its nonzeros, which are exactly the dense row's, and every other reader sees
    the same values through ``__array__``/``__len__``.
    """
    coeffs = coeffs if isinstance(coeffs, _SparseRow) else _SparseRow.from_dense(coeffs)
    oa_A_rows.append(coeffs)
    oa_b_rows.append(rhs)
    if oa_cut_relaxable is not None:
        oa_cut_relaxable.append(bool(relaxable))
    if cut_provenance is not None and source is not None:
        cut_provenance.add_row(
            source,
            coeffs,
            rhs,
            global_valid=global_valid,
            local_valid=local_valid,
            supporting_point=supporting_point,
            violation=violation,
            constraint_id=constraint_id,
            objective_id=objective_id,
        )


#: #1064 §6 telemetry: how many perspective strengthenings were actually
#: applied to objective epigraph rows this process. A panel arm that reports
#: zero here measured the control twice, whatever the flag said.
_PERSPECTIVE_OA_CUT_APPLIED: list[int] = [0]


def _perspective_oa_terms_enabled() -> bool:
    """Thin re-export so ``oa.py`` does not import ``solver.py`` (cycle)."""
    from discopt._relax.perspective import perspective_oa_cut_enabled

    return perspective_oa_cut_enabled()


def _perspective_row_cut_enabled() -> bool:
    """Thin re-export, as :func:`_perspective_oa_terms_enabled`."""
    from discopt._relax.perspective import perspective_row_cut_enabled

    return perspective_row_cut_enabled()


class _PerspectiveRowState:
    """#2021 §3: the split rows of one solve and their CLAUDE.md §6 counters.

    ``applied`` counts cuts that were replaced by their split form;
    ``id_mismatch`` counts cuts left alone because the library's own tangent at
    the support point did not match the detected row's -- the row id did not
    name the row the detector read, so the split is refused for that cut.
    """

    __slots__ = ("by_row", "applied", "id_mismatch")

    def __init__(self, terms):
        self.by_row = {t.row: t for t in terms}
        self.applied = 0
        self.id_mismatch = 0


class _PerspectiveRowEpigraph:
    """#2021 §3: the disaggregated epigraph of every split quadratic row.

    One master column ``s`` per split coordinate of each
    :class:`~discopt._relax.perspective.PerspectiveRowTerm`, appended after every
    other master block, and a pool of two kinds of rows over them:

    * remainder rows ``R-tangent(x) + sum_i s_i <= rhs``
      (:meth:`PerspectiveRowTerm.remainder_cut`);
    * per-coordinate rows ``2 d_i r w_i - d_i r**2 z_i - s_i <= 0``
      (:meth:`PerspectiveRowTerm.perspective_references`).

    Every row is valid on the extended set ``{(x, s): x feasible, s_i = d_i
    w_i**2}``, which projects onto the whole feasible set, so they only ever
    tighten the master. The aggregate split cut is NOT replaced: it stays in the
    master's ordinary cut list, which is what makes the block purely additive --
    a pool row that never reaches a tree weakens nothing.

    A row is offered to the master when the master point violates it (the pool is
    rescored at every separation), so a reference that earns its place only at a
    later fractional point is not lost. ``emitted`` marks rows already in the
    master; ``remainder_rows``/``term_rows`` and ``offered`` are the CLAUDE.md §6
    counters.
    """

    def __init__(self, terms) -> None:
        self.terms = list(terms)
        self.offsets: list[int] = []
        self.positions: list[np.ndarray] = []
        col = 0
        for t in self.terms:
            pos = t.split_positions()
            self.offsets.append(col)
            self.positions.append(pos)
            col += int(pos.size)
        self.n_cols = col
        self._local = [{int(i): k for k, i in enumerate(pos)} for pos in self.positions]
        self.by_row = {t.row: j for j, t in enumerate(self.terms)}
        #: Remainder rows: ``(term, coeffs over n_vars, rhs)``.
        self.rem: list[tuple[int, np.ndarray, float]] = []
        #: Per-coordinate rows, column-wise for vectorised scoring:
        #: ``(w col, z col, s col offset in the block, d, r)``.
        self._w: list[int] = []
        self._z: list[int] = []
        self._s: list[int] = []
        self._d: list[float] = []
        self._r: list[float] = []
        self._seen: set[tuple[int, int, float]] = set()
        self._rem_seen: set[tuple[int, bytes]] = set()
        #: #2895: root-loop rows that ended slack, left out of :meth:`all_rows`.
        self.rem_dormant: set[int] = set()
        self.term_dormant: set[int] = set()
        self.rem_emitted: set[int] = set()
        self.term_emitted: set[int] = set()
        self.remainder_rows = 0
        self.term_rows = 0
        self.offered = 0
        self.separations = 0

    def _block_sum(self, j: int, x, start: int) -> float:
        b = start + self.offsets[j]
        return float(np.sum(x[b : b + self.positions[j].size]))

    def add_point(self, term_index: int, x, n_vars: int, *, s_sum: Optional[float] = None) -> None:
        """Pool the remainder tangent and the per-coordinate rows at ``x``.

        Duplicate references are dropped (the same point reached from the ECP
        hook and from :meth:`separate` pools once). ``s_sum``, when given, is the
        master's ``sum_i s_i`` for this row at ``x``; the remainder tangent is then
        pooled only if ``x`` violates it, which keeps the pool to rows that have
        cut off a master point.
        """
        t = self.terms[term_index]
        xv = np.asarray(x, dtype=np.float64).ravel()[:n_vars]
        if not np.all(np.isfinite(xv[t.W])) or not np.all(np.isfinite(xv[t.S])):
            return
        rem_key = (term_index, np.round(xv[t.W], 12).tobytes())
        if rem_key not in self._rem_seen:
            coeffs, rhs = t.remainder_cut(xv, n_vars)
            violated = s_sum is None or float(coeffs @ xv) + s_sum - rhs > 1e-9 * max(1.0, abs(rhs))
            if violated and np.all(np.isfinite(coeffs)) and np.isfinite(rhs):
                self._rem_seen.add(rem_key)
                self.rem.append((term_index, coeffs, float(rhs)))
                self.remainder_rows += 1
        base = self.offsets[term_index]
        local = self._local[term_index]
        for i, r in t.perspective_references(xv):
            d = float(t.d[i])
            if 2.0 * d * r <= _PERSPECTIVE_MIN_ROW_COEFF:
                continue  # says ``s >= 0``, which the column bound already says
            key = (term_index, int(i), float(r))
            if key in self._seen:
                continue
            self._seen.add(key)
            self._w.append(int(t.W[i]))
            self._z.append(int(t.z[i]))
            self._s.append(base + local[int(i)])
            self._d.append(d)
            self._r.append(float(r))
            self.term_rows += 1

    def _rem_row(self, k: int, n_master: int, start: int) -> tuple[np.ndarray, float]:
        j, coeffs, rhs = self.rem[k]
        row = np.zeros(n_master, dtype=np.float64)
        row[: coeffs.size] = coeffs
        b = start + self.offsets[j]
        row[b : b + self.positions[j].size] = 1.0
        return row, rhs

    def _term_row(self, k: int, n_master: int, start: int) -> np.ndarray:
        row = np.zeros(n_master, dtype=np.float64)
        d, r = self._d[k], self._r[k]
        row[self._w[k]] += 2.0 * d * r
        row[self._z[k]] -= d * r * r
        row[start + self._s[k]] = -1.0
        return row

    def all_rows(self, n_master: int, start: int) -> list[tuple[np.ndarray, float]]:
        """Every pooled row in master layout, marking each emitted."""
        rem = [k for k in range(len(self.rem)) if k not in self.rem_dormant]
        term = [k for k in range(len(self._d)) if k not in self.term_dormant]
        out = [self._rem_row(k, n_master, start) for k in rem]
        out += [(self._term_row(k, n_master, start), 0.0) for k in term]
        self.rem_emitted.update(rem)
        self.term_emitted.update(term)
        return out

    def _term_scores(self, x: np.ndarray, start: int) -> np.ndarray:
        """``a^T x`` of every pooled per-coordinate row (rhs 0)."""
        w = x[np.asarray(self._w, dtype=np.intp)]
        z = x[np.asarray(self._z, dtype=np.intp)]
        sv = x[start + np.asarray(self._s, dtype=np.intp)]
        d = np.asarray(self._d)
        r = np.asarray(self._r)
        return np.asarray(2.0 * d * r * w - d * r * r * z - sv, dtype=np.float64)

    def rest(self, x: Optional[np.ndarray], start: int, first: tuple[int, int]) -> None:
        """Make the rows pooled since ``first`` dormant unless active at ``x`` (#2895)."""
        for k in range(first[0], len(self.rem)):
            j, coeffs, rhs = self.rem[k]
            if x is None or float(coeffs @ x[: coeffs.size]) + self._block_sum(
                j, x, start
            ) < rhs - 1e-6 * max(1.0, abs(rhs)):
                self.rem_dormant.add(k)
        self.rem_emitted -= self.rem_dormant
        if len(self._d) > first[1]:
            slack = np.full(len(self._d), -np.inf) if x is None else self._term_scores(x, start)
            self.term_dormant.update(
                k for k in np.flatnonzero(slack < -1e-6).tolist() if k >= first[1]
            )
        self.term_emitted -= self.term_dormant

    def new_violated_rows(
        self, master_x, n_master: int, start: int, tol: float = 1e-9
    ) -> list[tuple[np.ndarray, float]]:
        """Pooled rows not yet in the master that ``master_x`` violates."""
        x = np.asarray(master_x, dtype=np.float64).ravel()
        if x.size < start + self.n_cols:
            return []
        out: list[tuple[np.ndarray, float]] = []
        for k, (j, coeffs, rhs) in enumerate(self.rem):
            if k in self.rem_emitted:
                continue
            value = float(coeffs @ x[: coeffs.size]) + self._block_sum(j, x, start)
            if value - rhs > tol * max(1.0, abs(rhs)):
                out.append(self._rem_row(k, n_master, start))
                self.rem_emitted.add(k)
                self.rem_dormant.discard(k)
        if self._d:
            scores = self._term_scores(x, start)
            for k in np.flatnonzero(scores > tol).tolist():
                if k in self.term_emitted:
                    continue
                out.append((self._term_row(k, n_master, start), 0.0))
                self.term_emitted.add(k)
                self.term_dormant.discard(k)
        self.offered += len(out)
        return out

    def separate(
        self, master_x, n_vars: int, n_master: int, start: int
    ) -> list[tuple[np.ndarray, float]]:
        """Pool references at the master point and return the rows it violates.

        This is the separation the ECP hook cannot do: that hook pools only when
        the ORIGINAL row is violated, and once the master's bound passes the
        plain relaxation's its points usually satisfy ``g <= 0`` while still
        violating the perspective rows.
        """
        x = np.asarray(master_x, dtype=np.float64).ravel()
        if x.size < start + self.n_cols:
            return []
        self.separations += 1
        for j in range(len(self.terms)):
            self.add_point(j, x[:n_vars], n_vars, s_sum=self._block_sum(j, x, start))
        return self.new_violated_rows(x, n_master, start)

    def start_values(self, x) -> np.ndarray:
        """``s_i = d_i w_i**2`` at ``x``: the block's values at a feasible point."""
        xv = np.asarray(x, dtype=np.float64).ravel()
        vals = np.zeros(self.n_cols, dtype=np.float64)
        for j, t in enumerate(self.terms):
            pos = self.positions[j]
            w = xv[t.W[pos]]
            vals[self.offsets[j] : self.offsets[j] + pos.size] = t.d[pos] * w * w
        return vals


def _apply_perspective_row_cut(evaluator, constraint_id, coeffs, rhs, support, n_vars):
    """Replace a ``<=`` row's OA tangent with its #2021 split form, or return it.

    Applies only when the flag attached a state, ``constraint_id`` is a split
    row, and the library's tangent ``coeffs`` at ``support`` equals the
    detector's own tangent of that row at ``support`` (a runtime check that the
    row id and the extracted algebra agree). Anything else returns the cut
    unchanged.
    """
    state = getattr(evaluator, "_perspective_row_terms", None)
    if state is None or constraint_id is None or support is None:
        return coeffs, rhs
    term = state.by_row.get(int(constraint_id))
    if term is None:
        return coeffs, rhs
    coeffs = np.asarray(coeffs, dtype=np.float64)
    if coeffs.shape != (n_vars,):
        return coeffs, rhs
    support = np.asarray(support, dtype=np.float64)[:n_vars]
    mine = term.plain_tangent(support, n_vars)
    scale = max(1.0, float(np.abs(mine).max()))
    if not np.allclose(coeffs, mine, rtol=0.0, atol=1e-7 * scale):
        state.id_mismatch += 1
        return coeffs, rhs
    row_epigraph = getattr(evaluator, "_perspective_row_epigraph", None)
    if row_epigraph is not None:
        j = row_epigraph.by_row.get(int(constraint_id))
        if j is not None:
            row_epigraph.add_point(j, support, n_vars)
    new, new_rhs, shifted = term.cut(support, n_vars)
    if not shifted:
        return coeffs, rhs
    state.applied += 1
    return new, new_rhs


def _strengthen_objective_cut_perspective(coeffs, rhs, x_star, n_vars, terms):
    """Perspective-strengthen an OA objective epigraph row in place-safe form.

    ``coeffs``/``rhs`` are the row ``grad^T x - eta <= rhs``. For each
    ``(x_col, y_col, q)`` whose ``x`` is semicontinuous with indicator ``y``,
    the tangent's own constant ``-q*xbar**2`` is replaced by ``-q*xbar**2 * y``:
    subtract ``q*xbar**2`` from the ``y`` coefficient and from ``rhs``. At
    ``y = 1`` the two cancel and the row is unchanged; at ``y = 0``
    semicontinuity forces ``x = 0`` and the row correctly reads ``eta >= 0``
    instead of the tangent's slack ``eta >= -q*xbar**2``.

    Returns ``(coeffs, rhs, n_applied)``. ``n_applied`` is the CLAUDE.md §6
    executed count: a silent zero here is a strengthening that never happened,
    which is exactly how a no-op reads as a pass.
    """
    applied = 0
    for x_col, y_col, q in terms:
        if not (0 <= x_col < n_vars and 0 <= y_col < n_vars):
            # The master row is laid out over the model's flat columns; an index
            # past them means the two layouts disagree and the shift would land
            # on the wrong variable. Refuse the term rather than guess.
            continue
        xbar = float(x_star[x_col])
        if not np.isfinite(xbar):
            continue
        shift = q * xbar * xbar
        if not np.isfinite(shift) or shift <= 0.0:
            continue  # xbar == 0: the tangent is already the perspective cut
        coeffs[y_col] -= shift
        rhs -= shift
        applied += 1
    return coeffs, rhs, applied


#: #1066 §6 telemetry, the disaggregated counterparts of the counter above:
#: how many per-term epigraph rows were emitted, and how many objective cuts
#: were *refused* because a reference coordinate was not finite. A panel arm
#: reporting zero rows ran the aggregate master whatever the flag said.
_PERSPECTIVE_DISAGG_ROWS: list[int] = [0]
_PERSPECTIVE_DISAGG_REFUSED: list[int] = [0]
#: References dropped because their row carries no information (see
#: ``_PERSPECTIVE_MIN_ROW_COEFF``). Counted so "none were dropped" is
#: distinguishable from "the check never ran" (CLAUDE.md §6).
_PERSPECTIVE_DISAGG_NEAR_ZERO: list[int] = [0]

#: Smallest ``2*q*|z|`` worth a perspective row. The row is
#: ``2*q*z*x_k - q*z**2*y_k - s_k <= 0`` against a ``-1`` on ``s_k``, so once
#: ``2*q*|z|`` falls to the master backend's matrix floor the backend drops the
#: ``x_k`` term outright and what lands is ``s_k >= 0`` -- which the column's own
#: lower bound already says. This is HiGHS's default ``small_matrix_value``, the
#: value at which that discard provably happens.
#:
#: Measured on ``squfl020-150`` (#1066): references at ``z ~ 1.2e-16`` produced
#: 43 500 such rows, 63% of the master's 69 330. Because their ``q*z**2`` term
#: (~3e-32) also drove the row-scaling in ``milp_highs._prepare_cut_row``, each
#: reached HiGHS multiplied by ``2**46``, taking the master's coefficient range
#: to 6.4e18 -- and HiGHS then reported dual bounds ABOVE the master's own
#: provable optimum (558.044 against 557.84865).
_PERSPECTIVE_MIN_ROW_COEFF = 1e-9


def _perspective_row_disagg_enabled() -> bool:
    """Thin re-export of ``perspective_row_disaggregation_enabled`` (#2021 §3)."""
    from discopt._relax.perspective import perspective_row_disaggregation_enabled

    return perspective_row_disaggregation_enabled()


def _perspective_disagg_enabled() -> bool:
    """Thin re-export so ``oa.py`` does not import ``solver.py`` (cycle)."""
    from discopt._relax.perspective import perspective_disaggregation_enabled

    return perspective_disaggregation_enabled()


#: #2895: rows :meth:`_PerspectiveEpigraph.add_grid` may add in all.
_PERSPECTIVE_GRID_ROWS = 30_000


@dataclass
class _PerspectiveEpigraph:
    """One epigraph column per separable perspective term (#1066).

    The master's aggregate ``eta`` is left covering only the *residual*
    objective ``f - sum_k q_k x_k**2``; each term gets its own column ``s_k``
    and its own Frangioni-Gentile rows

        ``2*q*z*x_k - q*z**2*y_k - s_k <= 0``

    one per reference ``z`` the search visits. The master objective is
    ``eta + sum_k s_k``, so the sum is still a valid underestimator of ``f``
    (each row is valid on both integral values of ``y_k`` -- see
    ``_relax.perspective``), and the master's LP relaxation is free to pick a
    *different* reference for each term at a fractional point, which is the one
    thing the aggregate row cannot do.
    """

    terms: tuple[tuple[int, int, float], ...]
    rows: list[tuple[int, float]] = field(default_factory=list)
    _seen: set[tuple[int, float]] = field(default_factory=set)
    #: Column-wise copies of ``terms`` and of the pooled references, so a whole
    #: pool can be scored in one vectorised pass. The pool reaches tens of
    #: thousands of rows on the squfl family (69 NLP solves x ~930 live terms,
    #: measured on squfl025-040); materialising a dense master row per pool
    #: entry just to test it for violation cost more than the cuts bought.
    _x_cols: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.intp))
    _y_cols: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.intp))
    _q: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    _row_k: list[int] = field(default_factory=list)
    _row_z: list[float] = field(default_factory=list)
    #: Row indices created since the last drain. A per-term row born with the
    #: aggregate cut it was split out of must reach the master *with* it: it is
    #: exactly tight at the point it was generated from, so a violation filter
    #: scores it at 0 and drops it, and the term's ``s_k`` is then left free at
    #: its lower bound while the residual row it was subtracted from is already
    #: in. That asymmetry -- and not the disaggregation itself -- is what made
    #: the first cut of this report a *looser* dual bound than the aggregate
    #: row on squfl025-040 (120.652 vs 142.510).
    _pending: list[int] = field(default_factory=list)
    #: Pool rows left out of a master build (#2895: root-loop rows that ended slack).
    #: They stay pooled and are offered again to a point that violates them.
    dormant: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self._x_cols = np.array([t[0] for t in self.terms], dtype=np.intp)
        self._y_cols = np.array([t[1] for t in self.terms], dtype=np.intp)
        self._q = np.array([t[2] for t in self.terms], dtype=np.float64)

    def add(self, k: int, z: float) -> bool:
        """Record a reference for term ``k``; False if it is already carried."""
        key = (int(k), float(z))
        if key in self._seen:
            return False
        self._seen.add(key)
        self.rows.append(key)
        self._row_k.append(int(k))
        self._row_z.append(float(z))
        self._pending.append(len(self.rows) - 1)
        _PERSPECTIVE_DISAGG_ROWS[0] += 1
        return True

    def add_grid(self, per_term: int, ub: np.ndarray) -> int:
        """Record ``per_term`` evenly spaced references up to each term's bound in ``ub``,
        fewer when all terms together would exceed ``_PERSPECTIVE_GRID_ROWS``. Returns
        the number per term (#2895)."""
        per_term = min(int(per_term), _PERSPECTIVE_GRID_ROWS // max(1, len(self.terms)))
        for k, (x_col, _y_col, q) in enumerate(self.terms):
            top = float(ub[x_col])
            if not 0.0 < top < 1e9:
                continue
            for i in range(1, per_term + 1):
                z = top * i / per_term
                if 2.0 * q * z > _PERSPECTIVE_MIN_ROW_COEFF:
                    self.add(k, z)
        return per_term

    def drain_pending(self) -> list[int]:
        """Row indices created since the last call, and clear the list."""
        pending = self._pending
        self._pending = []
        return pending

    def violations(self, master_x, *, perspective_start: int) -> np.ndarray:
        """``a^T x`` of every pooled row (rhs is 0), vectorised over the pool."""
        if not self.rows:
            return np.zeros(0, dtype=np.float64)
        x = np.asarray(master_x, dtype=np.float64).ravel()
        ks = np.asarray(self._row_k, dtype=np.intp)
        zs = np.asarray(self._row_z, dtype=np.float64)
        q = self._q[ks]
        scores = (
            2.0 * q * zs * x[self._x_cols[ks]]
            - q * zs * zs * x[self._y_cols[ks]]
            - x[perspective_start + ks]
        )
        return np.asarray(scores, dtype=np.float64)

    def row_for(self, index: int, *, n_master: int, perspective_start: int) -> np.ndarray:
        k, z = self.rows[index]
        x_col, y_col, q = self.terms[k]
        row = np.zeros(n_master, dtype=np.float64)
        row[x_col] = 2.0 * q * z
        row[y_col] = -q * z * z
        row[perspective_start + k] = -1.0
        return row

    def term_values(self, x) -> np.ndarray:
        """``q_k * x_k**2`` per term: the epigraph values at a point."""
        arr = np.asarray(x, dtype=np.float64).ravel()
        return np.array([q * arr[xc] * arr[xc] for xc, _yc, q in self.terms], dtype=np.float64)


def _perspective_epigraph_for(terms, n_vars: int) -> Optional[_PerspectiveEpigraph]:
    """Build the epigraph, or ``None`` when the term table cannot carry one.

    Every term must be usable: the split below removes *all* of them from every
    aggregate row, so a term that can be removed from one row and not another
    would leave the master double-counting it -- an over-estimate of ``f``, i.e.
    an invalid bound. Refuse the whole disaggregation rather than part of it.
    """
    if not terms:
        return None
    for x_col, y_col, q in terms:
        if not (0 <= int(x_col) < n_vars and 0 <= int(y_col) < n_vars):
            return None
        if not np.isfinite(q) or q <= 0.0:
            return None
    return _PerspectiveEpigraph(terms=tuple((int(a), int(b), float(c)) for a, b, c in terms))


def _disaggregate_objective_cut(coeffs, rhs, x_star, epigraph: _PerspectiveEpigraph):
    """Move every perspective term out of an aggregate epigraph row.

    ``coeffs``/``rhs`` are ``grad^T x - eta <= rhs``; term ``k`` contributes
    ``2*q*z`` to ``coeffs[x_col]`` and ``q*z**2`` to ``rhs`` (the tangent's
    ``grad.z - f(z)``), so removing it is exact arithmetic and leaves the row a
    valid tangent of the residual objective. The term is re-added as its own
    perspective row against ``s_k``.

    Returns ``(coeffs, rhs)``, or ``None`` when a reference coordinate is not
    finite -- in which case the caller must drop the cut entirely rather than
    emit a row that removes some terms and not others.
    """
    for x_col, _y_col, _q in epigraph.terms:
        if not np.isfinite(float(x_star[x_col])):
            _PERSPECTIVE_DISAGG_REFUSED[0] += 1
            return None
    for k, (x_col, _y_col, q) in enumerate(epigraph.terms):
        z = float(x_star[x_col])
        coeffs[x_col] -= 2.0 * q * z
        rhs -= q * z * z
        if 2.0 * q * abs(z) > _PERSPECTIVE_MIN_ROW_COEFF:
            epigraph.add(k, z)
        else:
            # The row would say ``s_k >= 0``, which the column bound already
            # says -- exactly true at z == 0 and true to the master's own
            # arithmetic below the floor. The removal above still has to happen
            # either way; it subtracts ``2*q*z`` and ``q*z**2``, both negligible
            # here, and dropping an underestimator row can only weaken the
            # bound, never invalidate it.
            _PERSPECTIVE_DISAGG_NEAR_ZERO[0] += 1
    return coeffs, rhs


def _split_or_strengthen_objective_cut(
    evaluator, coeffs, rhs, x_star, n_vars, *, strengthen_aggregate: bool = True
):
    """Apply whichever perspective treatment this master is configured for.

    ``strengthen_aggregate=False`` opts a call site out of the #1064 in-place
    strengthening while keeping the #1066 split, which every site that writes
    into a disaggregated master must take. It is how the ECP site stays
    bound-neutral when disaggregation is off: #1064 graduated on a panel that
    measured the OA site only.

    Returns ``(coeffs, rhs)`` or ``None`` to mean "do not emit this cut".
    """
    epigraph = getattr(evaluator, "_perspective_epigraph", None)
    if epigraph is not None:
        return _disaggregate_objective_cut(coeffs, rhs, x_star, epigraph)
    terms = getattr(evaluator, "_perspective_oa_terms", None)
    if terms and strengthen_aggregate:
        coeffs, rhs, n_applied = _strengthen_objective_cut_perspective(
            coeffs, rhs, x_star, n_vars, terms
        )
        if n_applied:
            _PERSPECTIVE_OA_CUT_APPLIED[0] += n_applied
    return coeffs, rhs


def _convex_fallback_box(evaluator) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """The evaluator's variable box, over which OA's convexity masks are certified.

    :func:`_add_oa_cuts` pulls support points into it when a convex row has no
    tangent at the linearization point (an infinite slope, ``sqrt`` at 0; #1491):
    dropping the row is sound, but leaves the master free to propose the same
    point forever.
    """
    bounds = getattr(evaluator, "variable_bounds", None)
    if bounds is None:
        return None
    lb, ub = bounds
    return np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)


def _frozen_point(x) -> np.ndarray:
    """A read-only float64 copy of ``x``, for many cut records to share (#2387).

    :meth:`MIPNLPCutRecord.from_row` stores a read-only point as given instead of
    copying it, so one linearization point costs one copy, not one per row.
    """
    out = np.array(np.ravel(x), dtype=np.float64)  # a copy that owns its data
    out.setflags(write=False)
    return out


def _report_nonzeros(report) -> tuple:
    """Per-cut nonzero columns from an OA report, or ``None`` per cut when the
    generator read the Jacobian densely (#2387)."""
    nonzeros = getattr(report, "nonzeros", ())
    if len(nonzeros) == len(report.cuts):
        return nonzeros
    return (None,) * len(report.cuts)


def _add_oa_cuts(
    evaluator,
    x_star,
    n_vars,
    n_cons,
    constraint_senses,
    oa_A_rows,
    oa_b_rows,
    obj_is_linear,
    constraint_convex_mask,
    objective_is_convex,
    equality_relaxation=False,
    oa_cut_relaxable=None,
    cut_provenance: Optional[MIPNLPCutProvenance] = None,
    constraint_source: str = "oa",
    objective_source: str = "objective",
    rows=None,
):
    """Generate OA cuts at x_star and append to cut lists.

    ``rows`` restricts the constraint rows considered (see
    :func:`~discopt._relax.cutting_planes.generate_oa_cuts_from_evaluator_report`);
    a caller that masks all but one row passes it so the call costs O(1) rows, not
    O(m) (#2387).

    Constraint cuts have length n_vars.
    Objective cuts (when nonlinear) have length n_vars+1, with the last
    element being the -eta epigraph coefficient.
    """
    from discopt._relax.cutting_planes import (
        NON_FINITE_LINEARIZATION,
        generate_oa_cuts_from_evaluator_report,
        generate_objective_oa_cut,
        interior_support_points,
    )

    def fan_points() -> list:
        # Built only when a tangent was actually refused, so the ordinary call pays
        # nothing for it.
        fallback_box = _convex_fallback_box(evaluator)
        if fallback_box is None:
            return []
        return list(interior_support_points(x_star, fallback_box[0], fallback_box[1]))

    if n_cons > 0:
        # The report carries each cut's row: a row can be skipped for a non-finite
        # linearization (#1491), so re-deriving the id order would mis-attribute.
        report = generate_oa_cuts_from_evaluator_report(
            evaluator,
            x_star,
            constraint_senses=constraint_senses,
            convex_mask=constraint_convex_mask,
            rows=rows,
        )
        # #2387: every row linearized at one point shares one read-only copy of it
        # (the provenance ledger used to copy the full-width point once per row),
        # and a row whose nonzeros the report read off the sparse Jacobian is
        # stored from them rather than rediscovered by scanning ``n`` columns.
        support_x = _frozen_point(x_star)
        emitted = [
            (k, cut, support_x, nz)
            for k, cut, nz in zip(report.rows, report.cuts, _report_nonzeros(report), strict=True)
        ]
        # #1491: a CONVEX row with no tangent at x_star (infinite slope) gets the
        # tangents at a fan of points pulled into the box instead -- each a global
        # underestimator over the box because the row is convex there. Rows skipped
        # for any other reason (not certified convex) stay skipped.
        refused = {
            skip.constraint_index
            for skip in report.skipped
            if skip.reason == NON_FINITE_LINEARIZATION
            and constraint_convex_mask is not None
            and bool(constraint_convex_mask[skip.constraint_index])
            and constraint_senses is not None
            and constraint_senses[skip.constraint_index] != "=="
        }
        if refused:
            for p in fan_points():
                fan = generate_oa_cuts_from_evaluator_report(
                    evaluator,
                    p,
                    constraint_senses=constraint_senses,
                    convex_mask=constraint_convex_mask,
                    rows=sorted(refused),
                )
                support_p = _frozen_point(p)
                emitted.extend(
                    (k, cut, support_p, nz)
                    for k, cut, nz in zip(fan.rows, fan.cuts, _report_nonzeros(fan), strict=True)
                    if k in refused
                )
        for constraint_id, cut, support, nz in emitted:
            # Read only below: a row is stored through ``_SparseRow`` (a copy of its
            # nonzeros), and ``-coeffs`` and the perspective rewrite are new arrays.
            coeffs = cut.coeffs
            # Filter degenerate cuts
            if np.linalg.norm(coeffs) < 1e-12:
                continue
            row = coeffs if nz is None else _SparseRow(nz, coeffs[nz], coeffs.size)

            sense = cut.sense
            original_sense = sense
            if equality_relaxation and sense == "==":
                sense = "<="
            global_valid = _constraint_cut_global_valid(
                constraint_convex_mask,
                constraint_id,
                original_sense,
                equality_relaxation,
            )

            if sense == "<=":
                cut_coeffs, row_rhs = _apply_perspective_row_cut(
                    evaluator, constraint_id, coeffs, cut.rhs + cut.rhs_error, support, n_vars
                )
                _append_master_cut(
                    oa_A_rows,
                    oa_b_rows,
                    row if cut_coeffs is coeffs else cut_coeffs,
                    row_rhs,
                    oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                    source=constraint_source,
                    global_valid=global_valid,
                    supporting_point=support,
                    constraint_id=constraint_id,
                )
            elif sense == ">=":
                _append_master_cut(
                    oa_A_rows,
                    oa_b_rows,
                    -row,
                    -cut.rhs + cut.rhs_error,
                    oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                    source=constraint_source,
                    global_valid=global_valid,
                    supporting_point=support,
                    constraint_id=constraint_id,
                )
            elif sense == "==":
                # Equality: add both <= and >= cuts
                _append_master_cut(
                    oa_A_rows,
                    oa_b_rows,
                    row,
                    cut.rhs + cut.rhs_error,
                    oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                    source=constraint_source,
                    global_valid=global_valid,
                    supporting_point=support,
                    constraint_id=constraint_id,
                )
                _append_master_cut(
                    oa_A_rows,
                    oa_b_rows,
                    -row,
                    -cut.rhs + cut.rhs_error,
                    oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                    source=constraint_source,
                    global_valid=global_valid,
                    supporting_point=support,
                    constraint_id=constraint_id,
                )

    # Objective OA cut (only if nonlinear): grad^T x - eta <= rhs
    if not obj_is_linear and objective_is_convex:
        n_master = n_vars + 1
        obj_cut = generate_objective_oa_cut(evaluator, x_star, n_master, z_index=n_vars)
        if obj_cut is not None:
            _append_objective_oa_row(
                evaluator,
                obj_cut,
                x_star,
                n_vars,
                oa_A_rows,
                oa_b_rows,
                oa_cut_relaxable,
                cut_provenance,
                objective_source,
            )
            return
        # #1491: no tangent at x_star (e.g. sqrt at 0). The objective is convex over
        # the box, so the tangents at a fan of pulled-in points are valid rows.
        for p in fan_points():
            fan_cut = generate_objective_oa_cut(evaluator, p, n_master, z_index=n_vars)
            if fan_cut is not None:
                _append_objective_oa_row(
                    evaluator,
                    fan_cut,
                    p,
                    n_vars,
                    oa_A_rows,
                    oa_b_rows,
                    oa_cut_relaxable,
                    cut_provenance,
                    objective_source,
                )


def _append_objective_oa_row(
    evaluator,
    obj_cut,
    support,
    n_vars,
    oa_A_rows,
    oa_b_rows,
    oa_cut_relaxable,
    cut_provenance,
    objective_source,
) -> None:
    """Append one objective epigraph tangent taken at ``support``."""
    obj_value = float(evaluator.evaluate_objective(support))
    obj_support = np.concatenate([np.asarray(support, dtype=np.float64), [obj_value]])
    obj_coeffs_row = obj_cut.coeffs.copy()
    obj_rhs = float(obj_cut.rhs)
    # #1064/#1066: treat the perspective of every separable convex square
    # over a semicontinuous variable -- either strengthening this aggregate
    # row in place, or splitting the terms out into their own epigraph
    # columns. Globally valid either way (see ``_relax.perspective``), so
    # ``global_valid=True`` below is unchanged, and a no-op when the model
    # has no such structure.
    _split = _split_or_strengthen_objective_cut(evaluator, obj_coeffs_row, obj_rhs, support, n_vars)
    if _split is None:
        return
    obj_coeffs_row, obj_rhs = _split
    _append_master_cut(
        oa_A_rows,
        oa_b_rows,
        obj_coeffs_row,
        obj_rhs,
        oa_cut_relaxable,
        relaxable=False,
        cut_provenance=cut_provenance,
        source=objective_source,
        global_valid=True,
        supporting_point=obj_support,
        objective_id="objective",
    )


def _add_ecp_cuts(
    evaluator,
    x_master,
    n_vars,
    constraint_senses,
    oa_A_rows,
    oa_b_rows,
    obj_is_linear,
    constraint_convex_mask,
    objective_is_convex,
    equality_relaxation=False,
    oa_cut_relaxable=None,
    cut_provenance: Optional[MIPNLPCutProvenance] = None,
    include_local_cuts: bool = False,
    incumbent=None,
    local_cut_trace: Optional[dict[str, object]] = None,
):
    """Generate ECP cuts: OA cuts only for violated constraints at x_master."""
    from discopt._relax.cutting_planes import (
        generate_objective_oa_cut,
        separate_oa_cuts_report,
    )

    n_added = 0
    local_added = 0
    local_rejected = 0

    def reject_if_incumbent_excluded(coeffs, rhs: float, global_valid: bool) -> bool:
        nonlocal local_rejected
        if (
            not global_valid
            and incumbent is not None
            and _candidate_cut_excludes_point(coeffs, rhs, incumbent)
        ):
            local_rejected += 1
            return True
        return False

    def trace_counter_value(key: str) -> int:
        if local_cut_trace is None:
            return 0
        value = local_cut_trace.get(key, 0)
        if isinstance(value, (int, float)):
            return int(value)
        return 0

    if evaluator.n_constraints > 0:
        ecp_convex_mask = None if include_local_cuts else constraint_convex_mask
        ecp_report = separate_oa_cuts_report(
            evaluator,
            x_master,
            constraint_senses=constraint_senses,
            convex_mask=ecp_convex_mask,
        )
        for constraint_id, cut in zip(ecp_report.rows, ecp_report.cuts, strict=True):
            coeffs = cut.coeffs.copy()
            if np.linalg.norm(coeffs) < 1e-12:
                continue

            sense = cut.sense
            original_sense = sense
            if equality_relaxation and sense == "==":
                sense = "<="
            global_valid = _constraint_cut_global_valid(
                constraint_convex_mask,
                constraint_id,
                original_sense,
                equality_relaxation,
            )

            if sense == "<=":
                coeffs, row_rhs = _apply_perspective_row_cut(
                    evaluator, constraint_id, coeffs, cut.rhs + cut.rhs_error, x_master, n_vars
                )
                if reject_if_incumbent_excluded(coeffs, row_rhs, global_valid):
                    continue
                _append_master_cut(
                    oa_A_rows,
                    oa_b_rows,
                    coeffs,
                    row_rhs,
                    oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                    source="ecp",
                    global_valid=global_valid,
                    supporting_point=x_master,
                    constraint_id=constraint_id,
                )
                if not global_valid:
                    local_added += 1
                n_added += 1
            elif sense == ">=":
                if reject_if_incumbent_excluded(-coeffs, -cut.rhs + cut.rhs_error, global_valid):
                    continue
                _append_master_cut(
                    oa_A_rows,
                    oa_b_rows,
                    -coeffs,
                    -cut.rhs + cut.rhs_error,
                    oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                    source="ecp",
                    global_valid=global_valid,
                    supporting_point=x_master,
                    constraint_id=constraint_id,
                )
                if not global_valid:
                    local_added += 1
                n_added += 1
            elif sense == "==":
                if not reject_if_incumbent_excluded(coeffs, cut.rhs + cut.rhs_error, global_valid):
                    _append_master_cut(
                        oa_A_rows,
                        oa_b_rows,
                        coeffs,
                        cut.rhs + cut.rhs_error,
                        oa_cut_relaxable,
                        cut_provenance=cut_provenance,
                        source="ecp",
                        global_valid=global_valid,
                        supporting_point=x_master,
                        constraint_id=constraint_id,
                    )
                    if not global_valid:
                        local_added += 1
                    n_added += 1
                if reject_if_incumbent_excluded(-coeffs, -cut.rhs + cut.rhs_error, global_valid):
                    continue
                _append_master_cut(
                    oa_A_rows,
                    oa_b_rows,
                    -coeffs,
                    -cut.rhs + cut.rhs_error,
                    oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                    source="ecp",
                    global_valid=global_valid,
                    supporting_point=x_master,
                    constraint_id=constraint_id,
                )
                if not global_valid:
                    local_added += 1
                n_added += 1

    _ecp_obj_coeffs = None
    _ecp_obj_rhs = None
    obj_support = None
    if not obj_is_linear and objective_is_convex:
        n_master = n_vars + 1
        obj_value = float(evaluator.evaluate_objective(x_master))
        obj_support = np.concatenate([np.asarray(x_master, dtype=np.float64), [obj_value]])
        obj_cut = generate_objective_oa_cut(evaluator, x_master, n_master, z_index=n_vars)
        # #1491: `None` means no finite tangent exists at x_master; add no row.
        if obj_cut is not None:
            # Same perspective treatment as the OA site: an ECP objective row lands
            # in the *same* master, so leaving a term in this row while the OA rows
            # split it out would double-count it against the epigraph columns.
            _split = _split_or_strengthen_objective_cut(
                evaluator,
                obj_cut.coeffs.copy(),
                float(obj_cut.rhs),
                x_master,
                n_vars,
                strengthen_aggregate=False,
            )
            _ecp_obj_coeffs, _ecp_obj_rhs = _split if _split is not None else (None, None)
    if _ecp_obj_coeffs is not None:
        _append_master_cut(
            oa_A_rows,
            oa_b_rows,
            _ecp_obj_coeffs,
            _ecp_obj_rhs,
            oa_cut_relaxable,
            relaxable=False,
            cut_provenance=cut_provenance,
            source="objective",
            global_valid=True,
            supporting_point=obj_support,
            objective_id="objective",
        )
        n_added += 1

    if local_cut_trace is not None and local_rejected:
        previous = trace_counter_value("local_cuts_rejected")
        local_cut_trace["local_cuts_rejected"] = previous + int(local_rejected)
    if local_cut_trace is not None and local_added:
        previous = trace_counter_value("local_cuts_added")
        local_cut_trace["local_cuts_added"] = previous + int(local_added)

    return n_added


def _candidate_cut_violation(coeffs, rhs: float, point) -> float:
    lhs = float(np.dot(np.asarray(coeffs, dtype=np.float64), np.asarray(point, dtype=np.float64)))
    return max(0.0, lhs - float(rhs))


def _candidate_cut_excludes_point(coeffs, rhs: float, point, *, tol: float = 1e-8) -> bool:
    lhs = float(np.dot(np.asarray(coeffs, dtype=np.float64), np.asarray(point, dtype=np.float64)))
    return lhs > float(rhs) + float(tol)


@dataclass(frozen=True)
class _ESHHyperplaneCandidate:
    coeffs: np.ndarray
    rhs: float
    relaxable: bool
    source: str
    global_valid: bool
    local_valid: bool
    supporting_point: np.ndarray
    violation: float
    constraint_id: Optional[int] = None
    objective_id: Optional[str] = None


def _select_hyperplane_candidates(
    candidates: list[_ESHHyperplaneCandidate],
    *,
    max_per_iter: Optional[int],
    selection_factor: float,
) -> list[_ESHHyperplaneCandidate]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: item.violation, reverse=True)
    keep_count = max(1, int(np.ceil(len(ordered) * float(selection_factor))))
    if max_per_iter is not None:
        keep_count = min(keep_count, int(max_per_iter))
    return ordered[:keep_count]


def _add_esh_cuts(
    evaluator,
    x_master,
    n_vars,
    constraint_senses,
    oa_A_rows,
    oa_b_rows,
    obj_is_linear,
    constraint_convex_mask,
    objective_is_convex,
    interior_point_store,
    *,
    rootsearch_strategy: str,
    equality_relaxation: bool = False,
    oa_cut_relaxable=None,
    cut_provenance: Optional[MIPNLPCutProvenance] = None,
    incumbent=None,
    incumbent_obj=None,
    objective_epigraph_available: Optional[bool] = None,
    hyperplane_max_per_iter: Optional[int] = None,
    hyperplane_selection_factor: float = 1.0,
) -> tuple[int, dict[str, object]]:
    """Generate SHOT-style extended supporting hyperplanes with ECP fallback."""
    from discopt._relax.cutting_planes import (
        generate_oa_cuts_from_evaluator_report,
        generate_objective_oa_cut,
    )
    from discopt.solvers.mip_nlp_rootsearch import (
        MIPNLPRootSearchStatus,
        rootsearch_from_store,
    )

    x_master = np.asarray(x_master, dtype=np.float64).reshape(-1)
    if objective_epigraph_available is None:
        # Production masters only carry an objective epigraph for convex objectives.
        # Tests and future heuristic masters may explicitly opt in to exercise the
        # local-objective guard without changing the current master layout.
        objective_epigraph_available = bool(objective_is_convex)
    trace: dict[str, object] = {
        "attempted": True,
        "fallback_used": False,
        "fallback_reason": None,
        "rootsearch": None,
        "candidate_hyperplanes": 0,
        "selected_hyperplanes": 0,
        "cuts_added": 0,
        "local_cuts_added": 0,
        "local_cuts_rejected": 0,
    }

    def fallback(reason: str) -> tuple[int, dict[str, object]]:
        trace["fallback_used"] = True
        trace["fallback_reason"] = reason
        added = _add_ecp_cuts(
            evaluator,
            x_master,
            n_vars,
            constraint_senses,
            oa_A_rows,
            oa_b_rows,
            obj_is_linear,
            constraint_convex_mask,
            objective_is_convex,
            equality_relaxation=equality_relaxation,
            oa_cut_relaxable=oa_cut_relaxable,
            cut_provenance=cut_provenance,
            include_local_cuts=True,
            incumbent=incumbent,
            local_cut_trace=trace,
        )
        trace["cuts_added"] = int(added)
        return added, trace

    if interior_point_store is None:
        return fallback("missing_interior_point_store")

    root_result = rootsearch_from_store(
        evaluator,
        x_master,
        interior_point_store,
        strategy=rootsearch_strategy,
        fixed_discrete=True,
        constraint_senses=constraint_senses,
    )
    trace["rootsearch"] = root_result.as_trace_dict()
    if root_result.status is MIPNLPRootSearchStatus.CANDIDATE_FEASIBLE:
        return fallback(root_result.status.value)
    if root_result.status is not MIPNLPRootSearchStatus.CONVERGED or root_result.point is None:
        return fallback(root_result.status.value)

    support = np.asarray(root_result.point, dtype=np.float64).reshape(-1)
    master_violations, _master_signs = _constraint_violation_data(evaluator, x_master)
    generated_report = generate_oa_cuts_from_evaluator_report(
        evaluator,
        support,
        constraint_senses=constraint_senses,
        convex_mask=None,
    )
    generated = generated_report.cuts
    # Row per cut from the generator itself: rows with a non-finite linearization
    # are skipped (#1491), so a re-derived id list would drift out of alignment.
    constraint_ids = list(generated_report.rows)
    candidates: list[_ESHHyperplaneCandidate] = []
    local_rejected = 0

    def add_constraint_candidate(
        coeffs,
        rhs: float,
        *,
        constraint_id: int,
        global_valid: bool,
    ) -> None:
        nonlocal local_rejected
        coeffs_arr = np.asarray(coeffs, dtype=np.float64).copy()
        if np.linalg.norm(coeffs_arr) < 1e-12:
            return
        violation = _candidate_cut_violation(coeffs_arr, rhs, x_master)
        if violation <= 1e-8:
            return
        if (
            not global_valid
            and incumbent is not None
            and _candidate_cut_excludes_point(coeffs_arr, rhs, incumbent)
        ):
            local_rejected += 1
            return
        candidates.append(
            _ESHHyperplaneCandidate(
                coeffs=coeffs_arr,
                rhs=float(rhs),
                relaxable=True,
                source="esh",
                global_valid=bool(global_valid),
                local_valid=True,
                supporting_point=support,
                violation=float(violation),
                constraint_id=int(constraint_id),
            )
        )

    for constraint_id, cut in zip(constraint_ids, generated):
        if constraint_id >= len(master_violations) or master_violations[constraint_id] <= 1e-8:
            continue
        original_sense = cut.sense
        sense = "<=" if equality_relaxation and cut.sense == "==" else cut.sense
        global_valid = _constraint_cut_global_valid(
            constraint_convex_mask,
            constraint_id,
            original_sense,
            equality_relaxation,
        )
        if sense == "<=":
            add_constraint_candidate(
                cut.coeffs,
                cut.rhs + cut.rhs_error,
                constraint_id=constraint_id,
                global_valid=global_valid,
            )
        elif sense == ">=":
            add_constraint_candidate(
                -cut.coeffs,
                -cut.rhs + cut.rhs_error,
                constraint_id=constraint_id,
                global_valid=global_valid,
            )
        elif sense == "==":
            add_constraint_candidate(
                cut.coeffs,
                cut.rhs + cut.rhs_error,
                constraint_id=constraint_id,
                global_valid=global_valid,
            )
            add_constraint_candidate(
                -cut.coeffs,
                -cut.rhs + cut.rhs_error,
                constraint_id=constraint_id,
                global_valid=global_valid,
            )

    if not obj_is_linear and objective_epigraph_available:
        if getattr(evaluator, "_perspective_epigraph", None) is not None:
            # An ESH objective hyperplane is built, filtered and possibly
            # discarded downstream, so it cannot carry the all-or-nothing term
            # split a disaggregated master requires. The two are never combined
            # (``solve_lp_nlp_bb`` refuses to disaggregate under a SHOT
            # profile); refuse loudly rather than emit a row that double-counts
            # every perspective term against its own epigraph column.
            raise RuntimeError(
                "ESH objective hyperplanes cannot be generated into a master "
                "with a disaggregated perspective epigraph (#1066)"
            )
        n_master = n_vars + 1
        objective_global_valid = bool(objective_is_convex)
        obj_value = float(evaluator.evaluate_objective(support))
        obj_support = np.concatenate([support, [obj_value]])
        obj_cut = generate_objective_oa_cut(evaluator, support, n_master, z_index=n_vars)
        # #1491: `None` -- no finite tangent at `support` -- yields no candidate.
        objective_gap = 0.0
        if obj_cut is not None:
            tangent_at_master = float(np.dot(obj_cut.coeffs[:n_vars], x_master) - obj_cut.rhs)
            objective_gap = max(
                0.0, float(evaluator.evaluate_objective(x_master)) - tangent_at_master
            )
        if (
            obj_cut is not None
            and np.linalg.norm(obj_cut.coeffs[:n_vars]) >= 1e-12
            and objective_gap > 1e-8
        ):
            incumbent_point = None
            if not objective_global_valid and incumbent is not None:
                incumbent_arr = np.asarray(incumbent, dtype=np.float64).reshape(-1)
                if incumbent_arr.size == n_vars:
                    if incumbent_obj is None:
                        incumbent_obj_value = float(evaluator.evaluate_objective(incumbent_arr))
                    else:
                        incumbent_obj_value = float(incumbent_obj)
                    incumbent_point = np.concatenate([incumbent_arr, [incumbent_obj_value]])
            if (
                not objective_global_valid
                and incumbent_point is not None
                and _candidate_cut_excludes_point(obj_cut.coeffs, obj_cut.rhs, incumbent_point)
            ):
                local_rejected += 1
            else:
                candidates.append(
                    _ESHHyperplaneCandidate(
                        coeffs=obj_cut.coeffs.copy(),
                        rhs=float(obj_cut.rhs),
                        relaxable=False,
                        source="objective_rootsearch",
                        global_valid=objective_global_valid,
                        local_valid=True,
                        supporting_point=obj_support,
                        violation=float(objective_gap),
                        objective_id="objective",
                    )
                )

    trace["candidate_hyperplanes"] = int(len(candidates))
    trace["local_cuts_rejected"] = int(local_rejected)
    selected = _select_hyperplane_candidates(
        candidates,
        max_per_iter=hyperplane_max_per_iter,
        selection_factor=hyperplane_selection_factor,
    )
    trace["selected_hyperplanes"] = int(len(selected))

    local_added = 0
    for item in selected:
        _append_master_cut(
            oa_A_rows,
            oa_b_rows,
            item.coeffs,
            item.rhs,
            oa_cut_relaxable,
            relaxable=item.relaxable,
            cut_provenance=cut_provenance,
            source=item.source,
            global_valid=item.global_valid,
            local_valid=item.local_valid,
            supporting_point=item.supporting_point,
            violation=item.violation,
            constraint_id=item.constraint_id,
            objective_id=item.objective_id,
        )
        if not item.global_valid:
            local_added += 1

    trace["cuts_added"] = int(len(selected))
    trace["local_cuts_added"] = int(local_added)
    return len(selected), trace


def _int_config_key(x_master, int_indices) -> tuple[int, ...]:
    """Return a canonical key for the integer part of a master solution."""
    return tuple(int(round(float(x_master[idx]))) for idx in int_indices)


def _add_no_good_cut(
    x_master,
    binary_indices,
    oa_A_rows,
    oa_b_rows,
    n_vars,
    oa_cut_relaxable=None,
    cut_provenance: Optional[MIPNLPCutProvenance] = None,
    integer_binary_expansion: Optional[_IntegerBinaryExpansion] = None,
):
    """Add a binary-assignment exclusion (no-good) cut.

    sum_{i: y_i*=1} (1-y_i) + sum_{i: y_i*=0} y_i >= 1
    Equivalently in <= form:
    sum_{y_i*=1} y_i - sum_{y_i*=0} y_i <= count(y_i*=1) - 1
    """
    if integer_binary_expansion is not None and integer_binary_expansion.bit_count > 0:
        cut_point = integer_binary_expansion.logical_point(x_master)
        encoded_binary_indices = (
            list(binary_indices) + integer_binary_expansion.logical_binary_indices
        )
        n_cut_vars = integer_binary_expansion.logical_width
    else:
        cut_point = np.asarray(x_master, dtype=np.float64).ravel()
        encoded_binary_indices = list(binary_indices)
        n_cut_vars = n_vars

    if not encoded_binary_indices:
        return False

    coeffs = np.zeros(n_cut_vars, dtype=np.float64)
    count_ones = 0
    for idx in encoded_binary_indices:
        val = _round_integral_to_bounds(cut_point[idx], 0.0, 1.0)
        if val >= 0.5:
            coeffs[idx] = 1.0
            count_ones += 1
        else:
            coeffs[idx] = -1.0
    _append_master_cut(
        oa_A_rows,
        oa_b_rows,
        coeffs,
        float(count_ones - 1),
        oa_cut_relaxable,
        relaxable=False,
        cut_provenance=cut_provenance,
        source="integer",
        global_valid=True,
        supporting_point=cut_point,
    )
    return True


def _add_feasibility_cuts(
    evaluator,
    x_feas,
    n_vars,
    constraint_senses,
    oa_A_rows,
    oa_b_rows,
    constraint_convex_mask,
    oa_cut_relaxable=None,
    cut_provenance: Optional[MIPNLPCutProvenance] = None,
):
    """Add gradient-based feasibility cuts (Fletcher-Leyffer 1994).

    For each violated constraint g_k(x) <= 0 at x_feas:
        g_k(x_feas) + nabla g_k(x_feas)^T (x - x_feas) <= 0
    """
    from discopt._relax.cutting_planes import separate_oa_cuts_report

    if evaluator.n_constraints == 0:
        return

    feas_report = separate_oa_cuts_report(
        evaluator,
        x_feas,
        constraint_senses=constraint_senses,
        convex_mask=constraint_convex_mask,
    )
    for constraint_id, cut in zip(feas_report.rows, feas_report.cuts, strict=True):
        coeffs = cut.coeffs.copy()
        if np.linalg.norm(coeffs) < 1e-12:
            continue
        global_valid = _constraint_cut_global_valid(
            constraint_convex_mask,
            constraint_id,
            cut.sense,
            equality_relaxation=False,
        )
        # Feasibility cuts are gradient cuts, not hard integer exclusions, so
        # the shared OA slack may relax them to keep the heuristic master robust.
        if cut.sense == "<=":
            _append_master_cut(
                oa_A_rows,
                oa_b_rows,
                coeffs,
                cut.rhs + cut.rhs_error,
                oa_cut_relaxable,
                cut_provenance=cut_provenance,
                source="feasibility",
                global_valid=global_valid,
                supporting_point=x_feas,
                constraint_id=constraint_id,
            )
        elif cut.sense == ">=":
            _append_master_cut(
                oa_A_rows,
                oa_b_rows,
                -coeffs,
                -cut.rhs + cut.rhs_error,
                oa_cut_relaxable,
                cut_provenance=cut_provenance,
                source="feasibility",
                global_valid=global_valid,
                supporting_point=x_feas,
                constraint_id=constraint_id,
            )


def _primal_reduction_cutoff(value: float) -> float:
    """Return a strict improvement cutoff in the internal minimization convention."""
    return float(value) - 1e-6 * (1.0 + abs(float(value)))


def _add_primal_reduction_cut(
    decomp: "_DecomposedProblem",
    incumbent,
    incumbent_obj: Optional[float],
    oa_A_rows,
    oa_b_rows,
    oa_cut_relaxable=None,
    cut_provenance: Optional[MIPNLPCutProvenance] = None,
) -> dict[str, object]:
    """Add a SHOT-style objective reduction cut when the master row is exact."""
    trace: dict[str, object] = {
        "status": "skipped",
        "reason": None,
        "source": "reduction",
        "global_valid": False,
        "local_valid": True,
        "cutoff": None,
        "incumbent_objective": None,
    }
    if incumbent is None or incumbent_obj is None:
        trace["reason"] = "no_incumbent"
        return trace
    if not decomp.obj_is_linear or decomp.obj_coeffs is None:
        trace["reason"] = "nonlinear_objective_without_certified_epigraph"
        return trace

    c_vec, obj_offset = decomp.obj_coeffs
    coeffs = np.asarray(c_vec, dtype=np.float64).reshape(-1).copy()
    if coeffs.size != decomp.n_vars or np.linalg.norm(coeffs) < 1e-12:
        trace["reason"] = "missing_linear_objective_row"
        return trace

    incumbent_master_obj = float(incumbent_obj) - float(obj_offset)
    cutoff = _primal_reduction_cutoff(incumbent_master_obj)
    _append_master_cut(
        oa_A_rows,
        oa_b_rows,
        coeffs,
        cutoff,
        oa_cut_relaxable,
        relaxable=False,
        cut_provenance=cut_provenance,
        source="reduction",
        global_valid=False,
        local_valid=True,
        supporting_point=np.asarray(incumbent, dtype=np.float64).reshape(-1)[: decomp.n_vars],
        objective_id="objective_cutoff",
    )
    trace.update(
        {
            "status": "added",
            "reason": None,
            "cutoff": float(cutoff),
            "incumbent_objective": float(incumbent_master_obj),
        }
    )
    return trace


# ── MILP Master Problem ──────────────────────────────────────


def _build_master_milp_data(
    linear_A_rows,
    linear_b_rows,
    linear_senses,
    oa_A_rows,
    oa_b_rows,
    n_vars,
    integrality,
    lb,
    ub,
    obj_coeffs,
    obj_is_linear,
    objective_bound_valid,
    add_slack=False,
    max_slack=1000.0,
    oa_penalty_factor=1000.0,
    oa_cut_relaxable=None,
    use_objective_epigraph=None,
    integer_binary_expansion: Optional[_IntegerBinaryExpansion] = None,
    perspective_epigraph: Optional[_PerspectiveEpigraph] = None,
    perspective_row_epigraph: Optional["_PerspectiveRowEpigraph | SeparableRowEpigraph"] = None,
    soc_outer: Optional["SocOuterBlock"] = None,
    separable: Optional["SeparableEpigraph"] = None,
) -> _MasterMILPData:
    """Build matrix data for an OA-style MILP master."""
    # ``use_objective_epigraph`` controls master layout when supplied; the
    # certification flag remains only as the compatibility fallback.
    if use_objective_epigraph is None:
        use_objective_epigraph = (not obj_is_linear) and objective_bound_valid
    if oa_cut_relaxable is not None and len(oa_cut_relaxable) != len(oa_A_rows):
        raise ValueError(
            "oa_cut_relaxable must match oa_A_rows length; "
            f"got {len(oa_cut_relaxable)} flags for {len(oa_A_rows)} cuts."
        )
    n_master = n_vars
    if use_objective_epigraph:
        n_master += 1  # epigraph variable eta
    slack_index = None
    if add_slack:
        # A single shared slack intentionally keeps the master compact. It is a
        # MindtPy-inspired heuristic simplification, not a per-cut slack model.
        slack_index = n_master
        n_master += 1
    integer_binary_start = None
    if integer_binary_expansion is not None and integer_binary_expansion.bit_count > 0:
        integer_binary_start = n_master
        n_master += integer_binary_expansion.bit_count
    # #1066: the disaggregated perspective epigraph is appended *after* every
    # existing block, so ``n_vars``, the eta column, the slack column and the
    # binary-expansion offsets all keep the values the rest of this module is
    # written against, and a stored row shorter than the master still maps by
    # prefix copy with zeros in the new columns.
    perspective_start = None
    n_perspective = 0
    if perspective_epigraph is not None:
        if not use_objective_epigraph:
            raise ValueError(
                "a disaggregated perspective epigraph needs the objective "
                "epigraph column: the split leaves eta covering the residual "
                "objective, and without eta the residual has nowhere to go"
            )
        n_perspective = len(perspective_epigraph.terms)
        perspective_start = n_master
        n_master += n_perspective
    # #2021 §3: the split-row epigraph block goes last, for the same reason.
    perspective_row_start = None
    if perspective_row_epigraph is not None and perspective_row_epigraph.n_cols > 0:
        perspective_row_start = n_master
        n_master += perspective_row_epigraph.n_cols

    # #2059: the norm-ball outer approximation goes last, for the same reason.
    soc_outer_start = None
    if soc_outer is not None and soc_outer.n_cols > 0:
        soc_outer_start = n_master
        n_master += soc_outer.n_cols

    # #2895: the per-term epigraph goes last, for the same reason.
    separable_start = None
    if separable is not None:
        if separable.has_objective and not use_objective_epigraph:
            raise ValueError("a separable objective block needs the objective epigraph column")
        separable_start = n_master
        n_master += separable.n_cols

    # Build A_ub, b_ub from linear <= constraints + OA cuts. Sparse (#2064 review):
    # the rows go into a ``_MasterRows`` and leave as CSR, in the same order and
    # with the same values the dense stack had.
    A_ub_rows = _MasterRows()
    b_ub_vals = []

    def _linear_entries(i: int) -> tuple[np.ndarray, np.ndarray]:
        return _master_row_entries(
            linear_A_rows[i],
            n_vars=n_vars,
            n_master=n_master,
            use_objective_epigraph=bool(use_objective_epigraph),
            slack_index=None,
            relaxable=False,
            integer_binary_expansion=integer_binary_expansion,
            integer_binary_start=integer_binary_start,
        )

    for i, sense in enumerate(linear_senses):
        if sense == "<=":
            cols, vals = _linear_entries(i)
            A_ub_rows.append_entries(cols, vals)
            b_ub_vals.append(linear_b_rows[i])
        elif sense == ">=":
            cols, vals = _linear_entries(i)
            A_ub_rows.append_entries(cols, -vals)
            b_ub_vals.append(-linear_b_rows[i])

    # OA cuts (all in <= form already)
    # Constraint cuts have length n_vars; objective cuts carry the eta column.
    for i in range(len(oa_A_rows)):
        original_len = len(oa_A_rows[i])
        # Relax only constraint OA/feasibility cuts. Objective epigraph cuts and
        # hard integer-exclusion cuts must remain unrelaxed.
        if oa_cut_relaxable is None:
            relax_cut = original_len == n_vars
        else:
            relax_cut = bool(oa_cut_relaxable[i])
        cols, vals = _master_row_entries(
            oa_A_rows[i],
            n_vars=n_vars,
            n_master=n_master,
            use_objective_epigraph=bool(use_objective_epigraph),
            slack_index=slack_index,
            relaxable=relax_cut,
            integer_binary_expansion=integer_binary_expansion,
            integer_binary_start=integer_binary_start,
        )
        oa_rhs = oa_b_rows[i]
        if separable is not None:
            assert separable_start is not None
            cols, vals, oa_rhs = separable.without_eta(cols, vals, float(oa_rhs), separable_start)
        A_ub_rows.append_entries(cols, vals)
        b_ub_vals.append(oa_rhs)

    if perspective_start is not None:
        assert perspective_epigraph is not None
        for row_index in range(len(perspective_epigraph.rows)):
            if row_index in perspective_epigraph.dormant:
                continue
            A_ub_rows.append(
                perspective_epigraph.row_for(
                    row_index, n_master=n_master, perspective_start=perspective_start
                )
            )
            b_ub_vals.append(0.0)
    if perspective_row_start is not None:
        assert perspective_row_epigraph is not None
        if isinstance(perspective_row_epigraph, SeparableRowEpigraph):
            for cols, vals, rhs in perspective_row_epigraph.entries(perspective_row_start):
                A_ub_rows.append_entries(cols, vals)
                b_ub_vals.append(rhs)
        else:
            for row, rhs in perspective_row_epigraph.all_rows(n_master, perspective_row_start):
                A_ub_rows.append(row)
                b_ub_vals.append(rhs)
    if soc_outer_start is not None:
        assert soc_outer is not None
        for x_terms, block_terms, rhs in soc_outer.ub_rows:
            A_ub_rows.append_entries(
                list(x_terms) + [soc_outer_start + col for col in block_terms],
                list(x_terms.values()) + list(block_terms.values()),
            )
            b_ub_vals.append(rhs)
    if separable_start is not None:
        assert separable is not None
        for cols, vals, rhs in separable.link_rows(separable_start) + separable.pool_rows(
            separable_start
        ):
            A_ub_rows.append_entries(cols, vals)
            b_ub_vals.append(rhs)

    # Equality constraints from linear
    A_eq_rows = _MasterRows()
    b_eq_vals = []
    for i, sense in enumerate(linear_senses):
        if sense == "==":
            cols, vals = _linear_entries(i)
            A_eq_rows.append_entries(cols, vals)
            b_eq_vals.append(linear_b_rows[i])
    _append_integer_binary_link_rows(
        A_eq_rows,
        b_eq_vals,
        n_master=n_master,
        integer_binary_expansion=integer_binary_expansion,
        integer_binary_start=integer_binary_start,
    )

    A_ub = A_ub_rows.to_csr(n_master)
    b_ub = np.array(b_ub_vals) if b_ub_vals else None
    A_eq = A_eq_rows.to_csr(n_master)
    b_eq = np.array(b_eq_vals) if b_eq_vals else None

    # Objective
    c = np.zeros(n_master)
    if obj_is_linear:
        c_vec, _off = obj_coeffs
        c[:n_vars] = c_vec
    elif use_objective_epigraph:
        c[n_vars] = 1.0  # minimize eta
    if perspective_start is not None:
        # eta now underestimates only the residual objective; the split-out
        # terms are minimised through their own columns.
        c[perspective_start : perspective_start + n_perspective] = 1.0
    if slack_index is not None:
        c[slack_index] = oa_penalty_factor

    # Bounds
    bounds_list = list(zip(lb.tolist(), ub.tolist()))
    if use_objective_epigraph and separable is not None and separable.has_objective:
        # #2895: the objective is written out over the block's columns below; the eta
        # column carries its constant.
        assert separable_start is not None
        obj_cols, obj_vals, obj_const = separable.objective(separable_start)
        c[obj_cols] += obj_vals
        bounds_list.append((obj_const, obj_const))
    elif use_objective_epigraph:
        bounds_list.append((-1e20, 1e20))  # eta unbounded
    if slack_index is not None:
        bounds_list.append((0.0, max_slack))
    if integer_binary_expansion is not None and integer_binary_expansion.bit_count > 0:
        bounds_list.extend((0.0, 1.0) for _ in range(integer_binary_expansion.bit_count))
    if perspective_start is not None:
        # q_k * x_k**2 >= 0, and the lower bound is what makes the z == 0
        # reference row redundant rather than missing.
        bounds_list.extend((0.0, 1e20) for _ in range(n_perspective))
    if perspective_row_start is not None:
        assert perspective_row_epigraph is not None
        if isinstance(perspective_row_epigraph, SeparableRowEpigraph):
            bounds_list.extend(perspective_row_epigraph.bounds)
        else:
            # s_i stands for d_i w_i**2 / z_i >= 0; cost 0 (it is not in the objective).
            bounds_list.extend((0.0, 1e20) for _ in range(perspective_row_epigraph.n_cols))

    if soc_outer_start is not None:
        assert soc_outer is not None
        # Every block column is a norm or a rotated coordinate's magnitude: >= 0.
        bounds_list.extend((0.0, 1e20) for _ in range(soc_outer.n_cols))
    if separable_start is not None:
        assert separable is not None
        bounds_list.extend((float(lo), 1e20) for lo in separable.t_lo)

    # Integrality
    int_vec = np.zeros(n_master, dtype=np.int32)
    int_vec[:n_vars] = integrality
    if (
        integer_binary_expansion is not None
        and integer_binary_expansion.bit_count > 0
        and integer_binary_start is not None
    ):
        for spec in integer_binary_expansion.variables:
            bit_integrality = int(integrality[spec.index])
            int_vec[
                integer_binary_start + spec.bit_start : integer_binary_start
                + spec.bit_start
                + spec.bit_count
            ] = bit_integrality

    return _MasterMILPData(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds_list,
        integrality=int_vec,
        use_objective_epigraph=bool(use_objective_epigraph),
        slack_index=slack_index,
        integer_binary_expansion=integer_binary_expansion,
        integer_binary_start=integer_binary_start,
        perspective_start=perspective_start,
        perspective_terms=(perspective_epigraph.terms if perspective_epigraph is not None else ()),
        perspective_row_start=perspective_row_start,
        perspective_row_epigraph=(
            perspective_row_epigraph if perspective_row_start is not None else None
        ),
        soc_outer_start=soc_outer_start,
        soc_outer=(soc_outer if soc_outer_start is not None else None),
        separable_start=separable_start,
        separable=separable,
    )


def _master_solution_candidates(
    master_result,
    n_vars: int,
    *,
    solution_pool: bool,
    num_solution_iteration: int,
) -> list[np.ndarray]:
    """Return original-variable master candidates for one OA iteration."""
    if master_result.x is None:
        return []

    incumbent = np.asarray(master_result.x, dtype=np.float64).ravel()
    if not solution_pool:
        return [incumbent[:n_vars].copy()]

    raw_pool = list(master_result.solution_pool or [])
    if not raw_pool:
        raw_pool = [incumbent]
    elif not any(
        np.allclose(np.asarray(candidate, dtype=np.float64).ravel()[:n_vars], incumbent[:n_vars])
        for candidate in raw_pool
        if np.asarray(candidate, dtype=np.float64).ravel().size >= n_vars
    ):
        raw_pool.insert(0, incumbent)

    candidates: list[np.ndarray] = []
    for raw_candidate in raw_pool:
        arr = np.asarray(raw_candidate, dtype=np.float64).ravel()
        if arr.size < n_vars:
            continue
        x_candidate = arr[:n_vars].copy()
        if any(np.allclose(x_candidate, existing) for existing in candidates):
            continue
        candidates.append(x_candidate)
        if len(candidates) >= num_solution_iteration:
            break

    return candidates or [incumbent[:n_vars].copy()]


def _solve_master_milp(
    linear_A_rows,
    linear_b_rows,
    linear_senses,
    oa_A_rows,
    oa_b_rows,
    n_vars,
    integrality,
    lb,
    ub,
    obj_coeffs,
    obj_is_linear,
    objective_bound_valid,
    time_limit,
    gap_tolerance,
    add_slack=False,
    max_slack=1000.0,
    oa_penalty_factor=1000.0,
    oa_cut_relaxable=None,
    use_objective_epigraph=None,
    milp_solver="auto",
    solution_pool=False,
    num_solution_iteration=5,
    mip_start=None,
    mip_start_objective: Optional[float] = None,
    objective_cutoff: Optional[float] = None,
    mip_solution_limit: Optional[int] = None,
    integer_binary_expansion: Optional[_IntegerBinaryExpansion] = None,
    confirm_bound_from: Optional[float] = None,
):
    """Build and solve the master MILP.

    ``confirm_bound_from`` (master units, HiGHS only) is forwarded to
    :func:`discopt.solvers.milp_highs.solve_milp`; see
    :func:`_master_bound_confirmed` for how the loop reads the result.
    """
    try:
        gurobi_controls = (
            objective_cutoff is not None or mip_solution_limit is not None or mip_start is not None
        )
        if solution_pool or (gurobi_controls and _shot_master_feature_supported(milp_solver)):
            _require_solution_pool_backend(milp_solver)
            from discopt.solvers.gurobi import solve_milp
        else:
            from discopt.solvers.lp_backend import get_milp_solver

            solve_milp = get_milp_solver(backend=milp_solver)
    except ImportError as e:
        raise ImportError(
            "OA solver requires a MILP backend for the master. Install one of: "
            "pip install pounce-solver  |  pip install gurobipy"
        ) from e

    master = _build_master_milp_data(
        linear_A_rows,
        linear_b_rows,
        linear_senses,
        oa_A_rows,
        oa_b_rows,
        n_vars,
        integrality,
        lb,
        ub,
        obj_coeffs,
        obj_is_linear,
        objective_bound_valid,
        add_slack=add_slack,
        max_slack=max_slack,
        oa_penalty_factor=oa_penalty_factor,
        oa_cut_relaxable=oa_cut_relaxable,
        use_objective_epigraph=use_objective_epigraph,
        integer_binary_expansion=integer_binary_expansion,
    )

    full_mip_start = None
    if _shot_master_feature_supported(milp_solver):
        full_mip_start = _extend_master_mip_start(
            master,
            n_vars=n_vars,
            mip_start=mip_start,
            mip_start_objective=mip_start_objective,
        )
    gurobi_options: dict[str, object] = {}
    if _shot_master_feature_supported(milp_solver):
        if objective_cutoff is not None:
            gurobi_options["Cutoff"] = float(objective_cutoff)
        if mip_solution_limit is not None:
            gurobi_options["SolutionLimit"] = max(1, int(mip_solution_limit))
        if solution_pool:
            gurobi_options.update(
                {
                    "PoolSearchMode": 2,
                    "PoolSolutions": max(1, int(num_solution_iteration)),
                }
            )

    solve_kwargs: dict[str, Any] = {
        "c": master.c,
        "A_ub": master.A_ub,
        "b_ub": master.b_ub,
        "A_eq": master.A_eq,
        "b_eq": master.b_eq,
        "bounds": master.bounds,
        "integrality": master.integrality,
        "time_limit": time_limit,
        "gap_tolerance": gap_tolerance,
    }
    if gurobi_options:
        solve_kwargs["options"] = gurobi_options
    if confirm_bound_from is not None and str(milp_solver).lower() == "highs":
        solve_kwargs["confirm_bound_from"] = float(confirm_bound_from)
    if full_mip_start is not None:
        solve_kwargs["mip_start"] = full_mip_start
    if solution_pool:
        solve_kwargs["solution_pool"] = True
        solve_kwargs["num_solution_iteration"] = max(1, int(num_solution_iteration))

    solve_milp_any: Any = solve_milp
    return solve_milp_any(**solve_kwargs)


def _global_valid_master_cut_rows(
    cut_provenance: MIPNLPCutProvenance,
) -> tuple[list[Any], list[float], int, int]:
    """Return globally valid provenance rows for the certified-bound master."""
    rows: list[Any] = []
    rhs: list[float] = []
    local_excluded = 0
    integer_excluded = 0
    for record in cut_provenance.records:
        if not record.global_valid:
            local_excluded += 1
            continue
        if record.source == "integer":
            integer_excluded += 1
            continue
        rows.append(record.row())
        rhs.append(float(record.rhs))
    return rows, rhs, local_excluded, integer_excluded


def _solve_initial_poa_master(
    decomp: _DecomposedProblem,
    oa_A_rows,
    oa_b_rows,
    *,
    master_bound_valid: bool,
    time_limit: float,
    gap_tolerance: float,
    add_slack: bool,
    max_slack: float,
    oa_penalty_factor: float,
    oa_cut_relaxable,
    milp_solver: str,
    integer_binary_expansion: Optional[_IntegerBinaryExpansion] = None,
):
    """Solve the current OA master with integrality relaxed for initial POA seeding."""
    relaxed_integrality = np.zeros_like(decomp.integrality, dtype=np.int32)
    return _solve_master_milp(
        decomp.linear_A_rows,
        decomp.linear_b_rows,
        decomp.linear_senses,
        oa_A_rows,
        oa_b_rows,
        decomp.n_vars,
        relaxed_integrality,
        decomp.lb,
        decomp.ub,
        decomp.obj_coeffs,
        decomp.obj_is_linear,
        master_bound_valid,
        time_limit=time_limit,
        gap_tolerance=gap_tolerance,
        add_slack=add_slack,
        max_slack=max_slack,
        oa_penalty_factor=oa_penalty_factor,
        oa_cut_relaxable=oa_cut_relaxable,
        use_objective_epigraph=(not decomp.obj_is_linear and decomp.oa_objective_is_convex),
        milp_solver=milp_solver,
        solution_pool=False,
        num_solution_iteration=1,
        integer_binary_expansion=integer_binary_expansion,
    )


def _solve_regularized_master(
    decomp: _DecomposedProblem,
    oa_A_rows,
    oa_b_rows,
    *,
    add_regularization: str,
    target: np.ndarray,
    objective_level: float,
    time_limit: float,
    gap_tolerance: float,
    add_slack: bool = False,
    max_slack: float = 1000.0,
    oa_penalty_factor: float = 1000.0,
    oa_cut_relaxable=None,
    use_objective_epigraph: Optional[bool] = None,
    derivative_data: Optional[_DerivativeRegularizationData] = None,
    milp_solver: str = "auto",
    integer_binary_expansion: Optional[_IntegerBinaryExpansion] = None,
) -> Optional[np.ndarray]:
    """Solve the ROA level-set master and return its original-variable point.

    The regularized master keeps the current linear/OA master constraints,
    adds a level constraint on the master objective estimate, and optimizes the
    selected regularization objective. ``level_L1``, ``level_L_infinity``, and
    ``grad_lag`` are MILPs; quadratic modes require a QP backend that supports
    integrality.
    """
    from discopt.solvers import SolveStatus

    if use_objective_epigraph is None:
        use_objective_epigraph = (not decomp.obj_is_linear) and decomp.oa_objective_is_convex
    if not decomp.obj_is_linear and not use_objective_epigraph:
        return None
    if oa_cut_relaxable is not None and len(oa_cut_relaxable) != len(oa_A_rows):
        raise ValueError(
            "oa_cut_relaxable must match oa_A_rows length; "
            f"got {len(oa_cut_relaxable)} flags for {len(oa_A_rows)} cuts."
        )

    n_vars = decomp.n_vars
    target = np.clip(np.asarray(target, dtype=np.float64), decomp.lb, decomp.ub)
    if add_regularization in _DERIVATIVE_REGULARIZATION_MODES and derivative_data is None:
        raise RuntimeError(
            f"OA {add_regularization} regularization requires Lagrangian derivative data."
        )
    eta_index = n_vars if use_objective_epigraph else None
    n_base = n_vars + (1 if use_objective_epigraph else 0)
    slack_index = None
    if add_slack:
        slack_index = n_base
        n_base += 1
    integer_binary_start = None
    if integer_binary_expansion is not None and integer_binary_expansion.bit_count > 0:
        integer_binary_start = n_base
        n_base += integer_binary_expansion.bit_count

    aux_start = None
    if add_regularization == "level_L1":
        aux_start = n_base
        n_master = n_base + n_vars
    elif add_regularization == "level_L_infinity":
        aux_start = n_base
        n_master = n_base + 1
    elif add_regularization in {"level_L2", "grad_lag", "hess_lag", "hess_only_lag", "sqp_lag"}:
        n_master = n_base
    else:  # pragma: no cover - guarded by _normalize_regularization
        raise ValueError(f"Unsupported regularization mode {add_regularization!r}.")

    a_ub_rows = _MasterRows()
    b_ub_vals: list[float] = []
    a_eq_rows = _MasterRows()
    b_eq_vals: list[float] = []

    def base_row(
        coeffs, *, relaxable: bool = False, slack: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        return _master_row_entries(
            coeffs,
            n_vars=n_vars,
            n_master=n_master,
            use_objective_epigraph=bool(use_objective_epigraph),
            slack_index=slack_index if slack else None,
            relaxable=relaxable,
            integer_binary_expansion=integer_binary_expansion,
            integer_binary_start=integer_binary_start,
        )

    for row, rhs, sense in zip(
        decomp.linear_A_rows,
        decomp.linear_b_rows,
        decomp.linear_senses,
    ):
        cols, vals = base_row(row)
        if sense == "<=":
            a_ub_rows.append_entries(cols, vals)
            b_ub_vals.append(float(rhs))
        elif sense == ">=":
            a_ub_rows.append_entries(cols, -vals)
            b_ub_vals.append(float(-rhs))
        elif sense == "==":
            a_eq_rows.append_entries(cols, vals)
            b_eq_vals.append(float(rhs))

    for i, cut_row in enumerate(oa_A_rows):
        original_len = len(cut_row)
        if oa_cut_relaxable is None:
            relax_cut = original_len == n_vars
        else:
            relax_cut = bool(oa_cut_relaxable[i])
        cols, vals = base_row(cut_row, relaxable=relax_cut, slack=True)
        a_ub_rows.append_entries(cols, vals)
        b_ub_vals.append(float(oa_b_rows[i]))

    _append_integer_binary_link_rows(
        a_eq_rows,
        b_eq_vals,
        n_master=n_master,
        integer_binary_expansion=integer_binary_expansion,
        integer_binary_start=integer_binary_start,
    )

    level_row = np.zeros(n_master, dtype=np.float64)
    level_rhs = float(objective_level)
    if decomp.obj_is_linear and decomp.obj_coeffs is not None:
        c_vec, c_off = decomp.obj_coeffs
        level_row[:n_vars] = c_vec
        level_rhs -= float(c_off)
    elif eta_index is not None:
        level_row[eta_index] = 1.0
    else:
        return None
    a_ub_rows.append(level_row)
    b_ub_vals.append(level_rhs)

    if add_regularization == "level_L1":
        assert aux_start is not None
        for idx in range(n_vars):
            dev_idx = aux_start + idx
            a_ub_rows.append_entries([idx, dev_idx], [1.0, -1.0])
            b_ub_vals.append(float(target[idx]))
            a_ub_rows.append_entries([idx, dev_idx], [-1.0, -1.0])
            b_ub_vals.append(float(-target[idx]))
    elif add_regularization == "level_L_infinity":
        assert aux_start is not None
        dev_idx = aux_start
        for idx in range(n_vars):
            a_ub_rows.append_entries([idx, dev_idx], [1.0, -1.0])
            b_ub_vals.append(float(target[idx]))
            a_ub_rows.append_entries([idx, dev_idx], [-1.0, -1.0])
            b_ub_vals.append(float(-target[idx]))

    bounds = list(zip(decomp.lb.tolist(), decomp.ub.tolist()))
    if use_objective_epigraph:
        bounds.append((-1e20, 1e20))
    if slack_index is not None:
        bounds.append((0.0, max_slack))
    if integer_binary_expansion is not None and integer_binary_expansion.bit_count > 0:
        bounds.extend((0.0, 1.0) for _ in range(integer_binary_expansion.bit_count))
    if add_regularization == "level_L1":
        bounds.extend((0.0, 1e20) for _ in range(n_vars))
    elif add_regularization == "level_L_infinity":
        bounds.append((0.0, 1e20))

    integrality = np.zeros(n_master, dtype=np.int32)
    integrality[:n_vars] = decomp.integrality
    if (
        integer_binary_expansion is not None
        and integer_binary_expansion.bit_count > 0
        and integer_binary_start is not None
    ):
        for spec in integer_binary_expansion.variables:
            bit_integrality = int(decomp.integrality[spec.index])
            integrality[
                integer_binary_start + spec.bit_start : integer_binary_start
                + spec.bit_start
                + spec.bit_count
            ] = bit_integrality
    A_ub = a_ub_rows.to_csr(n_master)
    b_ub = np.asarray(b_ub_vals, dtype=np.float64) if b_ub_vals else None
    A_eq = a_eq_rows.to_csr(n_master)
    b_eq = np.asarray(b_eq_vals, dtype=np.float64) if b_eq_vals else None

    if add_regularization in _QP_REGULARIZATION_MODES:
        try:
            from discopt.solvers.lp_backend import get_qp_solver

            solve_qp = get_qp_solver()
            Q = np.zeros((n_master, n_master), dtype=np.float64)
            c = np.zeros(n_master, dtype=np.float64)
            if add_regularization == "level_L2":
                for idx in range(n_vars):
                    Q[idx, idx] = 2.0
                    c[idx] = -2.0 * target[idx]
            elif add_regularization in {"hess_lag", "hess_only_lag"}:
                assert derivative_data is not None  # guarded above
                assert derivative_data.hessian is not None  # guarded by data builder
                hess = derivative_data.hessian
                ref = derivative_data.target
                Q[:n_vars, :n_vars] = hess
                c[:n_vars] = -hess @ ref
                if add_regularization == "hess_lag":
                    c[:n_vars] += derivative_data.gradient
            elif add_regularization == "sqp_lag":
                assert derivative_data is not None  # guarded above
                # First-slice MindtPy-compatible SQP regularization: keep a
                # fixed unit proximal weight until a public tuning option is
                # justified by solver behavior across more benchmark cases.
                rho = 1.0
                for idx in range(n_vars):
                    Q[idx, idx] = 2.0 * rho
                c[:n_vars] = derivative_data.gradient - 2.0 * rho * derivative_data.target
            if slack_index is not None:
                c[slack_index] = oa_penalty_factor
            result = solve_qp(
                Q=Q,
                c=c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                integrality=integrality,
                time_limit=max(float(time_limit), 0.0),
                gap_tolerance=gap_tolerance,
            )
        except ImportError as exc:
            raise _qp_regularization_backend_error(add_regularization) from exc
        except ValueError as exc:
            raise _qp_regularization_solve_error(add_regularization) from exc
    else:
        from discopt.solvers.lp_backend import get_milp_solver

        solve_milp = get_milp_solver(backend=milp_solver)
        c = np.zeros(n_master, dtype=np.float64)
        if add_regularization == "level_L1":
            assert aux_start is not None
            c[aux_start : aux_start + n_vars] = 1.0
        elif add_regularization == "level_L_infinity":
            assert aux_start is not None
            c[aux_start] = 1.0
        elif add_regularization == "grad_lag":
            assert derivative_data is not None  # guarded above
            c[:n_vars] = derivative_data.gradient
        if slack_index is not None:
            c[slack_index] = oa_penalty_factor
        result = solve_milp(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            integrality=integrality,
            time_limit=max(float(time_limit), 0.0),
            gap_tolerance=gap_tolerance,
        )

    if result.status not in (
        SolveStatus.OPTIMAL,
        SolveStatus.ITERATION_LIMIT,
        SolveStatus.TIME_LIMIT,
    ):
        return None
    if result.x is None:
        return None
    return np.asarray(result.x[:n_vars], dtype=np.float64)


# ── Result Construction ───────────────────────────────────────


def _build_x_dict(x_flat: np.ndarray, model: Model) -> dict:
    """Convert flat solution vector to {var_name: value} dict."""
    result = {}
    offset = 0
    for v in model._variables:
        result[v.name] = x_flat[offset : offset + v.size].reshape(v.shape)
        offset += v.size
    return result


#: How close to a finite DECLARED bound a coordinate must sit for the exit gate
#: to move it onto that bound.
#:
#: Sized from the mechanism, not from an instance. An NLP backend's convergence
#: test is on its own scaled error, so a coordinate can be left this far off a
#: bound while the solve reports success; a row whose coefficients reach ~1e5
#: then carries ``1e-11 * 1e5 = 1e-6`` of residual — exactly the declared
#: absolute tolerance. ``1e-8`` is two orders above the observed offset and four
#: below the tolerance it repairs, so the move itself is far smaller than the
#: noise any row-level test forgives. Nothing larger would be defensible: this
#: relocates a coordinate, and only a relocation below every tolerance in play
#: can be justified as round-off rather than as a change of answer.
_OA_EXIT_SNAP_DIST = 1e-8


def _round_single_integer_rows(lb, ub, rows, rhs, senses, integrality):
    """``(lb, ub)`` with each linear row over ONE free integer column applied as the
    integer bound it states (#2252 follow-up).

    A row whose every other column is fixed (``lb == ub``) bounds its one free
    column, and on an integer column that bound rounds exactly, as in
    :func:`_round_single_integer_cut`. Unrounded, the master keeps a point inside
    its own tolerance that the verifier refuses: on ``2x + y >= 2.0000004`` (integer
    ``x``, ``y`` fixed at 0) it kept x = 1, violated by 4e-7, and the route published
    it ``feasible``. Rounded, the box is ``x >= 2``. Only tightens. Rows are taken
    in order against the box as updated so far, so a column an earlier row fixed
    counts as fixed in later rows (sound: each rounding is exact for integers). A
    row that empties the box writes ``lb > ub`` as it stands; the master then
    proves the model infeasible.
    """
    lb = np.array(lb, dtype=np.float64, copy=True)
    ub = np.array(ub, dtype=np.float64, copy=True)
    integ = np.asarray(integrality)
    for row, b, sense in zip(rows, rhs, senses):
        sp_row = row if isinstance(row, _SparseRow) else _SparseRow.from_dense(row)
        idx, val = sp_row.idx, sp_row.val
        free = lb[idx] != ub[idx]
        if int(np.count_nonzero(free)) != 1:
            continue
        k = int(np.flatnonzero(free)[0])
        j, a = int(idx[k]), float(val[k])
        if not integ[j] or a == 0.0:
            continue
        terms = np.delete(val, k) * np.delete(lb[idx], k)
        rest = float(np.sum(terms))
        q = (float(b) - rest) / a
        if not math.isfinite(q):
            continue
        # Float noise of ``b - rest`` scales with the operands, not the difference
        # (cancellation); see ``discopt.solver._round_single_integer_rows_sparse``.
        scale = (abs(float(b)) + float(np.sum(np.abs(terms)))) / abs(a)
        noise = 1e-9 * max(1.0, abs(q), scale)
        if not math.isfinite(noise) or noise >= 0.5:
            # The noise allowance reaches half an integer, so the rounding could not
            # be exact (``1e-13 y >= 5`` would give ``y >= 5e13 - 5e4``).
            continue
        # a x_j <sense> b - rest  ->  x_j <= q (a > 0, "<=") or x_j >= q, etc.
        upper = (sense in ("<=", "==") and a > 0.0) or (sense in (">=", "==") and a < 0.0)
        lower = (sense in (">=", "==") and a > 0.0) or (sense in ("<=", "==") and a < 0.0)
        if upper:
            ub[j] = min(ub[j], float(math.floor(q + noise)))
        if lower:
            lb[j] = max(lb[j], float(math.ceil(q - noise)))
    return lb, ub


def _round_single_integer_cut(row, rhs: float, integrality) -> tuple:
    """``row . x <= rhs`` rounded to the integer bound it states, when its only
    nonzero is an integer column (#2252 follow-up).

    ``a x_j <= rhs`` with ``x_j`` integer is ``x_j <= floor(rhs / a)`` for ``a > 0``
    and ``x_j >= ceil(rhs / a)`` for ``a < 0``, exactly: no integer value of ``x_j``
    is removed. Unrounded, the master cannot enforce it. On integer ``x`` with
    ``sqrt(x) >= 1.0000002`` the OA cut is ``x >= 1.0000004``. At ``x = 1`` it is
    violated by 4e-7, inside the master LP's own tolerance, so the master kept
    proposing x = 1 and pruned x = 2. Every fixed-NLP point there failed
    ``verify_point``, and the route published one ``feasible``. Rounded, the cut
    is ``x >= 2``, violated by 1.

    Only a row that is a bound is rounded. A row over several columns is not
    touched (no lattice argument applies to arbitrary real coefficients), and
    neither is a row on a continuous column. The rounding allows ``1e-9`` relative
    float noise, so a cut that rests on an integer (``x >= 2 - 1e-12``) stays at it.
    """
    r = np.asarray(row, dtype=np.float64)
    nz = np.flatnonzero(r)
    cols, vals, new_rhs = _round_single_integer_entries(nz, r[nz], rhs, integrality)
    if cols is nz:  # not a single-integer bound: unchanged
        return row, rhs
    out = np.zeros_like(r)
    out[cols] = vals
    return out, new_rhs


def _round_single_integer_entries(
    cols: np.ndarray, vals: np.ndarray, rhs: float, integrality
) -> tuple[np.ndarray, np.ndarray, float]:
    """:func:`_round_single_integer_cut` on a row given as ``(columns, values)``.

    Same verdict and same numbers as the dense function on the scattered row: the
    lone nonzero is found among the entries (an explicit zero entry is not a
    nonzero there either), and a rounded row is that column with coefficient
    ``+-1`` (#2387).
    """
    nz = np.flatnonzero(vals)
    if nz.size != 1:
        return cols, vals, rhs
    j = int(cols[nz[0]])
    integ = np.asarray(integrality)
    if j >= integ.size or not integ[j]:
        return cols, vals, rhs
    a = float(vals[nz[0]])
    q = rhs / a
    noise = 1e-9 * max(1.0, abs(q))
    if not math.isfinite(q) or noise >= 0.5:
        # Too large to round exactly (see ``_round_single_integer_rows``).
        return cols, vals, rhs
    one_col = np.array([j], dtype=np.intp)
    if a > 0.0:
        return one_col, np.array([1.0]), float(math.floor(q + noise))
    return one_col, np.array([-1.0]), -float(math.ceil(q - noise))


#: Rows whose sparse violation test fell inside the round-off margin and were
#: re-tested dense (:func:`_sparse_row_exceeds`). A diagnostic, read by tests.
_SPARSE_ROW_DENSE_RETESTS = [0]


def _sparse_row_exceeds(
    cols: np.ndarray,
    vals: np.ndarray,
    x: np.ndarray,
    threshold: float,
    n: int,
    *,
    x_finite: bool,
) -> bool:
    """``np.dot(dense_row, x) > threshold`` for the row scattered from ``(cols, vals)``,
    with the same answer, at the cost of the nonzeros (#2387).

    A sparse sum adds in a different order from BLAS's dense dot, so the two can
    differ in the last bits. Both are within ``gamma_n * S`` of the exact value
    (Higham, *Accuracy and Stability*, eq. 3.5, with ``S = sum |a_i x_i|`` and
    ``gamma_n ~ n u``), so they agree on the comparison unless the sparse value
    lies within ``2 gamma_n S`` of the threshold. There, and whenever ``x`` has a
    non-finite entry (the dense dot turns ``0 * inf`` into NaN; the sparse one never
    sees it), the dense test is run as it always was. ``x_finite`` is
    ``np.isfinite(x).all()``, taken once by the caller for all its rows.
    """
    if vals.size and x_finite:
        prods = vals * x[cols]
        s = float(np.sum(prods))
        scale = float(np.sum(np.abs(prods)))
        if math.isfinite(s) and math.isfinite(scale) and math.isfinite(threshold):
            margin = 4.0 * (n + 2) * np.finfo(np.float64).eps * scale
            if s - margin > threshold:
                return True
            if s + margin <= threshold:
                return False
    _SPARSE_ROW_DENSE_RETESTS[0] += 1
    row = np.zeros(n, dtype=np.float64)
    row[cols] = vals
    return bool(float(np.dot(row, x)) > threshold)


def _published_integral(
    model: Model,
    x_flat: np.ndarray,
    head: np.ndarray,
    obj: float,
    obj_sign: float,
    verdict,
) -> tuple[np.ndarray, float]:
    """The verified point at its integral realisation, and its objective (#2252).

    ``verify_point`` judges a point at ``snap_integers`` of it (#1380) and
    reports the objective there, so that integral point is the one it vouched
    for. Publishing the unsnapped one instead returned an INTEGER variable at
    ``1.0000000012543357`` on ``lp_nlp_bb`` (the fixed-integer NLP leaves the
    column a barrier step inside its bound). This is #1750's rule on the HiGHS
    MILP route, applied to the OA family. A point whose integer columns are
    already integral is returned unchanged, objective included.
    """
    from discopt.validation.feasibility import snap_integers

    snapped = snap_integers(model, head)
    if np.array_equal(snapped, head) or verdict.objective is None:
        return x_flat, obj
    out = np.array(x_flat, dtype=np.float64, copy=True)
    out[: head.shape[0]] = snapped
    return out, float(obj_sign * verdict.objective)


#: Trace key naming the status a run would have reported had its exit not
#: carried a point the exit gate refused (#2696). Present only on such a run.
UNVERIFIED_EXIT_STATUS_KEY = "unverified_incumbent_exit_status"


def _with_unverified_exit_status(
    trace: dict[str, object], exit_status: Optional[str]
) -> dict[str, object]:
    """Record on ``trace`` the no-incumbent status behind an unverified exit (#2696).

    Both OA producers return a refused point, flagged ``oa/unverified_incumbent``,
    when nothing verified was found. The status they publish with it is
    ``feasible``, which says nothing about why the run stopped; this keeps the
    reason (``time_limit``, ``iteration_limit`` or ``unknown``) so a caller that
    withholds the point can report it. ``None`` leaves the trace unchanged.
    """
    if exit_status is not None:
        trace[UNVERIFIED_EXIT_STATUS_KEY] = exit_status
    return trace


def _exit_verified_incumbent(
    model: Model,
    x_flat: np.ndarray,
    obj: float,
    obj_sign: float,
    *,
    warn: bool = True,
) -> tuple[np.ndarray, float, Optional[str]]:
    """Verify the point OA is about to return; repair round-off or refuse to certify.

    ``solve_oa`` built its ``SolveResult`` with **nothing** checking the vector it
    returns — the same hole #952 closed on the matrix paths and #954 closed on
    NLP-BB (``solver.py``'s "the last of the five solve exit paths with no
    verification of the point it returns"; OA was a sixth). Measured on
    ``portfol_roundlot``: OA returned ``status="optimal"``, ``gap_certified=True``
    for a point that ``validation.feasibility.verify_point`` — this repository's
    own shipped arbiter, confirmed to have RUN (no "guard is disabled" warning) —
    rejects with ``row 5 violated by 5.632e-06 (allowed 1.000e-06)``. A solver
    certifying a point its own verifier refuses is a soundness defect, whatever
    the magnitude.

    The arbiter here is ``verify_point`` itself rather than a second check of the
    same thing. That is deliberate and is the #952 lesson: when the decision and
    the reported magnitude come from different code they drift, and a route that
    disagreed with the user-facing verifier would just move the contradiction one
    level down.

    Why the search's own gates do not already cover this: OA admits a fixed-NLP
    point through ``_is_primal_feasible`` at ``1e-4``, 100x looser than the
    declared ``abs=1e-6``, and the backend's convergence test is on *its* scaled
    error, not on the model's rows. On ``portfol_roundlot`` POUNCE reported
    ``nlp_err=7.22e-07`` while leaving four columns ``7.22e-11`` above ``lb=0``;
    a row with a ``78000`` coefficient turns that into ``5.6e-06``.

    Two outcomes, in this order:

    * **Repair.** Coordinates within :data:`_OA_EXIT_SNAP_DIST` of a finite
      declared bound are moved onto it and the point is re-verified. This is the
      shape the defect actually takes — a variable the NLP left just off the
      bound its own row forces it to — and it is adopted ONLY on a clean
      ``verify_point``, so a repair that does not work is not a repair. The
      objective is recomputed from the repaired point and returned, because that
      is the point being published; measured on ``portfol_roundlot`` the move is
      ``7.22e-11`` per column and the objective is bit-identical
      (``delta=0.0``).
    * **Refuse to certify.** A point that neither verifies nor repairs is
      returned with its status downgraded and the reason attached, never as
      ``optimal``/``gap_certified``. This is a *downgrade*, not the ``RuntimeError``
      NLP-BB raises, and the difference is load-bearing: on that path the
      incumbent's objective is also the reported dual bound, so there is no
      honest weaker claim to fall back to. Here the bound comes from the master
      relaxation and stays valid no matter what the incumbent does, so
      ``feasible``-without-certification is an available and strictly more
      informative answer than a crash.

    ``obj``/the returned objective are in OA's INTERNAL minimize units;
    ``verify_point`` reports in model units (it un-negates a MAXIMIZE model), so
    ``obj_sign`` converts between them. Getting this backwards would flip the
    sign of every maximize result, which is why the conversion is explicit rather
    than implied.

    Returns ``(x, objective, refusal_reason)``; ``refusal_reason`` is ``None``
    when the returned point verifies. ``warn=False`` drops the refusal to a debug
    record: the in-loop candidate screen (``verified_candidate``) asks the same
    question of every fixed-NLP point and logs its own refusals, and a WARNING per
    refused candidate is noise (7 per solve on ``flay03m`` rows scaled in 10^[-6,6]), not a
    statement about what the solve returns.
    """
    from discopt.validation.feasibility import verify_point

    x_flat = np.asarray(x_flat, dtype=np.float64).ravel()
    n_model = sum(int(v.size) for v in model._variables)
    # ``incumbent`` may carry columns past the user's variables (epigraph/slack
    # additions). ``_build_x_dict`` reads only the first ``n_model``, so those are
    # the only ones that reach the caller and the only ones to judge.
    head = x_flat[:n_model]

    verdict = verify_point(model, head, with_objective=True)
    if verdict.ok:
        return (*_published_integral(model, x_flat, head, obj, obj_sign, verdict), None)

    repaired = head.copy()
    n_snapped = 0
    for v, lo, hi in _declared_bound_spans(model):
        for j in range(v[0], v[1]):
            if j >= repaired.shape[0]:
                break
            for bnd in (lo[j - v[0]], hi[j - v[0]]):
                if not np.isfinite(bnd) or abs(bnd) >= 1e15:
                    continue
                d = abs(repaired[j] - bnd)
                if 0.0 < d <= _OA_EXIT_SNAP_DIST:
                    repaired[j] = float(bnd)
                    n_snapped += 1
                    break

    if n_snapped:
        second = verify_point(model, repaired, with_objective=True)
        if second.ok:
            logger.debug(
                "OA exit gate: repaired %d near-bound coordinate(s); %s -> verified",
                n_snapped,
                verdict.reason,
            )
            out = x_flat.copy()
            out[:n_model] = repaired
            repaired_obj = obj
            if second.objective is not None:
                repaired_obj = float(obj_sign * second.objective)
            return (
                *_published_integral(model, out, repaired, repaired_obj, obj_sign, second),
                None,
            )

    (logger.warning if warn else logger.debug)(
        "OA: the returned incumbent does not verify (%s) and %d near-bound "
        "repair(s) did not fix it. Reporting the point WITHOUT certification: "
        "its objective is not a proven upper bound. The master's dual bound is "
        "unaffected and is still reported.",
        verdict.reason,
        n_snapped,
    )
    return x_flat, obj, str(verdict.reason or "point failed feasibility verification")


def _declared_bound_spans(model: Model):
    """Yield ``((start, stop), lb, ub)`` per variable over the DECLARED box.

    Declared, never derived: FBBT and the OA master both tighten bounds during
    the solve, and a gate that judged a point by a *derived* bound could
    manufacture a refusal for a point the user's own model admits.
    """
    offset = 0
    for v in model._variables:
        n = int(v.size)
        lb = np.broadcast_to(np.asarray(v.lb, dtype=np.float64).ravel(), (n,))
        ub = np.broadcast_to(np.asarray(v.ub, dtype=np.float64).ravel(), (n,))
        yield (offset, offset + n), lb, ub
        offset += n


#: Consecutive OA iterations with **no** movement in either bound after which the
#: cut loop is abandoned as non-converging.
#:
#: OA's existing ``stalling_limit`` watches only the incumbent and defaults to
#: ``None`` (off), so a run whose master bound never moves had no exit at all and
#: spun until its time limit. Measured on ``alan`` (MINLPLib) with a 30 s budget::
#:
#:     OA iter    0: LB=0.000000 UB=3.000000 gap=100.0000% cuts=18
#:     OA iter    1: LB=0.000000 UB=3.000000 gap=100.0000% cuts=27
#:     ...  ~7500 iterations, +9 cuts each, neither bound ever moving
#:
#: The whole budget bought nothing: the caller's fallback then reproduced the
#: default path's answer exactly (same objective, same bound, 21 nodes) having
#: paid 30 s for the privilege.
#:
#: Aborting cannot weaken the reported bound -- by construction the bound has not
#: moved for ``_OA_NO_PROGRESS_ITERATIONS`` iterations, so the value returned is
#: the one the loop would still be holding. It only stops paying for cuts that
#: demonstrably change nothing. Deliberately generous: a genuine OA run plateaus
#: for a few iterations before a cut binds (``fac2`` sits at LB=2.6e8 for two
#: iterations, then jumps to the optimum on the third).
_OA_NO_PROGRESS_ITERATIONS = 50


def _bounds_moved(
    before: tuple[Optional[float], Optional[float]],
    after: tuple[Optional[float], Optional[float]],
) -> bool:
    """Did either OA bound move by more than floating-point noise?

    Scale-relative so a 1-ulp wobble at ``|obj| ~ 1e8`` does not read as
    progress and reset the no-progress counter forever, which would make
    :data:`_OA_NO_PROGRESS_ITERATIONS` unreachable on exactly the large-objective
    models where a stalled loop is most expensive.
    """
    for old_value, new_value in zip(before, after):
        if old_value is None or new_value is None:
            return True
        if abs(float(new_value) - float(old_value)) > 1e-9 * max(1.0, abs(float(old_value))):
            return True
    return False


def _state_fingerprint(*parts: object) -> bytes:
    """Exact digest of OA loop state, for detecting a repeated iteration (#1710).

    Arrays hash by dtype, shape and raw bytes, floats by their IEEE bytes, so two
    values collide only when they are bit-identical (``-0.0`` and ``0.0`` differ,
    which can only make a repeat look *new*, never the reverse). An unsupported
    type raises: silently skipping a component would let a changed state compare
    equal and stop the loop on a state that was in fact moving.
    """
    h = hashlib.blake2b(digest_size=24)

    def feed(obj: object) -> None:
        if obj is None:
            h.update(b"N")
        elif isinstance(obj, (bool, np.bool_)):
            h.update(b"B1" if obj else b"B0")
        elif isinstance(obj, (int, np.integer)):
            h.update(b"I" + str(int(obj)).encode() + b";")
        elif isinstance(obj, (float, np.floating)):
            h.update(b"F" + np.float64(obj).tobytes())
        elif isinstance(obj, str):
            data = obj.encode()
            h.update(b"S" + str(len(data)).encode() + b":" + data)
        elif isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            if arr.dtype == object:
                raise TypeError("_state_fingerprint: object-dtype arrays are not hashable exactly")
            h.update(b"A" + arr.dtype.str.encode() + repr(arr.shape).encode())
            h.update(arr.tobytes())
        elif isinstance(obj, _SparseRow):
            # Exact: the full width and every nonzero (#2064 review).
            h.update(b"R" + str(obj.n).encode() + b":")
            feed(obj.idx.astype(np.int64))
            feed(obj.val)
        elif isinstance(obj, (list, tuple)):
            h.update(b"L" + str(len(obj)).encode() + b"[")
            for item in obj:
                feed(item)
            h.update(b"]")
        elif isinstance(obj, (set, frozenset)):
            h.update(b"T" + str(len(obj)).encode() + b"{")
            for digest in sorted(_state_fingerprint(item) for item in obj):
                h.update(digest)
            h.update(b"}")
        else:
            raise TypeError(f"_state_fingerprint: unsupported type {type(obj).__name__}")

    for part in parts:
        feed(part)
    return h.digest()


#: How many fixed-NLP results ``solve_oa`` keeps for exact-repeat reuse (#1710).
#: A repeat is almost always of a recent call (the master re-proposing the
#: assignment it just proposed), and each entry holds a few ``n_vars`` vectors,
#: so a small LRU bounds memory on large models without losing the hits.
_FIXED_NLP_CACHE_SIZE = 32


def _fixed_nlp_attempt_cacheable(attempt: _NLPAttempt) -> bool:
    """May this fixed-NLP attempt be reused for a bit-identical later request?

    Only a solve that *converged* is a property of the subproblem alone. A
    failure, or a point accepted at a resource limit, can depend on the shrinking
    ``max_wall_time`` budget, so re-solving might answer differently; those are
    never cached (#1710).
    """
    if attempt.x is None or attempt.status is None:
        return False
    from discopt.solvers import SolveStatus

    return attempt.status == SolveStatus.OPTIMAL


def _copy_nlp_attempt(attempt: _NLPAttempt) -> _NLPAttempt:
    """Deep-enough copy so a cached attempt cannot be mutated through a consumer."""

    def _copy(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        return None if arr is None else np.array(arr, copy=True)

    return dataclasses.replace(
        attempt,
        x=_copy(attempt.x),
        multipliers=_copy(attempt.multipliers),
        raw_x=_copy(attempt.raw_x),
    )


def _compute_gap(lb: float, ub: float) -> float:
    """OA's optimality gap — see :mod:`discopt.solvers._gap` for the semantics.

    ``denom_floor=1e-10``, the floor :func:`discopt.solver._gap_values_converged`
    uses. OA compares this value to ``gap_tolerance`` to *converge*, and a
    ``1.0`` floor turned that relative tolerance into an absolute ``1e-4`` below
    unit objective scale: ``portfol_roundlot`` was certified ``optimal`` at
    0.02838 against a bound of 0.02829 (true optimum 0.02829, a 0.33% miss).
    The absolute ``1e-6`` criterion still closes a genuinely zero optimum
    (#1263).

    #2730: the absolute arm is the caller's ``abs_gap_tolerance`` when one is in
    force (:func:`~discopt.solvers._gap.requested_abs_gap`); the allowance for a
    crossed pair stays at :data:`GAP_ABS_TOL` whatever was requested, so a loose
    request stops earlier but never admits a materially crossed bound.
    """
    return optimality_gap(
        lb, ub, abs_tol=requested_abs_gap(), denom_floor=1e-10, inversion_abs_tol=GAP_ABS_TOL
    )


def _honours_abs_gap_tolerance(fn: Callable[..., SolveResult]) -> Callable[..., SolveResult]:
    """Accept ``abs_gap_tolerance=`` on an OA-family entry point (#2730).

    The value (finite, ``>= 0``; ``None`` keeps the default ``GAP_ABS_TOL``) is put
    in force for the whole call with :func:`requested_abs_gap_scope`, so every
    stopping test the method runs -- the loop's gap, the master's tolerance, the
    lazy simplex master's absolute arm, the HiGHS confirmation window and the
    final certificate -- judges the same requested accuracy.
    """

    @functools.wraps(fn)
    def wrapper(
        *args: Any, abs_gap_tolerance: Optional[float] = None, **kwargs: Any
    ) -> SolveResult:
        with requested_abs_gap_scope(abs_gap_tolerance):
            return fn(*args, **kwargs)

    return wrapper


def _lp_nlp_bb_exit_status(
    *,
    converged_early: bool,
    callback_terminated: bool,
    master_status: "SolveStatus",
    has_incumbent: bool,
    master_bound_valid: bool,
    gap: Optional[float],
    gap_tolerance: float,
    hook_stopped_before_wall: bool,
    infeasibility_proven: bool,
    wall_reached: bool,
) -> tuple[str, Optional[str]]:
    """The status and termination reason :func:`solve_lp_nlp_bb` exits with.

    Split out of the driver so the decision can be tested at every combination of
    its inputs rather than only at whichever ones a 60-second solve happens to
    produce.

    The last clause is the one with teeth. A certificate the driver already holds
    does not stop being a certificate because the *clock* -- rather than the gap
    test -- is what ended the search. ``master_bound_valid`` says the master is a
    relaxation of the MINLP, and a MIP tree's dual bound bounds its own optimum
    whether the tree finished or was cut off mid-search, so ``gap <=
    gap_tolerance`` on that bound is the same certificate a converged run reports.
    Before this, a run that ended on the wall was reported ``feasible`` even with
    the gap closed: ``squfl015-060`` at default settings finished with dual bound
    366.6218167383147 against incumbent 366.62181673996474 -- a relative gap of
    4.5e-14 against a 1e-4 tolerance -- and reported ``feasible``.

    ``termination_reason`` is deliberately NOT rewritten to ``gap_tolerance`` when
    that clause fires: the search really did stop on the clock, and the trace
    should keep saying so. Status answers "is the answer proven"; the reason
    answers "why did the loop end". They are different questions.

    A master that ends ``infeasible`` is an infeasibility certificate only when
    the master is a relaxation of the feasible set and nothing but valid rows
    pruned it: ``infeasibility_proven`` (#1673 B4). With an incumbent in hand it
    is never one -- the incumbent is a feasible point -- and the run is
    ``feasible``. Without one and without the proof it is ``no_feasible_point``.
    Measured on ``min (x0+4)^2 + (x2-2)^2 s.t. x0**-3.5 - x2**2 <= 0`` (optimum
    21.555), which a false convexity certificate sent here: the OA cuts of the
    concave ``-x2**2`` emptied the master and the run reported ``infeasible``
    while also returning an incumbent of 54.53.

    ``wall_reached`` (#2470): the in-house master reports every unfinished stop as
    ``ITERATION_LIMIT`` (its node-limit status), including the clock, and this
    driver sets no node limit. A master that ran to the wall with no incumbent was
    therefore reported ``iteration_limit`` (``tls4``, ``fo9`` with the route given
    the whole budget). With the wall reached the status is ``time_limit``.
    """
    from discopt.solvers import SolveStatus

    status = "feasible"
    termination_reason: Optional[str] = None
    if converged_early and has_incumbent:
        # Stopped on the certificate, not on the clock or the caller's option.
        termination_reason = "gap_tolerance"
        status = (
            "optimal"
            if master_bound_valid and gap is not None and gap <= gap_tolerance
            else "feasible"
        )
    elif callback_terminated:
        # The clock and the hook both come back through the same callback, so name
        # whichever one it was rather than reporting a time limit that may not have
        # been reached.
        termination_reason = "termination_hook" if hook_stopped_before_wall else "time_limit"
        status = "time_limit" if not has_incumbent else "feasible"
    elif master_status == SolveStatus.INFEASIBLE:
        if has_incumbent:
            status = "feasible"
        else:
            status = "infeasible" if infeasibility_proven else "no_feasible_point"
    elif master_status == SolveStatus.TIME_LIMIT:
        status = "time_limit" if not has_incumbent else "feasible"
    elif master_status == SolveStatus.ITERATION_LIMIT:
        if has_incumbent:
            status = "feasible"
        else:
            status = "time_limit" if wall_reached else "iteration_limit"
    elif master_status == SolveStatus.OPTIMAL and has_incumbent:
        # A finished master certifies only through a bound that is a proof: a
        # heuristic no-good cut (#2432) leaves the bound reported but unproven.
        status = (
            "optimal"
            if master_bound_valid and gap is not None and gap <= gap_tolerance
            else "feasible"
        )
    elif not has_incumbent:
        status = "no_feasible_point"
    if (
        status == "feasible"
        and has_incumbent
        and master_bound_valid
        and gap is not None
        and gap <= gap_tolerance
    ):
        # ``gap`` comes from :func:`_compute_gap`, which reports 1.0 -- never a
        # small number -- when the bound ordering is materially inverted, so a
        # broken certificate cannot reach this branch (see ``solvers._gap``).
        status = "optimal"
    if termination_reason is None:
        termination_reason = status
    return status, termination_reason


def solve_feasibility_pump(
    model: Model,
    time_limit: float = 3600.0,
    gap_tolerance: float = 1e-4,
    max_iterations: int = 100,
    nlp_solver: str = "ipm",
    initial_point: Optional[np.ndarray] = None,
    feasibility_norm: str = "L_infinity",
    add_no_good_cuts: bool = True,
    fp_iteration_limit: Optional[int] = None,
    fp_cutoffdecr: float = 0.0,
    fp_projcuts: Optional[bool] = None,
    fp_transfercuts: bool = False,
    fp_projzerotol: float = 0.0,
    fp_mipgap: Optional[float] = None,
    fp_discrete_only: bool = True,
    fp_main_norm: Optional[str] = None,
    fp_norm_constraint: bool = False,
    fp_norm_constraint_coef: float = 1.0,
    milp_solver: str = "auto",
    **kwargs,
) -> SolveResult:
    """Run the MIP-NLP feasibility pump as a standalone heuristic method.

    ``milp_solver`` selects the engine of the integer-projection MILPs, as on
    every other MIP-NLP method (#1614 E-01(d): it used to be rejected here).
    """
    if kwargs:
        raise ValueError(
            "Unsupported feasibility-pump option(s): "
            + ", ".join(sorted(kwargs))
            + ". Supported FP options are: "
            + ", ".join(sorted(FP_OPTION_KEYS))
            + ", add_no_good_cuts, feasibility_norm, milp_solver."
        )
    t_start = time.perf_counter()
    fp_config = _normalize_fp_config(
        feasibility_norm=feasibility_norm,
        add_no_good_cuts=bool(add_no_good_cuts),
        fp_iteration_limit=fp_iteration_limit,
        fp_cutoffdecr=fp_cutoffdecr,
        fp_projcuts=fp_projcuts,
        fp_transfercuts=fp_transfercuts,
        fp_projzerotol=fp_projzerotol,
        fp_mipgap=fp_mipgap,
        fp_discrete_only=fp_discrete_only,
        fp_main_norm=fp_main_norm,
        fp_norm_constraint=fp_norm_constraint,
        fp_norm_constraint_coef=fp_norm_constraint_coef,
    )
    feasibility_norm = fp_config.feasibility_norm
    ready = _set_up(model, t_start, time_limit)
    if isinstance(ready, SolveResult):
        return ready
    decomp = ready
    evaluator = decomp.evaluator
    obj_sign = (
        -1.0
        if (model._objective is not None and model._objective.sense == ObjectiveSense.MAXIMIZE)
        else 1.0
    )

    if len(decomp.int_indices) == 0:
        x_sol, obj = _solve_nlp_relaxation(
            evaluator,
            decomp.lb,
            decomp.ub,
            nlp_solver,
            initial_point=initial_point,
            max_wall_time=_remaining_wall(t_start, time_limit),
        )
        wall_time = time.perf_counter() - t_start
        if x_sol is not None:
            return SolveResult(
                status="feasible",
                objective=obj_sign * obj,
                bound=None,
                gap=None,
                x=_build_x_dict(x_sol, model),
                wall_time=wall_time,
                gap_certified=False,
            )
        return SolveResult(
            status="no_feasible_point",
            objective=None,
            bound=None,
            gap=None,
            x=None,  # no incumbent -- see SolveResult.x's contract (#1105)
            wall_time=wall_time,
            gap_certified=False,
        )

    fp = _run_feasibility_pump(
        model,
        decomp,
        nlp_solver=nlp_solver,
        initial_point=initial_point,
        time_limit=time_limit,
        gap_tolerance=gap_tolerance,
        max_iterations=_fp_iteration_count(max_iterations, fp_config.iteration_limit),
        feasibility_norm=feasibility_norm,
        add_no_good_cuts=fp_config.add_no_good_cuts,
        fp_main_norm=fp_config.main_norm,
        fp_mipgap=fp_config.mipgap,
        fp_discrete_only=fp_config.discrete_only,
        fp_projzerotol=fp_config.projzerotol,
        milp_solver=milp_solver,
    )
    wall_time = time.perf_counter() - t_start
    if fp.best_x is not None and fp.best_obj is not None:
        return SolveResult(
            status="feasible",
            objective=obj_sign * fp.best_obj,
            bound=None,
            gap=None,
            x=_build_x_dict(fp.best_x, model),
            wall_time=wall_time,
            mip_count=fp.mip_count,
            gap_certified=False,
        )
    return SolveResult(
        status="no_feasible_point",
        objective=None,
        bound=None,
        gap=None,
        x=None,  # no incumbent -- see SolveResult.x's contract (#1105)
        wall_time=wall_time,
        mip_count=fp.mip_count,
        gap_certified=False,
    )


def _continuous_model_is_certified_convex(decomp: "_DecomposedProblem") -> bool:
    """Is the *continuous* model provably convex — objective AND every constraint?

    The gate on certifying a single local NLP solve as the global optimum. Without
    it, ``solve_oa``/``solve_lp_nlp_bb`` returned ``status="optimal"`` with
    ``bound = objective`` and ``gap = 0.0`` for ANY integer-free model, because an
    integer-free OA "loop" is one NLP solve and the code read that as a proof.

    Measured on MINLPLib ``trig`` (one continuous variable on ``[-2, 5]``, one
    nonconvex row): ``mip_nlp_method="lp_nlp_bb"`` returned ``optimal`` at
    ``-2.479027828`` with ``bound = -2.479027828``, while the true minimum over the
    declared box is ``-3.762500358`` (brute force at ``x = 2.667``, and MINLPLib's
    own value). A local NLP found a local minimum and the caller was handed it as a
    certificate. Found by #1141's corpus panel; it predates that work and is
    identical with the panel's flag on or off.

    Convex objective + convex constraints is exactly the condition under which a
    local minimum is global, which is what the certificate claims.
    """
    if not (decomp.obj_is_linear or decomp.oa_objective_is_convex):
        return False
    mask = decomp.oa_constraint_mask
    if decomp.oa_has_unclassified_constraints:
        return False
    if decomp.n_cons == 0:
        return True
    if not mask:
        return False
    return all(mask)


class _IntegerFreeVerdict(NamedTuple):
    """What :func:`_integer_free_nlp_verdict` proved about an integer-free OA solve.

    ``bound`` (internal minimization space) is the rigorous lower bound to publish
    when ``certified``; never the NLP's own objective (#2550). ``better_x`` /
    ``better_obj`` are a feasible point strictly better than the NLP's that the
    certificate exhibited, which the caller reports as the incumbent.
    """

    certified: bool
    certified_infeasible: bool
    bound: Optional[float] = None
    better_x: Optional[np.ndarray] = None
    better_obj: Optional[float] = None


def _integer_free_nlp_verdict(
    attempt: _NLPAttempt,
    decomp: "_DecomposedProblem",
    evaluator,
    model: Model,
    *,
    heuristic_nonconvex: bool,
    gap_tolerance: float = 1e-6,
) -> _IntegerFreeVerdict:
    """The certificate verdict for an integer-free OA "loop" (#1501, #2550).

    An integer-free OA/LP-NLP-BB run is ONE local NLP solve. Convexity of the model
    (:func:`_continuous_model_is_certified_convex`) is necessary for that solve to
    be a global certificate, but it is not sufficient:

    * **The solve has to have converged.** :func:`_solve_nlp_attempt` also accepts
      a primal-feasible point from an ``ITERATION_LIMIT`` / ``TIME_LIMIT`` exit
      (right for an OA incumbent, wrong for a proof). #1501: ``min |x - 2|`` on
      ``[-3, 3]`` stopped at the iteration limit at ``x = 2.94`` and was
      certified ``optimal`` at ``0.9406`` (true optimum ``0``).
    * **The model has to be smooth.** A gradient-based NLP carries one
      subgradient at an ``abs``/``min``/``max`` kink and oscillates there; its
      stationarity test says nothing reliable about optimality of the nonsmooth
      model. This is the same predicate the default route (and #1297's convex
      MINLP route) uses to refuse the single-NLP certificate on such models.
    * **A failed solve is not an infeasibility proof.** Before #1501 *any* empty
      attempt on a convex model was reported ``infeasible`` with
      ``gap_certified=True`` — including ``Error_In_Step_Computation`` on the
      feasible ``min |x-2| + |y+1|`` and ``Diverging_Iterates`` on the unbounded
      LP ``min x``. The only failure that is a proof is the one
      :func:`_assignment_proven_infeasible` admits: restoration converged to a
      minimizer of the violation of a convex, smooth feasible set, with the
      violation still positive.
    * **A converged exit is not a bound either (#2550).** The NLP's stopping test
      runs on its own scaled problem; on a flat convex objective it stops on a
      small gradient far from the minimizer. ``min -log(x+1) + 1e-9 x`` on
      ``x >= 0`` exited ``OPTIMAL`` at ``-18.512`` and was certified with
      ``bound = objective`` against a true minimum of ``-19.723``. The certificate
      now rests on the default route's unscaled KKT check and rigorous tangent
      bound (:func:`discopt.solver._convex_nlp_certificate`), the same gate the
      single-NLP path applies since #849/#1596; it is withheld when that bound
      does not close the gap.
    """
    from discopt.solver import _model_contains_nonsmooth_node
    from discopt.solvers import SolveStatus

    if heuristic_nonconvex or not _continuous_model_is_certified_convex(decomp):
        return _IntegerFreeVerdict(False, False)
    if _model_contains_nonsmooth_node(model):
        return _IntegerFreeVerdict(False, False)
    if attempt.x is not None:
        if attempt.status != SolveStatus.OPTIMAL:
            return _IntegerFreeVerdict(False, False)
        return _integer_free_kkt_certificate(attempt, decomp, evaluator, model, gap_tolerance)
    if decomp.n_cons == 0:
        return _IntegerFreeVerdict(False, False)
    return _IntegerFreeVerdict(
        False, _assignment_proven_infeasible(attempt, evaluator, decomp.oa_constraint_mask)
    )


def _integer_free_published(
    verdict: _IntegerFreeVerdict, x: np.ndarray, obj: float
) -> tuple[np.ndarray, float, Optional[float]]:
    """``(x, objective, bound)`` an integer-free OA solve publishes (internal space).

    The certificate's better point, when it exhibited one, replaces the NLP's
    (#1499); ``bound`` is ``None`` unless certified.
    """
    if not verdict.certified:
        return x, float(obj), None
    if verdict.better_x is not None and verdict.better_obj is not None:
        x, obj = verdict.better_x, verdict.better_obj
    return x, float(obj), verdict.bound


def _integer_free_kkt_certificate(
    attempt: _NLPAttempt,
    decomp: "_DecomposedProblem",
    evaluator,
    model: Model,
    gap_tolerance: float,
) -> _IntegerFreeVerdict:
    """Run the default route's convex single-NLP certificate on ``attempt`` (#2550).

    Certified only when the unscaled KKT residuals pass and the rigorous bound
    closes the gap, exactly the acceptance test of the default route's
    convexity-certified single-NLP path in ``solver.py``.
    """
    from discopt.solver import (
        _KKT_STATIONARITY_REL_TOL,
        _CertificateShapeError,
        _convex_nlp_certificate,
        _fbbt_implied_box,
        _infer_constraint_bounds,
        _termwise_certificate_region,
    )

    n = int(evaluator.n_variables)
    refuse_region, cvx_box = _termwise_certificate_region(model, n)
    if refuse_region:
        return _IntegerFreeVerdict(False, False)
    # The box the NLP was solved over (the one the certificate's tangents are
    # minimized over); the same arrays ``_solve_nlp_relaxation`` received.
    lb, ub = decomp.lb, decomp.ub
    cl, cu = _infer_constraint_bounds(model, evaluator)
    try:
        cert = _convex_nlp_certificate(
            evaluator,
            np.asarray(attempt.x, dtype=np.float64),
            attempt.multipliers,
            np.asarray(lb, dtype=np.float64),
            np.asarray(ub, dtype=np.float64),
            np.asarray(cl, dtype=np.float64),
            np.asarray(cu, dtype=np.float64),
            attempt.objective,
            gap_tolerance=gap_tolerance,
            implied_box=_fbbt_implied_box(model, n),
            convexity_box=cvx_box,
        )
    except _CertificateShapeError:
        raise  # a defect in the certificate's inputs, not an uncertifiable point
    if (
        cert is None
        or cert.bound is None
        or not cert.gap_closed  # #2735: a bound kept for reporting only
        or cert.stationarity_rel > _KKT_STATIONARITY_REL_TOL
        or cert.complementarity_rel > max(gap_tolerance, 1e-6)
    ):
        logger.info(
            "Integer-free OA: the NLP exited optimal but its unscaled KKT certificate "
            "does not close the gap; reporting the point uncertified (#2550)."
        )
        return _IntegerFreeVerdict(False, False)
    return _IntegerFreeVerdict(
        True,
        False,
        bound=float(cert.bound),
        better_x=None if cert.better_x is None else np.asarray(cert.better_x, dtype=np.float64),
        better_obj=None if cert.better_obj is None else float(cert.better_obj),
    )


def _oa_node_cuts_enabled() -> bool:
    """``DISCOPT_OA_NODE_CUTS``: separate ECP cuts at *fractional* master nodes.

    Default-**ON** since the #1141 graduation panel. Adding a supporting hyperplane
    at a fractional node is sound (a convex constraint's tangent underestimates it
    everywhere, so the row is globally valid) but it CHANGES the master's dual
    bound — CLAUDE.md §5 regime 2 — so it shipped default-OFF until a corpus-wide
    differential panel cleared both bars.

    That panel, over the 119 vendored MINLPLib instances (``lp_nlp_bb`` on the
    in-house simplex master, 30 s per arm, interleaved, incumbents
    feasibility-verified): 37/119 rows exercised it, 189 soundness checks,
    **0 violations**, certificates **42 -> 44** with none lost, total wall
    601.9 s -> 536.8 s (**−10.8 %**), **10 dual bounds tighter and 2 looser**
    (``clay0303hfsg`` and ``fac2``, neither certified by either arm). On the class
    the issue is about it is 6–16x. Recorded in
    ``docs/dev/performance-plan.md`` §25.

    ``DISCOPT_OA_NODE_CUTS=0`` is the opt-out and restores the pre-#1141 master
    exactly. Ignored on the SHOT profile, which is *defined* by fractional-point
    hyperplane generation and therefore always separates at nodes.
    """
    return os.environ.get("DISCOPT_OA_NODE_CUTS", "1") not in ("0", "", "false", "False")


def _oa_master_nlp_incumbent_enabled() -> bool:
    """``DISCOPT_OA_MASTER_NLP_INCUMBENT``: hand the in-house lazy master the
    fixed-NLP incumbent its separator finds (#2302), so the tree prunes on it.

    LP/NLP-BB (Quesada and Grossmann 1992) prunes every master node whose bound
    reaches the best NLP value. The in-house tree only knew the master points its
    separator *accepted*; a vetoed point whose fixed NLP produced a better
    incumbent left the tree without an upper bound, so it went on diving to
    integer points the NLP had already beaten. Measured on the #2302 gate-sizing
    model: 114 of the 119 points it offered had a master objective at or above the
    running NLP incumbent. The HiGHS master gets the pruning implicitly (HiGHS keeps
    a vetoed point as its own incumbent until the restart).

    The offer is the verified incumbent (``accept_incumbent``) lifted to the
    master's columns by :func:`_extend_master_mip_start`. The driver checks it
    against the box, integrality and every current row, then re-separates it, and
    adopts it only if it improves; the master stays a relaxation, and its incumbent
    is never what this driver reports (only ``master_result.bound`` is read). So
    this changes which nodes are explored, never the validity of a bound.
    ``=0`` restores the pre-#2302 tree exactly (no offer is wired).
    """
    return os.environ.get("DISCOPT_OA_MASTER_NLP_INCUMBENT", "1") not in (
        "0",
        "",
        "false",
        "False",
    )


#: #2432: share of the route's ``time_limit`` the master-point primal phase may spend,
#: counted from when the trigger fires (and never past the route's own deadline).
_MASTER_PRIMAL_SHARE = 0.4
#: #2432: per-round node budget of the plain master MILP while rounds keep finding
#: points. A node budget rather than a wall cap, so which points the phase proposes
#: does not depend on machine speed. Measured on the ``fo7``/``o7_ar5_1`` initial
#: masters: no point at 200 nodes, a point at 1,000.
#:
#: #2487: a round that spends it with no point leaves the private master unchanged,
#: so re-running it under a doubled budget (the #2432 schedule) repeated the whole
#: search prefix. Every later round instead asks the HiGHS-design search for its
#: first improving point (``max_improving_sols=1``) within the phase's deadline.
#: Measured on the ``fo9`` initial master: the first point needs 4,661 nodes (5.2 s),
#: and the doubling rounds (1k, 2k, 4k, then 8k cut by the deadline after ~11.9 s)
#: never reached it.
_MASTER_PRIMAL_ROUND_NODES = 1000
#: #2487: node cap of a first-point round: the plain driver's own default, so only
#: the phase deadline and the first point end it.
_MASTER_PRIMAL_FIRST_POINT_NODES = 1_000_000
#: #2432: rounds before the phase gives up, whatever time is left.
_MASTER_PRIMAL_MAX_ROUNDS = 12
#: #2432: master nodes the single tree runs with no incumbent before the phase
#: interrupts it. A tree that finds its own point first never runs the phase and is
#: unchanged. Measured on the #2432 layout masters: ~900 nodes/s, 0 integral nodes in
#: 13,379; on the in-repo corpus the tree finds its first point well before this.
_MASTER_PRIMAL_TRIGGER_NODES = 1000
#: #2432: the trigger fires only while the route has used at most this share of its
#: ``time_limit``. A tree whose nodes are slow (``tls6``: 1,019 nodes took 14.3 s of
#: 15) would otherwise be interrupted with no budget left for the phase or the
#: restarted tree.
_MASTER_PRIMAL_TRIGGER_LATEST_SHARE = 0.25


def _merge_master_runs(first: "MILPResult", second: "MILPResult") -> "MILPResult":
    """The lazy master's result after a #2432 interrupt-and-restart.

    ``second`` is a complete search of the same relaxation, so its status and point
    are the result. It starts from ``master.A_ub`` only: the rows the first tree and
    the phase separated are not handed over and come back only if the separator
    finds them again. That costs repeated separation, never soundness, since every
    row the separator adds is valid for the relaxation. Each tree's bound is a valid
    lower bound on that relaxation's optimum (an interrupted tree keeps a valid bound,
    it is only uncertified), so the larger of the two is reported: a restarted tree
    stopped early must not discard what the first one proved. The work of both trees
    is counted: node counts and every integer count in ``callback_stats`` are summed,
    other entries come from ``second``.
    """
    merged = dict(second.callback_stats or {})
    for key, val in (first.callback_stats or {}).items():
        other = merged.get(key)
        if (
            isinstance(val, int)
            and not isinstance(val, bool)
            and isinstance(other, int)
            and not isinstance(other, bool)
        ):
            merged[key] = val + other
    bounds = [b for b in (first.bound, second.bound) if b is not None and math.isfinite(b)]
    bound = max(bounds) if bounds else second.bound
    if bound is not None and second.objective is not None and math.isfinite(second.objective):
        # Never report a bound past the second tree's own incumbent; lowering a
        # lower bound is always sound.
        bound = min(bound, float(second.objective))
    return dataclasses.replace(
        second,
        bound=bound,
        node_count=int(first.node_count or 0) + int(second.node_count or 0),
        iterations=int(first.iterations or 0) + int(second.iterations or 0),
        wall_time=float(first.wall_time or 0.0) + float(second.wall_time or 0.0),
        callback_stats=merged,
    )


def _lp_nlp_bb_master_primal_enabled() -> bool:
    """``DISCOPT_LP_NLP_BB_MASTER_PRIMAL``: when the in-house lazy master has searched
    ``_MASTER_PRIMAL_TRIGGER_NODES`` nodes with no incumbent, find one from integral
    points of the master MILP and restart the tree from it (#2432).

    **Why.** The in-house lazy master runs the driver's *batched* search: the
    HiGHS-design search (plunging, its primal heuristics) is refused whenever a
    lazy hook is installed. On convex big-M models whose relaxation leaves many
    binaries fractional, the batched search never reaches an integral node, so the
    separator -- the only place a fixed NLP is solved -- is never called. Measured
    on ``fo7`` (#2432): 13,379 master nodes in 15 s, **0** lazy calls; the same
    initial master solved as a plain MILP found an integral point (23.51) through
    the HiGHS-design search, and the batched search alone found none in 8,874 nodes.

    **What.** The route's check-in stops the tree once it has processed the trigger's
    node count with no incumbent. :func:`_run_master_point_primal` then solves a
    private copy of the master as a plain MILP under a node budget (after a round that
    spends it with no point, asking for the first improving point instead, #2487),
    hands its point to the route's own lazy separator (fixed NLP, verified
    ``accept_incumbent``, and
    only the rows the single tree would add for that point), adds the returned rows
    plus a no-good over the binary columns to the private copy, and repeats. A fresh
    tree then searches the rest of the budget, seeded with the incumbent as
    ``mip_start``; :func:`_merge_master_runs` counts both trees' work. A tree that
    finds its own point before the trigger never runs the phase and is the flag-off
    search exactly.

    With the #2470 HiGHS phase armed (the default when ``highspy`` imports) this trigger
    is off and the phase is that one's fallback (#2881): it runs in the tree's check-in
    only when HiGHS returned no incumbent, and the tree is not restarted.

    **Soundness.** No point is adopted unless ``accept_incumbent``'s exit screen
    passes it. The rows the separator adds to the shared pool are the rows the
    single tree adds at the same point. The no-good cuts stay in the heuristic's
    private copy and never reach the tree. Both trees search the same relaxation and
    each one's bound is valid for it, so the larger is reported. The trigger fires
    only within ``_MASTER_PRIMAL_TRIGGER_LATEST_SHARE`` of the route's budget, so a
    slow tree is never interrupted with nothing left to restart with.

    **Why a trigger, not a pre-pass.** Run before the tree, the phase cost the
    corpus instances whose tree finds a point unaided: ``clay0303hfsg`` 3.24 ->
    6.02 s (sd <= 0.14, 3 reps), 2.2 of its 2.8 s in fixed NLPs on master optima the
    tree never visits.

    **Graduated on introduction** (CLAUDE.md §5; ``=0`` restores the old tree
    exactly). Panel 2026-12-05, 30 s, OFF/ON interleaved
    (``scripts/panel_2432_master_point_primal.py``): the #2432 set, points 0/27 ->
    18/27, all verified, 0 objectives past ``minlplib.solu``, 0 bounds past an
    optimum, ``m7_ar4_1`` certified; the in-repo corpus (74 instances), 438 checks,
    0 problems, certified 59 -> 60, nodes 7,722 -> 7,235, wall 591.0 -> 590.7 s,
    the trigger firing on none of its 22 route instances (so the node and wall
    differences are run-to-run spread: ``cvxnonsep_nsig30`` alone varies 4,995 /
    5,051 nodes with the flag OFF, and ``tspn10`` certifies at 28.3 s in one arm and
    times out at 30.1 s in the other, off the route). Entry experiment and the
    falsified alternatives: ``docs/dev/performance-plan.md`` §124.
    """
    return os.environ.get("DISCOPT_LP_NLP_BB_MASTER_PRIMAL", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


#: #2470: share of the route's remaining budget the HiGHS primal phase may spend.
_HIGHS_PRIMAL_PHASE_SHARE = 0.2
#: #2881: share of the route's remaining budget the #2432 phase may spend as the HiGHS
#: phase's fallback. At 0.2 (~3.7 s of a 30 s solve) ``fo9_ar2_1``, which needed 6.1 s
#: before the phase was seeded with HiGHS's rows, ended with no point. It stops at the
#: first point, so only an instance that still has none pays the whole share.
_MASTER_PRIMAL_FALLBACK_SHARE = 0.4
#: #2892: most rounds of :func:`_run_master_rounds`, and its share of the remaining time.
_MASTER_ROUNDS_MAX = 10
_MASTER_ROUNDS_SHARE = 0.4
#: #2470: share of the route's budget the in-house tree runs before the phase fires.
#: An instance the tree certifies before it never runs the phase (``clay0303hfsg``,
#: certified at ~4 s of 30, took 12 s with the phase run before the tree, and 13 s
#: with the trigger at 0.1: its tree had processed 5 nodes by 3 s).
_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE = 0.2


def _lp_nlp_bb_highs_primal_phase_enabled() -> bool:
    """``DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE`` (#2470): once the in-house lazy master's
    tree has used ``_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE`` of the budget without closing
    the gap, run the HiGHS lazy master with the same separator for
    ``_HIGHS_PRIMAL_PHASE_SHARE`` of what is left, from inside the tree's check-in,
    and hand its incumbent to the running tree. **Default ON**; ``=0`` opts out.

    **Why.** On #2470's 90 instances (30 s) the in-house master is the better *bound*
    engine and the worse *primal* one: run alone, the HiGHS master reaches 78
    incumbents against 68 and a median primal gap of 5% against 33%, but a worse bound
    on 50 instances against 17. The in-house master's batched search reaches almost no
    integral node on these masters (``fo9``: 7,813 nodes, 0 points to the separator),
    and on ``fo9``'s master HiGHS's root sub-MIP finds a point in 0.9 s that the
    in-house engine does not find in 10 s.

    **What.** The phase is a heuristic. Its points reach ``accept_incumbent`` only
    through the route's own separator (fixed NLP, verified), and its HiGHS bound is
    **discarded**. The incumbent reaches the in-house tree through the #2302 offer,
    asked at every batch boundary while the phase is armed (``incumbent_at_checkin``),
    so the tree keeps its frontier, rows and bound. After the phase a veto no longer
    restarts the tree (``restart_allowed``): a #2223 restart exists because the first
    tree is built before any OA row does, and one after the phase discarded a tree
    that had run a fifth of the budget. An instance the tree certifies before the
    trigger never runs the phase; while armed it replaces the #2432 no-incumbent
    phase's trigger. Needs ``highspy``; off under ``deterministic`` (its trigger and budget are
    wall-clock: no work metric spans HiGHS's tree and the fixed NLPs). Read per call.

    **Graduated** (CLAUDE.md section 5, ``performance-plan.md`` section 136.1). The
    first design stopped the tree for the phase and restarted it after; on ``m7`` the
    restart cost the certificate (OFF 3/3, ON 0/3), so it failed bar 1. The in-tree
    design's panel, the 134 routed instances, 30 s, OFF / ON / OFF2 interleaved,
    every incumbent verified: 609 checks, no false bound or unverified point; on
    #2470's 90, incumbents 71 / 80 / 72 and median primal gap 12.5% / 5.6% / 14.3%;
    over the 134, certified 30 / 30 / 30, primal better on 50 / worse on 22 against
    OFF (OFF2: 8 / 9), bound better on 37 / worse on 33 (OFF2: 15 / 20), total wall
    +0.3%. The cost: 5 of the 29 instances both arms certify are 2-7 s slower
    (``m7`` 15.2 -> 22.2 s), the phase's budget spent on a tree that would have
    certified anyway; all still certify.

    **When it finds nothing** (#2881) the #2432 master-point phase runs next, from the
    same check-in, for up to ``_MASTER_PRIMAL_FALLBACK_SHARE`` of what is then left and
    starting from the rows HiGHS's vetoed points produced, unless
    ``DISCOPT_LP_NLP_BB_MASTER_PRIMAL=0``.
    """
    return os.environ.get("DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


def _lp_nlp_bb_late_restart_gate_enabled() -> bool:
    """``DISCOPT_LP_NLP_BB_LATE_RESTART_GATE`` (#2721): when the #2470 HiGHS primal
    phase is not armed (no ``highspy``, or ``DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE=0``),
    the in-house lazy master stops restarting its tree (#2223) from the first check-in
    after the route has run ``_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE`` of its budget. That is
    the check-in at which the armed phase fires and switches restarts off on the default
    path. (A first version refused every restart asked for after that instant, between
    check-ins too, which the phase does not: ``ndcc13persp`` lost its certificate 3/3
    with it and keeps it 3/3 with the check-in trigger.) Default ON since its CLAUDE.md
    section 5 panel (``performance-plan.md`` section 189: 323 LP/NLP-BB-routed MINLPLib
    instances, ``highspy`` blocked, 30 s, 969 checks, no wrong or unverified result,
    certified 231 -> 233); ``=0`` keeps restarts capped by count only. Off under
    ``deterministic`` (the trigger is a wall clock). Read per call; a value it does
    not recognize raises ``ValueError``.

    **Why.** A #2223 restart re-roots the tree to put the OA rows gathered so far into
    the root LP. The reason #2470 (``m7``) and #2487 (``o8_ar4_1``) switch restarts off
    after their phases holds without either phase: a late restart discards a tree that
    has run a fifth of the budget, and pays a new root cut carve. With ``highspy``
    blocked, the default arm's phase never fires, so restarts were gated only by the
    cap of 3. Measured (#2721, ``main`` ``5830123``, 30 s, ``highspy`` blocked):
    ``squfl030-100persp`` certifies with the restart cap at 0, 1 or 2 (18 / 20 / 25 s)
    and not at 3; ``batchs121208m`` certifies deterministically at 0, 1 or 2 (179 / 370
    / 137 nodes) and in 1 of 4 runs at 3. The default arm runs 2 restarts on both,
    the phase stopping the third.
    """
    raw = os.environ.get("DISCOPT_LP_NLP_BB_LATE_RESTART_GATE", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"DISCOPT_LP_NLP_BB_LATE_RESTART_GATE={raw!r} is not recognized (expected "
        "1/true/yes/on or 0/false/no/off). Refusing rather than silently picking an arm."
    )


def _run_master_rounds(
    lazy_kwargs: dict[str, object],
    lazy_callback: Callable[[np.ndarray], list[tuple[np.ndarray, float]]],
    *,
    mip_start: Callable[[], Optional[np.ndarray]],
    closed: Callable[[float], bool],
    pending: Callable[[], Optional[tuple[sp.csr_matrix, np.ndarray]]],
    use_highs: bool,
    deadline: float,
) -> dict[str, object]:
    """#2892: multi-tree outer approximation on a master whose LP relaxation has converged
    (:meth:`SeparableRowEpigraph.converge`): solve the MILP, hand its solution to the
    separator (which solves the fixed NLP and returns the violated rows), add the rows, and
    repeat until ``closed`` holds for the MILP's value, no row comes back, or ``deadline``.
    ``pending`` gives further valid rows to add (the tangents at the fixed NLP's solution).

    The lazy tree asks the separator at every incumbent it meets, and the early ones are poor;
    an optimal solution of a tight master has an assignment close to optimal. ibs2's first
    one is optimal, where the lazy tree and the HiGHS lazy phase reached 4.5277 in 42 s against
    4.45285. The rows stay in ``lazy_kwargs``' master; the MILPs' bounds are discarded."""
    solve: Callable[..., MILPResult]
    if use_highs:
        from discopt.solvers.milp_highs import solve_milp as solve_highs

        # The bound is discarded: no presolve-free cross-solve for it.
        solve = functools.partial(solve_highs, confirm_bound_from=math.inf)
    else:
        from discopt.solvers.milp_simplex import solve_milp as solve

    stats: dict[str, object] = {"rounds": 0, "rows": 0, "closed": False}
    t0 = time.perf_counter()
    for k in range(_MASTER_ROUNDS_MAX):
        left = deadline - time.perf_counter()
        if left <= 0.0:
            break
        res = solve(
            **{
                key: lazy_kwargs[key]
                for key in ("c", "A_ub", "b_ub", "A_eq", "b_eq", "bounds", "integrality")
            },
            time_limit=left,
            gap_tolerance=cast(float, lazy_kwargs["gap_tolerance"]),
            mip_start=mip_start(),
        )
        if res.x is None or res.objective is None:
            break
        stats["rounds"] = k + 1
        rows = lazy_callback(np.asarray(res.x, dtype=np.float64)) or []
        blocks = []
        if rows:
            blocks.append(
                (
                    sp.csr_matrix(np.asarray([row for row, _ in rows], dtype=np.float64)),
                    np.array([float(rhs) for _, rhs in rows]),
                )
            )
        more = pending()
        if more is not None:
            blocks.append(more)
        for matrix, values in blocks:
            stats["rows"] = int(cast(int, stats["rows"])) + values.size
            lazy_kwargs["A_ub"] = sp.vstack([lazy_kwargs["A_ub"], matrix], format="csr")
            lazy_kwargs["b_ub"] = np.r_[cast(np.ndarray, lazy_kwargs["b_ub"]), values]
        if closed(float(res.objective)):
            stats["closed"] = True
            break
        if not blocks:
            break
    stats["wall_s"] = round(time.perf_counter() - t0, 3)
    return stats


def _run_highs_primal_phase(
    lazy_kwargs: dict[str, object],
    lazy_callback: Callable[[np.ndarray], list[tuple[np.ndarray, float]]],
    *,
    budget: float,
    highs_kwargs: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, object], list[tuple[np.ndarray, float]], "MILPResult"]:
    """Run the HiGHS lazy master on the in-house master's data for ``budget`` seconds.

    ``highs_kwargs`` carries the HiGHS-master options the route itself would pass
    (its master-LP ECP rounds, its HiGHS options). Returns the trace stats, the rows the
    separator returned (master space, ``row @ x <= rhs``), and the phase's result with
    its bound removed.
    """
    from discopt.solvers.milp_highs import solve_milp_with_lazy_cuts as _highs_lazy

    t0 = time.perf_counter()
    rows: list[tuple[np.ndarray, float]] = []
    stats: dict[str, object] = {"ran": True, "budget_s": round(budget, 3)}

    def _sep(x: np.ndarray) -> list[tuple[np.ndarray, float]]:
        out = lazy_callback(x)
        out = [] if out is None else list(out)
        rows.extend(out)
        return out

    def _stop(snapshot: dict[str, object]) -> Union[bool, str]:
        # The bound is discarded, so the #1634 cross-solve is never worth its time.
        return "abandon" if time.perf_counter() - t0 >= budget else False

    data: dict[str, Any] = {
        k: lazy_kwargs.get(k)
        for k in ("c", "A_ub", "b_ub", "A_eq", "b_eq", "bounds", "integrality", "mip_start")
    }
    res = _highs_lazy(
        **data,
        time_limit=budget,
        gap_tolerance=float(cast(float, lazy_kwargs["gap_tolerance"])),
        lazy_callback=_sep,
        terminate_callback=_stop,
        **(highs_kwargs or {}),
    )
    stats.update(
        status=res.status.value,
        wall_s=round(time.perf_counter() - t0, 3),
        rows=len(rows),
        nodes=int(res.node_count or 0),
    )
    return stats, rows, dataclasses.replace(res, bound=None)


def _lp_nlp_bb_claim_bound_enabled() -> bool:
    """``DISCOPT_LP_NLP_BB_CLAIM_BOUND``: the LP/NLP-BB route marks its dual bound
    ``bound_valid`` (``bound_source="bnb_tree"``) whenever the bound is proven, not only
    when the gap is closed (#2432).

    **Why.** ``SolveResult.__post_init__`` sets ``bound_valid`` only for a certified gap,
    so every uncertified route exit carried a proven master bound with
    ``bound_valid=False``, although the route's own trace said
    ``bound_validity="global"``. ``solver._merge_route_and_fallback`` (#2271) installs a
    side's bound only when it is claimed, so when the #1066 guard handed over and the
    fallback won the incumbent, or neither side had one, the master's bound was
    discarded for the fallback's. Measured on ``fo9`` (30 s): route bound 6.672, reported
    bound -1.9e-12.

    **What.** The bound is claimed exactly when the route already calls it global:
    ``master_bound_valid`` (a relaxation with a valid objective model, no convexity
    refutation, no inversion against the incumbent), no unconfirmed early exit (#1634),
    and no heuristic no-good cut (an assignment excluded without a proof). It changes a
    reported bound, never the search. ``solve_oa`` (multi-tree) is not covered: #2271
    records an OA bound above a certified optimum on ``cvxnonsep_nsig30r``, so its
    uncertified bound is not claimable without its own study.

    **Graduated default-ON** on its CLAUDE.md section 5 panel (30 s, OFF/ON
    interleaved): #2432's 27 and the in-repo corpus, 585 checks, 0 problems, 0 of 164
    bounds above a ``.solu`` optimum at 1e-6 relative, no point or certificate changed.
    ON raised the reported bound on ``fo9`` (-1.9e-12 -> 6.672), ``tls7``
    (0.81 -> 1.00) and ``pedigree_ex485`` (-22,863 -> -22,502) at identical node
    counts. ``=0`` restores the unclaimed bound. Read per call. Audit row in
    ``docs/dev/flag-retirement-audit.md``.
    """
    return os.environ.get("DISCOPT_LP_NLP_BB_CLAIM_BOUND", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


def _run_master_point_primal(
    master: "_MasterMILPData",
    lazy_callback: Callable[[np.ndarray], list[tuple[np.ndarray, float]]],
    *,
    has_incumbent: Callable[[], bool],
    deadline: float,
    known_rows: Optional[list[tuple[np.ndarray, float]]] = None,
) -> dict[str, object]:
    """Look for a first incumbent from plain-MILP points of ``master`` (#2432).

    See :func:`_lp_nlp_bb_master_primal_enabled`. Returns counts for the trace;
    ``found`` says whether ``has_incumbent()`` turned true during the phase.
    ``known_rows`` are rows ``lazy_callback`` already returned (master space,
    ``row @ x <= rhs``): the private copy starts with them, so no round proposes a
    point the separator has already cut off.
    """
    from discopt.solvers import SolveStatus
    from discopt.solvers.milp_simplex import solve_milp as _plain_milp

    t0 = time.perf_counter()
    integrality = np.asarray(master.integrality, dtype=bool)
    int_cols = np.flatnonzero(integrality)
    lo = np.array([b[0] for b in master.bounds], dtype=np.float64)
    hi = np.array([b[1] for b in master.bounds], dtype=np.float64)
    # A no-good over the integer columns is one linear row only when all of them
    # are binary; otherwise the phase relies on the separator's rows alone.
    binary_only = bool(int_cols.size) and bool(
        np.all(lo[int_cols] >= 0.0) and np.all(hi[int_cols] <= 1.0)
    )
    n_master = len(master.c)
    a_rows: list[sp.csr_matrix] = []
    if master.A_ub is not None:
        a_rows.append(sp.csr_matrix(master.A_ub))
    b_parts: list[np.ndarray] = []
    if master.b_ub is not None:
        b_parts.append(np.asarray(master.b_ub, dtype=np.float64).ravel())
    known_rows = known_rows or []
    if known_rows:
        a_rows.append(sp.csr_matrix(np.asarray([row for row, _ in known_rows], dtype=np.float64)))
        b_parts.append(np.array([float(rhs) for _, rhs in known_rows]))
    stats: dict[str, object] = {
        "enabled": True,
        "known_rows": len(known_rows),
        "rounds": 0,
        "milp_without_point": 0,
        "milp_failed": 0,
        "separator_calls": 0,
        "separator_rows": 0,
        "nogood_rows": 0,
        "found": False,
        "wall_s": 0.0,
    }
    # #2487: once a node-budgeted round comes back empty, every later round is a
    # first-point round (see ``_MASTER_PRIMAL_ROUND_NODES``).
    first_point = False
    stats["first_point_rounds"] = 0
    for _ in range(_MASTER_PRIMAL_MAX_ROUNDS):
        left = deadline - time.perf_counter()
        if left <= 0.0 or has_incumbent():
            break
        stats["rounds"] = int(cast(int, stats["rounds"])) + 1
        if first_point:
            stats["first_point_rounds"] = int(cast(int, stats["first_point_rounds"])) + 1
        a_ub = sp.vstack(a_rows).tocsr() if a_rows else None
        b_ub = np.concatenate(b_parts) if b_parts else None
        res = _plain_milp(
            c=master.c,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=master.A_eq,
            b_eq=master.b_eq,
            bounds=master.bounds,
            integrality=master.integrality,
            time_limit=left,
            max_nodes=(
                _MASTER_PRIMAL_FIRST_POINT_NODES if first_point else _MASTER_PRIMAL_ROUND_NODES
            ),
            max_improving_sols=1 if first_point else 0,
        )
        if res.x is None:
            if res.status == SolveStatus.INFEASIBLE:
                break
            if res.status not in (SolveStatus.ITERATION_LIMIT, SolveStatus.TIME_LIMIT):
                # A failed solve (ERROR, or any status that is not a budget stop) is
                # not a hard instance: a larger node budget would not fix it. Count it
                # apart, say so, and hand the master back to the tree.
                stats["milp_failed"] = int(cast(int, stats["milp_failed"])) + 1
                stats["milp_failed_status"] = res.status.value
                logger.warning(
                    "LP/NLP BB master-point primal (#2432): plain-MILP round ended %s "
                    "with no point; phase stopped",
                    res.status.value,
                )
                break
            stats["milp_without_point"] = int(cast(int, stats["milp_without_point"])) + 1
            if first_point:
                # A first-point round stops only at a point or at the deadline: it
                # came back empty because the phase's time is spent.
                break
            first_point = True
            continue
        x = np.asarray(res.x, dtype=np.float64).ravel()
        stats["separator_calls"] = int(cast(int, stats["separator_calls"])) + 1
        rows = lazy_callback(x)
        if has_incumbent():
            stats["found"] = True
            break
        for row, rhs in rows or []:
            a_rows.append(sp.csr_matrix(np.asarray(row, dtype=np.float64).reshape(1, n_master)))
            b_parts.append(np.array([float(rhs)]))
        stats["separator_rows"] = int(cast(int, stats["separator_rows"])) + len(rows or [])
        if binary_only:
            # Exclude this assignment from the private copy only: whether its fixed
            # NLP failed for want of a point or for a solver failure, the next round
            # should propose another one. The tree never sees this row.
            ones = np.round(x[int_cols]) > 0.5
            row = np.zeros(n_master, dtype=np.float64)
            row[int_cols] = np.where(ones, 1.0, -1.0)
            a_rows.append(sp.csr_matrix(row.reshape(1, n_master)))
            b_parts.append(np.array([float(np.count_nonzero(ones)) - 1.0]))
            stats["nogood_rows"] = int(cast(int, stats["nogood_rows"])) + 1
        elif not rows:
            break  # nothing would move the next round off this point
    stats["wall_s"] = round(time.perf_counter() - t0, 3)
    logger.info("LP/NLP BB master-point primal (#2432): %s", stats)
    return stats


#: #2895: processed nodes after which the lazy tree hands its master to the plain
#: MILP rounds. The same count as ``_MASTER_PRIMAL_TRIGGER_NODES``: a node count, so
#: when it fires does not depend on machine speed.
_PLAIN_FINISH_TRIGGER_NODES = 1000
#: #2895: the hand-over is not made after this share of the route's budget. A round
#: starts its own tree, so a late one cannot repay the tree it replaces.
_PLAIN_FINISH_TRIGGER_LATEST_SHARE = 0.5
#: #2895: a tree that has closed this share of its root gap, or is within
#: ``_PLAIN_FINISH_TAIL_GAP`` of closing, is left to finish (:func:`_plain_finish_declined`).
_PLAIN_FINISH_CLOSING_SHARE = 0.3
_PLAIN_FINISH_TAIL_GAP = 0.01
#: #2895: share of the caller's gap each round's MILP is solved to. The round's bound
#: is what certifies, so it must leave room for the master-to-NLP difference.
_PLAIN_FINISH_GAP_SHARE = 0.5


#: #2895: node budget of a round while the route has no incumbent, doubled after a
#: round that spends it and adds no row. A round only offers its points when it ends, and without
#: an incumbent it has no cutoff, so an unbounded one can spend the whole solve.
_PLAIN_FINISH_FIRST_POINT_NODES = 1000
#: #2895: rounds in a row that may end at one integer assignment with neither the bound
#: nor the incumbent moving. A row violated by a few 1e-6 there gets a new tangent every
#: round that the MILP's own tolerance swallows; the lazy tree can exclude the assignment.
_PLAIN_FINISH_REPEATS = 3
#: #2895: share of the phase's time held back for the last round's fixed NLPs.
_PLAIN_FINISH_NLP_RESERVE_SHARE = 0.03
#: #2895: tangents per univariate term, evenly spaced over its argument's range, that the
#: first round's master starts with.
_PLAIN_FINISH_GRID = 16
#: #2895: the same for a term only constraint rows use, when the engine adds tangents in its
#: tree. Most rows bind nowhere near a given node; every tangent slows every node LP.
_PLAIN_FINISH_ROW_GRID = 4
#: #2895: the same for an indicator-coupled square (``_PerspectiveEpigraph``).
_PLAIN_FINISH_PERSPECTIVE_GRID = 8
#: #2895: terms whose argument has no finite range in the box get one from two LPs each,
#: when there are at most this many of them.
_PLAIN_FINISH_RANGED_TERMS = 100
#: #2895: MILP incumbents a round keeps for the fixed NLP.
_PLAIN_FINISH_POOL = 8


#: #2895: limits of the root LP loop (:mod:`discopt.solvers.oa_root_lp`).
_ROOT_LP_MAX_ROUNDS = 300
_ROOT_LP_MAX_STALLS = 5
#: Share of the route's remaining budget the loop may spend.
_ROOT_LP_SHARE = 0.15
#: Its ceiling in seconds: a larger limit buys search, not more root rounds (#1153).
_ROOT_LP_CEILING_S = 30.0
#: Relative rise of the LP value below which the loop's rows are dropped.
_ROOT_LP_MIN_GAIN = 1e-3


def _oa_root_lp_rounds_enabled() -> bool:
    """``DISCOPT_OA_ROOT_LP_ROUNDS`` (#2895, default ON, ``=0`` opts out): gradient cuts at
    the root LP's points before the tree. Panel: ``performance-plan.md`` section 234."""
    return os.environ.get("DISCOPT_OA_ROOT_LP_ROUNDS", "1").strip() not in ("", "0")


def _oa_separable_epigraph_enabled() -> bool:
    """``DISCOPT_OA_SEPARABLE_EPIGRAPH`` (#2895, default ON, ``=0`` opts out): one epigraph
    column per term of a separable convex sum (``_relax/separable_epigraph.py``).
    Panel: ``performance-plan.md`` section 234, certified 189 -> 209 of 280."""
    return os.environ.get("DISCOPT_OA_SEPARABLE_EPIGRAPH", "1").strip() not in ("", "0")


def _lp_nlp_bb_plain_finish_enabled() -> bool:
    """``DISCOPT_LP_NLP_BB_PLAIN_FINISH`` (#2895, default ON; ``=0`` opts out).

    The in-house lazy master runs the engine's batched search, because the plain
    (HiGHS-design) search has no lazy hooks. On convex big-M layout masters the batched
    search is far behind: ``m7_ar4_1`` was open after 9,731 lazy nodes at 60 s, and one
    plain solve of the same master closes it in seconds. ON, once the tree has processed
    ``_PLAIN_FINISH_TRIGGER_NODES`` nodes and :func:`_plain_finish_declined` finds that
    branching is what holds it back, the route stops the tree and alternates plain solves
    of the master with its own separator (:func:`_run_plain_finish`), multi-tree OA from
    a warm pool. If a round finds no row to add, the lazy tree resumes.

    Sound: each round's master is a relaxation, so its bound is valid; points are
    accepted only by the route's verified fixed NLP. Panel: ``performance-plan.md``
    section 233. Off under ``deterministic``."""
    return os.environ.get("DISCOPT_LP_NLP_BB_PLAIN_FINISH", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


def _oa_in_tree_terms_enabled() -> bool:
    """``DISCOPT_OA_IN_TREE_TERMS`` (#2895, default ON; ``=0`` opts out).

    A plain round (:func:`_run_plain_finish`) bounds the master's tangents as they were
    when it started; the next one adds what its points violated and searches a new tree.
    ON, the engine gets the terms themselves (``solve_milp(convex_terms=...)``) and adds
    tangents inside the tree, so one tree does the work of all rounds.

    The 164 MINLPLib models it reaches, 30 s, one thread, ON vs OFF: certified 115 vs 109,
    0 false bounds, 24 % less time on the 108 both certify (performance-plan section 243)."""
    return os.environ.get("DISCOPT_OA_IN_TREE_TERMS", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


def _plain_finish_declined(
    *,
    first_bound: float,
    bound: float,
    incumbent: Optional[float],
    nodes: int,
    point_rows: int,
) -> Optional[str]:
    """Why the lazy tree should keep its master, or ``None`` to hand it over (#2895).

    The rounds pay when branching is the bottleneck. Two trees say it is not:

    * one that is closing. A round starts a new tree, so it repeats that progress. At
      1,000 nodes the ``clay``/``flay``/``sssd`` trees had closed 34-75% of the root gap
      and the layout trees the rounds certify at most 13%;
    * one that keeps finding tangents, at least one row per node from integer points
      alone (``p_ball_*``: 1.3 to 4.1; the layout trees: 0.03 to 0.2). A round adds rows
      at its last few incumbents only.

    Sound either way: both searches bound the same master."""
    if point_rows >= nodes:
        return "tangents"
    if incumbent is None or not math.isfinite(incumbent) or not math.isfinite(bound):
        return None
    if _compute_gap(bound, incumbent) <= _PLAIN_FINISH_TAIL_GAP:
        return "tail"
    span = incumbent - first_bound
    if span > 0.0 and bound - first_bound >= _PLAIN_FINISH_CLOSING_SHARE * span:
        return "closing"
    return None


def _run_plain_finish(
    build_master: Callable[[], "_MasterMILPData"],
    separate: Callable[[np.ndarray], bool],
    linearize: Callable[[np.ndarray], bool],
    *,
    incumbent_value: Callable[[], float],
    cutoff: Callable[[], Optional[float]],
    checkin: Callable[[float, int], bool],
    deadline: float,
    gap_tolerance: float,
    relaxable: Optional[Callable[["_MasterMILPData"], np.ndarray]] = None,
    convex_terms: Optional[Callable[["_MasterMILPData"], dict[str, Any]]] = None,
    first_point_nodes: int = _PLAIN_FINISH_FIRST_POINT_NODES,
) -> tuple["MILPResult", dict[str, object]]:
    """Finish the LP/NLP-BB master by plain MILP solves (#2895).

    Each round solves ``build_master()`` (the master with every OA row found so far)
    with the engine's plain search under ``cutoff()``, the incumbent's value in the
    master's objective (or ``None``), and hands the point to ``separate``, which returns
    whether it added a row. The value and not the point: a start point turns the
    engine's presolve, symmetry handling and root restarts off. ``checkin(bound, nodes)`` sees
    the best bound so far after every round and returns True to stop. ``relaxable(master)``
    marks the rows whose rounding-size entries may be relaxed (#2223); without it such an
    entry costs the round its bound. ``convex_terms(master)`` are the univariate terms the
    engine linearizes further inside its tree. A round without an incumbent stops after
    ``first_point_nodes``. Every round's
    master is a relaxation of the same problem, so the largest round bound is valid.
    """
    from discopt.solver import _milp_tree_threads
    from discopt.solvers import MILPResult, SolveStatus
    from discopt.solvers.milp_simplex import solve_milp as _plain_milp
    from discopt.solvers.milp_simplex import terms_unmet

    # The engine's own setting for a pure MILP; the rounds are off under ``deterministic``.
    tree_threads = _milp_tree_threads()
    t0 = time.perf_counter()
    best = -math.inf
    nodes = 0
    stats: dict[str, object] = {"rounds": 0, "exit": "deadline", "round_log": []}
    status = SolveStatus.ITERATION_LIMIT
    node_budget = first_point_nodes
    first_point = False
    # A round that ends on the clock still has points to offer to the fixed NLP.
    nlp_reserve = _PLAIN_FINISH_NLP_RESERVE_SHARE * max(deadline - time.perf_counter(), 0.0)
    last_ints: Optional[np.ndarray] = None
    repeats = 0
    while True:
        left = deadline - time.perf_counter()
        if left <= nlp_reserve:
            break
        master = build_master()
        stats["rounds"] = int(cast(int, stats["rounds"])) + 1
        first_point = first_point and not math.isfinite(incumbent_value())
        seeking_point = not math.isfinite(incumbent_value())
        res = _plain_milp(
            c=master.c,
            A_ub=master.A_ub,
            b_ub=master.b_ub,
            max_nodes=node_budget if seeking_point and not first_point else 1_000_000,
            max_improving_sols=1 if first_point else 0,
            incumbent_pool=_PLAIN_FINISH_POOL,
            A_eq=master.A_eq,
            b_eq=master.b_eq,
            bounds=master.bounds,
            integrality=master.integrality,
            time_limit=max(left - nlp_reserve, 0.0),
            gap_tolerance=_PLAIN_FINISH_GAP_SHARE * gap_tolerance,
            objective_cutoff=(round_cutoff := cutoff()),
            relaxable_ub_rows=None if relaxable is None else relaxable(master),
            tree_threads=tree_threads,
            convex_terms=None if convex_terms is None else convex_terms(master),
        )
        nodes += int(res.node_count or 0)
        cast(list, stats["round_log"]).append(
            (
                res.status.value,
                None if res.bound is None else round(float(res.bound), 6),
                int(res.node_count or 0),
                round(time.perf_counter() - t0, 2),
            )
        )
        if res.status == SolveStatus.INFEASIBLE and round_cutoff is None:
            status = SolveStatus.INFEASIBLE
            stats["exit"] = "infeasible"
            break
        best_before = best
        if res.bound is not None and math.isfinite(res.bound):
            best = max(best, float(res.bound))
        pool = (res.solution_pool or [])[:-1]
        points = [] if res.x is None else [res.x, *reversed(pool)]
        added = False
        # Best first: fixed NLPs until one improves the incumbent, tangents alone for the
        # rest, so the next round's master is tight at every point this one liked.
        value = incumbent_value()
        improved = False
        for point in points:
            x = np.asarray(point, dtype=np.float64).ravel()
            if improved:
                added = linearize(x) or added
            else:
                added = separate(x) or added
                improved = incumbent_value() < value
        if checkin(best, nodes):
            stats["exit"] = "checkin"
            break
        ints = None
        finished = res.status == SolveStatus.OPTIMAL or terms_unmet(res)
        if finished and res.x is not None:
            is_int = np.asarray(master.integrality) > 0
            ints = np.round(np.asarray(res.x, dtype=np.float64).ravel()[is_int])
        stuck = (
            ints is not None
            and last_ints is not None
            and np.array_equal(ints, last_ints)
            and best - best_before <= 1e-9 * max(1.0, abs(best))
            and not improved
        )
        repeats = repeats + 1 if stuck else 0
        last_ints = ints
        if repeats >= _PLAIN_FINISH_REPEATS:
            stats["exit"] = "repeated_assignment"
            break
        if (
            seeking_point
            and res.status == SolveStatus.ITERATION_LIMIT
            and not finished
            and not added
        ):
            # The next round would repeat this one. With no point at all, ask for the
            # first one whatever it takes (#2487); with points the separator could not
            # cut, look further.
            first_point = res.x is None
            node_budget *= 2
        elif not added:
            stats["exit"] = f"no_new_row:{res.status.value}"
            break
    stats["wall_s"] = round(time.perf_counter() - t0, 3)
    stats["nodes"] = nodes
    logger.info("LP/NLP BB plain finish (#2895): %s", stats)
    return (
        MILPResult(
            status=status,
            bound=best if math.isfinite(best) else None,
            node_count=nodes,
            wall_time=time.perf_counter() - t0,
        ),
        stats,
    )


def _oa_master_dual_pricing() -> Optional[str]:
    """``DISCOPT_OA_MASTER_DUAL_PRICING``: the dual simplex pricing of the in-house
    lazy OA master (#2415). ``devex`` (default) pins it to Devex; ``default`` follows
    the engine's process-wide pricing (``DISCOPT_LP_DUAL_DSE``, DSE ``choose`` since
    #2413). Anything else raises. The env var's ``devex`` / ``default`` map to
    ``solve_milp_with_lazy_cuts(dual_pricing="devex")`` / ``dual_pricing=None``; the
    API's third value, ``"dse"``, is not offered here (``default`` is the DSE arm).

    Pricing changes only the pivot path, never a bound's validity. On the master it
    also picks which optimal vertex of a degenerate master LP, and so which integer
    assignment, reaches the fixed-NLP subproblem, and DSE's picks cost more NLPs.
    Measured 2026-12-03 (``test_2302``'s gate-sizing model, both certified at the same
    optimum): engine DSE 53 fixed NLPs, master on Devex 8, Devex everywhere 8; the
    corpus panel is in #2415's PR and ``docs/dev/flag-retirement-audit.md``'s
    ``DISCOPT_LP_DUAL_DSE`` row.

    A documented per-seam choice, not a graduation candidate (CLAUDE.md §5 "out of
    scope": ``=default`` is the opt-out that lets the seam be A/B'd). What would change
    it: a master that picks its vertex independently of the pivot path (for example a
    tie-break toward the incumbent assignment), or a panel showing the engine's
    default pricing at or below Devex's NLP count on the ``lp_nlp_bb`` population.
    """
    raw = os.environ.get("DISCOPT_OA_MASTER_DUAL_PRICING", "devex").strip().lower()
    if raw == "devex":
        return "devex"
    if raw == "default":
        return None
    raise ValueError(f"DISCOPT_OA_MASTER_DUAL_PRICING={raw!r}: expected 'devex' or 'default'")


def _oa_master_relax_cut_noise_enabled() -> bool:
    """``DISCOPT_OA_MASTER_RELAX_CUT_NOISE``: let the in-house lazy master relax
    gradient-noise entries of the OA cut rows past the absolute cap (#2223).

    The #1296 gate withdraws the certificate of a MILP whose matrix holds an entry
    below its line's equilibration floor that can still move its row; #2107 relaxes
    such an entry into the row's slack when the row's total relaxed effect stays
    within an ABSOLUTE ``1e-7``, the incumbent-feasibility budget. OA cut rows carry
    gradient noise: on ``clay0303hfsg`` (304 x 99 master) six entries below 1e-10
    relative sit in cut rows and are refused only by that absolute cap, so the master
    exits ``bound=-inf`` (``MilpTinyEntryDecert=1``, ``MilpNoiseEntriesRelaxed=3``)
    and the route falls back. Zeroing them (an unsound experiment, cross-checked
    against the reference optimum) certified the first master in 225 nodes.

    With the flag on, the master marks the OA cut rows ``relaxable_ub_rows``; their
    cap becomes ``1e-6 * max(|b_i|, 1)`` (``MilpOptions::relaxable_rows``). Any
    relaxation is a superset of the feasible set, so the master bound stays valid;
    what the absolute cap protected is the master's *incumbent*, and every point the
    master accepts is re-validated by ``lazy_callback`` against the constraints the
    rows linearize. Only applied while ``master_bound_valid``. Bound-changing
    (CLAUDE.md §5 regime 2). **Graduated to default ON on the #2223 panels** (commit
    ``0d77640``, 30 s, interleaved): 94-model in-repo route population 90 = 90
    certified, 0 lost, wall 391.6 -> 364.4 s, 1 uncertified bound tighter, 0 looser,
    0 violations over 167 bound checks (``clay0303hfsg@0`` 29.5 s -> 4.2 s); 47 routed
    MINLPLib syn/rsyn masters 30 = 30, wall 637.5 -> 638.1 s, 6 tighter, 1 looser, 0
    violations over 94 checks. Cert-clean and not harmful; it graduates as measurably
    helpful on its class AND as a prerequisite of ``DISCOPT_MILP_LAZY_RESTARTS``,
    whose restarted trees meet the OA rows at the entry gate: restarts alone left
    ``clay0303hfsg@3``'s bound looser, restarts with this flag did not.
    ``=0`` opts out. Read at call time.
    """
    return os.environ.get("DISCOPT_OA_MASTER_RELAX_CUT_NOISE", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


def _oa_cut_row_mask(master, linear_senses, n_oa_rows: int) -> np.ndarray:
    """Boolean mask over ``master.A_ub`` marking the OA cut rows (#2223).

    :func:`_build_master_milp_data` writes the linear ``<=``/``>=`` rows first, in
    sense order, then one row per OA cut, then the perspective / split-row / SOC
    blocks. The only check made against the built matrix is that the linear and
    cut rows fit inside ``master.A_ub``; the layout itself is the contract of
    :func:`_build_master_milp_data` (pinned by ``test_2223_cut_row_noise.py``).
    """
    n_lin = sum(1 for sense in linear_senses if sense in ("<=", ">="))
    m_ub = 0 if master.A_ub is None or master.b_ub is None else int(master.A_ub.shape[0])
    if n_lin + n_oa_rows > m_ub:
        raise ValueError(
            f"OA cut-row mask: {n_lin} linear + {n_oa_rows} cut rows exceed the "
            f"master's {m_ub} A_ub rows"
        )
    mask = np.zeros(m_ub, dtype=bool)
    mask[n_lin : n_lin + n_oa_rows] = True
    return mask


def _oa_node_cut_rounds() -> int:
    """Separation rounds one master node may run (``DISCOPT_OA_NODE_CUT_ROUNDS``).

    Each round is one gradient evaluation plus one warm LP re-solve of that node.
    The rows are global, so what one node does not separate the next one will —
    a small budget is the design, not a compromise.
    """
    return max(1, int(os.environ.get("DISCOPT_OA_NODE_CUT_ROUNDS", "2")))


_OA_NODE_CUT_CAP_DEFAULT = 500
#: #2892: share of the remaining time the root LP loop on a separable epigraph may use.
_SEPARABLE_LP_SHARE = 0.2
#: Fractional-node rows per separately cut object under ``DISCOPT_OA_NODE_CUT_CAP_SCALE``.
_OA_NODE_CUT_ROWS_PER_OBJECT = 8


def _oa_node_cut_cap_scale_enabled() -> bool:
    """``DISCOPT_OA_NODE_CUT_CAP_SCALE``: size the fractional-node row budget by the
    number of objects the master cuts separately (SCIP-parity SP-4).

    The flat cap (:func:`_oa_node_cut_cap`, 500 rows per solve) is a budget for
    *the whole model*, but the ECP hook adds rows *per object*: one tangent per
    nonlinear row (``decomp.oa_cut_mask``) and one per disaggregated epigraph
    column (#1066 separable perspective terms, #2021 split-row coordinates). A
    model with more objects than the cap cannot receive even one fractional tangent
    per object before the budget is gone, and every later node is left on the
    tangents of the first few hundred nodes. With this on, the cap is
    ``max(500, 8 * n_objects)``: unchanged for a model with at most 62 objects,
    so the instances where the flat cap was the right trade (one epigraph column,
    a few dozen rows) are untouched by construction.

    Measured before building (SCIP-parity plan §6, SP-4), on the 64 MINLPLib
    instances SCIP solves at 30 s and discopt does not on the ``lp_nlp_bb`` route:
    raising the cap to 5000 for every model (rounds 20) certified two separable
    facility-location models with 625-1000 perspective terms and weakened the
    bound on models with 1-60 objects (``batchs`` 1900 -> 116 nodes). The
    object-scaled rule can fire on 15 of the 64; in that entry run, at 8 rows per
    object, three of them (squfl020-040, squfl020-050, squfl025-025) certified in
    both ON reps and neither OFF rep. In the graduation panel below squfl020-050
    certified in only 1 of 2 ON reps, so it is not counted as converted.

    Bound-changing (CLAUDE.md §5 regime 2): more valid tangents can only tighten
    the master, but they can slow its nodes. **Default ON (graduated with SP-4).**
    Flag panel, every MINLPLib instance the rule fires on (39, by a census of the
    590 large enough to cross 62 objects), OFF vs ON, 2 reps, 30 s, shuffled,
    every incumbent verified on a fresh parse: 156 checks, 0 problems; solved runs
    27 -> 33, none lost, wall 1876 -> 1817 s; squfl020-040 and squfl025-025
    certify in both ON reps and neither OFF rep. One looser bound: syn40m04m
    (uncertified either way). Protect panel (81 instances: the 62 SCIP does not
    solve plus every v0.15 solve above 20 s): solved runs 157 -> 158, none lost,
    320 checks, 0 problems. ``DISCOPT_OA_NODE_CUT_CAP_SCALE=0`` restores the flat
    cap; an explicit ``DISCOPT_OA_NODE_CUT_CAP`` overrides both. Row in
    ``docs/dev/flag-retirement-audit.md``.
    """
    return os.environ.get("DISCOPT_OA_NODE_CUT_CAP_SCALE", "1").strip() not in ("", "0")


def _oa_node_cut_cap(n_objects: int = 0) -> int:
    """Cap on fractional-node rows per solve (``DISCOPT_OA_NODE_CUT_CAP``).

    A fractional cut only tightens, so it is optional and budgeted: an unbounded
    stream of gradient cuts densifies every node LP and trades the node win back
    for wall time. ``n_objects`` is the number of objects the master cuts
    separately; it only matters under ``DISCOPT_OA_NODE_CUT_CAP_SCALE`` (default ON)
    (:func:`_oa_node_cut_cap_scale_enabled`). An explicit
    ``DISCOPT_OA_NODE_CUT_CAP`` always wins.
    """
    explicit = os.environ.get("DISCOPT_OA_NODE_CUT_CAP")
    if explicit is not None and explicit.strip():
        return max(1, int(explicit))
    if _oa_node_cut_cap_scale_enabled():
        return max(_OA_NODE_CUT_CAP_DEFAULT, _OA_NODE_CUT_ROWS_PER_OBJECT * int(n_objects))
    return _OA_NODE_CUT_CAP_DEFAULT


def _oa_cut_object_count(
    oa_cut_mask: Optional[list[bool]],
    n_nonlinear_rows: int,
    perspective_epigraph: Optional["_PerspectiveEpigraph"],
    perspective_row_epigraph: Optional["_PerspectiveRowEpigraph"],
) -> int:
    """Objects the fractional ECP hook cuts separately: nonlinear rows it may
    linearise plus disaggregated epigraph columns (see
    :func:`_oa_node_cut_cap_scale_enabled`)."""
    if oa_cut_mask is None:
        rows = int(n_nonlinear_rows)
    else:
        rows = sum(1 for eligible in oa_cut_mask if eligible)
    cols = 0
    if perspective_epigraph is not None:
        cols += len(perspective_epigraph.terms)
    if perspective_row_epigraph is not None:
        cols += int(perspective_row_epigraph.n_cols)
    return rows + cols


def _highs_master_lp_cuts_enabled() -> bool:
    """#2013: ``DISCOPT_HIGHS_MASTER_LP_CUTS`` -- give the HiGHS ``lp_nlp_bb`` master
    the fractional ECP rows ``DISCOPT_OA_NODE_CUTS`` gives the in-house one.

    HiGHS exposes no hook at fractional nodes, so the routed convex-MINLP master
    (always HiGHS since #1658) received OA rows only at integer incumbents: on
    smallinvDAXr2b200-220 it built 21,769 nodes without certifying in 30 s, where
    the in-house master with its node hook certified in 1,565 nodes / 9.8 s. Under
    this flag the separator runs at the master's LP RELAXATION before every tree
    (``milp_highs.solve_milp_with_lazy_cuts(node_lp_rounds=...)``), capped by
    ``DISCOPT_OA_NODE_CUT_CAP``. Bound-changing (tighter master LP), so gated per
    CLAUDE.md section 5. Read at call time.

    **Default ON since #2013 (graduated 2026-10-27);** ``=0`` restores the bare
    HiGHS master, which is kept intact. History: the first panel over the 102
    proven MINLPLib instances the router sends to the route
    (``issue2013_route_census.py``; ``issue1913_pseudocost_panel.py --flag
    DISCOPT_HIGHS_MASTER_LP_CUTS``, 30 s, interleaved) lost one certificate,
    cvxnonsep_pcon30: its master's dual bound is flat at -36.15628 in both arms,
    and ON's extra incumbents kept the #1066 guard's gap-progress test satisfied,
    so the guard never handed over. The #1066 guard now also judges BOUND progress
    (``solver._convex_route_bound_stall_enabled``), and the same panel with that
    rule on in both arms passes both section 5 bars: 612 checks, 0 problems,
    certified 94 -> 94 (none lost, pcon30 certifies in both), where both certify
    nodes 463,000 -> 124,032 and wall 494.1 -> 246.1 s, total wall 735.2 ->
    488.5 s. The one row whose final bound moved down, clay0205m (neither arm
    certifies; 1320 -> 990), is the fallback's timing tail: ON finds the optimal
    incumbent 8092.5 where OFF finds none, hands over ~3 s later, and in 3 of 3
    reruns ends at the same 1320 as OFF. performance-plan section 103.2.
    """
    return os.environ.get("DISCOPT_HIGHS_MASTER_LP_CUTS", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


def _highs_master_lp_cut_rounds() -> int:
    """LP-relaxation separation rounds before each HiGHS tree
    (``DISCOPT_HIGHS_MASTER_LP_CUT_ROUNDS``, default 10; a numeric knob read only
    under ``DISCOPT_HIGHS_MASTER_LP_CUTS``)."""
    return max(1, int(os.environ.get("DISCOPT_HIGHS_MASTER_LP_CUT_ROUNDS", "10")))


#: #2021: the HiGHS options ``DISCOPT_HIGHS_MASTER_NO_SUBMIP`` passes to the
#: ``lp_nlp_bb`` master and its #1634 cross-solve.
_HIGHS_MASTER_NO_SUBMIP_OPTIONS: dict[str, object] = {
    "mip_heuristic_run_rins": False,
    "mip_heuristic_run_rens": False,
}


def _highs_master_no_submip() -> bool:
    """#2021: ``DISCOPT_HIGHS_MASTER_NO_SUBMIP`` -- switch off HiGHS's RINS and
    RENS sub-MIPs in the HiGHS ``lp_nlp_bb`` master (and its #1634 cross-solve).

    **Mechanism.** ``milp_highs.solve_milp_with_lazy_cuts`` rebuilds the HiGHS
    tree after every lazy cut, and HiGHS re-runs both sub-MIPs on every rebuilt
    tree; the incumbents they find are integer points the separator then vetoes
    with a cut. Heuristics never move a MIP's dual bound, so this changes the
    search, not what any bound means. Entry experiment (60 s, route on, interleaved,
    performance-plan section 103.7): slay04m-07m 12.36 -> 8.81 s summed
    (-44/-43/-53/-8 %), slay08m 29.4 -> 18.4 s (3/3 reps), every run certified with
    the same optimum.

    **Graduated (default ON, #2021).** Panel over the 102 routed instances at 30 s,
    interleaved, every incumbent verified: 612 checks, 0 problems, certified
    96 -> 97 (cvxnonsep_pcon30 gained, 3/3 reruns), none lost; both-certify wall
    125.5 -> 97.9 s, total wall 306.1 -> 265.9 s. The one looser bound (tls4,
    uncertified, 2.054 -> 1.946 in 3/3) is the #1066 guard's: the faster master
    earns the route 2.7 s more, the fallback gets that much less; with the
    hand-over fixed (``DISCOPT_CONVEX_ROUTE_GUARD=0``) the ON bound is >= OFF.
    ``=0`` restores HiGHS's sub-MIPs.
    """
    return os.environ.get("DISCOPT_HIGHS_MASTER_NO_SUBMIP", "1").strip().lower() not in (
        "0",
        "",
        "false",
        "no",
        "off",
    )


#: #2059: the share of the remaining budget an abandoned HiGHS ``lp_nlp_bb``
#: master's #1634 cross-solve may spend under ``DISCOPT_ROUTE_ABANDON_CROSS_CHECK``.
#: 0.10 is the issue's kill criterion, not a tuned value: the cross-solve had to
#: confirm the route's bound inside 10% of what is left, or the idea was dead.
_ABANDON_CROSS_CHECK_FRACTION = 0.10


def _lp_nlp_bb_independent_confirm_enabled() -> bool:
    """#2069: ``DISCOPT_LP_NLP_BB_INDEPENDENT_CONFIRM`` -- hold a certifying HiGHS
    ``lp_nlp_bb`` master verdict against the in-house MILP engine.

    **Defect.** HiGHS can return a false ``Optimal`` on an OA master: on the
    ``constrained_layout_clay0203`` big-M master (30 columns, 18 integer, 525 rows)
    HiGHS 1.10-1.15 report 41907-56725 with presolve on or off and under two random
    seeds, against SCIP's proven 41420.27. The #1634 presolve-free cross-solve is
    HiGHS again, so ``min`` of the two is still false, and the driver's only other
    guard is the bound/incumbent inversion check: a false bound within the gap
    tolerance of a suboptimal incumbent would certify it.

    **Default ON** (a soundness guard, not a graduation candidate). ``=0`` is the
    opt-out for an A/B of its cost (CLAUDE.md section 5, "opt-out for a shipped
    default"); it restores the HiGHS-only certificate, which #2069 shows is not a
    proof. The in-house engine cannot bound every master HiGHS can (the #1060
    ``rsyn0840m`` master stays open after 60 s), so the guard costs a certificate
    wherever the engine cannot reach the claim in the remaining budget; the route
    then reports ``feasible`` and the solve falls back as on any uncertified exit.
    """
    from discopt.solver_tuning import _env_flag

    return _env_flag("DISCOPT_LP_NLP_BB_INDEPENDENT_CONFIRM", default=True)


def _route_abandon_cross_check_fraction() -> float:
    """#2059: ``DISCOPT_ROUTE_ABANDON_CROSS_CHECK`` -- let an abandoned HiGHS
    ``lp_nlp_bb`` master confirm its bound before the #1066 hand-over.

    **Defect.** When the #1066 guard hands the route over (``"abandon"``), the
    master's #1634 presolve-free cross-solve is given no time, so its bound is
    withdrawn -- correctly, since the primary tree runs with presolve on -- and the
    solve publishes only the fallback's bound. No budget was ever reserved to
    confirm it. On portfol_classical050_1 at 120 s that discards a route bound of
    -0.096817 for the fallback's continuous -0.097767 (opt -0.094760).

    **Entry experiment** (performance-plan section 103.13): a shadow cross-solve
    on the abandoned final master, outside the solve, confirmed the claim in
    3.0 s (71 nodes, ``DISCOPT_PERSPECTIVE_ROW_DISAGG`` tree) and solved it to
    optimality in 2.5 s (420 nodes, main), against ~57 s left at hand-over: inside
    the 10% kill criterion. With this on the cross-solve gets
    :data:`_ABANDON_CROSS_CHECK_FRACTION` of the remaining budget and stops at the
    claim; an unconfirmed bound is still lowered or withdrawn, so soundness rests
    on exactly the rule it rested on before.

    End to end at 120 s (default solve, one run per arm, incumbents verified): the
    reported bound moves -0.097774 -> -0.097357 on main and -0.097774 -> -0.096817
    with ``DISCOPT_PERSPECTIVE_ROW_DISAGG``; wall unchanged (~120 s). It does not
    certify the instance: the route's master bound is the limit there.

    **Graduated (default ON, #2059).** Bound-changing (a bound that was withdrawn
    is now published) and it moves the fallback's budget, so CLAUDE.md section 5
    regime 2. Panel over the 102 routed instances (``issue1913_pseudocost_panel.py
    --flag DISCOPT_ROUTE_ABANDON_CROSS_CHECK``, 30 s, 2 workers, interleaved, every
    incumbent verified): 612 checks, 0 problems, no certificate lost, total wall
    460.4 -> 444.9 s. Tighter bounds where the guard handed over: clay0205m
    1320.0 -> 4059.6, clay0305m 1072.5 -> 3996.3, tls4 1.86 -> 2.6 (3/3 reruns,
    2.6-2.8 vs 1.85-1.89), portfol_classical050_1 -0.097774 -> -0.097376; every
    other bound identical. The panel's one certificate gained (slay07m) did not
    reproduce: 3/3 reruns certify in both arms. ``=0`` restores the withdraw-only
    hand-over. Returns the fraction, ``0.0`` when off.
    """
    from discopt.solver_tuning import _env_flag

    if not _env_flag("DISCOPT_ROUTE_ABANDON_CROSS_CHECK", default=True):
        return 0.0
    return _ABANDON_CROSS_CHECK_FRACTION


#: #2059: an integer master point is accepted only when the fixed NLP at its
#: assignment is within this share of ``gap_tolerance`` of the master's value
#: there; the HiGHS master then stops at the remaining share, so the two add up to
#: ``gap_tolerance`` (see ``_within_soc_outer``). 0.7 because the outer
#: approximation's own error on portfol_classical050_1 is 5.0e-5 relative (one
#: HiGHS solve of the approximated MILP), which a 0.5 share would sit exactly on.
_SOC_OUTER_ACCEPT_GAP_SHARE = 0.7


def _oa_support_cuts_enabled() -> bool:
    """#2013 (p_ball): ``DISCOPT_OA_SUPPORT_CUTS`` -- seed the ``lp_nlp_bb`` master
    with supporting hyperplanes of every convex row at the extremes of each of its
    nonlinear variables, not only at the relaxation point.

    **Mechanism measured.** p_ball assigns points to unit balls through big-M rows
    ``||x_p - c_b||^2 + M y_pb <= M + 1``. Linearised at the NLP relaxation point
    alone, the master knows nothing about where ``x_p`` must be once ``y_pb = 1``:
    every integer master point puts all points on top of each other at objective
    0, the tree is killed at that first incumbent, and the master's bound never
    leaves 0 (p_ball_10b_5p_4d_m, 30 s: 11 restarts, every tree's dual bound 0.0;
    SCIP certifies the same model in 1,551 nodes because its propagation and its
    LP-point cuts both bound ``x_p`` from ``y_pb = 1``). With the extremal
    tangents -- for a ball at ``y = 1`` these are its four axis-aligned supporting
    planes, so the master's own propagation of a fixed ``y`` gives the ball's box
    -- the same trees end at 55.9 -> 62.5 (incumbent 71.37), and
    p_ball_10b_5p_2d_m certifies in 12.4 s where it was uncertified at 30 s.

    **Soundness.** Every row is the tangent of a certified-convex function at a
    finite point, generated by the same :func:`_add_oa_cuts` as the ordinary OA
    rows (``decomp.oa_cut_mask`` gates which rows may be linearised); a tangent
    underestimates a convex function everywhere, so the row cuts off no feasible
    point and the master stays a relaxation. Which points are chosen only decides
    how *tight* the rows are: see :func:`_support_points_for_rows`.

    That argument is only as good as the convexity certificate. Under a false one
    (the #1673 B4 model with the pre-fix Gershgorin gate) the tangents of the
    concave ``-x2**2`` drove the master to ``optimal`` 9620.58 against an optimum
    of 21.555 -- where the ordinary OA rows alone had left the run uncertified. So
    the probe checks every tangent against the row's own sampled values, and a
    tangent above one of them withdraws the master's bound and infeasibility proof
    (``oa/convexity_refuted``, #2021).

    Bound-changing (a tighter master), so gated per CLAUDE.md section 5. Read at
    call time.

    **Graduated (2026-10-28, #2021): default ON; ``=0`` opts out.** It was first kept
    as an opt-in because its panels' gain was confined to p_ball_10b_5p_2d_m. With
    the #2021 sub-MIP switch (``DISCOPT_HIGHS_MASTER_NO_SUBMIP``) and paired with
    ``DISCOPT_CONVEX_ROUTE_FALLBACK_RESERVE``, the 60 s panel over the 102 routed
    MINLPLib instances (612 checks, 0 problems) certified 99 -> 100
    (p_ball_10b_5p_4d_m gained, none lost), total wall 377.6 -> 313.0 s. The gain is
    all three p_ball instances (10b_2d 7.3 -> 3.2 s, 20b_2d 40.6 -> 13.9 s, 4d
    uncertified -> 29.2 s); the other 30 instances it fires on are neutral
    (56.1 -> 53.3 s). performance-plan section 103.8.
    """
    return os.environ.get("DISCOPT_OA_SUPPORT_CUTS", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _oa_support_integer_slice_enabled() -> bool:
    """#2387: ``DISCOPT_OA_SUPPORT_INTEGER_SLICE`` -- skip the support-point probe on
    a row whose *nonlinear* part holds an integer column (a perspective row) unless
    an integer column also enters it linearly.

    **Mechanism.** The support rows earn their place through the master's
    propagation of a fixed integer column (:func:`_oa_support_cuts_enabled`): on a
    big-M row ``g(x) + M y <= M + 1`` the probe's slice is ``y = 1`` and its tangents
    bound ``x`` there. Every probed p_ball row has that shape (one integer column,
    linear; 50/50 rows on 10b_5p_4d_m, 100/100 on 20b_5p_2d_m). A row with no
    integer linear column has no such slice: its tangents sit at the extremes of
    the box, which bounds those columns already, and they buy nothing to propagate.
    On the perspective models (squfl*persp) all 1,200 rows of squfl015-080persp
    hold their binary *inside* the nonlinear part, and the probe cost 2.6 s and
    3,600 master rows there (13.0 s solve vs 7.8 s with ``DISCOPT_OA_SUPPORT_CUTS=0``);
    on squfl030-100persp, 7,422 rows from a 12 s probe cost the route its
    certificate (certified in 21.5 s without them).

    **Rows with no integer column are still probed.** A first version of this rule
    skipped every row without an integer linear column; the panel showed that
    wrong on m6, whose 12 OA rows are continuous hyperbolas ``14/x0 <= x6``: their
    tangents give the master an outer approximation it has no other row for, and
    skipping them took m6 from 2232 to 6090 nodes (deterministic, 3 repeats). The
    support rows therefore help through two mechanisms -- the fixed-integer slice,
    and an up-front outer approximation of a continuous curve -- and only the
    perspective row, binary inside the curve, has neither.

    **Soundness.** Only which rows are probed changes; every row that is added is
    the same certified-convex tangent as before, so fewer rows can only weaken the
    master, never cut a feasible point.

    **Graduated default-ON 2026-11-29** (CLAUDE.md section 5, measurably helpful).
    Panel: 112 instances (the 102 the OA route takes in the in-repo corpus plus 10
    squfl*persp), 60 s, flag ON vs OFF interleaved, every incumbent re-verified on a
    fresh model; the rule fires on 18. Bar 1: 672 executed checks, 0 problems; no
    certificate lost. Bar 2: certified gained squfl030-100persp and
    squfl040-080persp; nodes over the both-certified instances 92,068 -> 91,690;
    total wall 558.9 -> 494.7 s; p_ball unchanged (the rule never fires there).
    ``=0`` restores probing every row.

    **Correction (same day, PR #2391 CI).** The rule as first written skipped a
    row *before* sampling it, so a skipped row also missed step 5's refutation,
    the route's guard against a false convexity certificate (#2021). On the
    #1673 B4 model under a forced false certificate, that turned the default
    route's answer into a false ``infeasible``. The panel above did not catch
    this: no in-repo certificate is false. A skipped row is now still sampled
    for the refutation and only its support rows are dropped. The panel's wall
    figures included the saved probe time and are therefore retracted. Re-measured
    at 60 s on this commit (skip-and-refute vs the first version):
    squfl015-080persp 11.0 vs 8.6 s; squfl030-100persp 33.9 vs 23.9 s, still
    certified; squfl040-080persp *uncertified* at 60 s vs certified in 30.1 s,
    because the probe now takes 10 s of its budget. Against ``=0`` on this
    commit, the rule still helps through fewer master rows: squfl015-080persp
    11.0 vs 13.1 s, 14 vs 18 nodes; squfl010-040persp 1.31 vs 1.47 s.

    **Exemption.** The refutation guards against a false *certificate*. A row that
    is ``sqrt(sum w_i a_i**2 + c0) - t <= r`` with affine ``a_i`` and ``t`` is convex
    by its syntax, with no certificate involved (:func:`_is_norm_of_affine_row`).
    Such a skipped row is therefore not sampled (``oa/support_refutation_exempt``).
    Both #2387 cone rewrites emit that form: 458 of 458 rewritten rows on
    sssd08-04persp, ndcc12persp and squfl010-040persp are recognised. Their 46
    ``reduced`` rows are not in that form and are still sampled. At 60 s with the
    exemption: squfl015-080persp 8.7 s; squfl030-100persp certified, 24.1 s;
    squfl040-080persp certified, 30.1 s. Nodes and objectives match the first
    version, and the #1673 B4 refutation still fires.
    """
    return os.environ.get("DISCOPT_OA_SUPPORT_INTEGER_SLICE", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


#: The most nonlinear variables a row may have for ``_support_points_for_rows`` to
#: probe it: the probe costs two bisections per variable, so a dense row would
#: buy little per evaluation. A numeric knob, not a gate.
_OA_SUPPORT_MAX_NONLINEAR_VARS = 16


#: Evaluations (constraint values or Jacobians) the support-point probe may spend
#: (#912: a deterministic work count, not a wall budget, so the master's rows do
#: not depend on machine speed). Measured use: 6,417 / 12,652 / 13,845 on
#: p_ball_10b_5p_2d_m / 10b_5p_4d_m / 20b_5p_2d_m (0.08-0.24 s), so this is ~3.6x
#: the largest. A numeric knob, not a gate.
_OA_SUPPORT_MAX_EVALUATIONS = 50_000

#: The :class:`~discopt._work_budget.WorkBudget` kind the probe charges.
_SUPPORT_EVAL = "support_point_evaluation"


@dataclass
class _SupportPointReport:
    """What :func:`_support_points_for_rows` did, for the trace (CLAUDE.md section 6)."""

    rows_probed: int = 0
    rows_skipped_dense: int = 0
    #: Rows left unprobed because no integer column enters them linearly
    #: (:func:`_oa_support_integer_slice_enabled`, #2387).
    rows_skipped_no_integer_slice: int = 0
    #: Of those, rows not sampled for the refutation either, because
    #: :func:`_is_norm_of_affine_row` proves them convex from their syntax.
    rows_refutation_exempt: int = 0
    #: Rows whose tightest slice (linear columns at their binding bounds) has no
    #: feasible point: the one tangent at the slice minimiser is an implied bound
    #: on those linear columns.
    rows_infeasible_slice: int = 0
    boundary_points: int = 0
    #: Rows whose own sampled values a tangent of theirs overestimates: proof that
    #: the row is NOT convex on the box, so its convexity certificate is false
    #: (:func:`_tangent_refutes_convexity`). Their support points are dropped.
    rows_refuted: list[int] = dataclasses.field(default_factory=list)
    budget_exhausted: bool = False
    evaluations: int = 0
    wall_s: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return dict(dataclasses.asdict(self))


#: Relative slack before a tangent's overestimate of a sampled value counts as a
#: refutation of convexity. Roundoff on a genuinely convex row is ~1e-12 relative;
#: a refutation costs the route its certificate, never soundness, so the margin
#: errs wide. A numeric knob, not a gate.
_SUPPORT_REFUTE_RTOL = 1e-6


def _tangent_refutes_convexity(
    g_p: float, grad_p: np.ndarray, p: np.ndarray, qs: np.ndarray, g_qs: np.ndarray
) -> bool:
    """Whether the tangent of ``g`` at ``p`` overestimates ``g`` at any sampled ``q``.

    A convex ``g`` satisfies ``g(q) >= g(p) + grad(p) . (q - p)`` for every ``q``, so
    one sample above that line by more than roundoff proves ``g`` nonconvex -- and
    every OA row of it suspect, not only this tangent (#2021, the #1673 B4 model).
    """
    if qs.size == 0 or not (np.isfinite(g_p) and np.all(np.isfinite(grad_p))):
        return False
    lin = (qs - p) @ grad_p
    excess = (g_p + lin) - g_qs
    scale = np.maximum.reduce([np.ones_like(g_qs), np.abs(g_qs), np.abs(lin)])
    scale = np.maximum(scale, abs(g_p))
    return bool(np.any(excess > _SUPPORT_REFUTE_RTOL * scale))


def _is_norm_of_affine_row(c) -> bool:
    """Whether ``c`` is, *syntactically*, ``sqrt(sum_i w_i a_i(x)**2 + c0) - t(x) <= r``
    with every ``w_i > 0``, ``c0 >= 0`` and ``a_i``, ``t`` of polynomial degree <= 1.

    Such a row is ``||(sqrt(w_i) a_i, sqrt(c0))||_2 <= t + r``: a Euclidean norm of an
    affine map minus an affine form, convex by construction. This decides it from the
    expression alone, with no curvature certificate: the polynomial degree
    (:func:`discopt.modeling.core._expression_degree`), structural equality of a
    product's factors, and the signs of literal constants. That is what lets the
    support probe exempt such a row from its false-certificate refutation (#2021):
    the refutation guards against a wrong *certificate*, and this verdict does not
    use one. It is the form both #2387 cone rewrites emit
    (``soc_rewrite._norm_form_row``, ``quadratic_cone``). Anything else, including
    an equivalent row written differently, returns ``False`` and stays checked.
    """
    from discopt._relax.convexity.patterns import _expr_struct_eq
    from discopt.modeling.core import (
        BinaryOp,
        Constant,
        FunctionCall,
        _expression_degree,
    )

    def scalar(e) -> bool:
        return getattr(e, "shape", ()) in ((), (1,))

    def literal(e) -> Optional[float]:
        if isinstance(e, Constant):
            v = np.asarray(e.value)
            if v.size == 1:
                f = float(v.reshape(-1)[0])
                return f if math.isfinite(f) else None
        return None

    def affine(e) -> bool:
        return scalar(e) and _expression_degree(e) <= 1

    def weighted_square(e) -> bool:
        w = 1.0
        while isinstance(e, BinaryOp) and e.op == "*":
            k = literal(e.left)
            if k is None:
                break
            w *= k
            e = e.right
        if not (w > 0.0 and math.isfinite(w)) or not isinstance(e, BinaryOp):
            return False
        if e.op == "**":
            p = literal(e.right)
            return p == 2.0 and affine(e.left)
        if e.op == "*":
            return _expr_struct_eq(e.left, e.right) and affine(e.left)
        return False

    if getattr(c, "sense", None) != "<=" or not scalar(c.body):
        return False
    body = c.body
    # ``lhs <= rhs`` is stored as ``lhs - rhs``: peel literal constants off the
    # right (a constant shifts ``r`` and keeps the row's curvature).
    while isinstance(body, BinaryOp) and body.op in ("+", "-") and literal(body.right) is not None:
        body = body.left
    if not (isinstance(body, BinaryOp) and body.op == "-"):
        return False
    root, t = body.left, body.right
    if not (isinstance(root, FunctionCall) and root.func_name == "sqrt" and len(root.args) == 1):
        return False
    if not affine(t):
        return False
    stack = [root.args[0]]
    n_squares = 0
    while stack:
        e = stack.pop()
        if isinstance(e, BinaryOp) and e.op == "+":
            stack.extend((e.left, e.right))
            continue
        v = literal(e)
        if v is not None:
            if v < 0.0:
                return False
            continue
        if not weighted_square(e):
            return False
        n_squares += 1
    return n_squares > 0


def _norm_of_affine_row_mask(evaluator, n_rows: int) -> Optional[np.ndarray]:
    """Per evaluator row, :func:`_is_norm_of_affine_row` of its source constraint.

    Read through the evaluator's own row map (#1297: a vector constraint is several
    rows); only a one-row constraint can be marked. ``None`` when the evaluator has
    no row map or its rows do not add up to ``n_rows``: then no row is exempt.
    A row-equilibrating wrapper scales rows by positive factors, which keeps a
    convex row convex, so its forwarded map is still the right one.
    """
    row_map = getattr(evaluator, "constraint_row_map", None)
    if row_map is None:
        return None
    entries = row_map()
    if not entries or entries[-1][1] != n_rows:
        return None
    mask = np.zeros(n_rows, dtype=bool)
    for start, stop, con in entries:
        if stop - start == 1 and _is_norm_of_affine_row(con):
            mask[start] = True
    return mask


def _support_points_for_rows(
    evaluator,
    lb: np.ndarray,
    ub: np.ndarray,
    constraint_senses: list[str],
    cut_mask: Optional[list[bool]],
    x_base: np.ndarray,
    *,
    work: WorkBudget,
    max_nonlinear_vars: int = _OA_SUPPORT_MAX_NONLINEAR_VARS,
    report: Optional[_SupportPointReport] = None,
    integer_slice_mask: Optional[np.ndarray] = None,
    structurally_convex_rows: Optional[np.ndarray] = None,
) -> list[tuple[int, np.ndarray]]:
    """Boundary points of each eligible ``<=`` row at the extremes of its nonlinear
    variables, for :func:`_add_oa_cuts` to take tangents at.

    For a row ``g(x) <= 0`` that :data:`cut_mask` allows:

    1. Its columns are split by two Jacobian evaluations at random box points:
       entries that differ are *nonlinear* columns ``S``; constant nonzero entries
       are *linear* columns ``L`` (with that constant coefficient).
    2. The linear columns are set to the bound that makes the row tightest
       (positive coefficient -> upper, negative -> lower; an infinite bound stays at
       ``x_base``). For a big-M row ``g(x) + M y <= M + 1`` this is the ``y = 1``
       slice, the one the master needs when it fixes ``y``.
    3. ``g`` is minimised over the box of ``S`` (L-BFGS-B on the evaluator's own
       value and Jacobian) to a centre ``c``. If ``g(c) > 0`` the slice is empty and
       ``c`` itself is returned: its tangent is an implied bound on ``L``.
    4. Otherwise, for each ``j`` in ``S`` and each direction, the boundary point
       where ``g`` crosses 0 along ``c +/- t e_j`` is found by bisection (the box
       edge if ``g`` never crosses). The tangent at such a point supports the slice
       in that coordinate direction; together the ``2 |S|`` tangents bound the slice
       in every coordinate, which is what the master's propagation can use.

    5. Every tangent is checked against all the values of ``g`` the row's probe
       evaluated (:func:`_tangent_refutes_convexity`). A tangent above one of them
       proves the row nonconvex: the row's points are dropped and its index is
       recorded in ``report.rows_refuted``, for the caller to withdraw any claim
       that rests on the row's convexity certificate.

    Any finite point gives a valid tangent of a convex row, so none of the choices
    above affects soundness, only strength; a point where ``g`` is not finite is
    left to :func:`_add_oa_cuts`, which refuses a non-finite linearisation (#1491).
    Rows with more than ``max_nonlinear_vars`` nonlinear columns are skipped, and
    the whole probe stops once ``work`` is exhausted: its evaluation count
    (deterministic, #912) or the caller's deadline as a backstop.

    With ``integer_slice_mask`` (a boolean per column), a row whose nonlinear
    columns include a marked one is probed only when one of its *linear* columns is
    marked and has a finite bound on its tightening side: the step 2 slice is then
    the fixed-integer slice the master propagates. Rows with no marked nonlinear
    column are probed as before (:func:`_oa_support_integer_slice_enabled`). Rows
    skipped this way are counted in ``report.rows_skipped_no_integer_slice`` and
    add no points, but are still sampled for step 5: the refutation is the route's
    guard against a false certificate, so the skip saves master rows, not the check.
    The one exception is a skipped row marked in ``structurally_convex_rows``
    (:func:`_is_norm_of_affine_row`: convex by its syntax, with no certificate for
    the refutation to catch). It is not sampled at all and is counted in
    ``report.rows_refutation_exempt``.
    """
    from scipy.optimize import minimize

    from discopt._relax.cutting_planes import jacobian_row_reader

    t0 = time.perf_counter()
    rep = report if report is not None else _SupportPointReport()
    n = int(evaluator.n_variables)
    m = int(evaluator.n_constraints)
    out: list[tuple[int, np.ndarray]] = []
    if m == 0:
        rep.wall_s = time.perf_counter() - t0
        return out
    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)
    rng = np.random.default_rng(0)
    lo_box = np.where(np.isfinite(lb), lb, np.minimum(ub, 0.0) - 1.0)
    hi_box = np.where(np.isfinite(ub), ub, np.maximum(lb, 0.0) + 1.0)
    p1 = lo_box + rng.random(n) * (hi_box - lo_box)
    p2 = lo_box + rng.random(n) * (hi_box - lo_box)
    # Rows of the two Jacobians are read one at a time (#2387): the dense m x n
    # pair was 2 x 312 MB on squfl030-100persp. Each row equals the dense row.
    jac1_row = jacobian_row_reader(evaluator, p1)
    jac2_row = jacobian_row_reader(evaluator, p2)
    work.charge(_SUPPORT_EVAL, 2)
    x_base = np.asarray(x_base, dtype=np.float64)

    def value_at(z: np.ndarray, k: int) -> float:
        work.charge(_SUPPORT_EVAL)
        return float(evaluator.evaluate_constraints(z)[k])

    def refuted(k: int, cols: np.ndarray, points: list[np.ndarray]) -> bool:
        if not samples:
            return False
        qs = np.array([q for q, _ in samples])
        g_qs = np.array([v for _, v in samples])
        for zz in points:
            work.charge(_SUPPORT_EVAL, 2)
            g_p = float(evaluator.evaluate_constraints(zz)[k])
            grad_p = jacobian_row_reader(evaluator, zz)(k)[cols]
            if _tangent_refutes_convexity(g_p, grad_p, zz[cols], qs, g_qs):
                return True
        return False

    for k in range(m):
        if work.exhausted():
            rep.budget_exhausted = True
            break
        if cut_mask is not None and not cut_mask[k]:
            continue
        if constraint_senses[k] != "<=":
            continue
        jac1_k = np.asarray(jac1_row(k), dtype=np.float64)
        nonlinear_k = ~np.isclose(jac1_k, jac2_row(k), rtol=1e-9, atol=1e-12)
        cols = np.flatnonzero(nonlinear_k)
        if cols.size == 0:
            continue
        if cols.size > max_nonlinear_vars:
            rep.rows_skipped_dense += 1
            continue
        # A row whose nonlinear part holds no integer column (m6's ``14/x0 <= x6``)
        # is always probed: its tangents outer-approximate a continuous curve the
        # master has no other row for (m6: 2232 -> 6090 nodes when skipped).
        # A row the slice rule skips adds no support rows, but it is still probed
        # for step 5: the refutation is the route's guard against a false
        # convexity certificate (#2021), and skipping it let the #1673 B4 model's
        # false certificate turn into a false ``infeasible`` (PR #2391 CI).
        refute_only = False
        if integer_slice_mask is not None and bool(np.any(integer_slice_mask[cols])):
            linear_cols = np.flatnonzero((~nonlinear_k) & (jac1_k != 0.0))
            slice_cols = [
                j
                for j in linear_cols
                if integer_slice_mask[j] and np.isfinite(ub[j] if jac1_k[j] > 0.0 else lb[j])
            ]
            if not slice_cols:
                rep.rows_skipped_no_integer_slice += 1
                if structurally_convex_rows is not None and bool(structurally_convex_rows[k]):
                    rep.rows_refutation_exempt += 1
                    continue
                refute_only = True
        if not refute_only:
            rep.rows_probed += 1
        #: Every finite value of row ``k`` the probe evaluates, in its ``cols``
        #: subspace -- the evidence step 5 checks the tangents against.
        samples: list[tuple[np.ndarray, float]] = []
        z = x_base.copy()
        for j in np.flatnonzero((~nonlinear_k) & (jac1_k != 0.0)):
            if jac1_k[j] > 0.0 and np.isfinite(ub[j]):
                z[j] = ub[j]
            elif jac1_k[j] < 0.0 and np.isfinite(lb[j]):
                z[j] = lb[j]
        lo = lo_box[cols]
        hi = hi_box[cols]

        def g_of(xs: np.ndarray, *, _z=z, _k=k, _cols=cols) -> float:
            zz = _z.copy()
            zz[_cols] = xs
            v = value_at(zz, _k)
            if np.isfinite(v):
                samples.append((np.array(xs, dtype=np.float64), v))
            return v if np.isfinite(v) else 1e30

        def grad_of(xs: np.ndarray, *, _z=z, _k=k, _cols=cols) -> np.ndarray:
            zz = _z.copy()
            zz[_cols] = xs
            work.charge(_SUPPORT_EVAL)
            gr = jacobian_row_reader(evaluator, zz)(_k)[_cols]
            return np.where(np.isfinite(gr), gr, 0.0)

        x0 = np.clip(z[cols], lo, hi)
        res = minimize(
            g_of,
            x0,
            jac=grad_of,
            bounds=list(zip(lo.tolist(), hi.tolist(), strict=True)),
            method="L-BFGS-B",
            options={"maxiter": 200},
        )
        centre = np.clip(np.asarray(res.x, dtype=np.float64), lo, hi)
        g_centre = g_of(centre)
        if g_centre > 0.0:
            zz = z.copy()
            zz[cols] = centre
            if refuted(k, cols, [zz]):
                rep.rows_refuted.append(k)
                continue
            if not refute_only:
                rep.rows_infeasible_slice += 1
                out.append((k, zz))
            continue
        row_points: list[np.ndarray] = []
        for i in range(cols.size):
            for sign in (1.0, -1.0):
                t_max = (hi[i] - centre[i]) if sign > 0 else (centre[i] - lo[i])
                if t_max <= 1e-12:
                    continue
                step = np.zeros_like(centre)
                step[i] = sign
                if g_of(centre + t_max * step) <= 0.0:
                    t = t_max
                else:
                    a, b = 0.0, t_max
                    for _ in range(60):
                        t = 0.5 * (a + b)
                        if g_of(centre + t * step) <= 0.0:
                            a = t
                        else:
                            b = t
                        if b - a <= 1e-10 * (1.0 + t_max):
                            break
                    t = a
                zz = z.copy()
                zz[cols] = centre + t * step
                row_points.append(zz)
        if refuted(k, cols, row_points):
            rep.rows_refuted.append(k)
            continue
        if refute_only:
            continue
        out.extend((k, zz) for zz in row_points)
        rep.boundary_points += len(row_points)
    rep.evaluations = int(work.used.get(_SUPPORT_EVAL, 0))
    rep.wall_s = time.perf_counter() - t0
    return out


def _empty_box_verdict(
    decomp: _DecomposedProblem, t_start: float, trace: Optional[dict[str, object]] = None
) -> Optional[SolveResult]:
    """The ``infeasible`` result of a model whose decomposition left a column no value,
    or ``None`` when every column has one.

    :func:`_round_single_integer_rows` writes ``lb > ub`` when a linear row over one free
    integer column contradicts that column's box. That is a proof, but only the master
    reads it as one: the support-point probe, the start builders and the NLP relaxation
    all assume ``lb <= ub``, and SciPy raised "An upper bound is less than the
    corresponding lower bound", which sent the route to the default path. So it is
    decided here, before any of them runs. The margin keeps a crossing that is only
    rounding on a continuous column out of the verdict.
    """
    margin = 1e-6 * np.maximum(1.0, np.minimum(np.abs(decomp.lb), np.abs(decomp.ub)))
    if not bool(np.any(decomp.lb - decomp.ub > margin)):
        return None
    return SolveResult(
        status="infeasible",
        gap_certified=True,
        objective=None,
        bound=None,
        gap=None,
        x=None,
        wall_time=time.perf_counter() - t_start,
        mip_count=0,
        mip_nlp_trace=trace,
    )


def _expired_result(exc: _setup_clock.SetupExpired, t_start: float) -> SolveResult:
    """The time was over before the method had a point or a bound to lose."""
    logger.info("MIP-NLP: time_limit spent in %s", exc.phase)
    return SolveResult(
        status="time_limit",
        objective=None,
        bound=None,
        gap=None,
        x=None,
        wall_time=time.perf_counter() - t_start,
        gap_certified=False,
    )


def _set_up(
    model: Model, t_start: float, time_limit: float
) -> Union[_DecomposedProblem, SolveResult]:
    """:func:`_decompose_model`, or the result that ends the solve instead of it.

    It ends with :func:`_empty_box_verdict`, or with the time limit: on a dense quadratic
    objective of 2,500 columns the set-up alone took 1.5 s after a limit of 1.
    """
    try:
        with _setup_clock.setup_clock(t_start + float(time_limit)):
            decomp = _decompose_model(model)
    except _setup_clock.SetupExpired as exc:
        return _expired_result(exc, t_start)
    return _empty_box_verdict(decomp, t_start) or decomp


def _resolve_lp_nlp_bb_backend(milp_solver: str, *, shot_profile: bool) -> str:
    """Pick the single-tree MILP backend for LP/NLP branch-and-bound.

    Returns ``"gurobi"``, ``"simplex"`` or ``"highs"``. Until #1060 this raised for
    anything but Gurobi, because the single tree needs a *persistent
    lazy-constraint callback* and only Gurobi's had one. The in-house Rust MILP
    driver now has one too (``solve_milp_lazy_csc_py``), so ``"auto"`` and
    ``"simplex"`` resolve to it and the method no longer requires a commercial
    license.

    ``"highs"`` resolves to the HiGHS separate-and-restart master
    (:func:`discopt.solvers.milp_highs.solve_milp_with_lazy_cuts`). HiGHS cannot
    inject a row from inside its tree -- 1.12 declares
    ``kCallbackMipDefineLazyConstraints`` but its callback input struct has no
    field to hand one back -- so it separates at ``kCallbackMipImprovingSolution``
    (the QG trigger: every integer-feasible incumbent) and rebuilds the tree when,
    and only when, a cut is actually needed. That is not a true single tree and
    the docstring above says so, but it is what makes the free path *finish*: the
    in-house driver's root loop closes 0% of the ``rsyn0840m`` master's gap where
    HiGHS closes 86.1%, and the master engine, not the tree topology, is the
    measured gap.

    ``"auto"`` deliberately does **not** pick HiGHS. Routing it there would make
    the default depend on an optional package and would move every existing
    caller's node counts; the opt-in keeps #356 and the current defaults intact.

    ``"pounce"`` still refuses: the POUNCE matrix-MILP B&B exposes no separator
    hook, and silently substituting a different backend would hide that the
    caller's choice was ignored.

    The SHOT profile no longer requires Gurobi (#1141). Its ESH/hyperplane
    strategy adds user cuts at *fractional* node relaxations, and until #1141 the
    Rust hook fired only at integer-feasible points, so there was nothing to map
    it onto; the driver now has a fractional-node hook
    (``solve_milp_lazy_csc_py(node_callback=...)``) and ``"simplex"``/``"auto"``
    serve SHOT too. ``"highs"`` is still refused for SHOT: that master separates
    only at integer-feasible incumbents, and accepting the request while dropping
    the fractional cuts would report a SHOT run that never ran SHOT's cut
    generation.
    """
    backend = milp_solver.strip().lower() if isinstance(milp_solver, str) else ""
    if backend == "gurobi":
        return "gurobi"
    if backend in {"auto", "simplex"}:
        return "simplex"
    if shot_profile:
        # The SHOT profile separates hyperplanes at fractional node relaxations.
        # Only Gurobi and the in-house simplex driver (#1141) expose that hook;
        # the HiGHS master does not, and accepting the request while dropping
        # those cuts would report a SHOT run that never ran SHOT's cut generation.
        raise RuntimeError(
            "mip_nlp_method='lp_nlp_bb' with mip_nlp_profile='shot' requires a "
            "backend with a fractional-node cut hook: 'gurobi' or 'simplex' (also "
            "reachable as 'auto'). The HiGHS master separates only at "
            f"integer-feasible incumbents. Got milp_solver={milp_solver!r}."
        )
    if backend == "highs":
        return "highs"
    raise RuntimeError(
        "mip_nlp_method='lp_nlp_bb' requires a MILP backend with a lazy-constraint "
        "callback: 'gurobi', 'simplex' (also reachable as 'auto') or 'highs'. "
        f"Backend {milp_solver!r} exposes no separator hook."
    )


def _break_block_symmetry(decomp: _DecomposedProblem, deadline: float) -> int:
    """Shrink ``decomp``'s box by the model's verified block symmetry
    (:mod:`discopt._relax.block_symmetry`); returns the number of binaries fixed.

    The optimal value and feasibility of the model do not change, so the master's bound
    and an ``infeasible`` verdict stay statements about the model.
    """
    from discopt._relax.block_symmetry import (
        block_symmetry_enabled,
        break_block_symmetry,
        poly_model,
    )

    if not block_symmetry_enabled() or not decomp.int_indices:
        return 0
    if decomp.oa_has_unclassified_constraints:  # a condition no row shows
        return 0
    source = poly_model(
        decomp.evaluator, decomp.lb, decomp.ub, decomp.int_indices, decomp.constraint_senses
    )
    found = None if source is None else break_block_symmetry(source, deadline)
    if found is None:
        return 0
    decomp.lb, decomp.ub = found.lb, found.ub
    logger.info(
        "LP/NLP BB: %s interchangeable blocks; fixed %d binaries, tightened %d dominated bounds",
        "+".join(str(len(rows[0])) for rows in found.groups),
        found.n_fixed,
        found.n_dominated,
    )
    return found.n_fixed


@_honours_abs_gap_tolerance
def solve_lp_nlp_bb(
    model: Model,
    time_limit: float = 3600.0,
    gap_tolerance: float = 1e-4,
    max_iterations: int = 100,
    nlp_solver: str = "ipm",
    init_strategy: str = "rNLP",
    initial_point: Optional[np.ndarray] = None,
    equality_relaxation: bool = False,
    feasibility_cuts: bool = True,
    heuristic_nonconvex: bool = False,
    add_slack: bool = False,
    max_slack: float = 1000.0,
    oa_penalty_factor: float = 1000.0,
    add_no_good_cuts: bool = False,
    feasibility_norm: str = "L_infinity",
    milp_solver: str = "auto",
    integer_to_binary: bool = False,
    mip_nlp_profile: str = "default",
    mip_nlp_shot_config: Optional[MIPNLPShotConfig] = None,
    termination_hook: Any = None,
    soc_outer_master: Optional[str] = None,
    **kwargs,
) -> SolveResult:
    """Solve a convex MINLP with the LP/NLP branch-and-bound variant.

    This is a single-tree OA method: the MILP master is solved once, and each
    integer incumbent triggers a fixed-integer NLP solve inside a lazy
    constraint callback. Lazy rows are generated through the same OA and
    feasibility-cut helpers used by the multi-tree OA method. ``max_iterations``
    only caps the optional feasibility-pump initializer on this path; the main
    single-tree search is delegated to the MILP backend and is controlled by
    ``time_limit`` and ``gap_tolerance``.

    ``milp_solver`` selects that backend: ``"simplex"`` (the in-house Rust MILP
    driver, also reached by the default ``"auto"``) or ``"gurobi"``. See
    :func:`_resolve_lp_nlp_bb_backend` for what each one supports.

    ``termination_hook`` is the same contract :func:`solve_oa` offers -- a callable
    handed a context mapping, returning true to stop -- so a caller that budgets a
    solve by progress can budget this method too. It is honoured on the backends
    that have a check-in point: ``"highs"`` consults it at every master restart and
    ``"gurobi"`` on its wall-clock poll. The ``"simplex"`` driver has neither, and
    passing a hook it cannot call would make any budget built on it a fiction, so
    that combination is refused rather than silently ignored (CLAUDE.md §3).

    The context carries the keys :func:`solve_oa`'s hook sees for a bound-driven
    decision -- ``event``, ``elapsed``, ``is_minimization``, ``current_dual_bound``,
    ``current_primal_bound``, ``relative_gap``, ``absolute_gap``,
    ``incumbent_objective`` -- plus ``restarts`` and ``lazy_cuts``. The per-iteration
    OA keys have no meaning in a single tree and are not invented: this method has
    no ``iteration``.

    ``soc_outer_master="highs"`` (#2237; the convex-MINLP auto-route that set it
    was deleted 2026-12-27, a caller of ``solver="mip-nlp"`` may) runs the master on
    HiGHS instead of the in-house driver when, and only when, the #2059 norm-ball
    block is built for this model and ``highspy`` imports; the trace's ``milp_backend``
    names the master that ran. ``None`` (the default) leaves ``milp_solver``'s choice
    alone.
    """
    if soc_outer_master not in (None, "highs"):
        raise ValueError(f"soc_outer_master={soc_outer_master!r}: expected None or 'highs'")
    if kwargs:
        raise ValueError(
            "Unsupported LP/NLP BB option(s): "
            + ", ".join(sorted(kwargs))
            + ". Supported options are: add_no_good_cuts, add_slack, equality_relaxation, "
            "feasibility_cuts, feasibility_norm, heuristic_nonconvex, init_strategy, "
            "integer_to_binary, "
            "max_slack, milp_solver, mip_nlp_profile, mip_nlp_shot_config, "
            "oa_penalty_factor, soc_outer_master, termination_hook."
        )
    t_start = time.perf_counter()
    shot_config = mip_nlp_shot_config if mip_nlp_profile == "shot" else None
    shot_profile = shot_config is not None
    shot_cut_strategy = shot_config.cut_strategy if shot_config is not None else "oa"
    # Resolve (and refuse) the single-tree backend before any model work, so an
    # unsupported request costs a message rather than a decomposition.
    lazy_backend = _resolve_lp_nlp_bb_backend(milp_solver, shot_profile=shot_profile)
    hook = _normalize_optional_hook("termination_hook", termination_hook)
    init_strategy = _normalize_init_strategy(init_strategy)
    feasibility_norm = _normalize_feasibility_norm(feasibility_norm)
    fp_config = _normalize_fp_config(
        feasibility_norm=feasibility_norm,
        add_no_good_cuts=True,
    )
    max_slack = _normalize_positive_float("max_slack", max_slack)
    oa_penalty_factor = _normalize_positive_float("oa_penalty_factor", oa_penalty_factor)
    heuristic_nonconvex = bool(heuristic_nonconvex)
    if heuristic_nonconvex:
        equality_relaxation = True
        add_slack = True
    add_slack = bool(add_slack)
    add_no_good_cuts = bool(add_no_good_cuts)
    integer_to_binary = bool(integer_to_binary)
    _warn_integer_to_binary_noop(
        "LP/NLP BB",
        integer_to_binary=integer_to_binary,
        add_no_good_cuts=add_no_good_cuts,
    )

    # Restoration outcomes are per solve, not per process (#1141).
    _RESTORATION_OUTCOMES.clear()
    # Read once per solve, not per callback: a flag that changed mid-search would
    # make the run's own record unreadable.
    _oa_infeasible_nogood = _infeasible_nogood_enabled()
    #: Assignments excluded because the fixed NLP PROVED them infeasible. The
    #: anti-vacuity counter for the flag (§6): zero means it never fired, which is
    #: not the same as "there was nothing to exclude".
    proven_infeasible_count = [0]
    #: Of those, the ones proved by exact rational interval arithmetic (#2773).
    exact_infeasible_count = [0]
    ready = _set_up(model, t_start, time_limit)
    if isinstance(ready, SolveResult):
        return ready
    decomp = ready
    _break_block_symmetry(decomp, t_start + time_limit)
    integer_binary_expansion = _build_integer_binary_expansion(
        decomp,
        enabled=bool(integer_to_binary and add_no_good_cuts),
    )
    evaluator = decomp.evaluator
    n_vars = decomp.n_vars
    n_cons = decomp.n_cons
    obj_sign = (
        -1.0
        if (model._objective is not None and model._objective.sense == ObjectiveSense.MAXIMIZE)
        else 1.0
    )
    if decomp.oa_cut_mask is not None and not all(decomp.oa_cut_mask):
        # Report the CUT mask, not the convexity mask: a row can be convex and
        # still be skipped because the master already carries it exactly (see
        # ``_oa_cut_eligible_mask``). Logging the convexity count here claimed
        # cuts that were never generated -- on ``bchoco07`` it said "97 of 153
        # classified convex" for 97 rows that are all affine and all already in
        # the master.
        # INFO, not WARNING (#1620): a partial cut mask is the normal case
        # (affine rows are already exact in the master), not a problem.
        logger.info(
            "LP/NLP BB: generating OA cuts for %d of %d rows (%d convex; the rest are "
            "either nonconvex or already exact in the master)",
            sum(1 for eligible in decomp.oa_cut_mask if eligible),
            len(decomp.oa_cut_mask),
            sum(1 for is_convex in (decomp.oa_constraint_mask or []) if is_convex),
        )
    if not decomp.obj_is_linear and not decomp.oa_objective_is_convex:
        logger.warning(
            "LP/NLP BB: nonlinear objective is not convex in the optimization sense; "
            "disabling certified bound/gap reporting and skipping objective OA cuts"
        )
    master_bound_valid = decomp.master_bound_valid and not heuristic_nonconvex
    #: #1673 B4: the master is a relaxation of the FEASIBLE SET (every row's OA
    #: cuts are valid) -- the warrant for reading a master ``infeasible`` as a
    #: proof. Independent of the objective, which ``master_bound_valid`` covers.
    master_feasible_set_valid = (
        not heuristic_nonconvex
        and not decomp.oa_has_unclassified_constraints
        and (
            decomp.n_cons == 0 or bool(decomp.oa_constraint_mask and all(decomp.oa_constraint_mask))
        )
    )
    #: No-good cuts on assignments NOT proven infeasible (``add_no_good_cuts``):
    #: heuristic pruning, after which an empty master proves nothing.
    heuristic_nogood_cuts = [0]
    cut_provenance = MIPNLPCutProvenance()
    callback_events: list[dict[str, object]] = []

    if shot_profile:
        from discopt.solvers.mip_nlp_rootsearch import MIPNLPInteriorPointStore

        interior_point_store = MIPNLPInteriorPointStore(
            n_vars,
            int_indices=decomp.int_indices,
            lb=decomp.lb,
            ub=decomp.ub,
        )
    else:
        interior_point_store = None

    def _trace_value(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        out = float(value)
        if not np.isfinite(out) or abs(out) >= 1e19:
            return None
        return out

    def _trace_status(status) -> str:
        name = getattr(status, "name", None)
        if isinstance(name, str):
            return name.lower()
        return str(status).lower()

    def _linear_objective_offset() -> float:
        if decomp.obj_is_linear and decomp.obj_coeffs is not None:
            return float(decomp.obj_coeffs[1])
        return 0.0

    def _master_objective_from_evaluator(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        return float(value) - _linear_objective_offset()

    def _record_interior_point(
        point,
        source: str,
        metadata: Optional[dict[str, object]] = None,
        *,
        require_feasible: bool = False,
    ) -> None:
        if interior_point_store is None:
            return
        interior_point_store.add(
            point,
            source=source,
            metadata=metadata,
            evaluator=evaluator,
            constraint_senses=decomp.constraint_senses,
            require_feasible=require_feasible,
        )

    def _record_callback_event(
        *,
        context: str,
        cuts_start: int,
        provenance_start: int,
        cuts_returned: int,
        fixed_nlp_status: Optional[str] = None,
        rootsearch_trace: Optional[dict[str, object]] = None,
        integer_cut_added: bool = False,
    ) -> None:
        event: dict[str, object] = {
            "context": context,
            "cuts_generated": int(len(oa_A_rows) - cuts_start),
            "cuts_returned": int(cuts_returned),
            "provenance_cuts_added": int(len(cut_provenance.records) - provenance_start),
            "provenance_cuts_total": int(len(cut_provenance.records)),
            "fixed_nlp_status": fixed_nlp_status,
            "integer_cut_added": bool(integer_cut_added),
            "cut_source_counts": cut_provenance.source_counts(),
        }
        if rootsearch_trace is not None:
            event["rootsearch"] = rootsearch_trace
        callback_events.append(event)

    if len(decomp.int_indices) == 0:
        _cont_attempt = _coerce_nlp_attempt(
            _solve_nlp_relaxation(
                evaluator,
                decomp.lb,
                decomp.ub,
                nlp_solver,
                initial_point=initial_point,
                return_attempt=True,
                max_wall_time=_remaining_wall(t_start, time_limit),
            )
        )
        x_sol, obj = _cont_attempt.x, _cont_attempt.objective
        wall_time = time.perf_counter() - t_start
        # #1501: convexity alone is not a certificate -- the solve must have
        # converged on a smooth model, and a failed solve proves nothing.
        verdict = _integer_free_nlp_verdict(
            _cont_attempt,
            decomp,
            evaluator,
            model,
            heuristic_nonconvex=heuristic_nonconvex,
            gap_tolerance=gap_tolerance,
        )
        certified, certified_infeasible = verdict.certified, verdict.certified_infeasible
        if x_sol is not None:
            assert obj is not None  # an accepted NLP point carries its objective
            # An integer-free OA "loop" is a single local NLP solve. That is the
            # global optimum only on a convex model; on a nonconvex one it is a
            # local minimum, and reporting it with ``bound = objective, gap = 0``
            # is a false certificate (see ``_continuous_model_is_certified_convex``:
            # ``trig`` returned -2.479 as optimal against a true -3.7625). Even on a
            # convex model the published bound is the certificate's rigorous one,
            # never the NLP's objective (#2550).
            x_sol, obj, bound_internal = _integer_free_published(verdict, x_sol, obj)
            return SolveResult(
                status="optimal" if certified else "feasible",
                objective=obj_sign * obj,
                bound=obj_sign * bound_internal if bound_internal is not None else None,
                gap=_reported_gap(obj, bound_internal, abs_tol=requested_abs_gap()),
                gap_certified=certified,
                x=_build_x_dict(x_sol, model),
                wall_time=wall_time,
                mip_count=0,
            )
        # A local NLP that found no point has not PROVED the model infeasible
        # either -- the same asymmetry, in the other direction.
        return SolveResult(
            status="infeasible" if certified_infeasible else "no_feasible_point",
            gap_certified=certified_infeasible,
            objective=None,
            bound=None,
            gap=None,
            x=None,  # no incumbent -- see SolveResult.x's contract (#1105)
            wall_time=wall_time,
            mip_count=0,
        )

    oa_A_rows: list[np.ndarray] = []
    oa_b_rows: list[float] = []
    oa_cut_relaxable: list[bool] = []
    incumbent: Optional[np.ndarray] = None
    incumbent_obj: Optional[float] = None
    nlp_subproblem_count = 0

    # #1066: give every separable perspective term its own epigraph column, so
    # the master's LP relaxation can combine each term's best reference at a
    # fractional point instead of being held to one common reference per row.
    # Only on this driver's own master: it builds exactly one, which is what
    # makes the all-or-nothing term split checkable. Not under a SHOT profile,
    # whose ESH hyperplanes cannot carry the split (they are filtered after
    # generation), and not without the epigraph column the residual needs.
    perspective_epigraph: Optional[_PerspectiveEpigraph] = None
    if (
        _perspective_disagg_enabled()
        and not shot_profile
        and not decomp.obj_is_linear
        and decomp.oa_objective_is_convex
    ):
        perspective_epigraph = _perspective_epigraph_for(
            getattr(evaluator, "_perspective_oa_terms", None) or [], n_vars
        )
    # #2694: assigned unconditionally, so an earlier master's block (built over
    # an earlier term list) never outlives it on a reused evaluator.
    evaluator._perspective_epigraph = perspective_epigraph  # type: ignore[attr-defined]
    # #2021 §3: the disaggregated epigraph of each split quadratic row. Purely
    # additive (the aggregate split cut stays), so unlike the objective block it
    # needs no all-or-nothing guard; it is still built only on this driver's own
    # master and not under a SHOT profile, which is where it was measured.
    perspective_row_epigraph: Optional[_PerspectiveRowEpigraph] = None
    row_state = getattr(evaluator, "_perspective_row_terms", None)
    if (
        not shot_profile
        and row_state is not None
        and row_state.by_row
        and _perspective_row_disagg_enabled()
    ):
        candidate_epigraph = _PerspectiveRowEpigraph(row_state.by_row.values())
        if candidate_epigraph.n_cols > 0:
            perspective_row_epigraph = candidate_epigraph
    evaluator._perspective_row_epigraph = perspective_row_epigraph  # type: ignore[attr-defined]

    # SP-4: the fractional-node row budget, sized by the objects the ECP hook cuts
    # separately (``DISCOPT_OA_NODE_CUT_CAP_SCALE``, default ON; flat 500 with =0).
    node_cut_objects = _oa_cut_object_count(
        decomp.oa_cut_mask,
        len(decomp.nonlinear_indices),
        perspective_epigraph,
        perspective_row_epigraph,
    )
    node_cut_cap = _oa_node_cut_cap(node_cut_objects)

    # #2059: the Ben-Tal--Nemirovski outer approximation of every convex norm-ball
    # row, added to the HiGHS master once, at build. Purely additive (the rows' OA
    # tangents stay). Only on the HiGHS master, where it was measured; not under a
    # SHOT profile or the slack heuristic (whose OA rows are soft, these hard).
    from discopt._optional_highs import highs_available
    from discopt._relax.soc_outer import (
        SocOuterBlock,
        norm_ball_rows,
        soc_outer_enabled,
    )

    soc_outer: Optional[SocOuterBlock] = None
    # #2237: the block is built on the HiGHS master only; on the in-house lazy master
    # it was measured harmful (performance-plan section 135: its batched search finds
    # integer points late or never on the denser master). A caller that let the route
    # pick (``soc_outer_master="highs"``) gets the HiGHS master for a model the block
    # applies to, decided here because the rows are known only after the
    # decomposition. Nothing above this point read the backend.
    switch_to_highs = (
        soc_outer_master == "highs" and lazy_backend == "simplex" and highs_available()
    )
    if (
        (lazy_backend == "highs" or switch_to_highs)
        and not shot_profile
        and not add_slack
        and soc_outer_enabled()
    ):
        balls = [
            r
            for r in norm_ball_rows(model, evaluator.constraint_row_map(), decomp.lb, decomp.ub)
            if decomp.oa_cut_mask is None
            or (r.row < len(decomp.oa_cut_mask) and decomp.oa_cut_mask[r.row])
        ]
        if balls:
            soc_outer = SocOuterBlock(balls)
            if switch_to_highs:
                lazy_backend = "highs"
    #: #2237: the master moved to HiGHS because the block applies (section 6).
    soc_outer_switched = switch_to_highs and lazy_backend == "highs"
    #: #2059: integer master points accepted by ``_within_soc_outer`` (section 6).
    soc_outer_accepted = [0]
    #: #2059: rows an accepted point would have returned. Nothing is discarded:
    #: they ride the next rejection, which is what every later tree is built on.
    soc_deferred_rows: list[tuple[np.ndarray, float]] = []
    #: Rows held and rows delivered (section 6): ``flushed < held`` only when no
    #: later tree was ever built, which is the case where none was needed.
    soc_deferred_counts = {"held": 0, "flushed": 0}

    def _flush_deferred(rows: list[tuple[np.ndarray, float]]) -> list[tuple[np.ndarray, float]]:
        """Prepend the held rows to rows that will reach the next tree (#2064 review).

        Called on every path a row takes into a tree: a rejection at an incumbent
        (which rebuilds it) and the LP-relaxation rounds before each tree.
        """
        if not soc_deferred_rows:
            return rows
        out = soc_deferred_rows + rows
        soc_deferred_counts["flushed"] += len(soc_deferred_rows)
        soc_deferred_rows.clear()
        return out

    soc_uncovered = np.ones(n_cons, dtype=bool)
    if soc_outer is not None:
        soc_uncovered[[r.row for r in soc_outer.rows]] = False
    soc_sense = np.asarray(decomp.constraint_senses, dtype=object)
    if soc_outer is not None and soc_sense.size != n_cons:
        raise RuntimeError(
            f"lp_nlp_bb: {n_cons} constraint rows but {soc_sense.size} senses (#2059)"
        )

    def _within_soc_outer(x_master: np.ndarray, x_nlp, obj_nlp) -> bool:
        """May the integer master point ``x_master`` be accepted (#2059)?

        All of:

        * a linear objective -- under an objective epigraph the master's value
          under-estimates ``f`` at the point (nvs12: accepted points worth about
          -483 whose fixed NLP gave -437.8; 0.6 -> 5.1 s and a fallback);
        * the fixed NLP at its assignment succeeded, and its objective is within
          ``_SOC_OUTER_ACCEPT_GAP_SHARE * gap_tolerance`` of the master's value
          there, so HiGHS never holds an incumbent value no point comes close to
          (review of #2064: an infeasible assignment was accepted);
        * every row the outer approximation does not cover holds at the point, its
          violation judged per unit of its gradient's largest entry when that is
          below 1, as ``collect_new_lazy_cuts`` judges a cut (#1658).
        """
        if soc_outer is None or not decomp.obj_is_linear or decomp.obj_coeffs is None:
            return False
        if x_nlp is None or obj_nlp is None or not np.isfinite(float(obj_nlp)):
            return False
        c_vec, off = decomp.obj_coeffs
        master_value = float(np.asarray(c_vec) @ x_master[:n_vars]) + float(off)
        if _compute_gap(master_value, float(obj_nlp)) > (
            _SOC_OUTER_ACCEPT_GAP_SHARE * gap_tolerance
        ):
            return False
        if not np.any(soc_uncovered):
            return True
        g = np.asarray(evaluator.evaluate_constraints(x_master), dtype=np.float64)
        viol = np.where(soc_sense == "<=", g, np.where(soc_sense == ">=", -g, np.abs(g)))
        viol = np.where(soc_uncovered, viol, 0.0)
        if not np.all(np.isfinite(viol)):
            return False
        if float(viol.max(initial=0.0)) <= 0.0:
            return True
        scale = np.minimum(1.0, _jacobian_row_abs_max(evaluator, x_master))
        return bool(np.all(viol <= 1e-6 * scale))

    if soc_outer is not None and perspective_row_epigraph is not None:
        # #2059: a row the outer approximation covers does not also get the #2021
        # split-row epigraph. With the ball approximated to ~1e-5, the epigraph
        # added nothing to the bound on portfol_classical050_1 (first tree
        # -0.0947735 with it, -0.0947726 without) and cost the tree time (34.0 vs
        # 27.5 s); with both, the search never proposed the optimal support and the
        # solve did not certify at 120 s (performance-plan 103.15).
        covered = {r.row for r in soc_outer.rows}
        kept = [t for t in perspective_row_epigraph.terms if t.row not in covered]
        if len(kept) != len(perspective_row_epigraph.terms):
            narrowed = _PerspectiveRowEpigraph(kept) if kept else None
            perspective_row_epigraph = (
                narrowed if narrowed is not None and narrowed.n_cols > 0 else None
            )
            evaluator._perspective_row_epigraph = perspective_row_epigraph  # type: ignore[attr-defined]

    # #2892: the block-separable extended formulation, in the same master slot; a master
    # has one of the two (a row with a #2021 split is quadratic, and its block is stronger).
    separable_epigraph: Optional[SeparableRowEpigraph] = None
    if (
        perspective_row_epigraph is None
        and not shot_profile
        and not add_slack
        and master_bound_valid
        and separable_rows_enabled()
    ):
        separable_epigraph = SeparableRowEpigraph.build(
            model,
            evaluator,
            decomp.constraint_senses,
            decomp.oa_cut_mask if decomp.oa_cut_mask is not None else [True] * n_cons,
            decomp.lb,
            decomp.ub,
            skip=() if soc_outer is None else [r.row for r in soc_outer.rows],
            # Where the #2895 block below can run, it takes a model without indicators. With
            # one, the integer rows stay here too: ibs2 has five of each kind, and with the
            # integer ones on the other block it ended without a certificate (3 of 3).
            needs_indicator=lazy_backend == "simplex" and _oa_separable_epigraph_enabled(),
        )
    row_epigraph: Optional[_PerspectiveRowEpigraph | SeparableRowEpigraph] = (
        perspective_row_epigraph if separable_epigraph is None else separable_epigraph
    )
    if separable_epigraph is not None:
        node_cut_objects += separable_epigraph.n_cols
        node_cut_cap = _oa_node_cut_cap(node_cut_objects)
        # The blocks' cuts at a point imply the row's own tangent there, and the row's can
        # mix slopes ten orders apart, which costs the master its certificate (ibs2:
        # ``MilpTinyEntryDecert``). So the row gets no tangent of its own.
        # :func:`add_split_row_cuts` is the exception.
        own_rows = [True] * n_cons if decomp.oa_cut_mask is None else list(decomp.oa_cut_mask)
        for row_index in separable_epigraph.rows:
            own_rows[row_index] = False
        decomp = dataclasses.replace(decomp, oa_cut_mask=own_rows)
        for side in (decomp.lb, decomp.ub):
            separable_epigraph.add_point(np.where(np.abs(side) < 1e20, side, 0.0))
        logger.info(
            "LP/NLP BB: %d blocks of %d separable rows get epigraph columns (#2892)",
            separable_epigraph.n_cols,
            len(separable_epigraph.rows),
        )

    # #2895: one epigraph column per convex univariate term of a separable sum, for the
    # sums no other block already splits (a row of the #2892 block has left the cut mask).
    # In-house master only, where it was measured.
    separable: Optional["SeparableEpigraph"] = None
    if (
        lazy_backend == "simplex"
        and not shot_profile
        and not add_slack
        and _oa_separable_epigraph_enabled()
    ):
        from discopt._relax.separable_epigraph import separable_epigraph_for

        split_rows = set(() if row_state is None else row_state.by_row)
        build_block = functools.partial(
            separable_epigraph_for,
            model,
            evaluator.constraint_row_map(),
            decomp.lb,
            decomp.ub,
            eligible_rows=decomp.oa_cut_mask,
            objective=(
                not decomp.obj_is_linear
                and decomp.oa_objective_is_convex
                and not (getattr(evaluator, "_perspective_oa_terms", None) or [])
            ),
            skip_rows=frozenset(split_rows),
        )
        separable = build_block()
        # A single-term row is in the block for the grid of a block master's first round;
        # otherwise its own tangents already do what the block would.
        if separable is not None and not separable.carries(
            decomp.nonlinear_indices, objective=not decomp.obj_is_linear
        ):
            separable = build_block(folded_rows=False)
        if separable is not None:
            node_cut_objects += separable.n_cols - len(separable.folded)
            node_cut_cap = _oa_node_cut_cap(node_cut_objects)
    # A sum the block carries gets no aggregate tangents: the block's own tangents at the
    # same point imply them.
    sum_obj_is_linear = decomp.obj_is_linear or (separable is not None and separable.has_objective)
    sum_cut_mask = decomp.oa_cut_mask
    if separable is not None and separable.rows:
        sum_cut_mask = [
            (decomp.oa_cut_mask is None or bool(decomp.oa_cut_mask[k])) and k not in separable.rows
            for k in range(n_cons)
        ]

    #: #1658: the best fixed-NLP point the screen below refused, kept only as an
    #: UNVERIFIED warm start for a caller with no verified incumbent -- never a
    #: bound, never certified. The count is exported (CLAUDE.md §6).
    best_refused: list[Optional[tuple[np.ndarray, float]]] = [None]
    refused_candidates = [0]

    def accept_incumbent(x: np.ndarray, obj: float) -> None:
        nonlocal incumbent, incumbent_obj
        if incumbent_obj is None or obj < incumbent_obj:
            # #1658: the screen ``solve_oa``'s ``verified_candidate`` applies. This
            # driver adopted every fixed-NLP point as-is, and the incumbent closes
            # the gap and is what leaves. Measured on ``portfol_roundlot`` with rows
            # scaled by 10^U(-3,3): it certified an incumbent violating row 5 by
            # 3.0e-3 (allowed 1e-6), which the #772 guard in ``Model.solve`` then
            # withheld, leaving ``status="error"``.
            x_out, obj_out, refusal = _exit_verified_incumbent(model, x, obj, obj_sign, warn=False)
            if refusal is not None:
                refused_candidates[0] += 1
                logger.debug("lp_nlp_bb: candidate incumbent %.12g refused: %s", obj, refusal)
                if best_refused[0] is None or obj < best_refused[0][1]:
                    best_refused[0] = (np.asarray(x, dtype=np.float64).copy(), float(obj))
                return
            incumbent = np.asarray(x_out, dtype=np.float64).copy()
            incumbent_obj = float(obj_out)
            _record_interior_point(
                incumbent,
                "callback_incumbent",
                {"objective": float(obj)},
                require_feasible=True,
            )

    def add_split_row_cuts(x_cut: np.ndarray, row_indices: list[int]) -> None:
        """#2892: the own tangents of split rows ``x_cut`` violates though no block's cut
        excludes it. The master meets each block's cut and the linking row to its
        feasibility tolerance, so a row split into ``k`` blocks may be off by ``k + 1``
        of them, more than the row's own tolerance."""
        mask = [False] * n_cons
        for k in row_indices:
            mask[k] = True
        _add_oa_cuts(
            evaluator,
            x_cut,
            n_vars,
            n_cons,
            decomp.constraint_senses,
            oa_A_rows,
            oa_b_rows,
            True,
            mask,
            False,
            equality_relaxation=equality_relaxation,
            oa_cut_relaxable=oa_cut_relaxable,
            cut_provenance=cut_provenance,
            rows=row_indices,
        )

    def add_oa_cuts_at(x_cut: np.ndarray) -> None:
        if separable_epigraph is not None:
            separable_epigraph.add_point(x_cut)
        _add_oa_cuts(
            evaluator,
            x_cut,
            n_vars,
            n_cons,
            decomp.constraint_senses,
            oa_A_rows,
            oa_b_rows,
            sum_obj_is_linear,
            sum_cut_mask,
            decomp.oa_objective_is_convex,
            equality_relaxation=equality_relaxation,
            oa_cut_relaxable=oa_cut_relaxable,
            cut_provenance=cut_provenance,
        )
        if separable is not None:
            separable.add_point(np.asarray(x_cut, dtype=np.float64))

    if init_strategy == "rNLP":
        x_relax, obj_relax = _solve_nlp_relaxation(
            evaluator,
            decomp.lb,
            decomp.ub,
            nlp_solver,
            initial_point=_root_relaxation_start(model, initial_point, decomp),
            max_wall_time=_remaining_wall(t_start, time_limit),
        )
        if x_relax is not None:
            if obj_relax is not None:
                _record_interior_point(
                    x_relax,
                    "nlp_relaxation",
                    {"objective": float(obj_relax)},
                    require_feasible=True,
                )
            add_oa_cuts_at(x_relax)
            if _is_integer_feasible(decomp, x_relax) and obj_relax is not None:
                accept_incumbent(x_relax, obj_relax)
        else:
            add_oa_cuts_at(_default_nlp_start(decomp.lb, decomp.ub))
    elif init_strategy == "fp":
        fp_iterations = _fp_iteration_count(
            max_iterations,
            fp_config.iteration_limit,
            default_cap=10,
        )
        fp_result = _run_feasibility_pump(
            model,
            decomp,
            nlp_solver=nlp_solver,
            initial_point=initial_point,
            time_limit=max(time_limit - (time.perf_counter() - t_start), 0.0),
            gap_tolerance=gap_tolerance,
            max_iterations=fp_iterations,
            feasibility_norm=fp_config.feasibility_norm,
            add_no_good_cuts=fp_config.add_no_good_cuts,
            fp_main_norm=fp_config.main_norm,
            fp_mipgap=fp_config.mipgap,
            fp_discrete_only=fp_config.discrete_only,
            fp_projzerotol=fp_config.projzerotol,
            milp_solver=milp_solver,
        )
        x_cut = fp_result.best_x if fp_result.best_x is not None else fp_result.best_near_x
        add_oa_cuts_at(x_cut if x_cut is not None else _default_nlp_start(decomp.lb, decomp.ub))
        if fp_result.best_x is not None and fp_result.best_obj is not None:
            accept_incumbent(fp_result.best_x, fp_result.best_obj)
    else:
        x_seed = _build_initial_strategy_point(decomp, init_strategy, initial_point)
        x_init, obj_init = _solve_nlp_subproblem(
            evaluator,
            decomp.lb,
            decomp.ub,
            decomp.int_indices,
            x_seed,
            nlp_solver,
            initial_point=x_seed,
            max_wall_time=_remaining_wall(t_start, time_limit),
        )
        add_oa_cuts_at(x_init if x_init is not None else x_seed)
        if x_init is not None and obj_init is not None:
            _record_interior_point(
                x_init,
                "initial_fixed_nlp",
                {"objective": float(obj_init)},
                require_feasible=True,
            )
            accept_incumbent(x_init, obj_init)

    # #2013 (p_ball): extremal supporting hyperplanes of every convex row, so the
    # master's propagation of a fixed integer column has rows to act on. See
    # ``_oa_support_cuts_enabled``; a base point of the relaxation (or the init
    # strategy's point) is what the probe starts from for columns it does not
    # move. Reported in the trace whether or not it ran (CLAUDE.md section 6).
    support_report: Optional[_SupportPointReport] = None
    support_rows_added = 0
    if _oa_support_cuts_enabled():
        support_report = _SupportPointReport()
        cuts_before_support = len(oa_A_rows)
        # A cut record's point lives in the MASTER's column space, which appends
        # auxiliary columns (the objective epigraph, perspective blocks) after the
        # model's own; the evaluator takes only the model's. Measured: on batch (a
        # nonlinear objective) the unsliced 47-entry point made the evaluator raise
        # "expected length 46, got 47" and the whole route fell back (0.7 -> 14.2 s).
        last_point = (
            getattr(cut_provenance.records[-1], "supporting_point", None)
            if cut_provenance.records
            else None
        )
        n_model = int(evaluator.n_variables)
        support_base = (
            np.asarray(last_point, dtype=np.float64)[:n_model]
            if last_point is not None and len(last_point) >= n_model
            else _default_nlp_start(decomp.lb, decomp.ub)
        )
        support_points = _support_points_for_rows(
            evaluator,
            decomp.lb,
            decomp.ub,
            decomp.constraint_senses,
            decomp.oa_cut_mask,
            np.asarray(support_base, dtype=np.float64),
            work=WorkBudget(
                {_SUPPORT_EVAL: _OA_SUPPORT_MAX_EVALUATIONS},
                deadline=t_start + float(time_limit),
            ),
            report=support_report,
            integer_slice_mask=(
                np.isin(np.arange(n_model), np.asarray(decomp.int_indices, dtype=np.int64))
                if _oa_support_integer_slice_enabled()
                else None
            ),
            structurally_convex_rows=_norm_of_affine_row_mask(evaluator, n_cons),
        )
        for row_index, point in support_points:
            row_only = [False] * n_cons
            row_only[row_index] = True
            _add_oa_cuts(
                evaluator,
                point,
                n_vars,
                n_cons,
                decomp.constraint_senses,
                oa_A_rows,
                oa_b_rows,
                True,  # no objective row from these points
                row_only,
                False,
                equality_relaxation=equality_relaxation,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
                constraint_source="support",
                rows=(row_index,),
            )
        support_rows_added = len(oa_A_rows) - cuts_before_support
        if support_report.rows_refuted:
            # #2021: a row certified convex has a tangent above its own sampled
            # values, so the certificate is false and every OA row of it -- not
            # only the dropped support rows -- may cut off feasible points. The
            # master is no longer a relaxation: no bound, gap or infeasibility
            # proof rests on it (the #1673 B4 model certified 9620.58 against an
            # optimum of 21.555 before this).
            logger.warning(
                "LP/NLP BB: rows %s were certified convex but a tangent overestimates "
                "their sampled values; the master bound is withdrawn",
                support_report.rows_refuted,
            )
            master_bound_valid = False
            master_feasible_set_valid = False
        logger.info(
            "LP/NLP BB: %d support rows from %d boundary points on %d rows in %.2fs "
            "(DISCOPT_OA_SUPPORT_CUTS)",
            support_rows_added,
            support_report.boundary_points,
            support_report.rows_probed,
            support_report.wall_s,
        )

    elapsed = time.perf_counter() - t_start
    remaining = max(float(time_limit) - elapsed, 0.0)

    def _master_from_pool(skip: frozenset[int] = frozenset()) -> _MasterMILPData:
        """The master MILP with every OA row in the pool right now but ``skip``."""
        keep = [i for i in range(len(oa_A_rows)) if i not in skip]
        return _build_master_milp_data(
            decomp.linear_A_rows,
            decomp.linear_b_rows,
            decomp.linear_senses,
            [oa_A_rows[i] for i in keep],
            [oa_b_rows[i] for i in keep],
            n_vars,
            decomp.integrality,
            decomp.lb,
            decomp.ub,
            decomp.obj_coeffs,
            decomp.obj_is_linear,
            master_bound_valid,
            add_slack=add_slack,
            max_slack=max_slack,
            oa_penalty_factor=oa_penalty_factor,
            oa_cut_relaxable=[
                bool(oa_cut_relaxable[i]) if i < len(oa_cut_relaxable) else True for i in keep
            ],
            use_objective_epigraph=(not decomp.obj_is_linear and decomp.oa_objective_is_convex),
            integer_binary_expansion=integer_binary_expansion,
            perspective_epigraph=perspective_epigraph,
            perspective_row_epigraph=row_epigraph,
            soc_outer=soc_outer,
            separable=separable,
        )

    #: #2895: set once the plain rounds have taken the master over from the tree.
    finishing = [False]
    master = _master_from_pool()

    def share_deadline(share: float) -> float:
        """When a #2892 step that may use ``share`` of the time left has to stop: under
        ``deterministic`` the solve's own deadline (its round limit ends it), so that the
        master does not depend on machine speed (#912)."""
        from discopt.solver_tuning import deterministic_active, saturate_role2

        left = _remaining_wall(t_start, time_limit)
        if not deterministic_active():
            left = saturate_role2(share * left, share)
        return time.perf_counter() + left

    if separable_epigraph is not None and master.perspective_row_start is not None:
        t_lp = time.perf_counter()
        tangents = separable_epigraph.converge(
            master.c,
            sp.csr_matrix(master.A_ub),
            np.asarray(master.b_ub, dtype=np.float64),
            None if master.A_eq is None else sp.csr_matrix(master.A_eq),
            master.b_eq,
            master.bounds,
            master.perspective_row_start,
            share_deadline(_SEPARABLE_LP_SHARE),
            use_highs=highs_available(),
        )
        if tangents is not None:
            master.A_ub = sp.vstack([sp.csr_matrix(master.A_ub), tangents[0]], format="csr")
            master.b_ub = np.concatenate([np.asarray(master.b_ub).ravel(), tangents[1]])
        logger.info(
            "LP/NLP BB: %d LP rounds on the separable epigraph added %d tangents in %.2fs",
            separable_epigraph.lp_rounds,
            0 if tangents is None else tangents[1].size,
            time.perf_counter() - t_lp,
        )
        remaining = max(float(time_limit) - (time.perf_counter() - t_start), 0.0)
    #: OA cut rows the master was built with (#2223 mask); the list keeps growing.
    n_oa_rows_in_master = len(oa_A_rows)
    #: Perspective epigraph rows already in the master. The build below takes
    #: whatever the pool holds at that moment; everything the search adds after
    #: it has to reach the tree as a lazy row like any other cut. Rows that are
    #: not violated yet stay in the pool and are offered again later rather than
    #: being dropped -- a term's reference earns its place at a *fractional*
    #: point, which is the whole reason the epigraph is disaggregated.
    perspective_rows_emitted = set(
        range(len(perspective_epigraph.rows)) if perspective_epigraph is not None else ()
    )

    def collect_split_row_epigraph_rows(master_x: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """#2021 §3: rows of the disaggregated split-row epigraph ``master_x`` violates."""
        if master.perspective_row_epigraph is None or master.perspective_row_start is None:
            return []
        return master.perspective_row_epigraph.separate(
            master_x, n_vars, n_master=len(master.c), start=master.perspective_row_start
        )

    def collect_new_perspective_rows(master_x: np.ndarray) -> list[tuple[np.ndarray, float]]:
        rows: list[tuple[np.ndarray, float]] = []
        if perspective_epigraph is None or master.perspective_start is None:
            return rows
        scores = perspective_epigraph.violations(
            master_x, perspective_start=master.perspective_start
        )
        # Freshly split rows go in unconditionally (see ``_pending``); older
        # pooled rows only when the master point actually violates them.
        candidates = perspective_epigraph.drain_pending()
        candidates.extend(np.flatnonzero(scores > 1e-6).tolist())
        for row_index in candidates:
            if row_index in perspective_rows_emitted:
                continue
            rows.append(
                (
                    perspective_epigraph.row_for(
                        row_index,
                        n_master=len(master.c),
                        perspective_start=master.perspective_start,
                    ),
                    0.0,
                )
            )
            perspective_rows_emitted.add(row_index)
            perspective_epigraph.dormant.discard(row_index)
        return rows

    def collect_violated_oa_rows(
        start: int, master_x: np.ndarray
    ) -> list[tuple[np.ndarray, float]]:
        """The stored OA rows from ``start`` on that ``master_x`` violates."""
        rows: list[tuple[np.ndarray, float]] = []
        n_master = len(master.c)
        x_finite = bool(np.isfinite(master_x).all())
        for idx in range(start, len(oa_A_rows)):
            relaxable = bool(oa_cut_relaxable[idx]) if idx < len(oa_cut_relaxable) else True
            # #2387: judged on the row's nonzeros, and only a returned row is made
            # dense. Every stored row used to be scattered into a master-width
            # vector first -- 354,000 of them in one squfl030-150persp solve, ~8 s
            # of a 77 s solve -- to keep the few hundred the point violates.
            cols, vals = _master_row_entries(
                oa_A_rows[idx],
                n_vars=n_vars,
                n_master=n_master,
                use_objective_epigraph=master.use_objective_epigraph,
                slack_index=master.slack_index,
                relaxable=relaxable,
                integer_binary_expansion=master.integer_binary_expansion,
                integer_binary_start=master.integer_binary_start,
            )
            rhs = float(oa_b_rows[idx])
            if master.separable is not None:
                assert master.separable_start is not None
                cols, vals, rhs = master.separable.without_eta(
                    cols, vals, rhs, master.separable_start
                )
            cols, vals, rhs = _round_single_integer_entries(cols, vals, rhs, master.integrality)
            # #1658: the violation is judged per unit of the row's largest
            # coefficient when that is below 1 (a row scaled by 1e-5 has its
            # violation scaled by 1e-5 too); rows of norm >= 1 are tested exactly
            # as before. Measured on flay03m with rows scaled by 10^U(-6,6): an
            # OA cut violated by 1.2e-2 per unit coefficient read 6.6e-7 raw, was
            # not returned, and the master point was accepted 3.3e-4 short.
            row_norm = float(np.max(np.abs(vals))) if vals.size else 0.0
            threshold = rhs + 1e-6 * min(1.0, row_norm)
            if _sparse_row_exceeds(cols, vals, master_x, threshold, n_master, x_finite=x_finite):
                row = np.zeros(n_master, dtype=np.float64)
                row[cols] = vals
                rows.append((row, rhs))
        return rows

    def collect_new_lazy_cuts(
        start: int, master_x: np.ndarray, *, at_incumbent: bool = False
    ) -> list[tuple[np.ndarray, float]]:
        rows: list[tuple[np.ndarray, float]] = list(collect_new_perspective_rows(master_x))
        n_master = len(master.c)
        master_x = np.asarray(master_x, dtype=np.float64)
        rows.extend(collect_violated_oa_rows(start, master_x))
        # #2021 §3: at an incumbent a returned row REJECTS the point and rebuilds
        # the HiGHS tree. A split-row epigraph row can be violated through its
        # auxiliary ``s`` columns alone, with the incumbent's ``x`` feasible, so
        # there it rides only on a restart something else already forces; the
        # LP-relaxation rounds (``at_incumbent=False``) separate it unconditionally.
        # A separable block (#2892) carries its rows' only cuts, so there a point that
        # violates one of those rows is separated too.
        if separable_epigraph is not None:
            broken = separable_epigraph.violated(master_x, evaluator) if at_incumbent else []
            if not at_incumbent or rows or broken:
                rows.extend(
                    separable_epigraph.separate(
                        master_x,
                        n_vars,
                        n_master,
                        cast(int, master.perspective_row_start),
                        tol=1e-9 if at_incumbent else 1e-6,
                    )
                )
            if broken and not rows:
                first = len(oa_A_rows)
                broken = separable_epigraph.scaled_rows(master_x[:n_vars], evaluator, broken)
                if broken:
                    add_split_row_cuts(master_x[:n_vars], broken)
                    rows.extend(collect_violated_oa_rows(first, master_x))
        elif not at_incumbent or rows:
            rows.extend(collect_split_row_epigraph_rows(master_x))
        if separable is not None and master.separable_start is not None:
            # At an incumbent a term column below its term matters only when the sum it
            # belongs to is violated (or its objective value understated).
            if not at_incumbent or rows or separable.understates(master_x, master.separable_start):
                rows.extend(
                    separable.separate(
                        master_x,
                        n_master,
                        master.separable_start,
                        fractional=not at_incumbent and not finishing[0],
                    )
                )
        return rows

    #: #2302: the verified NLP incumbent, lifted to the master's columns, waiting to
    #: be offered to the in-house tree after the veto that produced it.
    offer_nlp_incumbent = (
        lazy_backend == "simplex" and master_bound_valid and _oa_master_nlp_incumbent_enabled()
    )
    pending_offer: list[Optional[np.ndarray]] = [None]
    #: Whether ``pending_offer`` has been handed to the driver since it was set, so
    #: ``nlp_incumbent_adopted`` counts adopted OFFERS only (the tree can also reach
    #: the same point by its own search, which the shortcut recognises too).
    offer_outstanding = [False]
    nlp_incumbent_offered = [0]
    nlp_incumbent_adopted = [0]

    def _is_pending_offer(master_x: np.ndarray) -> bool:
        """Is ``master_x`` the verified incumbent this separator just offered (#2302)?

        The driver hands it back rounded and clamped, so equality is judged on the
        integers exactly and on the rest to round-off.
        """
        cand = pending_offer[0]
        if cand is None:
            return False
        got = np.asarray(master_x, dtype=np.float64).ravel()
        if got.shape != cand.shape:
            return False
        ints = np.asarray(master.integrality, dtype=bool)
        if not np.array_equal(np.round(got[ints]), np.round(cand[ints])):
            return False
        return bool(np.allclose(got[~ints], cand[~ints], rtol=1e-12, atol=1e-9))

    def incumbent_offer() -> Optional[np.ndarray]:
        cand = pending_offer[0]
        if cand is not None:
            nlp_incumbent_offered[0] += 1
            offer_outstanding[0] = True
        return cand

    def lazy_callback(master_x: np.ndarray) -> list[tuple[np.ndarray, float]]:
        nonlocal nlp_subproblem_count
        if _is_pending_offer(master_x):
            # #2302: our own verified NLP incumbent, handed back by the driver. It
            # is accepted when no OA row (old or new) cuts it; no NLP is re-solved
            # for it. A row that does cut it rejects it like any other point.
            pending_offer[0] = None
            was_offered, offer_outstanding[0] = offer_outstanding[0], False
            mx = np.asarray(master_x, dtype=np.float64)
            rows = collect_new_lazy_cuts(0, mx, at_incumbent=True)
            if not rows and was_offered:
                nlp_incumbent_adopted[0] += 1
            return rows
        x_master = np.asarray(master_x[:n_vars], dtype=np.float64)
        cuts_start = len(oa_A_rows)
        provenance_start = len(cut_provenance.records)
        start = len(oa_A_rows)
        rootsearch_trace = None
        if (
            shot_profile
            and shot_cut_strategy in {"auto", "esh"}
            and interior_point_store is not None
        ):
            assert shot_config is not None
            _esh_added, rootsearch_trace = _add_esh_cuts(
                evaluator,
                x_master,
                n_vars,
                decomp.constraint_senses,
                oa_A_rows,
                oa_b_rows,
                decomp.obj_is_linear,
                decomp.oa_cut_mask,
                decomp.oa_objective_is_convex,
                interior_point_store,
                rootsearch_strategy=shot_config.rootsearch_strategy,
                equality_relaxation=equality_relaxation,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
                incumbent=incumbent,
                incumbent_obj=incumbent_obj,
                hyperplane_max_per_iter=shot_config.hyperplane_max_per_iter,
                hyperplane_selection_factor=shot_config.hyperplane_selection_factor,
            )
        nlp_subproblem_count += 1
        integer_cut_added = False
        fixed_attempt = _solve_fixed_nlp_subproblem_attempt(
            evaluator,
            decomp.lb,
            decomp.ub,
            decomp.int_indices,
            x_master,
            nlp_solver,
            initial_point=x_master,
            max_wall_time=_remaining_wall(t_start, time_limit),
        )
        x_nlp, obj_nlp = fixed_attempt.x, fixed_attempt.objective
        # #1141: the trace used to record every non-success as the single word
        # "failed", which made a genuinely infeasible integer assignment and a
        # subsolver that fell over indistinguishable in the record — and those are
        # different problems with different fixes. Name the outcome instead.
        fixed_nlp_status = _fixed_nlp_status_label(fixed_attempt)
        if x_nlp is not None:
            if obj_nlp is not None:
                obj_before = incumbent_obj
                accept_incumbent(x_nlp, obj_nlp)
                if (
                    offer_nlp_incumbent
                    and incumbent is not None
                    and incumbent_obj is not None
                    and (obj_before is None or incumbent_obj < obj_before)
                ):
                    offer_outstanding[0] = False
                    pending_offer[0] = _extend_master_mip_start(
                        master,
                        n_vars=n_vars,
                        mip_start=incumbent,
                        mip_start_objective=_master_objective_from_evaluator(incumbent_obj),
                    )
                _record_interior_point(
                    x_nlp,
                    "callback_fixed_nlp",
                    {"objective": float(obj_nlp)},
                    require_feasible=True,
                )
            add_oa_cuts_at(x_nlp)
        else:
            if feasibility_cuts:
                x_feas = _solve_feasibility_subproblem(
                    evaluator,
                    decomp.lb,
                    decomp.ub,
                    decomp.int_indices,
                    x_master,
                    nlp_solver,
                    feasibility_norm,
                    max_wall_time=_remaining_wall(t_start, time_limit),
                    constraint_convex_mask=decomp.oa_constraint_mask,
                )
                if x_feas is not None:
                    if separable_epigraph is not None:
                        separable_epigraph.add_point(x_feas)
                    _add_feasibility_cuts(
                        evaluator,
                        x_feas,
                        n_vars,
                        decomp.constraint_senses,
                        oa_A_rows,
                        oa_b_rows,
                        decomp.oa_cut_mask,
                        oa_cut_relaxable=oa_cut_relaxable,
                        cut_provenance=cut_provenance,
                    )
            # #1141 item 4: 7 of 172 integer assignments were re-proposed on
            # `portfol_classical050_1`, one of them six times, because an OA cut
            # excludes the *point* it was taken at, not the *assignment* -- with a
            # linear objective and no epigraph there is nothing forcing the master
            # away from the same integer point at a different continuous one. A
            # no-good cut is what excludes the assignment, and it is sound exactly
            # when the assignment is PROVEN infeasible (see
            # `_assignment_proven_infeasible`; "the NLP returned nothing" is not a
            # proof and must never be treated as one).
            proven_infeasible = _oa_infeasible_nogood and _assignment_proven_infeasible(
                fixed_attempt, evaluator, decomp.oa_constraint_mask
            )
            # #2773: an EXACT proof needs no flag. §25.7 rejected the no-good because
            # a local NLP verdict is not a proof; an exact rational interval
            # enclosure of a row over the fixed-integer box that misses the row's
            # feasible side is one (`assignment_proven_infeasible`). Measured on
            # #2773's `x**2 <= 8192 (1 - b)`: at `b = 1` the master LP holds
            # `b = 1 - 4.7e-10` under its tolerance, the cut at the fixed NLP's exit
            # point never separates it, and the solve ran to its time limit once the
            # verifier stopped accepting the `b = 1` point.
            if not proven_infeasible and _assignment_exactly_infeasible(model, decomp, x_master):
                proven_infeasible = True
                exact_infeasible_count[0] += 1
            if proven_infeasible:
                proven_infeasible_count[0] += 1
            if (add_no_good_cuts or proven_infeasible) and (
                not decomp.general_integer_indices or integer_binary_expansion is not None
            ):
                integer_cut_added = _add_no_good_cut(
                    x_master,
                    decomp.binary_indices,
                    oa_A_rows,
                    oa_b_rows,
                    n_vars,
                    oa_cut_relaxable=oa_cut_relaxable,
                    integer_binary_expansion=integer_binary_expansion,
                    cut_provenance=cut_provenance,
                )
                if integer_cut_added and not proven_infeasible:
                    heuristic_nogood_cuts[0] += 1
            add_oa_cuts_at(x_master)

        rows = collect_new_lazy_cuts(
            start, np.asarray(master_x, dtype=np.float64), at_incumbent=True
        )
        if rows and not integer_cut_added and _within_soc_outer(x_master, x_nlp, obj_nlp):
            # #2059: the point violates only rows the norm-ball outer approximation
            # already bounds (to 1/cos(pi/2**(nu+1)) per tower level), so a tangent
            # there refines nothing the certificate needs; rejecting it costs a full
            # HiGHS rebuild. Accepting it keeps the tree. Sound: the master is still
            # a relaxation whatever HiGHS keeps as its incumbent, and this driver's
            # incumbent is only ever a verified NLP point (``accept_incumbent``).
            # The rows are deferred, not dropped: they join the next rejection.
            soc_outer_accepted[0] += 1
            soc_deferred_rows.extend(rows)
            soc_deferred_counts["held"] += len(rows)
            rows = []
        elif rows:
            rows = _flush_deferred(rows)
        _record_callback_event(
            context="mipsol",
            cuts_start=cuts_start,
            provenance_start=provenance_start,
            cuts_returned=len(rows),
            fixed_nlp_status=fixed_nlp_status,
            rootsearch_trace=rootsearch_trace,
            integer_cut_added=integer_cut_added,
        )
        return rows

    #: Pool rows taken at fractional master points (#2895).
    fractional_rows: set[int] = set()

    def node_callback(master_x: np.ndarray) -> list[tuple[np.ndarray, float]]:
        full_master_x = np.asarray(master_x, dtype=np.float64)
        x_master = full_master_x[:n_vars]
        cuts_start = len(oa_A_rows)
        provenance_start = len(cut_provenance.records)
        start = len(oa_A_rows)
        _add_ecp_cuts(
            evaluator,
            x_master,
            n_vars,
            decomp.constraint_senses,
            oa_A_rows,
            oa_b_rows,
            sum_obj_is_linear,
            sum_cut_mask,
            decomp.oa_objective_is_convex,
            equality_relaxation=equality_relaxation,
            oa_cut_relaxable=oa_cut_relaxable,
            cut_provenance=cut_provenance,
        )
        fractional_rows.update(range(start, len(oa_A_rows)))
        rows = _flush_deferred(collect_new_lazy_cuts(start, full_master_x))
        _record_callback_event(
            context="mipnode",
            cuts_start=cuts_start,
            provenance_start=provenance_start,
            cuts_returned=len(rows),
        )
        return rows

    solve_milp_with_lazy_cuts: Callable[..., MILPResult]
    if lazy_backend == "gurobi":
        from discopt.solvers.gurobi import (
            solve_milp_with_lazy_cuts as solve_milp_with_lazy_cuts,
        )
    elif lazy_backend == "highs":
        from discopt.solvers.milp_highs import (
            solve_milp_with_lazy_cuts as solve_milp_with_lazy_cuts,
        )
    else:
        from discopt.solvers.milp_simplex import (
            solve_milp_with_lazy_cuts as solve_milp_with_lazy_cuts,
        )

    root_lp_stats: dict[str, object] = {"ran": False}
    if (
        lazy_backend == "simplex"
        and not shot_profile
        and not add_slack
        and master_bound_valid
        and _oa_node_cuts_enabled()
        and _oa_root_lp_rounds_enabled()
    ):
        from discopt.solver_tuning import deterministic_active as _deterministic
        from discopt.solvers.oa_root_lp import run_root_lp_rounds

        oa_first = len(oa_A_rows)
        persp_first = 0 if perspective_epigraph is None else len(perspective_epigraph.rows)
        split_first = (
            (0, 0)
            if perspective_row_epigraph is None
            else (len(perspective_row_epigraph.rem), len(perspective_row_epigraph._d))
        )
        sep_first = 0 if separable is None else len(separable.pool_term)

        def _root_separate(x: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
            out = []
            for row, rhs in node_callback(x):
                cols = np.flatnonzero(row)
                out.append((cols, row[cols], float(rhs)))
            return out

        root_left = max(t_start + float(time_limit) - time.perf_counter(), 0.0)
        root = run_root_lp_rounds(
            master,
            _root_separate,
            max_rounds=_ROOT_LP_MAX_ROUNDS,
            max_stalls=_ROOT_LP_MAX_STALLS,
            deadline=(
                None
                if _deterministic()
                else time.perf_counter() + min(_ROOT_LP_SHARE * root_left, _ROOT_LP_CEILING_S)
            ),
        )
        # Keep the rows active at the last LP optimum. A loop that moved the LP by less
        # than ``_ROOT_LP_MIN_GAIN`` keeps none and leaves the master as it was built.
        adopted = root.gain > _ROOT_LP_MIN_GAIN
        at = root.x if adopted else None
        root_kept = 0
        for idx in range(len(oa_A_rows) - 1, oa_first - 1, -1):
            cols, vals = _master_row_entries(
                oa_A_rows[idx],
                n_vars=n_vars,
                n_master=len(master.c),
                use_objective_epigraph=master.use_objective_epigraph,
                slack_index=None,
                relaxable=False,
                integer_binary_expansion=master.integer_binary_expansion,
                integer_binary_start=master.integer_binary_start,
            )
            rhs_i = float(oa_b_rows[idx])
            if separable is not None and master.separable_start is not None:
                cols, vals, rhs_i = separable.without_eta(cols, vals, rhs_i, master.separable_start)
            if at is not None and float(vals @ at[cols]) >= rhs_i - 1e-6 * max(1.0, abs(rhs_i)):
                root_kept += 1
                continue
            del oa_A_rows[idx], oa_b_rows[idx], oa_cut_relaxable[idx]
        fractional_rows.clear()
        if perspective_epigraph is not None and master.perspective_start is not None:
            perspective_epigraph.drain_pending()
            slack = (
                np.full(len(perspective_epigraph.rows), -np.inf)
                if at is None
                else perspective_epigraph.violations(at, perspective_start=master.perspective_start)
            )
            perspective_epigraph.dormant.update(
                k for k in np.flatnonzero(slack < -1e-6).tolist() if k >= persp_first
            )
        if perspective_row_epigraph is not None and master.perspective_row_start is not None:
            perspective_row_epigraph.rest(at, master.perspective_row_start, split_first)
        if separable is not None and master.separable_start is not None:
            separable.rest(at, master.separable_start, sep_first)
        master = _master_from_pool()
        n_oa_rows_in_master = len(oa_A_rows)
        if perspective_epigraph is not None:
            perspective_rows_emitted.clear()
            perspective_rows_emitted.update(
                set(range(len(perspective_epigraph.rows))) - perspective_epigraph.dormant
            )
        root_lp_stats = {
            "ran": True,
            "adopted": adopted,
            "rounds": root.rounds,
            "exit": root.exit,
            "rows": root.rows,
            "aggregate_kept": root_kept,
            "first": root.first_value,
            "last": root.last_value,
            "wall_s": round(root.wall_s, 3),
        }
        logger.info("LP/NLP BB root LP rounds (#2895): %s", root_lp_stats)

    if offer_nlp_incumbent:
        lazy_kwargs_offer: dict[str, object] = {"incumbent_callback": incumbent_offer}
    else:
        lazy_kwargs_offer = {}

    # #2432: the no-incumbent master-point primal phase (default on). Armed here;
    # it runs only if the tree reaches ``_MASTER_PRIMAL_TRIGGER_NODES`` with no
    # incumbent (see the check-in below and the restart after the master call).
    master_primal_armed = (
        lazy_backend == "simplex" and incumbent is None and _lp_nlp_bb_master_primal_enabled()
    )
    master_primal_stats: dict[str, object] = {"enabled": master_primal_armed, "triggered": False}
    master_primal_fired = [False]

    master_mip_start = None
    if shot_profile and incumbent is not None:
        master_mip_start = _extend_master_mip_start(
            master,
            n_vars=n_vars,
            mip_start=incumbent,
            mip_start_objective=_master_objective_from_evaluator(incumbent_obj),
        )

    hook_calls = [0]
    #: The internal-sense dual bound that closed the gap, once one does.
    converged_at: list[Optional[float]] = [None]
    #: How many check-ins carried a usable dual bound. Zero means the early exit
    #: never had anything to judge, which is NOT the same as "it judged and said
    #: keep going" (CLAUDE.md §6); it is exported in ``callback_stats``.
    bound_observations = [0]
    #: The gap was *seen* to meet tolerance at some check-in. Strictly weaker than
    #: ``converged_at``, which additionally means the observation stopped the
    #: master. A master that converges inside its final tree is only ever the
    #: former: by then the separator has fallen silent, so no restart remains to
    #: carry a check-in and there is nothing left to cut short.
    converged_observed = [False]
    # #2470: the hook is shown the bound of the tree the check-in is in, NOT the
    # best bound across trees. A restarted tree (a lazy-row restart, or the #2432
    # master-point restart) starts again from its own root, so the hook sees the
    # bound fall back (``fo9``: 6.67 at 5.2 s, then 2.62 at 17.7 s). Showing the
    # running best instead was tried and falsified: the progress guard then read a
    # restarted tree's catch-up as a flat bound and handed over just before the
    # tree certified (``rsyn0830m`` at 30 s: certified at 17.5 s, 3/3 runs, with the
    # per-tree bound; handed over at 16.8 s, 3/3 runs, with the running best). The
    # guard judges whether the search is still moving, and the current tree is the
    # search. performance-plan.md §136.

    def _master_bound_internal(raw) -> Optional[float]:
        """The master's dual bound in the internal minimization sense, or None."""
        # A heuristic no-good cut (an assignment excluded because its fixed NLP
        # failed, not because it was proven infeasible) makes the master a
        # relaxation of a *restricted* problem: its bound is no longer a proof
        # (#2432). The count only grows, so a check-in after one is never certifying.
        if (
            not master_bound_valid
            or heuristic_nogood_cuts[0] > 0
            or raw is None
            or not np.isfinite(float(raw))
        ):
            return None
        value = float(raw)
        if decomp.obj_is_linear and decomp.obj_coeffs is not None:
            value += float(decomp.obj_coeffs[1])
        return value

    def callback_terminate(snapshot: dict[str, object]) -> Union[bool, str]:
        # The post-loop check-in: the master has already stopped on its own, so
        # this one only *observes*. It must not claim the wall, must not stop
        # anything, and must not consult the caller's hook -- asking a user hook
        # whether to terminate a master that has already terminated would be a
        # question with no meaning.
        is_final = snapshot.get("context") == "final"
        if not is_final and (time.perf_counter() - t_start) >= float(time_limit):
            return True
        lb = _master_bound_internal(snapshot.get("dual_bound"))
        ub = incumbent_obj
        if lb is not None and ub is not None:
            bound_observations[0] += 1
            if _compute_gap(lb, ub) <= gap_tolerance:
                # The master's running dual bound has met the NLP incumbent, which
                # is the same certificate this driver tests for after the master
                # returns -- just read at the moment it becomes true rather than
                # whenever the separator happens to run dry. The bound is valid:
                # the master is a relaxation of the MINLP (its cuts are supporting
                # hyperplanes of convex functions, and ``master_bound_valid`` is
                # what says so), and a MIP tree's dual bound is a valid bound on
                # its own optimum at every instant of the search, interrupted or
                # not. Without this the loop runs past its own certificate:
                # ``rsyn0820m02m`` had bound 1092.1600 against incumbent 1092.0911
                # -- gap 6.3e-5, inside the 1e-4 default -- at 5.1 s of a 60 s
                # limit, then rebuilt its tree five more times and was reported
                # ``feasible`` at the wall (measured 2026-08-29).
                converged_observed[0] = True
                if is_final:
                    # Seen, but nothing was cut short: the master had already
                    # finished. Recording this as an early exit would be a false
                    # claim about why the solve ended (CLAUDE.md §1).
                    return False
                converged_at[0] = lb if converged_at[0] is None else max(converged_at[0], lb)
                return True
        if is_final or hook is None:
            return False
        context: dict[str, object] = {
            "event": "termination",
            "elapsed": float(time.perf_counter() - t_start),
            "is_minimization": bool(obj_sign > 0),
            "current_dual_bound": None if lb is None else obj_sign * lb,
            "current_primal_bound": None if ub is None else obj_sign * ub,
            "relative_gap": _compute_gap(lb, ub) if lb is not None and ub is not None else None,
            "absolute_gap": (None if lb is None or ub is None else abs(ub - lb)),
            "incumbent_objective": None if ub is None else obj_sign * ub,
            "n_vars": int(n_vars),
            "n_constraints": int(n_cons),
            "restarts": int(cast(int, snapshot.get("restarts", 0) or 0)),
            "lazy_cuts": int(cast(int, snapshot.get("lazy_cuts", 0) or 0)),
            # #2470: the master that is running, after the #2237 SOC move to HiGHS.
            # A budget decision differs by master: the HiGHS one needs time after
            # the tree for its #1634 presolve-free cross-check, the in-house one
            # does not.
            "milp_backend": str(lazy_backend),
            # #2470: the current tree's processed and open node counts, where the
            # master reports them (the in-house one does; ``None`` otherwise).
            "nodes": snapshot.get("nodes"),
            "open_nodes": snapshot.get("open_nodes"),
        }
        hook_calls[0] += 1
        try:
            raw = hook(context)
        except Exception as exc:  # never swallowed (CLAUDE.md §7)
            raise RuntimeError(f"termination_hook failed during LP/NLP BB solve: {exc}") from exc
        # #1658 review B2: a hook stop hands the rest of the budget to the caller
        # (the #1066 guard's fallback), so the master must not spend it on its
        # #1634 cross-solve; see ``milp_highs.solve_milp_with_lazy_cuts``.
        return "abandon" if _validate_external_termination(raw) else False

    lazy_kwargs: dict[str, object] = dict(
        c=master.c,
        A_ub=master.A_ub,
        b_ub=master.b_ub,
        A_eq=master.A_eq,
        b_eq=master.b_eq,
        bounds=master.bounds,
        integrality=master.integrality,
        time_limit=remaining,
        gap_tolerance=gap_tolerance,
        lazy_callback=lazy_callback,
        mip_start=master_mip_start,
        **lazy_kwargs_offer,
    )
    master_rounds_stats: dict[str, object] = {}
    if separable_epigraph is not None:
        master_rounds_stats = _run_master_rounds(
            lazy_kwargs,
            lazy_callback,
            mip_start=lambda: (
                None
                if incumbent is None
                else _extend_master_mip_start(
                    master,
                    n_vars=n_vars,
                    mip_start=incumbent,
                    mip_start_objective=_master_objective_from_evaluator(incumbent_obj),
                )
            ),
            closed=lambda value: (
                incumbent_obj is not None
                and (lb := _master_bound_internal(value)) is not None
                and _compute_gap(lb, incumbent_obj) <= gap_tolerance
            ),
            pending=lambda: separable_epigraph.pending(
                len(master.c), cast(int, master.perspective_row_start)
            ),
            use_highs=highs_available(),
            deadline=share_deadline(_MASTER_ROUNDS_SHARE),
        )
        logger.info("LP/NLP BB master rounds (#2892): %s", master_rounds_stats)
        master.A_ub = cast(sp.csr_matrix, lazy_kwargs["A_ub"])
        master.b_ub = cast(np.ndarray, lazy_kwargs["b_ub"])
        lazy_kwargs["time_limit"] = max(float(time_limit) - (time.perf_counter() - t_start), 0.0)
        if incumbent is not None:
            lazy_kwargs["mip_start"] = _extend_master_mip_start(
                master,
                n_vars=n_vars,
                mip_start=incumbent,
                mip_start_objective=_master_objective_from_evaluator(incumbent_obj),
            )
    # All three masters now carry the progress check-in; only the fractional-node
    # hook is backend-specific.
    lazy_kwargs["terminate_callback"] = callback_terminate
    if lazy_backend == "highs" and _highs_master_lp_cuts_enabled() and _oa_node_cuts_enabled():
        # #2013: HiGHS has no fractional-node hook; separate the same ECP rows at
        # the master's LP relaxation before each tree instead.
        lazy_kwargs["node_callback"] = node_callback
        lazy_kwargs["node_lp_rounds"] = _highs_master_lp_cut_rounds()
        lazy_kwargs["node_hook_cut_cap"] = node_cut_cap
    highs_no_submip = lazy_backend == "highs" and _highs_master_no_submip()
    if highs_no_submip:
        lazy_kwargs["highs_options"] = dict(_HIGHS_MASTER_NO_SUBMIP_OPTIONS)
    if soc_outer is not None and decomp.obj_is_linear:
        # #2059: HiGHS measures its gap against its own incumbent, which may be a
        # point accepted by ``_within_soc_outer``. Such a point's value is within
        # ``_SOC_OUTER_ACCEPT_GAP_SHARE * gap_tolerance`` of a verified NLP value
        # (the acceptance test), so stopping the tree at the remaining share keeps
        # the bound within ``gap_tolerance`` of the verified incumbent whatever the
        # approximation error is. Measured before this split, with the tree at
        # ``gap_tolerance``: bound -0.0947726 against -0.0947601 (1.3e-4).
        lazy_kwargs["gap_tolerance"] = gap_tolerance * (1.0 - _SOC_OUTER_ACCEPT_GAP_SHARE)
    if lazy_backend == "highs":
        # #2059: an abandoned master may spend a share of the remaining budget on
        # the #1634 cross-solve that confirms its bound (0 = withdraw, as before).
        abandon_share = _route_abandon_cross_check_fraction()
        if abandon_share > 0.0:
            lazy_kwargs["abandon_cross_check_fraction"] = abandon_share
        if _lp_nlp_bb_independent_confirm_enabled():
            # #2069: a HiGHS master verdict this driver would certify on -- a bound
            # that closes the gap to the NLP incumbent, or infeasibility -- is
            # re-derived by the in-house engine before it is returned; both HiGHS
            # configurations of the #1634 cross-check can be wrong together. A bound
            # ABOVE the incumbent is provably wrong somewhere (the inversion guard
            # below would discard it); it is sent too, because the engine's bound
            # can replace it with one that certifies.
            def _would_certify(raw_bound: float) -> bool:
                lb = _master_bound_internal(raw_bound)
                if lb is None or incumbent_obj is None:
                    return False
                return lb >= incumbent_obj or _compute_gap(lb, incumbent_obj) <= gap_tolerance

            lazy_kwargs["confirm_bound_if"] = _would_certify
    if lazy_backend == "simplex" and master_bound_valid and _oa_master_relax_cut_noise_enabled():
        # #2223: the cut rows' gradient-noise entries may be relaxed past the
        # absolute cap; see ``_oa_master_relax_cut_noise_enabled``.
        lazy_kwargs["relaxable_ub_rows"] = _oa_cut_row_mask(
            master, decomp.linear_senses, n_oa_rows_in_master
        )
    if lazy_backend == "gurobi":
        lazy_kwargs["node_callback"] = node_callback if shot_profile else None
    elif lazy_backend == "simplex":
        # #1141: the in-house driver now has a fractional-node hook, so the ECP
        # cuts that used to require Gurobi's MIPNODE run here too. This is the
        # capability the issue measured as missing: without it every node either
        # pays a full NLP (38.9 ms/node against SCIP's 3.0) or gets a relaxation
        # that ignores the nonlinear constraint. The SHOT profile *needs* it (its
        # hyperplane strategy is defined at fractional points), so it is wired
        # unconditionally there; for the plain convex path it is a bound-CHANGING
        # knob and ships behind ``DISCOPT_OA_NODE_CUTS`` (CLAUDE.md §5 regime 2).
        #
        # Its check-in is the driver's per-iteration checkpoint (#1141). Until
        # that was wired, `termination_hook` was REFUSED here, so the #1066 route
        # progress guard raised on every routed solve and the convex-MINLP route
        # fell all the way back to the spatial path.
        if shot_profile or _oa_node_cuts_enabled():
            lazy_kwargs["node_callback"] = node_callback
            lazy_kwargs["node_hook_rounds"] = _oa_node_cut_rounds()
            lazy_kwargs["node_hook_cut_cap"] = node_cut_cap
        # #2415: the master's dual pricing is a per-seam choice (Devex by default).
        master_pricing = _oa_master_dual_pricing()
        if master_pricing is not None:
            lazy_kwargs["dual_pricing"] = master_pricing
    # "highs" checks in at every restart and, between them, on an interval. That
    # is what lets a caller budget this method by progress (#1066) -- and, hook or
    # no hook, what lets a driver notice its own certificate the moment the bound
    # meets the incumbent instead of at whatever later instant the separator runs
    # dry.
    # #2470: the HiGHS primal phase (see ``_lp_nlp_bb_highs_primal_phase_enabled``).
    # Armed here; it fires at the check-in where the in-house tree has run
    # ``_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE`` of the budget without closing the gap,
    # and replaces the #2432 no-incumbent phase's trigger while armed.
    # Off under ``deterministic``: its trigger and budget are wall-clock (#912
    # residuals), and the #2432 phase it replaces is armed by a node count.
    from discopt.solver_tuning import deterministic_active

    highs_phase_armed = (
        lazy_backend == "simplex"
        and not shot_profile
        and _lp_nlp_bb_highs_primal_phase_enabled()
        and highs_available()
        and not deterministic_active()
    )
    highs_phase_stats: dict[str, object] = {"enabled": highs_phase_armed, "ran": False}
    highs_phase_fired = [False]
    # #2721: without the phase, stop restarting where the phase would have stopped it
    # (wired below, around the final terminate callback).
    late_restart_gate_armed = (
        not highs_phase_armed
        and lazy_backend == "simplex"
        and not shot_profile
        and time_limit is not None
        and math.isfinite(float(time_limit))
        and _lp_nlp_bb_late_restart_gate_enabled()
        and not deterministic_active()
    )
    # #2881: with the HiGHS phase armed, the #2432 phase does not interrupt the tree.
    # It is the fallback, run from the same check-in when HiGHS finds no point.
    master_primal_fallback = highs_phase_armed and master_primal_armed
    if highs_phase_armed:
        master_primal_armed = False
        master_primal_stats["enabled"] = False
        master_primal_stats["fallback_enabled"] = master_primal_fallback
        phase_route_terminate = callback_terminate
        # The master as the tree starts it; the phase re-separates whatever rows
        # the tree has gathered since.
        phase_data = dict(lazy_kwargs)
        # The phase's incumbent reaches the running tree through the #2302 offer,
        # asked at every batch boundary while the phase is armed, so the tree keeps
        # its frontier, rows and bound (a restart here cost ``m7`` its certificate).
        if offer_nlp_incumbent:
            lazy_kwargs["incumbent_at_checkin"] = True
        # A #2223 restart exists because the first tree is built before any OA row
        # does; one after the phase discards a tree that has run a fifth of the
        # budget. Measured on ``m7`` (30 s): with the phase and restarts on, 0/1
        # certified (the first veto after the phase restarted a 2,679-node tree);
        # with restarts off after the phase, certified at 19.6 s.
        lazy_kwargs["restart_allowed"] = lambda: not highs_phase_fired[0]

        def _run_phase_in_tree(snapshot: dict[str, object]) -> None:
            highs_phase_stats["trigger_s"] = round(time.perf_counter() - t_start, 3)
            highs_phase_stats["first_tree_nodes"] = int(cast(int, snapshot.get("nodes") or 0))
            highs_phase_stats["incumbent_before"] = incumbent_obj
            budget = _HIGHS_PRIMAL_PHASE_SHARE * max(
                float(time_limit) - (time.perf_counter() - t_start), 0.0
            )
            data = dict(phase_data)
            data["mip_start"] = (
                None
                if incumbent is None
                else _extend_master_mip_start(
                    master,
                    n_vars=n_vars,
                    mip_start=incumbent,
                    mip_start_objective=_master_objective_from_evaluator(incumbent_obj),
                )
            )
            # The options the route gives a HiGHS master (#2013 master-LP ECP rows;
            # without them the phase's point on m7_ar5_1 was 200.46 against the
            # HiGHS route's 106.46).
            phase_highs_kwargs: dict[str, Any] = {}
            if _highs_master_lp_cuts_enabled() and _oa_node_cuts_enabled():
                phase_highs_kwargs.update(
                    node_callback=node_callback,
                    node_lp_rounds=_highs_master_lp_cut_rounds(),
                    node_hook_cut_cap=node_cut_cap,
                )
            if _highs_master_no_submip():
                phase_highs_kwargs["highs_options"] = dict(_HIGHS_MASTER_NO_SUBMIP_OPTIONS)
            ran_stats, phase_rows, _res = _run_highs_primal_phase(
                data, lazy_callback, budget=budget, highs_kwargs=phase_highs_kwargs
            )
            # The phase's bound is dropped inside ``_run_highs_primal_phase``; its
            # rows reach the tree only as the separator re-derives them.
            highs_phase_stats.update(ran_stats)
            highs_phase_stats["incumbent_after"] = incumbent_obj
            if master_primal_fallback and incumbent is None:
                # #2881: HiGHS rebuilds its tree after every veto, so a slice spent on
                # one or two infeasible assignments ends empty and nothing else on this
                # route looks for a point (``fo7``: 2 vetoed points in 6.3 s, then none
                # for the rest of the budget; this phase finds one in ~1 s). The point
                # reaches the running tree through the #2302 offer, as HiGHS's does.
                elapsed = time.perf_counter() - t_start
                share = _MASTER_PRIMAL_FALLBACK_SHARE * max(1.0 - elapsed / float(time_limit), 0.0)
                master_primal_stats["trigger_s"] = round(elapsed, 3)
                master_primal_stats["first_tree_nodes"] = highs_phase_stats["first_tree_nodes"]
                master_primal_stats.update(
                    _run_master_point_primal(
                        master,
                        lazy_callback,
                        has_incumbent=lambda: incumbent is not None,
                        deadline=time.perf_counter() + share * float(time_limit),
                        known_rows=phase_rows,
                    )
                )
                master_primal_stats["triggered"] = True
            highs_phase_stats["offer_pending"] = pending_offer[0] is not None

        def _terminate_or_phase(snapshot: dict[str, object]) -> Union[bool, str]:
            verdict = phase_route_terminate(snapshot)
            if verdict or snapshot.get("context") == "final" or highs_phase_fired[0]:
                return verdict
            if time.perf_counter() - t_start >= _HIGHS_PRIMAL_PHASE_TRIGGER_SHARE * float(
                time_limit
            ):
                highs_phase_fired[0] = True
                _run_phase_in_tree(snapshot)
            return False

        lazy_kwargs["terminate_callback"] = _terminate_or_phase
    if master_primal_armed:
        route_terminate = callback_terminate

        def _terminate_or_trigger(snapshot: dict[str, object]) -> Union[bool, str]:
            verdict = route_terminate(snapshot)
            if verdict or snapshot.get("context") == "final":
                return verdict
            nodes = snapshot.get("nodes")
            if (
                incumbent is None
                and nodes is not None
                and int(cast(int, nodes)) >= _MASTER_PRIMAL_TRIGGER_NODES
                and time.perf_counter() - t_start
                <= _MASTER_PRIMAL_TRIGGER_LATEST_SHARE * float(time_limit)
            ):
                master_primal_fired[0] = True
                return True
            return False

        lazy_kwargs["terminate_callback"] = _terminate_or_trigger
    if late_restart_gate_armed:
        # #2721: the phase's own trigger without the phase. The first check-in after
        # ``_HIGHS_PRIMAL_PHASE_TRIGGER_SHARE`` of the budget closes restarts, as
        # ``_terminate_or_phase`` does when the phase fires. A wall-clock test inside
        # ``restart_allowed`` instead also refused restarts the phase lets through
        # between check-ins, and cost ``ndcc13persp`` its certificate 3/3 (it
        # certifies in 568 nodes with the phase and without the gate).
        gate_inner_terminate = cast(
            Callable[[dict[str, object]], Union[bool, str]], lazy_kwargs["terminate_callback"]
        )
        gate_limit = float(cast(float, time_limit))
        late_restart_gate_closed = [False]

        def _terminate_or_close_restarts(snapshot: dict[str, object]) -> Union[bool, str]:
            verdict = gate_inner_terminate(snapshot)
            if verdict or snapshot.get("context") == "final" or late_restart_gate_closed[0]:
                return verdict
            if time.perf_counter() - t_start >= _HIGHS_PRIMAL_PHASE_TRIGGER_SHARE * gate_limit:
                late_restart_gate_closed[0] = True
            return verdict

        lazy_kwargs["terminate_callback"] = _terminate_or_close_restarts
        lazy_kwargs["restart_allowed"] = lambda: not late_restart_gate_closed[0]
    # #2895: past a node count the tree hands its master to plain MILP rounds.
    plain_finish_armed = (
        lazy_backend == "simplex"
        and not shot_profile
        and master_bound_valid
        and not add_no_good_cuts
        # Off under ``deterministic``: the latest start and the NLP reserve are clocks.
        and not deterministic_active()
        and _lp_nlp_bb_plain_finish_enabled()
    )
    # A master whose nonlinear part is all univariate terms with their own columns starts
    # the rounds at once: a round's tangents then hold for every combination of points,
    # so a few rounds close it (slay, batchs, squfl), while the lazy tree pays a fixed
    # NLP per integer point. The columns are the separable block's, or the perspective
    # block's when its terms are the only nonlinear part and the root rounds showed that
    # their tangents carry the bound.
    perspective_master = (
        perspective_epigraph is not None
        and not decomp.nonlinear_indices
        and bool(root_lp_stats.get("adopted"))
    )
    separable_master = perspective_master or (
        separable is not None
        and separable.carries(decomp.nonlinear_indices, objective=not decomp.obj_is_linear)
    )
    plain_finish_fired = [False]
    finish_first_bound: list[Optional[float]] = [None]
    resumed_run: Optional["MILPResult"] = None
    plain_finish_stats: dict[str, object] = {"enabled": plain_finish_armed, "ran": False}
    if plain_finish_armed:
        finish_inner_terminate = cast(
            Callable[[dict[str, object]], Union[bool, str]], lazy_kwargs["terminate_callback"]
        )

        def _terminate_or_finish(snapshot: dict[str, object]) -> Union[bool, str]:
            nodes = snapshot.get("nodes")
            bound = _master_bound_internal(snapshot.get("dual_bound"))
            if bound is not None and math.isfinite(bound) and finish_first_bound[0] is None:
                finish_first_bound[0] = bound
            if (
                snapshot.get("context") != "final"
                and nodes is not None
                and int(cast(int, nodes)) >= _PLAIN_FINISH_TRIGGER_NODES
                and time.perf_counter() - t_start
                <= _PLAIN_FINISH_TRIGGER_LATEST_SHARE * float(time_limit)
            ):
                declined = _plain_finish_declined(
                    first_bound=-math.inf
                    if finish_first_bound[0] is None
                    else finish_first_bound[0],
                    bound=-math.inf if bound is None else bound,
                    incumbent=incumbent_obj if incumbent is not None else None,
                    nodes=int(cast(int, nodes)),
                    point_rows=len(oa_A_rows) - len(fractional_rows),
                )
                plain_finish_stats["declined"] = declined
                if declined is None:
                    # The route's own check-in first: a closed gap ends the solve here.
                    verdict = callback_terminate(snapshot)
                    plain_finish_fired[0] = not verdict
                    return True
            return finish_inner_terminate(snapshot)

        lazy_kwargs["terminate_callback"] = _terminate_or_finish
    if plain_finish_armed and separable_master:
        # No lazy tree first: its root alone took 11 of 60 s on ``netmod_dol2``.
        from discopt.solvers import MILPResult, SolveStatus

        plain_finish_fired[0] = True
        master_result = MILPResult(status=SolveStatus.ITERATION_LIMIT, bound=None)
    else:
        master_result = solve_milp_with_lazy_cuts(**lazy_kwargs)  # type: ignore[arg-type]
    if plain_finish_fired[0]:
        plain_finish_stats["trigger_s"] = round(time.perf_counter() - t_start, 3)
        plain_finish_stats["first_tree_nodes"] = int(master_result.node_count or 0)
        first_bound = (
            float(master_result.bound)
            if master_result.bound is not None and math.isfinite(master_result.bound)
            else -math.inf
        )

        finishing[0] = True
        in_tree_terms = separable is not None and _oa_in_tree_terms_enabled()
        plain_finish_stats["in_tree_terms"] = in_tree_terms
        if perspective_master and perspective_epigraph is not None:
            from discopt._relax.perspective import semicontinuous_upper_bounds

            plain_finish_stats["perspective_grid"] = perspective_epigraph.add_grid(
                _PLAIN_FINISH_PERSPECTIVE_GRID, semicontinuous_upper_bounds(model, decomp.ub)
            )

        def _finish_row_count() -> int:
            return len(oa_A_rows) + (0 if separable is None else separable.offered)

        def _offer_master_point(master_x: np.ndarray) -> None:
            """The engine's point itself, when it beats the fixed NLP's: it satisfies the
            convex terms already, and an interior point solve of its assignment can end a
            little above it (1.2500129 against 1.25)."""
            x = np.asarray(master_x[:n_vars], dtype=np.float64).copy()
            x[decomp.int_indices] = np.round(x[decomp.int_indices])
            obj = float(evaluator.evaluate_objective(x))
            if not math.isfinite(obj) or (incumbent_obj is not None and obj >= incumbent_obj):
                return
            # Checked first: ``accept_incumbent`` keeps a refused point for later repair.
            if _exit_verified_incumbent(model, x, obj, obj_sign, warn=False)[2] is None:
                accept_incumbent(x, obj)

        def _finish_separate(master_x: np.ndarray) -> bool:
            before = _finish_row_count()
            if separable is not None:
                separable.add_midpoints(master_x)
            pending_offer[0] = None
            lazy_callback(master_x)
            node_callback(master_x)
            pending_offer[0] = None
            if in_tree_terms:
                _offer_master_point(master_x)
            return _finish_row_count() > before

        def _finish_linearize(master_x: np.ndarray) -> bool:
            before = _finish_row_count()
            node_callback(master_x)
            return _finish_row_count() > before

        def _finish_checkin(best: float, nodes: int) -> bool:
            best = max(best, first_bound)
            return bool(
                callback_terminate(
                    {"dual_bound": best if math.isfinite(best) else None, "nodes": nodes}
                )
            )

        def _finish_start(data: _MasterMILPData) -> Optional[np.ndarray]:
            if incumbent is None:
                return None
            return _extend_master_mip_start(
                data,
                n_vars=n_vars,
                mip_start=incumbent,
                mip_start_objective=_master_objective_from_evaluator(incumbent_obj),
            )

        # The tree's fractional-point rows stay behind: hundreds of rows that slow every
        # node LP. Measured (60 s, one thread): with them ``fo7_ar25_1`` ends at bound
        # 18.17, without 21.53; ``m7_ar5_1`` certifies in 50.3 s, without in 21.9 s.
        tree_fractional = frozenset(fractional_rows)
        if separable is not None:
            separable.rest_fractional()
            open_terms = separable.open_terms()
            if 0 < open_terms.size <= _PLAIN_FINISH_RANGED_TERMS:
                from discopt.solvers.oa_root_lp import argument_ranges

                separable.set_ranges(
                    open_terms,
                    *argument_ranges(
                        master,
                        separable.A[open_terms],
                        separable.const[open_terms],
                        deadline=t_start + float(time_limit),
                    ),
                )
            is_binary = np.zeros(n_vars, dtype=bool)
            is_binary[np.asarray(decomp.binary_indices, dtype=np.intp)] = True
            plain_finish_stats["focused"] = separable.focus(decomp.lb, decomp.ub, is_binary)
            # The optimum's size, from both sides: an early incumbent alone can be near 0.
            scale = max(
                abs(v)
                for v in (
                    0.0,
                    cast(Optional[float], root_lp_stats.get("last")),
                    incumbent_obj if incumbent is not None else None,
                )
                if v is not None and math.isfinite(v)
            )
            target = 0.5 * gap_tolerance * scale
            plain_finish_stats["grid"] = separable.add_grid(
                _PLAIN_FINISH_GRID,
                target=0.0 if in_tree_terms else target,
                in_rows=_PLAIN_FINISH_ROW_GRID if in_tree_terms else None,
            )
        n_linear_ub = sum(1 for sense in decomp.linear_senses if sense in ("<=", ">="))

        def _derived_rows(built: "_MasterMILPData") -> np.ndarray:
            """Every row the route wrote itself; its points go through the fixed NLP."""
            n_ub = 0 if built.A_ub is None else int(built.A_ub.shape[0])
            return np.arange(n_ub) >= n_linear_ub

        def _engine_terms(built: "_MasterMILPData") -> dict[str, Any]:
            assert separable is not None and built.separable_start is not None
            return separable.engine_terms(built.separable_start)

        finish_run, ran_stats = _run_plain_finish(
            lambda: _master_from_pool(tree_fractional),
            _finish_separate,
            _finish_linearize,
            incumbent_value=lambda: math.inf if incumbent_obj is None else float(incumbent_obj),
            cutoff=lambda: (
                None
                if incumbent_obj is None
                else _master_objective_from_evaluator(float(incumbent_obj))
            ),
            checkin=_finish_checkin,
            deadline=t_start + float(time_limit),
            gap_tolerance=gap_tolerance,
            relaxable=_derived_rows if _oa_master_relax_cut_noise_enabled() else None,
            convex_terms=_engine_terms if in_tree_terms else None,
            # A block master is close to the problem from its first round on: finish it.
            first_point_nodes=1_000_000 if separable_master else _PLAIN_FINISH_FIRST_POINT_NODES,
        )
        plain_finish_stats.update(ran_stats, ran=True)
        finish_bound = max(first_bound, -math.inf if finish_run.bound is None else finish_run.bound)
        finish_exit = str(ran_stats["exit"])
        finish_stats = dict(master_result.callback_stats or {})
        # The first tree's stop was the hand-over, not the route's; the rounds' stop is
        # the one the exit status describes.
        finish_stats["terminated"] = finish_exit == "checkin" and converged_at[0] is None
        proven = float(finish_bound) if math.isfinite(finish_bound) else None
        finish_stats["final_tree_bound"] = proven
        master_result = dataclasses.replace(
            master_result,
            status=finish_run.status,
            bound=proven,
            node_count=int(master_result.node_count or 0) + int(finish_run.node_count or 0),
            wall_time=float(master_result.wall_time or 0.0) + float(finish_run.wall_time or 0.0),
            callback_stats=finish_stats,
        )
        left = float(time_limit) - (time.perf_counter() - t_start)
        if finish_exit not in ("checkin", "infeasible", "deadline") and left > 0.0:
            # The rounds dead-ended (a withdrawn bound, a point with no new row and the
            # gap still open): the lazy tree searches what is left, as after #2432.
            plain_finish_stats["resumed_tree"] = True
            lazy_kwargs["terminate_callback"] = callback_terminate
            lazy_kwargs["restart_allowed"] = lambda: False
            lazy_kwargs["time_limit"] = left
            lazy_kwargs["mip_start"] = _finish_start(master)
            resumed_run = solve_milp_with_lazy_cuts(**lazy_kwargs)  # type: ignore[arg-type]
            master_result = _merge_master_runs(master_result, resumed_run)
    # The run any early-exit check-in stopped: the last one. Its own bound says
    # whether the tree that reported the check-in kept its certificate (#2591).
    last_master_run = master_result if resumed_run is None else resumed_run
    if master_primal_fired[0]:
        # #2432: the tree ran ``_MASTER_PRIMAL_TRIGGER_NODES`` nodes without one
        # integral point its separator accepted. Look for an incumbent from plain-MILP
        # points of the master, then search again from a fresh tree seeded with it.
        # ``_merge_master_runs`` keeps the larger of the two trees' valid bounds.
        first_master = master_result
        trigger_at = time.perf_counter() - t_start
        master_primal_stats.update(
            _run_master_point_primal(
                master,
                lazy_callback,
                has_incumbent=lambda: incumbent is not None,
                deadline=min(
                    t_start + float(time_limit),
                    time.perf_counter() + _MASTER_PRIMAL_SHARE * float(time_limit),
                ),
            )
        )
        master_primal_stats["triggered"] = True
        master_primal_stats["trigger_s"] = round(trigger_at, 3)
        logger.info(
            "LP/NLP BB master-point primal (#2432): fired at %.2f s of %.1f s after %d nodes",
            trigger_at,
            float(time_limit),
            int(first_master.node_count or 0),
        )
        master_primal_stats["first_tree_nodes"] = int(first_master.node_count or 0)
        lazy_kwargs["terminate_callback"] = route_terminate
        # #2487: as after #2470's HiGHS phase, a veto folds its rows into this tree
        # instead of restarting it. A #2223 restart exists because the first tree is
        # built before any OA row is; this one starts after the phase's separator
        # calls, and each restart re-roots it. Measured at 60 s with the HiGHS phase
        # off: ``o8_ar4_1`` restarted twice after the phase and ended at bound 113.4
        # (128.4 with restarts off; 130-131 when the phase found a worse point and the
        # tree restarted once). Section 138 of ``performance-plan.md``.
        lazy_kwargs["restart_allowed"] = lambda: False
        lazy_kwargs["time_limit"] = max(float(time_limit) - (time.perf_counter() - t_start), 0.0)
        if incumbent is not None:
            lazy_kwargs["mip_start"] = _extend_master_mip_start(
                master,
                n_vars=n_vars,
                mip_start=incumbent,
                mip_start_objective=_master_objective_from_evaluator(incumbent_obj),
            )
        last_master_run = solve_milp_with_lazy_cuts(**lazy_kwargs)  # type: ignore[arg-type]
        master_result = _merge_master_runs(first_master, last_master_run)
    wall_time = time.perf_counter() - t_start

    bound = None
    # The master bound as it stood before the inversion guard below, kept so the
    # trace still carries the number a diagnosis needs after ``bound`` is
    # suppressed. ``None`` means the guard did not fire.
    inverted_master_bound: Optional[float] = None
    if master_bound_valid and master_result.bound is not None:
        bound = float(master_result.bound)
        if decomp.obj_is_linear and decomp.obj_coeffs is not None:
            bound += float(decomp.obj_coeffs[1])
    # #1634: a check-in bound is read off the PRIMARY HiGHS tree mid-search, and
    # that tree's presolve can prune the master optimum (rule 13 is off, but the
    # #1634 slack panel still measured 1/1200 false bounds with presolve on). The
    # HiGHS lazy master holds its final bound against a presolve-free re-solve
    # (``callback_stats["presolve_cross_check"]``); a check-in bound that solve
    # does not confirm -- lowered below it, or withdrawn -- must not come back
    # through the ``max`` below and certify on its own. Such a stop is then not
    # reported as convergence either: the certificate, if any, rests on the
    # cross-checked bound through the ordinary gap test.
    cross_check = (master_result.callback_stats or {}).get("presolve_cross_check")
    early_exit_unconfirmed = False
    if converged_at[0] is not None and cross_check is not None:
        confirmed = _master_bound_internal(master_result.bound)
        # Confirmed means the cross-checked bound *itself* passes the gap test the
        # stop was taken on -- not that it equals the check-in reading to the last
        # bit (a presolve-free re-solve lands a hair lower on ordinary B&B noise;
        # an exact ``<`` here threw away valid certificates on the Linux runner).
        # Either way only the cross-checked bound is reported below, never the
        # higher check-in value.
        if (
            confirmed is not None
            and incumbent_obj is not None
            and _compute_gap(confirmed, incumbent_obj) <= gap_tolerance
        ):
            converged_at[0] = min(converged_at[0], confirmed)
        else:
            logger.warning(
                "lp_nlp_bb: early-exit check-in bound %.12g not confirmed by the "
                "presolve-free cross-solve (%s); the stop is not reported as "
                "convergence (#1634)",
                float(converged_at[0]),
                "withdrawn" if confirmed is None else f"{confirmed:.12g}",
            )
            converged_at[0] = None
            early_exit_unconfirmed = True
    last_tree_bound = (last_master_run.callback_stats or {}).get(
        "final_tree_bound", last_master_run.bound
    )
    if (
        converged_at[0] is not None
        and cross_check is None
        and _master_bound_internal(last_tree_bound) is None
    ):
        # #2591: the stopped tree withdrew its certificate on return (the #1296
        # gates: an unscalable tiny entry, a contradicted or misvalued bound), so
        # the check-in bound it reported before that is no proof either. A tree
        # stopped by the check-in otherwise keeps its finite bound. Measured on
        # ``sssd18-08persp``: four withdrawn masters, and the route certified a
        # check-in bound of 833428.92 with an incumbent of 833508.98 against the
        # known optimum 832795.59.
        logger.warning(
            "lp_nlp_bb: early-exit check-in bound %.12g came from a master whose "
            "certificate was withdrawn; the stop is not reported as convergence",
            float(converged_at[0]),
        )
        converged_at[0] = None
        early_exit_unconfirmed = True
    if converged_at[0] is not None:
        # Report the bound the stop was actually taken on. Both readings are valid
        # bounds in the internal sense, so the tighter one is the honest one -- and
        # if the post-hoc read came back weaker, reporting it would contradict the
        # very test that ended the search and turn a certificate into "feasible".
        bound = converged_at[0] if bound is None else max(bound, converged_at[0])
    # The master's dual bound crossed the incumbent it is reported against.
    # ``solve_oa`` has refused to publish that since ``fac2`` (see
    # ``_certified_bound_inverted``); this path -- the single-tree LP/NLP-BB
    # driver, a different function -- never got the same guard. Measured on
    # ``squfl020-150`` (MINLPLib ``=best=`` 557.84865) at default settings: the
    # HiGHS lazy master returned ``bound=557.9460019817818`` against this
    # driver's own incumbent ``557.848649973387``, i.e. a *lower* bound 0.097
    # ABOVE the true optimum, and the run reported it. ``_compute_gap`` already
    # declines to call that converged (it returns 1.0, documented as "nothing
    # proved"), but suppressing only the gap still hands the caller ``bound >
    # objective``, and #1059's route merge republishes exactly that number.
    #
    # One of the two is wrong and this code cannot tell which, so neither is
    # reported as proved. The incumbent survives -- it is an independently
    # feasibility-checked point -- and the offending number is kept in the
    # trace as ``inverted_master_bound``, where a diagnostic belongs and nothing
    # reads it as a dual certificate (CLAUDE.md §1).
    if (
        bound is not None
        and incumbent_obj is not None
        and np.isfinite(bound)
        and np.isfinite(incumbent_obj)
        and float(bound) - float(incumbent_obj)
        > bound_inversion_tolerance(float(bound), float(incumbent_obj))
    ):
        logger.warning(
            "lp_nlp_bb: master dual bound %.12g is above the incumbent %.12g by "
            "more than rounding -- one of the two is wrong, so neither the bound "
            "nor the gap is reported. This is a bound-validity defect worth "
            "investigating, not a tolerance to widen.",
            float(bound),
            float(incumbent_obj),
        )
        inverted_master_bound = float(bound)
        bound = None
        master_bound_valid = False
    gap = (
        _compute_gap(bound, incumbent_obj)
        if bound is not None and incumbent_obj is not None
        else None
    )
    # #2432: the bound is a proof only when no heuristic no-good cut was added.
    # Such a cut (``add_no_good_cuts=True``, the SHOT single-tree profile) excludes
    # an assignment whose fixed NLP merely failed, so the master then bounds a
    # restricted problem. The bound is still reported, labelled ``heuristic``; it
    # no longer certifies a gap or an exit status. Before this the route labelled
    # it ``global`` and could certify on it.
    bound_proven = bool(master_bound_valid and heuristic_nogood_cuts[0] == 0)
    callback_stats = dict(master_result.callback_stats or {})
    callback_stats["heuristic_nogood_cuts"] = int(heuristic_nogood_cuts[0])
    # How many times the caller's hook actually ran. Zero with a hook installed
    # means it never got a check-in -- a master that never separated -- and NOT
    # that it kept saying continue (CLAUDE.md §6).
    callback_stats["termination_hook_calls"] = int(hook_calls[0])
    # #2302: offers handed to the in-house tree, and those it adopted after the
    # driver's row check and the re-separation. Zero offers with the offer wired
    # means no fixed NLP improved the incumbent after a veto, NOT that offers failed.
    callback_stats["nlp_incumbent_offer_wired"] = bool(offer_nlp_incumbent)
    callback_stats["master_primal"] = master_primal_stats
    callback_stats["highs_primal_phase"] = highs_phase_stats
    callback_stats["plain_finish"] = plain_finish_stats
    callback_stats["nlp_incumbent_offered"] = int(nlp_incumbent_offered[0])
    callback_stats["nlp_incumbent_adopted"] = int(nlp_incumbent_adopted[0])
    # Distinguish "the early exit never had a bound to judge" from "it judged and
    # kept going" -- only the HiGHS backend reports a dual bound at check-in, so
    # on any other master this count is 0 and the exit is inert by construction.
    callback_stats["dual_bound_observations"] = int(bound_observations[0])
    callback_stats["converged_early"] = bool(converged_at[0] is not None)
    # "Early" means the certificate STOPPED the master; "observed" means a
    # check-in saw it at all, including the post-loop one. Which of the two a
    # converging master reaches depends on whether its last accepted incumbent
    # arrives with a restart left to carry the observation -- a scheduling
    # detail, not a property of the solve. Assert on this one, not on
    # ``converged_early``, when the question is "did the exit ever see the gap".
    callback_stats["converged_observed"] = bool(converged_observed[0])
    # #1634: the check-in bound that stopped the master was not confirmed by the
    # presolve-free cross-solve, so ``converged_early`` was cleared above.
    callback_stats["early_exit_unconfirmed"] = bool(early_exit_unconfirmed)
    callback_terminated = bool(callback_stats.get("terminated"))
    status, termination_reason = _lp_nlp_bb_exit_status(
        converged_early=converged_at[0] is not None,
        callback_terminated=callback_terminated,
        master_status=master_result.status,
        has_incumbent=incumbent is not None,
        master_bound_valid=bound_proven,
        gap=gap,
        gap_tolerance=gap_tolerance,
        hook_stopped_before_wall=(
            hook is not None and (time.perf_counter() - t_start) < float(time_limit)
        ),
        infeasibility_proven=(master_feasible_set_valid and heuristic_nogood_cuts[0] == 0),
        wall_reached=wall_time >= float(time_limit),
    )
    if early_exit_unconfirmed:
        # The master was stopped by the early exit, not by the clock or a hook;
        # say so, and that the stop's bound did not survive the cross-check.
        # ``status`` is untouched: it already rests on the cross-checked bound.
        termination_reason = "early_exit_unconfirmed"

    trace_bound_validity = (
        "global"
        if bound_proven and bound is not None
        else ("heuristic" if bound is not None else "unavailable")
    )
    # ``gap_certified`` means the gap is CLOSED and rests on a valid bound -- not
    # merely that the printed gap is arithmetically well-formed. The looser
    # reading (``master_bound_valid`` alone) reported ``gap_certified=True``
    # alongside a 424% open gap on ``syn40m``, which ``result_io.summary_text``
    # renders with no "(uncertified)" marker, and which the NLP-BB path spells
    # the opposite way (``solver.py``: any ``feasible`` exit clears it). One
    # field with two meanings is what made a cross-route comparison meaningless.
    # Bound validity keeps its own signal in ``master_bound_valid`` /
    # ``bound_validity``; this narrows ``gap_certified`` only, and only ever
    # from True to False.
    gap_is_certified = bool(bound_proven and gap is not None and gap <= gap_tolerance)
    # #2432 (``DISCOPT_LP_NLP_BB_CLAIM_BOUND``): claim the dual bound whenever it is
    # proven, not only when the gap is closed, so the #1059 route merge keeps it.
    # Exactly the conditions under which the trace says ``global``, minus a stop
    # whose check-in bound the cross-solve did not confirm.
    claim_bound = bool(
        _lp_nlp_bb_claim_bound_enabled()
        and bound_proven
        and bound is not None
        and np.isfinite(bound)
        and inverted_master_bound is None
        and not early_exit_unconfirmed
    )
    # ``infeasible`` is a proof: :func:`_lp_nlp_bb_exit_status` sets it only on a
    # master proven infeasible with nothing but valid rows (#1673 B4) and no
    # incumbent. It was returned with ``gap_certified=False``, which the
    # SolveResult contract reads as a heuristic verdict -- so a caller that honours
    # the contract (a GDP subproblem, #1775) could not use the proof.
    if status == "infeasible" and incumbent is None and not equality_relaxation:
        gap_is_certified = True
    callback_stats["refused_candidates"] = int(refused_candidates[0])
    unverified_incumbent = False
    unverified_exit_status: Optional[str] = None
    if incumbent is None and best_refused[0] is not None and status != "infeasible":
        # ``status == "infeasible"`` is a proof (see above) that already excludes
        # every refused point; a refused candidate must not override it (#2647).
        # #1658: every candidate failed the screen. Return the best one as
        # ``solve_oa`` does: unverified, uncertified, flagged so the #1059 merge
        # does not rank it as a primal bound (#1380). The master bound is left
        # alone -- the master never saw this point.
        incumbent, incumbent_obj = best_refused[0]
        unverified_incumbent = True
        # #2696: the status this exit had without the refused point, published by
        # ``Model.solve``'s false-primal guard when it withholds the point.
        unverified_exit_status = status
        status = "feasible"
        gap = None
        gap_is_certified = False
        termination_reason = "unverified_incumbent"
    single_tree_trace: dict[str, object] = {
        "schema_version": 1,
        "solver": "mip-nlp",
        "method": "lp_nlp_bb",
        "milp_backend": lazy_backend,
        "profile": mip_nlp_profile,
        "shot_options": (
            mip_nlp_shot_config.as_trace_dict() if mip_nlp_shot_config is not None else {}
        ),
        "iterations": [
            {
                "index": 0,
                "master_status": _trace_status(master_result.status),
                "lb": _trace_value(bound),
                "ub": _trace_value(incumbent_obj),
                "gap": _trace_value(gap),
                "cuts_total": int(len(oa_A_rows)),
                "provenance_cuts_total": int(len(cut_provenance.records)),
                "cut_source_counts": cut_provenance.source_counts(),
                "callback_events": callback_events,
                "callback_stats": callback_stats,
                "node_count": int(master_result.node_count),
                "mip_start_applied": bool(master_mip_start is not None),
            }
        ],
        "summary": {
            "mip_count": 1,
            "nlp_subproblem_count": int(nlp_subproblem_count),
            "cut_count": int(len(oa_A_rows)),
            "provenance_cut_count": int(len(cut_provenance.records)),
            "cut_source_counts": cut_provenance.source_counts(),
            "callback_event_count": int(len(callback_events)),
            "callback_stats": callback_stats,
            "node_count": int(master_result.node_count),
            # #1141: how the feasibility restorations actually ended, by
            # formulation and subsolver code. Restoration falls back to the
            # clipped master point on failure, so without this a run where it
            # never converged is indistinguishable from one where it always did.
            "restoration_outcomes": {
                f"{form}/{status}": int(n) for (form, status), n in _RESTORATION_OUTCOMES.items()
            },
            # Assignments the fixed NLP PROVED infeasible and that were therefore
            # excluded by a no-good cut. Zero means the mechanism never fired --
            # not that there was nothing to exclude (CLAUDE.md §6).
            "proven_infeasible_assignments": int(proven_infeasible_count[0]),
            "exact_infeasible_assignments": int(exact_infeasible_count[0]),
            # #2013: what the extremal support-point probe did; ``None`` when the
            # flag is off, so "0 points" and "did not run" stay distinguishable.
            "support_cuts": (None if support_report is None else support_report.as_dict()),
        },
        "termination_reason": termination_reason,
        "master_bound_valid": bool(master_bound_valid),
        "gap_certified": gap_is_certified,
        "bound_validity": trace_bound_validity,
        "final_lb": _trace_value(bound),
        "final_ub": _trace_value(incumbent_obj),
        "final_gap": _trace_value(gap),
        # Only set when the master handed back a bound past the incumbent and
        # the guard above suppressed it -- the number to investigate, kept out
        # of ``final_lb`` so nothing reads it as a dual certificate.
        "inverted_master_bound": _trace_value(inverted_master_bound),
    }
    _with_unverified_exit_status(single_tree_trace, unverified_exit_status)

    # Numeric markers a caller (the panel's ``--fired-stat``) can count; ``None``
    # when nothing fired, as before.
    route_stats: dict[str, float | str] = {}
    if unverified_incumbent:
        route_stats["oa/unverified_incumbent"] = 1.0
    if highs_no_submip:
        route_stats["oa/highs_no_submip"] = 1.0
    if support_rows_added:
        # #2021: the support rows the master started with (``--fired-stat``).
        route_stats["oa/support_cuts"] = float(support_rows_added)
    if support_report is not None and support_report.rows_skipped_no_integer_slice:
        # #2387: rows the integer-slice rule left unprobed (``--fired-stat``).
        route_stats["oa/support_skipped_no_integer_slice"] = float(
            support_report.rows_skipped_no_integer_slice
        )
        route_stats["oa/support_refutation_exempt"] = float(support_report.rows_refutation_exempt)
    if support_report is not None and support_report.rows_refuted:
        route_stats["oa/convexity_refuted"] = float(len(support_report.rows_refuted))
    row_state = getattr(decomp.evaluator, "_perspective_row_terms", None)
    if row_state is not None and row_state.applied:
        # #2021 §3: OA row cuts replaced by their diagonal-perspective split.
        route_stats["oa/perspective_row_cuts"] = float(row_state.applied)
    row_epi = getattr(decomp.evaluator, "_perspective_row_epigraph", None)
    if row_epi is not None:
        # #2021 §3: the disaggregated split-row epigraph -- rows offered to the
        # master (0 means the block was built and never separated, section 6).
        route_stats["oa/perspective_row_disagg_rows"] = float(row_epi.offered)
        route_stats["oa/perspective_row_disagg_cols"] = float(row_epi.n_cols)
        route_stats["oa/perspective_row_disagg_pooled"] = float(
            row_epi.remainder_rows + row_epi.term_rows
        )
        route_stats["oa/perspective_row_disagg_separations"] = float(row_epi.separations)

    indep = callback_stats.get("independent_confirmation")
    if isinstance(indep, dict) and indep.get("requested"):
        # #2069: the in-house engine re-derived a certifying master verdict.
        route_stats["oa/independent_confirm_ran"] = 1.0 if indep.get("ran") else 0.0
        route_stats["oa/independent_confirm_time"] = float(indep.get("engine_time", 0.0) or 0.0)
        route_stats["oa/independent_confirm_lowered"] = float(
            indep.get("bound_lowered", 0.0) or 0.0
        )
        route_stats["oa/independent_confirm_withdrawn"] = 1.0 if indep.get("withdrawn") else 0.0
        # Which engine of the chain confirmed it: 0 none, 1 in-house, 2 SCIP.
        route_stats["oa/independent_confirm_engine"] = {"simplex": 1.0, "scip": 2.0}.get(
            str(indep.get("confirmed_by")), 0.0
        )

    # SP-4: what the fractional-node budget was sized from (the anti-vacuity record
    # for ``DISCOPT_OA_NODE_CUT_CAP_SCALE``: a panel row shows whether it fired).
    if plain_finish_stats["ran"]:
        route_stats["oa/plain_finish_rounds"] = float(cast(int, plain_finish_stats["rounds"]))
        route_stats["oa/plain_finish_trigger_s"] = float(
            cast(float, plain_finish_stats["trigger_s"])
        )
    if separable is not None:
        # #2895: per-term columns and link rows of the block, and tangents offered.
        route_stats["oa/separable_cols"] = float(separable.n_cols)
        route_stats["oa/separable_links"] = float(len(separable.links))
        route_stats["oa/separable_tangents"] = float(separable.offered)
    if root_lp_stats["ran"]:
        route_stats["oa/root_lp_rounds"] = float(cast(int, root_lp_stats["rounds"]))
        route_stats["oa/root_lp_adopted"] = float(cast(bool, root_lp_stats["adopted"]))
        route_stats["oa/root_lp_wall"] = float(cast(float, root_lp_stats["wall_s"]))
    route_stats["oa/node_cut_objects"] = float(node_cut_objects)
    route_stats["oa/node_cut_cap"] = float(node_cut_cap)

    if soc_outer is not None:
        # #2059: norm-ball rows given the outer approximation, and its size.
        route_stats["oa/soc_outer_rows"] = float(len(soc_outer.rows))
        route_stats["oa/soc_outer_master_switch"] = float(soc_outer_switched)
        route_stats["oa/soc_outer_cols"] = float(soc_outer.n_cols)
        route_stats["oa/soc_outer_accepted"] = float(soc_outer_accepted[0])
        route_stats["oa/soc_outer_deferred_held"] = float(soc_deferred_counts["held"])
        route_stats["oa/soc_outer_deferred_flushed"] = float(soc_deferred_counts["flushed"])

    if incumbent is not None and incumbent_obj is not None:
        return SolveResult(
            status=status,
            objective=obj_sign * incumbent_obj,
            bound=(obj_sign * bound if bound is not None else None),
            gap=gap,
            x=_build_x_dict(incumbent, model),
            wall_time=wall_time,
            node_count=master_result.node_count,
            mip_count=1,
            subnlp_calls=nlp_subproblem_count,
            gap_certified=gap_is_certified,
            bound_valid=claim_bound,
            bound_source=("bnb_tree" if claim_bound else None),
            mip_nlp_trace=single_tree_trace,
            solver_stats=route_stats or None,
        )

    return SolveResult(
        status=status,
        objective=None,
        bound=(obj_sign * bound if bound is not None else None),
        gap=None,
        x=None,  # no incumbent -- see SolveResult.x's contract (#1105)
        wall_time=wall_time,
        node_count=master_result.node_count,
        mip_count=1,
        subnlp_calls=nlp_subproblem_count,
        gap_certified=gap_is_certified,
        bound_valid=claim_bound,
        bound_source=("bnb_tree" if claim_bound else None),
        mip_nlp_trace=single_tree_trace,
        solver_stats=route_stats or None,
    )


def solve_goa(
    model: Model,
    time_limit: float = 3600.0,
    gap_tolerance: float = 1e-4,
    max_iterations: int = 100,
    nlp_solver: str = "ipm",
    initial_point: Optional[np.ndarray] = None,
    add_no_good_cuts: bool = True,
    **amp_options,
) -> SolveResult:
    """Solve a MINLP through the global OA/relaxation stack.

    Convexity-certified MINLPs are handed to the OA algorithm, whose master
    lower bounds are globally valid in that case. Other models use the
    AMP/McCormick global-relaxation path. The MIP-NLP feasibility pump, with
    no-good cuts enabled by default, is only an incumbent-start heuristic for
    the nonconvex AMP path, so its exclusions never taint certified bounds.
    AMP-only options are honored on the nonconvex path; if supplied for a model
    that certifies convex and is handed to OA, they are ignored with a warning.
    """
    from discopt.solvers._gap import requested_abs_gap_or_none

    t_start = time.perf_counter()
    provided_option_keys = frozenset(amp_options)
    requested_abs = requested_abs_gap_or_none()

    rel_gap = amp_options.pop("rel_gap", gap_tolerance)
    max_iter = amp_options.pop("max_iter", max_iterations)
    init_strategy = _normalize_init_strategy(amp_options.pop("init_strategy", "fp"))
    feasibility_norm = _normalize_feasibility_norm(
        amp_options.pop("feasibility_norm", "L_infinity")
    )
    fp_kwargs = {key: amp_options.pop(key) for key in FP_OPTION_KEYS if key in amp_options}
    fp_config = _normalize_fp_config(
        feasibility_norm=feasibility_norm,
        add_no_good_cuts=bool(add_no_good_cuts),
        fp_iteration_limit=fp_kwargs.get("fp_iteration_limit"),
        fp_cutoffdecr=fp_kwargs.get("fp_cutoffdecr", 0.0),
        fp_projcuts=fp_kwargs.get("fp_projcuts"),
        fp_transfercuts=fp_kwargs.get("fp_transfercuts", False),
        fp_projzerotol=fp_kwargs.get("fp_projzerotol", 0.0),
        fp_mipgap=fp_kwargs.get("fp_mipgap"),
        fp_discrete_only=fp_kwargs.get("fp_discrete_only", True),
        fp_main_norm=fp_kwargs.get("fp_main_norm"),
        fp_norm_constraint=fp_kwargs.get("fp_norm_constraint", False),
        fp_norm_constraint_coef=fp_kwargs.get("fp_norm_constraint_coef", 1.0),
    )
    amp_kwargs = dict(GOA_AMP_OPTION_DEFAULTS)
    for key in GOA_AMP_OPTION_DEFAULTS:
        if key in amp_options:
            amp_kwargs[key] = amp_options.pop(key)
    use_start_as_incumbent = bool(amp_kwargs["use_start_as_incumbent"])
    if amp_options:
        raise ValueError(
            "Unsupported GOA option(s): "
            + ", ".join(sorted(amp_options))
            + ". Pass AMP/global-relaxation options supported by solve_goa."
        )

    from discopt._relax.convexity import classify_oa_cut_convexity

    deadline = t_start + float(time_limit)
    try:
        with _setup_clock.setup_clock(deadline):
            oa_convexity = classify_oa_cut_convexity(model, deadline=deadline)
    except _setup_clock.SetupExpired as exc:
        return _expired_result(exc, t_start)
    if oa_convexity.objective_is_convex and all(oa_convexity.constraint_mask):
        # #1614 E-01(d): ``milp_solver`` is not AMP-only -- the OA masters run on
        # it -- so it is forwarded, never listed as ignored.
        ignored_amp_options = sorted(
            provided_option_keys.intersection(GOA_AMP_ONLY_OPTION_KEYS) - {"milp_solver"}
        )
        if ignored_amp_options:
            warnings.warn(
                "GOA routed a convexity-certified model to OA; AMP-only GOA "
                "option(s) are ignored on this path: " + ", ".join(ignored_amp_options),
                UserWarning,
                stacklevel=2,
            )
        elapsed = time.perf_counter() - t_start
        remaining_time = max(0.0, float(time_limit) - elapsed)
        result = solve_oa(
            model,
            time_limit=remaining_time,
            gap_tolerance=rel_gap,
            max_iterations=max_iter,
            nlp_solver=nlp_solver,
            init_strategy=init_strategy,
            initial_point=initial_point,
            add_no_good_cuts=bool(add_no_good_cuts),
            feasibility_norm=feasibility_norm,
            milp_solver=amp_kwargs["milp_solver"],
            **fp_kwargs,
        )
        result.wall_time += elapsed
        # #2734: OA ran to ``rel_gap`` and the caller's absolute request (the
        # AMP-only ``abs_tol`` was ignored, with the warning above), so that is
        # the pair its certificate is judged by. ``None``: the solve's default.
        result._effective_gap_tolerances = (float(rel_gap), requested_abs)
        return result

    goa_initial_point = initial_point
    pre_amp_mip_count = 0

    decomp: Optional[_DecomposedProblem] = None
    if init_strategy in {"fp", "initial_binary", "max_binary"}:
        ready = _set_up(model, t_start, time_limit)
        if isinstance(ready, SolveResult):
            return ready
        decomp = ready

    if init_strategy == "fp" and decomp is not None and decomp.int_indices:
        elapsed = time.perf_counter() - t_start
        remaining = max(0.0, float(time_limit) - elapsed)
        if np.isfinite(remaining) and np.isfinite(time_limit):
            pump_budget = min(remaining, max(0.0, 0.1 * float(time_limit)), 10.0)
        else:
            pump_budget = 10.0
        fp_iterations = _fp_iteration_count(
            max_iterations,
            fp_config.iteration_limit,
            default_cap=10,
        )
        if pump_budget > 0.0:
            fp_result = _run_feasibility_pump(
                model,
                decomp,
                nlp_solver=nlp_solver,
                initial_point=initial_point,
                time_limit=pump_budget,
                gap_tolerance=gap_tolerance,
                max_iterations=fp_iterations,
                feasibility_norm=fp_config.feasibility_norm,
                add_no_good_cuts=fp_config.add_no_good_cuts,
                fp_main_norm=fp_config.main_norm,
                fp_mipgap=fp_config.mipgap,
                fp_discrete_only=fp_config.discrete_only,
                fp_projzerotol=fp_config.projzerotol,
                milp_solver=amp_kwargs["milp_solver"],
            )
            pre_amp_mip_count += fp_result.mip_count
            if fp_result.best_x is not None:
                goa_initial_point = fp_result.best_x
                use_start_as_incumbent = True
            elif fp_result.best_near_x is not None:
                goa_initial_point = fp_result.best_near_x
    elif init_strategy in {"initial_binary", "max_binary"} and decomp is not None:
        goa_initial_point = _build_initial_strategy_point(decomp, init_strategy, initial_point)

    elapsed = time.perf_counter() - t_start
    remaining_time = max(0.0, float(time_limit) - elapsed)
    if remaining_time <= 0.0:
        if goa_initial_point is not None and decomp is not None:
            candidate = np.asarray(goa_initial_point, dtype=np.float64)
            if _is_integer_feasible(decomp, candidate) and _is_primal_feasible(
                decomp.evaluator, candidate
            ):
                obj = float(decomp.evaluator.evaluate_objective(candidate))
                obj_sign = (
                    -1.0
                    if (
                        model._objective is not None
                        and model._objective.sense == ObjectiveSense.MAXIMIZE
                    )
                    else 1.0
                )
                return SolveResult(
                    status="feasible",
                    objective=obj_sign * obj,
                    bound=None,
                    gap=None,
                    x=_build_x_dict(candidate, model),
                    wall_time=elapsed,
                    mip_count=pre_amp_mip_count,
                    gap_certified=False,
                )
        return SolveResult(
            status="time_limit",
            objective=None,
            bound=None,
            gap=None,
            x=None,
            wall_time=elapsed,
            mip_count=pre_amp_mip_count,
            gap_certified=False,
        )

    from discopt.solvers.amp import solve_amp

    amp_kwargs["use_start_as_incumbent"] = use_start_as_incumbent
    # #2734: direct AMP's precedence (``solve_model``'s AMP branch, #1243): an
    # explicit ``abs_tol`` wins; otherwise the caller's ``abs_gap_tolerance``
    # (zero included); otherwise AMP's default.
    if "abs_tol" not in provided_option_keys and requested_abs is not None:
        amp_kwargs["abs_tol"] = requested_abs
    result = solve_amp(
        model,
        rel_gap=rel_gap,
        time_limit=remaining_time,
        max_iter=max_iter,
        nlp_solver=nlp_solver,
        initial_point=goa_initial_point,
        **amp_kwargs,
    )
    result.wall_time += elapsed
    result.mip_count += pre_amp_mip_count
    # #2734: AMP ran to this pair, so its certificate is judged by it.
    result._effective_gap_tolerances = (float(rel_gap), float(amp_kwargs["abs_tol"]))
    return result


# ── Main Algorithm ────────────────────────────────────────────


@_honours_abs_gap_tolerance
def solve_oa(
    model: Model,
    time_limit: float = 3600.0,
    gap_tolerance: float = 1e-4,
    max_iterations: int = 100,
    nlp_solver: str = "ipm",
    init_strategy: str = "rNLP",
    initial_point: Optional[np.ndarray] = None,
    equality_relaxation: bool = False,
    ecp_mode: bool = False,
    feasibility_cuts: bool = True,
    heuristic_nonconvex: bool = False,
    add_slack: bool = False,
    max_slack: float = 1000.0,
    oa_penalty_factor: float = 1000.0,
    add_no_good_cuts: bool = False,
    feasibility_norm: str = "L_infinity",
    fp_iteration_limit: Optional[int] = None,
    fp_cutoffdecr: float = 0.0,
    fp_projcuts: Optional[bool] = None,
    fp_transfercuts: bool = False,
    fp_projzerotol: float = 0.0,
    fp_mipgap: Optional[float] = None,
    fp_discrete_only: bool = True,
    fp_main_norm: Optional[str] = None,
    fp_norm_constraint: bool = False,
    fp_norm_constraint_coef: float = 1.0,
    add_regularization: Optional[str] = None,
    level_coef: float = 0.5,
    stalling_limit: Optional[int] = None,
    cycling_check: bool = False,
    milp_solver: str = "auto",
    solution_pool: bool = False,
    num_solution_iteration: int = 5,
    integer_to_binary: bool = False,
    mip_nlp_profile: str = "default",
    mip_nlp_shot_config: Optional[MIPNLPShotConfig] = None,
    external_primal_candidate_hook: Any = None,
    external_hyperplane_hook: Any = None,
    external_dual_bound_hook: Any = None,
    termination_hook: Any = None,
    master_checkin_deadline: Optional[float] = None,
    **kwargs,
) -> SolveResult:
    """Solve a MINLP via Outer Approximation.

    Decomposes the problem into alternating NLP subproblems (continuous
    optimization with fixed integers) and MILP master problems (linear
    relaxation with accumulated OA cuts).

    Parameters
    ----------
    model : Model
        MINLP model with continuous, binary, and/or integer variables.
    time_limit : float
        Wall-clock time limit in seconds.
    gap_tolerance : float
        Relative optimality gap for convergence.
    max_iterations : int
        Maximum OA iterations.
    nlp_solver : str
        NLP backend: ``"ipm"``, ``"ipopt"``, ``"pounce"``.
    init_strategy : {"rNLP", "initial_binary", "max_binary", "fp"}
        Initialization strategy for the first master cuts and fixed-integer
        NLP seed. ``"rNLP"`` solves the continuous relaxation and generates
        cuts at that point. ``"initial_binary"`` rounds and clamps discrete
        variables from ``initial_point`` when supplied, otherwise from the
        deterministic midpoint start. ``"max_binary"`` starts binary variables
        at their largest feasible values; general integers use their largest
        practical finite upper-bound value, or the rounded clipped midpoint
        when no practical finite upper bound exists. ``"fp"`` runs a bounded
        feasibility pump and generates cuts at its best feasible or near-feasible
        point.
    initial_point : numpy.ndarray, optional
        Flat model start produced from ``Model.solve(initial_solution=...)``.
        Used to warm-start the continuous relaxation for ``init_strategy="rNLP"``,
        by ``init_strategy="initial_binary"``, and as the continuous part of
        ``"max_binary"``.
    equality_relaxation : bool
        Relax nonlinear equalities to inequalities in OA cuts
        (Viswanathan & Grossmann 1990). Helps when nonlinear equalities
        cause the MILP master to become infeasible. This is a robustness
        heuristic; nonlinear equalities do not satisfy the convex MINLP OA
        guarantee unless they are affine.
    ecp_mode : bool
        Extended Cutting Plane mode (Westerlund & Pettersson 1995):
        skip NLP subproblems entirely, only add cuts at MILP master
        solutions for violated constraints. Simpler but slower convergence.
    feasibility_cuts : bool
        Use gradient-based feasibility cuts (Fletcher & Leyffer 1994)
        when the NLP subproblem is infeasible. Stronger than no-good cuts.
    heuristic_nonconvex : bool
        Enable MindtPy-style heuristic handling for nonconvex cases. This turns
        on equality relaxation and slack handling and suppresses certified
        bound/gap reporting.
    add_slack : bool
        Relax OA constraint cuts with one nonnegative master slack variable.
    max_slack : float
        Upper bound for the OA master slack variable.
    oa_penalty_factor : float
        Positive objective penalty applied to the OA master slack variable.
    add_no_good_cuts : bool
        Add integer-exclusion cuts after infeasible fixed-integer NLP solves.
    feasibility_norm : {"L1", "L2", "L_infinity"}
        Violation norm minimized by the feasibility subproblem heuristic.
    fp_iteration_limit : int, optional
        Iteration cap for the feasibility-pump initializer. When omitted,
        ``init_strategy="fp"`` keeps the legacy cap of ``min(max_iterations, 10)``.
    fp_main_norm : {"L1", "L2", "L_infinity"}, optional
        Distance norm used by the FP projection MILP. When omitted, this follows
        ``feasibility_norm``. ``L2`` uses the current MILP-compatible L1
        projection surrogate while the feasibility subproblem still scores
        nonlinear violation with squared L2 merit.
    fp_discrete_only : bool
        When true, the FP projection distance is computed only on discrete
        variables. When false, continuous-variable deviations are penalized too.
    fp_projcuts : bool, optional
        Explicit control for discopt's FP projection-MILP path with binary
        no-good cuts. When false, FP falls back to direct integer rounding.
        When omitted, FP initialization enables this path by default.
    fp_projzerotol : float
        Projection target entries with absolute value at or below this tolerance
        are treated as zero when zero lies within that variable's bounds.
    fp_mipgap : float, optional
        Gap tolerance for FP projection MILPs. Defaults to ``gap_tolerance``.
    fp_cutoffdecr, fp_transfercuts, fp_norm_constraint, fp_norm_constraint_coef
        MindtPy FP controls that are explicitly unsupported in discopt's current
        FP implementation unless set to their no-op defaults. Non-default values
        raise ``ValueError`` rather than being silently ignored.
    add_regularization : str or None
        Optional level-set regularized OA master before fixed-integer NLP solves.
        One of ``None``, ``"level_L1"``, ``"level_L2"``, ``"level_L_infinity"``,
        ``"grad_lag"``, ``"hess_lag"``, ``"hess_only_lag"``, or ``"sqp_lag"``.
        L1, L-infinity, and ``grad_lag`` are solved as MILPs; quadratic modes
        require a MIQP-capable QP backend. Derivative modes require NLP duals,
        and Hessian modes require Lagrangian Hessian access.
    level_coef : float
        Coefficient in the open interval ``(0, 1)`` for the regularization
        level constraint. The level is
        ``(1 - level_coef) * incumbent_UB + level_coef * master_LB``.
    stalling_limit : int, optional
        Stop after this many consecutive incumbent-objective records without
        material progress.
    cycling_check : bool
        Stop when the master repeats a fixed-integer assignment.
    milp_solver : str
        MILP backend for OA master problems: ``"auto"``, ``"pounce"``,
        ``"simplex"``, or ``"gurobi"``.
    solution_pool : bool
        When true, request multiple Gurobi master MILP solutions per OA
        iteration and solve fixed-NLP subproblems for each selected integer
        assignment. Currently requires ``milp_solver="gurobi"``.
    num_solution_iteration : int
        Maximum number of master solution-pool candidates to process per OA
        iteration when ``solution_pool=True``.
    integer_to_binary : bool
        When true, bounded general-integer variables get a linked binary
        expansion in the OA master so no-good cuts can exclude assignments over
        generated binary variables. Unbounded or impractically bounded general
        integers raise a diagnostic when this option is combined with
        ``add_no_good_cuts``.
    external_primal_candidate_hook : callable, optional
        Opt-in event hook for the multi-tree OA loop (see notes below).
    external_hyperplane_hook : callable, optional
        Opt-in event hook for the multi-tree OA loop (see notes below).
    external_dual_bound_hook : callable, optional
        Opt-in event hook for the multi-tree OA loop (see notes below).
    termination_hook : callable, optional
        Opt-in event hook for the multi-tree OA loop. All four hooks receive a
        read-only context dictionary with iteration, elapsed time, current
        bound/incumbent data, and candidate points where relevant. Returned
        payloads are validated before they can add external fixed-NLP candidates,
        master cuts, dual-bound updates, or request user termination.
    master_checkin_deadline : float, optional
        Soft deadline, in seconds of elapsed OA time, by which the loop must
        return to the top of an iteration so ``termination_hook`` can run. Only
        the master MILP that would cross it is shortened, and only until the
        deadline passes; after that the ordinary budget applies. Pointless
        without ``termination_hook``, and validated as such.

    Returns
    -------
    SolveResult
    """
    t_start = time.perf_counter()
    init_strategy = _normalize_init_strategy(init_strategy)
    feasibility_norm = _normalize_feasibility_norm(feasibility_norm)
    fp_config = _normalize_fp_config(
        feasibility_norm=feasibility_norm,
        add_no_good_cuts=True,
        fp_iteration_limit=fp_iteration_limit,
        fp_cutoffdecr=fp_cutoffdecr,
        fp_projcuts=fp_projcuts,
        fp_transfercuts=fp_transfercuts,
        fp_projzerotol=fp_projzerotol,
        fp_mipgap=fp_mipgap,
        fp_discrete_only=fp_discrete_only,
        fp_main_norm=fp_main_norm,
        fp_norm_constraint=fp_norm_constraint,
        fp_norm_constraint_coef=fp_norm_constraint_coef,
    )
    add_regularization = _normalize_regularization(add_regularization)
    max_slack = _normalize_positive_float("max_slack", max_slack)
    oa_penalty_factor = _normalize_positive_float("oa_penalty_factor", oa_penalty_factor)
    level_coef = _normalize_open_unit_float("level_coef", level_coef)
    stalling_limit = _normalize_optional_positive_int("stalling_limit", stalling_limit)
    num_solution_iteration = _normalize_positive_int(
        "num_solution_iteration",
        num_solution_iteration,
    )
    external_primal_candidate_hook = _normalize_optional_hook(
        "external_primal_candidate_hook",
        external_primal_candidate_hook,
    )
    external_hyperplane_hook = _normalize_optional_hook(
        "external_hyperplane_hook",
        external_hyperplane_hook,
    )
    external_dual_bound_hook = _normalize_optional_hook(
        "external_dual_bound_hook",
        external_dual_bound_hook,
    )
    termination_hook = _normalize_optional_hook("termination_hook", termination_hook)
    if master_checkin_deadline is not None:
        master_checkin_deadline = float(master_checkin_deadline)
        if not math.isfinite(master_checkin_deadline) or master_checkin_deadline <= 0.0:
            raise ValueError(
                "master_checkin_deadline must be a finite positive number of seconds, "
                f"got {master_checkin_deadline!r}"
            )
        if termination_hook is None:
            raise ValueError(
                "master_checkin_deadline only has an effect alongside termination_hook; "
                "passing it without one shortens a master solve for no reader"
            )
    heuristic_nonconvex = bool(heuristic_nonconvex)
    solution_pool = bool(solution_pool)
    shot_solution_pool_degraded_reason: Optional[str] = None
    if mip_nlp_profile == "shot" and mip_nlp_shot_config is not None:
        if mip_nlp_shot_config.solution_pool_capacity is not None:
            num_solution_iteration = int(mip_nlp_shot_config.solution_pool_capacity)
        shot_pool_requested = (
            mip_nlp_shot_config.fixed_nlp_strategy == "solution_pool"
            or mip_nlp_shot_config.solution_pool_capacity is not None
        )
        if shot_pool_requested and not solution_pool:
            if _shot_master_feature_supported(milp_solver):
                solution_pool = True
            else:
                shot_solution_pool_degraded_reason = (
                    "fixed_nlp_strategy='solution_pool' requires milp_solver='gurobi'"
                )
                logger.warning(
                    "OA: SHOT solution-pool request ignored for milp_solver=%r; "
                    "only the Gurobi backend exposes solution-pool candidates.",
                    milp_solver,
                )
    if solution_pool:
        _require_solution_pool_backend(milp_solver)
    if add_regularization is not None and ecp_mode:
        raise ValueError("add_regularization is only supported for OA, not ECP mode.")
    if heuristic_nonconvex:
        equality_relaxation = True
        add_slack = True
    add_slack = bool(add_slack)
    add_no_good_cuts = bool(add_no_good_cuts)
    cycling_check = bool(cycling_check)
    integer_to_binary = bool(integer_to_binary)
    _warn_integer_to_binary_noop(
        "OA",
        integer_to_binary=integer_to_binary,
        add_no_good_cuts=add_no_good_cuts,
    )

    # 1. Decompose model
    ready = _set_up(model, t_start, time_limit)
    if isinstance(ready, SolveResult):
        return ready
    decomp = ready
    integer_binary_expansion = _build_integer_binary_expansion(
        decomp,
        enabled=bool(integer_to_binary and add_no_good_cuts),
    )
    evaluator = decomp.evaluator
    n_vars = decomp.n_vars
    n_cons = decomp.n_cons
    derivative_regularization = _regularization_requires_derivatives(add_regularization)
    if derivative_regularization and init_strategy == "fp" and n_cons > 0:
        raise ValueError(
            "OA derivative regularization needs an NLP-based initialization that returns "
            "duals; init_strategy='fp' does not provide constraint multipliers."
        )
    if add_regularization in _QP_REGULARIZATION_MODES and decomp.int_indices:
        _require_qp_regularization_backend(add_regularization)
    # The whole OA loop runs in the evaluator's minimization convention (it
    # negates a MAXIMIZE objective). Un-negate the user-facing objective/bound at
    # the return sites with this sign; the gap is convention-invariant.
    _obj_sign = (
        -1.0
        if (model._objective is not None and model._objective.sense == ObjectiveSense.MAXIMIZE)
        else 1.0
    )
    if decomp.oa_cut_mask is not None and not all(decomp.oa_cut_mask):
        # Report the CUT mask, not the convexity mask: a row can be convex and
        # still be skipped because the master already carries it exactly (see
        # ``_oa_cut_eligible_mask``). Logging the convexity count here claimed
        # cuts that were never generated -- on ``bchoco07`` it said "97 of 153
        # classified convex" for 97 rows that are all affine and all already in
        # the master.
        # INFO, not WARNING (#1620): a partial cut mask is the normal case
        # (affine rows are already exact in the master), not a problem.
        logger.info(
            "OA: generating OA cuts for %d of %d rows (%d convex; the rest are "
            "either nonconvex or already exact in the master)",
            sum(1 for eligible in decomp.oa_cut_mask if eligible),
            len(decomp.oa_cut_mask),
            sum(1 for is_convex in (decomp.oa_constraint_mask or []) if is_convex),
        )
    if not decomp.obj_is_linear and not decomp.oa_objective_is_convex:
        logger.warning(
            "OA: nonlinear objective is not convex in the optimization sense; "
            "disabling master lower-bound updates and skipping objective OA cuts"
        )
    master_bound_valid = decomp.master_bound_valid and not heuristic_nonconvex
    local_cut_added = False

    # 2. Generate initial linearization cuts.
    oa_A_rows: list[np.ndarray] = []
    oa_b_rows: list[float] = []
    oa_cut_relaxable: list[bool] = []
    cut_provenance = MIPNLPCutProvenance()

    UB = 1e20
    LB = -1e20
    certified_LB = -1e20
    heuristic_LB = -1e20
    certified_bound_source: Optional[str] = None
    heuristic_bound_source: Optional[str] = None
    incumbent = None
    incumbent_obj = None
    # Candidates ``verified_candidate`` refused, and the best of them (see there).
    rejected_incumbents = 0
    best_refused: Optional[tuple[np.ndarray, float]] = None
    integer_assignments_seen: set[tuple[float, ...]] = set()
    # Local NLP failures do not prove fixed-integer infeasibility. Track those
    # assignments so final certification is downgraded instead of adding an
    # unsound no-good cut.
    unresolved_int_configs: set[tuple[int, ...]] = set()
    # See ``_unresolved_configs_block_certificate``: default False since #1537.
    unresolved_blocks_cert = _unresolved_configs_block_certificate()
    incumbent_progress: list[float] = []
    # ``_OA_NO_PROGRESS_ITERATIONS`` bookkeeping: the (LB, UB) pair as of the end
    # of the previous iteration, and how many consecutive iterations have left it
    # untouched.
    _last_progress_bounds: Optional[tuple[Optional[float], Optional[float]]] = None
    no_progress_iterations = 0
    # Fixed-point exit (#1710): the digest of the loop state at the previous
    # iteration's master solve, set only when that iteration was one whose replay
    # from the same state is guaranteed to reproduce it (see
    # ``_iteration_replayable`` below). ``None`` means "no comparable predecessor".
    _fixed_point_prev_key: Optional[bytes] = None
    _rows_at_previous_master: Optional[tuple[int, int]] = None
    # The exit is restricted to configurations where an iteration is a pure
    # function of the state digested at its master solve. Each excluded feature
    # carries state the digest does not see, or varies with the iteration index
    # or the clock: ECP adds a cut every pass and has its own ``ecp_feasible``
    # exit; the SHOT profile has periodic relaxation phases, a solution-limit
    # schedule, convex bounding, reduction cuts and a deduplicating scheduler;
    # regularization solves a second, time-budgeted MILP and reads derivative
    # data; the external hooks are user callbacks that may keep their own state;
    # and ``cycling_check`` already stops on a repeated assignment with its own
    # termination reason, which this exit must not pre-empt.
    _fixed_point_exit_applicable = bool(
        not ecp_mode
        and mip_nlp_profile != "shot"
        and add_regularization is None
        and not cycling_check
        and termination_hook is None
        and external_dual_bound_hook is None
        and external_hyperplane_hook is None
        and external_primal_candidate_hook is None
    )
    # Exact-repeat reuse of converged fixed-NLP solves (#1710), keyed on every
    # input the subproblem reads; see ``_fixed_nlp_attempt_cacheable``.
    fixed_nlp_cache: OrderedDict[bytes, _NLPAttempt] = OrderedDict()
    fixed_nlp_cache_hits = 0
    termination_reason = None
    incumbent_derivative_data: Optional[_DerivativeRegularizationData] = None

    method_name = "ecp" if ecp_mode else "oa"
    trace_iterations: list[dict[str, object]] = []
    mip_count = 0
    nlp_subproblem_count = 0
    feasibility_subproblem_count = 0
    solution_pool_candidate_count = 0
    initial_poa_trace: Optional[dict[str, object]] = None
    interior_point_store = None
    shot_cut_strategy = "auto"
    shot_solution_limit_state: Optional[_ShotMIPSolutionLimitState] = None
    shot_unsupported_backend_features: set[str] = set()
    shot_master_backend_supported = _shot_master_feature_supported(milp_solver)
    if shot_solution_pool_degraded_reason is not None:
        shot_unsupported_backend_features.add("solution_pool")
    if mip_nlp_profile == "shot":
        from discopt.solvers.mip_nlp_rootsearch import MIPNLPInteriorPointStore

        if mip_nlp_shot_config is not None:
            shot_cut_strategy = mip_nlp_shot_config.cut_strategy
            shot_solution_limit_state = _ShotMIPSolutionLimitState(
                strategy=mip_nlp_shot_config.mip_solution_limit_strategy,
                capacity=num_solution_iteration,
                backend=str(milp_solver).lower(),
            )
            if shot_solution_limit_state.degraded_reason is not None:
                shot_unsupported_backend_features.add("mip_solution_limit")
        interior_point_store = MIPNLPInteriorPointStore(
            n_vars,
            int_indices=decomp.int_indices,
            lb=decomp.lb,
            ub=decomp.ub,
        )
        phase = mip_nlp_shot_config.relaxation_phase if mip_nlp_shot_config is not None else "off"
        initial_poa_enabled = mip_nlp_shot_config is not None and phase in _INITIAL_POA_PHASES
        initial_poa_trace = {
            "enabled": bool(initial_poa_enabled),
            "phase": phase,
            "attempted": False,
            "status": "pending" if initial_poa_enabled else "disabled",
            "fallback_reason": None if initial_poa_enabled else f"relaxation_phase={phase}",
            "cuts_added": 0,
            "provenance_cuts_added": 0,
            "objective_bound": None,
            "objective_bound_valid": False,
            "interior_point_candidates": 0,
            "interior_points_stored": 0,
            "node_count": 0,
        }
    fixed_nlp_strategy = "always"
    if mip_nlp_profile == "shot" and mip_nlp_shot_config is not None:
        fixed_nlp_strategy = mip_nlp_shot_config.fixed_nlp_strategy
    fixed_nlp_manager = FixedNLPCandidateManager(
        n_vars=n_vars,
        int_indices=decomp.int_indices,
        lb=decomp.lb,
        ub=decomp.ub,
        strategy=fixed_nlp_strategy,
        candidate_limit=num_solution_iteration,
        deduplicate_used_assignments=(mip_nlp_profile == "shot"),
    )
    fixed_nlp_call_count = 0
    fixed_nlp_call_source_counts: Counter[str] = Counter()
    fixed_nlp_call_status_counts: Counter[str] = Counter()
    external_hook_call_counts: Counter[str] = Counter()
    external_hook_accept_counts: Counter[str] = Counter()
    external_hook_reject_counts: Counter[str] = Counter()
    external_hook_error_counts: Counter[str] = Counter()
    repaired_assignment_keys: set[tuple[float, ...]] = set()
    active_reduction_cut_indices: set[int] = set()
    reduction_cut_incumbent_key: Optional[float] = None

    def _trace_value(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        out = float(value)
        if not np.isfinite(out) or abs(out) >= 1e19:
            return None
        return out

    def _trace_status(status) -> str:
        name = getattr(status, "name", None)
        if isinstance(name, str):
            return name.lower()
        return str(status).lower()

    def _linear_objective_offset() -> float:
        if decomp.obj_is_linear and decomp.obj_coeffs is not None:
            return float(decomp.obj_coeffs[1])
        return 0.0

    def _master_objective_from_evaluator(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        return float(value) - _linear_objective_offset()

    def _evaluator_objective_from_master(value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        return float(value) + _linear_objective_offset()

    def _promote_certified_bound(value: Optional[float], source: str) -> bool:
        nonlocal LB, certified_LB, certified_bound_source
        traced = _trace_value(value)
        if traced is None:
            return False
        previous = certified_LB
        if traced > certified_LB:
            certified_LB = float(traced)
            certified_bound_source = str(source)
        if traced > LB:
            LB = float(traced)
        return certified_LB > previous + 1e-12

    def _record_heuristic_bound(value: Optional[float], source: str) -> bool:
        nonlocal LB, heuristic_LB, heuristic_bound_source
        traced = _trace_value(value)
        if traced is None:
            return False
        previous = heuristic_LB
        if traced > heuristic_LB:
            heuristic_LB = float(traced)
            heuristic_bound_source = str(source)
        if traced > LB:
            LB = float(traced)
        return heuristic_LB > previous + 1e-12

    def _certified_gap_value() -> Optional[float]:
        if _trace_value(certified_LB) is None or _trace_value(UB) is None:
            return None
        return _compute_gap(certified_LB, UB)

    def _certified_gap_converged() -> bool:
        gap_value = _certified_gap_value()
        return bool(gap_value is not None and gap_value <= gap_tolerance)

    def _certified_log_fields() -> str:
        """The bound and gap the stop rule reads, for the per-iteration log line.

        ``LB`` on that line is the larger of the certified and the heuristic
        bound; the gap stop (:func:`_certified_gap_converged`) reads only the
        certified one. Logging ``LB`` alone showed ``LB = UB`` one master before
        the run stopped (#1984): the closing bound was heuristic.
        """
        gap_value = _certified_gap_value()
        if gap_value is None:
            return "certified_LB=none"
        return f"certified_LB={float(certified_LB):.6f} certified_gap={gap_value * 100:.4f}%"

    def _certified_bound_inverted() -> bool:
        """Has the certified lower bound risen *above* the incumbent?

        A dual bound past the incumbent is a broken certificate: one of the two
        is wrong and OA cannot tell which, so neither may be reported as proved.
        :func:`optimality_gap` already refuses to call this converged -- it
        returns ``1.0``, documented as "nothing proved ... let the caller's
        certification logic decline" -- but the caller did not decline: the
        finalizer stamped ``gap_certified=bool(reported_gap is not None)``, and
        ``1.0`` is not ``None``, so an inverted bound shipped as a certificate.

        Measured on ``fac2`` (MINLPLib, optimum 331837498.2) at a 30 s limit::

            OA iter 23: LB=331845337.439688 UB=331845161.424879 gap=100.0000%

        The run returned ``bound=331845337.44`` with ``gap_certified=True`` --
        a lower bound 7839 above the true optimum and 176 above its own
        incumbent, violating the ``bound <= incumbent`` invariant. The
        inversion threshold is :func:`bound_inversion_tolerance`, shared with
        AMP and the LOA path so all three agree on what counts as rounding
        rather than a real crossing.
        """
        lb, ub = _trace_value(certified_LB), _trace_value(UB)
        if lb is None or ub is None:
            return False
        return float(lb) - float(ub) > bound_inversion_tolerance(float(lb), float(ub))

    def _cut_source_delta(before: dict[str, int]) -> dict[str, int]:
        after = cut_provenance.source_counts()
        return {source: int(after.get(source, 0) - before.get(source, 0)) for source in after}

    def _user_bound(value: Optional[float]) -> Optional[float]:
        traced = _trace_value(value)
        return None if traced is None else float(_obj_sign * traced)

    def _absolute_gap_value() -> Optional[float]:
        if _trace_value(LB) is None or _trace_value(UB) is None:
            return None
        return abs(float(UB) - float(LB))

    def _external_hook_context(
        event: str,
        *,
        iteration: int,
        master_point: Optional[np.ndarray] = None,
        solution_points: Optional[list[np.ndarray]] = None,
    ) -> dict[str, object]:
        points = [] if solution_points is None else solution_points
        return {
            "event": event,
            "iteration": int(iteration),
            "elapsed": float(time.perf_counter() - t_start),
            "is_minimization": bool(_obj_sign > 0),
            "current_dual_bound": _user_bound(LB),
            "current_primal_bound": _user_bound(UB),
            "relative_gap": _trace_value(_compute_gap(LB, UB)),
            "absolute_gap": _trace_value(_absolute_gap_value()),
            "incumbent": None if incumbent is None else incumbent.copy(),
            "incumbent_objective": _user_bound(incumbent_obj),
            "master_point": None if master_point is None else master_point.copy(),
            "solution_points": [point.copy() for point in points],
            "n_vars": int(n_vars),
            "n_constraints": int(n_cons),
            "mip_count": int(mip_count),
            "nlp_subproblem_count": int(nlp_subproblem_count),
            "feasibility_subproblem_count": int(feasibility_subproblem_count),
            "cut_count": int(len(oa_A_rows)),
            "provenance_cut_count": int(len(cut_provenance.records)),
        }

    def _call_external_hook(name: str, hook: Any, context: dict[str, object]) -> Any:
        external_hook_call_counts[name] += 1
        try:
            return hook(context)
        except Exception as exc:
            external_hook_error_counts[name] += 1
            raise RuntimeError(f"{name} failed during MIP-NLP solve: {exc}") from exc

    def _external_hook_counter_dict(counter: Counter[str]) -> dict[str, int]:
        return {str(key): int(value) for key, value in sorted(counter.items())}

    def _external_hooks_summary() -> dict[str, object]:
        return {
            "call_counts": _external_hook_counter_dict(external_hook_call_counts),
            "accepted_counts": _external_hook_counter_dict(external_hook_accept_counts),
            "rejected_counts": _external_hook_counter_dict(external_hook_reject_counts),
            "error_counts": _external_hook_counter_dict(external_hook_error_counts),
        }

    def _maybe_run_termination_hook(iteration: int) -> Optional[dict[str, object]]:
        if termination_hook is None:
            return None
        event_name = "termination"
        raw = _call_external_hook(
            event_name,
            termination_hook,
            _external_hook_context(event_name, iteration=iteration),
        )
        requested = _validate_external_termination(raw)
        if requested:
            external_hook_accept_counts[event_name] += 1
        else:
            external_hook_reject_counts[event_name] += 1
        return {
            "hook": event_name,
            "status": "terminate" if requested else "continue",
            "requested": bool(requested),
        }

    def _maybe_update_external_dual_bound(
        iteration: int,
        *,
        master_point: Optional[np.ndarray],
    ) -> Optional[dict[str, object]]:
        if external_dual_bound_hook is None:
            return None
        event_name = "external_dual_bound"
        raw = _call_external_hook(
            event_name,
            external_dual_bound_hook,
            _external_hook_context(
                event_name,
                iteration=iteration,
                master_point=master_point,
            ),
        )
        payload = _validate_external_dual_bound(raw)
        if payload is None:
            external_hook_reject_counts[event_name] += 1
            return {"hook": event_name, "status": "no_output", "bound": None}

        user_bound = float(cast(float, payload["bound"]))
        internal_bound = float(_obj_sign * user_bound)
        comparison_bound = certified_LB if bool(payload["global_valid"]) else heuristic_LB
        if internal_bound <= comparison_bound + 1e-12:
            external_hook_reject_counts[event_name] += 1
            return {
                "hook": event_name,
                "status": "not_improving",
                "bound": user_bound,
                "global_valid": bool(payload["global_valid"]),
                "provider": payload.get("provider"),
            }

        if bool(payload["global_valid"]):
            updated = _promote_certified_bound(internal_bound, "external")
        else:
            updated = _record_heuristic_bound(internal_bound, "external")
        if updated:
            external_hook_accept_counts[event_name] += 1
        else:
            external_hook_reject_counts[event_name] += 1
        return {
            "hook": event_name,
            "status": "bound_updated" if updated else "not_improving",
            "bound": user_bound,
            "global_valid": bool(payload["global_valid"]),
            "provider": payload.get("provider"),
        }

    def _maybe_add_external_hyperplanes(
        iteration: int,
        *,
        solution_points: list[np.ndarray],
    ) -> Optional[dict[str, object]]:
        nonlocal local_cut_added
        if external_hyperplane_hook is None:
            return None
        event_name = "external_hyperplane"
        master_point = solution_points[0] if solution_points else None
        raw = _call_external_hook(
            event_name,
            external_hyperplane_hook,
            _external_hook_context(
                event_name,
                iteration=iteration,
                master_point=master_point,
                solution_points=solution_points,
            ),
        )
        payloads = _validate_external_hyperplanes(raw, n_vars=n_vars)
        if not payloads:
            external_hook_reject_counts[event_name] += 1
            return {"hook": event_name, "status": "no_output", "cuts_added": 0}

        cuts_before = len(oa_A_rows)
        local_added = 0
        for payload in payloads:
            support = payload["supporting_point"]
            if support is None:
                support = master_point
            global_valid = bool(payload["global_valid"])
            _append_master_cut(
                oa_A_rows,
                oa_b_rows,
                payload["coefficients"],
                float(cast(float, payload["rhs"])),
                oa_cut_relaxable,
                relaxable=bool(payload["relaxable"]),
                cut_provenance=cut_provenance,
                source="external",
                global_valid=global_valid,
                local_valid=bool(payload["local_valid"]),
                supporting_point=support,
                violation=cast(Optional[float], payload["violation"]),
                constraint_id=cast(Optional[int], payload["constraint_id"]),
                objective_id=cast(Optional[str], payload["objective_id"]),
            )
            if not global_valid:
                local_added += 1
        added = int(len(oa_A_rows) - cuts_before)
        if local_added:
            local_cut_added = True
        external_hook_accept_counts[event_name] += added
        return {
            "hook": event_name,
            "status": "cuts_added" if added else "no_new_cuts",
            "cuts_added": added,
            "local_cuts_added": int(local_added),
        }

    def _maybe_add_external_primal_candidates(
        iteration: int,
        *,
        master_point: Optional[np.ndarray],
        solution_points: list[np.ndarray],
    ) -> Optional[dict[str, object]]:
        if external_primal_candidate_hook is None:
            return None
        event_name = "external_primal_candidate"
        raw = _call_external_hook(
            event_name,
            external_primal_candidate_hook,
            _external_hook_context(
                event_name,
                iteration=iteration,
                master_point=master_point,
                solution_points=solution_points,
            ),
        )
        payloads = _validate_external_primal_candidates(raw, n_vars=n_vars)
        if not payloads:
            external_hook_reject_counts[event_name] += 1
            return {"hook": event_name, "status": "no_output", "candidates_added": 0}
        manager_payloads: list[dict[str, object]] = []
        for payload in payloads:
            manager_payload = dict(payload)
            if manager_payload.get("objective") is not None:
                objective_hint = cast(float, manager_payload["objective"])
                manager_payload["objective"] = float(_obj_sign * objective_hint)
            manager_payloads.append(manager_payload)
        added = fixed_nlp_manager.add_external_candidates(
            manager_payloads,
            iteration=int(iteration),
            provider="external_primal_candidate_hook",
        )
        rejected = int(len(payloads) - added)
        external_hook_accept_counts[event_name] += int(added)
        if rejected:
            external_hook_reject_counts[event_name] += rejected
        return {
            "hook": event_name,
            "status": "candidates_added" if added else "no_new_candidates",
            "candidates_requested": int(len(payloads)),
            "candidates_added": int(added),
            "candidates_rejected": rejected,
        }

    def _build_mip_nlp_trace(final_reason: Optional[str]) -> dict[str, object]:
        final_lb = _trace_value(certified_LB)
        final_heuristic_lb = _trace_value(heuristic_LB)
        final_ub = _trace_value(UB)
        has_unresolved = bool(unresolved_int_configs) and unresolved_blocks_cert
        bound_valid = bool(
            final_lb is not None and not has_unresolved and not _certified_bound_inverted()
        )
        final_gap = (
            _trace_value(_compute_gap(certified_LB, UB))
            if bound_valid and final_ub is not None
            else None
        )
        heuristic_gap = (
            _trace_value(_compute_gap(heuristic_LB, UB))
            if final_heuristic_lb is not None and final_ub is not None
            else None
        )
        local_cut_count = sum(1 for record in cut_provenance.records if not record.global_valid)
        # Same narrowing as the single-tree builder above: a valid-but-OPEN
        # gap is not a certificate. ``bound_valid`` remains the validity
        # signal, still exported as ``master_bound_valid``/``bound_validity``.
        gap_certified = bool(bound_valid and final_gap is not None and final_gap <= gap_tolerance)
        summary = {
            "mip_count": int(mip_count),
            "nlp_subproblem_count": int(nlp_subproblem_count),
            "feasibility_subproblem_count": int(feasibility_subproblem_count),
            "unresolved_integer_config_count": int(len(unresolved_int_configs)),
            "cut_count": int(len(oa_A_rows)),
            "provenance_cut_count": int(len(cut_provenance.records)),
            "local_cut_count": int(local_cut_count),
            "cut_source_counts": cut_provenance.source_counts(),
            "solution_pool_candidates": int(solution_pool_candidate_count),
        }
        if shot_solution_limit_state is not None:
            summary["mip_solution_limit"] = shot_solution_limit_state.as_trace_dict()
        if shot_unsupported_backend_features:
            summary["unsupported_backend_features"] = sorted(shot_unsupported_backend_features)
        if external_hook_call_counts:
            summary["external_hooks"] = _external_hooks_summary()
        fixed_nlp_candidates_added = sum(fixed_nlp_manager.added_source_counts.values())
        summary["fixed_nlp_candidate_count"] = int(fixed_nlp_candidates_added)
        summary["fixed_nlp_candidate_source_counts"] = {
            str(source): int(count)
            for source, count in sorted(fixed_nlp_manager.added_source_counts.items())
        }
        summary["fixed_nlp_call_count"] = int(fixed_nlp_call_count)
        summary["fixed_nlp_cache_hit_count"] = int(fixed_nlp_cache_hits)
        summary["fixed_nlp_call_source_counts"] = {
            str(source): int(count)
            for source, count in sorted(fixed_nlp_call_source_counts.items())
        }
        summary["fixed_nlp_call_status_counts"] = {
            str(status): int(count)
            for status, count in sorted(fixed_nlp_call_status_counts.items())
        }
        summary["fixed_nlp_scheduler"] = fixed_nlp_manager.scheduler_trace()
        summary["rejected_incumbent_count"] = int(rejected_incumbents)
        if interior_point_store is not None:
            interior_counts = Counter(record.source for record in interior_point_store.records)
            summary["interior_point_count"] = int(len(interior_point_store.records))
            summary["interior_point_source_counts"] = {
                str(source): int(count) for source, count in sorted(interior_counts.items())
            }
        if initial_poa_trace is not None:
            poa_cuts = initial_poa_trace.get("cuts_added", 0)
            poa_provenance_cuts = initial_poa_trace.get("provenance_cuts_added", 0)
            summary["initial_poa_cuts"] = int(poa_cuts) if isinstance(poa_cuts, int) else 0
            summary["initial_poa_provenance_cuts"] = (
                int(poa_provenance_cuts) if isinstance(poa_provenance_cuts, int) else 0
            )
        repair_actions: list[dict[str, object]] = []
        reduction_events: list[dict[str, object]] = []
        for iteration_record in trace_iterations:
            raw_repair_actions = iteration_record.get("repair_actions", [])
            if isinstance(raw_repair_actions, list):
                repair_actions.extend(
                    action for action in raw_repair_actions if isinstance(action, dict)
                )
            raw_reduction_events = iteration_record.get("reduction_cuts", [])
            if isinstance(raw_reduction_events, list):
                reduction_events.extend(
                    event for event in raw_reduction_events if isinstance(event, dict)
                )
        summary["master_repair_attempt_count"] = sum(
            1 for action in repair_actions if action.get("attempted")
        )
        summary["master_repair_success_count"] = sum(
            1 for action in repair_actions if action.get("status") == "repaired"
        )
        summary["master_repair_failure_count"] = sum(
            1 for action in repair_actions if action.get("status") == "failed"
        )
        summary["master_repair_loop_count"] = sum(
            1 for action in repair_actions if action.get("status") == "loop_detected"
        )
        summary["reduction_cut_added_count"] = sum(
            1 for event in reduction_events if event.get("status") == "added"
        )
        summary["reduction_cut_skipped_count"] = sum(
            1 for event in reduction_events if event.get("status") == "skipped"
        )
        convex_bounding_records: list[dict[str, object]] = []
        for iteration_record in trace_iterations:
            raw_convex_bounding = iteration_record.get("convex_bounding")
            if isinstance(raw_convex_bounding, dict):
                convex_bounding_records.append(cast(dict[str, object], raw_convex_bounding))
        summary["convex_bounding_solve_count"] = sum(
            1 for record in convex_bounding_records if bool(record.get("attempted"))
        )
        summary["convex_bounding_bound_update_count"] = sum(
            1 for record in convex_bounding_records if bool(record.get("bound_updated"))
        )
        if has_unresolved:
            bound_validity = "uncertified"
        elif final_lb is not None:
            bound_validity = "global"
        elif final_heuristic_lb is not None:
            bound_validity = "heuristic"
        else:
            bound_validity = "unavailable"
        trace = {
            "schema_version": 1,
            "solver": "mip-nlp",
            "method": method_name,
            "profile": mip_nlp_profile,
            "shot_options": (
                mip_nlp_shot_config.as_trace_dict() if mip_nlp_shot_config is not None else {}
            ),
            "iterations": trace_iterations,
            "summary": summary,
            "termination_reason": final_reason,
            "master_bound_valid": bound_valid,
            "gap_certified": gap_certified,
            "bound_validity": bound_validity,
            "final_lb": final_lb,
            "final_ub": final_ub,
            "final_gap": final_gap,
            "heuristic_lb": final_heuristic_lb,
            "heuristic_gap": heuristic_gap,
            "certified_bound_source": certified_bound_source,
            "heuristic_bound_source": heuristic_bound_source,
        }
        if shot_solution_pool_degraded_reason is not None:
            trace["solution_pool_degraded_reason"] = shot_solution_pool_degraded_reason
        if initial_poa_trace is not None:
            trace["initial_poa"] = dict(initial_poa_trace)
        return trace

    def _fixed_nlp_status_name(attempt: _NLPAttempt) -> str:
        status = attempt.status
        if status is not None:
            return _trace_status(status)
        if attempt.x is not None:
            return "feasible"
        return "failed"

    def _fixed_nlp_warm_start(
        candidate: FixedNLPCandidate,
        preferred_start: Optional[np.ndarray],
    ) -> tuple[np.ndarray, str]:
        if preferred_start is not None:
            return np.asarray(preferred_start, dtype=np.float64), "regularized_master"
        return candidate.point.copy(), candidate.source

    def _record_fixed_nlp_trace(
        iteration_record: dict[str, object],
        candidate: FixedNLPCandidate,
        *,
        status: str,
        objective: Optional[float],
        incumbent_update: str,
        warm_start_source: str,
    ) -> None:
        calls = iteration_record.get("fixed_nlp_calls")
        if not isinstance(calls, list):
            calls = []
            iteration_record["fixed_nlp_calls"] = calls
        trace = candidate.trace_dict()
        trace.update(
            {
                "status": status,
                "objective": _trace_value(objective),
                "incumbent_update": incumbent_update,
                "warm_start_source": warm_start_source,
            }
        )
        calls.append(trace)

    def _record_interior_point(
        x: np.ndarray,
        source: str,
        metadata: Optional[dict[str, object]] = None,
    ) -> bool:
        if interior_point_store is None:
            return False
        record = interior_point_store.add(
            x,
            source=source,
            metadata=metadata,
            evaluator=evaluator,
            constraint_senses=decomp.constraint_senses,
            require_feasible=True,
        )
        return record is not None

    def _shot_disabled_relaxation_trace() -> Optional[dict[str, object]]:
        if mip_nlp_profile != "shot" or mip_nlp_shot_config is None:
            return None
        phase = mip_nlp_shot_config.relaxation_phase
        return {
            "phase": phase,
            "enabled": False,
            "attempted": False,
            "status": "disabled",
            "fallback_reason": f"relaxation_phase={phase}",
            "cuts_added": 0,
            "provenance_cuts_added": 0,
            "objective_bound": None,
            "objective_bound_valid": False,
            "node_count": 0,
        }

    def _shot_objective_cutoff() -> Optional[float]:
        if incumbent_obj is None or not master_bound_valid:
            return None
        cutoff = _master_objective_from_evaluator(incumbent_obj)
        if cutoff is None:
            return None
        if not np.isfinite(cutoff):
            return None
        return cutoff + 1e-8 * (1.0 + abs(cutoff))

    def _master_confirm_threshold() -> Optional[float]:
        """Master-units bound below which the HiGHS cross-solve is skipped (#1658).

        ``None`` (cross-check every claim) until OA holds an incumbent and a
        certified bound, and whenever the master is not a valid relaxation.
        Otherwise the lower of the bound that closes at least half of the
        certified gap and the bound that closes the gap outright. The closing
        window uses ``max(|UB|, |certified_LB|)``, which is at least
        :func:`optimality_gap`'s own denominator for any bound between the two,
        so a master that would close the gap is never skipped.
        """
        if (
            str(milp_solver).lower() != "highs"
            or not _highs_master_confirm_on_demand_enabled()
            or not master_bound_valid
            or local_cut_added
        ):
            return None
        lb_c = _trace_value(certified_LB)
        ub_now = _trace_value(UB)
        if lb_c is None or ub_now is None or not (np.isfinite(lb_c) and np.isfinite(ub_now)):
            return None
        if ub_now <= lb_c:
            return None
        window = max(requested_abs_gap(), float(gap_tolerance) * max(abs(ub_now), abs(lb_c)))
        threshold = min(lb_c + 0.5 * (ub_now - lb_c), ub_now - window)
        return _master_objective_from_evaluator(threshold)

    def _shot_master_controls() -> tuple[
        dict[str, object], Optional[np.ndarray], Optional[float], Optional[int], Optional[float]
    ]:
        if mip_nlp_profile != "shot" or mip_nlp_shot_config is None:
            return {}, None, None, None, None

        start_requested = incumbent is not None
        cutoff_requested = _shot_objective_cutoff() is not None
        objective_cutoff = _shot_objective_cutoff() if shot_master_backend_supported else None
        mip_start = incumbent if start_requested and shot_master_backend_supported else None
        mip_start_objective = _master_objective_from_evaluator(incumbent_obj)
        limit = shot_solution_limit_state.requested_limit if shot_solution_limit_state else None

        if start_requested and not shot_master_backend_supported:
            shot_unsupported_backend_features.add("mip_start")
        if cutoff_requested and not shot_master_backend_supported:
            shot_unsupported_backend_features.add("objective_cutoff")

        unsupported_reason = None
        if not shot_master_backend_supported:
            unsupported_reason = "requires milp_solver='gurobi'"
        trace = {
            "backend": str(milp_solver),
            "backend_supported": bool(shot_master_backend_supported),
            "mip_start": {
                "requested": bool(start_requested),
                "supported": bool(shot_master_backend_supported),
                "applied": bool(mip_start is not None),
                "degraded_reason": unsupported_reason if start_requested else None,
            },
            "objective_cutoff": {
                "requested": bool(cutoff_requested),
                "supported": bool(shot_master_backend_supported),
                "applied": bool(objective_cutoff is not None),
                "value": _trace_value(objective_cutoff),
                "degraded_reason": unsupported_reason if cutoff_requested else None,
            },
            "mip_solution_limit": (
                shot_solution_limit_state.as_trace_dict()
                if shot_solution_limit_state is not None
                else {
                    "strategy": "none",
                    "enabled": False,
                    "supported": bool(shot_master_backend_supported),
                    "limit": None,
                    "raw_limit": None,
                    "capacity": 0,
                    "updates": 0,
                    "last_update_reason": "disabled",
                    "degraded_reason": None,
                }
            ),
        }
        return trace, mip_start, objective_cutoff, limit, mip_start_objective

    def _maybe_update_convex_bounding_bound(iteration: int, elapsed: float) -> dict[str, object]:
        nonlocal mip_count
        enabled = bool(
            mip_nlp_profile == "shot" and not (master_bound_valid and not local_cut_added)
        )
        rows, rhs, local_excluded, integer_excluded = _global_valid_master_cut_rows(cut_provenance)
        trace: dict[str, object] = {
            "iteration": int(iteration),
            "enabled": enabled,
            "attempted": False,
            "status": "disabled" if not enabled else "pending",
            "reason": "primary_master_certified" if not enabled else None,
            "global_cut_count": int(len(rows)),
            "local_cut_excluded_count": int(local_excluded),
            "integer_cut_excluded_count": int(integer_excluded),
            "bound_before": _trace_value(certified_LB),
            "objective_bound": None,
            "bound_after": _trace_value(certified_LB),
            "bound_updated": False,
            "master_status": None,
            "node_count": 0,
        }
        if not enabled:
            return trace
        if not decomp.master_bound_valid:
            trace.update(
                {
                    "status": "unavailable",
                    "reason": "objective_not_globally_boundable",
                }
            )
            return trace
        remaining = max(float(time_limit) - float(elapsed), 0.0)
        if remaining <= 0.0:
            trace.update({"status": "skipped", "reason": "time_limit"})
            return trace
        trace.update({"attempted": True, "status": "running"})
        try:
            result = _solve_master_milp(
                decomp.linear_A_rows,
                decomp.linear_b_rows,
                decomp.linear_senses,
                rows,
                rhs,
                n_vars,
                decomp.integrality,
                decomp.lb,
                decomp.ub,
                decomp.obj_coeffs,
                decomp.obj_is_linear,
                decomp.master_bound_valid,
                time_limit=remaining,
                gap_tolerance=master_gap_tolerance(gap_tolerance, UB),
                add_slack=False,
                max_slack=max_slack,
                oa_penalty_factor=oa_penalty_factor,
                oa_cut_relaxable=None,
                use_objective_epigraph=(not decomp.obj_is_linear and decomp.oa_objective_is_convex),
                milp_solver=milp_solver,
                solution_pool=False,
                num_solution_iteration=1,
                mip_start=None,
                mip_start_objective=None,
                objective_cutoff=None,
                mip_solution_limit=None,
                integer_binary_expansion=integer_binary_expansion,
            )
            mip_count += 1
        except Exception as exc:
            trace.update(
                {
                    "status": "failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "bound_after": _trace_value(certified_LB),
                }
            )
            return trace

        status_name = "none" if result is None else _trace_status(result.status)
        trace["master_status"] = status_name
        trace["node_count"] = int(getattr(result, "node_count", 0) or 0)
        if result is None or result.bound is None:
            trace.update(
                {
                    "status": "no_bound",
                    "reason": f"master_status={status_name}",
                    "bound_after": _trace_value(certified_LB),
                }
            )
            return trace

        objective_bound = _evaluator_objective_from_master(result.bound)
        updated = _promote_certified_bound(objective_bound, "convex_bounding")
        trace.update(
            {
                "status": "bound_updated" if updated else "no_bound_update",
                "reason": None,
                "objective_bound": _trace_value(objective_bound),
                "bound_after": _trace_value(certified_LB),
                "bound_updated": bool(updated),
            }
        )
        return trace

    def _shot_reduction_cuts_enabled() -> bool:
        return bool(
            mip_nlp_profile == "shot"
            and mip_nlp_shot_config is not None
            and mip_nlp_shot_config.reduction_cuts
            and not master_bound_valid
        )

    def _drop_active_reduction_cuts(reason: str) -> int:
        nonlocal reduction_cut_incumbent_key
        if not active_reduction_cut_indices:
            return 0
        keep_indices = [
            idx for idx in range(len(oa_A_rows)) if idx not in active_reduction_cut_indices
        ]
        removed = len(oa_A_rows) - len(keep_indices)
        oa_A_rows[:] = [oa_A_rows[idx] for idx in keep_indices]
        oa_b_rows[:] = [oa_b_rows[idx] for idx in keep_indices]
        if oa_cut_relaxable:
            oa_cut_relaxable[:] = [oa_cut_relaxable[idx] for idx in keep_indices]
        cut_provenance.remove_source("reduction")
        active_reduction_cut_indices.clear()
        reduction_cut_incumbent_key = None
        logger.info("OA: dropped %d active primal reduction cut(s): %s", removed, reason)
        return removed

    def _maybe_add_primal_reduction_cut(iteration: int) -> Optional[dict[str, object]]:
        nonlocal local_cut_added, reduction_cut_incumbent_key
        if not _shot_reduction_cuts_enabled():
            return None
        event = {
            "iteration": int(iteration),
            "enabled": True,
        }
        if incumbent_obj is None:
            trace = _add_primal_reduction_cut(
                decomp,
                incumbent,
                incumbent_obj,
                oa_A_rows,
                oa_b_rows,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
            )
            trace.update(event)
            return trace

        incumbent_key = float(incumbent_obj)
        if reduction_cut_incumbent_key is not None and abs(
            reduction_cut_incumbent_key - incumbent_key
        ) <= 1e-9 * (1.0 + abs(incumbent_key)):
            return {
                **event,
                "status": "skipped",
                "reason": "already_active_for_incumbent",
                "source": "reduction",
                "global_valid": False,
                "local_valid": True,
                "cutoff": None,
                "incumbent_objective": _trace_value(incumbent_key),
            }

        dropped = _drop_active_reduction_cuts("incumbent_changed")
        row_index = len(oa_A_rows)
        trace = _add_primal_reduction_cut(
            decomp,
            incumbent,
            incumbent_obj,
            oa_A_rows,
            oa_b_rows,
            oa_cut_relaxable=oa_cut_relaxable,
            cut_provenance=cut_provenance,
        )
        trace.update(event)
        trace["dropped_previous"] = int(dropped)
        if trace.get("status") == "added":
            active_reduction_cut_indices.add(row_index)
            reduction_cut_incumbent_key = incumbent_key
            local_cut_added = True
        return trace

    def _attempt_master_repair(
        *,
        iteration: int,
        master_objective_cutoff: Optional[float],
        master_solution_limit: Optional[int],
        elapsed: float,
    ):
        nonlocal mip_count
        action: dict[str, object] = {
            "iteration": int(iteration),
            "attempted": False,
            "status": "disabled",
            "reason": "master_repair_disabled",
            "reset_objective_cutoff": False,
            "reset_mip_solution_limit": False,
            "dropped_reduction_cuts": 0,
            "master_status": None,
            "node_count": 0,
        }
        if not (
            mip_nlp_profile == "shot"
            and mip_nlp_shot_config is not None
            and mip_nlp_shot_config.master_repair
        ):
            return None, action

        action.update(
            {
                "attempted": True,
                "status": "running",
                "reason": None,
                "reset_objective_cutoff": bool(master_objective_cutoff is not None),
                "reset_mip_solution_limit": bool(master_solution_limit is not None),
                "dropped_reduction_cuts": int(_drop_active_reduction_cuts("master_infeasible")),
            }
        )
        try:
            repaired = _solve_master_milp(
                decomp.linear_A_rows,
                decomp.linear_b_rows,
                decomp.linear_senses,
                oa_A_rows,
                oa_b_rows,
                n_vars,
                decomp.integrality,
                decomp.lb,
                decomp.ub,
                decomp.obj_coeffs,
                decomp.obj_is_linear,
                master_bound_valid,
                time_limit=max(time_limit - elapsed, 0.0),
                gap_tolerance=master_gap_tolerance(gap_tolerance, UB),
                add_slack=True,
                max_slack=max_slack,
                oa_penalty_factor=oa_penalty_factor,
                oa_cut_relaxable=oa_cut_relaxable,
                use_objective_epigraph=(not decomp.obj_is_linear and decomp.oa_objective_is_convex),
                milp_solver=milp_solver,
                solution_pool=False,
                num_solution_iteration=1,
                mip_start=None,
                mip_start_objective=None,
                objective_cutoff=None,
                mip_solution_limit=None,
                integer_binary_expansion=integer_binary_expansion,
            )
            mip_count += 1
        except Exception as exc:
            action.update(
                {
                    "status": "failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            return None, action

        status_name = "none" if repaired is None else _trace_status(repaired.status)
        action["master_status"] = status_name
        action["node_count"] = int(getattr(repaired, "node_count", 0) or 0)
        if repaired is None or repaired.x is None:
            action.update({"status": "failed", "reason": f"master_status={status_name}"})
            return None, action
        if status_name not in {"optimal", "iteration_limit", "time_limit"}:
            action.update({"status": "failed", "reason": f"master_status={status_name}"})
            return None, action

        repaired_x = np.asarray(repaired.x, dtype=np.float64).reshape(-1)
        if repaired_x.size < n_vars:
            action.update(
                {
                    "status": "failed",
                    "reason": f"master_solution_size={repaired_x.size}",
                }
            )
            return None, action

        assignment_key = _integer_assignment_key(decomp, repaired_x[:n_vars])
        action["integer_assignment"] = list(assignment_key)
        if assignment_key in repaired_assignment_keys:
            action.update(
                {
                    "status": "loop_detected",
                    "reason": "repaired_integer_assignment_repeated",
                }
            )
            return None, action

        repaired_assignment_keys.add(assignment_key)
        action.update({"status": "repaired", "reason": None})
        return repaired, action

    # If no integer variables, just solve the NLP directly
    if len(decomp.int_indices) == 0:
        _cont_attempt = _coerce_nlp_attempt(
            _solve_nlp_relaxation(
                evaluator,
                decomp.lb,
                decomp.ub,
                nlp_solver,
                initial_point=initial_point,
                return_attempt=True,
                max_wall_time=_remaining_wall(t_start, time_limit),
            )
        )
        x_sol, obj = _cont_attempt.x, _cont_attempt.objective
        wall_time = time.perf_counter() - t_start
        # #1501: convexity alone is not a certificate -- the solve must have
        # converged on a smooth model, and a failed solve proves nothing.
        verdict = _integer_free_nlp_verdict(
            _cont_attempt,
            decomp,
            evaluator,
            model,
            heuristic_nonconvex=heuristic_nonconvex,
            gap_tolerance=gap_tolerance,
        )
        certified, certified_infeasible = verdict.certified, verdict.certified_infeasible
        if x_sol is not None:
            assert obj is not None  # an accepted NLP point carries its objective
            # See ``_continuous_model_is_certified_convex``: one local NLP solve is
            # a global proof only on a convex model, and its bound is the KKT
            # certificate's rigorous one, never the NLP's objective (#2550).
            x_sol, obj, bound_internal = _integer_free_published(verdict, x_sol, obj)
            UB = float(obj)
            if bound_internal is not None:
                LB = float(bound_internal)
                _promote_certified_bound(bound_internal, "continuous_nlp")
            return SolveResult(
                status="optimal" if certified else "feasible",
                objective=_obj_sign * obj,
                bound=_obj_sign * bound_internal if bound_internal is not None else None,
                gap=_reported_gap(obj, bound_internal, abs_tol=requested_abs_gap()),
                gap_certified=certified,
                x=_build_x_dict(x_sol, model),
                wall_time=wall_time,
                mip_nlp_trace=_build_mip_nlp_trace(
                    "continuous_nlp_optimal" if certified else "continuous_nlp_local"
                ),
            )
        return SolveResult(
            status="infeasible" if certified_infeasible else "no_feasible_point",
            gap_certified=certified_infeasible,
            objective=None,
            bound=None,
            gap=None,
            x=None,  # no incumbent -- see SolveResult.x's contract (#1105)
            wall_time=wall_time,
            mip_nlp_trace=_build_mip_nlp_trace("continuous_nlp_infeasible"),
        )

    def verified_candidate(x: np.ndarray, obj: float) -> Optional[tuple[np.ndarray, float]]:
        """The point and objective to adopt as OA's incumbent, or ``None``.

        ``UB`` ends the loop (``LB >= UB - tol``) and is what the published gap is
        measured against, so it may only come from a point the exit gate would
        publish. The fixed-NLP path screened candidates at an *absolute* ``1e-4``
        on each row as written (``_is_primal_feasible``), and the ECP path at an
        absolute ``1e-6``; neither is invariant under row scaling. Measured
        (#1537): ``flay03m`` with each row multiplied by ``10**U(-6, 6)`` admitted
        two iteration-limited fixed-NLP points at objectives 39.10 and 27.16
        against an optimum of 48.99, each violating a row scaled by ``5e-6`` by
        ``3e-5`` -- about 6.5 in the row's own units. The second ended OA with
        ``LB > UB``, which then withdrew the (valid) master bound. Using the exit
        gate's own arbiter here means a candidate is refused exactly when it could
        not have been published, so no publishable incumbent is lost.

        The best refused candidate is kept in ``best_refused`` and returned,
        UNVERIFIED, only if the loop ends with no verified incumbent -- which is
        what the exit gate already did with it before this screen existed. It is a
        diagnostic for a direct caller of this function, never a bound. Measured on
        ``portfol_roundlot`` (unscaled): the fixed NLP's point misses row 5 by
        2.6e-6 (allowed 1e-6); dropping it outright left the fallback cold, and the
        solve lost the certificate it earns from that start. (The #1059 route has
        since stopped warm-starting its fallback from the route's point; see
        ``_merge_route_and_fallback``.) Where ``Model.solve``'s false-primal guard
        rejects it, the run reports its limit status rather than ``error`` (#2696,
        ``solver._withhold_unverified_route_incumbent``).
        """
        nonlocal rejected_incumbents, best_refused
        x_out, obj_out, refusal = _exit_verified_incumbent(model, x, obj, _obj_sign, warn=False)
        if refusal is not None:
            rejected_incumbents += 1
            logger.debug("OA: candidate incumbent %.12g refused: %s", obj, refusal)
            if best_refused is None or obj < best_refused[1]:
                best_refused = (np.asarray(x, dtype=np.float64).copy(), float(obj))
            return None
        return x_out, float(obj_out)

    def accept_incumbent(
        x: np.ndarray,
        obj: float,
        multipliers: Optional[np.ndarray],
    ) -> bool:
        nonlocal UB, incumbent, incumbent_obj, incumbent_derivative_data
        candidate = verified_candidate(x, obj)
        if candidate is None:
            return False
        x, obj = candidate
        UB = float(obj)
        incumbent = np.asarray(x, dtype=np.float64).copy()
        incumbent_obj = float(obj)
        if derivative_regularization:
            assert add_regularization is not None
            incumbent_derivative_data = _build_derivative_regularization_data(
                decomp,
                add_regularization,
                incumbent,
                multipliers,
            )
        _record_interior_point(incumbent, "incumbent", {"objective": float(obj)})
        return True

    if init_strategy == "rNLP":
        relax_attempt = None
        if derivative_regularization:
            relax_attempt = _solve_nlp_relaxation(
                evaluator,
                decomp.lb,
                decomp.ub,
                nlp_solver,
                initial_point=_root_relaxation_start(model, initial_point, decomp),
                return_attempt=True,
                max_wall_time=_remaining_wall(t_start, time_limit),
            )
            x_relax, obj_relax = relax_attempt.x, relax_attempt.objective
        else:
            x_relax, obj_relax = _solve_nlp_relaxation(
                evaluator,
                decomp.lb,
                decomp.ub,
                nlp_solver,
                initial_point=_root_relaxation_start(model, initial_point, decomp),
                max_wall_time=_remaining_wall(t_start, time_limit),
            )

        if x_relax is not None:
            _add_oa_cuts(
                evaluator,
                x_relax,
                n_vars,
                n_cons,
                decomp.constraint_senses,
                oa_A_rows,
                oa_b_rows,
                decomp.obj_is_linear,
                decomp.oa_cut_mask,
                decomp.oa_objective_is_convex,
                equality_relaxation=equality_relaxation,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
            )
            # Check if relaxation solution is already integer-feasible.
            _record_interior_point(x_relax, "nlp_relaxation", {"objective": float(obj_relax)})
            if mip_nlp_profile == "shot":
                fixed_nlp_manager.add(
                    x_relax,
                    source="lp_relaxation",
                    objective=obj_relax,
                    iteration=-1,
                )
            is_int_feasible = all(
                abs(x_relax[idx] - round(x_relax[idx])) < 1e-5 for idx in decomp.int_indices
            )
            if is_int_feasible and obj_relax is not None:
                multipliers = relax_attempt.multipliers if relax_attempt is not None else None
                accept_incumbent(x_relax, obj_relax, multipliers)
        else:
            # NLP relaxation failed; generate initial cuts at the deterministic midpoint.
            x_mid = _default_nlp_start(decomp.lb, decomp.ub)
            _add_oa_cuts(
                evaluator,
                x_mid,
                n_vars,
                n_cons,
                decomp.constraint_senses,
                oa_A_rows,
                oa_b_rows,
                decomp.obj_is_linear,
                decomp.oa_cut_mask,
                decomp.oa_objective_is_convex,
                equality_relaxation=equality_relaxation,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
            )
    elif init_strategy == "fp":
        fp_iterations = _fp_iteration_count(
            max_iterations,
            fp_config.iteration_limit,
            default_cap=10,
        )
        fp_result = _run_feasibility_pump(
            model,
            decomp,
            nlp_solver=nlp_solver,
            initial_point=initial_point,
            time_limit=max(time_limit - (time.perf_counter() - t_start), 0.0),
            gap_tolerance=gap_tolerance,
            max_iterations=fp_iterations,
            feasibility_norm=fp_config.feasibility_norm,
            add_no_good_cuts=fp_config.add_no_good_cuts,
            fp_main_norm=fp_config.main_norm,
            fp_mipgap=fp_config.mipgap,
            fp_discrete_only=fp_config.discrete_only,
            fp_projzerotol=fp_config.projzerotol,
            milp_solver=milp_solver,
        )
        x_cut = fp_result.best_x if fp_result.best_x is not None else fp_result.best_near_x
        if x_cut is None:
            x_cut = _default_nlp_start(decomp.lb, decomp.ub)
        _add_oa_cuts(
            evaluator,
            x_cut,
            n_vars,
            n_cons,
            decomp.constraint_senses,
            oa_A_rows,
            oa_b_rows,
            decomp.obj_is_linear,
            decomp.oa_cut_mask,
            decomp.oa_objective_is_convex,
            equality_relaxation=equality_relaxation,
            oa_cut_relaxable=oa_cut_relaxable,
            cut_provenance=cut_provenance,
        )
        if fp_result.best_x is not None and fp_result.best_obj is not None:
            accept_incumbent(fp_result.best_x, fp_result.best_obj, None)
    else:
        x_seed = _build_initial_strategy_point(decomp, init_strategy, initial_point)
        if ecp_mode:
            _add_oa_cuts(
                evaluator,
                x_seed,
                n_vars,
                n_cons,
                decomp.constraint_senses,
                oa_A_rows,
                oa_b_rows,
                decomp.obj_is_linear,
                decomp.oa_cut_mask,
                decomp.oa_objective_is_convex,
                equality_relaxation=equality_relaxation,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
            )
            if _is_primal_feasible(evaluator, x_seed):
                accept_incumbent(x_seed, float(evaluator.evaluate_objective(x_seed)), None)
        else:
            init_attempt = None
            if derivative_regularization:
                nlp_subproblem_count += 1
                init_attempt = _solve_nlp_subproblem(
                    evaluator,
                    decomp.lb,
                    decomp.ub,
                    decomp.int_indices,
                    x_seed,
                    nlp_solver,
                    initial_point=x_seed,
                    return_attempt=True,
                    max_wall_time=_remaining_wall(t_start, time_limit),
                )
                x_init, obj_init = init_attempt.x, init_attempt.objective
            else:
                nlp_subproblem_count += 1
                x_init, obj_init = _solve_nlp_subproblem(
                    evaluator,
                    decomp.lb,
                    decomp.ub,
                    decomp.int_indices,
                    x_seed,
                    nlp_solver,
                    initial_point=x_seed,
                    max_wall_time=_remaining_wall(t_start, time_limit),
                )
            x_cut = x_init if x_init is not None else x_seed
            _add_oa_cuts(
                evaluator,
                x_cut,
                n_vars,
                n_cons,
                decomp.constraint_senses,
                oa_A_rows,
                oa_b_rows,
                decomp.obj_is_linear,
                decomp.oa_cut_mask,
                decomp.oa_objective_is_convex,
                equality_relaxation=equality_relaxation,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
            )
            if x_init is not None and obj_init is not None:
                multipliers = init_attempt.multipliers if init_attempt is not None else None
                accept_incumbent(x_init, obj_init, multipliers)

    if initial_poa_trace is not None and initial_poa_trace["enabled"]:
        if not oa_A_rows:
            initial_poa_trace.update(
                {
                    "status": "skipped",
                    "fallback_reason": "no_initial_polyhedral_cuts",
                }
            )
        else:
            cuts_before = len(oa_A_rows)
            provenance_before = len(cut_provenance.records)
            bound_before = _trace_value(LB)
            initial_poa_trace.update(
                {
                    "attempted": True,
                    "status": "running",
                    "fallback_reason": None,
                    "bound_before": bound_before,
                }
            )
            try:
                poa_result = _solve_initial_poa_master(
                    decomp,
                    oa_A_rows,
                    oa_b_rows,
                    master_bound_valid=master_bound_valid,
                    time_limit=max(time_limit - (time.perf_counter() - t_start), 0.0),
                    gap_tolerance=gap_tolerance,
                    add_slack=add_slack,
                    max_slack=max_slack,
                    oa_penalty_factor=oa_penalty_factor,
                    oa_cut_relaxable=oa_cut_relaxable,
                    milp_solver=milp_solver,
                    integer_binary_expansion=integer_binary_expansion,
                )
                mip_count += 1
            except Exception as exc:
                initial_poa_trace.update(
                    {
                        "status": "fallback",
                        "fallback_reason": f"{type(exc).__name__}: {exc}",
                        "bound_after": _trace_value(LB),
                    }
                )
            else:
                status_name = "none" if poa_result is None else _trace_status(poa_result.status)
                if poa_result is None or poa_result.x is None:
                    initial_poa_trace.update(
                        {
                            "status": "fallback",
                            "fallback_reason": f"master_status={status_name}",
                            "bound_after": _trace_value(LB),
                        }
                    )
                elif status_name not in {"optimal", "iteration_limit"}:
                    initial_poa_trace.update(
                        {
                            "status": "fallback",
                            "fallback_reason": f"master_status={status_name}",
                            "node_count": int(getattr(poa_result, "node_count", 0) or 0),
                            "bound_after": _trace_value(LB),
                        }
                    )
                else:
                    poa_x = np.asarray(poa_result.x, dtype=np.float64).reshape(-1)
                    if poa_x.size < n_vars:
                        initial_poa_trace.update(
                            {
                                "status": "fallback",
                                "fallback_reason": f"master_solution_size={poa_x.size}",
                                "node_count": int(getattr(poa_result, "node_count", 0) or 0),
                                "bound_after": _trace_value(LB),
                            }
                        )
                    else:
                        x_poa = np.clip(
                            poa_x[:n_vars],
                            decomp.lb,
                            decomp.ub,
                        )
                        objective_bound = None
                        if master_bound_valid and poa_result.bound is not None:
                            objective_bound = _evaluator_objective_from_master(poa_result.bound)
                            if objective_bound is not None:
                                if not local_cut_added:
                                    _promote_certified_bound(objective_bound, "initial_poa")
                                else:
                                    _record_heuristic_bound(objective_bound, "initial_poa")
                        stored_poa_interior = _record_interior_point(
                            x_poa,
                            "initial_poa",
                            {
                                "objective_bound": _trace_value(objective_bound),
                                "node_count": int(getattr(poa_result, "node_count", 0) or 0),
                            },
                        )
                        fixed_nlp_manager.add(
                            x_poa,
                            source="lp_relaxation",
                            objective=objective_bound,
                            iteration=-1,
                        )
                        interior_candidates = 1 if stored_poa_interior else 0
                        _add_oa_cuts(
                            evaluator,
                            x_poa,
                            n_vars,
                            n_cons,
                            decomp.constraint_senses,
                            oa_A_rows,
                            oa_b_rows,
                            decomp.obj_is_linear,
                            decomp.oa_cut_mask,
                            decomp.oa_objective_is_convex,
                            equality_relaxation=equality_relaxation,
                            oa_cut_relaxable=oa_cut_relaxable,
                            cut_provenance=cut_provenance,
                            constraint_source="initial_poa",
                        )
                        cuts_added = int(len(oa_A_rows) - cuts_before)
                        provenance_added = int(len(cut_provenance.records) - provenance_before)
                        initial_poa_trace.update(
                            {
                                "status": "seeded" if cuts_added else "no_new_cuts",
                                "fallback_reason": None,
                                "cuts_added": cuts_added,
                                "provenance_cuts_added": provenance_added,
                                "objective_bound": _trace_value(objective_bound),
                                "objective_bound_valid": bool(
                                    master_bound_valid and objective_bound is not None
                                ),
                                "bound_after": _trace_value(LB),
                                "interior_point_candidates": int(interior_candidates),
                                "interior_points_stored": int(interior_candidates),
                                "node_count": int(getattr(poa_result, "node_count", 0) or 0),
                            }
                        )

    # 3. Main OA loop
    for iteration in range(max_iterations):
        elapsed = time.perf_counter() - t_start
        if elapsed >= time_limit:
            logger.info("OA: Time limit reached at iteration %d", iteration)
            termination_reason = "time_limit"
            break

        # a. Solve master MILP
        cuts_before = len(oa_A_rows)
        provenance_before = len(cut_provenance.records)
        cut_source_counts_before = cut_provenance.source_counts()
        nlp_before = nlp_subproblem_count
        feasibility_before = feasibility_subproblem_count
        lb_before = _trace_value(LB)
        ub_before = _trace_value(UB)
        external_hook_events: list[dict[str, object]] = []
        termination_event = _maybe_run_termination_hook(iteration)
        if termination_event is not None:
            external_hook_events.append(termination_event)
            if termination_event["requested"]:
                termination_reason = "user_termination"
                trace_iterations.append(
                    {
                        "index": int(iteration),
                        "master_status": "not_run",
                        "lb_before": lb_before,
                        "ub_before": ub_before,
                        "lb": _trace_value(LB),
                        "ub": _trace_value(UB),
                        "gap": _trace_value(_compute_gap(LB, UB)),
                        "cuts_added": 0,
                        "cuts_total": int(len(oa_A_rows)),
                        "provenance_cuts_added": 0,
                        "provenance_cuts_total": int(len(cut_provenance.records)),
                        "cuts_added_by_source": _cut_source_delta(cut_source_counts_before),
                        "nlp_subproblem_count": 0,
                        "feasibility_subproblem_count": 0,
                        "solution_pool_candidates": 0,
                        "node_count": 0,
                        "repair_actions": [],
                        "reduction_cuts": [],
                        "relaxation_phase": _shot_disabled_relaxation_trace(),
                        "convex_bounding": None,
                        "master_controls": {},
                        "external_hooks": external_hook_events,
                        "termination_reason": termination_reason,
                    }
                )
                break
        reduction_cut_events: list[dict[str, object]] = []
        reduction_cut_event = _maybe_add_primal_reduction_cut(iteration)
        if reduction_cut_event is not None:
            reduction_cut_events.append(reduction_cut_event)
        relaxation_phase_record = _shot_disabled_relaxation_trace()
        if (
            mip_nlp_profile == "shot"
            and mip_nlp_shot_config is not None
            and mip_nlp_shot_config.relaxation_phase in _PERIODIC_RELAXATION_PHASES
        ):
            relaxation_phase_record = {
                "phase": mip_nlp_shot_config.relaxation_phase,
                "enabled": True,
                "attempted": True,
                "status": "running",
                "fallback_reason": None,
                "bound_before": _trace_value(LB),
                "cuts_added": 0,
                "provenance_cuts_added": 0,
                "objective_bound": None,
                "objective_bound_valid": False,
                "interior_point_candidates": 0,
                "interior_points_stored": 0,
                "node_count": 0,
            }
            relax_cuts_before = len(oa_A_rows)
            relax_provenance_before = len(cut_provenance.records)
            try:
                relax_result = _solve_initial_poa_master(
                    decomp,
                    oa_A_rows,
                    oa_b_rows,
                    master_bound_valid=master_bound_valid,
                    time_limit=max(time_limit - elapsed, 0.0),
                    gap_tolerance=gap_tolerance,
                    add_slack=add_slack,
                    max_slack=max_slack,
                    oa_penalty_factor=oa_penalty_factor,
                    oa_cut_relaxable=oa_cut_relaxable,
                    milp_solver=milp_solver,
                    integer_binary_expansion=integer_binary_expansion,
                )
                mip_count += 1
            except Exception as exc:
                relaxation_phase_record.update(
                    {
                        "status": "fallback",
                        "fallback_reason": f"{type(exc).__name__}: {exc}",
                        "bound_after": _trace_value(LB),
                    }
                )
            else:
                status_name = "none" if relax_result is None else _trace_status(relax_result.status)
                if relax_result is None or relax_result.x is None:
                    relaxation_phase_record.update(
                        {
                            "status": "fallback",
                            "fallback_reason": f"master_status={status_name}",
                            "bound_after": _trace_value(LB),
                        }
                    )
                elif status_name not in {"optimal", "iteration_limit"}:
                    relaxation_phase_record.update(
                        {
                            "status": "fallback",
                            "fallback_reason": f"master_status={status_name}",
                            "node_count": int(getattr(relax_result, "node_count", 0) or 0),
                            "bound_after": _trace_value(LB),
                        }
                    )
                else:
                    relax_x_raw = np.asarray(relax_result.x, dtype=np.float64).reshape(-1)
                    if relax_x_raw.size < n_vars:
                        relaxation_phase_record.update(
                            {
                                "status": "fallback",
                                "fallback_reason": f"master_solution_size={relax_x_raw.size}",
                                "node_count": int(getattr(relax_result, "node_count", 0) or 0),
                                "bound_after": _trace_value(LB),
                            }
                        )
                    else:
                        x_relax_phase = np.clip(relax_x_raw[:n_vars], decomp.lb, decomp.ub)
                        objective_bound = None
                        if master_bound_valid and relax_result.bound is not None:
                            objective_bound = _evaluator_objective_from_master(relax_result.bound)
                            if objective_bound is not None:
                                if not local_cut_added:
                                    _promote_certified_bound(objective_bound, "relaxation_phase")
                                else:
                                    _record_heuristic_bound(objective_bound, "relaxation_phase")
                        stored_relax_interior = _record_interior_point(
                            x_relax_phase,
                            "relaxation_phase",
                            {
                                "objective_bound": _trace_value(objective_bound),
                                "iteration": int(iteration),
                                "node_count": int(getattr(relax_result, "node_count", 0) or 0),
                            },
                        )
                        fixed_nlp_manager.add(
                            x_relax_phase,
                            source="lp_relaxation",
                            objective=objective_bound,
                            iteration=int(iteration),
                        )
                        _add_oa_cuts(
                            evaluator,
                            x_relax_phase,
                            n_vars,
                            n_cons,
                            decomp.constraint_senses,
                            oa_A_rows,
                            oa_b_rows,
                            decomp.obj_is_linear,
                            decomp.oa_cut_mask,
                            decomp.oa_objective_is_convex,
                            equality_relaxation=equality_relaxation,
                            oa_cut_relaxable=oa_cut_relaxable,
                            cut_provenance=cut_provenance,
                            constraint_source="relaxation_phase",
                        )
                        cuts_added = int(len(oa_A_rows) - relax_cuts_before)
                        provenance_added = int(
                            len(cut_provenance.records) - relax_provenance_before
                        )
                        relaxation_phase_record.update(
                            {
                                "status": "seeded" if cuts_added else "no_new_cuts",
                                "fallback_reason": None,
                                "cuts_added": cuts_added,
                                "provenance_cuts_added": provenance_added,
                                "objective_bound": _trace_value(objective_bound),
                                "objective_bound_valid": bool(
                                    master_bound_valid and objective_bound is not None
                                ),
                                "bound_after": _trace_value(LB),
                                "interior_point_candidates": int(1 if stored_relax_interior else 0),
                                "interior_points_stored": int(1 if stored_relax_interior else 0),
                                "node_count": int(getattr(relax_result, "node_count", 0) or 0),
                            }
                        )

        elapsed = time.perf_counter() - t_start
        if elapsed >= time_limit:
            logger.info("OA: Time limit reached after relaxation phase at iteration %d", iteration)
            termination_reason = "time_limit"
            trace_iterations.append(
                {
                    "index": int(iteration),
                    "master_status": "not_run",
                    "lb_before": lb_before,
                    "ub_before": ub_before,
                    "lb": _trace_value(LB),
                    "ub": _trace_value(UB),
                    "gap": _trace_value(_compute_gap(LB, UB)),
                    "cuts_added": int(len(oa_A_rows) - cuts_before),
                    "cuts_total": int(len(oa_A_rows)),
                    "provenance_cuts_added": int(len(cut_provenance.records) - provenance_before),
                    "provenance_cuts_total": int(len(cut_provenance.records)),
                    "cuts_added_by_source": _cut_source_delta(cut_source_counts_before),
                    "nlp_subproblem_count": int(nlp_subproblem_count - nlp_before),
                    "feasibility_subproblem_count": int(
                        feasibility_subproblem_count - feasibility_before
                    ),
                    "solution_pool_candidates": 0,
                    "node_count": 0,
                    "repair_actions": [],
                    "reduction_cuts": reduction_cut_events,
                    "relaxation_phase": relaxation_phase_record,
                    "master_controls": {},
                    "external_hooks": external_hook_events,
                    "termination_reason": termination_reason,
                }
            )
            break

        (
            master_control_trace,
            master_mip_start,
            master_objective_cutoff,
            master_solution_limit,
            master_mip_start_objective,
        ) = _shot_master_controls()

        # Fixed-point exit (#1710). ``iteration_state_key`` digests every input of
        # the master solve below (all but its wall budget) and every piece of loop
        # state the rest of the iteration reads. If it equals the key of the
        # previous iteration, and that iteration was replayable (deterministic
        # given its start state; see ``_iteration_replayable``), then this
        # iteration -- and every later one -- would repeat it exactly: same
        # master, same candidates, same fixed NLPs, same (zero) new cuts. The
        # bounds and incumbent held now are the ones the loop would hold forever,
        # so stopping returns exactly what the
        # ``_OA_NO_PROGRESS_ITERATIONS`` exit would have returned 50 iterations
        # later, with the same ``termination_reason``.
        iteration_state_key: Optional[bytes] = None
        # Digesting every OA row costs O(rows * n_vars) per iteration, so it is
        # done only when it can match: an iteration that changed the row count
        # (the ordinary OA pass, which adds cuts) cannot be a repeat of its
        # predecessor's start state.
        rows_now = (len(oa_A_rows), len(cut_provenance.records))
        rows_unchanged = rows_now == _rows_at_previous_master
        _rows_at_previous_master = rows_now
        if _fixed_point_exit_applicable and rows_unchanged:
            iteration_state_key = _state_fingerprint(
                decomp.linear_A_rows,
                decomp.linear_b_rows,
                decomp.linear_senses,
                oa_A_rows,
                oa_b_rows,
                oa_cut_relaxable,
                decomp.integrality,
                decomp.lb,
                decomp.ub,
                decomp.obj_coeffs,
                bool(decomp.obj_is_linear),
                bool(master_bound_valid),
                master_mip_start,
                master_mip_start_objective,
                master_objective_cutoff,
                master_solution_limit,
                LB,
                certified_LB,
                heuristic_LB,
                UB,
                incumbent,
                incumbent_obj,
                bool(local_cut_added),
                frozenset(unresolved_int_configs),
                len(cut_provenance.records),
                fixed_nlp_manager.state_signature(),
            )
        previous_state_key = _fixed_point_prev_key
        _fixed_point_prev_key = None
        if iteration_state_key is not None and iteration_state_key == previous_state_key:
            logger.info(
                "OA: iteration %d would repeat iteration %d exactly (same master, "
                "same loop state, no cuts added); stopping at the fixed point "
                "(LB=%s UB=%s)",
                iteration,
                iteration - 1,
                _trace_value(LB),
                _trace_value(UB),
            )
            termination_reason = "stalling"
            trace_iterations.append(
                {
                    "index": int(iteration),
                    "master_status": "not_run",
                    "lb_before": lb_before,
                    "ub_before": ub_before,
                    "lb": _trace_value(LB),
                    "ub": _trace_value(UB),
                    "gap": _trace_value(_compute_gap(LB, UB)),
                    "cuts_added": int(len(oa_A_rows) - cuts_before),
                    "cuts_total": int(len(oa_A_rows)),
                    "provenance_cuts_added": int(len(cut_provenance.records) - provenance_before),
                    "provenance_cuts_total": int(len(cut_provenance.records)),
                    "cuts_added_by_source": _cut_source_delta(cut_source_counts_before),
                    "nlp_subproblem_count": 0,
                    "feasibility_subproblem_count": 0,
                    "solution_pool_candidates": 0,
                    "node_count": 0,
                    "repair_actions": [],
                    "reduction_cuts": reduction_cut_events,
                    "relaxation_phase": relaxation_phase_record,
                    "master_controls": master_control_trace,
                    "external_hooks": external_hook_events,
                    "fixed_point": True,
                    "termination_reason": termination_reason,
                }
            )
            break

        master_result = _solve_master_milp(
            decomp.linear_A_rows,
            decomp.linear_b_rows,
            decomp.linear_senses,
            oa_A_rows,
            oa_b_rows,
            n_vars,
            decomp.integrality,
            decomp.lb,
            decomp.ub,
            decomp.obj_coeffs,
            decomp.obj_is_linear,
            master_bound_valid,
            time_limit=_master_time_budget(
                time_limit - elapsed,
                has_incumbent=incumbent is not None,
                checkin_remaining=(
                    None if master_checkin_deadline is None else master_checkin_deadline - elapsed
                ),
            ),
            gap_tolerance=master_gap_tolerance(gap_tolerance, UB),
            add_slack=add_slack,
            max_slack=max_slack,
            oa_penalty_factor=oa_penalty_factor,
            oa_cut_relaxable=oa_cut_relaxable,
            use_objective_epigraph=(not decomp.obj_is_linear and decomp.oa_objective_is_convex),
            milp_solver=milp_solver,
            solution_pool=solution_pool,
            num_solution_iteration=num_solution_iteration,
            mip_start=master_mip_start,
            mip_start_objective=master_mip_start_objective,
            objective_cutoff=master_objective_cutoff,
            mip_solution_limit=master_solution_limit,
            integer_binary_expansion=integer_binary_expansion,
            confirm_bound_from=_master_confirm_threshold(),
        )
        mip_count += 1
        convex_bounding_record = _maybe_update_convex_bounding_bound(
            iteration,
            time.perf_counter() - t_start,
        )

        from discopt.solvers import SolveStatus

        repair_actions: list[dict[str, object]] = []
        if master_result is None:
            logger.info("OA: Master MILP failed at iteration %d", iteration)
            termination_reason = "master_error"
            trace_iterations.append(
                {
                    "index": int(iteration),
                    "master_status": "error",
                    "lb_before": lb_before,
                    "ub_before": ub_before,
                    "lb": _trace_value(LB),
                    "ub": _trace_value(UB),
                    "gap": _trace_value(_compute_gap(LB, UB)),
                    "cuts_added": int(len(oa_A_rows) - cuts_before),
                    "cuts_total": int(len(oa_A_rows)),
                    "provenance_cuts_added": int(len(cut_provenance.records) - provenance_before),
                    "provenance_cuts_total": int(len(cut_provenance.records)),
                    "cuts_added_by_source": _cut_source_delta(cut_source_counts_before),
                    "nlp_subproblem_count": int(nlp_subproblem_count - nlp_before),
                    "feasibility_subproblem_count": int(
                        feasibility_subproblem_count - feasibility_before
                    ),
                    "solution_pool_candidates": 0,
                    "node_count": 0,
                    "repair_actions": [],
                    "reduction_cuts": reduction_cut_events,
                    "relaxation_phase": relaxation_phase_record,
                    "convex_bounding": convex_bounding_record,
                    "master_controls": master_control_trace,
                    "external_hooks": external_hook_events,
                    "termination_reason": termination_reason,
                }
            )
            break

        if master_result.status == SolveStatus.CUTOFF:
            cutoff_bound = master_result.bound
            if cutoff_bound is None:
                cutoff_bound = master_objective_cutoff
            if master_bound_valid and cutoff_bound is not None:
                evaluator_cutoff_bound = _evaluator_objective_from_master(cutoff_bound)
                if evaluator_cutoff_bound is not None:
                    if not local_cut_added:
                        _promote_certified_bound(evaluator_cutoff_bound, "primary_master_cutoff")
                    else:
                        _record_heuristic_bound(evaluator_cutoff_bound, "primary_master_cutoff")
            gap = _compute_gap(LB, UB)
            termination_reason = "gap" if _certified_gap_converged() else "master_cutoff"
            trace_iterations.append(
                {
                    "index": int(iteration),
                    "master_status": _trace_status(master_result.status),
                    "lb_before": lb_before,
                    "ub_before": ub_before,
                    "lb": _trace_value(LB),
                    "ub": _trace_value(UB),
                    "gap": _trace_value(gap),
                    "cuts_added": int(len(oa_A_rows) - cuts_before),
                    "cuts_total": int(len(oa_A_rows)),
                    "provenance_cuts_added": int(len(cut_provenance.records) - provenance_before),
                    "provenance_cuts_total": int(len(cut_provenance.records)),
                    "cuts_added_by_source": _cut_source_delta(cut_source_counts_before),
                    "nlp_subproblem_count": int(nlp_subproblem_count - nlp_before),
                    "feasibility_subproblem_count": int(
                        feasibility_subproblem_count - feasibility_before
                    ),
                    "solution_pool_candidates": 0,
                    "node_count": int(getattr(master_result, "node_count", 0) or 0),
                    "repair_actions": [],
                    "reduction_cuts": reduction_cut_events,
                    "relaxation_phase": relaxation_phase_record,
                    "convex_bounding": convex_bounding_record,
                    "master_controls": master_control_trace,
                    "external_hooks": external_hook_events,
                    "termination_reason": termination_reason,
                }
            )
            break

        if master_result.status == SolveStatus.INFEASIBLE:
            logger.info("OA: Master MILP infeasible at iteration %d", iteration)
            repaired_result, repair_action = _attempt_master_repair(
                iteration=iteration,
                master_objective_cutoff=master_objective_cutoff,
                master_solution_limit=master_solution_limit,
                elapsed=time.perf_counter() - t_start,
            )
            repair_actions = [repair_action] if repair_action.get("attempted") else []
            if repaired_result is None:
                termination_reason = (
                    "master_repair_loop"
                    if repair_action.get("status") == "loop_detected"
                    else (
                        "master_infeasible_unrepaired"
                        if repair_action.get("attempted")
                        else "master_infeasible"
                    )
                )
                trace_iterations.append(
                    {
                        "index": int(iteration),
                        "master_status": _trace_status(master_result.status),
                        "lb_before": lb_before,
                        "ub_before": ub_before,
                        "lb": _trace_value(LB),
                        "ub": _trace_value(UB),
                        "gap": _trace_value(_compute_gap(LB, UB)),
                        "cuts_added": int(len(oa_A_rows) - cuts_before),
                        "cuts_total": int(len(oa_A_rows)),
                        "provenance_cuts_added": int(
                            len(cut_provenance.records) - provenance_before
                        ),
                        "provenance_cuts_total": int(len(cut_provenance.records)),
                        "cuts_added_by_source": _cut_source_delta(cut_source_counts_before),
                        "nlp_subproblem_count": int(nlp_subproblem_count - nlp_before),
                        "feasibility_subproblem_count": int(
                            feasibility_subproblem_count - feasibility_before
                        ),
                        "solution_pool_candidates": 0,
                        "node_count": int(getattr(master_result, "node_count", 0) or 0),
                        "repair_actions": repair_actions,
                        "reduction_cuts": reduction_cut_events,
                        "relaxation_phase": relaxation_phase_record,
                        "convex_bounding": convex_bounding_record,
                        "master_controls": master_control_trace,
                        "external_hooks": external_hook_events,
                        "termination_reason": termination_reason,
                    }
                )
                break
            master_result = repaired_result

        if master_result.status == SolveStatus.UNBOUNDED or master_result.x is None:
            # Master unbounded → need more OA cuts. Generate at midpoint. A master
            # with no point for another reason (e.g. an ``infeasible`` claim the
            # #1634 presolve-free cross-solve did not confirm comes back ERROR with
            # ``x=None``) takes the same branch; label it by what it was.
            no_point_reason = (
                "master_unbounded"
                if master_result.status == SolveStatus.UNBOUNDED
                else f"master_no_point_{master_result.status.value}"
            )
            logger.info(
                "OA: master MILP returned no point (%s) at iteration %d, adding cuts",
                no_point_reason,
                iteration,
            )
            lb_clip = np.clip(decomp.lb, -1e8, 1e8)
            ub_clip = np.clip(decomp.ub, -1e8, 1e8)
            x_mid = 0.5 * (lb_clip + ub_clip)
            _add_oa_cuts(
                evaluator,
                x_mid,
                n_vars,
                n_cons,
                decomp.constraint_senses,
                oa_A_rows,
                oa_b_rows,
                decomp.obj_is_linear,
                decomp.oa_cut_mask,
                decomp.oa_objective_is_convex,
                equality_relaxation=equality_relaxation,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
            )
            trace_iterations.append(
                {
                    "index": int(iteration),
                    "master_status": _trace_status(master_result.status),
                    "lb_before": lb_before,
                    "ub_before": ub_before,
                    "lb": _trace_value(LB),
                    "ub": _trace_value(UB),
                    "gap": _trace_value(_compute_gap(LB, UB)),
                    "cuts_added": int(len(oa_A_rows) - cuts_before),
                    "cuts_total": int(len(oa_A_rows)),
                    "provenance_cuts_added": int(len(cut_provenance.records) - provenance_before),
                    "provenance_cuts_total": int(len(cut_provenance.records)),
                    "cuts_added_by_source": _cut_source_delta(cut_source_counts_before),
                    "nlp_subproblem_count": int(nlp_subproblem_count - nlp_before),
                    "feasibility_subproblem_count": int(
                        feasibility_subproblem_count - feasibility_before
                    ),
                    "solution_pool_candidates": 0,
                    "node_count": int(getattr(master_result, "node_count", 0) or 0),
                    "repair_actions": [],
                    "reduction_cuts": reduction_cut_events,
                    "relaxation_phase": relaxation_phase_record,
                    "convex_bounding": convex_bounding_record,
                    "master_controls": master_control_trace,
                    "external_hooks": external_hook_events,
                    "termination_reason": no_point_reason,
                }
            )
            continue

        # The master gives a valid LB only via its dual ``bound`` (never the
        # incumbent ``objective``, which is an upper bound on a limited solve).
        if master_result.bound is not None:
            master_bound = _evaluator_objective_from_master(master_result.bound)
            if master_bound is not None:
                if not _master_bound_confirmed(master_result):
                    # #1658: the #1634 cross-solve was skipped on request; the
                    # bound is HiGHS's word only, so it is never certified.
                    _record_heuristic_bound(master_bound, "primary_master_unconfirmed")
                elif master_bound_valid and not local_cut_added:
                    _promote_certified_bound(master_bound, "primary_master")
                else:
                    _record_heuristic_bound(master_bound, "primary_master")

        master_solution_points = _master_solution_candidates(
            master_result,
            n_vars,
            solution_pool=solution_pool,
            num_solution_iteration=num_solution_iteration,
        )
        primary_master_point = master_solution_points[0] if master_solution_points else None
        external_dual_event = _maybe_update_external_dual_bound(
            iteration,
            master_point=primary_master_point,
        )
        if external_dual_event is not None:
            external_hook_events.append(external_dual_event)
        external_hyperplane_event = _maybe_add_external_hyperplanes(
            iteration,
            solution_points=master_solution_points,
        )
        if external_hyperplane_event is not None:
            external_hook_events.append(external_hyperplane_event)

        nlp_initial_point = None
        if (
            add_regularization is not None
            and incumbent is not None
            and incumbent_obj is not None
            and master_bound_valid
            and np.isfinite(LB)
            and np.isfinite(UB)
            and LB > -1e19
            and UB < 1e19
        ):
            regularization_lb = LB
            objective_level = (1.0 - level_coef) * float(UB) + level_coef * float(regularization_lb)
            remaining_time = max(0.0, time_limit - (time.perf_counter() - t_start))
            derivative_data = None
            if derivative_regularization:
                if incumbent_derivative_data is None:
                    raise RuntimeError(
                        f"OA {add_regularization} regularization requires Lagrangian "
                        "derivative data from an incumbent NLP solve."
                    )
                derivative_data = incumbent_derivative_data
            x_regularized = _solve_regularized_master(
                decomp,
                oa_A_rows,
                oa_b_rows,
                add_regularization=add_regularization,
                target=incumbent,
                objective_level=objective_level,
                time_limit=remaining_time,
                gap_tolerance=gap_tolerance,
                add_slack=add_slack,
                max_slack=max_slack,
                oa_penalty_factor=oa_penalty_factor,
                oa_cut_relaxable=oa_cut_relaxable,
                use_objective_epigraph=(not decomp.obj_is_linear and decomp.oa_objective_is_convex),
                derivative_data=derivative_data,
                milp_solver=milp_solver,
                integer_binary_expansion=integer_binary_expansion,
            )
            if x_regularized is not None:
                nlp_initial_point = x_regularized
                logger.info(
                    "OA: %s regularized master selected fixed-NLP initial point",
                    add_regularization,
                )

        if ecp_mode:
            fixed_nlp_candidates = [
                FixedNLPCandidate(
                    point=point,
                    source="mip_optimum" if idx == 0 else "solution_pool",
                    objective=None,
                    iteration=int(iteration),
                    sequence=idx,
                    integer_assignment=fixed_nlp_manager.assignment_key(point),
                )
                for idx, point in enumerate(master_solution_points)
            ]
        else:
            external_primal_event = _maybe_add_external_primal_candidates(
                iteration,
                master_point=primary_master_point,
                solution_points=master_solution_points,
            )
            if external_primal_event is not None:
                external_hook_events.append(external_primal_event)
            fixed_nlp_manager.add_master_result(
                master_result,
                iteration=int(iteration),
                solution_pool=solution_pool,
                limit=num_solution_iteration,
            )
            fixed_nlp_candidates = fixed_nlp_manager.take_ready(
                iteration=int(iteration),
                elapsed=time.perf_counter() - t_start,
                has_solution_pool_candidate=bool(solution_pool),
            )
        processed_master_candidates = sum(
            1 for cand in fixed_nlp_candidates if cand.source in {"mip_optimum", "solution_pool"}
        )
        solution_pool_candidate_count += processed_master_candidates
        incumbent_obj_before_iteration = incumbent_obj
        iteration_record: dict[str, object] = {
            "index": int(iteration),
            "master_status": _trace_status(master_result.status),
            "lb_before": lb_before,
            "ub_before": ub_before,
            "solution_pool_candidates": int(processed_master_candidates),
            "fixed_nlp_candidates": int(len(fixed_nlp_candidates)),
            "fixed_nlp_scheduler": fixed_nlp_manager.scheduler_trace(),
            "node_count": int(getattr(master_result, "node_count", 0) or 0),
            "repair_actions": repair_actions,
            "reduction_cuts": reduction_cut_events,
            "relaxation_phase": relaxation_phase_record,
            "convex_bounding": convex_bounding_record,
            "master_controls": master_control_trace,
            "external_hooks": external_hook_events,
        }
        stop_after_master_pool = False
        pool_integer_assignments_seen: set[tuple[float, ...]] = set()
        # #1710 replayability bookkeeping: did every fixed NLP of this iteration
        # converge (so a re-solve from the same inputs gives the same answer)?
        iteration_nlp_count = 0
        iteration_nlp_all_converged = True

        if not ecp_mode and not fixed_nlp_candidates:
            x_master = np.asarray(master_result.x, dtype=np.float64).reshape(-1)[:n_vars].copy()
            n_violated = _add_ecp_cuts(
                evaluator,
                x_master,
                n_vars,
                decomp.constraint_senses,
                oa_A_rows,
                oa_b_rows,
                decomp.obj_is_linear,
                decomp.oa_cut_mask,
                decomp.oa_objective_is_convex,
                equality_relaxation=equality_relaxation,
                oa_cut_relaxable=oa_cut_relaxable,
                cut_provenance=cut_provenance,
            )
            iteration_record["fixed_nlp_skipped"] = {
                "reason": f"fixed_nlp_strategy={fixed_nlp_strategy}",
                "ecp_cuts_added": int(n_violated),
            }

        for candidate_index, candidate in enumerate(fixed_nlp_candidates):
            x_master = candidate.point
            elapsed = time.perf_counter() - t_start
            if elapsed >= time_limit:
                logger.info("OA: Time limit reached during iteration %d", iteration)
                termination_reason = "time_limit"
                stop_after_master_pool = True
                break

            int_assignment = candidate.integer_assignment
            if solution_pool:
                if int_assignment in pool_integer_assignments_seen:
                    logger.info(
                        "OA: skipping duplicate pooled integer assignment %s",
                        int_assignment,
                    )
                    continue
                pool_integer_assignments_seen.add(int_assignment)
            if cycling_check:
                if int_assignment in integer_assignments_seen:
                    logger.info(
                        "OA: cycling detected at iteration %d for integer assignment %s",
                        iteration,
                        int_assignment,
                    )
                    termination_reason = "cycling"
                    stop_after_master_pool = True
                    break
                integer_assignments_seen.add(int_assignment)

            # b. ECP mode: add cuts at master point, skip NLP
            if ecp_mode:
                if (
                    mip_nlp_profile == "shot"
                    and mip_nlp_shot_config is not None
                    and shot_cut_strategy in {"auto", "esh"}
                ):
                    n_violated, esh_trace = _add_esh_cuts(
                        evaluator,
                        x_master,
                        n_vars,
                        decomp.constraint_senses,
                        oa_A_rows,
                        oa_b_rows,
                        decomp.obj_is_linear,
                        decomp.oa_cut_mask,
                        decomp.oa_objective_is_convex,
                        interior_point_store,
                        rootsearch_strategy=mip_nlp_shot_config.rootsearch_strategy,
                        equality_relaxation=equality_relaxation,
                        oa_cut_relaxable=oa_cut_relaxable,
                        cut_provenance=cut_provenance,
                        incumbent=incumbent,
                        incumbent_obj=incumbent_obj,
                        hyperplane_max_per_iter=mip_nlp_shot_config.hyperplane_max_per_iter,
                        hyperplane_selection_factor=(
                            mip_nlp_shot_config.hyperplane_selection_factor
                        ),
                    )
                    esh_events = iteration_record.get("esh")
                    if not isinstance(esh_events, list):
                        esh_events = []
                        iteration_record["esh"] = esh_events
                    esh_events.append(esh_trace)
                    local_cuts_added_obj = esh_trace.get("local_cuts_added", 0)
                    if (
                        isinstance(local_cuts_added_obj, (int, float))
                        and int(local_cuts_added_obj) > 0
                    ):
                        local_cut_added = True
                else:
                    n_violated = _add_ecp_cuts(
                        evaluator,
                        x_master,
                        n_vars,
                        decomp.constraint_senses,
                        oa_A_rows,
                        oa_b_rows,
                        decomp.obj_is_linear,
                        decomp.oa_cut_mask,
                        decomp.oa_objective_is_convex,
                        equality_relaxation=equality_relaxation,
                        oa_cut_relaxable=oa_cut_relaxable,
                        cut_provenance=cut_provenance,
                    )
                # In ECP, use master objective as heuristic UB
                master_obj = float(evaluator.evaluate_objective(x_master))
                ecp_candidate = None
                if master_obj < UB:
                    ecp_candidate = verified_candidate(x_master, master_obj)
                if ecp_candidate is not None and ecp_candidate[1] < UB:
                    incumbent = np.asarray(ecp_candidate[0], dtype=np.float64).copy()
                    incumbent_obj = ecp_candidate[1]
                    UB = incumbent_obj
                    _record_interior_point(
                        incumbent,
                        "ecp_candidate",
                        {"objective": float(master_obj)},
                    )

                gap = _compute_gap(LB, UB)
                logger.info(
                    "OA-ECP iter %d: LB=%.6f UB=%.6f gap=%.4f%% %s cuts=%d violated=%d",
                    iteration,
                    LB,
                    UB,
                    gap * 100,
                    _certified_log_fields(),
                    len(oa_A_rows),
                    n_violated,
                )

                if n_violated == 0:
                    termination_reason = "ecp_feasible"
                    stop_after_master_pool = True
                    break
                if _certified_gap_converged():
                    termination_reason = "gap"
                    stop_after_master_pool = True
                    break
                continue

            # c. Fix integers, solve NLP subproblem
            warm_start, warm_start_source = _fixed_nlp_warm_start(candidate, nlp_initial_point)
            # #1710: the subproblem reads the bounds, the integer values it fixes
            # (rounded exactly as ``_solve_nlp_subproblem`` rounds them) and the
            # warm start -- nothing else that varies within one ``solve_oa``. A
            # bit-identical request for a subproblem that already converged is
            # answered from the earlier solve instead of re-running it.
            fixed_nlp_key = _state_fingerprint(
                decomp.lb,
                decomp.ub,
                tuple(
                    _round_integral_to_bounds(x_master[idx], decomp.lb[idx], decomp.ub[idx])
                    for idx in decomp.int_indices
                ),
                np.asarray(warm_start, dtype=np.float64),
            )
            cached_attempt = fixed_nlp_cache.get(fixed_nlp_key)
            if cached_attempt is not None:
                fixed_nlp_cache.move_to_end(fixed_nlp_key)
                fixed_nlp_cache_hits += 1
                nlp_attempt = _copy_nlp_attempt(cached_attempt)
                nlp_status_name = _fixed_nlp_status_name(nlp_attempt)
            else:
                nlp_subproblem_count += 1
                fixed_nlp_call_count += 1
                fixed_nlp_call_source_counts[candidate.source] += 1
                nlp_attempt = _solve_fixed_nlp_subproblem_attempt(
                    evaluator,
                    decomp.lb,
                    decomp.ub,
                    decomp.int_indices,
                    x_master,
                    nlp_solver,
                    initial_point=warm_start,
                    max_wall_time=_remaining_wall(t_start, time_limit),
                )
                nlp_status_name = _fixed_nlp_status_name(nlp_attempt)
                fixed_nlp_call_status_counts[nlp_status_name] += 1
                if _fixed_nlp_attempt_cacheable(nlp_attempt):
                    fixed_nlp_cache[fixed_nlp_key] = _copy_nlp_attempt(nlp_attempt)
                    while len(fixed_nlp_cache) > _FIXED_NLP_CACHE_SIZE:
                        fixed_nlp_cache.popitem(last=False)
            x_nlp, obj_nlp = nlp_attempt.x, nlp_attempt.objective
            if not _fixed_nlp_attempt_cacheable(nlp_attempt):
                iteration_nlp_all_converged = False
            iteration_nlp_count += 1
            incumbent_update = "not_feasible"

            if x_nlp is not None:
                if obj_nlp is not None and obj_nlp < UB:
                    multipliers = nlp_attempt.multipliers
                    if accept_incumbent(x_nlp, obj_nlp, multipliers):
                        incumbent_update = "improved"
                    else:
                        incumbent_update = "not_verified"
                else:
                    incumbent_update = "not_improved"

                # Generate OA cuts at NLP solution
                _add_oa_cuts(
                    evaluator,
                    x_nlp,
                    n_vars,
                    n_cons,
                    decomp.constraint_senses,
                    oa_A_rows,
                    oa_b_rows,
                    decomp.obj_is_linear,
                    decomp.oa_cut_mask,
                    decomp.oa_objective_is_convex,
                    equality_relaxation=equality_relaxation,
                    oa_cut_relaxable=oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                )
            else:
                # NLP returned no feasible point for this integer assignment.
                # A no-good cut is sound only when the fixed subproblem is
                # rigorously infeasible; local NLP failures stay unresolved.
                rigorously_infeasible = _fixed_subproblem_rigorously_infeasible(
                    evaluator,
                    decomp.lb,
                    decomp.ub,
                    decomp.int_indices,
                    x_master,
                )
                # The fixed NLP may have consumed the rest of the budget on its
                # way to failing, so re-check the deadline here rather than
                # relying on the per-candidate check above: restoration is a
                # SECOND full NLP solve, and running it past the deadline is
                # exactly the #1105 overrun (69.85 s of a 60 s limit, launched
                # with 38 s left). Its only product is cuts for a NEXT iteration
                # that the deadline has already ruled out, so skipping it costs
                # nothing.
                restoration_time_left = _time_left(t_start, time_limit)
                if feasibility_cuts and restoration_time_left <= _NLP_WALL_FLOOR_S:
                    logger.info(
                        "OA: skipping feasibility restoration at iteration %d; "
                        "%.3f s left of the %.3f s limit",
                        iteration,
                        restoration_time_left,
                        time_limit,
                    )
                    termination_reason = "time_limit"
                    stop_after_master_pool = True
                elif feasibility_cuts:
                    feasibility_subproblem_count += 1
                    x_feas = _solve_feasibility_subproblem(
                        evaluator,
                        decomp.lb,
                        decomp.ub,
                        decomp.int_indices,
                        x_master,
                        nlp_solver,
                        feasibility_norm,
                        max_wall_time=_remaining_wall(t_start, time_limit),
                        constraint_convex_mask=decomp.oa_constraint_mask,
                    )
                    if x_feas is not None:
                        _add_feasibility_cuts(
                            evaluator,
                            x_feas,
                            n_vars,
                            decomp.constraint_senses,
                            oa_A_rows,
                            oa_b_rows,
                            decomp.oa_cut_mask,
                            oa_cut_relaxable=oa_cut_relaxable,
                            cut_provenance=cut_provenance,
                        )

                safe_integer_cut_status = nlp_status_name in {
                    "failed",
                    "infeasible",
                    "unbounded",
                    "error",
                }
                if (
                    safe_integer_cut_status
                    and rigorously_infeasible
                    and add_no_good_cuts
                    and (not decomp.general_integer_indices or integer_binary_expansion is not None)
                ):
                    _add_no_good_cut(
                        x_master,
                        decomp.binary_indices,
                        oa_A_rows,
                        oa_b_rows,
                        n_vars,
                        oa_cut_relaxable=oa_cut_relaxable,
                        cut_provenance=cut_provenance,
                        integer_binary_expansion=integer_binary_expansion,
                    )
                elif safe_integer_cut_status and not rigorously_infeasible:
                    config_key = _int_config_key(x_master, decomp.int_indices)
                    already_seen = config_key in unresolved_int_configs
                    unresolved_int_configs.add(config_key)
                    if already_seen:
                        logger.info(
                            "OA: integer configuration %s unresolved by NLP "
                            "(non-rigorous failure) and re-proposed; stopping without "
                            "a no-good cut",
                            config_key,
                        )
                        termination_reason = "nonrigorous_nlp_failure"
                        stop_after_master_pool = True

                # Also add OA cuts at master point
                _add_oa_cuts(
                    evaluator,
                    x_master,
                    n_vars,
                    n_cons,
                    decomp.constraint_senses,
                    oa_A_rows,
                    oa_b_rows,
                    decomp.obj_is_linear,
                    decomp.oa_cut_mask,
                    decomp.oa_objective_is_convex,
                    equality_relaxation=equality_relaxation,
                    oa_cut_relaxable=oa_cut_relaxable,
                    cut_provenance=cut_provenance,
                )

            fixed_nlp_manager.record_call_result(
                candidate,
                iteration=int(iteration),
                elapsed=time.perf_counter() - t_start,
                success=x_nlp is not None,
            )
            _record_fixed_nlp_trace(
                iteration_record,
                candidate,
                status=nlp_status_name,
                objective=obj_nlp,
                incumbent_update=incumbent_update,
                warm_start_source=warm_start_source,
            )

            # d. Check convergence
            gap = _compute_gap(LB, UB)
            logger.info(
                "OA iter %d: LB=%.6f UB=%.6f gap=%.4f%% %s cuts=%d",
                iteration,
                LB,
                UB,
                gap * 100,
                _certified_log_fields(),
                len(oa_A_rows),
            )

            if stop_after_master_pool:
                break

            # Neither bound moved this iteration. Cuts are still being added, so
            # if that holds for long enough the master is not being changed in
            # any way that matters and the remaining budget is better spent by
            # the caller. See ``_OA_NO_PROGRESS_ITERATIONS``.
            _lb_now, _ub_now = _trace_value(LB), _trace_value(UB)
            if (
                _last_progress_bounds is not None
                and _lb_now is not None
                and _ub_now is not None
                and _last_progress_bounds[0] is not None
                and _last_progress_bounds[1] is not None
                and not _bounds_moved(_last_progress_bounds, (_lb_now, _ub_now))
            ):
                no_progress_iterations += 1
            else:
                no_progress_iterations = 0
            _last_progress_bounds = (_lb_now, _ub_now)
            if no_progress_iterations >= _OA_NO_PROGRESS_ITERATIONS:
                logger.info(
                    "OA: no bound movement in %d consecutive iterations "
                    "(LB=%s UB=%s, %d cuts); abandoning the cut loop",
                    no_progress_iterations,
                    _lb_now,
                    _ub_now,
                    len(oa_A_rows),
                )
                termination_reason = "stalling"
                stop_after_master_pool = True
                break

            if incumbent_obj is not None:
                incumbent_progress.append(float(UB))
                if stalling_limit is not None and len(incumbent_progress) >= stalling_limit:
                    prev = incumbent_progress[-stalling_limit]
                    if abs(incumbent_progress[-1] - prev) <= 1e-12:
                        logger.info(
                            "OA: stalling detected after %d incumbent records; best objective %.6f",
                            stalling_limit,
                            UB,
                        )
                        termination_reason = "stalling"
                        stop_after_master_pool = True
                        break

            if _certified_gap_converged():
                termination_reason = "gap"
                stop_after_master_pool = True
                break

        # #1619 E-02: the gap test above sits inside the fixed-NLP candidate loop,
        # so an iteration that runs no candidate never reached it. The SHOT
        # profile's ``deduplicate_used_assignments`` empties the candidate list as
        # soon as the master repeats an integer assignment it has already solved,
        # and on synthes1 the certified gap closed at iteration 2 (LB 6.0097589089
        # vs UB 6.0097589107) while the loop solved ~1600 more masters until the
        # time limit. The same test, once per iteration, regardless of candidates.
        if not stop_after_master_pool and _certified_gap_converged():
            termination_reason = "gap"
            stop_after_master_pool = True

        if stop_after_master_pool:
            iteration_record["termination_reason"] = termination_reason
        iteration_cuts_added = int(len(oa_A_rows) - cuts_before)
        incumbent_improved = incumbent_obj is not None and (
            incumbent_obj_before_iteration is None
            or float(incumbent_obj) < float(incumbent_obj_before_iteration) - 1e-12
        )
        if shot_solution_limit_state is not None:
            iteration_record["mip_solution_limit_update"] = (
                shot_solution_limit_state.observe_iteration(
                    incumbent_improved=incumbent_improved,
                    cuts_added=iteration_cuts_added,
                    master_status=str(iteration_record["master_status"]),
                )
            )
        iteration_record.update(
            {
                "lb": _trace_value(LB),
                "ub": _trace_value(UB),
                "gap": _trace_value(_compute_gap(LB, UB)),
                "cuts_added": iteration_cuts_added,
                "cuts_total": int(len(oa_A_rows)),
                "provenance_cuts_added": int(len(cut_provenance.records) - provenance_before),
                "provenance_cuts_total": int(len(cut_provenance.records)),
                "cuts_added_by_source": _cut_source_delta(cut_source_counts_before),
                "nlp_subproblem_count": int(nlp_subproblem_count - nlp_before),
                "feasibility_subproblem_count": int(
                    feasibility_subproblem_count - feasibility_before
                ),
            }
        )
        trace_iterations.append(iteration_record)
        if stop_after_master_pool:
            break
        # ``_iteration_replayable`` (#1710): would running this iteration again
        # from the same start state reproduce it bit for bit? The master must
        # have been solved to optimality without repair (a limit-terminated
        # master depends on its shrinking budget), every fixed NLP must have
        # converged (the same argument for the subproblem), at least one must
        # have run (an iteration with none took the ECP-cut branch), and no
        # hook, reduction cut or relaxation phase may have acted.
        _iteration_replayable = bool(
            iteration_state_key is not None
            and master_result.status == SolveStatus.OPTIMAL
            and not repair_actions
            and not external_hook_events
            and not reduction_cut_events
            and nlp_initial_point is None
            and iteration_nlp_count > 0
            and iteration_nlp_all_converged
        )
        if _iteration_replayable:
            _fixed_point_prev_key = iteration_state_key

    # 4. Build result
    wall_time = time.perf_counter() - t_start
    certified_gap = _certified_gap_value()
    bound = certified_LB if _trace_value(certified_LB) is not None else None
    reported_gap = certified_gap if bound is not None and UB < 1e19 else None

    # The dual bound crossed the incumbent. Report *nothing* proved rather than
    # a bound we know to be wrong: suppressing only the gap would still hand the
    # caller `bound > objective`, and the #1059 route then propagated exactly
    # that into the user's SolveResult. See ``_certified_bound_inverted``.
    if _certified_bound_inverted():
        logger.warning(
            "OA: certified lower bound %s is above the incumbent %s by more "
            "than rounding -- one of the two is wrong, so neither the bound nor "
            "the gap is reported as certified. This is a bound-validity defect "
            "worth investigating, not a tolerance to widen.",
            _trace_value(certified_LB),
            _trace_value(UB),
        )
        bound = None
        reported_gap = None
    final_reason = termination_reason
    if final_reason is None:
        if wall_time >= time_limit:
            final_reason = "time_limit"
        elif incumbent is not None and _certified_gap_converged():
            final_reason = "gap"
        else:
            final_reason = "iteration_limit"

    # C-35: if any integer configuration was left unresolved by a non-rigorous
    # NLP failure, we deliberately did NOT exclude those configurations, so
    # infeasibility is not proved: never report a *certified* "infeasible" in
    # this state (an unresolved configuration might be the feasible/optimal one).
    has_unresolved = len(unresolved_int_configs) > 0
    # Whether that also withholds the bound and ``optimal``: by default it does
    # not, see ``_unresolved_configs_block_certificate``. The no-incumbent exit
    # below keeps vetoing a certified "infeasible" on ``has_unresolved`` itself.
    if has_unresolved and unresolved_blocks_cert:
        reported_gap = None
        # #1105: ``bound`` and the trace must not contradict each other. The
        # trace publishes ``master_bound_valid``/``bound_validity`` computed as
        # ``final_lb is not None and not has_unresolved and not inverted`` --
        # so an unresolved configuration made the trace say
        # ``master_bound_valid=false, bound_validity="uncertified"`` while the
        # ``bound`` field still handed the caller the master number (reported
        # on ``kondili_recipe_pr46`` as ``bound=0.0`` beside exactly those two
        # trace fields). A consumer has no way to know which of the two to
        # believe, and the general ``bound`` field is the one read as a dual
        # certificate. Suppress it here and keep the number in the trace's
        # ``final_lb``, which is where a diagnostic belongs. This only ever
        # reports *less*, so it cannot manufacture a certificate.
        bound = None

    # A no-incumbent exit is a proof of infeasibility only on these reasons (see
    # the no-incumbent return below for why every other reason is inconclusive).
    _PROVEN_INFEASIBLE_REASONS = {"master_infeasible", "master_infeasible_unrepaired"}
    proven_infeasible = final_reason in _PROVEN_INFEASIBLE_REASONS and not has_unresolved
    if incumbent is None and best_refused is not None and not proven_infeasible:
        # Every candidate failed the screen in ``verified_candidate``. Return the
        # best one exactly as the exit gate returned it before that screen existed:
        # it is refused again just below and leaves as an unverified point. ``UB``
        # stays infinite, so no gap is computed against it.
        #
        # #2647: not when the master has proven the model infeasible. The master is
        # a relaxation carrying only valid rows, so its infeasibility already
        # excludes every refused point; resurrecting one replaced the
        # ``infeasible`` verdict with a point the exit gate then refused, and
        # ``Model.solve``'s false-primal guard turned that into ``status="error"``
        # (ECP on a convex MIQCP infeasible by 0.1 at every integer point).
        incumbent, incumbent_obj = best_refused
    if incumbent is not None and incumbent_obj is not None:
        # --- exit gate: verify the point that actually LEAVES ---
        # Placed here, after every acceptance gate and every terminal
        # replacement, for the reason #954 gives on the NLP-BB path: the search's
        # own gates judge points it may later replace, so only an exit check
        # judges the vector the caller receives. See
        # :func:`_exit_verified_incumbent` for the measurement that motivates it.
        _obj_before_gate = float(incumbent_obj)
        incumbent, incumbent_obj, _exit_refusal = _exit_verified_incumbent(
            model, incumbent, incumbent_obj, _obj_sign
        )
        # ``certified_gap``/``reported_gap`` were computed from ``UB`` above. A
        # repair that moved the objective makes both stale, and a stale gap is
        # exactly the kind of number that gets read as a certificate. Measured on
        # ``portfol_roundlot`` the move is bit-zero, so this costs nothing there;
        # it exists so that an instance where it is NOT zero cannot publish a gap
        # belonging to a point that no longer exists.
        if _exit_refusal is None and incumbent_obj != _obj_before_gate:
            logger.info(
                "OA exit gate: repair moved the objective %r -> %r; the gap is "
                "recomputed from the repaired point.",
                _obj_before_gate,
                incumbent_obj,
            )
            UB = float(incumbent_obj)
            certified_gap = _certified_gap_value()
            reported_gap = certified_gap if bound is not None and UB < 1e19 else None

        status = (
            "optimal"
            if _certified_gap_converged() and not (has_unresolved and unresolved_blocks_cert)
            else "feasible"
        )
        if termination_reason in {"cycling", "stalling"}:
            status = "feasible"
        _unverified_incumbent = False
        _unverified_exit_status: Optional[str] = None
        if _exit_refusal is not None:
            # An unverified incumbent's objective is not a proven upper bound, so
            # the gap it participates in is not a certificate and the run is not
            # `optimal`. ``bound`` is deliberately LEFT ALONE: it comes from the
            # master relaxation, which never saw this point, so suppressing it
            # would discard a valid dual bound to report a primal defect.
            status = "feasible"
            reported_gap = None
            # #2696: what this run would report had the refused point not been
            # returned -- the no-incumbent exit below maps the same reasons the
            # same way. When ``Model.solve``'s false-primal guard rejects the point
            # it publishes this status (``solver._withhold_unverified_route_incumbent``);
            # before, the guard turned that budget exit into ``error``.
            _unverified_exit_status = {
                "time_limit": "time_limit",
                "iteration_limit": "iteration_limit",
            }.get(final_reason or "", "unknown")
            final_reason = "unverified_incumbent"
            # #1380: the point and its objective still reach the caller -- a caller
            # that wants to look at what the gate refused can -- but the fact that
            # they are UNVERIFIED has to travel with them in a form a consumer can
            # branch on. ``status`` and ``gap_certified`` do not distinguish this
            # from an ordinary uncertified time-limited run that found a perfectly
            # good incumbent, and that ambiguity is what let the number be consumed
            # as a primal bound.
            #
            # Measured on ``min -x + 3z + 0.001x^2`` s.t. ``x <= 1e7 z``,
            # ``x in [0,10]``, ``z`` binary (true optimum -6.9): the route's point
            # failed verification at ``z = 1.0009e-06`` -- a binary that is not a
            # binary -- and ``_merge_route_and_fallback`` then ranked its objective
            # -9.899997 against the fallback's correctly re-derived -6.1e-09 and
            # preferred it for being smaller. The whole solve returned a value three
            # units below anything the model attains. The merge is where that
            # decision is made and where it is now refused; this flag is what lets
            # it tell the two cases apart.
            _unverified_incumbent = True
        # ``gap_certified`` must agree with ``status``: it is the field a user
        # reads (and ``result_io.summary_text`` renders) to decide whether the
        # reported gap is a certificate. Deriving it from ``reported_gap is not
        # None`` instead made it True on any run that merely *had* a gap --
        # ``syn40m`` returned ``status="feasible"`` with an 84% gap and
        # ``gap_certified=True``, printed with no "(uncertified)" marker. The
        # NLP-BB path already spells this the strict way (``solver.py``: a
        # ``feasible`` exit clears it), so the loose reading also made
        # ``gap_certified`` incomparable across the two routes. Bound validity
        # is a separate question and keeps its own signal in the trace's
        # ``master_bound_valid`` / ``bound_validity``.
        return SolveResult(
            status=status,
            objective=_obj_sign * incumbent_obj,
            bound=(_obj_sign * bound if bound is not None else None),
            gap=reported_gap,
            x=_build_x_dict(incumbent, model),
            solver_stats=({"oa/unverified_incumbent": 1.0} if _unverified_incumbent else None),
            wall_time=wall_time,
            mip_count=mip_count,
            subnlp_calls=nlp_subproblem_count,
            mip_nlp_trace=_with_unverified_exit_status(
                _build_mip_nlp_trace(final_reason), _unverified_exit_status
            ),
            gap_certified=(status == "optimal"),
        )

    # No incumbent was found. A no-incumbent terminal state is only a *proof* of
    # infeasibility when the master MILP — a valid relaxation of the integer
    # feasible set carrying globally-valid OA and (rigorous) no-good cuts — was
    # itself proven infeasible: an infeasible relaxation implies the original is
    # infeasible. Those are the ``master_infeasible`` reasons below (including the
    # repair-attempted-and-failed variant). Every OTHER no-incumbent exit is
    # INCONCLUSIVE: a resource limit (``time_limit`` / ``iteration_limit``), user
    # termination, a master solver error, an unbounded master, cycling/stalling,
    # or a repair loop that gave up all leave part of the integer feasible set
    # unexplored, so a feasible (possibly optimal) assignment may still exist.
    # Reporting "infeasible" in those states is a false infeasibility certificate
    # (CLAUDE.md §1) — a solver that merely ran out of budget must never claim the
    # model is infeasible. Report "unknown" there, exactly as the C-35
    # unresolved-config path above does.
    #
    # C-35: if any integer configuration was left unresolved by a non-rigorous
    # NLP failure we deliberately did NOT exclude it, so infeasibility is not
    # proved either -- ``has_unresolved`` vetoes the "infeasible" arm as well.
    # (``_PROVEN_INFEASIBLE_REASONS`` / ``proven_infeasible`` are defined above,
    # where they also keep a refused candidate from overriding the proof, #2647.)
    # #1105: "unknown" is right for an exit whose cause we cannot name, but a
    # solve that simply ran out of its wall-clock or iteration budget has a
    # perfectly nameable cause, and it is the one fact the caller needs to
    # decide whether to retry with a larger budget. Both spellings are in the
    # ``SolveResult.status`` vocabulary and are what the B&B route already
    # returns for the same exits, so reporting them here also makes the two
    # routes comparable. Neither claims anything about feasibility.
    _LIMIT_REASON_STATUS = {"time_limit": "time_limit", "iteration_limit": "iteration_limit"}
    if proven_infeasible:
        status = "infeasible"
    else:
        status = _LIMIT_REASON_STATUS.get(final_reason or "", "unknown")

    # ``x=None``, not ``x={}``: ``SolveResult.x`` is documented as "None if no
    # feasible solution found", and an empty dict is truthy-checked as an
    # *existing* incumbent by every downstream consumer. ``Model.solve``'s
    # false-primal screen indexed ``result.x["x0"]`` and raised ``KeyError``,
    # which it then swallowed and warned that an "incumbent" was unscreened
    # even though ``objective`` was None; the #1059 dual-recovery block reads
    # the same dict and silently recovered nothing. (#1105)
    return SolveResult(
        status=status,
        objective=None,
        bound=(_obj_sign * bound if bound is not None else None),
        gap=None,
        x=None,
        wall_time=wall_time,
        mip_count=mip_count,
        subnlp_calls=nlp_subproblem_count,
        mip_nlp_trace=_build_mip_nlp_trace(final_reason),
        gap_certified=False,
    )
