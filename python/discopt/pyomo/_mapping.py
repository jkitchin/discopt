"""Translate between discopt ``SolveResult`` and Pyomo results/options.

Three concerns live here:

* :func:`translate_options` — Pyomo solver options -> ``Model.solve`` kwargs.
* :data:`STATUS_MAP` / :func:`termination_for` — discopt status -> Pyomo enums.
* :func:`solution_flat` / :func:`load_solution` / :func:`load_duals` — index-aligned
  primal/dual loading (the alignment is guaranteed by the ``.nl`` column/row order;
  see ``_writer.write_nl``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# discopt SolveResult.status -> (TerminationCondition name, SolverStatus name).
# Strings (resolved lazily so importing this module never requires pyomo).
STATUS_MAP: dict[str, tuple[str, str]] = {
    "optimal": ("optimal", "ok"),
    "feasible": ("feasible", "ok"),
    "infeasible": ("infeasible", "ok"),
    "unbounded": ("unbounded", "ok"),
    "infeasible_or_unbounded": ("infeasibleOrUnbounded", "ok"),
    "time_limit": ("maxTimeLimit", "ok"),
    "node_limit": ("maxIterations", "ok"),
    "iteration_limit": ("maxIterations", "ok"),
    "error": ("error", "error"),
}


# discopt SolveResult.termination -> Pyomo enums, for a ``feasible`` result that
# a budget or a user stopped (#1888). ``gap`` / ``exhausted`` / ``presolve`` / ``None``
# are normal completions and keep the status mapping.
TERMINATION_MAP: dict[str, tuple[str, str]] = {
    "time_limit": STATUS_MAP["time_limit"],
    "node_limit": STATUS_MAP["node_limit"],
    "iteration_limit": STATUS_MAP["iteration_limit"],
    "interrupted": ("userInterrupt", "aborted"),
}


def termination_for(status: str, termination: str | None = None):
    """Resolve a discopt status string to ``(TerminationCondition, SolverStatus)``.

    ``termination`` is ``SolveResult.termination``. It refines only a ``feasible``
    status: that is the one status that can stand beside an interrupted search
    (#1888), and it never upgrades or downgrades what ``status`` says was proven.
    """
    from pyomo.opt import SolverStatus, TerminationCondition

    if status == "feasible" and termination in TERMINATION_MAP:
        tc_name, ss_name = TERMINATION_MAP[termination]
    else:
        tc_name, ss_name = STATUS_MAP.get(status, ("unknown", "warning"))
    return getattr(TerminationCondition, tc_name), getattr(SolverStatus, ss_name)


# Pyomo option name (lower-cased) -> discopt Model.solve kwarg.
_OPTION_ALIASES: dict[str, str] = {
    "timelimit": "time_limit",
    "time_limit": "time_limit",
    "maxtime": "time_limit",
    "mipgap": "gap_tolerance",
    "gap": "gap_tolerance",
    "gap_tolerance": "gap_tolerance",
    "threads": "threads",
    "num_threads": "threads",
}


def translate_options(options: dict[str, Any]) -> dict[str, Any]:
    """Map Pyomo solver options to ``Model.solve`` kwargs.

    Recognised aliases are normalised; any other option is forwarded verbatim so a
    new ``Model.solve`` kwarg works without touching this plugin.
    """
    out: dict[str, Any] = {}
    for key, val in options.items():
        out[_OPTION_ALIASES.get(str(key).lower(), str(key))] = val
    return out


def solution_flat(discopt_model: Any, result: Any) -> np.ndarray:
    """Flatten ``SolveResult.x`` (keyed by var name) into ``.nl`` column order.

    Iterates the discopt model's variables (declaration order == ``.nl`` column
    order) and ravels each value, matching the per-element column expansion the NL
    writer / ``result_io.write_sol`` use.
    """
    parts: list[np.ndarray] = []
    for var in discopt_model._variables:
        parts.append(np.asarray(result.x[var.name], dtype=np.float64).ravel())
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts)


def load_solution(pyomo_vars: list, flat: np.ndarray) -> None:
    """Load *flat* (``.nl`` column order) into *pyomo_vars* (same order)."""
    for vdata, val in zip(pyomo_vars, loadable_values(pyomo_vars, flat)):
        vdata.set_value(val, skip_validation=True)


def loadable_values(pyomo_vars: list, flat: np.ndarray) -> list[float]:
    """The value each of *pyomo_vars* takes from *flat* (``.nl`` column order).

    Integer/binary variables are rounded to defeat ~1e-5 integrality drift and
    clamped to their declared bounds so ``set_value`` validation cannot trip.
    """
    if len(flat) != len(pyomo_vars):
        raise AssertionError(
            f"discopt/pyomo column-order mismatch: {len(flat)} solution values vs "
            f"{len(pyomo_vars)} .nl columns — refusing to load a misaligned solution"
        )
    values: list[float] = []
    for vdata, raw in zip(pyomo_vars, flat):
        val = float(raw)
        if vdata.is_integer() or vdata.is_binary():
            val = float(round(val))
        lb, ub = vdata.lb, vdata.ub
        if lb is not None and val < lb:
            val = lb
        if ub is not None and val > ub:
            val = ub
        values.append(float(val))
    return values


def load_duals(
    model: Any,
    discopt_model: Any,
    result: Any,
    pyomo_vars: list,
    pyomo_cons: list,
) -> None:
    """Best-effort dual / reduced-cost loading into the model's Suffixes.

    Only runs when the model declares an importable ``dual`` (and/or ``rc``) Suffix
    and discopt populated the corresponding multipliers (it does so only on the
    KKT/NLP path; ``constraint_duals`` / ``bound_duals_*`` are ``None`` otherwise).

    Both mappings are by **index/row order**, not by name: discopt and Pyomo name
    variables/constraints differently. ``constraint_duals`` is keyed by row name, or
    ``c{idx}`` when unnamed (:func:`_row_keys`); ``bound_duals_*`` is keyed by discopt's
    variable name, aligned to ``pyomo_vars[i]`` by column index.

    The values are converted to Pyomo's convention, which is also that of its HiGHS and
    ipopt plugins: ``dual`` is the change of the objective per unit increase of the row's
    active bound, and ``rc`` the same for a variable bound, both in the model's own
    sense. discopt reports the multipliers of the *minimized* objective, ``>= 0`` for
    either inequality sense and signed against ``lhs - rhs`` for an equality.
    """
    duals, rcs = dual_values(model, discopt_model, result, pyomo_vars, pyomo_cons)
    dual_suf, rc_suf = _importable_suffix(model, "dual"), _importable_suffix(model, "rc")
    for cdata, mu in duals:
        dual_suf[cdata] = mu
    for vdata, rc in rcs:
        rc_suf[vdata] = rc


def dual_values(
    model: Any,
    discopt_model: Any,
    result: Any,
    pyomo_vars: list,
    pyomo_cons: list,
) -> tuple[list[tuple[Any, float]], list[tuple[Any, float]]]:
    """``([(constraint, dual)], [(variable, reduced cost)])`` for the Suffixes the
    model imports; a list is empty when its Suffix or the multipliers are absent.
    See :func:`load_duals` for the alignment rules."""
    duals: list[tuple[Any, float]] = []
    rcs: list[tuple[Any, float]] = []
    flip = -1.0 if _maximizes(model) else 1.0
    if _importable_suffix(model, "dual") is not None and result.constraint_duals:
        mults = [result.constraint_duals.get(key) for key in _row_keys(discopt_model)]
        # The ``.nl`` reader turns ``lb <= body <= ub`` into a ``>=`` and a ``<=`` row.
        signs = [_row_signs(con) for con in pyomo_cons]
        if len(mults) == sum(map(len, signs)) and all(
            m is not None and np.size(m) == 1 for m in mults
        ):
            values = iter([float(np.asarray(m).reshape(())) for m in mults])
            for cdata, row_signs in zip(pyomo_cons, signs):
                mu = sum(sign * next(values) for sign in row_signs)
                duals.append((cdata, flip * mu + 0.0))

    if _importable_suffix(model, "rc") is not None and (
        result.bound_duals_lower is not None or result.bound_duals_upper is not None
    ):
        lower = result.bound_duals_lower or {}
        upper = result.bound_duals_upper or {}
        # rc = lower-bound multiplier - upper-bound multiplier; align by column index.
        for dvar, vdata in zip(discopt_model._variables, pyomo_vars):
            lo = np.asarray(lower.get(dvar.name, 0.0), dtype=np.float64).ravel()
            hi = np.asarray(upper.get(dvar.name, 0.0), dtype=np.float64).ravel()
            if lo.size == 1 and hi.size == 1:
                rcs.append((vdata, flip * (float(lo[0]) - float(hi[0])) + 0.0))
    return duals, rcs


def _row_keys(discopt_model: Any) -> list[str]:
    """The ``SolveResult.constraint_duals`` key of every row, in ``.nl`` order. An
    all-linear ``.nl`` keeps its rows in builder blocks, not in ``_constraints``."""
    from discopt.export._common import iter_builder_linear_rows

    keys = [row.name for row in iter_builder_linear_rows(discopt_model)]
    return keys + [c.name or f"c{i}" for i, c in enumerate(discopt_model._constraints)]


def _row_signs(cdata: Any) -> tuple[float, ...]:
    """Sign that turns discopt's multiplier into Pyomo's, per ``.nl`` row of *cdata*."""
    lb, ub = cdata.lb, cdata.ub
    if cdata.equality or (lb is not None and lb == ub):
        return (-1.0,)
    return ((1.0,) if lb is not None else ()) + ((-1.0,) if ub is not None else ())


def _maximizes(model: Any) -> bool:
    from pyomo.core.base.objective import Objective

    return any(obj.sense == -1 for obj in model.component_data_objects(Objective, active=True))


def _importable_suffix(model: Any, name: str):
    """Return the model's Suffix *name* if present and import-enabled, else None."""
    from pyomo.core.base.suffix import Suffix

    suf = getattr(model, name, None)
    if suf is None or not isinstance(suf, Suffix):
        return None
    if not suf.import_enabled():
        return None
    return suf
