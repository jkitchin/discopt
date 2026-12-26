"""Per-solve attribution of primal heuristics (#2441 step 0).

One :class:`HeuristicLedger` is published on a :class:`~contextvars.ContextVar` for
the duration of a :meth:`Model.solve` call. Every route that runs a primal heuristic
records into it -- the Python spatial B&B's injection funnel, the native kernel's
primal hook, the Rust MILP driver's pre-root heuristics -- and ``Model.solve``
publishes :meth:`HeuristicLedger.as_stats` as ``result.solver_stats["heuristics"]``.

This module is bookkeeping only. Nothing here reads a bound, a cut or a node, and
nothing a solve decides depends on what it records: a solve with and without the
ledger takes the same path (asserted bound-neutral, see the #2441 step-0 PR).

Per heuristic the record holds:

``calls``
    times the heuristic was started;
``wall``
    seconds spent inside it (summed over calls; 0.0 where the route cannot time it);
``found``
    points it returned (each heuristic verifies its own point before returning
    it); counted for the heuristics of :mod:`discopt._relax.primal_heuristics`
    and the native kernel's primal hook, on every route that calls them;
``offered``
    points that reached the Python B&B's incumbent gate from this source (this
    is also how non-heuristic sources -- ``tree``, ``warm_start`` -- appear);
``rejected``
    offered points the gate refused (box, row arbiter, user callback/lazy cut);
``improvements``
    offered points that became the incumbent.

Top level: ``incumbent_source`` -- the heuristic whose accepted point carries the
solve's final objective, the search's name when the final incumbent came from the
search itself (``"tree"`` for discopt's own trees, ``"highs"`` for the HiGHS MILP
route, whose own heuristics and tree are one opaque search to the ledger), or
``None`` with no incumbent -- and ``time_to_first_feasible`` (seconds from the start
of the solve to the first accepted incumbent of any origin the ledger saw, ``None``
if it saw none -- an incumbent installed by a search that does not report it here
is not given a fabricated time).

Known limit: the Rust MILP driver reports its pre-root heuristics (``milp_trivial``,
``milp_feasibility_jump``) as totals only (:meth:`HeuristicLedger.record_counts`),
with neither the objective nor the time of the seed it installed. So a
pre-root seed that survives as the final incumbent is still reported as
``incumbent_source = "tree"``, and does not set ``time_to_first_feasible``; its
``improvements`` count is exact.

``Model.solve(heuristics=...)`` switches for ``milp_trivial`` and
``milp_feasibility_jump`` act on the engine that runs the pure MILP: the Rust MILP
driver reads both; the HiGHS MILP route (the default under
``DISCOPT_LP_ENGINE=auto``) receives ``milp_feasibility_jump`` as HiGHS's own
``mip_heuristic_run_feasibility_jump`` and refuses ``milp_trivial="off"`` (HiGHS has
no option for it). A non-``auto`` switch that no engine of the solve read is
named in ``solver_stats["heuristics"]["switches_not_applied"]`` with a warning.

The switches and the ledger travel on context variables (:mod:`contextvars`), which
a thread-pool worker does not inherit: a heuristic ever scheduled on an executor
must be submitted under ``contextvars.copy_context().run`` or it is neither
switched nor counted.
"""

from __future__ import annotations

import functools
import math
import time
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Optional, TypeVar, Union, cast

__all__ = ["HeuristicLedger", "attributed", "current", "scope"]

_F = TypeVar("_F", bound=Callable[..., Any])

_FIELDS = ("calls", "wall", "found", "offered", "rejected", "improvements")


class HeuristicLedger:
    """Counters for the primal heuristics of one solve."""

    def __init__(self) -> None:
        self.t_start = time.perf_counter()
        self.per: dict[str, dict[str, float]] = {}
        # (source, internal-minimize objective) of the last point the ledger saw
        # become the incumbent; compared with the final objective at publication.
        self._last_accept: Optional[tuple[str, float]] = None
        self._first_feasible: Optional[float] = None
        # Name of the search whose own incumbents are not reported point by point.
        self.search = "tree"

    def _row(self, name: str) -> dict[str, float]:
        row = self.per.get(name)
        if row is None:
            row = {f: 0 for f in _FIELDS}
            row["wall"] = 0.0
            self.per[name] = row
        return row

    # --- recording -----------------------------------------------------------
    def record_call(self, name: str, wall: float = 0.0) -> None:
        row = self._row(name)
        row["calls"] += 1
        row["wall"] += float(wall)

    @contextmanager
    def timed(self, name: str) -> Iterator[None]:
        """Count one call of ``name`` and charge it the time spent in the block."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record_call(name, time.perf_counter() - t0)

    def record_offer(self, name: str, accepted: bool, improved: bool, obj: Any = None) -> None:
        """One candidate point from ``name`` reached the incumbent gate.

        ``accepted`` is the gate's verdict; ``improved`` whether the point became
        the incumbent. ``obj`` is the point's objective in the route's internal
        minimisation sense, used only to attribute the final incumbent.
        """
        row = self._row(name)
        row["offered"] += 1
        if not accepted:
            row["rejected"] += 1
            return
        if improved:
            row["improvements"] += 1
            self.mark_feasible()
            try:
                val = float(obj)
            except (TypeError, ValueError):
                val = math.nan
            self._last_accept = (name, val)

    def record_found(self, name: str, obj: Any) -> None:
        """A route that installs the point itself (the native kernel's primal hook)
        returned a verified, improving candidate. Counted as found; whether it
        became the incumbent is the route's ``improvements`` total
        (:meth:`record_counts`). ``obj`` is minimisation-sense, as for
        :meth:`record_offer`, and attributes the final incumbent if it matches."""
        self._row(name)["found"] += 1
        self.mark_feasible()
        self._last_accept = (name, float(obj))

    def record_counts(self, name: str, **counts: float) -> None:
        """Add route-reported totals (e.g. the Rust MILP driver's) for ``name``."""
        row = self._row(name)
        for key, val in counts.items():
            if key not in _FIELDS:
                raise KeyError(f"unknown heuristic counter {key!r}")
            row[key] += val

    def mark_feasible(self, at: Optional[float] = None) -> None:
        """There is a point, since ``at`` (``time.perf_counter()``) or now. The earliest
        one counts."""
        since = (time.perf_counter() if at is None else at) - self.t_start
        if self._first_feasible is None or since < self._first_feasible:
            self._first_feasible = since

    def tree_improved(self) -> None:
        """The search itself installed an incumbent after the last heuristic one."""
        self.mark_feasible()
        self._last_accept = ("tree", math.nan)

    # --- publication ---------------------------------------------------------
    def incumbent_source(self, final_internal_obj: Optional[float]) -> Optional[str]:
        if final_internal_obj is None or not math.isfinite(final_internal_obj):
            return None
        if self._last_accept is not None:
            name, val = self._last_accept
            if name != "tree" and math.isfinite(val):
                tol = 1e-9 * max(1.0, abs(val))
                if abs(val - final_internal_obj) <= tol:
                    return name
        return self.search

    def as_stats(self, final_internal_obj: Optional[float] = None) -> dict[str, Any]:
        out: dict[str, Any] = {name: dict(row) for name, row in sorted(self.per.items())}
        out["incumbent_source"] = self.incumbent_source(final_internal_obj)
        out["time_to_first_feasible"] = self._first_feasible
        return out


_current: ContextVar[Optional[HeuristicLedger]] = ContextVar(
    "discopt_heuristic_ledger", default=None
)


# Depth of attributed heuristic calls on this context: only the OUTERMOST call is
# counted and switched, so a heuristic that runs another internally (RINS poses a
# sub-NLP through ``subnlp``) is charged once, to itself, and switching ``subnlp``
# off does not silently disable RINS.
_depth: ContextVar[int] = ContextVar("discopt_heuristic_depth", default=0)


def current() -> Optional[HeuristicLedger]:
    """The active solve's ledger, or ``None`` outside a solve."""
    return _current.get()


@contextmanager
def scope() -> Iterator[HeuristicLedger]:
    """Publish a fresh ledger for the block (a nested solve gets its own)."""
    led = HeuristicLedger()
    token = _current.set(led)
    # A solve nested inside a heuristic (a sub-MIP) attributes its own heuristics.
    depth_token = _depth.set(0)
    try:
        yield led
    finally:
        _depth.reset(depth_token)
        _current.reset(token)


def _n_points(out: Any) -> int:
    """Points in a heuristic's return value: ``None`` (or an empty list) is none, a
    list of ``(x, obj)`` is its length, anything else (a point, ``(x, obj)``) one."""
    if out is None:
        return 0
    if isinstance(out, list):
        return len(out)
    return 1


def attributed(
    name: Union[str, Callable[..., str]], *, declined: Callable[[], Any] = lambda: None
) -> Callable[[_F], _F]:
    """Count and time ``fn`` under ``name`` in the active solve's ledger.

    Inside a solve whose :class:`~discopt.solver_tuning.SolverTuning` switches
    ``name`` off (``Model.solve(heuristics={name: False})`` or
    ``DISCOPT_HEUR_<NAME>=0``, or ``"auto"`` for a heuristic in
    :data:`~discopt.solver_tuning.DEFAULT_OFF_HEURISTICS`), the outermost call
    returns ``declined()`` -- the value the function already returns when it finds
    nothing -- without running.
    Outside a solve (no ledger) the function runs unchanged and nothing is
    recorded, so the standalone :mod:`discopt.heuristics` API is never switched by
    a solve-time setting. ``name`` may be a callable of ``(args, kwargs)``.
    """

    def deco(fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            led = _current.get()
            depth = _depth.get()
            if led is None or depth > 0:
                return fn(*args, **kwargs)
            key = name(args, kwargs) if callable(name) else name
            from discopt.solver_tuning import current as _tuning

            if not _tuning().heuristic_runs(key):
                return declined()
            token = _depth.set(depth + 1)
            try:
                with led.timed(key):
                    out = fn(*args, **kwargs)
            finally:
                _depth.reset(token)
            n_found = _n_points(out)
            if n_found:
                led.record_counts(key, found=n_found)
            return out

        return cast(_F, wrapper)

    return deco


_MODE_TO_SWITCH = {"auto": None, "on": True, "off": False}

#: The ``heuristics=`` keys read by a pure-MILP engine rather than by a Python
#: heuristic function.
MILP_ENGINE_KEYS = ("milp_trivial", "milp_feasibility_jump")


class _MilpSwitchRequest:
    """The non-``auto`` MILP-engine switches of one solve, and which were read."""

    def __init__(self, modes: dict[str, str], applied: set[str]) -> None:
        self.modes = modes
        self.applied = applied


_milp_request: ContextVar[Optional[_MilpSwitchRequest]] = ContextVar(
    "discopt_milp_switch_request", default=None
)


def highs_milp_heuristic_options() -> list[tuple[str, Any]]:
    """HiGHS options carrying this solve's ``milp_feasibility_jump`` switch.

    Empty unless the switch is non-``auto``. Read by every HiGHS instance the solve
    builds (``lp_milp_highs._new_highs``); harmless on an LP.
    """
    req = _milp_request.get()
    if req is None:
        return []
    mode = req.modes.get("milp_feasibility_jump")
    if mode is None:
        return []
    return [("mip_heuristic_run_feasibility_jump", mode == "on")]


def enter_milp_route(engine: str) -> None:
    """A pure-MILP route (``"highs"`` or ``"rust"``) is about to solve the model.

    Names the route's search for ``incumbent_source`` and records which MILP-engine
    switches it honours. On ``"highs"``, ``milp_trivial="off"`` is refused: HiGHS has
    no option to disable its trivial-point heuristic, and accepting the switch would
    make it a silent no-op.
    """
    if engine not in ("highs", "rust"):
        raise ValueError(f"unknown MILP engine {engine!r}")
    led = _current.get()
    if led is not None:
        led.search = "highs" if engine == "highs" else "tree"
    req = _milp_request.get()
    if req is None:
        return
    if engine == "highs":
        if req.modes.get("milp_trivial") == "off":
            raise ValueError(
                "heuristics={'milp_trivial': False} cannot be applied on the HiGHS MILP "
                "route: HiGHS has no option "
                "to disable its trivial-point heuristic. Use the default engine (or "
                "milp_backend='native') to run the pure MILP on the Rust driver, which "
                "honours it, or leave the key at 'auto'."
            )
        # milp_feasibility_jump: forwarded by highs_milp_heuristic_options();
        # milp_trivial="on" is HiGHS's own default.
    req.applied.update(req.modes)


def _differs_only_in_heuristics(tuning: Any, ambient: Any) -> bool:
    """Whether ``tuning`` equals ``ambient`` in every field but the ``heur_*``
    switches (#2668)."""
    from dataclasses import fields

    for f in fields(tuning):
        if f.name.startswith("heur_"):
            continue
        if getattr(tuning, f.name) != getattr(ambient, f.name):
            return False
    return True


def publishes_heuristic_stats(solve: _F) -> _F:
    """Wrap ``Model.solve``: open a ledger for the call and publish it on the result.

    The result's ``solver_stats["heuristics"]`` is set on every :class:`SolveResult`
    the call returns, whichever route produced it (a streamed solve, which returns
    an iterator, is passed through unrecorded). The ledger is published after the
    route and the post-solve guards have run, so ``incumbent_source`` attributes the
    objective the caller is handed.
    """

    @functools.wraps(solve)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        from discopt import _rust
        from discopt import solver_tuning as _st

        # The Rust MILP driver's pre-root heuristics read per-thread switches; set
        # them from this solve's effective tuning (``heuristics=`` over ``tuning=``
        # over the ambient/env tuning) and restore the caller's on exit.
        #
        # ``heuristics=`` is consumed HERE. With an explicit ``tuning=`` it is folded
        # into that object; otherwise it is published as the ambient tuning for the
        # call, NOT passed as ``tuning=``: an explicit tuning routes a solve off the
        # native spatial kernel (``_native_kernel_reasons``), and switching one
        # heuristic off must not change the algorithm route.
        switches = kwargs.pop("heuristics", None)
        tuning = kwargs.get("tuning")
        ambient = _st.current()
        if (
            tuning is not None
            and not kwargs.get("stream")
            # A nested solve handed its parent's ``tuning=`` (recentring, the presolve
            # route) finds that same object already published as the ambient one below.
            # It is still the caller's explicit request, not an absent one.
            and not (tuning is ambient and _milp_request.get() is not None)
            and _differs_only_in_heuristics(tuning, ambient)
        ):
            # #2668: a ``tuning=`` that changes only ``heur_*`` switches is the
            # typed form of ``heuristics=``, and is handled like it: published as
            # the ambient tuning, not passed on, so it does not route the solve off
            # the native kernel.
            # ``heuristics=`` still wins over ``tuning=``, as below.
            switches = {
                **{k: tuning.heuristic_mode(k) for k in _st.HEURISTIC_KEYS},
                **(switches or {}),
            }
            kwargs.pop("tuning")
            tuning = None
        eff = tuning if tuning is not None else ambient
        ambient_token = None
        if switches is not None:
            eff = eff.with_heuristics(switches)
            # A streamed solve returns an iterator that runs after this call
            # returns, past any ambient scope set here, so it carries the switches
            # in ``tuning=`` (a stream does not run on the native kernel anyway).
            if tuning is not None or kwargs.get("stream"):
                kwargs["tuning"] = eff
            else:
                ambient_token = _st.set_current(eff)
        if ambient_token is None and tuning is not None and not kwargs.get("stream"):
            # #2668: ``Model.solve`` runs work before ``solve_model`` publishes
            # ``tuning=`` (the heuristics-first phase and the LP dive beside it read
            # ``solver_tuning.current()``); publish it for the whole call so those
            # reads honour it too. ``solve_model`` publishes the same object.
            ambient_token = _st.set_current(eff)
        if kwargs.get("stream") and any(
            eff.heuristic_mode(k) != "auto" for k in ("milp_trivial", "milp_feasibility_jump")
        ):
            # The Rust MILP switches are per-thread state set for the duration of
            # this call; a stream runs after it returns, so they would be ignored.
            raise ValueError(
                "heuristics= switches for milp_trivial / milp_feasibility_jump are not "
                "supported with stream=True; use DISCOPT_MILP_TRIVIAL_HEUR / "
                "DISCOPT_MILP_FEAS_JUMP instead"
            )
        prev = _rust.set_milp_pre_root_heuristics(
            _MODE_TO_SWITCH[eff.heuristic_mode("milp_trivial")],
            _MODE_TO_SWITCH[eff.heuristic_mode("milp_feasibility_jump")],
        )
        milp_before = _rust.milp_pre_root_heuristic_totals()
        driver_before = _rust.milp_driver_top_level_solves()
        # Which engine reads the MILP switches is decided inside the solve; record
        # what reached one, so a switch no engine read is reported, not silent. A
        # nested solve (the #1537 recentring) shares its parent's record.
        outer = _milp_request.get()
        req = _MilpSwitchRequest(
            {k: eff.heuristic_mode(k) for k in MILP_ENGINE_KEYS if eff.heuristic_mode(k) != "auto"},
            outer.applied if outer is not None else set(),
        )
        req_token = _milp_request.set(req)
        from discopt._relax.primal_heuristics import startpoint_scope

        try:
            with scope() as led, startpoint_scope():
                result = solve(self, *args, **kwargs)
        finally:
            _milp_request.reset(req_token)
            _rust.set_milp_pre_root_heuristics(*prev)
            if ambient_token is not None:
                _st.reset_current(ambient_token)
        if _rust.milp_driver_top_level_solves() > driver_before:
            req.applied.update(req.modes)  # the Rust driver read both switches
        milp_deltas = {}
        for name, after in _rust.milp_pre_root_heuristic_totals().items():
            delta = {k: after[k] - milp_before[name][k] for k in after}
            if delta["calls"]:
                milp_deltas[name] = delta
        # Whether this solve's own ledger saw anything, judged BEFORE the Rust MILP
        # engine's totals are added to it: those totals also cover any nested solve,
        # so counting them first made a nested solve's record look like this one's
        # and discarded it (#2441 item 3: the native kernel's seed heuristics on a
        # recentred twin -- pump, undercover -- vanished from ``solver_stats``).
        own_record = bool(led.per) or led._last_accept is not None
        if own_record:
            for name, delta in milp_deltas.items():
                led.record_counts(name, **delta)
        stats: Any = getattr(result, "solver_stats", False)
        if stats is False:
            return result  # not a SolveResult (streamed solve)
        obj = getattr(result, "objective", None)
        final: Optional[float] = None
        if obj is not None and getattr(result, "x", None):
            from discopt.modeling.core import ObjectiveSense

            objective = getattr(self, "_objective", None)
            is_max = objective is not None and objective.sense == ObjectiveSense.MAXIMIZE
            try:
                final = -float(obj) if is_max else float(obj)
            except (TypeError, ValueError):
                final = None
        not_applied = sorted(k for k in req.modes if k not in req.applied)
        if not_applied and outer is None:
            warnings.warn(
                f"heuristics= switches {not_applied} were not applied: no pure-MILP "
                "engine ran in this solve (they act only on the Rust MILP driver and "
                "the HiGHS MILP route)",
                UserWarning,
                stacklevel=2,
            )
        if stats and "heuristics" in stats and not own_record:
            # The route solved a twin through a nested ``Model.solve`` (the #1537
            # recentring) whose own ledger saw the heuristics; keep its record, and
            # add only the MILP-engine work the nested solve did not count itself.
            inner = stats["heuristics"]
            for name, delta in milp_deltas.items():
                row = inner.get(name)
                if not isinstance(row, dict):
                    inner[name] = dict(delta)
                    continue
                for k, v in delta.items():
                    extra = v - row.get(k, 0)
                    if extra > 0:
                        row[k] = row.get(k, 0) + extra
            if not_applied:
                stats["heuristics"]["switches_not_applied"] = not_applied
            return result
        if not own_record:
            # No nested record to keep: the totals are this solve's own.
            for name, delta in milp_deltas.items():
                led.record_counts(name, **delta)
        published = led.as_stats(final)
        if not_applied:
            published["switches_not_applied"] = not_applied
        result.solver_stats = {**(stats or {}), "heuristics": published}
        return result

    return cast(_F, wrapper)
