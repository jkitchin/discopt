"""The debugger on the solves of the Rust solver (#2933).

``Model.solve`` hands most models to the crate ``discopt-solver``, whose own command engine
(``crates/discopt-solver/src/debug``) knows more than the one of this package: ``diagnose``,
``viz``, ``diff``, ``goto``, the terms of a relaxation, and so on. A :class:`Bridge` puts a
:class:`~discopt.debug.session.DebugSession` in front of it:

* the built-in prompt and the JSON protocol only lend it their input and output, so a person
  and an agent get the engine of ``discopt-solver --debug`` and ``--debug-json``;
* a frontend of the caller's own is asked at every checkpoint, as on the Python routes. Its
  session decides where to pause, and :attr:`DebugContext.command` takes the commands that
  the Python engine does not have.

The bindings (``crates/discopt-python/src/debug_bindings.rs``) read the attributes and call
the methods, always on the thread that called ``Model.solve``.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .checkpoints import DEFAULT_STOP, Checkpoint
from .context import DebugContext, NodeLineage
from .engine import CommandResult, DebugCommandEngine
from .session import DebugSession

#: The files of this package, which a warning for its caller does not point at.
_HERE = str(Path(__file__).resolve().parents[1])


def _is_terminal(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):  # no terminal, or closed
        return False


def _kind_of(session: DebugSession) -> str:
    """Which side of the Rust debugger ``session`` is: see ``Bridge::debug`` in the bindings."""
    from .jsonproto import JsonFrontend
    from .repl import ReplFrontend

    frontend = session.frontend
    if frontend is None:
        return "quiet"
    if type(session) is not DebugSession or type(session.engine) is not DebugCommandEngine:
        return "guide"  # it does things of its own at a checkpoint
    if type(frontend) is JsonFrontend:
        return "json"
    if type(frontend) is not ReplFrontend:
        return "guide"
    own = frontend.asks_the_terminal
    return "terminal" if own and _is_terminal(sys.stdin) and _is_terminal(sys.stdout) else "screen"


class Bridge:
    """What the bindings need of a session, and what they call."""

    def __init__(
        self,
        session: DebugSession,
        model: Any = None,
        settings: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.session = session
        #: The built-in frontend, for its input and output.
        self._ends: Any = session.frontend
        self.model = model
        self.kind = _kind_of(session)
        self.file = getattr(model, "name", None)
        self.settings = [(k, _text(v)) for k, v in (settings or {}).items() if v is not None]
        self.on_error = session.enter_on_error
        self.goes_on = session.runs_freely
        self.steer = session.allow_steer
        self.first = _stops_of(session) if self.kind != "guide" else []
        self.first += ["artifacts inline"] if session.inline else []
        self.trace = session.trace
        self.page = session.page
        self.color = False
        self.overhears = False
        if self.kind in ("screen", "terminal"):
            self.color = getattr(session.frontend, "color", False)
        if self.kind == "json":
            self.overhears = getattr(session.frontend, "overhears", False)
        #: An exception of a frontend. The bindings raise it again, and it must not be read as
        #: the solver's refusal of a model.
        self.error: Optional[BaseException] = None
        self._names: list[str] = []
        #: What the columns stand for that the search has behind them.
        self._own: list[str] = []

    # ── a person at a prompt ──

    def ask(self, prompt: str) -> Optional[str]:
        try:
            line: Optional[str] = self._ends._read(prompt)
            return line
        except KeyboardInterrupt:
            return ""  # as in a shell: the line is dropped
        except EOFError:
            return None
        except BaseException as exc:
            self.error = exc
            raise

    def show(self, line: str) -> None:
        with _kept(self):
            self._ends._emit(line)

    # ── a program that speaks JSON ──

    def next(self) -> Optional[str]:
        with _kept(self):
            line: Optional[str] = self._ends._read()
            return line

    def waiting(self) -> Optional[str]:
        with _kept(self):
            line: Optional[str] = self._ends._waiting()
            return line

    def say(self, line: str) -> bool:
        with _kept(self):
            try:
                self._ends._write(json.loads(line))
            except BrokenPipeError:
                return False
            return True

    # ── a frontend of its own ──

    def at(
        self,
        event: str,
        names: Optional[list[str]],
        own: Optional[list[str]],
        lo: Optional[np.ndarray],
        hi: Optional[np.ndarray],
        point: Optional[np.ndarray],
        console: Any,
    ) -> bool:
        """The solve stands at a checkpoint. ``False`` ends it."""
        with _kept(self):
            if names is not None:
                self._names = names
            if own is not None:
                self._own = own
            ctx = context(
                json.loads(event),
                self._names,
                lo,
                hi,
                point,
                console.run,
                model=self.model,
                own=self._own,
            )
            return not self.session.on_checkpoint(ctx)

    # ── after the solve ──

    def absorb(self, left: Mapping[str, Any]) -> None:
        """Take over what the solve left of the session: its breakpoints and how it went on."""
        session = self.session
        session.held += float(left["held"])
        session.steered += [str(s) for s in left["steered"]]
        # A solve that told of nothing left the model to another method.
        session.traced = session.traced or bool((self.trace or self.page) and left["steps"])
        for why in left["unwritten"]:
            warnings.warn(f"debug: {why}", UserWarning, skip_file_prefixes=(_HERE,))
        if self.kind == "guide":
            return  # it kept its own state
        session.checkpoints_seen += int(left["steps"])
        if self.kind == "quiet" or not left["steps"]:
            return
        session.resume_as(str(left["last"]))
        _set_stops(session, left["stops"])
        # Another route may take the model from here: it greets with what it can do.
        self._ends.greets_again()


class _kept:
    """Keep an exception on its way through Rust, to tell it from one of the solver."""

    def __init__(self, bridge: Bridge) -> None:
        self.bridge = bridge

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: Any, exc: Optional[BaseException], tb: Any) -> None:
        if exc is not None:
            self.bridge.error = exc


def _text(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _stops_of(session: DebugSession) -> list[str]:
    """The commands that make the breakpoints of ``session``."""
    engine = session.engine
    out = [f"break {n}" for n in sorted(engine.iter_breaks)]
    out += [f"tbreak {n}" for n in sorted(engine.temp_breaks)]
    out += [f"break if {c.raw}" for c in engine.conditions]
    out += [f"break on {e}" for e in sorted(engine.events)]
    out += [f"stop-at {c.value}" for c in sorted(session.stop_checkpoints - DEFAULT_STOP)]
    out += [f"watch {w}" for w in engine.watches]
    return out + session.carried


def _set_stops(session: DebugSession, stops: Sequence[str]) -> None:
    """The other way round. What the Python engine does not know is carried along."""
    engine = session.engine
    engine.iter_breaks.clear()
    engine.temp_breaks.clear()
    engine.conditions.clear()
    engine.events.clear()
    engine.watches.clear()
    session.stop_checkpoints = set(DEFAULT_STOP)
    session.carried = []
    for command in stops:
        kind, _, what = command.partition(" ")
        if kind == "watch":
            engine.watches.append(what)
            continue
        known = kind != "break" or not what.startswith("var ")
        if not known or not engine.execute(command, None, session).ok:  # type: ignore[arg-type]
            session.carried.append(command)


def _number(value: Any, none: float) -> float:
    return none if value is None else float(value)


def _lineage(rows: Mapping[str, Any]) -> NodeLineage:
    branch_value = [_number(v, math.nan) for v in rows["branch_value"]]
    return NodeLineage.from_dict({**rows, "id": rows["ids"], "branch_value": branch_value})


def context(
    event: Mapping[str, Any],
    names: list[str],
    lo: Optional[np.ndarray],
    hi: Optional[np.ndarray],
    point: Optional[np.ndarray],
    run: Any,
    *,
    model: Any = None,
    own: Sequence[str] = (),
) -> DebugContext:
    """The context of a pause of the Rust solver, from its event.

    Its nodes come one at a time, so a batch has one. ``names`` are the columns of the boxes
    and points: the search may run on another form of the declared model, with columns of its
    own (``extra["path"]`` says which). ``own`` are what the columns stand for that the search
    has behind these, for terms of the model. Values and bounds have the sign of the model, also for
    a maximization.
    """
    node = event.get("node") or {}
    ids = None if not node else np.array([node["id"]], dtype=np.int64)
    relaxed = node.get("relaxation")

    def command(text: str) -> CommandResult:
        answer = json.loads(run(text))
        return CommandResult(answer["output"], data=answer["data"], ok=answer["ok"])

    search = event.get("search") or {}
    extra: dict[str, Any] = {"search": search, "path": search.get("path") or []}
    if event.get("reason"):
        extra["error"] = event["reason"]
    ctx = DebugContext(
        checkpoint=Checkpoint(str(event["checkpoint"])),
        iteration=int(event["iter"] or 0),
        elapsed=_number(event["elapsed"], 0.0),
        node_count=int(event["nodes"] or 0),
        open_nodes=int(event["open_nodes"] or 0),
        incumbent_obj=event["incumbent"],
        best_bound=_number(event["bound"], -math.inf),
        gap=event["gap"],
        batch_ids=ids,
        batch_lb=None if lo is None or ids is None else lo[None, :],
        batch_ub=None if hi is None or ids is None else hi[None, :],
        batch_lineage=_lineage(event["batch"]) if event.get("batch") else None,
        created=_lineage(event["created"]) if event.get("created") else None,
        model=model,
        names=names,
        column_names=[*names, *own],
        command=command,
        extra=extra,
    )
    if relaxed is not None and ids is not None:
        ctx.result_lbs = np.array([_number(relaxed["bound"], -math.inf)])
        ctx.result_feas = np.array([relaxed["status"] == "optimal"])
        if point is not None:
            ctx.result_sols = point[None, :]
    ctx.steer = CrateSteer(ctx)
    return ctx


class CrateSteer:
    """:class:`~discopt.debug.steer.DebugSteer` for a solve of the Rust solver, which checks a
    point on the declared model itself."""

    can_inject = True

    def __init__(self, ctx: DebugContext) -> None:
        self._ctx = ctx

    def _run(self, command: str) -> CommandResult:
        assert self._ctx.command is not None
        return self._ctx.command(command)

    def inject(self, solution: Any) -> tuple[bool, Optional[float], str]:
        """See :meth:`DebugSteer.inject`. An adopted point counts from the next node."""
        x = np.asarray(solution, dtype=np.float64).ravel()
        if not np.all(np.isfinite(x)):
            raise ValueError("inject: solution contains non-finite entries")
        here, names = self._ctx.result_sols, self._ctx.names or []
        command = "inject"
        if here is None or not np.array_equal(x, here[0]):
            if len(x) != len(names):
                raise ValueError(f"inject: the search has {len(names)} columns, not {len(x)}")
            command += "".join(f" {n}={float(v)!r}" for n, v in zip(names, x))
        found = self._run(command)
        if not found.ok:
            return False, None, "rejected: " + " ".join(found.output)
        data = found.data or {}
        return bool(data["accepted"]), float(data["objective"]), str(data["outcome"])

    def hint(self, node_ids: Any, var_indices: Any) -> None:
        """See :meth:`DebugSteer.hint`. The search has one node in hand."""
        ids = np.asarray(node_ids, dtype=np.int64).ravel()
        columns = np.asarray(var_indices, dtype=np.int64).ravel()
        if ids.shape != columns.shape:
            raise ValueError("hint: node_ids and var_indices must have equal length")
        names = self._ctx.names or []
        hand = None if self._ctx.batch_ids is None else int(self._ctx.batch_ids[0])
        for node, column in zip(ids, columns):
            if hand is not None and node != hand:
                raise ValueError(f"hint: the node in hand is {hand}, not {node}")
            if not 0 <= column < len(names):
                raise ValueError(f"hint: the search has no column {column}")
            found = self._run(f"hint {names[column]}")
            if not found.ok:
                raise ValueError(" ".join(found.output))


def replay(path: str, session: DebugSession) -> None:
    """Look at the solve whose trace is in the file ``path`` with ``session``."""
    from discopt import _rust

    if not hasattr(_rust, "replay_trace_py"):
        raise ImportError("this extension was built without the Rust solver: no trace can be read")
    bridge = Bridge(session)
    if bridge.kind == "guide":
        raise ValueError("a trace needs the built-in prompt or JSON, not a frontend of your own")
    with open(path, encoding="utf-8"):  # what is wrong with it, in Python's words
        pass
    _rust.replay_trace_py(str(path), bridge)
