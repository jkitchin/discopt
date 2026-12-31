"""Newline-delimited JSON protocol frontend for the debugger.

This is the agent-facing twin of the human REPL: it shares the exact same
:class:`~discopt.debug.engine.DebugCommandEngine`, so an LLM agent, script, or
GUI drives the solver with identical semantics. Modeled on pounce's
``pounce-dbg/1`` protocol.

Wire format (all newline-delimited JSON on a single stream):

* first output line is a ``hello`` handshake advertising every checkpoint,
  event, command, metric, and capability — clients feature-detect off it and
  never need out-of-band docs;
* at each pause the frontend emits a ``pause`` event (or a ``terminated`` event
  at the final checkpoint), then reads command objects until one resumes;
* each command yields a ``result`` event echoing the client's ``id`` as
  ``request_id``; ``ok`` is ``false`` when the command failed (unknown verb,
  raised, or unavailable at this checkpoint), so agents can branch on it.

Input commands are either a bare string (``"continue"``) or an object
(``{"cmd": "print", "args": ["node", "0"], "id": 7}``); ``{"cmd": "break if
gap<0.2", "id": 8}`` (whole command in ``cmd``) is also accepted.
"""

from __future__ import annotations

import json
import math
import os
import select
import sys
from typing import TYPE_CHECKING, Any, Callable, Optional

from .checkpoints import EVENTS, Checkpoint
from .engine import Control, _var_names
from .steer import READ_ONLY, STEERING

if TYPE_CHECKING:
    from .context import DebugContext
    from .session import DebugSession

PROTOCOL = "discopt-dbg/1"

# Canonical command verbs advertised in the handshake (aliases omitted).
_COMMANDS = [
    "step",
    "stepi",
    "continue",
    "run",
    "stop-at",
    "detach",
    "quit",
    "break",
    "tbreak",
    "info",
    "print",
    "watch",
    "inject",
    "hint",
    "help",
]

_METRICS = ["nodes", "open", "incumbent", "bound", "gap", "iter", "elapsed"]


def _capabilities(allow_steer: bool = True) -> dict[str, Any]:
    """What this debugger build can do — clients branch on these, not version."""
    return {
        "inspect": True,
        # inject (validated vs original problem) + branch hint, if a person allows it
        "safe_steer": allow_steer,
        "mutate_iterate": False,  # certificate-safe: no node-box/bound edits
        "conditional_breakpoints": "compound_and",  # '&&' only; no '||'/grouping
        "event_breakpoints": True,
        "request_ids": True,
        "rewind": False,
        "resolve": False,
        "progress_events": False,
        "terminal_checkpoint": True,
        # #2049: the pause event carries ``batch`` (the batch's ids and lineage)
        # when the route reports lineage, and ``created`` at after_process.
        "pause_batch_lineage": True,
        "pause_created": True,
    }


class JsonFrontend:
    """Drives the command engine over a newline-delimited JSON stream."""

    def __init__(
        self,
        *,
        read_fn: Optional[Callable[[], Optional[str]]] = None,
        write_fn: Optional[Callable[[dict], None]] = None,
        waiting_fn: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        if read_fn is None:
            stdin = _Stdin()
            read_fn, waiting_fn = stdin.read, stdin.waiting if stdin.overhears else None
        self._read = read_fn
        #: The next line if there is one already. With it a program can pause a solve that
        #: runs, on the routes of the Rust solver (#2933).
        self._waiting = waiting_fn
        self._write = write_fn or _stdout_writer()
        self._hello_sent = False

    @property
    def overhears(self) -> bool:
        return self._waiting is not None

    def greets_again(self) -> None:
        """Another command engine takes over: its ``hello`` says what it can do."""
        self._hello_sent = False

    # ── event emitters ──

    def _emit(self, obj: dict) -> None:
        # Non-finite floats (inf/nan) are not valid JSON; strict agent parsers
        # reject them. Coerce to null so the stream is always RFC-8259 clean.
        self._write(_json_safe(obj))

    def _hello(self, allow_steer: bool = True) -> dict:
        steering = {"allowed": True, "warning": STEERING}
        if not allow_steer:
            steering = {"allowed": False, "why": READ_ONLY}
        return {
            "event": "hello",
            "protocol": PROTOCOL,
            "engine": "python",
            "checkpoints": [c.value for c in Checkpoint],
            "events": sorted(EVENTS),
            "commands": _COMMANDS,
            "metrics": _METRICS,
            "capabilities": _capabilities(allow_steer),
            "steering": steering,
        }

    def _pause_event(self, ctx: "DebugContext") -> dict:
        m = ctx.metrics()
        event = "terminated" if ctx.checkpoint is Checkpoint.TERMINATED else "pause"
        payload = {
            "event": event,
            "checkpoint": ctx.checkpoint.value,
            "iter": ctx.iteration,
            "nodes": ctx.node_count,
            "open_nodes": ctx.open_nodes,
            "incumbent": ctx.incumbent_obj,
            "bound": ctx.best_bound if ctx.best_bound not in (float("-inf"),) else None,
            "gap": ctx.gap,
            "elapsed": m["elapsed"],
            "n_batch": ctx.n_batch,
            "reason": ctx.extra.get("reason"),
            "waiting": True,  # for a command, as every event here
        }
        if ctx.batch_lineage is not None:
            payload["batch"] = ctx.batch_lineage.to_dict(_var_names(ctx))
        if ctx.created is not None:
            payload["created"] = ctx.created.to_dict(_var_names(ctx))
        return payload

    def _result_event(self, res, command: str, req_id: Any) -> dict:
        return {
            "event": "result",
            "request_id": req_id,
            "command": command,
            "ok": res.ok,
            "output": res.output,
            "data": res.data,
            # Whether the solve goes on, so that the next event is a pause or the end.
            "resumed": res.control is not Control.NONE,
        }

    # ── the Frontend protocol ──

    def interact(self, ctx: "DebugContext", session: "DebugSession") -> Control:
        if not self._hello_sent:
            self._emit(self._hello(session.allow_steer))
            self._hello_sent = True

        self._emit(self._pause_event(ctx))

        while True:
            line = self._read()
            if line is None:  # EOF: client hung up -> run to completion
                return Control.CONTINUE
            line = line.strip()
            if not line:
                continue
            command, req_id = _parse_command(line)
            if command is None:
                self._emit(
                    {
                        "event": "result",
                        "request_id": req_id,
                        "command": None,
                        "ok": False,
                        "output": [
                            f"malformed command: {line[:200]!r}. Send text, or an object such as "
                            '{"cmd": "print node 0", "id": 3}'
                        ],
                        "data": None,
                        "resumed": False,
                    }
                )
                continue
            res = session.engine.execute(command, ctx, session)
            self._emit(self._result_event(res, command, req_id))
            if res.control is not Control.NONE:
                return res.control


def _json_safe(value: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _parse_command(line: str) -> tuple[Optional[str], Any]:
    """Return ``(command_string, request_id)`` from one input line.

    Accepts a bare string, a bare JSON string literal, or an object with
    ``cmd`` (+ optional ``args``, one word or a list of them, and ``id``).
    ``None`` for the command says that the line is none; nothing raises, for an
    exception here would end the solve.
    """
    try:
        obj = json.loads(line)
    except (ValueError, RecursionError):  # no JSON, a number too long, or too deep
        # Treat a raw, unquoted line as the command itself. Half an object is none.
        return (None if line.startswith("{") else line), None

    if isinstance(obj, str):
        return obj, None
    if isinstance(obj, dict):
        cmd = obj.get("cmd")
        if not isinstance(cmd, str):
            return None, obj.get("id")
        args = obj.get("args")
        if args is None:
            args = []
        words = args if isinstance(args, list) else [args]
        if any(isinstance(a, bool) or not isinstance(a, (str, int, float)) for a in words):
            return None, obj.get("id")
        return " ".join([cmd, *map(str, words)]), obj.get("id")
    return None, None


class _Stdin:
    """Lines of standard input, and whether one is there without waiting for it.

    For the second it reads the file itself, past Python's buffer, which cannot be asked. What
    was read ahead belongs to the process: a later solve goes on from there.
    """

    _ahead = b""

    def __init__(self, file: Optional[int] = None) -> None:
        """``file`` is a descriptor, by default that of ``sys.stdin``."""
        self._own = file is not None
        try:
            self._file: Optional[int] = sys.stdin.fileno() if file is None else file
        except (AttributeError, OSError, ValueError):  # not a file: a test, or a notebook
            self._file = None
        # ``select`` takes pipes and terminals only there.
        self.overhears = self._file is not None and os.name == "posix"
        #: Whether the other side has gone.
        self.ended = False

    @staticmethod
    def _line() -> Optional[str]:
        line, end, rest = _Stdin._ahead.partition(b"\n")
        if not end:
            return None
        _Stdin._ahead = rest
        return line.decode("utf-8", "replace") + "\n"

    def _more(self) -> bool:
        assert self._file is not None
        found = os.read(self._file, 1 << 16)
        _Stdin._ahead += found
        self.ended = not found
        return bool(found)

    def read(self) -> Optional[str]:
        if not self.overhears and not self._own:
            return sys.stdin.readline() or None
        while (line := self._line()) is None:
            if not self._more():
                rest, _Stdin._ahead = _Stdin._ahead, b""
                return rest.decode("utf-8", "replace") or None
        return line

    def waiting(self) -> Optional[str]:
        line = self._line()
        while line is None and select.select([self._file], [], [], 0)[0] and self._more():
            line = self._line()
        return line


def _stdout_writer() -> Callable[[dict], None]:
    def write(obj: dict) -> None:
        # default=str is a safety net for any stray numpy scalar; _json_safe has
        # already handled non-finite floats upstream.
        sys.stdout.write(json.dumps(obj, default=str) + "\n")
        sys.stdout.flush()

    return write
