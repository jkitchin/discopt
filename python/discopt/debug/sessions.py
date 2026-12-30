"""Debug sessions for an agent (#2933): each is a solve in a process of its own.

:class:`Sessions` is what the ``debug_*`` tools of ``discopt mcp`` do. It has no need of the
MCP SDK, so a program can use it too::

    sessions = Sessions()
    start = sessions.start(path="model.nl")
    sessions.command(start["session_id"], "run +100", timeout=30)
    sessions.command(start["session_id"], "diagnose")

The child runs ``Model.solve(debug=...)`` with the JSON protocol on descriptors of its own, so
it is the solve that runs without a debugger, and what a model script or a solver prints
cannot get into the protocol. A child that crashes takes nothing with it.

An answer is sized for an agent: a long list is cut to its first entries, ``truncated`` says
where, and ``full`` names a file with the whole of it. No call waits without an end: a command
that overruns its ``timeout`` pauses the solve and says so.
"""

from __future__ import annotations

import atexit
import collections
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Optional

from .steer import STEERING

#: Sessions at a time. Each is a process that solves.
MAX_SESSIONS = 8
#: Seconds until the first pause: the imports, the model and the presolve.
STARTUP_S = 120.0
#: Seconds for a solve to come to a checkpoint once it is told to pause.
PAUSE_GRACE_S = 15.0
#: Seconds for a solve that is told to end.
QUIT_GRACE_S = 10.0
#: Seconds to read the last lines of a child that has died. They are there already; only a
#: process that the child started, and that still runs, keeps its stderr open for longer.
LAST_LINES_S = 2.0
#: Default seconds for a command.
COMMAND_S = 30.0
#: Characters of an answer's data, and entries of a list in it, before the rest goes to a file.
DATA_CHARS = 8_000
LIST_ENTRIES = 25
#: Lines of an answer, and characters of a line.
OUTPUT_LINES = 60
LINE_CHARS = 1_000

GUIDE = f"""\
# Find out why a discopt solve is slow or stuck

1. `debug_start` a model. It pauses before the first node.
2. Let it work for a while: `debug_command` with `run +200` (200 more nodes) or `continue`. A
   command that takes longer than `timeout` pauses the solve and returns.
3. `diagnose`: findings, the most severe first. Each has a `code`, the numbers it rests on and
   what may help. Start from these, and check them:
   - `no_bound`, `bound_stalled`: `print terms` (what the relaxation loses, by term),
     `print objective` (the part of the objective without a bound), `print box`.
   - `no_incumbent`: `print point`, `print equation NAME`.
   - `same_variable`, `same_term`: `viz branching`, `print var NAME`, `print term NAME`.
   - `open_variable`: a side of a variable has no bound; the user can add one.
   - `lp_uncertified`: `viz lp`. `time_outside_tree`: `viz time`. `narrow_nodes`: `print
     node`, for nodes too narrow to split whose bounds are still too weak.
   - `steered`: this search was changed by hand, so it is not the one of a plain solve.
4. Look closer: `print node N`, `print path N`, `diff` (what a node changed), `goto N`, and
   `debug_viz` for `tree`, `progress`, `terms`, `term`, `box`, `branching`, `open`, `lp`, `time`.
5. Tell the user the cause, the numbers that show it, and a change to the model that removes
   it: a bound for a variable, another form of a term, another scale. Then test the change by
   solving the changed model (`debug_start` again, or `solve_python`).
6. `debug_close` when you are done.

`help` lists all commands. Breakpoints: `break 50`, `break if gap<0.05 && nodes>=100`,
`break on new_incumbent`, `break var x1`. At the end of the solve it pauses once more, and
every command that looks still works.

`debug_viz` with `page=true` writes a page that a person can open in a browser: give them its
path. A session with `trace=FILE` keeps the solve, and `debug_start(replay=FILE)` looks at it
again without solving, also for a file of `discopt-solver --trace`.

A model that another route than the Rust solver takes (`engine: python`) has the smaller
engine: it steps, breaks, prints and watches, and has no `diagnose` or `viz`. A model that
needs no search tree, such as an LP, has one pause, at its end, or with that engine none.

## What it cannot do

A session only looks, so with `engine: rust` the search is the one of a plain solve. With
`engine: python` it can be another one: compare `algorithm_route` in the two results. `inject`
(offer a point) and `hint` (split at a variable) are refused unless the user started this
server with `--allow-steer`; do not look for another way. Then {STEERING} Say so when you
report such a run, and take times and node counts from a plain solve.
"""

#: Commands that let a solve go on. At its end they would only end the session.
_ON = {"step", "s", "n", "stepi", "si", "continue", "c", "run", "r", "detach"}


class SessionError(ValueError):
    """A request that a session cannot serve. The text is for the caller."""


def fit(value: Any, most: int) -> tuple[Any, list[str]]:
    """``value`` with its long lists cut to ``most`` entries, and where that was."""
    cut: list[str] = []

    def walk(v: Any, at: str) -> Any:
        if isinstance(v, dict):
            return {k: walk(x, f"{at}.{k}" if at else str(k)) for k, x in v.items()}
        if isinstance(v, list):
            if len(v) > most:
                cut.append(f"{at or 'data'}: {most} of {len(v)}")
            return [walk(x, f"{at}[]") for x in v[:most]]
        return v

    return walk(value, ""), sorted(set(cut))


class _Session:
    """One child and what it has said."""

    def __init__(self, name: str, spec: dict[str, Any], what: str, folder: str) -> None:
        self.name = name
        self.what = what
        self.folder = folder
        #: ``starting``, ``running``, ``paused``, ``over`` (paused at the end of the solve),
        #: ``finished`` or ``died``.
        self.state = "starting"
        self.hello: dict[str, Any] = {}
        self.pause: dict[str, Any] = {}
        self.result: Optional[dict[str, Any]] = None
        self.begun = time.monotonic()
        self.files = 0
        self._asked = 0
        self._answers: dict[int, dict[str, Any]] = {}
        #: What the commands of a script said: they have no id, for nobody sent them.
        self._unasked: list[dict[str, Any]] = []
        self._progress = 0
        self._last_progress: Optional[dict[str, Any]] = None
        self._changed = threading.Condition()
        self._busy = threading.Lock()
        self._sends = threading.Lock()
        self._log: collections.deque[str] = collections.deque(maxlen=30)
        self._process = subprocess.Popen(
            [sys.executable, "-m", "discopt.debug.sessions"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        named = f"discopt-debug-{name}"
        self._logger = threading.Thread(target=self._keep_log, daemon=True, name=f"{named}-log")
        self._logger.start()
        threading.Thread(target=self._listen, daemon=True, name=named).start()
        self._send(spec)

    # ── the child ──

    def _send(self, message: dict[str, Any]) -> None:
        assert self._process.stdin is not None
        with self._sends:
            try:
                self._process.stdin.write(json.dumps(message) + "\n")
                self._process.stdin.flush()
            except OSError:  # it has gone, which ``_listen`` finds out
                pass

    def _keep_log(self) -> None:
        assert self._process.stderr is not None
        for line in self._process.stderr:
            self._log.append(line.rstrip())

    def _listen(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            event = json.loads(line)
            with self._changed:
                self._take(event)
                self._changed.notify_all()
        code = self._process.wait()
        self._logger.join(LAST_LINES_S)  # its last words, before anyone is told that it died
        with self._changed:
            if self.state != "finished":
                self.state = "died"
                self._log.append(f"the process ended with code {code}")
            self._changed.notify_all()

    def _take(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "hello":
            self.hello = event
        elif kind in ("pause", "terminated"):
            self.pause = event
            if event.get("waiting"):
                self.state = "paused" if kind == "pause" else "over"
        elif kind == "result":
            if event["request_id"] is None:
                self._unasked.append(event)
            else:
                self._answers[event["request_id"]] = event
            if event.get("resumed"):
                self.state = "running"
        elif kind == "progress":
            self._progress += 1
            self._last_progress = event
        elif kind == "finished":
            self.result = event["result"]
            self.state = "finished"

    def _wait(self, done: Any, seconds: float) -> bool:
        seconds = min(max(0.0, seconds), threading.TIMEOUT_MAX)
        with self._changed:
            return self._changed.wait_for(lambda: done() or self.ended, seconds)

    @property
    def ended(self) -> bool:
        return self.state in ("finished", "died")

    @property
    def waits(self) -> bool:
        return self.state in ("paused", "over")

    @property
    def can_be_paused(self) -> bool:
        return bool(self.hello.get("capabilities", {}).get("pause_command"))

    # ── what is asked of it ──

    def settle(self, timeout: float) -> str:
        """Wait until it pauses or ends, and pause it if ``timeout`` is over; the outcome."""
        if self._wait(lambda: self.waits, timeout):
            return self.state
        if self.can_be_paused:
            self._ask("pause")
            if self._wait(lambda: self.waits, PAUSE_GRACE_S):
                return "paused_by_timeout" if self.state == "paused" else self.state
        return self.state

    def _ask(self, text: str) -> int:
        with self._sends:  # another call may pause the solve at the same time
            self._asked += 1
            number = self._asked
        self._send({"cmd": text, "id": number})
        return number

    def command(self, text: str, timeout: float) -> dict[str, Any]:
        """The answer to ``text``. If it lets the solve go on, also where it paused next."""
        words = text.split()
        if not words:
            raise SessionError("an empty command; 'help' lists them")
        if self.ended:
            raise SessionError(f"session {self.name} has {self.state}; start another one")
        if not self._busy.acquire(blocking=False):
            if words == ["pause"] and self.state == "running" and self.can_be_paused:
                return {"ok": True, "outcome": self.settle(0.0)}  # which ends the other call too
            raise SessionError(f"session {self.name} is busy with another command")
        try:
            return self._command(text, words, timeout)
        finally:
            self._busy.release()

    def _command(self, text: str, words: list[str], timeout: float) -> dict[str, Any]:
        began = time.monotonic()
        if not self.waits:
            if words != ["pause"]:
                raise SessionError(
                    f"session {self.name} is {self.state}: only 'pause' works now. debug_state "
                    "waits for it, and debug_close ends it"
                )
            if not self.can_be_paused:
                raise SessionError("this solve cannot be paused from outside; debug_state waits")
            return {"ok": True, "outcome": self.settle(0.0)}
        if self.state == "over" and words[0].lower() in _ON:
            raise SessionError(
                "the solve is over, so nothing goes on. Commands that look still work; goto N, "
                "restart and resolve NAME=VALUE solve it again; debug_close ends the session"
            )
        self._progress, self._last_progress = 0, None
        self._unasked = []
        number = self._ask(text)
        if not self._wait(lambda: number in self._answers, timeout):
            return {"ok": False, "outcome": "no_answer"}  # a long ``inject`` or ``resolve``
        answer = self._answers.pop(number, None)
        if answer is None:
            return {"ok": False, "outcome": self.state}
        found = {"ok": answer["ok"], "output": answer["output"], "data": answer["data"]}
        found["outcome"] = "answered"
        left = timeout - (time.monotonic() - began)
        if answer.get("resumed"):
            found["outcome"] = self.settle(left)
        elif words[0].lower() == "source" and answer["ok"]:
            self._script(found, left)
        return found

    def _script(self, found: dict[str, Any], timeout: float) -> None:
        """Put into ``found`` what the commands of a file say, once the last one is done."""
        behind = self._ask("info")  # which is read after them
        if not self._wait(lambda: behind in self._answers, timeout):
            self.settle(0.0)
            self._wait(lambda: behind in self._answers, PAUSE_GRACE_S)
        self._answers.pop(behind, None)
        with self._changed:
            did = list(self._unasked)
        found["ok"] = all(e["ok"] for e in did)
        for e in did:
            # A line that is no command at all comes back without one.
            found["output"] += [f"> {e['command'] or '(not a command)'}", *e["output"]]
        found["data"] = [{k: e[k] for k in ("command", "ok", "data")} for e in did]
        if any(e["resumed"] for e in did):
            found["outcome"] = self.state

    def close(self) -> None:
        """End the solve and the process, and leave the result if there is one in time."""
        if self.waits or self.can_be_paused and not self.ended:
            if not self.waits:
                self.settle(0.0)
            self._ask("quit")
            self._wait(lambda: False, QUIT_GRACE_S)
        if self._process.poll() is None:
            self._process.kill()
        self._wait(lambda: False, QUIT_GRACE_S)

    def kill(self) -> None:
        if self._process.poll() is None:
            self._process.kill()

    # ── what is said of it ──

    def report(self) -> dict[str, Any]:
        """Where it stands."""
        out: dict[str, Any] = {"session_id": self.name, "model": self.what, "state": self.state}
        if self.pause:
            hidden = ("event", "waiting", "batch", "created")
            out["at"] = {k: v for k, v in self.pause.items() if k not in hidden}
        if self._progress:
            out["progress"] = {"count": self._progress, "last": self._last_progress}
        if self.result is not None:
            out["result"] = self.result
            if not self.result["ok"]:
                out.update(ok=False, error=self.result["error"])
        if self.state == "died":
            out.update(ok=False, error="its process died", stderr_tail="\n".join(self._log))
        return out

    def file(self, name: str) -> str:
        self.files += 1
        return os.path.join(self.folder, f"{self.name}-{self.files}-{name}")


class Sessions:
    """The debug sessions of one server. ``allow_steer`` is for the person who starts it."""

    def __init__(self, allow_steer: bool = False) -> None:
        self.allow_steer = allow_steer
        self._all: dict[str, _Session] = {}
        self._made = 0
        self._lock = threading.Lock()
        self._folder = tempfile.TemporaryDirectory(prefix="discopt-debug-")
        atexit.register(self.kill_all)

    def kill_all(self) -> None:
        """End every child at once."""
        for s in list(self._all.values()):
            s.kill()

    def _get(self, session_id: str) -> _Session:
        try:
            return self._all[session_id]
        except KeyError:
            known = ", ".join(self._all) or "none"
            raise SessionError(f"no session {session_id!r}; there are: {known}") from None

    def _sized(self, session: _Session, answer: dict[str, Any], name: str) -> dict[str, Any]:
        """``answer`` cut to a size for an agent, with a file for the whole."""
        lines, data = answer.get("output") or [], answer.get("data")
        cut: list[str] = []
        if len(lines) > OUTPUT_LINES:
            cut.append(f"output: {OUTPUT_LINES} of {len(lines)}")
        if any(len(line) > LINE_CHARS for line in lines[:OUTPUT_LINES]):
            cut.append(f"output[]: {LINE_CHARS} characters")
        small, most = data, LIST_ENTRIES
        while len(json.dumps(small)) > DATA_CHARS and most >= 1:
            small, where = fit(data, most)
            most //= 2
            if len(json.dumps(small)) <= DATA_CHARS or most < 1:
                cut += where
        if len(json.dumps(small)) > DATA_CHARS:
            small, cut = None, [*cut, "data"]
        if cut:
            path = session.file(f"{re.sub(r'[^\w-]', '_', name)[:40]}.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump({"output": lines, "data": data}, file)
            shown = [x if len(x) <= LINE_CHARS else x[:LINE_CHARS] + "..." for x in lines]
            answer = {**answer, "output": shown[:OUTPUT_LINES], "data": small}
            answer.update(truncated=cut, full=path)
        return answer

    def start(
        self,
        path: Optional[str] = None,
        source: Optional[str] = None,
        replay: Optional[str] = None,
        *,
        time_limit: float = 300.0,
        gap_tolerance: Optional[float] = None,
        max_nodes: Optional[int] = None,
        trace: Optional[str] = None,
        timeout: float = STARTUP_S,
    ) -> dict[str, Any]:
        """Start a session with the model of ``path`` or ``source``, or with the solve that
        the trace ``replay`` is of. It comes back paused at the first checkpoint."""
        given = {"path": path, "source": source, "replay": replay}
        given = {k: v for k, v in given.items() if v is not None}
        if len(given) != 1:
            raise SessionError("give exactly one of path, source and replay")
        options = {"time_limit": float(time_limit)}
        if gap_tolerance is not None:
            options["gap_tolerance"] = float(gap_tolerance)
        if max_nodes is not None:
            options["max_nodes"] = int(max_nodes)
        spec = {**given, "options": options, "allow_steer": self.allow_steer, "trace": trace}
        what = path or replay or "python source"
        with self._lock:
            open_ones = [s.name for s in self._all.values() if not s.ended]
            if len(open_ones) >= MAX_SESSIONS:
                raise SessionError(
                    f"{MAX_SESSIONS} sessions are open, which is the limit: close one of "
                    + ", ".join(open_ones)
                )
            self._made += 1
            name = f"s{self._made}"
            session = self._all[name] = _Session(name, spec, what, self._folder.name)
        session.settle(timeout)
        out = session.report()
        if session.hello:
            out.update({k: session.hello.get(k) for k in ("engine", "commands", "steering")})
        if session.state == "finished" and session.result and session.result["ok"]:
            out["note"] = "the solve ended without a pause: its route has no search tree"
        return out

    def command(self, session_id: str, command: str, timeout: float = COMMAND_S) -> dict[str, Any]:
        """Do ``command`` in a session."""
        session = self._get(session_id)
        answer = session.command(command, timeout)
        moved = answer["outcome"] != "answered"
        answer = self._sized(session, answer, command.split()[0])
        where = session.report() if moved else {"session_id": session_id, "state": session.state}
        return {"command": command[:LINE_CHARS], **answer, **where}

    def viz(
        self, session_id: str, view: str, name: Optional[str] = None, page: bool = False
    ) -> dict[str, Any]:
        """The data of a picture, drawn as text too, and a page for a browser if asked."""
        session = self._get(session_id)
        answer = session.command(f"viz {view} {name or ''}".strip(), COMMAND_S)
        answer = self._sized(session, answer, f"viz-{view}")
        if page and answer["ok"]:
            saved = session.command(f"save {session.file('page.html')}", COMMAND_S)
            if not saved["ok"]:
                raise SessionError(" ".join(saved.get("output") or [saved["outcome"]]))
            answer["page"] = saved["data"]["path"]
        return {"session_id": session_id, "view": view, **answer}

    def state(self, session_id: str, wait: float = 0.0) -> dict[str, Any]:
        """Where a session stands, once it pauses or after ``wait`` seconds."""
        session = self._get(session_id)
        session._wait(lambda: session.waits, wait)
        return session.report()

    def overview(self) -> list[dict[str, Any]]:
        """All sessions, in short."""
        now = time.monotonic()
        return [
            {
                "session_id": s.name,
                "model": s.what,
                "state": s.state,
                "age_s": round(now - s.begun, 1),
                "nodes": s.pause.get("nodes"),
            }
            for s in list(self._all.values())
        ]

    def close(self, session_id: str) -> dict[str, Any]:
        """End a session. The answer has the result of the solve if it had come to one."""
        session = self._get(session_id)
        session.close()
        del self._all[session_id]
        return {**session.report(), "closed": True}


# ── the child ───────────────────────────────────────────────────────────────


def _child() -> int:
    """Read what to solve from the first line of standard input, and debug it there."""
    from discopt.debug import make_session, replay
    from discopt.debug.jsonproto import JsonFrontend, _json_safe, _Stdin
    from discopt.mcp_server import DEFAULT_MAX_VARS, _load_model, _truncate_x

    # The protocol gets descriptors of its own. What a model script or a solver prints goes to
    # standard error, and a script that reads finds nothing.
    say, hear = os.dup(1), os.dup(0)
    sys.stdout.flush()
    os.dup2(2, 1)
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    stdin = _Stdin(hear)
    out = os.fdopen(say, "w", encoding="utf-8")

    def write(event: dict[str, Any]) -> None:
        out.write(json.dumps(_json_safe(event), default=str, allow_nan=False) + "\n")
        out.flush()

    def read() -> str:
        # Without a server nobody waits for the rest.
        return stdin.read() or "quit"

    gone = False

    def waiting() -> Optional[str]:
        nonlocal gone
        line = stdin.waiting()
        if line is None and stdin.ended and not gone:
            gone = True
            return "pause"  # to read the next command, which is to quit
        return line

    spec = json.loads(stdin.read() or "{}")
    frontend = JsonFrontend(
        read_fn=read, write_fn=write, waiting_fn=waiting if stdin.overhears else None
    )
    session = make_session(
        "json", frontend=frontend, allow_steer=spec["allow_steer"], trace=spec.get("trace")
    )
    session.inline = True
    done: dict[str, Any]
    try:
        if spec.get("replay") is not None:
            replay(spec["replay"], session)
            done = {"ok": True, "replay": spec["replay"]}
        else:
            from discopt.result_io import options_to_payload, serialize_result

            result = _load_model(spec).solve(debug=session, **spec["options"])
            payload = options_to_payload(spec["options"])
            done = {"ok": True, **serialize_result(result, options=payload)}
            steered = (result.solver_stats or {}).get("debug/steered")
            if steered:
                done.update(steered=steered, warning=STEERING)
            _truncate_x(done, DEFAULT_MAX_VARS)
    except Exception as exc:  # said to the client, not swallowed
        import traceback

        traceback.print_exc()
        done = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.flush()
    write({"event": "finished", "result": done})
    return 0


def seconds(value: float) -> float:
    """``value`` as a number of seconds to wait."""
    v = float(value)
    if not (math.isfinite(v) and v >= 0.0):
        raise SessionError(f"{value!r} is not a number of seconds")
    return v


if __name__ == "__main__":
    sys.exit(_child())
