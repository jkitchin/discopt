"""Frontend-agnostic command engine for the interactive debugger.

Pounce's design is "one command engine, two frontends". The engine owns all
breakpoint state and command semantics; the REPL and the JSON protocol are thin
adapters that feed it command strings and render its results. This keeps human
and agent debugging behaviourally identical.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

from .checkpoints import EVENTS, Checkpoint, resolve_checkpoint

if TYPE_CHECKING:
    from .context import DebugContext
    from .session import DebugSession


class Control(Enum):
    """What a command tells the debugger to do after it runs."""

    NONE = auto()  # stay at the prompt (inspection command)
    STEP = auto()  # resume until next ITER_START
    STEPI = auto()  # resume until next checkpoint of any kind
    CONTINUE = auto()  # resume until next breakpoint / termination
    QUIT = auto()  # abort the solve


@dataclass
class CommandResult:
    """Outcome of one command: rendered text plus a control decision."""

    output: list[str] = field(default_factory=list)
    control: Control = Control.NONE
    data: Optional[dict] = None  # structured payload for the JSON frontend
    ok: bool = True  # False when the command failed (unknown / raised / unavailable)

    def line(self, text: str) -> "CommandResult":
        self.output.append(text)
        return self


_COND_RE = re.compile(r"^\s*([a-z_]+)\s*(<=|>=|==|<|>)\s*([-+0-9.eE]+)\s*$")


@dataclass
class _Condition:
    raw: str
    clauses: list[tuple[str, str, float]]  # AND-joined (metric, op, value)

    def eval(self, metrics: dict[str, float]) -> bool:
        for metric, op, val in self.clauses:
            m = metrics.get(metric)
            if m is None:
                return False
            if not _apply(m, op, val):
                return False
        return True


def _apply(lhs: float, op: str, rhs: float) -> bool:
    if op == "<":
        return lhs < rhs
    if op == "<=":
        return lhs <= rhs
    if op == ">":
        return lhs > rhs
    if op == ">=":
        return lhs >= rhs
    # float-tolerant equality (pounce semantics)
    return abs(lhs - rhs) <= 1e-9 * max(1.0, abs(rhs))


def _parse_condition(expr: str) -> _Condition:
    """Parse a ``&&``-joined conjunction of ``metric OP value`` atoms.

    ``||`` and grouping are not supported in v1 (register multiple conditions,
    as pounce recommends). Parentheses are stripped.
    """
    cleaned = expr.replace("(", " ").replace(")", " ")
    if "||" in cleaned:
        raise ValueError("'||' not supported; register separate 'break if' conditions")
    clauses: list[tuple[str, str, float]] = []
    for atom in cleaned.split("&&"):
        m = _COND_RE.match(atom)
        if not m:
            raise ValueError(f"cannot parse condition atom: {atom.strip()!r}")
        clauses.append((m.group(1), m.group(2), float(m.group(3))))
    return _Condition(raw=expr.strip(), clauses=clauses)


class DebugCommandEngine:
    """Holds breakpoint state and interprets debugger commands."""

    def __init__(self) -> None:
        self.iter_breaks: set[int] = set()
        self.temp_breaks: set[int] = set()
        self.conditions: list[_Condition] = []
        self.events: set[str] = set()
        self.watches: list[str] = []

    # ── breakpoint predicate (consulted by the session at each checkpoint) ──

    def hit_reason(self, ctx: "DebugContext") -> Optional[str]:
        """Return a human reason if a breakpoint fires at ``ctx``, else None.

        Iteration / conditional breakpoints are evaluated at ITER_START only;
        event breakpoints fire wherever the event surfaces.
        """
        if ctx.event and ctx.event in self.events:
            return f"event: {ctx.event}"
        if ctx.checkpoint is Checkpoint.ITER_START:
            it = ctx.iteration
            if it in self.iter_breaks or it in self.temp_breaks:
                self.temp_breaks.discard(it)
                return f"iteration {it}"
            metrics = ctx.metrics()
            for cond in self.conditions:
                if cond.eval(metrics):
                    return f"condition: {cond.raw}"
        return None

    # ── command dispatch ──

    def execute(self, raw: str, ctx: "DebugContext", session: "DebugSession") -> CommandResult:
        raw = raw.strip()
        if not raw:
            return CommandResult()
        parts = raw.split()
        cmd, args = parts[0].lower(), parts[1:]

        handler = _DISPATCH.get(cmd)
        try:
            # The Rust solver's own engine knows more words (#2933). A breakpoint that has to
            # stop the solve is this session's, so those stay here.
            command = None if ctx is None else ctx.command
            if command is not None and _is_for_rust(cmd, args):
                return command(raw)
        except Exception as exc:
            return CommandResult([f"error: {exc}"], ok=False)
        if handler is None:
            return CommandResult([f"unknown command: {cmd[:60]!r} (try 'help')"], ok=False)
        try:
            return handler(self, args, ctx, session)
        except Exception as exc:  # keep the prompt alive on user error
            return CommandResult([f"error: {exc}"], ok=False)


#: What this engine prints itself. ``node`` and ``relax`` take the place in the batch here.
_PRINTS = frozenset("incumbent inc bound lb gap stats nodes node created relax".split())


def _is_for_rust(cmd: str, args: list[str]) -> bool:
    """Whether a solve of the Rust solver answers this command, not this engine."""
    if cmd in ("print", "p"):
        return bool(args) and args[0].lower() not in _PRINTS
    if cmd == "inject":
        return any("=" in a for a in args)
    if cmd == "hint":
        return len(args) == 1
    return cmd not in _DISPATCH


# ── individual command handlers ────────────────────────────────────────────
# Each takes (engine, args, ctx, session) and returns a CommandResult.


def _fmt(x) -> str:
    if x is None:
        return "none"
    if isinstance(x, float) and not np.isfinite(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def _place(args: list[str], k: int, n: int, usage: str) -> int:
    """Argument ``k`` as a place in a batch of ``n``."""
    if len(args) <= k:
        raise ValueError(f"usage: {usage}")
    i = _whole(args[k], usage)
    if not 0 <= i < n:
        raise ValueError(f"node index {i} out of range (batch has {n})")
    return i


def _whole(word: str, usage: str) -> int:
    try:
        return int(word)
    except ValueError:  # its own words speak of Python's int()
        raise ValueError(f"{word[:40]!r} is not a whole number; usage: {usage}") from None


# Rows printed by ``print nodes`` / ``print created``; ``data`` always has them all.
_MAX_LISTED = 20


def _var_names(ctx: DebugContext) -> Optional[list[str]]:
    """Variable names for branch text, when the context's model indexes the tree.

    The pure-Rust MILP hook carries no model (its columns are the standard-form
    LP's), so its branches print as ``x[j]``. A model whose size disagrees with
    the reported box width is not trusted either (#2049).
    """
    from .context import flat_variable_names

    if ctx.column_names is not None:
        return ctx.column_names
    if ctx.names is not None:
        return ctx.names
    if ctx.model is None:
        return None
    n = None
    if ctx.batch_lb is not None and len(ctx.batch_lb) > 0:
        n = len(ctx.batch_lb[0])
    return flat_variable_names(ctx.model, n)


def _lineage_text(lin, k: int, names, *, status: bool) -> str:
    text = (
        f"parent={int(lin.parent[k])} depth={int(lin.depth[k])} branch={lin.branch_text(k, names)}"
    )
    return text + f" status={lin.status[k]}" if status else text


#: Said on a solve of the Rust solver, which answers these itself.
_MORE = (
    "more:   diagnose | viz VIEW | diff | print var|term|terms|equation|objective|box|time ...",
    "        inject NAME=VALUE ... | hint NAME | save FILE | ask QUESTION --prompt-only",
)


def _cmd_help(engine, args, ctx, session):
    return CommandResult(
        [
            "flow:   step(s/n) stepi(si) continue(c) run N|+N stop-at <cp> detach quit(q)",
            "breaks: break N | tbreak N | break if <m op v [&& ...]> | break on <event>",
            "        break (list) | break del N | break clear [cond|events]",
            "watch:  watch <target> | watch | watch clear",
            "look:   info(i) | print(p) incumbent|bound|gap|stats|nodes|node <i>|relax <i>",
            "        print created   (children this batch made, at after_process)",
            "steer:  inject <i>   (validate relax sol of batch node i; adopt if feasible)",
            "        hint <node_id> <var>",
            *(_MORE if ctx.command is not None else ()),
            f"metrics: {', '.join(sorted(ctx.metrics()))}",
            f"checkpoints: {', '.join(c.value for c in Checkpoint)}",
        ]
    )


def _cmd_step(engine, args, ctx, session):
    return CommandResult(control=Control.STEP)


def _cmd_stepi(engine, args, ctx, session):
    return CommandResult(control=Control.STEPI)


def _cmd_continue(engine, args, ctx, session):
    return CommandResult(control=Control.CONTINUE)


def _cmd_quit(engine, args, ctx, session):
    return CommandResult(["quitting solve"], control=Control.QUIT)


def _cmd_detach(engine, args, ctx, session):
    session.detach()
    return CommandResult(["detached; solve runs to completion"], control=Control.CONTINUE)


def _cmd_run(engine, args, ctx, session):
    if not args:
        return CommandResult(["usage: run N | +N"], ok=False)
    n = _whole(args[0], "run N | +N") + (ctx.iteration if args[0].startswith("+") else 0)
    if 0 < ctx.iteration >= n and ctx.checkpoint is not Checkpoint.TERMINATED:
        said = f"iteration {ctx.iteration} is reached already; 'run +100' does 100 more"
        return CommandResult([said], ok=False)
    # One-shot (temp) break: `run N` means "pause once at iteration N", not
    # "leave a breakpoint at N behind".
    engine.temp_breaks.add(n)
    return CommandResult([f"running to iteration {n}"], control=Control.CONTINUE)


def _cmd_stop_at(engine, args, ctx, session):
    if not args:
        names = ", ".join(c.value for c in sorted(session.stop_checkpoints, key=lambda c: c.value))
        return CommandResult([f"stopping at: {names or '(none)'}"])
    if args[0] == "clear":
        session.stop_checkpoints = set()
        return CommandResult(["stop-at cleared"])
    cp = resolve_checkpoint(args[0])
    session.stop_checkpoints.add(cp)
    return CommandResult([f"will stop at {cp.value}"])


def _cmd_break(engine, args, ctx, session):
    if not args:  # list
        out = [f"iter breaks: {sorted(engine.iter_breaks) or '(none)'}"]
        out += [f"temp breaks: {sorted(engine.temp_breaks) or '(none)'}"]
        out += [f"conditions:  {[c.raw for c in engine.conditions] or '(none)'}"]
        out += [f"events:      {sorted(engine.events) or '(none)'}"]
        return CommandResult(out)
    head = args[0]
    if head == "if":
        cond = _parse_condition(" ".join(args[1:]))
        engine.conditions.append(cond)
        return CommandResult([f"break if {cond.raw}"])
    if head == "on":
        if not args[1:] or args[1] not in EVENTS:
            return CommandResult([f"events: {', '.join(sorted(EVENTS))}"], ok=False)
        engine.events.add(args[1])
        return CommandResult([f"break on {args[1]}"])
    if head == "del":
        if not args[1:]:
            return CommandResult(["usage: break del N"], ok=False)
        n = _whole(args[1], "break del N")
        engine.iter_breaks.discard(n)
        engine.temp_breaks.discard(n)
        return CommandResult([f"removed break {n}"])
    if head == "clear":
        what = args[1] if len(args) > 1 else "all"
        if what in ("cond", "conditions"):
            engine.conditions.clear()
        elif what == "events":
            engine.events.clear()
        else:
            engine.iter_breaks.clear()
            engine.temp_breaks.clear()
            engine.conditions.clear()
            engine.events.clear()
        return CommandResult([f"cleared {what} breakpoints"])
    n = _whole(head, "break N | if CONDITION | on EVENT | del N | clear")
    engine.iter_breaks.add(n)
    return CommandResult([f"break at iteration {n}"])


def _cmd_tbreak(engine, args, ctx, session):
    if not args:
        return CommandResult(["usage: tbreak N"], ok=False)
    n = _whole(args[0], "tbreak N")
    engine.temp_breaks.add(n)
    return CommandResult([f"one-shot break at iteration {n}"])


def _cmd_info(engine, args, ctx, session):
    m = ctx.metrics()
    return CommandResult(
        [
            f"[{ctx.checkpoint.value}] iter={ctx.iteration} "
            f"nodes={ctx.node_count} open={ctx.open_nodes} "
            f"incumbent={_fmt(ctx.incumbent_obj)} bound={_fmt(ctx.best_bound)} "
            f"gap={_fmt(ctx.gap)} t={m['elapsed']:.2f}s"
        ],
        data={"metrics": m, "checkpoint": ctx.checkpoint.value},
    )


def _cmd_print(engine, args, ctx, session):
    if not args:
        return CommandResult(["usage: print <target>"], ok=False)
    target = args[0].lower()
    if target in ("incumbent", "inc"):
        return CommandResult(
            [f"incumbent = {_fmt(ctx.incumbent_obj)}"],
            data={"incumbent": ctx.incumbent_obj},
        )
    if target in ("bound", "lb"):
        return CommandResult([f"bound = {_fmt(ctx.best_bound)}"], data={"bound": ctx.best_bound})
    if target == "gap":
        return CommandResult([f"gap = {_fmt(ctx.gap)}"], data={"gap": ctx.gap})
    if target == "stats":
        return _cmd_info(engine, args, ctx, session)
    if target == "nodes":
        if ctx.batch_ids is None:
            return CommandResult(["no batch live at this checkpoint"])
        lin = ctx.batch_lineage
        names = _var_names(ctx)
        lines = [f"{ctx.n_batch} node(s) in batch:"]
        for i in range(min(ctx.n_batch, _MAX_LISTED)):
            line = f"  [{i}] id={int(ctx.batch_ids[i])}"
            if lin is not None:
                line += f" {_lineage_text(lin, i, names, status=True)}"
            lines.append(line)
        if ctx.n_batch > _MAX_LISTED:
            lines.append(f"  ... {ctx.n_batch - _MAX_LISTED} more")
        data: dict = {"node_ids": [int(x) for x in ctx.batch_ids]}
        if lin is not None:
            data["nodes"] = [lin.row(i, names) for i in range(len(lin))]
        return CommandResult(lines, data=data)
    if target == "node":
        if ctx.batch_ids is None:
            return CommandResult(["no batch live at this checkpoint"])
        i = _place(args, 1, ctx.n_batch, "print node I, its place in the batch")
        lin = ctx.batch_lineage
        names = _var_names(ctx)
        lines = [f"node[{i}] id={int(ctx.batch_ids[i])}"]
        data = {"id": int(ctx.batch_ids[i])}
        if lin is not None:
            lines.append(f"  {_lineage_text(lin, i, names, status=True)}")
            data.update(lin.row(i, names))
        if ctx.batch_lb is not None and ctx.batch_ub is not None:
            lb = np.asarray(ctx.batch_lb[i])
            ub = np.asarray(ctx.batch_ub[i])
            lines += [
                "  box:",
                f"  lb = {np.array2string(lb, precision=4, threshold=20)}",
                f"  ub = {np.array2string(ub, precision=4, threshold=20)}",
            ]
            data.update(lb=lb.tolist(), ub=ub.tolist())
        return CommandResult(lines, data=data)
    if target == "created":
        lin = ctx.created
        if lin is None:
            return CommandResult(["no children created at this checkpoint"])
        names = _var_names(ctx)
        lines = [f"{len(lin)} child(ren) created by this batch:"]
        for k in range(min(len(lin), _MAX_LISTED)):
            lines.append(f"  id={int(lin.ids[k])} {_lineage_text(lin, k, names, status=True)}")
        if len(lin) > _MAX_LISTED:
            lines.append(f"  ... {len(lin) - _MAX_LISTED} more")
        return CommandResult(lines, data={"created": [lin.row(k, names) for k in range(len(lin))]})
    if target == "relax":
        if ctx.result_sols is None:
            return CommandResult(["no relaxation results live at this checkpoint"])
        i = _place(args, 1, len(ctx.result_sols), "print relax I, its place in the batch")
        sol = np.asarray(ctx.result_sols[i])
        return CommandResult(
            [
                f"relax[{i}] bound={_fmt(float(ctx.result_lbs[i]))} "
                f"feasible={bool(ctx.result_feas[i]) if ctx.result_feas is not None else '?'}",
                f"  x = {np.array2string(sol, precision=4, threshold=20)}",
            ],
            data={"bound": float(ctx.result_lbs[i]), "x": sol.tolist()},
        )
    return CommandResult([f"unknown print target: {target[:60]!r}"], ok=False)


def _cmd_watch(engine, args, ctx, session):
    if not args:
        return CommandResult([f"watches: {engine.watches or '(none)'}"])
    if args[0] == "clear":
        engine.watches.clear()
        return CommandResult(["watches cleared"])
    engine.watches.append(" ".join(args))
    return CommandResult([f"watching: {' '.join(args)}"])


def _steered(session, command: str, ctx, result: CommandResult) -> CommandResult:
    """Write down that ``command`` changed the search, and say once what that may bring."""
    from .steer import STEERING

    if ctx.command is None:  # the Rust solver keeps its own list, and warns itself
        session.steered.append(command)
        if len(session.steered) == 1:
            result.line(STEERING)
            result.data = {**(result.data or {}), "warning": STEERING}
    return result


def _cmd_inject(engine, args, ctx, session):
    if not session.allow_steer:
        return CommandResult([_read_only()], ok=False)
    if ctx.steer is None or ctx.result_sols is None:
        return CommandResult(["inject unavailable at this checkpoint"], ok=False)
    if not ctx.steer.can_inject:
        return CommandResult(
            [
                "inject unavailable: this solve path wires no candidate validator, "
                "so a point's true feasibility/objective cannot be verified "
                "(refusing — certificate safety)"
            ],
            ok=False,
        )
    i = _place(args, 0, len(ctx.result_sols), "inject I, a place in the batch")
    sol = np.asarray(ctx.result_sols[i], dtype=np.float64)
    # The candidate is validated against the ORIGINAL problem (integrality,
    # constraints, true objective) — never trusted with its relaxation bound.
    adopted, obj, reason = ctx.steer.inject(sol)
    if obj is None:
        return CommandResult([f"inject node[{i}]: {reason}"])
    result = CommandResult([f"inject node[{i}] obj={_fmt(obj)}: {reason}"])
    if not adopted:  # then the search is the one it was
        return result
    return _steered(session, f"inject {i}", ctx, result)


def _read_only() -> str:
    from .steer import READ_ONLY

    return READ_ONLY


def _cmd_hint(engine, args, ctx, session):
    if not session.allow_steer:
        return CommandResult([_read_only()], ok=False)
    if ctx.steer is None:
        return CommandResult(["hint unavailable at this checkpoint"], ok=False)
    if len(args) != 2:
        return CommandResult(["usage: hint NODE_ID VARIABLE_INDEX"], ok=False)
    node_id, var = (_whole(a, "hint NODE_ID VARIABLE_INDEX") for a in args)
    ctx.steer.hint([node_id], [var])
    result = CommandResult([f"branch hint: node {node_id} -> var {var}"])
    return _steered(session, f"hint {node_id} {var}", ctx, result)


_DISPATCH: dict[str, Callable[..., CommandResult]] = {
    "help": _cmd_help,
    "h": _cmd_help,
    "?": _cmd_help,
    "step": _cmd_step,
    "s": _cmd_step,
    "n": _cmd_step,
    "stepi": _cmd_stepi,
    "si": _cmd_stepi,
    "continue": _cmd_continue,
    "c": _cmd_continue,
    "quit": _cmd_quit,
    "q": _cmd_quit,
    "exit": _cmd_quit,
    "detach": _cmd_detach,
    "run": _cmd_run,
    "r": _cmd_run,
    "stop-at": _cmd_stop_at,
    "break": _cmd_break,
    "b": _cmd_break,
    "tbreak": _cmd_tbreak,
    "tb": _cmd_tbreak,
    "info": _cmd_info,
    "i": _cmd_info,
    "print": _cmd_print,
    "p": _cmd_print,
    "watch": _cmd_watch,
    "inject": _cmd_inject,
    "hint": _cmd_hint,
}
