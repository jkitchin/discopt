"""Interactive branch-and-bound debugger for discopt — a "pdb for B&B".

Pause a solve at well-defined node-lifecycle checkpoints, inspect the tree /
nodes / incumbent / relaxations, set breakpoints by iteration / condition /
event, and *safely* steer (inject an incumbent, hint a branch). It has **zero
effect on the solve when not attached**: every fire-site is a single ``None``
check, and the state context is built lazily only once a debugger is attached.

Typical use::

    result = m.solve(debug=True)          # drop into the REPL at the first pause
    result = m.solve(debug="on-error")    # enter only if the solve fails/limits

Programmatic / notebook use::

    from discopt import debug
    with debug.attach():
        result = m.solve()

    m.solve(debug=debug.record("run.jsonl", page="run.html"))   # pause nowhere, keep all
    debug.Trace("run.jsonl").diagnose()

A solve with a debugger is the solve without one: the same route, nodes, value and bound
(#2933). The Rust solver, which takes most models, brings its own command engine, with
``diagnose``, ``viz``, ``diff``, ``goto`` and more (``help`` lists them); the Python routes
have the smaller one of this package. A pause takes nothing from ``time_limit`` on the former.

Correctness note: debugger steering can never invalidate the solver's
certificate — see :mod:`discopt.debug.steer`. It changes the search, though: an agent over
JSON or MCP may not steer unless a person says ``allow_steer=True``, and the result says what
was done (``solver_stats["debug/steered"]``).

The active session is **thread-local**: attaching in one thread never affects
solves running in other threads, so concurrent solves can each carry their own
debugger (or none). Attach in the same thread that calls ``solve()``.

Only the **outermost** solve is instrumented: the solver runs nested
``solve_model`` calls internally (restricted sub-MINLP heuristics, warm-start
solves), and letting those fire into the user's session would interleave two
solves' checkpoints, collide breakpoint state, and make ``quit`` kill a
heuristic instead of the user's solve. See :func:`outermost_solve`.
"""

from __future__ import annotations

import contextlib
import functools
import os
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, ParamSpec, TypeVar

from .checkpoints import Checkpoint
from .context import DebugContext, NodeLineage
from .session import DebugQuit, DebugSession
from .steer import READ_ONLY, STEERING
from .trace import Trace

if TYPE_CHECKING:
    from .session import Frontend

__all__ = [
    "Checkpoint",
    "DebugContext",
    "DebugQuit",
    "DebugSession",
    "NodeLineage",
    "READ_ONLY",
    "STEERING",
    "Trace",
    "attach",
    "detach",
    "current",
    "is_attached",
    "instruments_this_solve",
    "fire",
    "fire_rust",
    "rust_hook",
    "make_session",
    "outermost_solve",
    "record",
    "replay",
    "session_of",
    "silenced",
]

# Thread-local active session. ``None`` => detached => fire() is a no-op.
# Thread-local (not module-global) so concurrent solves in different threads
# never share a frontend or stop each other.
_TLS = threading.local()


def _active() -> Optional[DebugSession]:
    return getattr(_TLS, "session", None)


def _suppressed() -> bool:
    """True inside a NESTED solve (depth > 1): checkpoints stay silent there."""
    return getattr(_TLS, "depth", 0) > 1


_P = ParamSpec("_P")
_R = TypeVar("_R")


def outermost_solve(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Decorator for ``solve_model``: instrument only the outermost solve.

    The solver calls ``solve_model`` recursively for heuristic sub-solves
    (restricted sub-MINLPs, warm starts). Without this guard those inner
    solves fire checkpoints into the user's session — interleaved pauses from
    a solve the user did not start, colliding iteration breakpoints, and a
    ``quit`` that kills a heuristic while the real solve keeps running.
    ``fire``/``fire_rust``/``rust_hook`` no-op whenever the depth exceeds 1.
    """

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        depth = getattr(_TLS, "depth", 0)
        _TLS.depth = depth + 1
        try:
            return fn(*args, **kwargs)
        finally:
            _TLS.depth = depth

    return wrapper


def attach(session: Optional[DebugSession] = None, **kwargs: Any) -> "_AttachGuard":
    """Attach a debugger session for the duration of a ``with`` block (or until
    :func:`detach`). With no argument, builds a default REPL session. The
    attachment is thread-local: only solves on this thread see the debugger.
    """
    if session is None:
        session = make_session(**kwargs)
    before = _active()
    _TLS.session = session
    return _AttachGuard(session, before)


def detach() -> None:
    """Remove this thread's active debugger; subsequent ``fire`` calls are no-ops."""
    _TLS.session = None


def current() -> Optional[DebugSession]:
    return _active()


def is_attached() -> bool:
    return _active() is not None


def session_of(debug: Any) -> Optional[DebugSession]:
    """The session of a solve that starts here with ``debug=debug``: its own, or else the
    attached one. ``None`` for a detached one, which takes no part, and inside another solve,
    whose heuristics are not the user's.

    Both ways of attaching have to look the same to ``Model.solve``: it picks the route by what
    the caller asks for, and an attached session was passed over without a word (#2933).
    """
    if debug is None or debug is False:
        session = None if getattr(_TLS, "depth", 0) > 0 else _active()
    else:
        session = make_session(debug)
    return None if session is None or session.detached else session


@contextlib.contextmanager
def silenced() -> Iterator[None]:
    """Run a block as a nested sub-solve: no checkpoint from inside reaches the session.

    For work a solve does *before* :func:`outermost_solve` has raised the depth,
    such as the #2469 heuristics-first phase in ``Model.solve``: its sub-NLPs would
    otherwise fire ``iter_start``/``terminated`` into the user's session as if they
    were the solve.
    """
    depth = getattr(_TLS, "depth", 0)
    _TLS.depth = max(depth, 1) + 1
    try:
        yield
    finally:
        _TLS.depth = depth


@contextlib.contextmanager
def kept_attached() -> Iterator[None]:
    """Run a block, and attach again what was attached before it."""
    before = _active()
    try:
        yield
    finally:
        _TLS.session = before


def stand_back(session: DebugSession, ended: str) -> None:
    """Let the rest of this solve go on as one without a debugger, after ``session`` saw a
    search that came to the end ``ended`` and left the model to another route.

    Some of the other routes give way to a debugger that is attached. The solve would then not
    be the one without it (#2933). The caller has to bring the session back:
    :func:`kept_attached`.
    """
    session.stood_back = ended
    detach()


def instruments_this_solve() -> bool:
    """True when a debugger is attached AND this is the outermost solve, i.e. when
    checkpoints fired from here would reach the session.

    A route that fires no checkpoints (the native spatial kernel, #2042) must decline
    such a solve, or the debugger is silently bypassed. A nested heuristic sub-solve
    fires nothing either way (:func:`outermost_solve`), so it keeps its route.
    """
    return _active() is not None and not _suppressed()


def make_session(
    kind: Any = True,
    *,
    frontend: "Optional[Frontend]" = None,
    script: Any = None,
    allow_steer: Optional[bool] = None,
    trace: "Optional[str | os.PathLike[str]]" = None,
    page: "Optional[str | os.PathLike[str]]" = None,
) -> DebugSession:
    """Build a :class:`DebugSession` from a ``debug=`` argument.

    ``kind`` may be ``True`` / ``"repl"`` (human REPL), ``"json"`` (agent
    protocol on stdin/stdout), ``"on-error"``, or a ready-made
    :class:`DebugSession` (returned as-is). Anything else raises ``ValueError``
    — a typo like ``debug="jsn"`` must not silently fall back to the REPL.

    ``allow_steer`` lets ``inject`` and ``hint`` change the search. By default a person at the
    prompt may, and a program over ``"json"`` may not: that is for a person to allow, since
    steering changes the search, which can take longer or end without a proof (#2933).
    ``trace`` and ``page`` are files for what happens in the solve, as in :func:`record`.
    """
    if isinstance(kind, DebugSession):
        return kind
    if kind is not True and kind not in ("repl", "json", "on-error"):
        raise ValueError(
            f"debug: unknown mode {kind!r} (expected True, 'repl', 'json', "
            "'on-error', or a DebugSession)"
        )
    enter_on_error = kind == "on-error"
    if allow_steer is None:
        allow_steer = kind != "json"
    if frontend is None:
        if kind == "json":
            from .jsonproto import JsonFrontend

            frontend = JsonFrontend()
        else:
            from .repl import ReplFrontend

            frontend = ReplFrontend(script=script)
    return DebugSession(
        frontend, enter_on_error=enter_on_error, allow_steer=allow_steer, trace=trace, page=page
    )


def record(
    trace: "Optional[str | os.PathLike[str]]" = None,
    page: "Optional[str | os.PathLike[str]]" = None,
) -> DebugSession:
    """A session that never pauses and writes down the solve: ``m.solve(debug=record(...))``.

    ``trace`` gets one JSON object per line, a line per node, for :class:`Trace`,
    :func:`replay` or ``discopt-solver --replay``. ``page`` gets an HTML page that needs nothing
    else. Only the Rust solver writes them; ``Model.solve`` warns if another route solved the
    model.
    """
    if trace is None and page is None:
        raise ValueError("record: name a file for the trace, the page or both")
    return DebugSession(
        None,
        allow_steer=False,
        trace=trace,
        page=page,
    )


def replay(path: Any, debug: Any = True) -> None:
    """Look at the solve whose trace is in the file ``path``: the prompt of ``debug=True``, or
    the JSON protocol of ``debug="json"``, with every command that does not need the solver."""
    from ._crate import replay as _replay

    _replay(os.fspath(path), make_session(debug))


def fire(
    checkpoint: Checkpoint,
    *,
    tree: Any = None,
    model: Any = None,
    iteration: int = 0,
    elapsed: float = 0.0,
    batch_lb: Any = None,
    batch_ub: Any = None,
    batch_ids: Any = None,
    result_lbs: Any = None,
    result_sols: Any = None,
    result_feas: Any = None,
    event: Optional[str] = None,
    error: Any = None,
    validator: Any = None,
) -> bool:
    """Fire a checkpoint. **Hot path** — returns immediately when detached.

    Arguments are passed as already-existing loop locals, so a detached solve
    incurs only the attribute read and one ``is None`` test.

    Returns
    -------
    bool
        ``True`` if the user requested the solve stop (``quit``); the loop
        should ``break`` promptly. Always ``False`` when detached.
    """
    session = _active()
    if session is None:
        return False
    if _suppressed():  # nested heuristic sub-solve: stay silent
        return False
    ctx = DebugContext.build(
        checkpoint,
        tree=tree,
        model=model,
        iteration=iteration,
        elapsed=elapsed,
        batch_lb=batch_lb,
        batch_ub=batch_ub,
        batch_ids=batch_ids,
        result_lbs=result_lbs,
        result_sols=result_sols,
        result_feas=result_feas,
        event=event,
        validator=validator,
    )
    if error is not None:
        ctx.extra["error"] = error
    return session.on_checkpoint(ctx)


def fire_rust(state: dict) -> bool:
    """Checkpoint entry for the pure-Rust MILP hook (see ``lp_bindings.rs``).

    Called across the PyO3 boundary with an aggregate state dict. Returns
    ``True`` to stop the search (``quit``). A no-op / detached debugger returns
    ``False`` — matching the Rust guard that only installs a hook when attached.
    """
    session = _active()
    if session is None or _suppressed():
        return False
    return session.on_checkpoint(DebugContext.from_rust(state))


def rust_hook() -> "Optional[Callable[[dict], bool]]":
    """Return the callable to pass as ``solve_milp_py(debug_hook=…)``, or None.

    A debugger must be attached *now* for a hook to be installed, so the Rust
    search stays bound-neutral whenever no debugger is present. Nested
    heuristic sub-solves get no hook either (outermost-solve rule).
    """
    if _active() is None or _suppressed():
        return None
    return fire_rust


class _AttachGuard:
    """Context manager returned by :func:`attach`; on exit, brings back what was attached
    before, usually nothing."""

    def __init__(self, session: DebugSession, before: Optional[DebugSession] = None) -> None:
        self.session = session
        self._before = before

    def __enter__(self) -> DebugSession:
        return self.session

    def __exit__(self, *exc: Any) -> None:
        _TLS.session = self._before
