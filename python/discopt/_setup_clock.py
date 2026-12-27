"""The clock of the work ``Model.solve`` does before any solver runs (#2921).

A solve walks the whole model many times before its search: function domains, exact
like-term collection, classification, the presolve route, the evaluator build, the
first point searches. Each walk is linear in the model, and none knew the time limit.
On ``acopf_caseactivsg70k_qcqp`` (900,000 columns, 1,016,000 rows) they ran 218 s of a
30 s limit, and then no engine started.

``Model.solve`` publishes its deadline here (:func:`setup_clock`). The walks call
:func:`poll` as they go, and the steps between them :func:`checkpoint`. Past the
deadline either raises :class:`SetupExpired`, which ``Model.solve`` turns into a
``time_limit`` result with no point and no bound. That is all such a solve could report
anyway, so stopping loses nothing. Once a point *is* known, stopping would lose it: the
solve then calls :func:`disarm`, and what follows runs as it did.

Two rules keep this from changing any other solve:

* A model too small for its set-up to matter is never stopped (:data:`FREE_WORK`).
  ``solve(time_limit=0.05)`` on a small model still tries the trivial points.
* A poll sits only where raising is harmless: in a walk that has written nothing yet, or
  whose cache entry is stored after the loop.

Outside a published clock both functions return at once.

``deterministic=True`` does not turn the clock off. The deadline is the caller's
``time_limit`` itself (role 1, #912), not a share of it that decides how much work a step
does, and in that mode too the limit binds (#1371). A solve whose limit does not run out in
the set-up is the same with and without the clock.
"""

from __future__ import annotations

import contextlib
import contextvars
import time
from typing import Any, Iterator, Mapping, Optional

#: Work units (expression nodes, rows and entries of constant arrays visited) before the
#: clock is read at all. The whole set-up takes 60 to 70 us a node
#: (``acopf_caseactivsg25k_qcqp``: 58 s for 871,000), so a model below this finishes it in
#: well under a second.
FREE_WORK = 10_000


class SetupExpired(BaseException):
    """The time limit ran out before any solver ran.

    Not an :class:`Exception`: the set-up has many ``except Exception`` handlers that turn
    a failed optional step into "go on without it", and going on is what must not happen.
    ``Model.solve`` catches it; no caller of the public API sees it.
    """

    def __init__(self, phase: str, held: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(phase)
        self.phase = phase
        self.held = dict(held or {})


class _Clock:
    __slots__ = ("deadline", "held", "phase", "work")

    def __init__(self, deadline: Optional[float]) -> None:
        self.deadline = deadline
        self.held: Optional[Mapping[str, Any]] = None
        self.phase = "the set-up"
        self.work = 0


_CLOCK: contextvars.ContextVar[Optional[_Clock]] = contextvars.ContextVar(
    "discopt_setup_clock", default=None
)


@contextlib.contextmanager
def setup_clock(deadline: Optional[float]) -> Iterator[None]:
    """Publish ``deadline`` (a ``time.perf_counter()`` instant) for the polls inside.

    ``None`` publishes no deadline, which also hides the clock of an enclosing solve.
    """
    token = _CLOCK.set(None if deadline is None else _Clock(deadline))
    try:
        yield
    finally:
        _CLOCK.reset(token)


def poll(work: int = 1) -> None:
    """Count ``work`` units and raise :class:`SetupExpired` if the deadline has passed."""
    clock = _CLOCK.get()
    if clock is None or clock.deadline is None:
        return
    clock.work += work
    if clock.work > FREE_WORK and time.perf_counter() >= clock.deadline:
        raise SetupExpired(clock.phase, clock.held)


def remaining() -> Optional[float]:
    """The seconds to the published deadline, or ``None`` without one."""
    clock = _CLOCK.get()
    if clock is None or clock.deadline is None:
        return None
    return clock.deadline - time.perf_counter()


def expire(phase: str) -> None:
    """End the solve now: ``phase`` cannot be interrupted, and would end past the deadline."""
    clock = _CLOCK.get()
    raise SetupExpired(phase, None if clock is None else clock.held)


def checkpoint(phase: str) -> None:
    """Name the step about to run, and :func:`poll`."""
    clock = _CLOCK.get()
    if clock is not None:
        clock.phase = phase
        poll(0)


def disarm() -> None:
    """Stop the clock for the rest of the solve: a point is known, or a caller waits."""
    clock = _CLOCK.get()
    if clock is not None:
        clock.deadline = None


def hold(fields: Mapping[str, Any]) -> None:
    """Report these fields of ``SolveResult`` too if the deadline passes: a search ran and
    found neither a point nor a bound, so what is left can still be cut short."""
    clock = _CLOCK.get()
    if clock is not None:
        clock.held = fields


@contextlib.contextmanager
def until(phase: str) -> Iterator[None]:
    """Run a point search under the clock: past the deadline it ends with no point.

    A search can hold a point when a walk inside it expires, so an expiry here ends the
    search and not the solve; the next :func:`checkpoint` ends the solve if it found none.
    """
    checkpoint(phase)
    with contextlib.suppress(SetupExpired):
        yield
