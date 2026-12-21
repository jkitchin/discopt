"""FFI-boundary time accounting for the solve-layer profile (issue #74).

Why this module exists
======================

``SolveResult`` reports where a solve's wall clock went. The pre-#921 model had
three fields — ``rust_time`` / ``jax_time`` / ``python_time`` — accumulated by
*phase* timers wrapped around large regions of :mod:`discopt.solver`, with
``python_time`` derived as ``wall - rust - jax``. That model was wrong in two
independent ways, both measured:

1. **The phases were mixed.** One accumulator spanned ~745 lines of
   ``solver.py`` and enclosed the Rust simplex and the numpy relaxation build,
   charging all of it to JAX. Nine corpus instances reported 0.14-1.09 s of
   ``jax_time`` on solves where ``jax`` never entered ``sys.modules`` at all
   (``st_testgr3``: 1.09 s of a 1.13 s solve).

2. **The buckets were not disjoint.** ~96 % of JAX's cost on the solve path is
   *interpreted Python* (tracing, ``core.bind``, primitive dispatch), not native
   XLA — measured on heatexch_gen3 as 13.34 s Python vs 0.56 s XLA. Subtracting
   ``jax_time`` from the wall to obtain ``python_time`` therefore removed Python
   time twice, and POUNCE — 11.69 s of a 15 s tspn08 solve, i.e. 78 % — had no
   bucket at all and was silently absorbed.

The model here instead measures at **FFI boundaries**, never around phases:

* ``rust`` and ``python`` are disjoint and partition the wall clock —
  native code (the discopt core, POUNCE and HiGHS) versus interpreted Python.
  The ``rust`` name predates HiGHS becoming a default engine; it means native.
* ``jax``, ``pounce`` and ``highs`` are diagnostic **subsets**: ``jax <= python``
  because JAX time is Python time, ``pounce <= rust`` because POUNCE is Rust, and
  ``highs <= rust`` because HiGHS is native C++ (#2766).

Usage
=====

Take a snapshot before the work and diff after; nesting is handled naturally,
because an inner solve's boundary time genuinely elapsed during the outer one::

    before = timing.snapshot()
    ...
    delta = timing.since(before)      # {"rust": ..., "pounce": ..., "jax": ...}

and charge a boundary with::

    with timing.charge("pounce"):
        x, info = problem.solve(x0)

Charging records **self time**: a nested region's elapsed time is subtracted from
its parent, so a POUNCE solve that calls back into the Python evaluator reports
the two layers separately rather than billing the callbacks to POUNCE.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional, TypeVar

__all__ = [
    "charge",
    "interpreted",
    "as_interpreted",
    "snapshot",
    "since",
    "absorb",
    "BUCKETS",
]


_T = TypeVar("_T")

#: Attribute :func:`as_interpreted` sets on the wrappers it returns.
INTERPRETED_MARKER = "_discopt_interpreted"

#: Boundary buckets. ``rust`` and ``python`` partition the wall clock; ``pounce``
#: and ``highs`` are subsets of ``rust`` (native) and ``jax`` is a subset of
#: ``python``. Each bucket holds self time, so the native total is
#: ``rust + pounce + highs``.
BUCKETS = ("rust", "pounce", "jax", "highs")

_state = threading.local()


def _totals() -> dict[str, float]:
    totals = getattr(_state, "totals", None)
    if totals is None:
        totals = _state.totals = dict.fromkeys(BUCKETS, 0.0)
    return totals


def _stack() -> list["_Charge"]:
    """Active regions on this thread, innermost last."""
    stack = getattr(_state, "stack", None)
    if stack is None:
        stack = _state.stack = []
    return stack


class _Charge:
    """The context manager :func:`charge` returns.

    A ``__slots__`` class rather than a ``@contextlib.contextmanager``
    generator, and that is a measured choice, not a style one: this object is
    entered once per *derivative callback*, which is the highest-frequency
    Python construct on the solve path (1.95 M entries over the 66-instance
    corpus at 20 s each, #1180). The generator form costs **1.93 µs** per
    ``with``; this one costs **1.05 µs** (200 k reps, same process, same box) --
    against a POUNCE tape evaluation of 0.2-0.6 µs underneath it. The
    accounting below is identical to the generator's, line for line.
    """

    __slots__ = ("bucket", "started", "child")

    def __init__(self, bucket: "str | None") -> None:
        self.bucket = bucket
        self.child = 0.0
        self.started = 0.0

    def __enter__(self) -> None:
        self.child = 0.0
        self.started = time.perf_counter()
        _stack().append(self)

    def __exit__(self, exc_type, exc, tb) -> None:
        # In a ``__exit__``, so a boundary that raises is still charged -- an
        # exception costing 2 s of Rust must not vanish from the profile.
        stack = _stack()
        stack.pop()
        elapsed = time.perf_counter() - self.started
        if self.bucket is not None:  # ``interpreted()`` regions claim no bucket
            _totals()[self.bucket] += elapsed - self.child  # minus children's claim
        if stack:
            stack[-1].child += elapsed  # parent must not also count our wall


def charge(bucket: str) -> "_Charge":
    """Charge the enclosed block's **self time** to ``bucket``.

    Self time, not wall time: any nested ``charge`` region is subtracted from the
    enclosing one. This is essential rather than cosmetic here, because POUNCE
    calls *back into Python* for every derivative — ``problem.solve()`` wall time
    contains the evaluator callbacks. Charging that wall to ``pounce`` would
    re-create exactly the defect this module exists to fix: a bucket inflated by
    work belonging to another layer.

    So::

        with charge("pounce"):      # 10 s wall
            ...
            with charge("jax"):    # 3 s of callbacks
                ...

    records ``pounce = 7`` and ``jax = 3``, not ``pounce = 10``.

    Re-entrant per bucket: a nested region of the *same* bucket still measures
    self time correctly (its elapsed is subtracted from its parent, then added
    back to the same bucket), so POUNCE's LP path reached from inside an NLP
    solve is not double-counted.

    Each call returns a fresh :class:`_Charge`, so the returned object is safe to
    enter once. (The generator form it replaced had the same restriction: a
    ``@contextlib.contextmanager`` value cannot be re-entered either.)
    """
    if bucket not in BUCKETS:
        raise ValueError(f"unknown timing bucket {bucket!r}; expected one of {BUCKETS}")
    return _Charge(bucket)


def interpreted() -> "_Charge":
    """Mark the enclosed block as **interpreted Python** inside a native region.

    The mirror image of :func:`charge`, for the other direction of the same
    boundary: a native solve that calls *back into Python* (the lazy-constraint
    callback of ``solve_milp_lazy_csc_py``, for instance). Inside a
    ``charge("rust")`` region that callback's time would be Rust self time and the
    profile would bill interpreted Python to the native layer. Wrapping the
    callback here subtracts its elapsed time from the enclosing region and credits
    it to no bucket, so it lands in ``python_time`` -- the residual -- where it
    belongs. A ``charge`` nested inside it still records its own bucket.

    Same-thread only: the region stack is per thread, so this works because the
    native solves that take Python callbacks call them back on the thread that
    entered the enclosing ``charge("rust")``. A callback invoked from a native
    worker thread (rayon, say) would find an empty stack there, and the wrapper
    would then credit nothing and subtract nothing -- the callback's time would
    stay in the parent's Rust self time, exactly as it did before this existed.
    """
    return _Charge(None)


def as_interpreted(fn: Optional[Callable[..., _T]]) -> Optional[Callable[..., _T]]:
    """``fn`` wrapped to run under :func:`interpreted`; ``None`` passes through.

    For a Python callable handed to a native solve as a callback (a lazy
    separator, a primal hook), so its time is not billed to the native layer.
    The same thread restriction as :func:`interpreted` applies.
    """
    if fn is None:
        return None

    def _run(*args: Any, **kwargs: Any) -> _T:
        # ``_Charge(None)`` directly rather than ``interpreted()``: this runs once
        # per callback, the hottest boundary on some routes, so skip the extra call.
        with _Charge(None):
            return fn(*args, **kwargs)

    # Lets a test check that every callable handed to a native solve was wrapped
    # (test_2289_native_time_charged.py); nothing on the solve path reads it.
    setattr(_run, INTERPRETED_MARKER, True)
    return _run


def snapshot() -> dict[str, float]:
    """Current per-bucket totals for this thread."""
    return dict(_totals())


def since(before: dict[str, float]) -> dict[str, float]:
    """Elapsed per-bucket time since ``before`` (a prior :func:`snapshot`).

    Clamped at zero: a caller that snapshots on one thread and diffs on another
    would otherwise report a negative duration, which reads as a live counter
    rather than the instrumentation bug it is.
    """
    now = _totals()
    return {b: max(0.0, now[b] - before.get(b, 0.0)) for b in BUCKETS}


def absorb(delta: dict[str, float]) -> None:
    """Credit boundary time measured on **another thread** to this one.

    The totals are thread-local, so native time spent on a worker thread (the
    deep-recursion worker that runs a model with a very deep expression, #2750)
    is invisible to a :func:`snapshot`/:func:`since` pair on the caller: it was
    reported as ``python_time``. The worker measures its own :func:`since` and
    the caller passes it here after joining.

    Handled like a nested :func:`charge` region that just closed: each bucket
    gains its time, and the innermost active region on this thread (if any) is
    told that much of its wall belongs to a child, so it does not also claim it.
    """
    totals = _totals()
    claimed = 0.0
    for bucket in BUCKETS:
        t = float(delta.get(bucket, 0.0))
        if t > 0.0:
            totals[bucket] += t
            claimed += t
    stack = _stack()
    if stack and claimed > 0.0:
        stack[-1].child += claimed
