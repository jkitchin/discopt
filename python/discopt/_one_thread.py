"""``threads=1``: a solve that computes on one thread (#3029).

FERAL, the linear solver of POUNCE, builds a thread pool of its own for every solver that
factorizes, with one thread per CPU and whatever the size of the system. On Linux each of those
threads reserves memory of its own: a model of two variables took 2.7 GB of address space on 36
cores and 0.4 GB with ``RAYON_NUM_THREADS=1``, which was the only way to say so.

* :func:`scope` holds during a solve that was asked for one thread. In it nothing is spread
  over threads: no tree, no wave of nodes, no factorization, and no heuristic runs beside the
  search. It is what a platform without threads does (Pyodide). The Rust extension has a flag of
  its own for it, by thread (``_rust.set_one_thread``).
* :func:`factor_options` gives a solve of POUNCE a pool of one, in that scope and wherever the
  system is too small for a second thread to get any work. The factors have the same bits with
  any number of threads.

A number of threads that the user gave FERAL, as an option or in the environment, stands.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import os
import threading
from typing import Any, Callable, Iterator, Mapping, TypeVar, cast

_F = TypeVar("_F", bound=Callable[..., Any])
_T = TypeVar("_T")

_ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar("discopt_one_thread", default=False)

_OPTION = "feral_num_threads"
_ENV = "POUNCE_FERAL_NUM_THREADS"
#: The variables that say how many threads FERAL has.
_USERS_OWN = (_ENV, "FERAL_PARALLEL")
#: The largest system that FERAL has no parallel work in, by the floor of 1e7 operations for
#: its elimination tree. ``discopt_core::parallel::factors_alone`` reads FERAL's own constants.
_SMALL_SYSTEM = 215


def active() -> bool:
    """Whether this solve is to stay on one thread."""
    return _ACTIVE.get()


@contextlib.contextmanager
def _in_the_extension() -> Iterator[None]:
    from discopt import _rust

    before = _rust.set_one_thread(True)
    try:
        yield
    finally:
        _rust.set_one_thread(before)


@contextlib.contextmanager
def scope(on: bool = True) -> Iterator[None]:
    """Keep the solves inside on one thread where ``on``; an outer scope stays as it is."""
    if not on:
        yield
        return
    token = _ACTIVE.set(True)
    try:
        with _in_the_extension():
            yield
    finally:
        _ACTIVE.reset(token)


def carried(fn: Callable[[], _T]) -> Callable[[], _T]:
    """``fn`` for a thread that runs it in a copy of its caller's context: that has the scope,
    but not the extension's flag."""

    def run() -> _T:
        if not active():
            return fn()
        with _in_the_extension():
            return fn()

    return run


def asked(threads: Any) -> bool:
    """Whether the option ``threads`` asks for one thread. ``None`` leaves it to the solver."""
    return threads is not None and not isinstance(threads, str) and bool(threads == 1)


def scoped(fn: _F) -> _F:
    """Run ``fn`` in :func:`scope` when its argument ``threads`` is 1."""
    at = list(inspect.signature(fn).parameters).index("threads")

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        threads = kwargs.get("threads", args[at] if len(args) > at else None)
        with scope(asked(threads)):
            return fn(*args, **kwargs)

    return cast(_F, wrapper)


def factor_options(n: int, m: int, options: Mapping[str, Any]) -> dict[str, int]:
    """The options to add to ``options`` for a problem of ``n`` columns and ``m`` rows.

    Its linear system has a row for each column, and for each row a slack and a multiplier."""
    if _OPTION in options or any(name in os.environ for name in _USERS_OWN):
        return {}
    return {_OPTION: 1} if active() or n + 2 * m <= _SMALL_SYSTEM else {}


_LOCK = threading.Lock()
_USERS = 0


@contextlib.contextmanager
def conic_solve() -> Iterator[None]:
    """Run a function of ``pounce.qp`` in :func:`scope` with a pool of one.

    It takes the number from the environment alone, as it begins. Solves that overlap share the
    variable; another thread that begins a solve meanwhile gets a pool of one too, and the same
    numbers."""
    global _USERS
    joined = active()
    if joined:
        with _LOCK:
            joined = _USERS > 0 or not any(name in os.environ for name in _USERS_OWN)
            if joined:
                os.environ[_ENV] = "1"
                _USERS += 1
    try:
        yield
    finally:
        if joined:
            with _LOCK:
                _USERS -= 1
                if _USERS == 0:
                    os.environ.pop(_ENV, None)
