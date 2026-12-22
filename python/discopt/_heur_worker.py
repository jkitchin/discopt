"""A worker process for the heuristics-first phase's shared start (#2492).

The phase (``solver._heur_first_run``) runs its pre-start heuristics (locks,
LP-only undercover, the LP pump) and then solves the NLP relaxation that every
scheduled heuristic starts from. In one process the start waits behind the
pre-start heuristics and gets what is left of its share, and a thread cannot
overlap it with them: the NLP evaluates through Python callbacks, so two Python
threads share one GIL (``performance-plan.md`` section 183). Measured on deb8 at
``time_limit=30``: the in-process start got 0.4-0.8 s and returned an iterate,
while the same NLP converged in 2.96-3.83 s. This module solves that NLP in a
child process that starts with the phase (``performance-plan.md`` section 186).

Run as ``python -m discopt._heur_worker``; :class:`StartWorker` is the parent
side. Protocol: the parent writes one length-prefixed pickle,
``{"model", "tuning", "wall_deadline"}``, to the child's stdin and keeps stdin
open; the child replies on its stdout with one pickle ``(x, src, info)``.
``wall_deadline`` is ``time.time()``-based because ``perf_counter`` origins differ
between processes. A ``subprocess`` rather than ``multiprocessing``, so a user's
script without an ``if __name__ == "__main__"`` guard is never re-imported.

The child's result is only a start: every heuristic verifies its point on the
declared model in the parent. Nothing here is solver math.
"""

from __future__ import annotations

import logging
import os
import pickle
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("discopt.solver")

#: Cores below which no worker starts: the parent, the worker and (where it runs)
#: the concurrent LP dive's OBBT threads would share fewer cores than processes.
MIN_CORES = 3


def _cores() -> int:
    # ``getattr``: macOS has no ``sched_getaffinity``, and mypy run there rejects
    # the plain attribute even though the ``AttributeError`` arm covers it.
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return len(affinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def _package_root() -> str:
    """The directory holding the ``discopt`` package the parent imported, so the
    child's ``-m discopt._heur_worker`` imports the same one."""
    import discopt

    return os.path.dirname(os.path.dirname(os.path.abspath(discopt.__file__)))


class StartWorker:
    """The parent side: a child solving ``heuristics._relaxation_start`` for
    ``model`` by ``wall_deadline`` (``time.time()``).

    Use :meth:`launch`, which returns ``None`` (the caller keeps the in-process
    start) when no worker can start: fewer than :data:`MIN_CORES` cores, no usable
    interpreter, or a model that does not pickle (a ``dm.external`` or
    ``dm.custom`` callable, say)."""

    def __init__(self, proc: subprocess.Popen, blob: bytes) -> None:
        self.proc = proc
        self.result: Optional[tuple[np.ndarray, str]] = None
        self.info: dict[str, Any] = {}
        self.error: Optional[str] = None
        self.done = threading.Event()
        self._t0 = time.perf_counter()
        self._io = threading.Thread(target=self._exchange, args=(blob,), daemon=True)
        self._io.start()

    @classmethod
    def launch(cls, model, wall_deadline: float, tuning=None) -> Optional["StartWorker"]:
        if _cores() < MIN_CORES:
            logger.info("start worker (#2492): not started, %d core(s)", _cores())
            return None
        exe = sys.executable
        if not exe or getattr(sys, "frozen", False):
            logger.info("start worker (#2492): not started, no interpreter to run")
            return None
        job = {"model": model, "tuning": tuning, "wall_deadline": float(wall_deadline)}
        try:
            blob = pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError) as exc:
            logger.info(
                "start worker (#2492): not started, the model does not pickle (%s: %s)",
                type(exc).__name__,
                exc,
            )
            return None
        # One NLP in the child: one Rust thread, so N parallel solves on N cores add
        # N single-threaded children, not N pools sized to every core.
        env = {**os.environ, "RAYON_NUM_THREADS": "1"}
        proc = subprocess.Popen(
            [exe, "-m", "discopt._heur_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=_package_root(),
            env=env,
        )
        return cls(proc, blob)

    def _exchange(self, blob: bytes) -> None:
        stdin, stdout = self.proc.stdin, self.proc.stdout
        assert stdin is not None and stdout is not None
        try:
            stdin.write(struct.pack("<Q", len(blob)))
            stdin.write(blob)
            stdin.flush()
            data = stdout.read()  # a blocking read releases the GIL
        except (BrokenPipeError, OSError) as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            data = b""
        if data:
            try:
                x, src, info = pickle.loads(data)
                self.info = dict(info)
                if x is None:
                    self.error = f"the child raised {self.info.get('error')}"
                else:
                    self.result = (np.asarray(x, dtype=np.float64), str(src))
            except Exception as exc:  # noqa: BLE001 - recorded; the parent keeps its start
                self.error = f"bad reply ({type(exc).__name__}: {exc})"
            if self.error is not None:
                logger.warning("start worker (#2492): %s; the start stays in-process", self.error)
        elif self.error is None:
            # Every reply is a non-empty pickle, so this is a child that died.
            self.error = f"no reply: the child died (exit code {self.proc.wait()})"
        self.info["arrived_s"] = round(time.perf_counter() - self._t0, 3)
        self.done.set()

    def wait(self, until: float) -> Optional[tuple[np.ndarray, str]]:
        """The child's ``(x, src)`` if it answers by ``until`` (``perf_counter``)."""
        self.done.wait(max(0.0, until - time.perf_counter()))
        return self.result

    def kill(self) -> None:
        """End the child now and close its pipes; its watchdog also exits on EOF."""
        if self.proc.poll() is None:
            self.proc.kill()
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                if f is not None:
                    f.close()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            logger.warning("start worker (#2492): child %d did not exit", self.proc.pid)


def _read_exact(f, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError("the parent closed the pipe before the job was complete")
        buf.extend(chunk)
    return bytes(buf)


def _watchdog(f) -> None:
    """Exit when the parent closes stdin (it finished, or died)."""
    try:
        while f.read(4096):
            pass
    finally:
        os._exit(3)


def main() -> None:
    t_boot = time.time()
    # The reply goes to the real stdout; anything else printed goes to stderr.
    reply = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    stdin = sys.stdin.buffer
    (n,) = struct.unpack("<Q", _read_exact(stdin, 8))
    job = pickle.loads(_read_exact(stdin, n))
    threading.Thread(target=_watchdog, args=(stdin,), daemon=True).start()

    from discopt import heuristics as H
    from discopt import solver_tuning

    solver_tuning.set_current(job["tuning"])
    model = job["model"]
    t_ready = time.time()
    deadline = time.perf_counter() + (float(job["wall_deadline"]) - time.time())
    t = time.perf_counter()
    info: dict[str, Any] = {"boot_s": round(t_ready - t_boot, 3)}
    try:
        x, src = H._relaxation_start(model, H._evaluator(model), H._backend({}), deadline)
        out: tuple = (np.asarray(x, dtype=np.float64), src)
    except Exception as exc:  # noqa: BLE001 - replied to the parent, which logs it
        # A traceback on the user's console from a solve that then succeeds would
        # mislead; the parent logs this one line at WARNING instead.
        info["error"] = f"{type(exc).__name__}: {exc}"
        out = (None, "error")
    info["nlp_s"] = round(time.perf_counter() - t, 3)
    pickle.dump((*out, info), reply)
    reply.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
