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

The same child also runs the LP dive that starts with the phase
(``kind="lp_dive"``, :class:`DiveWorker`, ``solver._ProcessLpDive``,
``DISCOPT_LP_DIVE_WORKER``, #2770), so the phase's NLPs no longer share a GIL with
it. A job without ``kind`` is the start.

The child's result is only a start or a candidate point: every point is verified on
the declared model in the parent. Nothing here is solver math.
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
from typing import Any, Optional, Self

import numpy as np

logger = logging.getLogger("discopt.solver")

#: Cores below which no worker starts: the parent, the worker and (where it runs)
#: the concurrent LP dive's OBBT threads would share fewer cores than processes.
MIN_CORES = 3


def _cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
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

    _LABEL = "start worker (#2492)"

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
        return cls._spawn(
            {
                "kind": "start",
                "model": model,
                "tuning": tuning,
                "wall_deadline": float(wall_deadline),
            }
        )

    @classmethod
    def _spawn(cls, job: dict) -> Optional[Self]:
        label = cls._LABEL
        if _cores() < MIN_CORES:
            logger.info("%s: not started, %d core(s)", label, _cores())
            return None
        exe = sys.executable
        if not exe or getattr(sys, "frozen", False):
            logger.info("%s: not started, no interpreter to run", label)
            return None
        try:
            blob = pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError) as exc:
            logger.info(
                "%s: not started, the model does not pickle (%s: %s)",
                label,
                type(exc).__name__,
                exc,
            )
            return None
        # One NLP at a time in the child: one Rust thread, so N parallel solves on N
        # cores add N single-threaded children, not N pools sized to every core.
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
                    if "error" in self.info:
                        self.error = f"the child raised {self.info.get('error')}"
                else:
                    self.result = (np.asarray(x, dtype=np.float64), str(src))
            except Exception as exc:  # noqa: BLE001 - recorded; the parent keeps its start
                self.error = f"bad reply ({type(exc).__name__}: {exc})"
            if self.error is not None:
                logger.warning("%s: %s", self._LABEL, self.error)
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
            logger.warning("%s: child %d did not exit", self._LABEL, self.proc.pid)


class DiveWorker(StartWorker):
    """The parent side of the LP dive in a child (``solver._ProcessLpDive``,
    ``DISCOPT_LP_DIVE_WORKER``): ``result`` is ``(x, "lp_dive")`` when the dive found
    a point, ``None`` otherwise. Same protocol, gates and child as
    :class:`StartWorker`."""

    _LABEL = "lp_dive worker (#2770)"

    @classmethod
    def launch_dive(
        cls, model, wall_deadline: float, tuning, threads: int, dive_kw: dict
    ) -> Optional["DiveWorker"]:
        return cls._spawn(
            {
                "kind": "lp_dive",
                "model": model,
                "tuning": tuning,
                "wall_deadline": float(wall_deadline),
                "threads": int(threads),
                "dive_kw": dict(dive_kw),
            }
        )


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


def _start_job(job: dict, deadline: float) -> tuple[Any, str, dict]:
    """The shared start: ``heuristics._relaxation_start`` by ``deadline``."""
    from discopt import heuristics as H

    x, src = H._relaxation_start(job["model"], H._evaluator(job["model"]), H._backend({}), deadline)
    return np.asarray(x, dtype=np.float64), src, {}


def _lp_dive_job(job: dict, deadline: float) -> tuple[Any, str, dict]:
    """The LP dive (``solver._lp_dive_scoped``) by ``deadline``: its point, unverified
    here (the parent verifies it on the declared model), or ``None``."""
    from discopt import solver as S

    out = S._lp_dive_scoped(
        job["model"],
        max(0.0, deadline - time.perf_counter()),
        deadline,
        threads=int(job["threads"]),
        **job["dive_kw"],
    )
    info = {
        k.split(":", 1)[1]: v for k, v in S.HEUR_FIRST_STATS.items() if k.startswith("lp_dive:")
    }
    if out is None:
        return None, "lp_dive", {"status": info}
    return np.asarray(out[0], dtype=np.float64), "lp_dive", {"status": info}


_JOBS = {"start": _start_job, "lp_dive": _lp_dive_job}


def main() -> None:
    t_boot = time.time()
    # The reply goes to the real stdout; anything else printed goes to stderr.
    reply = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    stdin = sys.stdin.buffer
    (n,) = struct.unpack("<Q", _read_exact(stdin, 8))
    job = pickle.loads(_read_exact(stdin, n))
    threading.Thread(target=_watchdog, args=(stdin,), daemon=True).start()

    from discopt import solver_tuning

    solver_tuning.set_current(job["tuning"])
    t_ready = time.time()
    deadline = time.perf_counter() + (float(job["wall_deadline"]) - time.time())
    t = time.perf_counter()
    info: dict[str, Any] = {"boot_s": round(t_ready - t_boot, 3)}
    try:
        x, src, extra = _JOBS[job.get("kind", "start")](job, deadline)
        info.update(extra)
        out: tuple = (x, src)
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
