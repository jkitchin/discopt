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

The same launcher, pipe protocol and watchdog (:class:`_ChildJob`) run a second job
kind, ``"lp_dive"`` (:class:`LpDiveWorker`, #2595/#2770): the LP-guided dive that runs
beside the phase, ``solver._lp_dive_scoped`` on the unpickled model. ``solver.
_ProcessLpDive`` is its parent side. That job carries the model and the tuning as
pickles of their own, the parent's ``sys.path`` and discopt directory (the child
refuses to dive on another discopt), and the parent's ``discopt`` log level; it
replies ``("ok", out, status_counts, log_records)`` or ``("error", traceback, {},
log_records)``. A child that dies before replying leaves its stderr to the parent.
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
from typing import Any, Optional, TypeVar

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


_J = TypeVar("_J", bound="_ChildJob")


class _ChildJob:
    """The parent side of one child job: write the job to the child's stdin and keep
    stdin open (the child's watchdog exits on EOF), read its one reply in a thread,
    kill it. Subclasses name the job (:attr:`LABEL`), build it, and read the reply
    (:meth:`_accept`)."""

    LABEL = "worker"

    def __init__(self, proc: subprocess.Popen, blob: bytes) -> None:
        self.proc = proc
        self.info: dict[str, Any] = {}
        self.error: Optional[str] = None
        self.done = threading.Event()
        self._t0 = time.perf_counter()
        self._io = threading.Thread(target=self._exchange, args=(blob,), daemon=True)
        self._io.start()

    @classmethod
    def _spawn(
        cls: type[_J],
        job: dict,
        argv: list[str],
        *,
        cwd: Optional[str],
        env: Optional[dict[str, str]],
        stderr=None,
    ) -> Optional[_J]:
        """``cls(proc, blob)`` running ``argv`` on ``job``, or ``None`` (logged at
        INFO) when the job does not pickle. ``Popen``'s ``OSError`` propagates."""
        try:
            blob = pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError) as exc:
            logger.info(
                "%s: not started, the model does not pickle (%s: %s)",
                cls.LABEL,
                type(exc).__name__,
                exc,
            )
            return None
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            cwd=cwd,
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
        except (BrokenPipeError, OSError, ValueError) as exc:
            # ValueError: the parent closed a pipe (``kill``) mid-exchange.
            self.error = f"{type(exc).__name__}: {exc}"
            data = b""
        if data:
            try:
                self._accept(pickle.loads(data))
            except Exception as exc:  # noqa: BLE001 - recorded; the parent goes on without it
                self.error = f"bad reply ({type(exc).__name__}: {exc})"
            if self.error is not None:
                self._log_error()
        elif self.error is None:
            # Every reply is a non-empty pickle, so this is a child that died.
            self.error = f"no reply: the child died (exit code {self.proc.wait()})"
        self.info["arrived_s"] = round(time.perf_counter() - self._t0, 3)
        self.done.set()

    def _accept(self, reply: Any) -> None:
        raise NotImplementedError

    def _log_error(self) -> None:
        logger.warning("%s: %s", self.LABEL, self.error)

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
            logger.warning("%s: child %d did not exit", self.LABEL, self.proc.pid)


class StartWorker(_ChildJob):
    """The parent side: a child solving ``heuristics._relaxation_start`` for
    ``model`` by ``wall_deadline`` (``time.time()``).

    Use :meth:`launch`, which returns ``None`` (the caller keeps the in-process
    start) when no worker can start: fewer than :data:`MIN_CORES` cores, no usable
    interpreter, or a model that does not pickle (a ``dm.external`` or
    ``dm.custom`` callable, say)."""

    LABEL = "start worker (#2492)"

    def __init__(self, proc: subprocess.Popen, blob: bytes) -> None:
        self.result: Optional[tuple[np.ndarray, str]] = None
        super().__init__(proc, blob)

    @classmethod
    def launch(cls, model, wall_deadline: float, tuning=None) -> Optional["StartWorker"]:
        if _cores() < MIN_CORES:
            logger.info("%s: not started, %d core(s)", cls.LABEL, _cores())
            return None
        exe = sys.executable
        if not exe or getattr(sys, "frozen", False):
            logger.info("%s: not started, no interpreter to run", cls.LABEL)
            return None
        job = {"model": model, "tuning": tuning, "wall_deadline": float(wall_deadline)}
        # One NLP in the child: one Rust thread, so N parallel solves on N cores add
        # N single-threaded children, not N pools sized to every core.
        return cls._spawn(
            job,
            [exe, "-m", "discopt._heur_worker"],
            cwd=_package_root(),
            env={**os.environ, "RAYON_NUM_THREADS": "1"},
        )

    def _accept(self, reply: Any) -> None:
        x, src, info = reply
        self.info = dict(info)
        if x is None:
            self.error = f"the child raised {self.info.get('error')}"
        else:
            self.result = (np.asarray(x, dtype=np.float64), str(src))

    def _log_error(self) -> None:
        logger.warning("%s: %s; the start stays in-process", self.LABEL, self.error)

    def wait(self, until: float) -> Optional[tuple[np.ndarray, str]]:
        """The child's ``(x, src)`` if it answers by ``until`` (``perf_counter``)."""
        self.done.wait(max(0.0, until - time.perf_counter()))
        return self.result


class LpDiveWorker(_ChildJob):
    """The child side's transport for ``solver._ProcessLpDive`` (#2595/#2770). The
    child starts on the parent's ``sys.path`` in the parent's working directory, as a
    script would, so it imports the parent's discopt (and checks it did).
    :attr:`reply` is the child's reply tuple, or ``None`` if it died without one;
    ``_ProcessLpDive`` logs either outcome."""

    LABEL = "lp_dive process (#2595)"

    def __init__(self, proc: subprocess.Popen, blob: bytes) -> None:
        self.reply: Optional[tuple] = None
        super().__init__(proc, blob)

    @classmethod
    def start(
        cls,
        *,
        model_blob: bytes,
        tuning_blob: bytes,
        wall_deadline: float,
        threads: int,
        dive_kw: dict,
        discopt_dir: str,
        log_level: int,
        stderr,
    ) -> "LpDiveWorker":
        """Start the child; ``Popen``'s ``OSError`` propagates (the caller falls
        back to the thread dive)."""
        job = {
            "kind": "lp_dive",
            "model": model_blob,
            "tuning": tuning_blob,
            "wall_deadline": float(wall_deadline),
            "threads": int(threads),
            "dive_kw": dict(dive_kw),
            "discopt_dir": discopt_dir,
            "log_level": int(log_level),
        }
        boot = (
            f"import sys; sys.path[:0] = {list(sys.path)!r}; "
            "from discopt._heur_worker import main; main()"
        )
        w = cls._spawn(job, [sys.executable, "-c", boot], cwd=None, env=None, stderr=stderr)
        assert w is not None  # the job holds bytes and plain values only
        return w

    def _accept(self, reply: Any) -> None:
        self.reply = tuple(reply)

    def _log_error(self) -> None:
        pass  # ``_ProcessLpDive`` reports a missing or bad reply with the child's stderr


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
    try:
        (n,) = struct.unpack("<Q", _read_exact(stdin, 8))
        raw = _read_exact(stdin, n)
    except EOFError:
        os._exit(3)  # the parent closed the pipe (or died) before the job was whole
    job = pickle.loads(raw)
    threading.Thread(target=_watchdog, args=(stdin,), daemon=True).start()
    if job.get("kind") == "lp_dive":
        _lp_dive_job(job, reply)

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


class _Records(logging.Handler):
    """In the dive child: keeps ``discopt`` log records for the parent to re-emit, so
    a warning the dive logs (one raised inside ``lp_dive``, say) is not lost."""

    def __init__(self, level: int) -> None:
        super().__init__(level)
        self.records: list[tuple[str, int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.records.append((record.name, record.levelno, record.getMessage()))
        except Exception:  # noqa: BLE001 - a record that cannot format is reported as such
            self.records.append((record.name, record.levelno, repr(record.msg)))


def _lp_dive_job(job: dict, reply) -> None:
    """The ``"lp_dive"`` job: ``solver._lp_dive_scoped`` on the job's model under its
    tuning; replies and exits. A child that imported another discopt than the
    parent's raises here, uncaught: no reply, and the parent logs this traceback from
    the child's stderr."""
    import traceback

    import discopt

    here = os.path.dirname(os.path.abspath(discopt.__file__))
    if here != job["discopt_dir"]:
        raise RuntimeError(
            f"lp_dive process imported discopt from {here}, parent uses {job['discopt_dir']}"
        )
    from discopt import solver as S
    from discopt import solver_tuning

    collector = _Records(int(job["log_level"]))
    root = logging.getLogger("discopt")
    root.addHandler(collector)
    if root.level == logging.NOTSET or root.level > collector.level:
        root.setLevel(collector.level)
    before = {k: v for k, v in S.HEUR_FIRST_STATS.items() if k.startswith("lp_dive:")}
    try:
        solver_tuning.set_current(pickle.loads(job["tuning"]))
        model = pickle.loads(job["model"])
        deadline = time.perf_counter() + max(0.0, job["wall_deadline"] - time.time())
        out = S._lp_dive_scoped(
            model,
            deadline - time.perf_counter(),
            deadline,
            threads=int(job["threads"]),
            **job["dive_kw"],
        )
        counts = {
            k: v - before.get(k, 0)
            for k, v in S.HEUR_FIRST_STATS.items()
            if k.startswith("lp_dive:") and v - before.get(k, 0)
        }
        res: tuple = ("ok", out, counts, collector.records)
    except Exception:  # noqa: BLE001 - forwarded to the parent, which logs it
        res = ("error", traceback.format_exc(), {}, collector.records)
    pickle.dump(res, reply, protocol=pickle.HIGHEST_PROTOCOL)
    reply.flush()
    sys.stderr.flush()
    # No interpreter shutdown: a library thread still alive (a solver's pool) must
    # not hold the process open.
    os._exit(0)


if __name__ == "__main__":
    main()
