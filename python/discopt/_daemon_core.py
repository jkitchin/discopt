"""Generic warm-process solver daemon: protocol, lifecycle, and robustness.

This is the engine shared by the GAMS solver link (:mod:`discopt.gams.daemon`)
and the general ``discopt solve`` CLI (:mod:`discopt.daemon`). Both keep a single
long-lived Python process warm so a solve is a thin socket round-trip instead of
re-paying the import of discopt and its compiled extensions (about 0.55 s) on
every invocation.

The core is solver-agnostic: a :class:`DaemonServer` is parameterized by a
``solve_fn(request_dict) -> reply_dict`` callback and an env-var ``prefix`` for
its recycle guards. Everything else -- the length-prefixed JSON-line protocol,
the per-user unix socket, idle/lifetime/solve-count/RSS recycling, the
source-fingerprint staleness handshake, stale-socket reaping, and lazy
auto-spawn with in-process fallback -- is generic and lives here.

**A daemon solves with the environment it was spawned with.** A request carries a
file and options, not the client's environment, so the handshake ``version`` is
:func:`current_version`: the source fingerprint plus a digest of the variables that
configure a solve (:data:`_SOLVE_ENV_PREFIXES`). A client whose solver flags differ
from the running daemon's (``DISCOPT_SPATIAL_CRATE=0``, say) evicts it and spawns
one with its own, exactly as a client built from edited source does. Before this
the daemon solved with whatever flags its first client had, and a flag A/B run
through it measured nothing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from discopt import __version__

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT = 5.0
_SPAWN_WAIT = 30.0


def _source_fingerprint() -> str:
    """A staleness key that changes whenever the installed discopt source changes.

    Returns ``__version__`` plus the newest modification time across the discopt
    package's Python and compiled-extension files. In a released / site-packages
    install those mtimes are fixed at install time, so the key is stable and the
    warm daemon is reused across solves. In an editable / development install,
    editing any source file (or rebuilding the Rust extension) bumps the max mtime,
    so a client built from the edited tree no longer matches a daemon spawned
    *before* the edit -- the solve handshake evicts and respawns it, and the change
    takes effect on the next solve without a manual ``daemon stop``. Falls back to
    ``__version__`` alone if the package tree cannot be scanned.
    """
    try:
        import discopt

        root = Path(discopt.__file__).resolve().parent
        latest = 0
        for pattern in ("*.py", "*.so", "*.pyd"):
            for p in root.rglob(pattern):
                try:
                    m = p.stat().st_mtime_ns
                except OSError:
                    continue
                if m > latest:
                    latest = m
        return f"{__version__}+{latest}" if latest else __version__
    except Exception:
        return __version__


# Computed once at import. A daemon stamps this (with its environment, see
# current_version) as its version when it spawns; a client built from a newer
# source tree computes a different value and the version handshake recycles the
# stale daemon (see _source_fingerprint).
_FINGERPRINT = _source_fingerprint()

#: Environment variables that configure a solve, by prefix: discopt's own flags, the
#: POUNCE NLP solver's, and the size of the Rust thread pool.
_SOLVE_ENV_PREFIXES = ("DISCOPT_", "POUNCE_", "RAYON_NUM_THREADS")
#: Variables under those prefixes that configure the daemons and the GAMS link, not a
#: solve: their sockets, recycle guards and on/off switch. The socket variable in
#: particular differs between a client and the daemon it spawns (``spawn_daemon``
#: sets it in the child), so counting it would make every client evict every daemon.
_DAEMON_ENV_PREFIXES = ("DISCOPT_SOLVE_", "DISCOPT_GAMS_")


def solve_environment(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The variables of ``environ`` (default ``os.environ``) that configure a solve."""
    env = os.environ if environ is None else environ
    return {
        k: v
        for k, v in env.items()
        if k.startswith(_SOLVE_ENV_PREFIXES) and not k.startswith(_DAEMON_ENV_PREFIXES)
    }


def current_version(environ: dict[str, str] | None = None) -> str:
    """The handshake version of a daemon spawned now: :data:`_FINGERPRINT` plus a digest
    of :func:`solve_environment`, or the fingerprint alone when no such variable is set.

    Read at each call, not at import: a benchmark driver may change a flag between
    solves in one process, and each solve must run with the flags in force when it was
    asked for.
    """
    env = solve_environment(environ)
    if not env:
        return _FINGERPRINT
    blob = json.dumps(sorted(env.items())).encode()
    return f"{_FINGERPRINT}+env:{hashlib.sha256(blob).hexdigest()[:16]}"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").lower() in ("1", "true", "yes", "on")


def _resolve(explicit, env_name: str, default, cast):
    """Pick an explicit arg, else an env override, else a default; ``cast`` typed."""
    if explicit is not None:
        return cast(explicit)
    raw = os.environ.get(env_name)
    if raw is not None:
        return cast(raw)
    return cast(default)


def _current_rss_mb() -> float:
    """Resident set size of this process in MiB (peak; monotonic, no psutil dep)."""
    import resource

    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    return kb / (1024 * 1024) if sys.platform == "darwin" else kb / 1024


def _clear_jax_caches() -> None:
    """Drop JAX's compilation caches if (and only if) JAX is loaded."""
    mod = sys.modules.get("jax")
    if mod is not None:
        try:
            mod.clear_caches()
        except Exception as exc:  # noqa: BLE001 - reclaiming memory must never kill the daemon
            # Worth seeing: a persistently failing clear is why RSS keeps climbing
            # across solves in a long-lived daemon.
            logger.debug("jax.clear_caches() failed: %s: %s", type(exc).__name__, exc)


def socket_path_for(env_var: str, basename: str) -> Path:
    """Per-user socket path, honouring ``env_var`` then ``XDG_RUNTIME_DIR``/``TMPDIR``."""
    explicit = os.environ.get(env_var)
    if explicit:
        return Path(explicit)
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(runtime) if runtime else Path(os.environ.get("TMPDIR", "/tmp"))
    return base / f"{basename}-{os.getuid()}.sock"


def _pid_path(socket_path: Path) -> Path:
    return socket_path.with_suffix(socket_path.suffix + ".pid")


# AF_UNIX socket paths are limited to ~104 bytes on macOS and ~108 on Linux.
# A deep ``TMPDIR`` (sandboxed CI runners, scratch dirs, pytest ``tmp_path``
# nested under a long base) can push a logical socket path past that limit, so
# ``bind()``/``connect()`` fail with "AF_UNIX path too long". When that happens,
# fall back to a short, deterministic address under a guaranteed-short base dir,
# derived from a hash of the absolute logical path so the server and every client
# resolve to the same address with no coordination. The logical ``socket_path`` is
# still used for the pid file and existence checks (regular files have no such
# limit), so the daemon's identity and discovery are unchanged.
_AF_UNIX_MAX = 100  # conservative headroom below the 104/108 platform limits


def _bind_address(socket_path: Path) -> str:
    """Filesystem address to ``bind``/``connect`` for ``socket_path``.

    Returns the path unchanged when it fits the AF_UNIX limit; otherwise a short
    hashed path under ``XDG_RUNTIME_DIR`` (or ``/tmp``) that both ends derive
    identically from the logical path.
    """
    p = str(socket_path)
    if len(p) <= _AF_UNIX_MAX:
        return p
    digest = hashlib.sha1(os.fsencode(os.path.abspath(p))).hexdigest()[:16]
    short_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    return os.path.join(short_base, f"dcp-{os.getuid()}-{digest}.sock")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _DeadlineWatchdog:
    """Fork a child that ``SIGKILL``s *this* process after ``deadline`` seconds
    unless cancelled. The killer is a separate process, so it stops even a solve
    wedged deep in a C extension (XLA / Rust) that no in-process signal or thread
    could interrupt -- making the deadline hard and independent of the solver.
    (XLA is the legacy JAX evaluator's, loaded only for a model that needs it.)

    The child only sleeps, checks parentage, and kills (no locks touched), so
    forking it from the warm solver process is safe. On normal completion the daemon
    cancels it (``__exit__``); on overrun the child kills the daemon, its socket
    drops, and the client falls back. ``deadline <= 0`` (or no ``os.fork``) is a
    no-op -- the default, so there is no hard limit unless one is requested.
    """

    def __init__(self, deadline: float):
        self.deadline = float(deadline)
        self.pid: int | None = None

    def __enter__(self) -> "_DeadlineWatchdog":
        if self.deadline <= 0 or not hasattr(os, "fork"):
            return self
        parent = os.getpid()
        pid = os.fork()
        if pid == 0:  # watchdog child
            try:
                time.sleep(self.deadline)
                # Guard against PID reuse: only kill if the daemon is still our
                # parent (if it already exited we were reparented away from it).
                if os.getppid() == parent:
                    os.kill(parent, signal.SIGKILL)
            except OSError:
                # The daemon already exited (ESRCH) or we may not signal it
                # (EPERM): nothing to enforce, exit quietly. Narrowed from a
                # blind ``except BaseException`` — the ``finally`` below already
                # guarantees the child cannot escape, and this is a forked child
                # where taking the logging lock could deadlock, so anything else
                # must surface as a traceback rather than vanish.
                pass
            finally:
                os._exit(0)
        self.pid = pid
        return self

    def __exit__(self, *exc) -> None:
        if self.pid:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                os.waitpid(self.pid, 0)
            except OSError:
                pass


def _file_id(path) -> tuple[int, int, int] | None:
    """(device, inode, ctime) of ``path``, or ``None`` if it is gone. The inode alone
    does not tell two files apart: Linux hands a file created right after another was
    removed the same inode number. The ctime does, since a daemon sets it with the
    ``chmod`` after its bind."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_ctime_ns)


#: The watchdogs a solve armed through :func:`arm_solve_deadline`, while a daemon
#: serves a request; ``None`` outside one. A daemon serves one request at a time.
_REQUEST_WATCHDOGS: list[_DeadlineWatchdog] | None = None


def arm_solve_deadline(seconds: float) -> bool:
    """From inside a solve a daemon is serving, kill the daemon if the solve is still
    running ``seconds`` from now. Returns whether a watchdog was armed.

    For a ``solve_fn`` that learns its own budget only after it has read the request,
    as the GAMS link does (its ``reslim`` is in the control file). The watchdog is
    cancelled when the request ends. Outside a daemon this does nothing: an
    in-process solve must never kill the process it runs in.
    """
    if _REQUEST_WATCHDOGS is None or not (seconds > 0):
        return False
    wd = _DeadlineWatchdog(seconds).__enter__()
    _REQUEST_WATCHDOGS.append(wd)
    return wd.pid is not None


def _recv_line(conn: socket.socket) -> bytes:
    chunks: list[bytes] = []
    while True:
        b = conn.recv(65536)
        if not b:
            break
        chunks.append(b)
        if b.endswith(b"\n"):
            break
    return b"".join(chunks)


# ── Server ───────────────────────────────────────────────────────────────────
class DaemonServer:
    """A warm, single-request-at-a-time solver server over a unix socket.

    ``solve_fn`` receives the full request dict (``cmd == "solve"``) and returns
    the reply payload dict to send back -- so a caller can return a rich result,
    not just an exit code. ``env_prefix`` selects which ``<PREFIX>_*`` env vars
    drive the recycle guards (e.g. ``DISCOPT_GAMS`` vs ``DISCOPT_SOLVE``).
    """

    def __init__(
        self,
        socket_path: Path,
        solve_fn: Callable[[dict], dict],
        *,
        env_prefix: str,
        version: str | None = None,
        idle_timeout: float | None = None,
        max_lifetime: float | None = None,
        max_solves: int | None = None,
        max_rss_mb: int | None = None,
        jax_clear_every: int | None = None,
    ):
        # The benchmark preset disables count/age recycling by default so one warm
        # daemon spans a whole study (an RSS ceiling remains the backstop).
        bench = _env_flag(f"{env_prefix}_BENCHMARK")
        self.socket_path = Path(socket_path)
        self._solve_fn = solve_fn
        # 0 / negative means "no limit" for every guard below.
        self.idle_timeout = _resolve(
            idle_timeout, f"{env_prefix}_IDLE_TIMEOUT", 1800 if bench else 600, float
        )
        self.max_lifetime = _resolve(
            max_lifetime, f"{env_prefix}_MAX_LIFETIME", 0 if bench else 3600, float
        )
        self.max_solves = _resolve(max_solves, f"{env_prefix}_MAX_SOLVES", 0 if bench else 500, int)
        self.max_rss_mb = _resolve(max_rss_mb, f"{env_prefix}_MAX_RSS_MB", 0, int)
        self.jax_clear_every = _resolve(jax_clear_every, f"{env_prefix}_JAX_CLEAR_EVERY", 0, int)
        # The daemon process's own environment, which every solve it serves runs with.
        self.version = current_version() if version is None else version
        self.solves = 0
        self._sock: socket.socket | None = None
        # (device, inode, ctime) of the socket file this daemon bound; see _cleanup.
        self._sock_id: tuple[int, int, int] | None = None

    def _bind(self) -> None:
        # The actual bind/connect address (short fallback when the logical path
        # overflows the AF_UNIX limit); the pid file stays at the logical path.
        addr = _bind_address(self.socket_path)
        # Remove a stale socket from a dead daemon before binding.
        if os.path.exists(addr):
            os.unlink(addr)
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(addr)
        os.chmod(addr, 0o600)
        self._sock_id = _file_id(addr)
        s.listen(16)
        self._sock = s
        _pid_path(self.socket_path).write_text(str(os.getpid()))

    def serve_forever(self) -> None:
        """Accept and service requests until a shutdown condition fires."""
        self._bind()
        started = time.monotonic()
        try:
            while True:
                assert self._sock is not None
                # idle_timeout <= 0 means block indefinitely (no idle shutdown).
                self._sock.settimeout(self.idle_timeout if self.idle_timeout > 0 else None)
                try:
                    conn, _ = self._sock.accept()
                except socket.timeout:
                    break  # idle timeout
                before = self.solves
                with conn:
                    stop = self._handle(conn)
                did_solve = self.solves > before
                # Recycle guards are evaluated only after an actual solve, so
                # pings/stops never trip them. A purely idle daemon exits via the
                # accept() idle timeout instead.
                if (
                    did_solve
                    and self.jax_clear_every > 0
                    and (self.solves % self.jax_clear_every == 0)
                ):
                    _clear_jax_caches()
                if stop:
                    break
                if did_solve:
                    if self.max_solves > 0 and self.solves >= self.max_solves:
                        break
                    if self.max_lifetime > 0 and time.monotonic() - started >= self.max_lifetime:
                        break
                    if self.max_rss_mb > 0 and _current_rss_mb() >= self.max_rss_mb:
                        break
        finally:
            self._cleanup()

    def _handle(self, conn: socket.socket) -> bool:
        """Service one request. Returns True if the daemon should stop."""
        try:
            req = json.loads(_recv_line(conn).decode() or "{}")
        except (ValueError, OSError):
            self._reply(conn, {"ok": False, "error": "bad request"})
            return False

        cmd = req.get("cmd")
        if cmd == "ping":
            self._reply(conn, {"ok": True, "version": self.version})
            return False
        if cmd == "stop":
            self._reply(conn, {"ok": True})
            return True
        if cmd == "solve":
            # A client built against a different discopt, or asking for other solver
            # flags, evicts the daemon so its own takes effect. The request is refused,
            # not served: served, it would run with this daemon's flags and be reported
            # as if it had run with the client's. The client respawns and asks again.
            if req.get("version") not in (None, self.version):
                self._reply(conn, {"ok": False, "stale": True, "version": self.version})
                return True
            # Optional daemon-side hard deadline (default: none -> no limit). A
            # forked watchdog SIGKILLs the daemon if this solve overruns, enforcing
            # the limit independently of the solver AND of any waiting client.
            try:
                deadline = float(req.get("hard_deadline") or 0.0)
            except (TypeError, ValueError):
                deadline = 0.0
            global _REQUEST_WATCHDOGS
            armed: list[_DeadlineWatchdog] = []
            _REQUEST_WATCHDOGS = armed
            try:
                with _DeadlineWatchdog(deadline):
                    reply = self._solve_fn(req)
            except Exception as exc:  # never let one model take the daemon down
                reply = {"ok": False, "error": repr(exc)}
            finally:
                _REQUEST_WATCHDOGS = None
                for wd in armed:
                    wd.__exit__(None, None, None)
            self._reply(conn, reply)
            self.solves += 1
            return False
        self._reply(conn, {"ok": False, "error": f"unknown cmd {cmd!r}"})
        return False

    @staticmethod
    def _reply(conn: socket.socket, payload: dict) -> None:
        try:
            conn.sendall((json.dumps(payload) + "\n").encode())
        except OSError:
            pass

    def _cleanup(self) -> None:
        if self._sock is not None:
            self._sock.close()
        # Remove the bound socket (possibly the short fallback address), the
        # logical socket path, and the pid file -- but only while they are still
        # this daemon's. A client that evicts a stale daemon spawns its successor
        # at once, and the successor may bind the same path before this one gets
        # here; removing its socket would leave it running but unreachable.
        try:
            owner = int(_pid_path(self.socket_path).read_text())
        except (OSError, ValueError):
            owner = None
        if owner not in (None, os.getpid()):
            return
        # The pid file can still be this daemon's while the successor's socket is
        # already bound (it writes its pid after binding), so the socket goes only
        # if it is the very file this daemon bound.
        addr = Path(_bind_address(self.socket_path))
        paths = [_pid_path(self.socket_path)]
        if addr != self.socket_path:
            paths.append(self.socket_path)
        if self._sock_id is not None and _file_id(addr) == self._sock_id:
            paths.append(addr)
        for p in paths:
            try:
                p.unlink()
            except OSError:
                pass


# ── Client ───────────────────────────────────────────────────────────────────
class SolveTimeout(Exception):
    """The daemon accepted a request but did not reply within ``recv_timeout`` --
    a wedged or runaway solve. The caller should kill and recycle the daemon
    rather than wait forever (a single-threaded daemon serves one solve at a time,
    so one hang blocks every other client too)."""


class DaemonDropped(Exception):
    """The daemon took the request and closed the connection without replying: it
    died during the solve (a crash, or its deadline watchdog killed it). Distinct from
    an unreachable daemon, which a client may spawn and retry: a retry here would run
    the same solve, which may wedge or crash it again, for as long again."""


def request(
    socket_path: Path,
    payload: dict,
    timeout: float = _CONNECT_TIMEOUT,
    recv_timeout: float | None = None,
    raise_on_drop: bool = False,
) -> dict | None:
    """Send one request to a daemon socket, return its reply (or ``None``).

    ``timeout`` bounds the connect (so an absent daemon returns ``None`` fast).
    ``recv_timeout`` bounds the wait for the reply *after* sending: ``None`` (the
    default, used by fast ping/stop) blocks indefinitely; a value raises
    :class:`SolveTimeout` if no reply arrives in time -- distinct from an
    unreachable daemon -- so a stuck solve can be killed instead of hanging.
    ``raise_on_drop`` raises :class:`DaemonDropped` when the daemon accepted the
    request and closed the connection without a reply.
    """
    sent = False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(_bind_address(socket_path))
            s.sendall((json.dumps(payload) + "\n").encode())
            s.settimeout(recv_timeout)  # None -> block; else bound the solve wait
            sent = True
            try:
                data = _recv_line(s)
            except socket.timeout:
                raise SolveTimeout() from None
        if not data and raise_on_drop:
            raise DaemonDropped()
        return json.loads(data.decode()) if data else None
    except (SolveTimeout, DaemonDropped):
        raise
    except OSError:
        # A reset after the request went out is the daemon dying mid-solve too.
        if raise_on_drop and sent:
            raise DaemonDropped() from None
        return None
    except ValueError:
        return None


def ping(socket_path: Path) -> dict | None:
    """Return the running daemon's handshake, or ``None`` if not reachable."""
    return request(socket_path, {"cmd": "ping"})


def stop_daemon(socket_path: Path) -> bool:
    """Ask a running daemon to shut down. Returns True if it acknowledged.

    Graceful but cooperative: a daemon wedged in a solve is not accepting
    connections and will not hear this. Use :func:`kill_daemon` for that case.
    """
    resp = request(socket_path, {"cmd": "stop"})
    return bool(resp and resp.get("ok"))


def kill_daemon(socket_path: Path) -> bool:
    """Forcibly terminate a daemon by its PID file (SIGTERM, then SIGKILL).

    Works when the daemon is wedged in a runaway solve and cannot answer
    :func:`stop`. Reaps the socket/PID files afterward. Returns True if a live
    process was signalled.
    """
    pid_file = _pid_path(socket_path)
    try:
        pid = int(pid_file.read_text())
    except (OSError, ValueError):
        pid = None
    killed = False
    if pid is not None and _pid_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and _pid_alive(pid):
            time.sleep(0.05)
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        killed = True
    for p in (socket_path, pid_file):
        try:
            p.unlink()
        except OSError:
            pass
    return killed


def _reap_stale(socket_path: Path) -> None:
    """Remove a socket/pid left behind by a dead daemon."""
    pid_file = _pid_path(socket_path)
    try:
        pid = int(pid_file.read_text())
    except (OSError, ValueError):
        pid = None
    if pid is not None and _pid_alive(pid):
        return  # a live daemon owns it
    for p in (socket_path, pid_file):
        try:
            p.unlink()
        except OSError:
            pass


def spawn_daemon(
    socket_path: Path, module: str, socket_env: str, wait: float = _SPAWN_WAIT
) -> bool:
    """Start a detached ``python -m <module> serve`` daemon; wait for its socket."""
    _reap_stale(socket_path)
    env = dict(os.environ, **{socket_env: str(socket_path)})
    try:
        subprocess.Popen(
            [sys.executable, "-m", module, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # outlive the launching client
            env=env,
        )
    except OSError:
        return False
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if ping(socket_path):
            return True
        time.sleep(0.05)
    return False
