"""A warm daemon solves with the flags of the client that asked, and a GAMS solve it
serves is bounded by the job's ``reslim``.

Before: a daemon kept the environment of the client that spawned it, and a request
carried no environment, so a client that set ``DISCOPT_SPATIAL_CRATE=0`` (a switch
since removed) against a running daemon was solved on the crate anyway (measured on
main ``a0517ce52``: route ``rust-spatial: discopt-solver`` with the flag set,
``native-spatial`` only after the daemon was restarted). And the GAMS client waited on
the daemon without a bound, so a solve wedged in native code hung its own job and every
job queued behind it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

import pytest
from discopt import _daemon_core as core

pytestmark = pytest.mark.unit


@pytest.fixture
def sock():
    # AF_UNIX paths are short; pytest's tmp_path can exceed the limit.
    with tempfile.TemporaryDirectory(prefix="dd") as d:
        yield Path(d) / "s.sock"


def _start(server) -> threading.Thread:
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    for _ in range(200):
        if core.ping(server.socket_path):
            break
        time.sleep(0.01)
    return t


# ── the handshake version carries the solver flags ───────────────────────────
def test_version_is_the_fingerprint_without_solver_flags():
    assert core.current_version({}) == core._FINGERPRINT
    assert core.current_version({"HOME": "/x", "PATH": "/bin"}) == core._FINGERPRINT


@pytest.mark.parametrize(
    "name", ["DISCOPT_DETERMINISTIC", "POUNCE_NL_PARALLEL_EVAL", "RAYON_NUM_THREADS"]
)
def test_a_solver_flag_changes_the_version(name):
    base = core.current_version({})
    on = core.current_version({name: "1"})
    off = core.current_version({name: "0"})
    assert len({base, on, off}) == 3
    assert on == core.current_version({name: "1"})  # deterministic


@pytest.mark.parametrize(
    "name",
    [
        "DISCOPT_SOLVE_SOCKET",
        "DISCOPT_GAMS_SOCKET",
        "DISCOPT_GAMS_NO_DAEMON",
        "DISCOPT_SOLVE_MAX_SOLVES",
        "DISCOPT_GAMS_BENCHMARK",
    ],
)
def test_a_daemon_setting_does_not_change_the_version(name):
    # spawn_daemon sets the socket variable in the child only; counting it would
    # make every client evict every daemon it spawned.
    flags = {"DISCOPT_DETERMINISTIC": "0"}
    assert core.current_version({**flags, name: "/x"}) == core.current_version(flags)


def test_the_version_is_read_at_each_call(monkeypatch):
    monkeypatch.delenv("DISCOPT_DETERMINISTIC", raising=False)
    before = core.current_version()
    monkeypatch.setenv("DISCOPT_DETERMINISTIC", "0")
    assert core.current_version() != before


def test_a_server_stamps_its_own_environment(monkeypatch, sock):
    monkeypatch.setenv("DISCOPT_DETERMINISTIC", "0")
    srv = core.DaemonServer(sock, lambda req: {"ok": True}, env_prefix="DISCOPT_SOLVE")
    assert srv.version == core.current_version()
    assert srv.version != core.current_version({})


# ── end to end: the client's flag decides the route ──────────────────────────
_NL_MODEL = """
import discopt.modeling as dm, sys
m = dm.Model("p")
x = m.continuous("x", lb=0, ub=3)
y = m.continuous("y", lb=0, ub=3)
m.subject_to(x + 2 * y <= 4)
m.maximize(x + y)
m.to_nl(sys.argv[1])
"""


@pytest.mark.requires_highs
def test_a_running_daemon_solves_with_the_clients_flags(monkeypatch, sock):
    """The regression: a daemon spawned without the flag, then a client with
    ``DISCOPT_LP_ENGINE=highs``, which sends an LP to HiGHS instead of the Rust solver. The
    reply must come from a daemon (not the in-process fallback) and show the route the
    flag asks for. (The flag was ``DISCOPT_SPATIAL_CRATE=0``, since removed, and then
    ``DISCOPT_DETERMINISTIC=1``, which the crate honours since #2972.)"""
    from discopt import daemon

    nl = sock.parent / "p.nl"
    subprocess.run([sys.executable, "-c", _NL_MODEL, str(nl)], check=True, timeout=120)
    monkeypatch.setenv("DISCOPT_SOLVE_SOCKET", str(sock))
    for name in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_BACKEND", "DISCOPT_LP_MILP_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    routes = {}
    try:
        for flag in (None, "highs"):
            if flag is not None:
                monkeypatch.setenv("DISCOPT_LP_ENGINE", flag)
            reply = daemon.solve_via_daemon(str(nl), {"time_limit": 30.0}, socket_path=sock)
            assert reply is not None and reply.get("ok"), reply  # served by a daemon
            res = reply["result"]
            assert res["status"] == "optimal"
            assert res["objective"] == pytest.approx(3.5, abs=1e-6)
            routes[flag] = res["algorithm_route"]
            assert core.ping(sock)["version"] == core.current_version()
    finally:
        daemon.stop_daemon(sock)
    assert len(routes) == 2
    assert routes[None].startswith("rust-lp"), routes  # the crate, by default
    assert routes["highs"].startswith("highs-lp"), routes  # the flag was honoured


# ── a stale request is refused, and the client respawns ──────────────────────
def test_the_solve_client_retries_after_a_stale_refusal(monkeypatch, sock):
    from discopt import daemon

    called = []
    srv = core.DaemonServer(
        sock,
        lambda req: called.append(req) or {"ok": True},
        env_prefix="DISCOPT_SOLVE",
        version="9.9.9",
    )
    t = _start(srv)
    # Lose the race: the pre-check sees a current daemon, the request finds a stale one.
    real = daemon._request
    monkeypatch.setattr(
        daemon,
        "_request",
        lambda p, payload, **k: {"ok": True, "version": core.current_version()}
        if payload.get("cmd") == "ping"
        else real(p, payload, **k),
    )
    spawns = []
    monkeypatch.setattr(daemon, "spawn_daemon", lambda *a, **k: spawns.append(1) or False)
    assert daemon.solve_via_daemon("x.nl", {"time_limit": 1.0}, socket_path=sock) is None
    t.join(timeout=5)
    assert not t.is_alive()  # the stale daemon stopped
    assert called == []  # and did not solve with its own flags
    assert spawns == [1]  # the client tried a fresh one


# ── cleanup leaves a successor's socket alone ────────────────────────────────
def test_cleanup_keeps_a_successors_socket_and_pid(sock):
    srv = core.DaemonServer(sock, lambda req: {"ok": True}, env_prefix="DISCOPT_SOLVE")
    srv._bind()
    # A successor bound the path and wrote its pid before this daemon cleaned up.
    srv._sock.close()
    os.unlink(sock)
    time.sleep(0.05)  # a successor binds later than this; ctime has a coarse clock
    sock.write_text("successor")
    core._pid_path(sock).write_text("1")
    srv._sock = None
    srv._cleanup()
    assert sock.exists() and core._pid_path(sock).read_text() == "1"


def test_cleanup_keeps_a_successors_socket_bound_before_its_pid(sock):
    srv = core.DaemonServer(sock, lambda req: {"ok": True}, env_prefix="DISCOPT_SOLVE")
    srv._bind()
    srv._sock.close()
    os.unlink(sock)
    time.sleep(0.05)  # a successor binds later than this; ctime has a coarse clock
    sock.write_text("successor")  # bound, its pid not written yet
    srv._sock = None
    srv._cleanup()
    assert sock.exists()  # not the file this daemon bound
    assert not core._pid_path(sock).exists()  # this daemon's pid file goes


def test_cleanup_removes_its_own_files(sock):
    srv = core.DaemonServer(sock, lambda req: {"ok": True}, env_prefix="DISCOPT_SOLVE")
    srv._bind()
    srv._cleanup()
    assert not sock.exists() and not core._pid_path(sock).exists()


# ── a GAMS solve in the daemon is bounded by its reslim ──────────────────────
def test_arm_solve_deadline_is_a_no_op_outside_a_daemon():
    assert core._REQUEST_WATCHDOGS is None
    assert core.arm_solve_deadline(0.01) is False
    time.sleep(0.05)  # had it armed, this process would be dead


def test_the_link_arms_reslim_plus_grace(monkeypatch):
    from discopt.gams import link

    armed = []

    class _FakeWD:
        def __init__(self, deadline):
            self.deadline = deadline
            self.pid = 12345

        def __enter__(self):
            armed.append(self.deadline)
            return self

    monkeypatch.setattr(core, "_DeadlineWatchdog", _FakeWD)
    monkeypatch.setattr(core, "_REQUEST_WATCHDOGS", [])
    assert link._arm_daemon_deadline(60.0) is True
    assert armed == [60.0 + link.DAEMON_DEADLINE_GRACE]
    # GAMS's default reslim (1e10) is "no limit": nothing to arm.
    assert link._arm_daemon_deadline(1e10) is False
    assert armed == [60.0 + link.DAEMON_DEADLINE_GRACE]
    monkeypatch.setattr(core, "_REQUEST_WATCHDOGS", None)
    assert link._arm_daemon_deadline(60.0) is False  # in-process: never


def test_the_request_cancels_the_watchdogs_a_solve_armed(sock):
    pids = []

    def solve(req):
        assert core.arm_solve_deadline(60.0) is True
        pids.extend(wd.pid for wd in core._REQUEST_WATCHDOGS)
        return {"ok": True}

    srv = core.DaemonServer(sock, solve, env_prefix="DISCOPT_SOLVE")
    t = _start(srv)
    try:
        reply = core.request(sock, {"cmd": "solve", "version": srv.version})
        assert reply == {"ok": True}
        assert core._REQUEST_WATCHDOGS is None
        assert len(pids) == 1
        time.sleep(0.1)
        assert not core._pid_alive(pids[0])  # cancelled (killed and reaped)
    finally:
        core.stop_daemon(sock)
        t.join(timeout=5)


_WEDGED_GAMS_DAEMON = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from discopt import _daemon_core as core
    from discopt.gams import daemon as d

    def wedged(cf, sysdir=None):
        core.arm_solve_deadline(0.5)  # what the link does with reslim + grace
        time.sleep(60)  # a solve wedged in native code
        return 0

    d.DaemonServer(socket_path=Path(sys.argv[1]), solve_fn=wedged).serve_forever()
    """
)


def test_a_wedged_gams_solve_is_killed_and_the_client_falls_back(monkeypatch, sock, capsys):
    """The daemon runs in its own process: its watchdog SIGKILLs it. The client must
    return ``None`` (the link then solves in-process) within the deadline, not hang
    and not run the solve again in a new daemon."""
    from discopt.gams import daemon as d

    proc = subprocess.Popen([sys.executable, "-c", _WEDGED_GAMS_DAEMON, str(sock)])
    try:
        for _ in range(600):
            if d.ping(sock):
                break
            time.sleep(0.05)
        info = d.ping(sock)
        assert info is not None, "the test daemon did not start"
        monkeypatch.setattr(d, "current_version", lambda: info["version"])
        spawns = []
        monkeypatch.setattr(d, "spawn_daemon", lambda *a, **k: spawns.append(1) or False)
        t0 = time.monotonic()
        assert d.solve_via_daemon("x", socket_path=sock) is None
        assert time.monotonic() - t0 < 20.0  # killed at ~0.5 s, not after 60 s
        assert proc.wait(timeout=10) == -9  # by the watchdog
        assert spawns == []  # not retried in a new daemon
        assert "died during the solve" in capsys.readouterr().err
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
