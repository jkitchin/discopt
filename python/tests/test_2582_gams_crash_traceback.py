"""#2582: a fatal signal in the in-process GAMS link leaves a Python stack.

Three long GAMS solves died of glibc heap-corruption aborts and left only glibc's
one line on stderr, so the native library at fault could not be named. The link
now installs :mod:`faulthandler` before an in-process solve. These tests run the
real ``main()`` in a subprocess (pytest's own faulthandler would otherwise mask
the difference) with the solve replaced by ``os.abort()``. None of this requires
a GAMS installation.
"""

from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGABRT semantics")

_SCRIPT = textwrap.dedent(
    """
    import os, sys, faulthandler
    import discopt.gams.link as link
    import discopt.gams.daemon as daemon

    def solve_that_aborts_2582(control_file, sysdir=None):
        os.abort()

    link.solve_from_control_file = solve_that_aborts_2582
    daemon.solve_via_daemon = lambda *a, **k: 0
    rc = link.main([sys.argv[1]])
    print("ENABLED" if faulthandler.is_enabled() else "DISABLED", rc, flush=True)
    """
)


def _run(tmp_path, no_daemon: str) -> subprocess.CompletedProcess:
    control = tmp_path / "gamscntr.dat"
    control.write_text("")
    env = {"DISCOPT_GAMS_NO_DAEMON": no_daemon, "PATH": "/usr/bin:/bin"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    return subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(control)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_in_process_abort_prints_the_python_stack(tmp_path):
    proc = _run(tmp_path, "1")
    # The handler re-raises: the exit status is still the abort GAMS saw.
    assert proc.returncode == -signal.SIGABRT, proc.stderr
    assert "Fatal Python error: Aborted" in proc.stderr, proc.stderr
    assert "solve_that_aborts_2582" in proc.stderr, proc.stderr


def test_daemon_path_installs_no_handler(tmp_path):
    # The daemon's stderr is /dev/null; the client process solves nothing.
    proc = _run(tmp_path, "0")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["DISABLED", "0"], proc.stdout


def test_no_handler_without_a_stderr_descriptor(monkeypatch):
    import faulthandler

    from discopt.gams import link

    was = faulthandler.is_enabled()
    faulthandler.disable()
    try:
        monkeypatch.setattr(sys, "stderr", io.StringIO())
        assert link._enable_crash_traceback() is False
        assert not faulthandler.is_enabled()
    finally:
        if was:
            faulthandler.enable(file=sys.__stderr__)
