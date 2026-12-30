"""#2766: time inside HiGHS is native time, reported as ``highs_time``.

HiGHS is native C++, but no ``Highs.run`` call was charged to a ``_timing`` bucket,
so all of it was reported as ``python_time`` with ``rust_time = 0``. Measured before
the fix on an 800 x 20,000 LP stopped at a 30 s limit: 21.5 s inside ``Highs.run``,
``rust_time = 0.000``, ``python_time = 30.271``.

``highs_time`` is a subset of ``rust_time`` (all native time), disjoint from
``pounce_time``, like POUNCE's own bucket.
"""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _optional_highs, _timing

pytestmark = [pytest.mark.smoke, pytest.mark.requires_highs]

highspy = pytest.importorskip("highspy")

PKG = Path(_optional_highs.__file__).parent

#: Zero-argument ``.run()`` / ``.presolve()`` calls in HiGHS-using modules that are
#: not HiGHS objects. Keyed by (path relative to the package, unparsed call).
NOT_HIGHS = {
    ("cli.py", "server.run()"),
    ("solver.py", "alg.run()"),
}


def test_every_highs_run_goes_through_a_charged_helper():
    """A bare ``h.run()`` / ``h.presolve()`` is uncharged: route it through
    ``_optional_highs.run_highs`` / ``run_checked`` / ``presolve_highs``."""
    scanned = 0
    bare = []
    for path in sorted(PKG.rglob("*.py")):
        if path.name == "_optional_highs.py":
            continue
        src = path.read_text()
        if "highspy" not in src and "require_highspy" not in src:
            continue
        scanned += 1
        for node in ast.walk(ast.parse(src)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("run", "presolve")
                and not node.args
                and not node.keywords
            ):
                key = (str(path.relative_to(PKG)), ast.unparse(node))
                if key not in NOT_HIGHS:
                    bare.append(f"{key[0]}:{node.lineno}: {key[1]}")
    assert scanned >= 10, f"the scan found only {scanned} HiGHS-using modules"
    assert not bare, "uncharged HiGHS calls:\n" + "\n".join(bare)


def test_run_checked_bills_a_callback_to_python_not_highs():
    class _FakeHighs:
        def __init__(self):
            self.cb = None

        def run(self):
            time.sleep(0.02)
            self.cb()
            return "ok"

        def getLp(self):
            return highspy.HighsLp()

    h = _FakeHighs()

    def _slow():
        time.sleep(0.1)

    h.cb = _optional_highs.wrap_callback(h, _slow)
    before = _timing.snapshot()
    assert _optional_highs.run_checked(h) == "ok"
    spent = _timing.since(before)
    assert spent["highs"] >= 0.02
    assert spent["highs"] < 0.09, f"the callback's sleep was billed to HiGHS: {spent}"


def _spy_run(monkeypatch):
    """Time inside ``Highs.run`` on the calling thread.

    Runs on other threads are left out: the HiGHS MILP route's presolve cross-check
    runs on its own ``discopt-highs-cross`` thread, concurrently with the main solve,
    so its time is not part of the caller's wall and is not in ``highs_time``.
    """
    spy = {"calls": 0, "seconds": 0.0}
    real = highspy.Highs.run
    caller = threading.get_ident()

    def _run(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return real(self, *args, **kwargs)
        finally:
            if threading.get_ident() == caller:
                spy["calls"] += 1
                spy["seconds"] += time.perf_counter() - t0

    monkeypatch.setattr(highspy.Highs, "run", _run)
    return spy


def _check(r, spy):
    assert spy["calls"] >= 1, "the probe never saw a Highs.run call"
    assert r.highs_time > 0.0
    # The spy's wall bounds the charged self time from above, and nothing in these
    # solves calls back into Python during the run.
    assert r.highs_time >= 0.99 * spy["seconds"]
    assert r.pounce_time + r.highs_time <= r.rust_time + 1e-12
    assert abs(r.rust_time + r.python_time - r.wall_time) <= 1e-9


def test_highs_lp_route_reports_highs_time(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
    spy = _spy_run(monkeypatch)
    rng = np.random.default_rng(0)
    m = dm.Model("lp")
    x = m.continuous("x", shape=(2000,), lb=0, ub=1)
    m.subject_to((rng.random((200, 2000)) < 0.05).astype(float) @ x >= 1)
    m.minimize(rng.uniform(1, 2, 2000) @ x)
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    assert r.algorithm_route.startswith("highs-lp")
    _check(r, spy)


def test_highs_milp_route_reports_highs_time(monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
    spy = _spy_run(monkeypatch)
    rng = np.random.default_rng(1)
    m = dm.Model("milp")
    y = m.binary("y", shape=(60,))
    m.subject_to((rng.random((30, 60)) < 0.2).astype(float) @ y >= 1)
    m.minimize(rng.uniform(1, 2, 60) @ y)
    r = m.solve(time_limit=60)
    assert r.status == "optimal"
    _check(r, spy)
