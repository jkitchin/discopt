"""The root McCormick probe keeps the relaxer when it times out with no verdict.

The spatial path's root probe decides whether the McCormick LP relaxer is the bound
source for the whole solve, under a wall-clock grant of ``max(0.1*time_limit, 2 s)``.
A probe that spent its grant and came back with no bound dropped the relaxer exactly
as one that proved it useless. Measured on MINLPLib demo7 at ``time_limit=20``: idle,
the probe takes 0.27 s and the solve certifies in 3 nodes; under load it takes
2.2-2.7 s, returns ``uncertified``, the relaxer is dropped and the bound stays at
-5.3e6 after ~400 nodes. ``DISCOPT_ROOT_PROBE_KEEP_ON_TIMEOUT`` (default ON) keeps
the relaxer in that case.

The test makes the probe time out deterministically: the first ``solve_at_node``
call sleeps past its grant and reports ``uncertified``. With the flag on the
relaxer is kept (later calls happen and the solve certifies the known optimum);
with ``=0`` it is dropped after that one call.
"""

from __future__ import annotations

import time
from pathlib import Path

import discopt.solver as S
import pytest
from discopt._relax.mccormick_lp import MccormickLPRelaxer, MccormickLPResult
from discopt.modeling.core import from_nl

HAVERLY = Path(__file__).parent / "data" / "minlplib_nl" / "haverly.nl"
HAVERLY_OPT = -400.0


def _solve(monkeypatch, flag: str, time_limit: float):
    monkeypatch.setenv("DISCOPT_ROOT_PROBE_KEEP_ON_TIMEOUT", flag)
    # The probe under test belongs to the Python spatial tree.
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    orig = MccormickLPRelaxer.solve_at_node
    calls: list[float] = []

    def probe_times_out(self, lb, ub, *args, **kwargs):
        calls.append(float(kwargs.get("time_limit") or 0.0))
        if len(calls) == 1:
            time.sleep(float(kwargs["time_limit"]) + 0.05)
            return MccormickLPResult(status="uncertified", lower_bound=None)
        return orig(self, lb, ub, *args, **kwargs)

    monkeypatch.setattr(MccormickLPRelaxer, "solve_at_node", probe_times_out)
    before = S.ROOT_PROBE_TIMEOUT_STATS["kept"]
    r = from_nl(str(HAVERLY)).solve(time_limit=time_limit)
    return r, calls, S.ROOT_PROBE_TIMEOUT_STATS["kept"] - before


@pytest.mark.usefixtures("python_routes")
def test_timed_out_probe_keeps_the_relaxer(monkeypatch):
    r, calls, kept = _solve(monkeypatch, "1", 30)
    assert kept == 1
    assert len(calls) > 1  # the relaxer served the root pool / node LPs
    assert r.status == "optimal"
    assert r.objective == pytest.approx(HAVERLY_OPT, abs=1e-4)
    assert r.bound <= HAVERLY_OPT + 1e-6


@pytest.mark.usefixtures("python_routes")
def test_opt_out_drops_the_relaxer(monkeypatch):
    # Without the relaxer haverly does not certify, so the solve runs to its wall
    # limit; this arm only checks that the relaxer was dropped and the bound is sound.
    r, calls, kept = _solve(monkeypatch, "0", 5)
    assert kept == 0
    assert len(calls) == 1  # dropped after the probe: no further relaxer solve
    assert r.objective is None or r.bound is None or r.bound <= HAVERLY_OPT + 1e-6
