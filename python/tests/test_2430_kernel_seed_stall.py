"""#2430: ``DISCOPT_KERNEL_SEED_STALL`` -- the native seed's continuous multistart
ends once it stops improving, so the kernel tree gets the rest of the seed window.

Measured before the flag: on orth_d3m6 the multistart reached 0.7071068 1.7 s in
and ran 4.8 s more for gains below 1e-7 relative, while the root bound (0) never
let the #2421 root-probe stop fire.

The multistart tests drive ``continuous_multistart`` with a scripted backend and a
fake clock (``primal_heuristics._now``) that each start advances by one second, so
the stop is checked deterministically.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest

FLAG = "DISCOPT_KERNEL_SEED_STALL"


def _run(monkeypatch, xs_by_start, **kw):
    """Run the multistart on ``min (x - 0.3)**2`` with start ``i`` returning
    ``xs_by_start[i]`` and taking one fake second. Returns (calls, result, stats)."""
    import discopt._relax.primal_heuristics as ph
    from discopt.solvers import NLPResult, SolveStatus

    clock = [0.0]
    monkeypatch.setattr(ph, "_now", lambda: clock[0])
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize((x - 0.3) ** 2)
    calls: list = []

    def backend(ev, x0, options=None):
        i = len(calls)
        calls.append(i)
        clock[0] += 1.0
        xs = np.array([xs_by_start[i]])
        return NLPResult(
            status=SolveStatus.OPTIMAL, x=xs, objective=float(ev.evaluate_objective(xs))
        )

    stats: dict = {}
    out = ph.continuous_multistart(m, n_starts=len(xs_by_start), backend=backend, stats=stats, **kw)
    return calls, out, stats


def test_the_stall_stop_ends_the_multistart_after_its_floor(monkeypatch):
    # Start 0 ends at t=1 with the only improvement; the wait is max(2, 1 - 0) = 2,
    # so starts 1 and 2 (ending at t=2, t=3) run and start 3 does not begin.
    xs = [0.5] + [0.9] * 9
    calls, out, stats = _run(monkeypatch, xs, stall_floor_s=2.0)
    assert len(calls) == 3
    assert stats == {"stall_stop": 1}
    assert out is not None and out[0][0] == pytest.approx(0.5)


def test_without_the_floor_every_start_runs(monkeypatch):
    xs = [0.5] + [0.9] * 9
    calls, out, stats = _run(monkeypatch, xs)
    assert len(calls) == 10 and stats == {}
    assert out[0][0] == pytest.approx(0.5)


def test_a_late_improvement_waits_as_long_as_it_took(monkeypatch):
    # Improvements at t=1 (x=0.6) and t=3 (x=0.4): the wait after t=3 is
    # max(2, 3 - 0) = 3, so start 5 still begins (now = 5 < 6) and finds x=0.31 at
    # t=6. A fixed 2 s wait would have stopped at t=5 and kept x=0.4.
    xs = [0.6, 0.9, 0.4, 0.9, 0.9, 0.31] + [0.9] * 10
    calls, out, stats = _run(monkeypatch, xs, stall_floor_s=2.0)
    assert out[0][0] == pytest.approx(0.31)
    # After t=6 the wait is max(2, 6) = 6: starts end at t=7..12, then the stop.
    assert len(calls) == 12 and stats == {"stall_stop": 1}


def test_a_gain_below_the_tolerance_keeps_the_point_but_not_the_clock(monkeypatch):
    # Start 0 (t=1) is the real improvement. Start 1 (t=2) improves the objective by
    # about 1e-12, below stall_rtol: its point is kept, the stop still comes at t=3.
    xs = [0.5, 0.5 - 2.5e-12] + [0.9] * 8
    calls, out, stats = _run(monkeypatch, xs, stall_floor_s=2.0)
    assert len(calls) == 3 and stats == {"stall_stop": 1}
    assert out[0][0] == pytest.approx(0.5 - 2.5e-12, abs=0)


def test_the_flag_defaults_off(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert S._kernel_seed_stall_enabled() is False
    monkeypatch.setenv(FLAG, "1")
    assert S._kernel_seed_stall_enabled() is True
    monkeypatch.setenv(FLAG, "0")
    assert S._kernel_seed_stall_enabled() is False


def _seed_floor(monkeypatch, deterministic: bool):
    """The ``stall_floor_s`` the native seed hands the multistart."""
    import discopt._relax.primal_heuristics as ph

    seen: list = []

    def spy(*a, **k):
        seen.append(k.get("stall_floor_s"))
        return None

    monkeypatch.setattr(ph, "continuous_multistart", spy)
    monkeypatch.setattr(S, "_tuning", lambda: type("T", (), {"deterministic": deterministic})())
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize((x - 0.3) ** 2)
    list(
        S._native_kernel_seed_candidates(
            m, np.zeros(1), np.ones(1), 1, float("inf"), stop_when=None
        )
    )
    assert len(seen) == 1, "the seed never reached the multistart"
    return seen[0]


def test_the_seed_arms_the_stop_only_with_the_flag(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    assert _seed_floor(monkeypatch, deterministic=False) == S._KERNEL_SEED_STALL_FLOOR_S
    monkeypatch.setenv(FLAG, "0")
    assert _seed_floor(monkeypatch, deterministic=False) is None


def test_the_seed_never_arms_the_stop_under_deterministic(monkeypatch):
    monkeypatch.setenv(FLAG, "1")
    assert _seed_floor(monkeypatch, deterministic=True) is None
