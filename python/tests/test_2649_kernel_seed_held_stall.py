"""#2649: the native seed's multistart stall clock is armed by the point the seed
already holds (``DISCOPT_KERNEL_SEED_STALL_HELD``), and the kernel cutoff OBBT is
skipped when the seed already closes the gap against the probe's root bound
(``DISCOPT_KERNEL_CUTOFF_OBBT_GAP_GATE``).

Measured on maxmineig2 before: ``undercover`` held 0.3955068985 when the
multistart began, the multistart found no point of its own for 8.3 s (so the #2430
stall rule never armed), and the cutoff OBBT then spent 4.5 s on a gap the seed
had already closed.

The multistart tests reuse the #2430 harness: a scripted backend and a fake clock
that each start advances by one second.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt.solvers import NLPResult, SolveStatus

HELD = "DISCOPT_KERNEL_SEED_STALL_HELD"
GATE = "DISCOPT_KERNEL_CUTOFF_OBBT_GAP_GATE"


def _model():
    m = dm.Model()
    x = m.continuous("x", lb=0, ub=1)
    m.minimize((x - 0.3) ** 2)
    return m


def _run(monkeypatch, n_starts, **kw):
    """Every start takes one fake second and returns no usable point (the
    maxmineig2 shape: the multistart never finds a point of its own)."""
    import discopt._relax.primal_heuristics as ph

    clock = [0.0]
    monkeypatch.setattr(ph, "_now", lambda: clock[0])
    calls: list = []

    def backend(ev, x0, options=None):
        calls.append(len(calls))
        clock[0] += 1.0
        return NLPResult(status=SolveStatus.INFEASIBLE, x=None, objective=None)

    stats: dict = {}
    out = ph.continuous_multistart(_model(), n_starts=n_starts, backend=backend, stats=stats, **kw)
    return calls, out, stats


def test_a_held_point_arms_the_clock_at_entry(monkeypatch):
    # Held point armed at t=0, wait max(2, 0) = 2: starts end at t=1, t=2, then stop.
    calls, out, stats = _run(monkeypatch, 10, stall_floor_s=2.0, held_x=np.array([0.31]))
    assert len(calls) == 2
    assert stats == {"held_armed": 1, "stall_stop": 1}
    assert out is None  # the held point is the caller's; nothing new is returned


def test_without_a_held_point_a_fruitless_search_runs_every_start(monkeypatch):
    calls, out, stats = _run(monkeypatch, 10, stall_floor_s=2.0)
    assert len(calls) == 10 and stats == {} and out is None


def test_the_held_point_is_ignored_without_the_stall_floor(monkeypatch):
    calls, _, stats = _run(monkeypatch, 10, held_x=np.array([0.31]))
    assert len(calls) == 10 and stats == {}


@pytest.mark.parametrize(
    "held",
    [np.array([2.0]), np.array([np.nan]), np.array([0.3, 0.3])],
    ids=["outside_box", "nonfinite", "wrong_shape"],
)
def test_an_unverified_held_point_does_not_arm(monkeypatch, held):
    # The held point passes the same feasibility test as a start's point or is
    # not used: x=2 violates the bound x <= 1.
    calls, _, stats = _run(monkeypatch, 10, stall_floor_s=2.0, held_x=held)
    assert len(calls) == 10 and "held_armed" not in stats


def test_an_improvement_on_the_held_point_resets_the_clock(monkeypatch):
    import discopt._relax.primal_heuristics as ph

    clock = [0.0]
    monkeypatch.setattr(ph, "_now", lambda: clock[0])
    xs = [0.9, 0.3001] + [0.9] * 10  # start 1 (t=2) beats the held 0.31

    def backend(ev, x0, options=None):
        i = int(round(clock[0]))
        clock[0] += 1.0
        x = np.array([xs[i]])
        return NLPResult(status=SolveStatus.OPTIMAL, x=x, objective=float(ev.evaluate_objective(x)))

    stats: dict = {}
    out = ph.continuous_multistart(
        _model(),
        n_starts=12,
        backend=backend,
        stats=stats,
        stall_floor_s=2.0,
        held_x=np.array([0.31]),
    )
    # Reset at t=2, wait max(2, 2 - 0) = 2: starts end at t=3, t=4, then stop.
    assert int(round(clock[0])) == 4 and stats == {"held_armed": 1, "stall_stop": 1}
    assert out is not None and out[0][0] == pytest.approx(0.3001)


def test_the_seed_passes_its_held_point_only_with_the_flag(monkeypatch):
    import discopt._relax.primal_heuristics as ph

    seen: list = []

    def spy(*a, **k):
        seen.append(k.get("held_x"))
        return None

    monkeypatch.setattr(ph, "continuous_multistart", spy)
    monkeypatch.setattr(S, "_tuning", lambda: type("T", (), {"deterministic": False})())
    m = _model()
    held = [np.array([0.31])]
    for flag, want in (("1", True), ("0", False)):
        monkeypatch.setenv(HELD, flag)
        seen.clear()
        list(
            S._native_kernel_seed_candidates(
                m, np.zeros(1), np.ones(1), 1, float("inf"), stop_when=None, held=held
            )
        )
        assert len(seen) == 1, "the seed never reached the multistart"
        assert (seen[0] is not None) is want


def test_the_flags_default_on(monkeypatch):
    for flag, fn in (
        (HELD, S._kernel_seed_stall_held_enabled),
        (GATE, S._kernel_cutoff_obbt_gap_gate_enabled),
    ):
        monkeypatch.delenv(flag, raising=False)
        assert fn() is True
        monkeypatch.setenv(flag, "0")
        assert fn() is False


@pytest.mark.usefixtures("other_routes")
def test_a_closed_seed_gap_skips_the_cutoff_obbt_and_still_certifies(monkeypatch):
    # pq_pooling's seed meets the gap against the probe's root bound (measured: the
    # root certifies at 1 node with the pass skipped and with it run, 0.5 s each).
    import warnings

    from test_1983_kernel_cutoff_obbt_slack import PQ_OPTIMUM, pq_pooling

    monkeypatch.delenv(GATE, raising=False)
    monkeypatch.delenv("DISCOPT_KERNEL_CUTOFF_OBBT", raising=False)
    S.KERNEL_CUTOFF_OBBT_STATS.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pq_pooling().solve(max_nodes=2000, time_limit=120)
    st = S.KERNEL_CUTOFF_OBBT_STATS
    assert st["gap_closed_skip"] == 1 and st["fired"] == 0, dict(st)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(PQ_OPTIMUM, rel=1e-8)
    assert r.bound >= r.objective - 1e-6  # maximize: the bound is an upper bound
    assert r.node_count <= 5
