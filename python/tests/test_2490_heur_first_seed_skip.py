"""#2490: a heuristics-first phase that found nothing does not repeat its failures.

The #2469 phase runs undercover and the nonconvex pump on the model as stated; when it
finds no point, the native kernel's seed used to run both again before its LP
feasibility pump. On 4stufen at 30 s the phase's pump ran 7.2 s to its limit, the
seed's ran its full 3 s, and the LP pump that finds the point with the phase off got
1.4 s instead of 3.7 s. ``_heur_first_spent`` tells the seed which heuristics the
failed phase already ran out.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt import heuristics as H


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    """The #2471 pass runs first and, when it finds a point, the phase does not run."""
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")


def _small_minlp():
    m = dm.Model("hf2490")
    x = m.continuous("x", shape=(3,), lb=0.0, ub=4.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x[0] * x[1] + y >= 2.0)
    m.subject_to(x[2] ** 2 + x[0] <= 6.0)
    m.minimize((x[0] - 1.0) ** 2 + x[1] * x[2] + y)
    return m


def test_spent_rules(monkeypatch):
    import discopt.solver as S

    m, other = _small_minlp(), _small_minlp()
    outcomes = {
        "undercover": ("not_found", 0.02),
        "nonconvex_pump": ("time_limit", 7.0),
        "subnlp": ("time_limit", 0.5),
        "round_and_fix": ("declined", 0.0),
    }
    tok = S._HEUR_FIRST_OUTCOMES.set((m, outcomes))
    try:
        monkeypatch.setenv("DISCOPT_HEUR_FIRST_SEED_SKIP", "1")
        executed = 0
        for name, cap, want in (
            ("undercover", 3.0, True),  # ran to its own end with no point
            ("nonconvex_pump", 3.0, True),  # ran longer than the seed would
            ("nonconvex_pump", 8.0, False),  # the seed would run it longer
            ("subnlp", 3.0, False),  # cut short by the phase: the seed's run is new work
            ("round_and_fix", 3.0, False),  # declined is not a failure
            ("nlp_diving", 3.0, False),  # the phase never ran it
        ):
            assert S._heur_first_spent(m, name, cap) is want, (name, cap)
            executed += 1
        assert executed == 6
        assert not S._heur_first_spent(other, "undercover", 3.0), "another model's phase"
        monkeypatch.setenv("DISCOPT_HEUR_FIRST_SEED_SKIP", "0")
        assert not S._heur_first_spent(m, "undercover", 3.0), "the opt-out"
    finally:
        S._HEUR_FIRST_OUTCOMES.reset(tok)
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_SEED_SKIP", "1")
    assert not S._heur_first_spent(m, "undercover", 3.0), "no phase in progress"


def _failing(name):
    def fn(model, **kw):
        return H.HeuristicResult(name, "not_found", reason="stub (#2490 test)", stats={})

    return fn


@pytest.mark.parametrize("skip", ["0", "1"])
def test_failed_phase_outcomes_reach_the_seed(monkeypatch, skip):
    """The phase's heuristics all fail (stubbed); the seed then skips undercover and
    the nonconvex pump only with the flag on, and the solve certifies the same
    optimum either way."""
    import discopt.solver as S

    for name in ("subnlp", "linear_rounding", "undercover", "nonconvex_pump", "round_and_fix"):
        monkeypatch.setattr(H, name, _failing(name))
    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_SEED_SKIP", skip)
    # Linear-shift repair attains the root bound on this model and would end the
    # seed before undercover; off in both solves so the seed reaches the two skips.
    off = {"linear_shift_repair": False}
    S.HEUR_FIRST_STATS.clear()
    ref = _small_minlp().solve(time_limit=60, heuristics={**off, "undercover": False})
    S.HEUR_FIRST_STATS.clear()
    r = _small_minlp().solve(time_limit=60, heuristics=off)
    assert S.HEUR_FIRST_STATS["nonconvex_pump:not_found"] == 1, dict(S.HEUR_FIRST_STATS)
    skipped = {k for k in S.HEUR_FIRST_STATS if k.startswith("seed_skip:")}
    if skip == "1":
        assert skipped == {"seed_skip:undercover", "seed_skip:nonconvex_pump"}
    else:
        assert not skipped
    assert "Python tree" not in (r.algorithm_route or "")
    assert r.status == ref.status == "optimal"
    assert r.objective == pytest.approx(ref.objective, rel=1e-6, abs=1e-6)
    assert S._HEUR_FIRST_OUTCOMES.get() is None, "scoped to the solve"


def test_phase_with_a_point_hands_no_outcomes(monkeypatch):
    """When the phase finds a point the seed runs as before: nothing is skipped."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_SEED_SKIP", "1")
    S.HEUR_FIRST_STATS.clear()
    _small_minlp().solve(time_limit=60)
    assert any(k.endswith(":found") for k in S.HEUR_FIRST_STATS), dict(S.HEUR_FIRST_STATS)
    assert not any(k.startswith("seed_skip:") for k in S.HEUR_FIRST_STATS)


def test_phase_records_walls():
    import discopt.solver as S

    S.HEUR_FIRST_WALLS.clear()
    outcomes: dict = {}
    S._heur_first_point(_small_minlp(), 30.0, None, outcomes)
    assert outcomes, "the phase recorded nothing"
    for name, (status, wall) in outcomes.items():
        assert status in H.STATUSES and wall >= 0.0
        assert S.HEUR_FIRST_WALLS[name] >= wall - 1e-9
