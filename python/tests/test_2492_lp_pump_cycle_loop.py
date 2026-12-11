"""#2492: the LP feasibility pump's SCIP-style rounding loop (``DISCOPT_LP_PUMP_CYCLE_LOOP``).

The loop is driven here through stub ``project`` / ``complete`` callables, so each
test pins one rule of :func:`discopt._relax.lp_feasibility_pump._cycle_loop` without
an LP or an NLP:

* an integral projection is completed, with its rounding unperturbed, even when the
  same rounding was produced before (the #2436 loop perturbed such a target first and
  completed the perturbed assignment: on ``waterno2_09`` every distance-0 sub-NLP it
  ran was refuted by an integer-only row for that reason);
* a failed integral projection restarts the pump instead of ending it;
* a 1-cycle flips fractional columns only, never an integral one (SCIP's
  ``handle1Cycle``);
* the pump stops after ``_MAX_STALL`` rounds without fewer fractional columns
  (SCIP's ``maxstallloops``): without it the loop ran all 2000 rounds on ``nvs02``,
  ``nvs14`` and ``tls2`` (4.6-5.0 s, no integral projection) and, scheduled first in
  the heuristics-first phase, added about 4 s to their certified solves;
* an LP solution with no fractional integer column is not pumped (SCIP);
* the flag defaults to ON (graduated on its section 5 panel) and selects the loop.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt._relax import lp_feasibility_pump as lpfp


def _targets_from_costs(c: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """The 0/1 target a distance objective encodes: +1 pulls to 0, -1 pulls to 1."""
    return np.where(c[idx] > 0, 0.0, 1.0)


def _run(points, *, completes=None, max_rounds=10, n_int=4, seed=0, lb=None, ub=None):
    """Drive ``_cycle_loop`` over binaries ``0..n_int-1``; ``points`` gives each
    projection in turn (the last repeats). Returns (yielded, completed targets,
    projected targets, stats)."""
    idx = np.arange(n_int)
    lb = np.zeros(n_int) if lb is None else np.asarray(lb, dtype=np.float64)
    ub = np.ones(n_int) if ub is None else np.asarray(ub, dtype=np.float64)
    seq = [np.asarray(p, dtype=np.float64) for p in points]
    projected: list[np.ndarray] = []
    completed: list[np.ndarray] = []

    def project(c):
        projected.append(_targets_from_costs(c, idx))
        return seq[min(len(projected), len(seq) - 1)].copy()

    def complete(x_proj, target):
        completed.append(target.copy())
        if completes is not None and completes(target):
            return np.asarray(target, dtype=np.float64)
        return None

    st: dict = {}
    out = list(
        lpfp._cycle_loop(
            seq[0].copy(),
            idx,
            lb,
            ub,
            n_int,
            float("inf"),
            max_rounds,
            seed,
            project,
            complete,
            st,
        )
    )
    return out, completed, projected, st


def test_integral_projection_is_completed_unperturbed():
    x = [1.0, 0.0, 1.0, 0.0]
    out, completed, _, _ = _run([x], completes=lambda t: True, max_rounds=3)
    assert completed, "the integral projection was never completed"
    np.testing.assert_array_equal(completed[0], x)
    assert len(out) >= 1


def test_seen_integral_rounding_is_still_completed_once():
    # The pump first projects fractionally to a point whose rounding is r, then onto
    # r itself (integral). The #2436 loop flagged r as seen and perturbed it before
    # the sub-NLP; this loop completes r itself.
    r = [1.0, 0.0, 1.0, 0.0]
    frac = [0.9, 0.1, 0.8, 0.2]  # rounds to r, distance 0.6
    out, completed, _, _ = _run([frac, r], max_rounds=4)
    assert any(np.array_equal(t, r) for t in completed), completed
    # Each distinct integral assignment is completed at most once.
    keys = [t.tobytes() for t in completed]
    assert len(keys) == len(set(keys))


def test_failed_integral_projection_restarts():
    x = [1.0, 0.0, 1.0, 0.0]
    out, completed, projected, st = _run([x], completes=lambda t: False, max_rounds=5)
    assert out == []
    assert st.get("restarts", 0) >= 1
    # After the restart the next projection's target differs from the failed one.
    assert any(not np.array_equal(p, x) for p in projected)


def test_restart_flips_only_movable_columns():
    # Review of #2496: a restart that drew a fixed column flipped it and clipped it
    # back, so fewer columns changed than were drawn. With 35 of 40 binaries fixed at
    # 0, a restart now flips all 5 free ones (it draws at least _FLIPS[0] = 10).
    n, n_fixed = 40, 35
    ub = np.ones(n)
    ub[:n_fixed] = 0.0
    _, _, projected, st = _run(
        [np.zeros(n)], completes=lambda t: False, max_rounds=3, n_int=n, ub=ub
    )
    assert st.get("restarts", 0) >= 1
    np.testing.assert_array_equal(projected[0][n_fixed:], np.ones(n - n_fixed))


def test_one_cycle_flips_fractional_columns_only():
    # Columns 0-2 integral, column 3 fractional; the projection never moves, so the
    # second round is a 1-cycle. Only column 3 may change in the flipped target.
    x = [1.0, 0.0, 1.0, 0.3]
    _, _, projected, st = _run([x], max_rounds=3, n_int=4)
    assert st.get("one_cycles", 0) >= 1
    for p in projected:
        np.testing.assert_array_equal(p[:3], [1.0, 0.0, 1.0])
    assert any(p[3] == 1.0 for p in projected), "the fractional column was never flipped"


def test_stall_stops_the_pump():
    # Every projection has the same two fractional columns: the fewest-fractional
    # count never drops after the first round, so the pump ends at the stall limit.
    x = [0.4, 0.6, 1.0, 0.0]
    out, completed, projected, st = _run([x], max_rounds=1000)
    assert out == [] and completed == []
    assert st.get("stalled") == 1
    assert len(projected) == lpfp._MAX_STALL


def test_progress_resets_the_stall_count():
    # Fractional counts 3, 2, 1, then stuck at 1: the stall count starts at the
    # last improvement, so the pump runs _MAX_STALL rounds past it.
    pts = [[0.4, 0.4, 0.4, 0.0], [0.4, 0.4, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0]]
    _, _, projected, st = _run(pts, max_rounds=1000)
    assert st.get("stalled") == 1
    assert len(projected) == 2 + lpfp._MAX_STALL


def test_integral_lp_solution_is_not_pumped():
    # SCIP's rule: no fractional integer column in the LP solution, no pump.
    idx = np.arange(3)
    lb, ub = np.zeros(4), np.array([1.0, 1.0, 3.0, 5.0])
    assert not lpfp._has_fractional(np.array([1.0, 0.0, 2.0, 0.3]), idx, lb, ub)
    assert lpfp._has_fractional(np.array([1.0, 0.4, 2.0, 0.0]), idx, lb, ub)
    # A rounding outside the box is measured from the clipped rounding.
    assert lpfp._has_fractional(np.array([1.0, 0.0, 3.4, 0.0]), idx, lb, ub)


def test_flag_default_on_and_selects_the_loop(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_PUMP_CYCLE_LOOP", raising=False)
    assert lpfp.lp_pump_cycle_loop_enabled() is True
    monkeypatch.setenv("DISCOPT_LP_PUMP_CYCLE_LOOP", "1")
    assert lpfp.lp_pump_cycle_loop_enabled() is True
    monkeypatch.setenv("DISCOPT_LP_PUMP_CYCLE_LOOP", "0")
    assert lpfp.lp_pump_cycle_loop_enabled() is False


@pytest.mark.parametrize("flag", ["0", "1"])
def test_pump_end_to_end_point_verifies(monkeypatch, flag):
    """Both loops on a small nonconvex MINLP; whatever either yields verifies. The
    cycle loop must find a point. The #2436 loop finds none here: its projection stays
    at one point with two fractional binaries, its 1-cycle flips integral columns too,
    and its four sub-NLPs run on those non-integral roundings (refuted or locally
    infeasible); measured, 200 rounds, 4 sub-NLPs, no point."""
    import discopt.modeling as dm
    from discopt import heuristics as H
    from discopt.validation.feasibility import verify_point

    monkeypatch.setenv("DISCOPT_LP_PUMP_CYCLE_LOOP", flag)
    m = dm.Model("pump2492")
    y = m.binary("y", shape=(4,))
    x = m.continuous("x", shape=(4,), lb=0.0, ub=4.0)
    for i in range(4):
        m.subject_to(x[i] <= 4.0 * y[i])
    m.subject_to(x[0] * x[1] + x[2] * x[3] >= 3.0)
    m.subject_to(y[0] + y[1] + y[2] + y[3] <= 2)
    m.minimize(x[0] + x[1] + x[2] + x[3] + y[0] + y[1] + y[2] + y[3])
    ev = H._evaluator(m)
    im = H._int_mask(m)
    lb, ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    st: dict = {}
    n_points = 0
    for px in lpfp.lp_feasibility_pump(
        m,
        lb,
        ub,
        im,
        float("inf"),
        evaluator=ev,
        backend=H._backend({}),
        max_rounds=200,
        stats=st,
    ):
        assert verify_point(m, px).ok
        n_points += 1
        break
    assert st.get("rounds", 0) >= 1
    if flag == "1":
        assert n_points == 1, st


def test_heur_first_schedule_lp_pump_position(monkeypatch):
    from discopt import solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "0")
    assert S._heur_first_schedule() == S._HEUR_FIRST_SCHEDULE
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_LP_PUMP", raising=False)  # default: first
    names = [n for n, _ in S._heur_first_schedule()]
    assert names[0] == "lp_feasibility_pump"
    assert names[1:] == [n for n, _ in S._HEUR_FIRST_SCHEDULE]
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "3")
    assert [n for n, _ in S._heur_first_schedule()].index("lp_feasibility_pump") == 2
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "99")
    assert S._heur_first_schedule()[-1][0] == "lp_feasibility_pump"
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_LP_PUMP", "yes")
    with pytest.raises(ValueError, match="integer position"):
        S._heur_first_schedule()


def test_standalone_lp_pump_heuristic(monkeypatch):
    import discopt.modeling as dm
    from discopt import heuristics as H

    monkeypatch.setenv("DISCOPT_LP_PUMP_CYCLE_LOOP", "1")
    assert "lp_feasibility_pump" in H.available()
    m = dm.Model("pump2492h")
    y = m.binary("y", shape=(4,))
    x = m.continuous("x", shape=(4,), lb=0.0, ub=4.0)
    for i in range(4):
        m.subject_to(x[i] <= 4.0 * y[i])
    m.subject_to(x[0] * x[1] + x[2] * x[3] >= 3.0)
    m.subject_to(y[0] + y[1] + y[2] + y[3] <= 2)
    m.minimize(x[0] + x[1] + x[2] + x[3] + y[0] + y[1] + y[2] + y[3])
    r = H.lp_feasibility_pump(m, deterministic=True, max_rounds=200)
    assert r.status == "found", (r.status, r.reason, r.stats)
    assert r.stats["rounds"] >= 1

    c = dm.Model("nointeger")
    z = c.continuous("z", lb=0.0, ub=1.0)
    c.minimize(z * z)
    assert H.lp_feasibility_pump(c).status == "declined"
