"""#2493: RENS in the heuristics-first phase.

``discopt.heuristics.rens`` fixes the integer columns that are integral in the
relaxation start, restricts the fractional ones to ``{floor, ceil}`` (SCIP's
``heur_rens.c``, declining below ``minfixingrate`` 0.5) and searches that
neighbourhood with linear rounding. The phase runs it after ``linear_rounding``, and
only on a relaxation start: at the midpoint fallback "integral in the relaxation"
means nothing. On gabriel02 it gives the 30 s solve its first point (21.66 at 3 s;
none before).
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics
from discopt.validation.feasibility import verify_point


def _model():
    """Six integers; the relaxation start below has four integral, two fractional."""
    m = dm.Model("rens_2493")
    y = m.integer("y", shape=(6,), lb=0, ub=5)
    x = m.continuous("x", lb=0.0, ub=10.0)
    m.subject_to(y[0] + y[1] + y[2] >= 4)
    m.subject_to(x * y[3] <= 6.0)
    m.subject_to(x + y[4] + y[5] >= 3.0)
    m.minimize((x - 2.0) ** 2 + sum((i + 1) * y[i] for i in range(6)))
    return m


def test_rens_declines_without_integers():
    m = dm.Model("cont")
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.minimize((x - 0.3) ** 2)
    r = heuristics.rens(m, time_limit=5)
    assert r.status == "declined" and "integer" in r.reason


def _even_box_model():
    """Like :func:`_model`, but every integer box is ``[0, 4]``: its midpoint, 2, is
    integral, so without the guard RENS would fix every integer there (fixing rate
    1.0) and search, rather than decline on its fixing rate as at the 2.5 midpoint of
    ``[0, 5]``."""
    m = dm.Model("rens_2493_even")
    y = m.integer("y", shape=(6,), lb=0, ub=4)
    x = m.continuous("x", lb=0.0, ub=10.0)
    m.subject_to(y[0] + y[1] + y[2] >= 4)
    m.subject_to(x * y[3] <= 6.0)
    m.subject_to(x + y[4] + y[5] >= 3.0)
    m.minimize((x - 2.0) ** 2 + sum((i + 1) * y[i] for i in range(6)))
    return m


def test_rens_declines_on_the_midpoint_fallback(monkeypatch):
    # Without a ``start`` and with a failed relaxation, ``_Run`` falls back to the
    # clipped midpoint; RENS must not round that. On this model the midpoint's
    # integers are all integral, so only the guard can make RENS decline.
    from discopt import heuristics as H

    m = _even_box_model()
    mid = H._clipped_midpoint(m)
    assert np.all(mid[:6] == 2.0)
    monkeypatch.setattr(H, "_relaxation_start", lambda m, ev, be, dl: (mid, "midpoint"))
    r = heuristics.rens(m, time_limit=5, deterministic=True)
    assert r.status == "declined" and "relaxation" in r.reason
    assert "fixing_rate" not in r.stats  # declined before the fixing rate was taken


def test_rens_declines_below_scip_minfixingrate():
    m = _model()
    # Two of six integers fractional (fixing rate 0.67) runs; four fractional (0.33)
    # declines.
    runs = np.array([1.0, 2.0, 1.0, 0.0, 0.5, 0.5, 2.0])
    r = heuristics.rens(m, start=runs, time_limit=10, deterministic=True)
    assert r.stats["fixing_rate"] == pytest.approx(4 / 6)
    low = np.array([1.5, 2.5, 1.0, 0.5, 0.5, 0.0, 2.0])
    r = heuristics.rens(m, start=low, time_limit=10, deterministic=True)
    assert r.status == "declined"
    assert r.stats["fixing_rate"] == pytest.approx(2 / 6)
    assert "minfixingrate" in r.reason


def test_rens_searches_only_the_rounding_neighbourhood():
    m = _model()
    start = np.array([1.0, 2.4, 1.0, 0.0, 0.3, 2.0, 2.0])
    lb0 = [np.array(v.lb, copy=True) for v in m._variables]
    ub0 = [np.array(v.ub, copy=True) for v in m._variables]
    r = heuristics.rens(m, start=start, time_limit=20, deterministic=True)
    assert r.status == "found", r.reason
    assert verify_point(m, r.x_flat).ok
    y = r.x_flat[:6]
    # Integral in the start: fixed. Fractional: floor or ceil.
    np.testing.assert_array_equal(y[[0, 2, 3, 5]], start[[0, 2, 3, 5]])
    assert y[1] in (2.0, 3.0) and y[4] in (0.0, 1.0)
    assert r.stats["fixed"] == 4 and r.stats["restricted"] == 2
    # The box is restored.
    for v, lo, hi in zip(m._variables, lb0, ub0):
        assert np.array_equal(v.lb, lo) and np.array_equal(v.ub, hi)


def _phase_calls(monkeypatch, src):
    """Run the phase with the shared start reported as ``src``; return which
    heuristics it called."""
    import discopt.solver as S
    from discopt import heuristics as H

    calls = []

    def fake_start(model, ev, be, deadline):
        return np.array([1.0, 2.4, 1.0, 0.0, 0.3, 2.0, 2.0]), src

    monkeypatch.setattr(H, "_relaxation_start", fake_start)
    for name, _ in S._HEUR_FIRST_SCHEDULE:

        def fake(model, *, _name=name, **kw):
            calls.append(_name)
            return heuristics.HeuristicResult(_name, "not_found", reason="stub", stats={})

        monkeypatch.setattr(H, name, fake)
    assert S._heur_first_point(_model(), 30.0) is None
    return calls


def test_phase_runs_rens_after_linear_rounding_on_a_relaxation_start(monkeypatch):
    calls = _phase_calls(monkeypatch, "nlp_relaxation")
    assert "rens" in calls
    assert calls.index("rens") == calls.index("linear_rounding") + 1


def test_phase_skips_rens_on_the_midpoint_fallback(monkeypatch):
    calls = _phase_calls(monkeypatch, "midpoint")
    assert "rens" not in calls
    assert "linear_rounding" in calls and "undercover" in calls


def test_phase_honours_the_rens_switch(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_RENS", "0")
    calls = _phase_calls(monkeypatch, "nlp_relaxation")
    assert "rens" not in calls
