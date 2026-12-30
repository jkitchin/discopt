"""#2675: a model the heuristics-first phase skips as proven convex skips the LP dive.

``Model.solve`` started the concurrent LP dive (#2595) before the phase ran, and the
phase's #2490 convexity skip lived inside the phase's own body. On a proven-convex
model with integer columns the phase returned at once and the solve then waited for
the dive until its deadline less the phase's unused slot: on MINLPLib ``ball_mk4_10``
(convex, infeasible) 7.4 s of a 30 s solve, against 0.14 s with the dive off, for the
same ``presolve: infeasibility proved by nonlinear bound tightening`` result. The
dive needs ``highspy``, which is why the issue read as a HiGHS-vs-Rust gap.

The skip is now asked before the dive starts, and a proven-convex model runs neither
the phase nor either dive. ``DISCOPT_HEUR_FIRST_CONVEX_SKIP=0`` restores both.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest


@pytest.fixture(autouse=True)
def _phase_reaches_the_dive(monkeypatch):
    """The #2471 pass and the trivial points run first and, when one finds a point,
    neither the phase nor the dive runs; keep them out of the way."""
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_TRIVIAL_PRIMAL_EARLY", "0")


def _convex_infeasible():
    """The ball_mk3 shape: ``sum c_i (y_i**2 - y_i) <= -1e-4`` over binaries, a convex
    row that no integer point satisfies (each term is 0 at 0 and at 1). FBBT does not
    refute it (each term's interval reaches ``-c_i / 4``), so the phase is reached."""
    m = dm.Model("ball2675")
    y = m.binary("y", shape=(4,))
    x = m.continuous("x", lb=0.0, ub=1.0)
    c = (0.12, 0.05, 0.17, 0.07)
    m.subject_to(sum(ci * (y[i] ** 2 - y[i]) for i, ci in enumerate(c)) <= -1e-4)
    m.subject_to(x + y[0] <= 1.5)
    m.minimize(x + sum(y[i] for i in range(4)))
    return m


def _nonconvex():
    """A bilinear ``>=`` row: not proven convex, so the dive still starts."""
    m = dm.Model("ncvx2675")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=3.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x[0] * x[1] + y >= 2.0)
    m.minimize((x[0] - 1.0) ** 2 + x[1] + y)
    return m


def _spy(monkeypatch):
    """Record every start of the concurrent dive and every after-the-phase dive."""
    import discopt.solver as S

    calls: list[str] = []
    real_start = S._start_concurrent_lp_dive
    real_point = S._lp_dive_point

    def start(*a, **k):
        calls.append("concurrent")
        return real_start(*a, **k)

    def point(*a, **k):
        calls.append("after")
        return real_point(*a, **k)

    monkeypatch.setattr(S, "_start_concurrent_lp_dive", start)
    monkeypatch.setattr(S, "_lp_dive_point", point)
    return calls


@pytest.mark.usefixtures("python_routes")
def test_proven_convex_model_starts_no_dive(monkeypatch):
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", raising=False)
    calls = _spy(monkeypatch)
    S.HEUR_FIRST_STATS.clear()
    r = _convex_infeasible().solve(time_limit=30)
    assert r.status == "infeasible", (r.status, r.algorithm_route)
    # The phase was reached and skipped the model as convex (not a vacuous pass).
    assert S.HEUR_FIRST_STATS.get("skipped:convex", 0) == 1, dict(S.HEUR_FIRST_STATS)
    assert calls == [], calls


@pytest.mark.usefixtures("python_routes")
def test_opt_out_restores_the_dive(monkeypatch):
    """``DISCOPT_HEUR_FIRST_CONVEX_SKIP=0`` runs the phase and the dive beside it."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", "0")
    calls = _spy(monkeypatch)
    S.HEUR_FIRST_STATS.clear()
    r = _convex_infeasible().solve(time_limit=8)
    assert r.status == "infeasible", (r.status, r.algorithm_route)
    assert S.HEUR_FIRST_STATS.get("skipped:convex", 0) == 0
    assert calls and calls[0] == "concurrent", calls


@pytest.mark.usefixtures("python_routes")
def test_nonconvex_model_still_starts_the_dive(monkeypatch):
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", raising=False)
    calls = _spy(monkeypatch)
    S.HEUR_FIRST_STATS.clear()
    _nonconvex().solve(time_limit=8)
    assert S.HEUR_FIRST_STATS.get("skipped:convex", 0) == 0
    assert calls and calls[0] == "concurrent", calls


@pytest.mark.usefixtures("python_routes")
def test_convex_proof_is_asked_once_per_solve(monkeypatch):
    """The phase does not repeat the proof ``Model.solve`` already asked for."""
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", raising=False)
    asked: list[int] = []
    real = S._heur_first_proven_convex

    def proof(*a, **k):
        asked.append(1)
        return real(*a, **k)

    monkeypatch.setattr(S, "_heur_first_proven_convex", proof)
    _spy(monkeypatch)
    _nonconvex().solve(time_limit=8)
    assert len(asked) == 1, asked
