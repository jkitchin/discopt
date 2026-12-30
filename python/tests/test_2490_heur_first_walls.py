"""#2490: the heuristics-first phase records each heuristic's wall time.

``HEUR_FIRST_WALLS`` is the per-heuristic cost record that ordering the phase by model
class (lead 3 of #2490) is measured from. It must count every heuristic the phase
ran, the ones that ended without a point included, and nothing it skipped.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest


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


def test_phase_records_a_wall_per_heuristic_run(monkeypatch):
    import discopt.solver as S
    from discopt import heuristics as H

    # Every heuristic ends without a point, so the phase runs them all.
    def miss(name):
        def run(model, **kw):
            return H.HeuristicResult(name, "not_found", reason="stub (#2490 test)", stats={})

        return run

    for n in _phase_names(S):
        monkeypatch.setattr(H, n, miss(n))
    S.HEUR_FIRST_WALLS.clear()
    S.HEUR_FIRST_STATS.clear()
    assert S._heur_first_point(_small_minlp(), 30.0) is None
    ran = {k.rsplit(":", 1)[0] for k in S.HEUR_FIRST_STATS if ":" in k}
    assert ran, dict(S.HEUR_FIRST_STATS)
    assert set(S.HEUR_FIRST_WALLS) == ran
    assert all(w >= 0.0 for w in S.HEUR_FIRST_WALLS.values())


def _phase_names(S):
    # Every name the phase can call: the schedule (with the LP pump inserted by
    # ``_heur_first_schedule``), the static table, and the pre-start slots (locks,
    # #2492, and undercover's LP reference). Stubbing only the static table let the
    # real LP pump run.
    return (
        {n for n, _ in S._heur_first_schedule()}
        | {n for n, _ in S._HEUR_FIRST_SCHEDULE}
        | {"locks", "undercover"}
    )


def test_a_heuristic_that_raises_is_recorded(monkeypatch):
    import discopt.solver as S
    from discopt import heuristics as H

    def boom(model, **kw):
        raise RuntimeError("stub (#2490 test)")

    for n in _phase_names(S):
        monkeypatch.setattr(H, n, boom)
    S.HEUR_FIRST_WALLS.clear()
    S.HEUR_FIRST_STATS.clear()
    assert S._heur_first_point(_small_minlp(), 30.0) is None
    raised = {k.rsplit(":", 1)[0] for k in S.HEUR_FIRST_STATS if k.endswith(":raised")}
    assert raised, dict(S.HEUR_FIRST_STATS)
    assert set(S.HEUR_FIRST_WALLS) == raised


def test_phase_with_a_point_records_its_finder():
    import discopt.solver as S

    S.HEUR_FIRST_WALLS.clear()
    S.HEUR_FIRST_STATS.clear()
    assert S._heur_first_point(_small_minlp(), 30.0) is not None
    found = [k.rsplit(":", 1)[0] for k in S.HEUR_FIRST_STATS if k.endswith(":found")]
    assert len(found) == 1 and S.HEUR_FIRST_WALLS[found[0]] > 0.0


# --- #2490: the phase does not run on a model it proves convex -------------------


def _convex_miqcp():
    """A convex MIQCP: a PSD ``<=`` row and a convex objective."""
    m = dm.Model("cvx2490")
    x = m.continuous("x", shape=(2,), lb=-3.0, ub=3.0)
    y = m.binary("y")
    m.subject_to(x[0] ** 2 + x[1] ** 2 + x[0] * x[1] <= 4.0 + y)
    m.subject_to(x[0] + x[1] >= 0.5 * y)
    m.minimize((x[0] - 1.0) ** 2 + (x[1] + 0.5) ** 2 - y)
    return m


def _nonconvex_miqcp():
    """The same shape with a bilinear ``<=`` row (indefinite Hessian)."""
    m = dm.Model("ncvx2490")
    x = m.continuous("x", shape=(2,), lb=-3.0, ub=3.0)
    y = m.binary("y")
    m.subject_to(x[0] * x[1] <= 1.0 + y)
    m.subject_to(x[0] + x[1] >= 0.5 * y)
    m.minimize((x[0] - 1.0) ** 2 + (x[1] + 0.5) ** 2 - y)
    return m


def _convex_minlp():
    m = dm.Model("cvxminlp2490")
    x = m.continuous("x", lb=0.1, ub=4.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(dm.exp(x) + y <= 10.0)
    m.minimize((x - 2.0) ** 2 - dm.log(x) + y)
    return m


def test_proof_verdicts():
    import time

    import discopt.solver as S
    from discopt._relax.convexity.rules import proven_convex_quick

    far = time.perf_counter() + 30.0
    checks = 0
    assert S._heur_first_proven_convex(_convex_miqcp(), far) is True
    checks += 1
    assert S._heur_first_proven_convex(_nonconvex_miqcp(), far) is False
    checks += 1
    assert S._heur_first_proven_convex(_convex_minlp(), far) is True
    checks += 1
    assert S._heur_first_proven_convex(_small_minlp(), far) is False  # bilinear row
    checks += 1
    # A passed deadline is "not proven", never an error.
    past = time.perf_counter() - 1.0
    assert S._heur_first_proven_convex(_convex_miqcp(), past) is False
    assert proven_convex_quick(_convex_minlp(), deadline=past) is False
    checks += 2
    assert checks == 6


def test_proof_declines_miqp():
    """A proven-convex MIQP still went to spatial B&B (color_lab2_4x0): not skipped."""
    import time

    import discopt.solver as S

    m = dm.Model("miqp2490")
    x = m.continuous("x", shape=(2,), lb=-2.0, ub=2.0)
    y = m.binary("y")
    m.subject_to(x[0] + x[1] + y <= 2.0)
    m.minimize(x[0] ** 2 + x[1] ** 2 - y)
    assert S._heur_first_proven_convex(m, time.perf_counter() + 30.0) is False


@pytest.mark.parametrize("flag", ["0", "1"])
def test_phase_skips_a_proven_convex_model(monkeypatch, flag):
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", flag)
    S.HEUR_FIRST_STATS.clear()
    S.HEUR_FIRST_WALLS.clear()
    S._heur_first_point(_convex_miqcp(), 30.0)
    skipped = S.HEUR_FIRST_STATS.get("skipped:convex", 0)
    if flag == "1":
        assert skipped == 1 and not S.HEUR_FIRST_WALLS, dict(S.HEUR_FIRST_STATS)
    else:
        assert skipped == 0 and S.HEUR_FIRST_WALLS, dict(S.HEUR_FIRST_STATS)


@pytest.mark.usefixtures("python_routes")
def test_skip_keeps_the_certified_optimum(monkeypatch):
    """Primal only: the convex solve certifies the same optimum with the phase skipped."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST", "1")
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", flag)
        S.HEUR_FIRST_STATS.clear()
        r = _convex_miqcp().solve(time_limit=60)
        out[flag] = (r.status, r.objective, S.HEUR_FIRST_STATS.get("skipped:convex", 0))
    assert out["0"][0] == out["1"][0] == "optimal"
    assert out["0"][1] == pytest.approx(out["1"][1], rel=1e-6, abs=1e-6)
    assert (out["0"][2], out["1"][2]) == (0, 1)


def test_skip_is_on_by_default(monkeypatch):
    """Graduated 2026-12-10 (#2490 panel); ``=0`` is the opt-out."""
    import discopt.solver as S

    monkeypatch.delenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", raising=False)
    assert S._heur_first_convex_skip_enabled() is True
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_CONVEX_SKIP", "0")
    assert S._heur_first_convex_skip_enabled() is False
