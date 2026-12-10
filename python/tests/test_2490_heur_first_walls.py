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

    names = [n for n, _ in S._HEUR_FIRST_SCHEDULE]
    for n in names:
        monkeypatch.setattr(H, n, miss(n))
    S.HEUR_FIRST_WALLS.clear()
    S.HEUR_FIRST_STATS.clear()
    assert S._heur_first_point(_small_minlp(), 30.0) is None
    ran = {k.rsplit(":", 1)[0] for k in S.HEUR_FIRST_STATS if ":" in k}
    assert ran, dict(S.HEUR_FIRST_STATS)
    assert set(S.HEUR_FIRST_WALLS) == ran
    assert all(w >= 0.0 for w in S.HEUR_FIRST_WALLS.values())


def test_phase_with_a_point_records_its_finder():
    import discopt.solver as S

    S.HEUR_FIRST_WALLS.clear()
    S.HEUR_FIRST_STATS.clear()
    assert S._heur_first_point(_small_minlp(), 30.0) is not None
    found = [k.rsplit(":", 1)[0] for k in S.HEUR_FIRST_STATS if k.endswith(":found")]
    assert len(found) == 1 and S.HEUR_FIRST_WALLS[found[0]] > 0.0
