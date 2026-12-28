"""#2958: ``round_and_fix`` does not re-solve a deterministic NLP it already saw fail.

The perturbation mask of a round can miss every integer, so the round poses the
same start on the same fixing as an earlier one. With a built-in (deterministic)
NLP backend and no wall cap, the identical solve is skipped: ``posed`` counts
only the solves that ran, and the rounds, the RNG draws and the one feasibility
repair are those of the legacy loop, so a later distinct fixing is still tried.

Reporter's example (sergey-gusev94): ``b`` binary, ``1 <= y^2 + z^2 <= 0.75 + b``,
minimise ``b`` from ``[0.25, 1, 0]``. Rounds 0-6 fix ``b = 0`` from ``[0, 1, 0]``
(locally infeasible); round 7 draws ``b = 1`` and finds objective 1.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pounce")

import discopt.modeling as dm  # noqa: E402
from discopt._relax import primal_heuristics as ph  # noqa: E402
from discopt.heuristics import round_and_fix  # noqa: E402
from discopt.solvers import nlp_pounce  # noqa: E402
from discopt.solvers.nlp_backend import get_nlp_solver  # noqa: E402

START = [0.25, 1.0, 0.0]


def _model():
    m = dm.Model("repeat")
    b = m.binary("b")
    y = m.continuous("y", lb=-1, ub=1)
    z = m.continuous("z", lb=-1, ub=1)
    m.subject_to(y**2 + z**2 >= 1)
    m.subject_to(y**2 + z**2 <= 0.75 + b)
    m.minimize(b)
    return m


@pytest.fixture
def objective_solves(monkeypatch):
    """Count the objective projections inside the built-in POUNCE backend.

    The counter replaces ``nlp_pounce.solve_nlp`` itself, so it IS the built-in
    backend ``get_nlp_solver`` resolves (the feasibility repair does not go
    through it, so only objective projections are counted).
    """
    real = nlp_pounce.solve_nlp
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[1].tolist())
        return real(*args, **kwargs)

    monkeypatch.setattr(nlp_pounce, "solve_nlp", counted)
    return calls


def test_five_rounds_solve_the_repeated_failure_once(objective_solves, monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_FIXING_SCREEN", "1")
    r = round_and_fix(_model(), start=START, deterministic=True, backend=get_nlp_solver("pounce"))
    assert r.status == "not_found"
    assert objective_solves == [[0.0, 1.0, 0.0]]
    assert r.stats["posed"] == 1
    assert r.stats["memo_skipped"] == 4


def test_eight_rounds_still_reach_the_distinct_fixing(objective_solves, monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_FIXING_SCREEN", "1")
    r = round_and_fix(
        _model(),
        start=START,
        deterministic=True,
        backend=get_nlp_solver("pounce"),
        max_rounds=8,
    )
    assert r.status == "found"
    assert r.objective == pytest.approx(1.0, abs=1e-6)
    # Same draw sequence: round 7 is the first to pose b = 1.
    assert objective_solves == [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    assert r.stats["posed"] == 2
    assert r.stats["memo_skipped"] == 6


def test_default_backend_posed_counts_actual_solves(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_FIXING_SCREEN", "1")
    r = round_and_fix(_model(), start=START, deterministic=True)
    assert r.status == "not_found"
    assert r.stats["posed"] == 1


def test_user_backend_is_never_memoised(monkeypatch):
    """An unknown callable may be stateful or randomized: every round reaches it."""
    monkeypatch.setenv("DISCOPT_HEUR_FIXING_SCREEN", "1")
    solve = get_nlp_solver("pounce")
    calls = []

    def trace(ev, x0, options):
        calls.append(x0.tolist())
        return solve(ev, x0, options=options)

    r = round_and_fix(_model(), start=START, deterministic=True, backend=trace)
    assert r.status == "not_found"
    assert len(calls) == 5
    assert r.stats["posed"] == 5
    assert r.stats.get("memo_skipped", 0) == 0


def test_wall_capped_solves_are_never_memoised(objective_solves, monkeypatch):
    """A ``max_wall_time`` makes the outcome depend on machine speed: no reuse."""
    monkeypatch.setenv("DISCOPT_HEUR_FIXING_SCREEN", "1")
    stats: dict = {}
    m = _model()
    x0 = np.array(START)
    out = ph.round_and_fix(
        m,
        x0,
        backend=nlp_pounce.solve_nlp,
        ipopt_options={"max_wall_time": 60.0},
        stats=stats,
    )
    assert out is None
    assert len(objective_solves) == 5
    assert stats["posed"] == 5
    assert stats.get("memo_skipped", 0) == 0


def test_exception_is_never_memoised(monkeypatch):
    """A raising solve is transient by assumption: the next identical round retries."""
    monkeypatch.setenv("DISCOPT_HEUR_FIXING_SCREEN", "1")
    real = nlp_pounce.solve_nlp
    calls = []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return real(*args, **kwargs)

    monkeypatch.setattr(nlp_pounce, "solve_nlp", flaky)
    stats: dict = {}
    out = ph.round_and_fix(_model(), np.array(START), backend=flaky, stats=stats)
    assert out is None
    # Round 0 raised (not remembered), round 1 solved and failed (remembered),
    # rounds 2-4 repeat round 1's pose.
    assert len(calls) == 2
    assert stats["posed"] == 2
    assert stats["memo_skipped"] == 3


def test_screen_opt_out_restores_legacy_solves(objective_solves, monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_FIXING_SCREEN", "0")
    r = round_and_fix(_model(), start=START, deterministic=True, backend=get_nlp_solver("pounce"))
    assert r.status == "not_found"
    assert len(objective_solves) == 5
    assert r.stats["posed"] == 5
