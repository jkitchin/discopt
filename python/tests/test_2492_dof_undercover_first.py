"""#2492: LP-only undercover first on a DOF-deficient model of a class schedule.

An interior-point NLP with more equality rows than free columns stops at once ("Not
Enough Degrees of Freedom"), so on such a model (the pooling ``stp`` formulations of
MINLPLib) the shared start and every NLP-based heuristic of the continuous schedule
fail, and undercover's sub-MIP, an LP, is what finds a point.
``DISCOPT_HEUR_FIRST_DOF_UNDERCOVER`` runs LP-only undercover before the shared start
there, as the general schedule already does for every model.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import pytest
from discopt import heuristics as H
from discopt.heuristics import HeuristicResult


@pytest.fixture(autouse=True)
def _no_early_primal(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    monkeypatch.setenv("DISCOPT_UNDERCOVER_LP_REF", "1")


def _deficient_pool():
    """No integer column; each outflow quality is defined twice (``w = q f`` and
    ``w - q f = 0``), as the ``stp`` pooling formulations do: 7 equality rows on 5
    free columns."""
    m = dm.Model("dof_pool")
    q = m.continuous("q", lb=0.0, ub=1.0)
    f = [m.continuous(f"f{i}", lb=0.0, ub=10.0) for i in range(2)]
    w = [m.continuous(f"w{i}", lb=0.0, ub=10.0) for i in range(2)]
    for i in range(2):
        m.subject_to(w[i] == q * f[i])
        m.subject_to(w[i] - q * f[i] == 0)
        m.subject_to(2.0 * w[i] - 2.0 * q * f[i] == 0)
    m.subject_to(f[0] + f[1] == 6.0)
    m.minimize(-(w[0] + w[1]) + 0.1 * (f[0] + f[1]))
    return m


def _square_pool():
    """The same model with each definition stated once: 3 equality rows on 5 columns."""
    m = dm.Model("dof_ok")
    q = m.continuous("q", lb=0.0, ub=1.0)
    f = [m.continuous(f"f{i}", lb=0.0, ub=10.0) for i in range(2)]
    w = [m.continuous(f"w{i}", lb=0.0, ub=10.0) for i in range(2)]
    for i in range(2):
        m.subject_to(w[i] == q * f[i])
    m.subject_to(f[0] + f[1] == 6.0)
    m.minimize(-(w[0] + w[1]) + 0.1 * (f[0] + f[1]))
    return m


def test_dof_count():
    assert S._heur_first_dof_deficient(_deficient_pool())
    assert not S._heur_first_dof_deficient(_square_pool())


def test_a_fixed_column_does_not_count_as_free():
    m = _square_pool()
    for v in m._variables[1:]:  # f0, f1, w0, w1 fixed: 3 equality rows on 1 free column
        v.lb = v.ub = 1.0
    assert S._heur_first_dof_deficient(m)


def _first_calls(monkeypatch, m) -> list:
    calls: list = []

    def fake(name):
        def run(model, **kw):
            calls.append((name, kw.get("lp_reference")))
            return HeuristicResult(name, "not_found", reason="fake")

        return run

    for name in {n for n, _ in S._HEUR_FIRST_SCHEDULE} | {
        "lp_feasibility_pump",
        "feasibility_nlp",
        "locks",
    }:
        monkeypatch.setattr(H, name, fake(name))
    S._heur_first_point(m, 30.0)
    assert calls  # the phase ran (CLAUDE.md section 6)
    return calls


@pytest.mark.parametrize(
    "build, flag, pre",
    [
        (_deficient_pool, "1", True),
        (_deficient_pool, "0", False),
        (_square_pool, "1", False),
    ],
)
def test_lp_only_undercover_first_only_when_deficient(monkeypatch, build, flag, pre):
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_DOF_UNDERCOVER", flag)
    m = build()
    assert S._heur_first_base_schedule(m) == S._HEUR_FIRST_CONTINUOUS_SCHEDULE
    calls = _first_calls(monkeypatch, m)
    assert (calls[0] == ("undercover", "only")) is pre
    if pre:
        # The schedule's own undercover slot does not repeat the LP reference.
        assert ("undercover", "off") in calls
    else:
        assert calls[0][0] == "feasibility_nlp"


def test_flag_default(monkeypatch):
    monkeypatch.delenv("DISCOPT_HEUR_FIRST_DOF_UNDERCOVER", raising=False)
    assert S._heur_first_dof_first_enabled()
    monkeypatch.setenv("DISCOPT_HEUR_FIRST_DOF_UNDERCOVER", "0")
    assert not S._heur_first_dof_first_enabled()


@pytest.mark.requires_highs
def test_undercover_finds_the_deficient_model_point():
    """Undercover, the heuristic the deficient model gets first, finds a verified point
    on it standalone (its sub-MIP is an LP)."""
    m = _deficient_pool()
    r = H.undercover(m, time_limit=20, deterministic=True, lp_reference="only")
    assert r.status == "found" and r.verified, (r.reason, r.stats)
