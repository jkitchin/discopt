"""Retired ``heuristics=`` keys raise instead of being accepted and ignored.

On main ``01b992112`` ``heuristics={"linear_shift_repair" | "nlp_diving" | "mpec": ...}``
validated and did nothing: the only reader of those switches was the native kernel's
seed stage, deleted in cc69dab7c with the five ``*_candidates`` functions it called.
``"objective_diving"`` was never read by a solve at all. Under CLAUDE.md section 5 the
keys, their ``heur_*`` fields and ``DISCOPT_HEUR_*`` env flags are retired; a retired key
raises naming itself and the reason. The env opt-out (``0``/``off``/``false``) only warns,
since the heuristic not running is what it asked for. The standalone
``discopt.heuristics`` functions of the same names are kept.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt import heuristics
from discopt.solver_tuning import HEURISTIC_KEYS, RETIRED_HEURISTIC_KEYS, SolverTuning

RETIRED = ("linear_shift_repair", "nlp_diving", "mpec", "objective_diving")


def _model():
    m = dm.Model("tiny")
    x = m.continuous("x", lb=0, ub=3)
    y = m.integer("y", lb=0, ub=3)
    m.minimize((x - 1.3) ** 2 + y)
    m.subject_to(x + y >= 1.5)
    return m


def test_the_retired_set():
    assert set(RETIRED_HEURISTIC_KEYS) == set(RETIRED)
    assert not set(RETIRED) & set(HEURISTIC_KEYS)
    assert not set(RETIRED) & set(heuristics.SOLVE_KEYS)
    for key in RETIRED:
        assert not hasattr(SolverTuning(), f"heur_{key}")


@pytest.mark.parametrize("key", RETIRED)
@pytest.mark.parametrize("value", [True, False, "auto"])
def test_with_heuristics_refuses_a_retired_key(key, value):
    with pytest.raises(ValueError, match=rf"{key!r} is retired") as e:
        SolverTuning().with_heuristics({key: value})
    assert f"discopt.heuristics.{key}" in str(e.value)


@pytest.mark.parametrize("key", RETIRED)
def test_model_solve_refuses_a_retired_key(key):
    with pytest.raises(ValueError, match=rf"{key!r} is retired"):
        _model().solve(heuristics={key: False}, time_limit=10)


@pytest.mark.parametrize("key", RETIRED)
@pytest.mark.parametrize("value", ["1", "on", "true", "auto", "yes"])
def test_the_env_flag_of_a_retired_key_raises_unless_it_opts_out(key, value, monkeypatch):
    """Asking a retired heuristic to run (or anything but the opt-out) cannot be honoured."""
    var = f"DISCOPT_HEUR_{key.upper()}"
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError, match=rf"{var}={value!r} is set.*{key!r} is retired"):
        SolverTuning()


@pytest.mark.parametrize("key", RETIRED)
@pytest.mark.parametrize("value", ["0", "off", "false", " OFF "])
def test_the_env_opt_out_of_a_retired_key_warns_and_continues(key, value, monkeypatch):
    """The documented opt-out asks for what is now always so: warn, do not break the run."""
    var = f"DISCOPT_HEUR_{key.upper()}"
    monkeypatch.setenv(var, value)
    with pytest.warns(DeprecationWarning, match=rf"{var}=.*{key!r} is retired"):
        t = SolverTuning()
    assert not hasattr(t, f"heur_{key}")


def test_a_solve_with_a_retired_env_opt_out_runs(monkeypatch):
    monkeypatch.setenv("DISCOPT_HEUR_MPEC", "0")
    with pytest.warns(DeprecationWarning, match="DISCOPT_HEUR_MPEC"):
        r = _model().solve(time_limit=10)
    assert r.status == "optimal"


def test_an_unknown_key_still_raises():
    with pytest.raises(ValueError, match="unknown heuristic 'no_such_heuristic'"):
        SolverTuning().with_heuristics({"no_such_heuristic": True})


def test_a_live_key_is_still_accepted():
    t = SolverTuning().with_heuristics({"subnlp": False})
    assert not t.heuristic_runs("subnlp")


@pytest.mark.parametrize("key", RETIRED)
def test_the_standalone_function_is_kept(key):
    assert callable(getattr(heuristics, key))
    assert heuristics.available()[key] is getattr(heuristics, key)


@pytest.mark.parametrize(
    "module, name",
    [
        ("discopt._relax.primal_heuristics", "linear_shift_candidate"),
        ("discopt._relax.primal_heuristics", "startpoint_scope"),
        ("discopt._relax.nlp_diving", "nlp_diving_candidates"),
        ("discopt._relax.mpec_heuristic", "mpec_candidates"),
        ("discopt._relax.undercover", "undercover_candidates"),
        ("discopt._relax.nonconvex_pump", "nonconvex_pump_candidates"),
    ],
)
def test_the_seed_entry_points_are_deleted(module, name):
    import importlib

    assert not hasattr(importlib.import_module(module), name)
