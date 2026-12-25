"""The recipe for a user's own primal heuristic (#2910) runs as documented.

There is no heuristic callback: calling a heuristic during the search was measured and
was no better than running it first (``docs/dev/performance-plan.md`` section 235). The
recipe in ``docs/notebooks/primal_heuristics.ipynb`` replaces it, so its code is run here
from the notebook itself.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import discopt.modeling as dm
import discopt.transformations
import numpy as np
import pytest
from discopt.validation.feasibility import verify_point
from discopt.warm_start import validate_initial_solution

NOTEBOOK = Path(__file__).resolve().parents[2] / "docs" / "notebooks" / "primal_heuristics.ipynb"


def _cell(cell_id: str) -> str:
    cells = {c.get("id"): c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}
    return "".join(cells[cell_id]["source"])


SMALL = ("n_plants, n_customers = 30, 110\n", "n_plants, n_customers = 8, 25\n")


def _run(cell_id: str, ns: dict, old: str = "", new: str = "") -> dict:
    source = _cell(cell_id)
    assert not old or source.count(old) == 1
    exec(compile(source.replace(old, new) if old else source, cell_id, "exec"), ns)
    return ns


def test_documented_recipe_runs_and_its_point_is_used():
    # A smaller model than the notebook's, solved to proven optimality in a fraction of a
    # second: the recipe's own 10 s limit is then a backstop, not what decides the result.
    ns = _run("ph-own-model", {"np": np, "dm": dm}, *SMALL)
    _run("ph-own-recipe", ns)

    model, point = ns["m"], ns["point"]
    assert point is not None, "the documented heuristic found nothing"
    check = verify_point(model, validate_initial_solution(model, point), with_objective=True)
    assert check.ok, check.reason
    assert check.objective == pytest.approx(ns["objective"])
    with_start, alone = ns["with_start"], ns["alone"]
    assert with_start.status == alone.status == "optimal"
    assert with_start.objective == pytest.approx(alone.objective)
    assert with_start.objective <= ns["objective"] + 1e-6 * abs(ns["objective"])


def test_the_recipe_just_solves_when_the_relaxation_ran_out_of_time(monkeypatch):
    real = discopt.transformations.get
    unsolved = SimpleNamespace(solve=lambda **kwargs: SimpleNamespace(x=None))
    stub = SimpleNamespace(create_using=lambda model: unsolved)
    monkeypatch.setattr(
        discopt.transformations,
        "get",
        lambda name: stub if name == "core.relax_integrality" else real(name),
    )
    ns = _run("ph-own-recipe", _run("ph-own-model", {"np": np, "dm": dm}, *SMALL))
    assert ns["guide"] is None and ns["point"] is None
    assert ns["with_start"].status == "optimal"


def test_the_example_prints_a_solve_without_a_point_or_a_bound(capsys):
    """A solve that stops early has ``None`` for either (a slow CI runner hit this)."""
    recipe = _cell("ph-own-recipe")
    early = SimpleNamespace(objective=None, bound=None, status="time_limit")
    late = SimpleNamespace(objective=12.34, bound=None, status="time_limit")
    exec(recipe[recipe.index("def show(") :], {"with_start": late, "alone": early})
    out = capsys.readouterr().out
    assert "12.3, bound none (time_limit)" in out and ": none, bound none (time_limit)" in out


def test_heuristic_first_never_keeps_a_wrong_point():
    """``heuristic_first`` takes the verifier's word, not the heuristic's."""
    m = dm.Model("t")
    x = m.integer("x", lb=0, ub=9)
    m.subject_to(3 * x >= 10)
    m.minimize(x)
    recipe = _cell("ph-own-recipe")
    ns: dict = {"np": np, "dm": dm}
    exec(compile(recipe[: recipe.index("time_limit = 10\n")], "recipe", "exec"), ns)
    # One tick per look at the clock, so the number of calls does not depend on the machine.
    ns["time"] = SimpleNamespace(perf_counter=itertools.count().__next__)
    values = iter([1.0, 7.0, 3.0, 4.0, 5.0])
    calls = []

    def heuristic(best, rng):
        calls.append(best)
        v = next(values, None)
        return None if v is None else {x: v}

    point, objective = ns["heuristic_first"](m, heuristic, seconds=9)
    assert len(calls) == 8
    assert calls[1] is None and calls[2] == {x: 7.0}  # it is handed the best point so far
    assert point == {x: 4.0} and objective == pytest.approx(4.0)
