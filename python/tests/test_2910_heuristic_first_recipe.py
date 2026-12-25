"""The recipe for a user's own primal heuristic (#2910) runs as documented.

There is no heuristic callback: calling a heuristic during the search was measured and
was no better than running it first (``docs/dev/performance-plan.md`` section 235). The
recipe in ``docs/notebooks/primal_heuristics.ipynb`` replaces it, so its code is run here
from the notebook itself, on a shorter time limit.
"""

from __future__ import annotations

import json
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation.feasibility import verify_point
from discopt.warm_start import validate_initial_solution

NOTEBOOK = Path(__file__).resolve().parents[2] / "docs" / "notebooks" / "primal_heuristics.ipynb"


def _cell(cell_id: str) -> str:
    cells = {c.get("id"): c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]}
    return "".join(cells[cell_id]["source"])


def test_documented_recipe_runs_and_its_point_is_used():
    recipe = _cell("ph-own-recipe")
    assert recipe.count("time_limit = 10\n") == 1
    ns: dict = {"np": np, "dm": dm}
    exec(compile(_cell("ph-own-model"), "ph-own-model", "exec"), ns)
    exec(compile(recipe.replace("time_limit = 10\n", "time_limit = 2\n"), "recipe", "exec"), ns)

    model, point = ns["m"], ns["point"]
    assert point is not None, "the documented heuristic found nothing"
    check = verify_point(model, validate_initial_solution(model, point), with_objective=True)
    assert check.ok, check.reason
    assert check.objective == pytest.approx(ns["objective"])
    # The solve starts from the point, so it cannot end with a worse one.
    result = ns["with_start"]
    assert result.objective is not None
    assert result.objective <= ns["objective"] + 1e-6 * abs(ns["objective"])


def test_heuristic_first_never_keeps_a_wrong_point():
    """``heuristic_first`` takes the verifier's word, not the heuristic's."""
    m = dm.Model("t")
    x = m.integer("x", lb=0, ub=9)
    m.subject_to(3 * x >= 10)
    m.minimize(x)
    recipe = _cell("ph-own-recipe")
    ns: dict = {"np": np, "dm": dm}
    exec(compile(recipe[: recipe.index("time_limit = 10\n")], "recipe", "exec"), ns)
    values = iter([1.0, 7.0, 3.0, 4.0, 5.0])
    calls = []

    def heuristic(best, rng):
        calls.append(best)
        v = next(values, None)
        return None if v is None else {x: v}

    point, objective = ns["heuristic_first"](m, heuristic, seconds=0.2)
    assert len(calls) > 5
    assert point == {x: 4.0} and objective == pytest.approx(4.0)
