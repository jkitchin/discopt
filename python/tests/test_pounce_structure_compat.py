"""POUNCE renamed ``NlProblem.jacobian_structure`` to ``jacobianstructure``.

CI on jkitchin/discopt#2397 installs POUNCE ``main`` (``2ba3a606``), where only
the cyipopt spelling exists; the 0.19.0 release has only the underscore one.
``pounce_structure`` accepts either, and raises naming both when neither exists.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt._tape_nlp_evaluator import pounce_structure


class _Old:
    def jacobian_structure(self):
        return [0, 1], [1, 0]

    def hessian_structure(self):
        return [0], [0]


class _New:
    def jacobianstructure(self):
        return [0, 1], [1, 0]

    def hessianstructure(self):
        return [0], [0]


@pytest.mark.parametrize("problem", [_Old(), _New()], ids=["underscore", "cyipopt"])
def test_both_spellings_resolve(problem):
    assert pounce_structure(problem, "jacobian") == ([0, 1], [1, 0])
    assert pounce_structure(problem, "hessian") == ([0], [0])


def test_neither_spelling_raises_naming_both():
    with pytest.raises(AttributeError, match="jacobian_structure.*jacobianstructure"):
        pounce_structure(object(), "jacobian")


def test_installed_pounce_problem_resolves():
    pounce = pytest.importorskip("pounce")
    prob = pounce.build_nl_problem(
        2,
        pounce.NlExpr.const_(0.0),
        constraints=[pounce.NlExpr.var(0) * pounce.NlExpr.var(1)],
        x_l=np.zeros(2),
        x_u=np.ones(2),
    )
    rows, cols = pounce_structure(prob, "jacobian")
    assert len(rows) == len(cols) == 2
