"""#2701: the native kernel must stop against the value of the point it publishes.

The incumbent pricer (#1656, #2000, #2580) offers every McCormick-tight LP point at
its publication-repaired (#1537 E) value. Two other routes hand the tree a verified
point without passing the pricer: the seed (``initial_incumbent``) and the in-tree
primal hook. Those points are NLP solutions verified to ``verify_point``'s
allowance, so their objective can be bought with a residual as well.

Measured on MINLPLib ``kall_circlesrectangles_c1r12`` with highspy blocked: the
seed (0.3396018326, residual 2.4e-9) was the incumbent, the tree closed its gap
against it, publication repaired the point to 0.3396018366, and the pair then
missed the relative gap (rel 1e-4) by 5e-9 relative: ``status='feasible'``, 4 of 4
runs. Both routes now offer the point at its publication-repaired value.
"""

from __future__ import annotations

import sys
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.validation.feasibility import repair_point

NL = Path(__file__).parent / "data" / "issue_2701" / "kall_circlesrectangles_c1r12.nl"
SOLU_BEST = 0.3396018363  # minlplib.solu


def _hyperbola():
    m = dm.Model("hyperbola")
    x = m.continuous("x", lb=0.5, ub=4.0)
    y = m.continuous("y", lb=0.5, ub=4.0)
    m.subject_to(x * y == 2.0)
    m.minimize(x + y)
    return m


def _repair(m, x):
    return repair_point(m, np.asarray(x, dtype=np.float64), evaluator=make_evaluator(m))


def _residual_point():
    # On the row to 4e-7: inside verify_point's allowance, and repairable.
    return np.array([1.4, 2.0 / 1.4 - 4e-7])


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.requires_rust_solver
def test_kall_circlesrectangles_c1r12_certifies_on_the_default_route(monkeypatch):
    monkeypatch.setitem(sys.modules, "highspy", None)
    from discopt.modeling.core import from_nl

    r = from_nl(str(NL)).solve(time_limit=60)
    assert r.algorithm_route.endswith("rust-spatial: discopt-solver"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    assert r.bound <= SOLU_BEST + 1e-9
    assert r.objective == pytest.approx(SOLU_BEST, rel=1e-4)
