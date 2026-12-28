"""The Python tree's trivial points (#2436) are held to its exit gate (#1659).

``_check_constraint_feasibility`` accepts a row violated by up to 1e-4; the tree's
exit gate refuses anything past the term-scaled 1e-6. A trivial point is never
refined, so a point between the two became the tree's incumbent, pruned against its
cutoff, and was refused at exit. Measured on a RENS sub-solve of portfol_roundlot:
a bound point 4.4e-5 outside a row closed the sub-tree at the root, and
``solve(nlp_bb=True)`` ended ``unknown`` at the time limit instead of certifying
0.0282905 (``test_nlpbb_unscaled_refine``).
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest

pytest.importorskip("jax")  # NLPEvaluator is the JAX evaluator

from discopt import solver as S  # noqa: E402
from discopt._relax.nlp_evaluator import NLPEvaluator  # noqa: E402


def _offer(model):
    ev = NLPEvaluator(model)
    cl, cu = S._infer_constraint_bounds(model, ev)
    lb, ub = (np.asarray(b, dtype=np.float64) for b in ev.variable_bounds)
    offered = []

    def inject(pt, obj, source):
        offered.append((np.asarray(pt).copy(), obj, source))
        return True

    S._tree_trivial_points_injected(ev, lb, ub, [], [], list(cl), list(cu), inject)
    return offered


def test_a_point_inside_1e_4_but_outside_the_gate_is_not_offered():
    m = dm.Model("trivial_gap")
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.minimize(x * x)
    # The zero / lower-bound point x = 0 misses this row by 5e-5: inside the 1e-4
    # check, outside the 1e-6 gate (the row's term scale at x = 0 is 0).
    m.subject_to(x * x + x >= 5e-5)
    offered = _offer(m)
    assert all(float(pt[0]) != 0.0 for pt, _, _ in offered), offered
    # The upper-bound point x = 1 is feasible, so the probe did offer something.
    assert any(float(pt[0]) == 1.0 for pt, _, _ in offered), offered


def test_a_feasible_trivial_point_is_still_offered():
    m = dm.Model("trivial_ok")
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.minimize(x * x)
    m.subject_to(x * x + x >= 0.0)
    offered = _offer(m)
    assert any(float(pt[0]) == 0.0 for pt, _, _ in offered), offered
