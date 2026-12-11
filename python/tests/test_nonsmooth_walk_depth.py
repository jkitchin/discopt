"""``_model_contains_nonsmooth_node`` walks expressions deeper than the recursion limit.

The walk was recursive and raised ``RecursionError`` on MINLPLib ``pedigree_ex1058``
(called by the convex-MINLP router on the declared model). A long left-nested sum is
the same shape without the corpus file.
"""

from __future__ import annotations

import sys

import discopt.modeling as dm
import pytest
from discopt.solver import _model_contains_nonsmooth_node


def _deep_sum(n: int, *, kink: bool) -> dm.Model:
    m = dm.Model("deep")
    x = m.continuous("x", shape=(n,), lb=-1.0, ub=1.0)
    expr = x[0]
    for i in range(1, n):
        expr = expr + x[i]
    if kink:
        expr = expr + dm.abs(x[0])
    m.subject_to(expr <= 1.0)
    m.minimize(x[0])
    return m


@pytest.mark.parametrize("kink", [False, True])
def test_walk_survives_depth_past_the_recursion_limit(kink):
    n = 3 * sys.getrecursionlimit()
    assert _model_contains_nonsmooth_node(_deep_sum(n, kink=kink)) is kink
