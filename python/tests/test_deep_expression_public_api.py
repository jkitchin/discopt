"""Public ``Model`` entry points work on expressions deeper than the recursion limit.

``repr``/``str`` of expressions, ``Model.summary`` and the export writers recursed
once per level, so they raised ``RecursionError`` at the default limit on the
in-repo corpus's deep models (a 1000+-long sum chain, e.g. arki0005, torsion25,
milinfract) while ``solve()``, which runs under the deep-recursion scope, did not.
"""

from __future__ import annotations

import sys

import discopt.modeling as dm
import pytest


def _deep_linear(n: int) -> dm.Model:
    m = dm.Model("deep_api")
    x = m.continuous("x", shape=(n,), lb=0.0, ub=1.0)
    expr = x[0]
    for i in range(1, n):
        expr = expr + 2.0 * x[i]
    m.subject_to(expr <= 3.0, name="chain")
    m.minimize(-expr)
    return m


@pytest.fixture(scope="module")
def deep():
    return _deep_linear(3 * sys.getrecursionlimit())


def test_repr_and_str_of_a_deep_expression(deep):
    body = deep._constraints[0].body
    s = repr(body)
    n = 3 * sys.getrecursionlimit()
    assert s.startswith("(" * 10) and s.count("(2 * x[") == n - 1
    assert str(deep._constraints[0]) == f"{s} <= {deep._constraints[0].rhs}"
    assert deep.summary()


@pytest.mark.parametrize("writer", ["to_lp", "to_mps", "to_gams", "to_nl"])
def test_exporters_on_a_deep_model(deep, tmp_path, writer):
    path = tmp_path / f"m.{writer[3:]}"
    getattr(deep, writer)(str(path))
    assert path.stat().st_size > 0


def test_repr_matches_the_template_on_a_shallow_expression():
    m = dm.Model("shallow")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=1.0)
    e = dm.exp(-x[0]) + x[1] * 2.0
    # The strings the recursive templates produced before (checked on the old tree).
    assert repr(e) == "(exp(neg(x[2][0])) + (x[2][1] * 2))"
    assert repr(dm.sum(x)) == "sum(x[2])"
