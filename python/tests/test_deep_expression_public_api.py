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

#: CPython's default recursion limit. Each test runs at it (``_default_limit``) and
#: the chains are sized from it, not from ``sys.getrecursionlimit()``: that is
#: process state another test may leave raised, and then the chains grow with it.
#: In CI's fast shard 3/4 the LP-writer test took 78.4 s that way (2.1 s alone).
_LIMIT = 1000


@pytest.fixture(autouse=True)
def _default_limit():
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(_LIMIT)
    try:
        yield
    finally:
        sys.setrecursionlimit(old)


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
    return _deep_linear(3 * _LIMIT)


def test_repr_and_str_of_a_deep_expression(deep):
    body = deep._constraints[0].body
    s = repr(body)
    n = 3 * _LIMIT
    assert s.startswith("(" * 10) and s.count("(2 * x[") == n - 1
    assert str(deep._constraints[0]) == f"{s} <= {deep._constraints[0].rhs}"
    assert deep.summary()


@pytest.mark.parametrize("writer", ["to_gams", "to_nl"])
def test_exporters_on_a_deep_model(deep, tmp_path, writer):
    path = tmp_path / f"m.{writer[3:]}"
    getattr(deep, writer)(str(path))
    assert path.stat().st_size > 0


@pytest.fixture(scope="module")
def deep_linear_writer_model():
    # The LP/MPS writer's linear extraction is roughly quadratic in a chain's
    # length (0.12 / 0.37 / 1.56 s at 300 / 600 / 1200 terms), so it gets a chain
    # just past the recursion limit rather than the 3x one: deep enough to need the
    # deep scope (past the solve's 700-node gate), cheap enough for the fast lane.
    return _deep_linear(int(1.2 * _LIMIT))


@pytest.mark.parametrize("writer", ["to_lp", "to_mps"])
def test_linear_writers_past_the_recursion_limit(deep_linear_writer_model, tmp_path, writer):
    path = tmp_path / f"m.{writer[3:]}"
    getattr(deep_linear_writer_model, writer)(str(path))
    assert path.stat().st_size > 0


def test_repr_matches_the_template_on_a_shallow_expression():
    m = dm.Model("shallow")
    x = m.continuous("x", shape=(2,), lb=0.0, ub=1.0)
    e = dm.exp(-x[0]) + x[1] * 2.0
    # The strings the recursive templates produced before (checked on the old tree).
    assert repr(e) == "(exp(neg(x[2][0])) + (x[2][1] * 2))"
    assert repr(dm.sum(x)) == "sum(x[2])"


def test_repr_of_composite_subclasses():
    # #2517 review: ``_expr_str`` dispatched on the exact type, so a subclass that
    # inherited a composite ``__repr__`` fell to ``str(node)``, which called that
    # ``__repr__`` again: infinite recursion. An override that calls
    # ``super().__repr__()`` must get the template, not re-enter itself.
    from discopt.modeling.core import BinaryOp

    m = dm.Model("sub")
    x = m.continuous("x", shape=(2,))

    class Inherits(BinaryOp):
        pass

    class Wraps(BinaryOp):
        def __repr__(self):
            return "<" + super().__repr__() + ">"

    x0, x1 = x[0], x[1]
    a = Inherits("+", x0, x1)
    assert repr(a) == f"({x0} + {x1})"
    w = Wraps("*", x0, x1)
    assert repr(w) == f"<({x0} * {x1})>"
    # Nested: a child override is rendered by its own method.
    assert repr(Inherits("-", w, a)) == f"(<({x0} * {x1})> - ({x0} + {x1}))"
