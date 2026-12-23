"""#2846: GP recognition scanned the whole variable list once per variable leaf.

``dtoc5`` (99,999 variables) spent over 60 s past its time limit in it. The lookup is
now constant time for a variable of the model or of a clone, and gives the scan's
answer everywhere else. The cost is asserted by counting visited list entries, not by
wall time.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._flat_index import declared_var_offset
from discopt._relax.convexity.interval_ad import _var_offset as _iad_var_offset
from discopt._relax.convexity.posynomial import is_posynomial
from discopt.gp import classify_gp, implied_positive_gp
from discopt.modeling.core import _solve_owns_model


def _scan(model, target):
    """The lookup before #2846, kept as the oracle."""
    offset = 0
    for v in model._variables:
        if v is target or v.name == target.name:
            return offset
        offset += v.size
    return None


def _mixed(name="m"):
    m = dm.Model(name)
    m.continuous("a", lb=1.0, ub=2.0)
    m.continuous("b", shape=5, lb=1.0, ub=2.0)
    m.continuous("c", shape=(3, 4), lb=1.0, ub=2.0)
    m.continuous("d", lb=1.0, ub=2.0)
    return m


class _CountingList(list):
    """A list that counts the entries its iterators hand out."""

    visited = 0

    def __iter__(self):
        for item in super().__iter__():
            self.visited += 1
            yield item


def _count_visits(model, fn):
    model._variables = _CountingList(model._variables)
    result = fn(model)
    return model._variables.visited, result


def _dtoc_like(n):
    # dtoc5's shape: free variables, so ``classify_gp`` stops at the bounds and
    # ``implied_positive_gp`` walks the rows. Every row is a monomial equality once
    # the variables are taken positive, so the walk reaches all of them.
    m = dm.Model("chain")
    x = [m.continuous(f"x{i}", lb=-10.0, ub=10.0) for i in range(n)]
    m.minimize(sum(v**2 for v in x))
    for i in range(n - 1):
        m.subject_to(x[i + 1] - 2.0 * x[i] ** 2 == 0)
    return m


def _positive_gp(n):
    m = dm.Model("gp")
    x = [m.continuous(f"x{i}", lb=0.5, ub=10.0) for i in range(n)]
    m.minimize(sum(v**2 for v in x))
    for i in range(n - 1):
        m.subject_to(x[i] * x[i + 1] >= 1.0)
    return m


@pytest.mark.parametrize(
    "build, classify", [(_dtoc_like, implied_positive_gp), (_positive_gp, classify_gp)]
)
def test_recognition_visits_the_variable_list_linearly(build, classify):
    counts = {}
    for n in (100, 200):
        counts[n], result = _count_visits(build(n), classify)
        if classify is classify_gp:
            assert len(result.constraints) == n - 1  # the walk reached every row
        assert counts[n] > 0
    # A few whole-list passes are fine (5 here); one per leaf is not: the
    # scan visited over n**2 entries, i.e. a ratio of 4.
    assert counts[200] <= 2.2 * counts[100], counts
    assert counts[200] <= 40 * 200, counts


def test_offsets_of_the_models_own_variables():
    m = _mixed()
    assert [declared_var_offset(m, v) for v in m._variables] == [0, 1, 6, 18]
    assert [_scan(m, v) for v in m._variables] == [0, 1, 6, 18]


def test_variable_of_another_copy_is_matched_by_name():
    m = _mixed()
    clone = m.clone()
    assert clone._variables[1] is not m._variables[1]
    for v in clone._variables:
        assert declared_var_offset(m, v) == _scan(m, v) is not None

    # Same names, other positions: the name decides, not the index.
    other = dm.Model("other")
    d = other.continuous("d", lb=1.0, ub=2.0)
    a = other.continuous("a", lb=1.0, ub=2.0)
    assert declared_var_offset(m, d) == _scan(m, d) == 18
    assert declared_var_offset(m, a) == _scan(m, a) == 0
    assert is_posynomial(2.0 * d, m).variable_offsets() == {18}


def test_unknown_variable_is_refused():
    m = _mixed()
    other = dm.Model("other")
    foreign = [other.continuous(f"z{i}", lb=1.0, ub=2.0) for i in range(6)]
    for z in foreign:  # indices both inside and past the end of ``m``'s list
        assert declared_var_offset(m, z) is None
        assert is_posynomial(2.0 * z, m) is None


def test_offsets_are_not_stale_after_a_solve_shrinks_the_list():
    """The tables are keyed on length, so a restored model must drop them."""
    m = _mixed()
    with _solve_owns_model(m):
        aux = [m.continuous(f"aux{i}", lb=1.0, ub=2.0) for i in range(2)]
        assert m._flat_var_offset(aux[1]) == _iad_var_offset(aux[1], m) == 20
    assert len(m._variables) == 4
    m.continuous("e", shape=7, lb=1.0, ub=2.0)
    f = m.continuous("f", lb=1.0, ub=2.0)
    assert declared_var_offset(m, f) == _scan(m, f) == 26
    assert _iad_var_offset(f, m) == 26


def test_offsets_are_not_stale_after_affine_policy_retires_a_variable():
    from discopt.ro import AffineDecisionRule

    # An empty uncertain parameter adds the intercept and no coefficient: one variable
    # in, one out, so the list keeps its length while the offsets move.
    m = dm.Model("ro")
    m.continuous("x", lb=0.0, ub=10.0)
    y = m.continuous("y", shape=3, lb=0.0, ub=10.0)
    tail = m.continuous("tail", lb=0.0, ub=10.0)
    p = m.parameter("p", value=np.zeros(0))
    m.subject_to(y[0] + tail >= 1.0)
    m.minimize(tail)
    assert m._flat_var_offset(tail) == 4
    AffineDecisionRule(y, uncertain_params=p).apply()
    assert len(m._variables) == 3
    # x, tail, then the intercept of shape 3; the stale table put the last at 4.
    assert [m._flat_var_offset(v) for v in m._variables] == [0, 1, 2]
