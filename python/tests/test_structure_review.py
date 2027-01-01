"""Each structure is seen where it is, and not where it is not."""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.structure_review import TAGS, review_structure


def _budget():
    m = dm.Model("budget")
    x = m.continuous("x", lb=0, ub=10, shape=(30,))
    m.maximize(dm.sum(x * dm.exp(-x)))
    m.subject_to(dm.sum(x) <= 12)
    return m, {"separable"}, {"chain", "quadratic", "nonlinear-equations"}


def _pool():
    m = dm.Model("pool")
    flow = m.continuous("flow", lb=0, ub=10, shape=(2,))
    share = m.continuous("share", lb=0, ub=1, shape=(2,))
    out = m.continuous("out", lb=0, ub=10, shape=(2, 2))
    m.subject_to(dm.sum(share) == 1)
    for i in range(2):
        for j in range(2):
            m.subject_to(out[i, j] == share[i] * flow[j])
    m.maximize(out[0, 0] + 2 * out[1, 1] - out[0, 1])
    return m, {"two-sided-products", "quadratic", "nonlinear-equations"}, {"convex", "separable"}


def _stages():
    m = dm.Model("stages")
    n = 40
    x = m.continuous("x", lb=0.1, ub=3, shape=(n,))
    u = m.continuous("u", lb=-1, ub=1, shape=(n,))
    for k in range(n - 1):
        m.subject_to(x[k + 1] == x[k] + 0.1 * dm.sin(x[k]) * u[k])
    m.minimize(dm.sum((x - 1) ** 2))
    return m, {"chain", "nonlinear-equations"}, {"independent-blocks", "convex"}


def _apart():
    m = dm.Model("apart")
    x = m.continuous("x", lb=-1, ub=2, shape=(6,))
    m.minimize(sum(x[2 * i] * x[2 * i + 1] for i in range(3)))
    return m, {"independent-blocks", "quadratic"}, {"chain"}


def _convex():
    m = dm.Model("convex")
    x = m.continuous("x", lb=-3, ub=3, shape=(4,))
    m.subject_to(dm.sum(x**2) <= 4)
    m.minimize(dm.sum(dm.exp(x)))
    return m, {"convex"}, {"nearly-convex", "open-variables"}


def _sizing():
    m = dm.Model("sizing")
    r = m.continuous("r", lb=0.1, ub=9)
    h = m.continuous("h", lb=0.1, ub=9)
    m.subject_to(r**2 * h >= 7)
    m.minimize(r * h + r**2)
    return m, {"geometric"}, {"pure-binary"}


def _cut():
    m = dm.Model("cut")
    x = m.binary("x", shape=(20,))
    m.minimize(sum((-1) ** i * x[i] * x[i + 1] for i in range(19)))
    return m, {"pure-binary", "low-width"}, {"on-off"}


def _growth():
    m = dm.Model("growth")
    k = m.continuous("k", lb=0.1, ub=9, shape=(3,))
    y = m.continuous("y", lb=0, ub=9, shape=(3,))
    for i in range(3):
        m.subject_to(y[i] == dm.sqrt(k[i]))
    m.subject_to(dm.sum(k) <= 10)
    m.maximize(dm.sum(y))
    return m, {"one-sided-equations", "nonlinear-equations"}, {"convex"}


def _open():
    m = dm.Model("open")
    a = m.continuous("a", lb=-1e20, ub=1e20)
    b = m.continuous("b", lb=-1e20, ub=1e20)
    m.minimize((a - b) ** 3 + a**4)
    return m, {"open-variables"}, {"separable"}


BUILDS = [_budget, _pool, _stages, _apart, _convex, _sizing, _cut, _growth, _open]


@pytest.mark.parametrize("build", BUILDS, ids=lambda b: b.__name__[1:])
def test_structures(build):
    m, there, absent = build()
    review = review_structure(m)
    assert set(review.tags) <= set(TAGS)
    assert there <= set(review.tags), review.summary()
    assert not absent & set(review.tags), review.summary()
    for name in review.tags:
        assert f"[{name}]" in review.summary()


def test_every_look_that_was_not_taken_is_named():
    m, _, _ = _budget()
    review = review_structure(m, time_limit=0.0)
    assert review.not_looked
    assert all(what and why for what, why in review.not_looked)


def test_the_model_is_left_as_it_was():
    m, _, _ = _pool()
    before = (len(m._constraints), [(v.name, np.sum(v.lb), np.sum(v.ub)) for v in m._variables])
    review_structure(m)
    assert before == (
        len(m._constraints),
        [(v.name, np.sum(v.lb), np.sum(v.ub)) for v in m._variables],
    )
