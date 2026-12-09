"""#2469: canonicalize's bilinear shortcut and identity-keyed merges change nothing.

``_Canonicalizer._var_pair_prod`` builds ``x_i * x_j`` without the general
:meth:`_prod` loop, and the sum/product merge dicts are keyed by ``id(node)``
instead of the node's key. Both are only valid because nodes are interned by key;
these tests canonicalize models with the shortcut on and forced off and require the
same DAG: every node in creation order, its payload, its children, and the roots.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt._relax import canonical_expr as C


def _fingerprint(dag) -> tuple:
    pos: dict[int, int] = {}
    out = []
    for i, n in enumerate(dag._intern.values()):
        pos[id(n)] = i
        pay = ("tok", n.key[1]) if n.kind == "opaque" else n.payload
        out.append((n.kind, repr(pay), tuple(pos[id(c)] for c in n.children)))
    roots = [pos[id(dag.objective)]] + [pos[id(c)] for c in dag.constraints]
    return tuple(out), tuple(roots)


def _models():
    m = dm.Model("bilinear_forms")
    x = m.continuous("x", shape=(6,), lb=-2, ub=3)
    y = m.continuous("y", lb=0, ub=4)
    # x*y, its commutation, a square (merges to a power), a triple chain, scaled
    # factors (coefficient extraction), a repeated pair (CSE), a reciprocal (not
    # mergeable), a call factor (disables extraction) and a long sum with
    # cancelling and repeated terms (the merge dicts).
    terms = [
        x[0] * x[1],
        x[1] * x[0],
        x[2] * x[2],
        x[0] * x[1] * x[2],
        (-2 * x[3]) * x[4],
        x[4] * (3 * x[3]),
        x[5] * y,
        y * x[5],
        x[0] / (y + 1),
        (2 * x[1]) * dm.exp(2 * x[1]),
        x[0] * x[1] - x[1] * x[0],
    ]
    m.minimize(dm.sum(terms) + x[0] + x[1] - x[0] + 3.5)
    for k, t in enumerate(terms):
        m.subject_to(t + x[k % 6] <= 5.0 + k)
    m.subject_to(x[0] * x[1] + x[2] * x[3] + x[4] * x[5] + x[1] * x[0] >= -9.0)
    yield m

    n = dm.Model("dense_pairs")
    z = n.continuous("z", shape=(12,), lb=-1, ub=1)
    pairs = [z[i] * z[j] for i in range(12) for j in range(12) if i != j]
    n.minimize(dm.sum(pairs))
    n.subject_to(dm.sum(pairs[:30]) - dm.sum(pairs[15:45]) <= 1.0)
    yield n


@pytest.mark.parametrize("idx", [0, 1])
def test_shortcut_builds_the_same_dag(monkeypatch, idx):
    model = list(_models())[idx]
    fired = {"n": 0}
    orig = C._Canonicalizer._var_pair_prod

    def counting(self, factors):
        node = orig(self, factors)
        fired["n"] += node is not None
        return node

    monkeypatch.setattr(C._Canonicalizer, "_var_pair_prod", counting)
    fast = _fingerprint(C.canonicalize(model))
    assert fired["n"] > 5  # the shortcut answered real products

    monkeypatch.setattr(C._Canonicalizer, "_var_pair_prod", lambda self, f: None)
    slow = _fingerprint(C.canonicalize(model))
    assert fast == slow
    assert len(fast[0]) > 20


def test_the_sort_key_is_cached_and_equals_the_key_repr():
    m = dm.Model("t2469_sortkey")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    m.minimize(x * y + x * x + 3.0 * y)
    dag = C.canonicalize(m)
    node = dag.objective
    assert C._SORT_KEY_ATTR not in node.__dict__
    first = C._sort_key(node)
    assert first == repr(node.key)
    assert node.__dict__[C._SORT_KEY_ATTR] is first
    assert C._sort_key(node) is first
