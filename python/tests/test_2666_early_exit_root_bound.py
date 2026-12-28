"""#2666: a root-relaxation bound proved over the root box is reported as ``root_bound``.

``SolveResult.root_bound`` is "the strongest rigorous dual bound proved at the root
box ... None if no root relaxation was built". Three exits reported a bound with
``bound_source="root_relaxation"`` computed by ``_root_relaxation_lower_bound`` over
the root box, yet left ``root_bound`` (and ``root_gap``/``root_time``) ``None``:

* the #654 short-circuit in ``solve_model`` ("time_limit spent before spatial search
  build"), taken when the phases before the tree leave only the fallback reserve;
* the native kernel's #933 arm, when the kernel exits before node 1 finishes;
* the Python tree's post-search fallback, when the tree proved no root bound.

Each test reaches its exit deterministically (a sleep to a computed point of the
budget, a node limit, or a tree whose bound reads as unproved), not by machine load.
"""

from __future__ import annotations

import discopt as do
import discopt.solver as solver_mod
import pytest


def _model(sense: str = "min"):
    m = do.Model("issue2666")
    x = m.continuous("x", lb=0.1, ub=4.0)
    y = m.continuous("y", lb=0.1, ub=4.0)
    z = m.integer("z", lb=0, ub=3)
    m.subject_to(x * y + z >= 3.0)
    m.subject_to(y == do.exp(x) - 1.0)
    obj = x + 0.5 * y + 0.3 * z
    if sense == "min":
        m.minimize(obj)
    else:
        m.maximize(obj)
    return m


def _assert_root_bound_is_the_bound(r):
    assert r.bound is not None
    assert r.bound_source == "root_relaxation"
    assert r.bound_valid
    assert r.root_bound is not None, "root-box bound reported in bound but not root_bound"
    assert r.root_bound == r.bound
    assert r.root_time is not None and 0.0 <= r.root_time <= r.wall_time


class _UnprovedBoundTree:
    """A tree manager whose global lower bound reads as unproved: no root bound
    is snapshotted and the post-search root-relaxation fallback supplies the bound."""

    def __init__(self, tree):
        self._tree = tree

    def __getattr__(self, name):
        return getattr(self._tree, name)

    def stats(self):
        s = dict(self._tree.stats())
        s["global_lower_bound"] = float("-inf")
        return s


@pytest.mark.requires_pounce
@pytest.mark.parametrize("sense", ["min", "max"])
def test_python_tree_fallback_reports_root_bound(monkeypatch, sense):
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    made = []
    orig = solver_mod._tree_manager

    def _wrapped(*a, **k):
        made.append(1)
        return _UnprovedBoundTree(orig(*a, **k))

    monkeypatch.setattr(solver_mod, "_tree_manager", _wrapped)
    r = _model(sense).solve(time_limit=30.0)

    assert made, "the Python tree was not built"
    assert r.node_count > 0
    _assert_root_bound_is_the_bound(r)
    assert r.objective is not None
    assert r.root_gap == pytest.approx(abs(r.objective - r.root_bound) / max(1.0, abs(r.objective)))
