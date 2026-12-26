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

import time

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


@pytest.mark.requires_pounce
@pytest.mark.parametrize("sense", ["min", "max"])
@pytest.mark.usefixtures("other_routes")
def test_654_early_exit_reports_root_bound(monkeypatch, sense):
    """The #654 short-circuit: the kernel hand-off is replaced by a sleep that ends
    inside the root-fallback reserve and declines, so the solve reaches the
    short-circuit with time left for the fallback alone."""
    fired = []

    def _spend_to_reserve(model, lb, ub, n_vars, gap_tol, max_nodes, time_limit, t_start, *a, **k):
        reserve = min(solver_mod._ROOT_FALLBACK_RESERVE_S, 0.30 * float(time_limit))
        target = t_start + float(time_limit) - 0.9 * reserve
        fired.append(target - time.perf_counter())
        time.sleep(max(0.0, target - time.perf_counter()))
        return None  # decline: the Python tree path continues

    monkeypatch.setattr(solver_mod, "_try_native_spatial_kernel", _spend_to_reserve)
    r = _model(sense).solve(time_limit=4.0)

    assert len(fired) == 1, "the budget-spending hook never ran"
    # #2896: the maximum's root bound equals the verified early point's objective, so the
    # adopted point is certified; the minimum's does not.
    assert r.status == ("optimal" if sense == "max" else "time_limit")
    assert r.node_count == 0, "the search ran: the #654 short-circuit was not taken"
    _assert_root_bound_is_the_bound(r)
    # The short-circuit itself has no incumbent; ``Model.solve`` may then adopt the
    # verified early primal seed (#2471), and ``root_gap`` must follow it.
    if r.objective is None:
        assert r.root_gap is None
    else:
        assert r.root_gap == pytest.approx(
            abs(r.objective - r.root_bound) / max(1.0, abs(r.objective))
        )


def test_native_kernel_fallback_reports_root_bound(monkeypatch):
    """The kernel's #933 arm: ``max_nodes=0`` stops it before node 1, so its own root
    bound is unproved and the reported bound is the root-relaxation fallback."""
    seen = []
    orig = solver_mod._try_native_spatial_kernel

    def _spy(*a, **k):
        res = orig(*a, **k)
        seen.append(res is not None)
        return res

    monkeypatch.setattr(solver_mod, "_try_native_spatial_kernel", _spy)
    r = _model().solve(time_limit=30.0, max_nodes=0)

    assert seen == [True], "the native kernel did not produce the result"
    assert (r.solver_stats or {}).get("root/status") == "not_reached"
    _assert_root_bound_is_the_bound(r)
    assert r.objective is not None
    assert r.root_gap == pytest.approx(abs(r.objective - r.root_bound) / max(1.0, abs(r.objective)))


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
