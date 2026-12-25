"""#2581: root presolve's ``aggregate`` pass must not disable node-level FBBT.

``aggregate`` removes a variable from the repr root presolve returns. Every
consumer of that repr after root presolve (root FBBT, the in-tree presolve on
both node loops, cutoff FBBT) indexes it by the MODEL's variables, so the
reduced repr failed ``_in_tree_presolve_refusal`` on every node box ("repr has 4
scalar variables but the node box has 5") and in-tree FBBT never ran. The solver
now hands those consumers the pre-presolve (full-space) repr, carrying the
model's post-presolve bounds, whenever presolve changed the variable space.
"""

from __future__ import annotations

import discopt
import discopt.solver as S
import numpy as np
import pytest
from discopt._relax.presolve_pipeline import propagate_bounds_to_model, run_root_presolve
from discopt._rust import model_to_repr


def _issue_model():
    """The issue's reproducer: ``b - a == 0`` is aggregated away (5 -> 4 vars)."""
    m = discopt.Model("aggregate_disables_in_tree_fbbt")
    x = m.continuous("x", lb=-2.0, ub=2.0)
    y = m.continuous("y", lb=-2.0, ub=2.0)
    w = m.continuous("w", lb=-2.0, ub=2.0)
    a = m.continuous("a", lb=0.0, ub=2.0)
    b = m.continuous("b", lb=-5.0, ub=5.0)
    m.subject_to(b - a == 0.0)
    m.subject_to(b * x <= 3.0)
    m.subject_to(x * y + y * w <= 1.5)
    m.subject_to(x**2 + y**2 + w**2 >= 2.0)
    m.minimize(-x * y - 0.7 * y * w + 0.3 * x * w)
    return m


def _presolve(m):
    pre = model_to_repr(m)
    post, stats = run_root_presolve(pre, eliminate=True, fbbt=True)
    propagate_bounds_to_model(m, post)
    return pre, post, stats


def test_issue_model_aggregates_a_variable():
    """Entry check: the reproducer really does leave the model's space."""
    m = _issue_model()
    pre, post, stats = _presolve(m)
    assert stats["aggregation"]["variables_aggregated"] >= 1
    assert int(pre.n_vars) == 5 and int(post.n_vars) < 5
    assert S._repr_in_model_space(m, pre)
    assert not S._repr_in_model_space(m, post)


def test_node_space_repr_falls_back_to_full_space_with_model_bounds():
    m = _issue_model()
    pre, post, _ = _presolve(m)
    # Stand in for a bound presolve propagated into the model.
    m._variables[0].ub = np.asarray(1.5)
    got = S._node_space_repr(m, pre, post)
    assert got is pre
    assert int(got.n_vars) == 5
    assert S._in_tree_presolve_refusal(got, 5) is None
    assert float(np.asarray(got.var_ub(0)).ravel()[0]) == 1.5
    # b's declared [-5, 5] is not loosened by the copy (intersection only).
    assert float(np.asarray(got.var_lb(4)).ravel()[0]) >= -5.0


def test_node_space_repr_keeps_presolved_repr_in_model_space():
    """Bound-neutral where presolve did not change the variable space."""
    m = discopt.Model("no_aggregation")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    m.subject_to(x * y >= 1.0)
    m.minimize(x + y)
    pre, post, _ = _presolve(m)
    assert S._repr_in_model_space(m, post)
    assert S._node_space_repr(m, pre, post) is post


def test_opt_out_keeps_presolved_repr(monkeypatch):
    monkeypatch.setenv("DISCOPT_NODE_SPACE_REPR", "0")
    m = _issue_model()
    pre, post, _ = _presolve(m)
    assert S._node_space_repr(m, pre, post) is post


def _solve(monkeypatch, flag):
    monkeypatch.setenv("DISCOPT_NODE_SPACE_REPR", flag)
    # The Python spatial loop, where in-tree presolve runs per node; the native
    # kernel takes this model by default (and, since #2584, with pounce_options too).
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    return _issue_model().solve(time_limit=60.0, max_nodes=200, deterministic=True)


@pytest.mark.requires_highs
@pytest.mark.usefixtures("no_presolve_apply")
def test_in_tree_fbbt_runs_on_the_spatial_loop(monkeypatch):
    """The regression: every node box was refused before the fix."""
    res_off = _solve(monkeypatch, "0")
    skipped_off = S._in_tree_presolve_skipped()
    calls_off = S._in_tree_presolve_global_calls()
    res_on = _solve(monkeypatch, "1")
    skipped_on = S._in_tree_presolve_skipped()
    calls_on = S._in_tree_presolve_global_calls()

    # The probe fired on the OFF arm: the old skip is what this test detects.
    assert calls_off == 0
    assert any("node box has 5" in r for r in skipped_off), skipped_off
    # Fixed: no box refused, and the kernel ran.
    assert skipped_on == {}
    assert calls_on > 0
    # Same certified answer either way.
    assert res_on.status == res_off.status
    assert res_on.objective == pytest.approx(res_off.objective, abs=1e-5, rel=1e-4)


def _nlpbb_model():
    m = discopt.Model("nlpbb_aggregate")
    x = m.continuous("x", lb=0.0, ub=4.0)
    n = m.integer("n", lb=0, ub=5)
    a = m.continuous("a", lb=0.0, ub=3.0)
    b = m.continuous("b", lb=-5.0, ub=5.0)
    m.subject_to(b - a == 0.0)
    m.subject_to(x * x + b >= 2.5 + 0.3 * n)
    m.subject_to(x + n <= 6)
    m.minimize((x - 1.3) ** 2 + (n - 2.4) ** 2 + 0.5 * b)
    return m


@pytest.mark.usefixtures("no_presolve_apply")
def test_in_tree_fbbt_runs_on_the_nlp_bb_loop(monkeypatch):
    """The NLP-BB node loop received the same reduced repr (4 -> 3 vars)."""
    kw = dict(nlp_bb=True, time_limit=60.0, max_nodes=200, deterministic=True)
    monkeypatch.setenv("DISCOPT_NODE_SPACE_REPR", "0")
    res_off = _nlpbb_model().solve(**kw)
    skipped_off = S._in_tree_presolve_skipped()
    calls_off = S._in_tree_presolve_nlpbb_calls()
    monkeypatch.setenv("DISCOPT_NODE_SPACE_REPR", "1")
    res_on = _nlpbb_model().solve(**kw)
    assert calls_off == 0
    assert any("node box has 4" in r for r in skipped_off), skipped_off
    assert S._in_tree_presolve_skipped() == {}
    assert S._in_tree_presolve_nlpbb_calls() > 0
    assert res_on.status == res_off.status
    assert res_on.objective == pytest.approx(res_off.objective, abs=1e-5, rel=1e-4)
