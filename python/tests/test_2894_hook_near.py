"""#2894: the kernel finishes off a node LP point that is already nearly a solution.

On MINLPLib ``kall_diffcircles_6`` the tree sat next to the optimum for 45,000 nodes: its LP
points were within 1e-3 of feasible at the optimal value, the in-tree NLP hook ran only at
nodes 1, 2, 4, 8, ..., and from its default barrier parameter the NLP left the point for a
worse optimum in 46 cases of 46.
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt._tape_nlp_evaluator import make_evaluator

NEAR = "DISCOPT_NATIVE_HOOK_NEAR"


def _model():
    m = dm.Model("near")
    x = m.continuous("x", lb=0.0, ub=4.0)
    n = m.integer("n", lb=0, ub=3)
    m.subject_to(x * x + n >= 4.0)
    m.minimize(x + n)
    return m


@pytest.mark.parametrize(
    "point, near",
    [
        ([2.0, 0.0], False),  # feasible
        ([1.999, 0.0], True),  # misses by 0.004 on 4
        ([1.999, 0.2], True),  # the integer is rounded first
        ([1.5, 0.0], False),  # misses by 1.75
        ([1.999], False),  # not a point of this model
    ],
)
def test_what_counts_as_nearly_feasible(point, near):
    m = _model()
    assert S._nearly_feasible_start(m, make_evaluator(m), np.array(point)) is near


def _hook(monkeypatch, clock, result):
    """The hook over a scripted repair step, which takes 1 s on a fake clock."""
    seen = []

    def repair(model, x, source, deadline, max_s=None, nlp_options=None, near_start=False):
        seen.append(near_start)
        clock[0] += 1.0
        return result

    monkeypatch.setattr(S, "_native_kernel_repair_point", repair)
    monkeypatch.setattr(S.time, "perf_counter", lambda: clock[0])
    return S._native_kernel_primal_hook(_model(), None, 1.0, 0.0, 2, None), seen


FAR, CLOSE = np.array([1.0, 0.0]), np.array([1.999, 0.0])


def test_near_calls_are_not_charged_for_the_failures_of_the_others(monkeypatch):
    monkeypatch.delenv(NEAR, raising=False)
    hook, seen = _hook(monkeypatch, [0.0], None)
    for _ in range(4):
        hook(FAR, None)
    assert seen == [False, False], "the premise: the shared allowance is spent"
    for _ in range(4):
        hook(CLOSE, None)
    assert seen == [False, False, True, True], "an allowance of their own, also finite"
    assert hook.counts["declined"] == 4 and hook.counts["near"] == 4


def test_off_restores_the_shared_account(monkeypatch):
    monkeypatch.setenv(NEAR, "0")
    hook, seen = _hook(monkeypatch, [0.0], None)
    for x in (FAR, FAR, CLOSE, CLOSE):
        hook(x, None)
    assert seen == [False, False]


@pytest.mark.parametrize("point", [[2.0, 0.0], [2.0, 1e-7], [2.5, 0.0]])
def test_a_point_that_verifies_is_taken_without_a_local_solve(monkeypatch, point):
    """On MINLPLib ``crudeoil_lee2_05`` seven node points verified as they were, five of
    them optimal, and the 1 s re-solve of each ran out of time and returned nothing."""
    monkeypatch.delenv(NEAR, raising=False)
    hook, seen = _hook(monkeypatch, [0.0], None)
    obj, x = hook(np.array(point), 100.0)
    assert obj == pytest.approx(point[0]) and x == [point[0], 0.0]
    assert seen == [] and hook.counts["as_is"] == 1 and hook.counts["verified"] == 1


def test_a_point_taken_as_it_is_must_verify_and_improve(monkeypatch):
    monkeypatch.delenv(NEAR, raising=False)
    hook, seen = _hook(monkeypatch, [0.0], None)
    assert hook(np.array([2.5, 0.0]), 2.5) is None, "no better than the incumbent"
    assert hook(CLOSE, None) is None, "infeasible"
    assert hook(np.array([np.nan, 0.0]), None) is None
    assert hook.counts["as_is"] == hook.counts["verified"] == 0
    monkeypatch.setenv(NEAR, "0")
    hook, seen = _hook(monkeypatch, [0.0], None)
    assert hook(np.array([2.0, 0.0]), None) is None and seen == [False], "off: always re-solved"


@pytest.mark.parametrize(
    "near, user, mu", [(True, None, 1e-4), (False, None, None), (True, 0.5, 0.5)]
)
def test_a_near_start_gets_a_small_barrier_parameter(monkeypatch, near, user, mu):
    from discopt.solvers import NLPResult, SolveStatus

    opts = []

    def nlp(ev, x0, lb, ub, cb, options):
        opts.append(options)
        return NLPResult(status=SolveStatus.ERROR)

    monkeypatch.setattr(S, "_solve_node_nlp_kkt", nlp)
    S._native_kernel_repair_point(
        _model(),
        CLOSE,
        None,
        None,
        nlp_options=None if user is None else {"mu_init": user},
        near_start=near,
    )
    assert [o.get("mu_init") for o in opts] == [mu]


def test_the_kernel_is_told(monkeypatch):
    """The setting reaches the tree, and the solve stays right either way."""
    import discopt._rust as R

    tols, near_calls = [], []
    tree = R.solve_spatial_tree_py

    def spy(**kw):
        out = tree(**kw)
        if kw.get("primal_hook") is not None:
            tols.append(kw.get("hook_near_tol", 0.0))
            near_calls.append(out["n_primal_hook_near_calls"])
        return out

    monkeypatch.setattr(R, "solve_spatial_tree_py", spy)
    objs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(NEAR, flag)
        tols.clear()
        near_calls.clear()
        m = dm.Model("circles")
        x = m.continuous("x", shape=(3,), lb=0.0, ub=4.0)
        y = m.continuous("y", shape=(3,), lb=0.0, ub=2.5)
        w = m.continuous("w", lb=1.0, ub=5.0)
        for i in range(3):
            m.subject_to(x[i] + 0.5 <= w)
            for j in range(i):
                m.subject_to((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 >= 1.0 + 0.4 * i)
        m.minimize(w * 3.0 + y[0] * y[1])
        r = m.solve(time_limit=30)
        objs[flag] = (r.status, r.objective)
        assert tols and S._NATIVE_HOOK_NEAR_TOL * int(flag) in tols
        if flag == "0":
            assert not any(tols) and not any(near_calls)
    assert objs["0"][0] == objs["1"][0] == "optimal"
    assert objs["0"][1] == pytest.approx(objs["1"][1], rel=2e-4, abs=1e-6)
