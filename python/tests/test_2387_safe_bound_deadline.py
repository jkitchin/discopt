"""#2387: the convex node safe-bound pass stops at the caller's deadline.

``_apply_convex_node_safe_bounds`` builds and solves one linearised LP per node
(#2067). Only ``certify_lp_dual`` saw the deadline, so a node wave returning at the
deadline still ran every node's LP: on squfl020-150persp at ``time_limit=60`` the
pass ran from +0.20 s to +1.10 s past the deadline and the solve returned at 61.7 s.
Past the deadline a node now abstains, the existing no-bound path: it imports
``-inf`` (floored at its parent bound, never fathomed), never its NLP objective.
"""

from __future__ import annotations

import types

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
from discopt._tape_nlp_evaluator import cached_tape_evaluator
from discopt.solvers import convex_node_bound


def _convex_nodes(n_nodes):
    m = dm.Model()
    x = m.continuous("x", shape=(2,), lb=-2, ub=3)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= 4)
    m.minimize(-x[0] - x[1])
    ev = cached_tape_evaluator(m)
    lb, ub = [-2.0, -2.0], [3.0, 3.0]
    x_opt = np.full(2, np.sqrt(2.0))
    obj = float(ev.evaluate_objective(x_opt))
    return (
        ev,
        [lb] * n_nodes,
        [ub] * n_nodes,
        np.full(n_nodes, obj),
        np.tile(x_opt, (n_nodes, 1)),
        [-np.inf],
        [4.0],
    )


def _count_lp_calls(monkeypatch):
    calls = [0]
    real = convex_node_bound.convex_node_safe_bound

    def counted(*a, **k):
        calls[0] += 1
        return real(*a, **k)

    monkeypatch.setattr(convex_node_bound, "convex_node_safe_bound", counted)
    return calls


def test_no_deadline_proves_every_node(monkeypatch):
    calls = _count_lp_calls(monkeypatch)
    ev, lbs, ubs, vals, sols, cl, cu = _convex_nodes(4)
    counts: dict = {}
    _pts, proved, abstained, _ = S._apply_convex_node_safe_bounds(
        ev, lbs, ubs, vals, sols, cl, cu, deadline=None, counts=counts
    )
    assert (proved, abstained, calls[0]) == (4, 0, 4)
    assert np.all(np.isfinite(vals))
    assert "deadline_abstained" not in counts


def test_past_deadline_every_node_abstains_without_an_lp(monkeypatch):
    calls = _count_lp_calls(monkeypatch)
    ev, lbs, ubs, vals, sols, cl, cu = _convex_nodes(4)
    counts: dict = {}
    _pts, proved, abstained, _ = S._apply_convex_node_safe_bounds(
        ev, lbs, ubs, vals, sols, cl, cu, deadline=0.0, counts=counts
    )
    assert (proved, abstained, calls[0]) == (0, 4, 0)
    assert np.all(np.isneginf(vals)), "an abstaining node must import -inf, never its objective"
    assert counts["deadline_abstained"] == 4


def test_deadline_passing_mid_batch_stops_the_remaining_nodes(monkeypatch):
    calls = _count_lp_calls(monkeypatch)
    # The solver module's clock reads 10.0 before each of the first two nodes and
    # 11.0 after; the deadline is 10.5.
    ticks = iter([10.0, 10.0, 11.0, 11.0, 11.0])
    monkeypatch.setattr(S, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks)))
    # #2709: the node LP now also reads the clock (it gets the time left before the
    # deadline). On this test's fake timeline the two LPs that run start before the
    # deadline, so that clock reads 10.0; the real ``perf_counter`` would put them
    # past the fake 10.5 and refuse them.
    monkeypatch.setattr(convex_node_bound, "time", types.SimpleNamespace(perf_counter=lambda: 10.0))
    ev, lbs, ubs, vals, sols, cl, cu = _convex_nodes(5)
    counts: dict = {}
    _pts, proved, abstained, _ = S._apply_convex_node_safe_bounds(
        ev, lbs, ubs, vals, sols, cl, cu, deadline=10.5, counts=counts
    )
    assert (proved, abstained, calls[0]) == (2, 3, 2)
    assert np.all(np.isfinite(vals[:2])) and np.all(np.isneginf(vals[2:]))
    assert counts["deadline_abstained"] == 3


def test_nlp_bb_in_tree_presolve_stops_at_the_deadline(monkeypatch):
    """Past the deadline NLP-BB's per-node in-tree presolve is skipped (#2387).

    On squfl020-150persp it ran 0.5 s past the deadline before the last node wave.
    Skipping it only leaves boxes untightened, so the result stays sound.
    """
    import time as _time

    from discopt._rust import model_to_repr

    real = _time.perf_counter
    offset = [0.0]

    class _Clock(types.ModuleType):
        def __getattr__(self, name):
            return getattr(_time, name)

        def perf_counter(self):
            return real() + offset[0]

    monkeypatch.setattr(S, "time", _Clock("clock"))
    calls = [0]
    orig = S._in_tree_presolve_refusal

    def spy(*a, **k):
        calls[0] += 1
        if calls[0] == 2:  # jump the clock past the deadline mid-batch
            offset[0] = 1000.0
        return orig(*a, **k)

    monkeypatch.setattr(S, "_in_tree_presolve_refusal", spy)
    m = dm.Model()
    x = m.continuous("x", shape=(3,), lb=-2, ub=3)
    y = m.integer("y", shape=(3,), lb=0, ub=5)
    m.subject_to(x[0] ** 2 + x[1] ** 2 <= 4 * y[0] + 1)
    m.subject_to(x[2] ** 2 <= 2 + y[1])
    m.subject_to(y[0] + y[1] + y[2] <= 4.5)
    m.minimize(-x.sum() + 0.7 * y[0] + 0.45 * y[1] - 0.3 * y[2] + (y[2] - 2.5) ** 2)
    skips0 = S._ITP_NLPBB_DEADLINE_SKIPS[0]
    r = S._solve_nlp_bb(
        m,
        20.0,
        1e-4,
        16,
        "best_first",
        100,
        S.time.perf_counter(),
        "pounce",
        precomputed_is_convex=True,
        in_tree_presolve_repr=model_to_repr(m, getattr(m, "_builder", None)),
    )
    assert calls[0] == 2, "the in-tree presolve must not run once the deadline passed"
    assert S._ITP_NLPBB_DEADLINE_SKIPS[0] - skips0 >= 1
    assert r.status != "optimal"
    # Sound: the bound never crosses the true optimum (-4.6068542...).
    assert r.bound <= -4.6068542 + 1e-6
