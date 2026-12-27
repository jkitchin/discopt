"""#2522: the published-incumbent repair honours the solve's deadline.

``repair_point`` had no deadline. ``Model.solve`` runs it after the search, so a
repair that started at the limit ran to completion past it: on
gastrans582_warm31_95 with ``DISCOPT_HEUR_LP_DIVE=on`` and ``time_limit=30`` it
started at 30.2 s and took 5.4 s (10.5 s under a profiler), every second of it in
scipy's LSQR running to its iteration cap on 16 sparse Newton systems. These tests
pin the three places the deadline is read (entry, the Newton loop, inside LSQR),
that a repair finishing in time is unchanged bit for bit, and that ``solve`` hands
the repair its own deadline.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import discopt.validation.feasibility as F
import numpy as np
import pytest
import scipy.sparse as sp
from discopt._tape_nlp_evaluator import make_evaluator
from test_1537e_incumbent_repair import _BAD, _minimax


def test_a_passed_deadline_declines_before_any_work(monkeypatch):
    def no_newton(*a, **k):
        raise AssertionError("the Newton loop ran past the deadline")

    monkeypatch.setattr(F, "_newton_repair", no_newton)
    m = _minimax(1.0)
    rep = F.repair_point(m, _BAD, evaluator=make_evaluator(m), deadline=time.perf_counter() - 1.0)
    assert rep.x is None
    assert rep.reason == "deadline"
    assert rep.excess_before > 0.0  # the caller records a decline only when > 0


def test_a_deadline_passing_mid_repair_declines(monkeypatch):
    """The deadline passes after entry: the Newton loop's own check declines."""
    m = _minimax(1.0)
    ev = make_evaluator(m)
    clock = {"t": 0.0}
    monkeypatch.setattr(F, "_past", lambda d: d is not None and clock["t"] >= d)
    orig = F._signed_rows
    checked = {"n": 0}

    def expire_after_entry(*a, **k):
        checked["n"] += 1
        clock["t"] = 10.0  # the first row evaluation is the entry's
        return orig(*a, **k)

    monkeypatch.setattr(F, "_signed_rows", expire_after_entry)
    rep = F.repair_point(m, _BAD, evaluator=ev, deadline=5.0)
    assert checked["n"] > 0
    assert rep.x is None
    assert rep.reason == "deadline"


def test_lsqr_stops_at_the_deadline():
    rng = np.random.default_rng(2522)
    a = sp.random(400, 600, density=0.02, random_state=rng, format="csr")
    b = rng.standard_normal(400)
    with pytest.raises(F._RepairDeadline):
        F._min_norm_lstsq_sparse(a, b, time.perf_counter() - 1.0)


def test_the_sparse_path_declines_at_the_deadline(monkeypatch):
    m = _minimax(1.0)
    monkeypatch.setattr(F, "REPAIR_DENSE_SVD_CELLS", 0)
    real = F._min_norm_lstsq_sparse
    calls = {"n": 0}

    def expired(a, b, deadline=None, **kwargs):
        calls["n"] += 1
        assert deadline is not None, "the deadline was not passed to LSQR"
        return real(a, b, time.perf_counter() - 1.0, **kwargs)

    monkeypatch.setattr(F, "_min_norm_lstsq_sparse", expired)
    rep = F.repair_point(
        m, _BAD, evaluator=make_evaluator(m), deadline=time.perf_counter() + 3600.0
    )
    assert calls["n"] > 0
    assert rep.x is None
    assert rep.reason == "deadline"


@pytest.mark.parametrize("sparse_path", [False, True])
def test_a_repair_in_time_is_bit_identical(monkeypatch, sparse_path):
    if sparse_path:
        monkeypatch.setattr(F, "REPAIR_DENSE_SVD_CELLS", 0)
    m1, m2 = _minimax(1.0), _minimax(1.0)
    free = F.repair_point(m1, _BAD, evaluator=make_evaluator(m1))
    timed = F.repair_point(
        m2, _BAD, evaluator=make_evaluator(m2), deadline=time.perf_counter() + 3600.0
    )
    assert free.x is not None, free.reason
    assert timed.x is not None, timed.reason
    assert np.array_equal(free.x, timed.x)
    assert (free.excess_after, free.iterations) == (timed.excess_after, timed.iterations)


def test_solve_hands_the_repair_its_deadline(monkeypatch):
    seen = []
    real = F.repair_point

    def spy(*a, **k):
        seen.append(k.get("deadline"))
        return real(*a, **k)

    monkeypatch.setattr(F, "repair_point", spy)
    m = dm.Model("t2522")
    x = m.continuous("x", lb=0.0, ub=4.0)
    y = m.continuous("y", lb=0.0, ub=4.0)
    m.subject_to(x * y >= 1.0)
    m.minimize(x + y)
    t0 = time.perf_counter()
    m.solve(time_limit=20.0)
    t1 = time.perf_counter()
    assert seen, "the published-incumbent repair never ran"
    for d in seen:
        assert d is not None
        assert t0 + 20.0 <= d <= t1 + 20.0


@pytest.mark.parametrize("more, better", [(1e-9, True), (1e-3, False)])
def test_two_repairs_with_the_same_excess_are_judged_by_their_value(monkeypatch, more, better):
    """#2925: where rows contradict each other in their last digits, both repairs end at that
    floor, and the one at the bound was dropped for being 1e-16 above the other. The solve of
    ``maxmineig2`` published 0.39738 instead of its optimum, 0.39551."""
    m = dm.Model("floor")
    x = m.continuous("x", shape=(2,), lb=0, ub=10)
    m.subject_to(x[0] + x[1] == 1)
    m.minimize(x[0])
    first, second = np.array([0.4, 0.6]), np.array([0.0, 1.0])
    answers = [(first, 5e-9, 1, None), (second, 5e-9 * (1 + more), 1, None)]
    monkeypatch.setattr(F, "_newton_repair", lambda *a, **k: answers.pop(0))
    rep = F.repair_point(m, np.array([0.001, 0.5]), evaluator=make_evaluator(m))
    assert answers == [] and np.array_equal(rep.x, second if better else first)
