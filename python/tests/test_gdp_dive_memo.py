"""The GDP configuration dive does not re-solve a configuration it has already solved.

``one_hot_config_dive`` restarts with randomised decision orders until its deadline
or ``max_restarts``. With few configurations, almost every restart completes one it
has already handed to the sub-NLP, and solves it again: measured on gdplib under
big-M, 15 of 26 dive sub-NLP solves on ``eight_process`` and 16 of 19 on
``modprodnet`` (one disjunction) were repeats, and the dive ran to the seed
deadline each time. ``DISCOPT_GDP_DIVE_MEMO`` (default ON) remembers each completed
configuration's first-start outcome and stops the dive once every configuration has
been completed. A stall-count stop was rejected: on this model it quit before the
randomised restarts reached the better disjunct (4.0 instead of 3.25).

Pinned on a synthetic model with one disjunction (two configurations), not on a
named instance (CLAUDE.md section 2).
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.primal_heuristics import cached_evaluator, one_hot_config_dive


def _one_disjunction():
    """min (x-1)^2 + 3 y1 + z^2 s.t. y0 + y1 = 1, x <= 4 y0 + 0.5 (big-M), z >= 2 - 2 y1."""
    m = dm.Model("one_disjunction")
    y = m.binary("y", 2)
    x = m.continuous("x", lb=0.0, ub=5.0)
    z = m.continuous("z", lb=0.0, ub=5.0)
    m.subject_to(y[0] + y[1] == 1)
    m.subject_to(x <= 4.0 * y[0] + 0.5)
    m.subject_to(z >= 2.0 - 2.0 * y[1])
    m.minimize((x - 1.0) ** 2 + 3.0 * y[1] + z * z)
    return m


def _dive(monkeypatch, memo: str):
    monkeypatch.setenv("DISCOPT_GDP_DIVE_MEMO", memo)
    m = _one_disjunction()
    stats: dict = {}
    n = len(m._variables)
    x0 = np.full(sum(int(np.prod(v.shape)) if v.shape else 1 for v in m._variables), 0.5)
    assert n >= 3
    res = one_hot_config_dive(
        m,
        x0,
        evaluator=cached_evaluator(m),
        deadline=time.perf_counter() + 120.0,
        max_restarts=40,
        stats=stats,
    )
    return res, stats


def test_memo_stops_resolving_repeated_configurations(monkeypatch):
    res_on, st_on = _dive(monkeypatch, "1")
    res_off, st_off = _dive(monkeypatch, "0")

    # The probe fired: both arms solved at least one configuration and found a point.
    assert res_on and res_off
    assert st_off["attempted"] >= 20, st_off  # the memo-less dive re-solves every restart
    assert "repeats" not in st_off or st_off["repeats"] == 0

    assert st_on["stop"] == "exhausted", st_on
    assert st_on["distinct"] == 2
    # Each distinct configuration costs at most its two starts.
    assert st_on["attempted"] <= 2 * st_on["distinct"], st_on

    # Same best point either way: the memo only drops solves that repeat one.
    best_on = min(o for _, o in res_on)
    best_off = min(o for _, o in res_off)
    assert best_on == pytest.approx(best_off, rel=1e-6, abs=1e-8)


def test_memo_opt_out_restores_the_restart_cap(monkeypatch):
    _, st = _dive(monkeypatch, "0")
    assert st["stop"] == "restart cap", st
