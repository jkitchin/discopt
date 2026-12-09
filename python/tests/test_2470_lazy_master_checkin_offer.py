"""#2470: the in-house lazy master's check-in offer and restart gate.

Two hooks the LP/NLP-BB route's HiGHS primal phase needs so that it can run inside
the in-house tree instead of stopping it:

* ``incumbent_at_checkin``: the #2302 ``incumbent_callback`` is also asked at every
  batch boundary, not only after a veto, so a point found outside the tree's own
  separations reaches the running tree. The offer is held to the same tests as a
  post-veto offer (box, integrality, every row, then the separator).
* ``restart_allowed``: asked at a veto that would request a #2223 restart; ``False``
  keeps the running tree. On ``m7`` (30 s) a restart after the phase discarded a
  2,679-node tree and the route lost its certificate; without it, certified.

Off (the defaults), neither hook is consulted and the search is unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt.solvers import SolveStatus

ms = pytest.importorskip("discopt.solvers.milp_simplex")


def _instance(seed: int = 2470):
    """max value over x in {0..2}^8: one static knapsack row, four hidden rows."""
    rng = np.random.default_rng(seed)
    n = 8
    c = -rng.integers(5, 40, n).astype(float)
    A = rng.integers(1, 20, (1, n)).astype(float)
    b = np.array([A.sum() * 0.9])
    H = rng.integers(1, 20, (4, n)).astype(float)
    h = H.sum(axis=1) * 0.45
    return c, A, b, H, h, [(0, 2)] * n, np.ones(n)


def _reference(c, A_ub, b_ub, bounds, integ):
    ref = ms.solve_milp(
        c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, integrality=integ, gap_tolerance=1e-9
    )
    assert ref.status == SolveStatus.OPTIMAL
    return float(ref.objective), np.asarray(ref.x, dtype=float)


def _hidden_separator(H, h, log):
    def lazy(x):
        log["calls"] += 1
        viol = H @ x - h
        r = int(np.argmax(viol))
        if viol[r] > 1e-9:
            log["vetoes"] += 1
            return [(H[r], float(h[r]))]
        return None

    return lazy


def test_restart_gate_false_keeps_one_tree(monkeypatch):
    c, A, b, H, h, bounds, integ = _instance()
    opt, _ = _reference(c, np.vstack([A, H]), np.concatenate([b, h]), bounds, integ)
    monkeypatch.setenv("DISCOPT_MILP_LAZY_RESTARTS", "3")
    gate_calls = [0]

    def gate():
        gate_calls[0] += 1
        return False

    log = {"calls": 0, "vetoes": 0}
    res = ms.solve_milp_with_lazy_cuts(
        c,
        A_ub=A,
        b_ub=b,
        bounds=bounds,
        integrality=integ,
        gap_tolerance=1e-9,
        lazy_callback=_hidden_separator(H, h, log),
        restart_allowed=gate,
    )
    # The probe fired (CLAUDE.md section 6): vetoes happened and asked the gate.
    assert log["vetoes"] > 0 and gate_calls[0] == log["vetoes"]
    assert res.callback_stats["restarts"] == 0
    assert res.status == SolveStatus.OPTIMAL
    assert res.objective == pytest.approx(opt, abs=1e-6)
    assert res.bound <= opt + 1e-6
    assert np.all(H @ res.x <= h + 1e-6)


def test_restart_gate_none_restarts_as_before(monkeypatch):
    c, A, b, H, h, bounds, integ = _instance()
    monkeypatch.setenv("DISCOPT_MILP_LAZY_RESTARTS", "3")
    log = {"calls": 0, "vetoes": 0}
    res = ms.solve_milp_with_lazy_cuts(
        c,
        A_ub=A,
        b_ub=b,
        bounds=bounds,
        integrality=integ,
        gap_tolerance=1e-9,
        lazy_callback=_hidden_separator(H, h, log),
    )
    assert log["vetoes"] > 0 and res.callback_stats["restarts"] >= 1


def _offer_solve(monkeypatch, offer_point, *, at_checkin: bool):
    """No hidden rows: the separator accepts every point, so no veto ever happens
    and the post-veto offer path is never taken; only the check-in path can ask."""
    c, A, b, H, h, bounds, integ = _instance()
    A_all, b_all = np.vstack([A, H]), np.concatenate([b, h])
    monkeypatch.setenv("DISCOPT_MILP_LAZY_RESTARTS", "0")
    # #2481: the engine's own heuristics (default ON under a lazy hook) solve this
    # small MILP before the tree reaches a check-in, so the offer is never asked.
    # Pinned off so the test exercises the check-in path it is about.
    monkeypatch.setenv("DISCOPT_MILP_LAZY_HEUR", "0")
    log = {"calls": 0, "vetoes": 0, "offers": 0}

    def offer():
        log["offers"] += 1
        return offer_point

    res = ms.solve_milp_with_lazy_cuts(
        c,
        A_ub=A_all,
        b_ub=b_all,
        bounds=bounds,
        integrality=integ,
        gap_tolerance=1e-9,
        lazy_callback=_hidden_separator(np.zeros((1, len(c))), np.zeros(1), log),
        incumbent_callback=offer,
        incumbent_at_checkin=at_checkin,
    )
    return res, log, A_all, b_all


def test_checkin_offer_is_asked_only_when_requested(monkeypatch):
    c, A, b, H, h, bounds, integ = _instance()
    opt, x_opt = _reference(c, np.vstack([A, H]), np.concatenate([b, h]), bounds, integ)
    off, log_off, _, _ = _offer_solve(monkeypatch, x_opt, at_checkin=False)
    assert log_off["vetoes"] == 0 and log_off["offers"] == 0
    assert off.callback_stats["incumbent_offer_calls"] == 0
    on, log_on, _, _ = _offer_solve(monkeypatch, x_opt, at_checkin=True)
    assert log_on["vetoes"] == 0 and log_on["offers"] > 0
    assert on.callback_stats["incumbent_offers"] > 0
    for res in (off, on):
        assert res.status == SolveStatus.OPTIMAL
        assert res.objective == pytest.approx(opt, abs=1e-6)


def test_checkin_offer_of_an_infeasible_point_is_not_adopted(monkeypatch):
    c, A, b, H, h, bounds, integ = _instance()
    opt, _ = _reference(c, np.vstack([A, H]), np.concatenate([b, h]), bounds, integ)
    bad = np.full(len(c), 2.0)  # every column at its upper bound
    _, _, A_all, b_all = _offer_solve(monkeypatch, None, at_checkin=False)
    assert np.any(A_all @ bad > b_all + 1e-6), "the probe point must violate a row"
    assert float(c @ bad) < opt - 1e-6, "the probe point must beat the optimum"
    res, log, _, _ = _offer_solve(monkeypatch, bad, at_checkin=True)
    assert log["offers"] > 0
    assert res.status == SolveStatus.OPTIMAL
    assert res.objective == pytest.approx(opt, abs=1e-6)
    assert np.all(A_all @ res.x <= b_all + 1e-6)
