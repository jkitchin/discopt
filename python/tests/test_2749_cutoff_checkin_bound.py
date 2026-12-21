"""Issue #2749: a lazy master's check-in carried a bound that holds only under the
seed's cutoff.

With ``DISCOPT_MILP_NOISE_RELAX_CUTOFF`` (default ON) the driver relaxes a noise
entry over the box a seeded incumbent's cutoff ``c x <= U`` implies. That
relaxation keeps only the original's points with ``c x <= U``, so its dual bound is
a bound on the original only once an incumbent at or below ``U`` is held.
``settle_cutoff`` withdrew the bound when the solve returned, but the
``terminate_callback`` check-ins carried it while the search ran.

Measured before the fix on the issue's reproducer below: the seed ``s = 0.5``
(``U ~ 0.5``) is vetoed by the lazy rows, the check-ins read
``[0.5, 0.5, 524288.0]`` against a true minimum of ``262144``, and the caller's
0.01% gap test against its own point ``P = 524320`` stopped the search. After the
fix every check-in reads ``-inf`` and the gap test never fires.

Follow-up: the search over the cutoff box ran to completion and returned 524320,
because the box (``s <= ~0.5``) holds nothing of the optimum. The driver now
searches again without it, seeded with that incumbent, and returns the true
minimum 262144 (uncertified: the ``-2**-36 s`` entry on the open column ``s``
keeps the #1296 gate standing).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

ms = pytest.importorskip("discopt.solvers.milp_simplex")

_D, _E, _M = 2.0**-18, 2.0**-36, 2.0**19
_P = _M + 32.0
_OPT = _D / _E  # 262144, attained at (1, 0, 262144)
_A = np.array([[1.0, 0.0, -_E], [0.0, 0.0, -1.0]])
_B = np.array([1.0 - _D, -0.5])
_GROUPS = [
    [(np.array([-_M, 32.0 * k, -1.0]), -_M + 16.0 * k) for k in (-1, 1)],
    [(np.array([-_M, 0.0, -1.0]), -_P)],
]
_START = np.array([0.0, 0.0, 0.5])


def _separate(v):
    for group in _GROUPS:
        cuts = [(a, h) for a, h in group if a @ v > h + 1e-9]
        if cuts:
            return cuts
    return []


def test_fixture_is_the_issue_witness():
    # Both claimed points are feasible on every row, and the start passes the static
    # rows but not the lazy ones (it is the seed the lazy hook vetoes).
    for w in ([1.0, 0.0, _OPT], [0.0, 0.0, _P]):
        w = np.array(w)
        assert (_A @ w <= _B).all()
        assert all(a @ w <= h for group in _GROUPS for a, h in group)
    assert (_A @ _START <= _B).all()
    assert _separate(_START)


def test_checkins_after_a_vetoed_seed_carry_no_invalid_bound():
    seen = []

    def stop(state):
        lower = state["dual_bound"]
        seen.append(lower)
        return lower is not None and math.isfinite(lower) and 0 <= _P - lower <= 1e-4 * _P

    r = ms.solve_milp_with_lazy_cuts(
        np.array([0.0, 0.0, 1.0]),
        A_ub=_A.copy(),
        b_ub=_B.copy(),
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, None)],
        integrality=np.array([1, 1, 0]),
        time_limit=5.0,
        gap_tolerance=1e-4,
        mip_start=_START.copy(),
        lazy_callback=_separate,
        terminate_callback=stop,
        restart_allowed=lambda: False,
    )
    assert seen, "the terminate callback never ran"
    bad = [x for x in seen if x is not None and math.isfinite(x) and x > _OPT * (1 + 1e-9)]
    assert not bad, f"check-in bound above the true minimum {_OPT}: {seen}"
    assert not r.callback_stats["terminated"], seen
    # The final result never claims more than the true minimum either.
    if r.bound is not None:
        assert r.bound <= _OPT * (1 + 1e-9), r


def test_search_past_a_vetoed_cutoff_finds_the_optimum():
    r = ms.solve_milp_with_lazy_cuts(
        np.array([0.0, 0.0, 1.0]),
        A_ub=_A.copy(),
        b_ub=_B.copy(),
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, None)],
        integrality=np.array([1, 1, 0]),
        time_limit=30.0,
        gap_tolerance=1e-4,
        mip_start=_START.copy(),
        lazy_callback=_separate,
    )
    assert r.objective is not None, r
    assert r.objective == pytest.approx(_OPT, rel=1e-6), r
    x = np.asarray(r.x)
    assert (_A @ x <= _B + 1e-6).all(), x
    assert not _separate(x), x
    if r.bound is not None:
        assert r.bound <= _OPT * (1 + 1e-9), r
