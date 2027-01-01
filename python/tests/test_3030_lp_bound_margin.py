"""#3030: the bound of an LP is the one its duals prove, with no margin beside the proof.

The safe dual bound was given less ``1e-12`` of the size of its terms, a guard from the time
when it was no proof (#1230). It has been one since #1956, and the margin stayed on every
bound. On an LP whose terms are ``2e8`` that is ``2e-4``: ``solve()`` published a bound that
far from the optimum it had, and with ``gap_tolerance=0`` it took its certificate back.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest

OPTIMUM = 1_600_001_000.0


def _issue_model(rows: int = 0) -> dm.Model:
    """The LP of the issue; ``rows=1`` adds a row that holds with room, ``rows=2`` one that
    holds with equality at the optimum as well."""
    m = dm.Model("scaling_lp")
    vol = m.continuous("vol", lb=0, ub=1e15)
    sales = m.continuous("sales", lb=0, ub=2e11)
    if rows > 0:
        m.subject_to(vol + sales <= 1e16)
    if rows > 1:
        m.subject_to(2 * sales <= 4e11)
    m.maximize(1.4e9 + 1e-3 * sales + 1e-12 * vol)
    return m


@pytest.mark.smoke
@pytest.mark.parametrize("rows", [0, 1, 2])
@pytest.mark.parametrize("gap", [0.0, 1e-9, 1e-4])
def test_the_bound_is_the_optimum_at_every_gap(gap, rows):
    r = _issue_model(rows).solve(gap_tolerance=gap)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == OPTIMUM
    assert r.bound == OPTIMUM


@pytest.mark.parametrize("gap", [0.0, 1e-9, 1e-4])
@pytest.mark.parametrize(
    "engine", ["rust", pytest.param("highs", marks=pytest.mark.requires_highs)]
)
def test_the_python_lp_routes_have_no_margin_either(engine, gap, python_routes, monkeypatch):
    monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    r = _issue_model(rows=1).solve(gap_tolerance=gap)
    assert "discopt-solver" not in r.algorithm_route, "the crate's route ran, not the Python one"
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(OPTIMUM, abs=1e-6)
    assert r.bound == pytest.approx(OPTIMUM, abs=1e-6)


def _known_optimum(seed: int, size: float):
    """An LP in whole numbers with a known optimum: ``min c x, A x >= b, 0 <= x <= 9`` with a
    point and duals that fit each other. Its optimum is about ``size``, and exact in floats."""
    rng = np.random.default_rng(seed)
    n, k = 6, 4
    A = rng.integers(-4, 5, size=(k, n))
    x = rng.integers(0, 10, size=n)
    y = rng.integers(0, 6, size=k) * rng.integers(0, 2, size=k)
    b = A @ x - np.where(y > 0, 0, rng.integers(0, 5, size=k))
    # A reduced cost is >= 0 at the lower bound, <= 0 at the upper one and 0 between them.
    z = rng.integers(1, 6, size=n) * np.where(x == 0, 1, np.where(x == 9, -1, 0))
    unit = int(size) // 100
    c = (A.T @ y + z) * unit
    return A, b, c, int(c @ x)


def test_the_bound_of_a_large_optimum_is_never_past_it_and_closes_the_gap():
    """No tolerance on the side that would make the bound false."""
    checked = 0
    for size in (1e4, 1e7, 1e10):
        for seed in range(12):
            A, b, c, optimum = _known_optimum(seed, size)
            m = dm.Model(f"known_{seed}")
            x = m.continuous("x", shape=(A.shape[1],), lb=0, ub=9)
            for row, side in zip(A, b):
                if np.any(row):
                    m.subject_to(sum(int(a) * x[j] for j, a in enumerate(row)) >= int(side))
            m.minimize(sum(int(v) * x[j] for j, v in enumerate(c)))
            # A hundredth of the margin that was on this bound, and more than the rounding of
            # the objective at its point, below which no gap is certified (#1551).
            gap = max(1e-6, 1e-14 * float(9 * np.abs(c).sum()))
            r = m.solve(gap_tolerance=1e-15, abs_gap_tolerance=gap)
            where = f"size {size:g}, seed {seed}"
            assert r.status == "optimal" and r.gap_certified, where
            assert r.bound is not None and r.bound <= optimum, where
            # What is left is the rounding of the duals, not 1e-12 of the terms.
            assert optimum - r.bound <= 1e-14 * max(abs(optimum), size), where
            checked += 1
    assert checked == 36
