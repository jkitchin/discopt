"""#2588: projected hull cuts for disjunctions written as big-M rows.

``_relax/bigm_hull.py`` (``DISCOPT_BIGM_HULL_CUTS``, default OFF) recognises a
selector group plus the affine rows it controls and adds facets of the convex hull
of the alternatives on the original columns. These tests pin:

* the issue's example: the hull rows exclude ``x=0, z=10, y=(1/2, 1/2)`` and imply
  ``z <= 0.85 x`` and ``z - 0.80 x <= 8.75 y2``;
* a differential bound test: on random objectives over the block, the bound with
  the rows is at most the big-M bound and at least the true disjunctive optimum
  (and equals it, up to the tolerance widening, because the facets are exact);
* feasible-point sampling: every exact option point, every convex combination
  across options at integral ``y``, and points accepted within the solver's
  tolerances satisfy every row;
* the recogniser's gates (unbounded option, an integer outside the group,
  no group) and that the flag is off by default;
* end to end on ``rsyn0805m`` (minlplib.org, 13 kB): the continuous relaxation
  drops from 2111.02 to below 1680 (the extended hull gives 1677.6) and the flagged
  solve certifies the reference optimum 1296.1206 with the solution layout and the
  caller's dual keys unchanged.
"""

from __future__ import annotations

from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import bigm_hull as BH
from scipy.optimize import linprog

DATA = Path(__file__).parent / "data" / "issue_2588"
RSYN = DATA / "rsyn0805m.nl"
RSYN_OPT = 1296.1206030000  # minlplib.solu, =opt=


def _unit_model(off_state: bool = True):
    """The issue's unit: off, or mode 1 (x <= 50, z = 0.80 x), or mode 2
    (x <= 175, z = 0.85 x), written with big-M = 100."""
    m = dm.Model("unit")
    x = m.continuous("x", lb=0.0, ub=175.0)
    z = m.continuous("z", lb=0.0, ub=148.75)
    y = m.binary("y", shape=(2,))
    M = 100.0
    for j, a in enumerate((0.80, 0.85)):
        m.subject_to(z - a * x <= M * (1 - y[j]))
        m.subject_to(a * x - z <= M * (1 - y[j]))
    m.subject_to(x <= 50.0 * y[0] + 175.0 * y[1])
    m.subject_to(z <= 40.0 * y[0] + 148.75 * y[1])
    if off_state:
        m.subject_to(y[0] + y[1] <= 1)
    else:
        m.subject_to(y[0] + y[1] == 1)
    m.maximize(z - 0.5 * x)
    return m


def _cut_matrix(cuts, n):
    A = np.zeros((len(cuts), n))
    b = np.zeros(len(cuts))
    for i, c in enumerate(cuts):
        A[i, list(c.cols)] = c.coefs
        b[i] = c.rhs
    return A, b


def _model_lp(model):
    """The model's affine rows as ``A_ub x <= b_ub``, ``A_eq x == b_eq``, bounds."""
    cols, isint, _isbin, lb, ub = BH._flat_columns(model)
    n = len(cols)
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    rows = BH._linear_rows(model, n)
    assert rows is not None
    for terms, sense, rhs, _ in rows:
        a = np.zeros(n)
        for k, v in terms.items():
            a[k] = v
        if sense == "<=":
            A_ub.append(a)
            b_ub.append(rhs)
        elif sense == ">=":
            A_ub.append(-a)
            b_ub.append(-rhs)
        else:
            A_eq.append(a)
            b_eq.append(rhs)
    bounds = [(lo, hi) for lo, hi in zip(lb, ub)]
    return np.array(A_ub), np.array(b_ub), np.array(A_eq).reshape(-1, n), np.array(b_eq), bounds


def _lp_max(c, A_ub, b_ub, A_eq, b_eq, bounds):
    r = linprog(
        -c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq if len(A_eq) else None,
        b_eq=b_eq if len(b_eq) else None,
        bounds=bounds,
        method="highs",
    )
    assert r.status == 0, r.message
    return -r.fun


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv(BH.FLAG, raising=False)
    assert not BH.enabled()
    monkeypatch.setenv(BH.FLAG, "0")
    assert not BH.enabled()
    monkeypatch.setenv(BH.FLAG, "1")
    assert BH.enabled()


def test_issue_example_rows_exclude_the_fractional_point():
    m = _unit_model()
    cuts, rep = BH.compute_hull_cuts(m)
    assert rep.n_blocks == 1 and rep.n_blocks_with_cuts == 1 and rep.n_cuts > 0
    A, b = _cut_matrix(cuts, 4)  # columns: x, z, y0, y1
    # The point every big-M row and the separate bounds admit.
    p = np.array([0.0, 10.0, 0.5, 0.5])
    A_ub, b_ub, A_eq, b_eq, _bounds = _model_lp(m)
    assert np.all(A_ub @ p <= b_ub + 1e-9), "the example point must satisfy the big-M rows"
    assert np.max(A @ p - b) > 1.0, "a hull row must cut it off"

    # With the rows, the LP implies the two joint bounds the issue names.
    A2, b2 = np.vstack([A_ub, A]), np.concatenate([b_ub, b])
    bounds = [(0, 175), (0, 148.75), (0, 1), (0, 1)]
    implied = [
        (np.array([-0.85, 1.0, 0.0, 0.0]), 0.0),  # z <= 0.85 x
        (np.array([-0.80, 1.0, 0.0, -8.75]), 0.0),  # z - 0.80 x <= 8.75 y2
    ]
    n_checked = 0
    # Up to the widening that keeps tolerance-accepted points: a selector drift of
    # INT_TOL through big-M = 100 moves z by 1e-3, plus FEAS_TOL on the rows
    # (measured residual 1.9e-3).
    for c, target in implied:
        assert _lp_max(c, A2, b2, A_eq, b_eq, bounds) <= target + 5e-3
        assert _lp_max(c, A_ub, b_ub, A_eq, b_eq, bounds) > target + 1.0  # big-M alone: no
        n_checked += 1
    assert n_checked == 2


@pytest.mark.parametrize("off_state", [True, False])
def test_differential_bound_and_exactness(off_state):
    m = _unit_model(off_state)
    cuts, _rep = BH.compute_hull_cuts(m)
    A, b = _cut_matrix(cuts, 4)
    A_ub, b_ub, A_eq, b_eq, bounds = _model_lp(m)
    A2, b2 = np.vstack([A_ub, A]), np.concatenate([b_ub, b])
    rng = np.random.default_rng(2588)
    n_checked = 0
    for _ in range(40):
        c = rng.normal(size=4)
        old = _lp_max(c, A_ub, b_ub, A_eq, b_eq, bounds)
        new = _lp_max(c, A2, b2, A_eq, b_eq, bounds)
        # True disjunctive optimum: the best option with y fixed integral.
        choices = [(1.0, 0.0), (0.0, 1.0)] + ([(0.0, 0.0)] if off_state else [])
        true = max(
            _lp_max(c, A_ub, b_ub, A_eq, b_eq, bounds[:2] + [(y0, y0), (y1, y1)])
            for y0, y1 in choices
        )
        assert new <= old + 1e-7 * (1 + abs(old))
        assert new >= true - 1e-7 * (1 + abs(true)), "a hull row cut off a feasible point"
        # Exact hull, up to the FEAS_TOL / INT_TOL widening of the right-hand sides.
        assert new <= true + 1e-2 * (1 + abs(true))
        n_checked += 1
    assert n_checked == 40


def test_feasible_points_and_tolerance_points_satisfy_every_row():
    m = _unit_model()
    cuts, _rep = BH.compute_hull_cuts(m)
    A, b = _cut_matrix(cuts, 4)
    A_ub, b_ub, _A_eq, _b_eq, _bounds = _model_lp(m)
    rng = np.random.default_rng(7)
    options = [  # (x range, z = a x, y)
        ((0.0, 50.0), 0.80, (1.0, 0.0)),
        ((0.0, 175.0), 0.85, (0.0, 1.0)),
        ((0.0, 0.0), 0.0, (0.0, 0.0)),
    ]
    n_points = 0
    for (lo, hi), a, (y0, y1) in options:
        for _ in range(200):
            x = rng.uniform(lo, hi)
            p = np.array([x, a * x, y0, y1])
            assert np.all(A_ub @ p <= b_ub + 1e-9)
            assert np.all(A @ p <= b), "an exact feasible point violates a hull row"
            n_points += 1
    # Points the solver accepts: selectors within INT_TOL of integral, rows within
    # FEAS_TOL (relative to max(1, |rhs|)). Rejection-sample them near each option.
    n_tol = 0
    for (lo, hi), a, (y0, y1) in options:
        for _ in range(2000):
            x = rng.uniform(lo, hi) + rng.uniform(-1e-6, 1e-6)
            z = a * x + rng.uniform(-2e-6, 2e-6)
            ys = np.array([y0, y1]) + rng.uniform(-BH.INT_TOL, BH.INT_TOL, size=2)
            p = np.array([x, z, *ys])
            if np.any(ys < 0) or np.any(ys > 1) or x < 0 or z < 0:
                continue
            if np.any(A_ub @ p > b_ub + BH.FEAS_TOL * np.maximum(1.0, np.abs(b_ub))):
                continue
            assert np.all(A @ p <= b), "a tolerance-accepted point violates a hull row"
            n_tol += 1
    assert n_points == 600 and n_tol > 500


def test_truly_unbounded_option_is_skipped():
    m = dm.Model("free")
    x = m.continuous("x", lb=0.0)
    z = m.continuous("z", lb=0.0)
    y = m.binary("y", shape=(2,))
    # Neither option bounds x (or z): the option polytopes are unbounded.
    m.subject_to(z - 2.0 * x <= 100 * (1 - y[0]))
    m.subject_to(y[0] + y[1] == 1)
    m.minimize(z)
    cuts, rep = BH.compute_hull_cuts(m)
    assert cuts == []
    assert rep.skipped.get("option_unbounded_or_unresolved", 0) == 1


def test_row_with_an_integer_outside_the_group_is_not_in_the_block():
    m = dm.Model("outside")
    x = m.continuous("x", lb=0.0, ub=10.0)
    y = m.binary("y", shape=(2,))
    w = m.binary("w")
    m.subject_to(x <= 10 * y[0] + 2 * w)  # w is not in the group: excluded
    m.subject_to(y[0] + y[1] == 1)
    m.minimize(x)
    blocks, _rows, _cols, rep = BH.find_blocks(m)
    assert rep.n_groups == 1
    assert blocks == []
    assert rep.skipped.get("no_continuous") == 1


def test_no_group_returns_the_model_itself():
    m = dm.Model("plain")
    x = m.continuous("x", lb=0.0, ub=1.0)
    m.subject_to(x <= 0.5)
    m.minimize(-x)
    new, rep = BH.add_hull_cuts(m)
    assert new is m and rep.n_cuts == 0 and rep.n_groups == 0


def test_rsyn0805m_relaxation_and_flagged_solve(monkeypatch):
    import discopt.transformations as dt
    from discopt.modeling.core import from_nl

    m = from_nl(str(RSYN))
    n_rows = len(m._constraints)
    new, rep = BH.add_hull_cuts(m)
    assert rep.n_blocks == 9 and rep.n_cuts > 0
    assert len(m._constraints) == n_rows, "the caller's model must not be mutated"
    assert len(new._constraints) == n_rows + rep.n_cuts

    r0 = dt.create_using("core.relax_integrality", m).solve(time_limit=60)
    r1 = dt.create_using("core.relax_integrality", new).solve(time_limit=60)
    assert r0.objective == pytest.approx(2111.0247, rel=1e-5)
    assert RSYN_OPT - 1e-4 <= r1.objective <= 1680.0  # extended hull: 1677.6

    monkeypatch.setenv(BH.FLAG, "1")
    res = from_nl(str(RSYN)).solve(time_limit=60)
    assert str(res.status).endswith("optimal")
    assert res.objective == pytest.approx(RSYN_OPT, rel=1e-6)
    assert res.bound >= RSYN_OPT - 1e-6 * RSYN_OPT
    assert len(res.x) == 170
    assert not any(str(k).startswith(BH.ROW_PREFIX) for k in (res.constraint_duals or {}))


def test_separation_adds_rows_violated_at_the_relaxation_point():
    m = _unit_model()  # max z - 0.5 x: the relaxation optimum is fractional
    new, rep = BH.add_hull_cuts(m)
    assert rep.n_pool > 0 and rep.n_rounds >= 1
    assert 0 < rep.n_cuts <= rep.n_pool
    assert new is not m and len(new._constraints) == len(m._constraints) + rep.n_cuts


def test_separation_adds_nothing_when_the_model_already_implies_the_pool():
    # The slay/clay finding (performance-plan.md §158): rows the rest of the model
    # already implies are never violated at its relaxation optimum, cost LP work at
    # every node, and must not be added. Make that literal: write the pool into the
    # model as ordinary rows, then ask again.
    m = _unit_model()
    pool, _rep = BH.compute_hull_cuts(m)
    cols, *_ = BH._flat_columns(m)
    for cut in pool:
        m.subject_to(sum(c * cols[j] for j, c in zip(cut.cols, cut.coefs)) <= cut.rhs)
    new, rep = BH.add_hull_cuts(m)
    assert rep.n_pool > 0 and rep.n_rounds == 1
    assert rep.n_cuts == 0 and new is m
