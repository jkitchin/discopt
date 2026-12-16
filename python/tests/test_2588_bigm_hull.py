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
* the right-hand-side proof: :func:`_exact_bound` never returns a bound below
  the true maximum whatever multipliers it is handed (garbage included), an empty
  option is skipped only with a Farkas certificate, and a solve whose LP returns
  wrong multipliers yields valid rows or none, never an invalid one;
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


def test_flag_is_on_by_default_with_an_opt_out(monkeypatch):
    monkeypatch.delenv(BH.FLAG, raising=False)
    assert BH.enabled()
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


def test_points_slightly_outside_the_selector_box_satisfy_every_row():
    """An NLP solver may return a selector a hair outside ``[0, 1]`` (Ipopt's
    ``bound_relax_factor``), and the solve reports such a point as returned. Every
    row must hold on the whole set the solver accepts near each option: the block's
    rows relaxed by ``FEAS_TOL``, its continuous box by the same, and each selector
    within ``INT_TOL`` of its value *on both sides of* ``[0, 1]`` (#2594 review,
    item 3). Exact: an LP maximizes each row over that set. Before the fix the
    option sets stopped at ``[0, 1]`` and 56 of rsyn0805m's 196 checks exceeded the
    rhs, by up to 3e-5 relative (sampling missed them: only extreme points do)."""
    from discopt.modeling.core import from_nl

    m = from_nl(str(RSYN))
    blocks, rows, (_c, lb, ub), _rep = BH.find_blocks(m)
    n_checks, seen = 0, set()
    for blk in blocks:
        L = BH._local(blk, rows, lb, ub)
        if BH._signature(L) in seen:
            continue
        seen.add(BH._signature(L))
        local, reason = BH.block_cuts(L)
        if reason is not None:
            continue
        A, b, _, _ = BH._split(L, widen=BH.FEAS_TOL)
        box = [
            (
                None if not np.isfinite(lo) else lo - BH.FEAS_TOL * max(1.0, abs(lo)),
                None if not np.isfinite(hi) else hi + BH.FEAS_TOL * max(1.0, abs(hi)),
            )
            for lo, hi in zip(L.lb, L.ub)
        ]
        for j in BH._options(L):
            sel = [
                (v - BH.INT_TOL, v + BH.INT_TOL)
                for v in (1.0 if i == j else 0.0 for i in range(L.k))
            ]
            for alpha, rhs in local:
                r = linprog(-np.asarray(alpha), A_ub=A, b_ub=b, bounds=box + sel, method="highs")
                if r.status == 2:
                    continue  # this option's accepted set is empty
                assert r.status == 0
                assert -r.fun <= rhs + 1e-9 * max(1.0, abs(rhs)), (
                    f"option {j}: row max {-r.fun} > rhs {rhs}"
                )
                n_checks += 1
    assert n_checks >= 150


def test_repr_in_another_variable_order_is_refused(monkeypatch, caplog):
    """The rows are read off the repr by column index. A repr whose variable blocks
    match the model's in count but not in order would put every row on the wrong
    columns; the pass declines instead (#2594 review, item 1). Before the check,
    only the column count was compared and the swapped repr's rows were returned."""
    import logging

    import discopt._repr_cache as RC
    from discopt._rust import model_to_repr

    def build(order):
        m = dm.Model("order")
        made = {}
        for name in order:
            if name == "x":
                made[name] = m.continuous("x", lb=0.0, ub=10.0, shape=(2,))
            else:
                made[name] = m.binary("y", shape=(2,))
        x, y = made["x"], made["y"]
        for j in range(2):
            m.subject_to(x[j] <= 10.0 * y[j])
        m.subject_to(y[0] + y[1] <= 1)
        m.minimize(-x[0] - x[1])
        return m

    model = build(("x", "y"))
    swapped = model_to_repr(build(("y", "x")), None)
    n = len(BH._flat_columns(model)[0])
    assert int(swapped.n_vars) == n  # the old count check alone would accept it
    assert BH._linear_rows(model, n) is not None
    monkeypatch.setattr(RC, "readonly_model_repr", lambda _m: swapped)
    with caplog.at_level(logging.WARNING, logger=BH.logger.name):
        assert BH._linear_rows(model, n) is None
    assert "not in its variable space" in caplog.text


def test_exact_bound_is_never_below_the_true_maximum():
    """Weak duality in rationals: any multipliers give a valid bound or None."""
    from fractions import Fraction

    rng = np.random.default_rng(11)
    n_valid = n_tight = 0
    for _trial in range(60):
        n, m = 3, 6
        A = rng.normal(size=(m, n)).round(3)
        x0 = rng.uniform(-1, 1, size=n)
        b = A @ x0 + rng.uniform(0.1, 1.0, size=m)
        bounds = [(-5.0, 5.0), (-4.0, 6.0), (-3.0, 3.5)]
        alpha = rng.normal(size=n)
        r = linprog(-alpha, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        assert r.status == 0
        true = -r.fun
        lam_lp = -np.asarray(r.ineqlin.marginals)
        garbage = (
            lam_lp,
            lam_lp * 1.1,
            lam_lp + rng.uniform(0, 0.1, size=m),
            rng.uniform(-1, 1, size=m),
            np.zeros(m),
        )
        for lam in garbage:
            ub, unpaid = BH._exact_bound(alpha, A, b, bounds, lam)
            assert ub is not None and not unpaid  # every column is boxed
            assert isinstance(ub, Fraction)
            # The LP's own value is within its tolerance of the true maximum.
            assert float(ub) >= true - 1e-9 * (1 + abs(true))
            n_valid += 1
        ub, _ = BH._exact_bound(alpha, A, b, bounds, lam_lp)
        if float(ub) <= true + 1e-7 * (1 + abs(true)):
            n_tight += 1
    assert n_valid == 300 and n_tight >= 50

    # A column with no finite bound in the residual's direction cannot pay for it:
    # the bound is withheld and the column named, never a finite guess.
    A = np.array([[1.0, 1.0]])
    ub, unpaid = BH._exact_bound(
        np.array([1.0, 2.0]), A, np.array([1.0]), [(0.0, None), (0.0, None)], np.array([1.0])
    )
    assert ub is None and set(unpaid) == {1}
    ub, unpaid = BH._exact_bound(
        np.array([1.0, 1.0]), A, np.array([1.0]), [(0.0, None), (0.0, None)], np.array([1.0])
    )
    assert ub == 1 and not unpaid


def test_infeasible_option_is_skipped_only_with_a_farkas_certificate():
    m = dm.Model("farkas")
    x = m.continuous("x", lb=0.0, ub=100.0)
    y = m.binary("y", shape=(2,))
    # Option 0 asks x >= 60 and x <= 50: empty. Option 1: x in [0, 100].
    m.subject_to(x >= 60.0 * y[0])
    m.subject_to(x <= 50.0 * y[0] + 100.0 * y[1])
    m.subject_to(y[0] + y[1] <= 1)
    m.minimize(x)
    blocks, rows, (_cols, lb, ub), _rep = BH.find_blocks(m)
    assert len(blocks) == 1
    L = BH._local(blocks[0], rows, lb, ub)
    opts = BH._widened_options(L)
    flags = [o.proven_empty() for o in opts]
    assert flags == [True, False, False], flags  # option 0, option 1, off state


def test_wrong_lp_multipliers_cannot_produce_an_invalid_row(monkeypatch):
    """The LP is only a hint. Hand the certifier garbage multipliers and no basis:
    every row that survives must still hold at every exact feasible point."""
    rng = np.random.default_rng(3)
    real = BH._LP.solve_with_duals

    def lying(self, c):
        st, fun, x, y = real(self, c)
        self.last_basis = None
        if y is not None:
            y = y * rng.uniform(0.0, 2.0, size=y.shape) - rng.uniform(0, 0.5, size=y.shape)
        return st, fun, x, y

    monkeypatch.setattr(BH._LP, "solve_with_duals", lying)
    m = _unit_model()
    cuts, _rep = BH.compute_hull_cuts(m)
    A, b = _cut_matrix(cuts, 4)
    n_points = 0
    for (lo, hi), a, ys in (((0, 50), 0.80, (1, 0)), ((0, 175), 0.85, (0, 1)), ((0, 0), 0, (0, 0))):
        for x in np.linspace(lo, hi, 51):
            p = np.array([x, a * x, *ys], dtype=float)
            assert np.all(A @ p <= b), "a row certified from wrong multipliers is invalid"
            n_points += 1
    assert n_points == 153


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
    # Every pool row is proven: the exact certificate drops none of the 49.
    assert BH.compute_hull_cuts(m)[1].n_cuts == 49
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


def test_dense_multiplier_fit_terminates_on_a_rank_deficient_system():
    """Found while measuring #2588: SciPy's default ``lsq_linear`` (``trf``) never
    returned on this system (the active-set stationarity fit of ``rsyn0805m``'s
    continuous relaxation with its hull rows; 170 x 134, rank 129, residual ~0):
    ``trf_linear.backtracking`` halves the step with no floor and loops forever once
    it underflows. ``bounded_least_squares`` uses ``bvls`` for a dense system."""
    import time

    import scipy.sparse as sp
    from discopt._dual_recovery import bounded_least_squares

    d = np.load(DATA / "lsq_trf_hang.npz")
    A = sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"])).toarray()
    assert A.shape == (170, 134) and np.linalg.matrix_rank(A) == 129
    t0 = time.perf_counter()
    fit = bounded_least_squares(A, d["b"], d["lo"], d["hi"])
    assert time.perf_counter() - t0 < 10.0
    assert np.all(fit.x >= d["lo"]) and np.all(fit.x <= d["hi"])
    assert float(np.max(np.abs(A @ fit.x - d["b"]))) < 1e-8


def test_work_budget_is_deterministic_and_truncates():
    """#912: the pool's work is an LP-solve count, not a clock. The same budget
    gives the same rows on any machine; a smaller one stops early and keeps only
    rows already proven."""
    from discopt.modeling.core import from_nl

    m = from_nl(str(RSYN))
    full, rep_full = BH.compute_hull_cuts(m)
    assert not rep_full.abandoned and rep_full.n_lp_solves > 0
    budget = rep_full.n_lp_solves // 3
    a, rep_a = BH.compute_hull_cuts(m, max_lp_solves=budget)
    b, rep_b = BH.compute_hull_cuts(m, max_lp_solves=budget)
    assert rep_a.abandoned and 0 < len(a) < len(full)
    assert a == b and rep_a.n_lp_solves == rep_b.n_lp_solves
    assert set(a) <= set(full)


def test_relaxation_hint_warm_starts_only_the_root_relaxation():
    from discopt.modeling.core import from_nl
    from discopt.solvers.oa import _decompose_model, _root_relaxation_start

    m = from_nl(str(RSYN))
    new, rep = BH.add_hull_cuts(m)
    assert rep.n_cuts > 0 and rep.n_rounds >= 1
    hint = getattr(new, BH.RELAXATION_HINT)
    assert not hasattr(m, BH.RELAXATION_HINT), "the caller's model must not be touched"
    d = _decompose_model(new)
    assert hint.shape == d.lb.shape
    got = _root_relaxation_start(new, None, d)
    assert np.array_equal(got, np.clip(hint, d.lb, d.ub))
    user = np.zeros_like(hint)
    assert _root_relaxation_start(new, user, d) is user, "the caller's point wins"
    setattr(new, BH.RELAXATION_HINT, hint[:-1])
    assert _root_relaxation_start(new, None, d) is None, "a mis-shaped hint is ignored"


def test_membership_test_skips_only_blocks_whose_rows_cannot_be_violated():
    """The lazy pool computes a block's geometry only when the point lies outside
    its hull. Pinned against the full pool: every point the test calls inside
    satisfies every row; the issue's fractional point is outside; points on the
    selector simplex's interior combinations of option points are inside."""
    m = _unit_model()
    blocks, rows, (_cols, lb, ub), _rep = BH.find_blocks(m)
    L = BH._local(blocks[0], rows, lb, ub)
    cuts, _ = BH.compute_hull_cuts(m)
    A, b = _cut_matrix(cuts, 4)
    order = list(blocks[0].V) + list(blocks[0].group)
    assert order == [0, 1, 2, 3]
    # The issue's point: big-M feasible, outside the hull.
    assert BH._block_outside_hull(L, np.array([0.0, 10.0]), np.array([0.5, 0.5]))
    rng = np.random.default_rng(5)
    n_inside = n_outside = 0
    for _ in range(300):
        # A convex combination of option points (mode 1, mode 2, off): inside.
        w = rng.dirichlet(np.ones(3))
        x1, x2 = rng.uniform(0, 50), rng.uniform(0, 175)
        p = w[0] * np.array([x1, 0.80 * x1, 1, 0]) + w[1] * np.array([x2, 0.85 * x2, 0, 1])
        assert not BH._block_outside_hull(L, p[:2], p[2:]), p
        assert np.all(A @ p <= b + 1e-9)
        n_inside += 1
        # Move z off the hull: outside, and some row says so.
        q = p + np.array([0.0, 5.0 + rng.uniform(0, 5), 0, 0])
        if np.any(A @ q > b + 1e-6):
            assert BH._block_outside_hull(L, q[:2], q[2:]), q
            n_outside += 1
    assert n_inside == 300 and n_outside > 100


@pytest.mark.smoke
def test_relaxation_point_does_not_classify_convexity(monkeypatch):
    """The separation's relaxation solve needs the evaluator and the box, not the OA
    convexity mask: classifying it (an LP per affine operand, redone each round)
    took ~200 s of a 30 s solve on routingdelay_bigm, for 0 rows. The rows are the
    same without it."""
    import discopt._relax.convexity as CV

    want, rep0 = BH.add_hull_cuts(_unit_model())
    assert rep0.n_cuts > 0

    def refuse(*a, **k):
        raise AssertionError("the hull pass classified convexity")

    monkeypatch.setattr(CV, "classify_oa_cut_convexity", refuse)
    monkeypatch.setattr(CV, "classify_constraint", refuse)
    got, rep = BH.add_hull_cuts(_unit_model())
    assert rep.n_cuts == rep0.n_cuts
    n = len(_unit_model()._constraints)
    assert [repr(c.body) + c.sense + repr(c.rhs) for c in got._constraints[n:]] == [
        repr(c.body) + c.sense + repr(c.rhs) for c in want._constraints[n:]
    ]
