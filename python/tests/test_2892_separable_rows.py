"""#2892: block epigraphs of separable convex rows in the OA master."""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax.separable_rows import SeparableRowEpigraph, separable_rows_enabled
from discopt._tape_nlp_evaluator import build_evaluator
from discopt.solvers.oa import solve_lp_nlp_bb


def _model(steep: float = 3.0, n: int = 4):
    """``sum log(1 + a_i x_i) >= r`` with switches ``x_i <= 5 b_i``, an integer block row and
    a two-variable block."""
    m = dm.Model("separable")
    x = m.continuous("x", shape=(n,), lb=0, ub=5)
    b = m.binary("b", shape=(n,))
    k = m.integer("k", shape=(2,), lb=-1, ub=3)
    a = [steep * (i + 1) for i in range(n)]
    for i in range(n):
        m.subject_to(x[i] <= 5 * b[i])
    m.subject_to(sum(dm.log(1 + a[i] * x[i]) for i in range(n)) >= 4.0)
    m.subject_to(dm.exp(0.5 * k[0]) + (k[1] - 1) ** 2 - 2 * x[0] <= 4.0)
    m.subject_to(dm.exp(x[0] - x[1]) + x[2] ** 2 + x[3] <= 9.0)
    m.minimize(sum((1 + 0.1 * i) * x[i] + 0.3 * b[i] for i in range(n)) - 0.2 * k[0] - 0.1 * k[1])
    return m


def _epigraph(m):
    ev = build_evaluator(m, lambda: None)
    lb = np.concatenate([np.ravel(v.lb) for v in m._variables]).astype(float)
    ub = np.concatenate([np.ravel(v.ub) for v in m._variables]).astype(float)
    senses = [c.sense for c in m._constraints]
    linear = [True] * len(senses)
    return SeparableRowEpigraph.build(m, ev, senses, linear, lb, ub), ev, lb, ub


def _dense(epi, start, n_master):
    rows = np.zeros((0, n_master))
    rhs = []
    for cols, vals, r in epi.entries(start):
        row = np.zeros(n_master)
        np.add.at(row, cols, vals)
        rows = np.vstack([rows, row])
        rhs.append(r)
    return rows, np.array(rhs)


@pytest.mark.parametrize("steep", [3.0, 1e8])
def test_no_feasible_point_is_cut(steep):
    m = _model(steep)
    epi, ev, lb, ub = _epigraph(m)
    assert epi is not None and epi.rows == [4, 5]  # row 6 has a two-variable block
    assert (epi._ind >= 0).sum() == 4 and epi._whole.sum() == 2
    rng = np.random.default_rng(1)
    for _ in range(40):  # tangents at fractional points of the box
        epi.add_point(lb + rng.random(lb.size) ** 3 * (ub - lb))
    assert len(epi.pool) > 30
    n = lb.size
    rows, rhs = _dense(epi, n, n + epi.n_cols)
    senses = np.array([1.0 if c.sense == "<=" else -1.0 for c in m._constraints])
    checked = 0
    for bits in itertools.product((0.0, 1.0), repeat=4):
        for _ in range(60):
            x = lb + rng.random(n) ** rng.integers(1, 12) * (ub - lb)
            x[4:8] = bits
            x[:4] *= x[4:8]
            x[8:] = np.round(x[8:])
            if np.any(senses * np.asarray(ev.evaluate_constraints(x)) > 0.0):
                continue
            z = np.concatenate([x, epi.start_values(x)])
            box = np.array(epi.bounds)
            assert np.all(z[n:] >= box[:, 0]) and np.all(z[n:] <= box[:, 1])
            slack = rows @ z - rhs
            assert slack.max() <= 1e-12 * (1.0 + np.abs(rows) @ np.abs(z)).max()
            checked += 1
    assert checked > 30


def test_integer_blocks_are_exact_at_integers():
    m = _model()
    epi, _ev, lb, _ub = _epigraph(m)
    ks = np.flatnonzero(epi._whole)
    for v in range(-1, 4):
        x = lb.copy()
        x[8:] = v + 0.5
        epi.add_point(x)
    f = {0: lambda v: np.exp(0.5 * v), 1: lambda v: (v - 1.0) ** 2}
    seen = 0
    for i, k in enumerate(ks):
        cuts = [(s[0], r) for b, _c, s, r in epi.pool if b == k]
        assert len(cuts) == 4  # one chord per unit interval of [-1, 3]
        for v in range(-1, 4):
            assert max(s * v - r for s, r in cuts) == pytest.approx(f[i](v), abs=1e-9)
            seen += 1
    assert seen == 10


@pytest.mark.parametrize("steep", [3.0, 1e8])
def test_route_agrees_with_the_aggregated_cuts(steep, monkeypatch):
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("DISCOPT_OA_SEPARABLE_ROWS", flag)
        out[flag] = solve_lp_nlp_bb(_model(steep), time_limit=60)
    off, on = out["0"], out["1"]
    # At a slope of 1e8 the aggregated cuts' master loses its certificate.
    assert on.status == "optimal"
    assert off.status == "optimal" or steep > 1e6
    assert on.bound <= on.objective + 1e-6
    assert on.objective == pytest.approx(off.objective, rel=2e-4, abs=2e-4)


def test_many_logarithms_close_at_the_root():
    """The ibs2 shape: many logs in one row, each switched by a binary, in few nodes."""
    rng = np.random.default_rng(3)
    n = 60
    m = dm.Model("ibs")
    x = m.continuous("x", shape=(n,), lb=0, ub=45)
    b = m.binary("b", shape=(n,))
    for i in range(n):
        m.subject_to(x[i] <= 45 * b[i])
    for i in range(0, n, 4):
        m.subject_to(sum(b[j] for j in range(i, i + 4)) <= 1)
    for _ in range(3):
        a = 10.0 ** rng.uniform(-1, 3, n)
        m.subject_to(sum(dm.log(1 + a[i] * x[i]) for i in range(n)) >= 25.0)
    m.minimize(sum(x[i] for i in range(n)))
    r = solve_lp_nlp_bb(m, time_limit=60)
    assert r.status == "optimal"
    assert r.node_count <= 200


def test_flag(monkeypatch):
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_ROWS", "0")
    assert not separable_rows_enabled()
    monkeypatch.delenv("DISCOPT_OA_SEPARABLE_ROWS")
    assert separable_rows_enabled()
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_ROWS", "maybe")
    with pytest.raises(ValueError):
        separable_rows_enabled()


def test_a_point_every_block_admits_is_still_cut():
    """(4, 4) violates the row by 8e-6, more than its tolerance, but each block's cut and
    the row that adds them up only by their own: the master kept it and the route ended
    without a certificate. The optimum is at (4, 3) or (3, 4)."""
    m = dm.Model("spread")
    v = m.integer("v", shape=(2,), lb=0, ub=4)
    s = m.continuous("s", lb=0.0, ub=1e6)
    m.subject_to(dm.sum(v) >= 2)
    m.subject_to(v[0] ** 2 + v[1] ** 2 + s <= 32.0 - 8e-6)
    m.minimize(-(v[0] + v[1]) - s / 30000.0)
    r = solve_lp_nlp_bb(m, time_limit=60)
    assert r.status == "optimal"
    assert r.objective == pytest.approx(-7.0 - 7.0 / 30000.0, abs=1e-3)


def test_deterministic_solves_repeat():
    runs = [_model().solve(time_limit=60, deterministic=True) for _ in range(2)]
    assert runs[0].status == "optimal"
    assert runs[0].node_count == runs[1].node_count
    assert runs[0].objective == runs[1].objective
    assert runs[0].bound == runs[1].bound


def test_a_tiny_coefficient_on_a_wide_column_stays():
    """1e-10 on a column up to 1e9 is worth 0.1: dropping it cut off feasible points."""
    m = dm.Model("tiny")
    x = m.continuous("x", shape=(4,), lb=0.0, ub=4.0)
    z = m.binary("z", shape=(4,))
    w = m.continuous("w", lb=0.0, ub=1e9)
    for i in range(4):
        m.subject_to(x[i] <= 4.0 * z[i])
    # The second small term is on a block's own column.
    m.subject_to(dm.sum([dm.exp(x[i]) for i in range(4)]) - 1e-10 * w - 1e-10 * x[0] <= 10.0)
    m.minimize(-dm.sum([x[i] for i in range(4)]) + 1e-12 * w)
    epi, _ev, lb, _ub = _epigraph(m)
    ((cols, coef, rhs),) = epi._fixed
    assert dict(zip(cols.tolist(), coef.tolist()))[8] == -1e-10
    at = np.concatenate([np.full(4, np.log(10.1 / 4)), np.ones(4), [1e9]])
    # The row holds here with equality up to the term on ``x[0]``.
    f, _g = epi._at(at)
    assert coef @ at[cols] + f.sum() <= rhs + 1e-9
