"""#2590: frustrated-cycle inequalities (``discopt._relax.cycle_cuts``).

Validity (enumeration, and continuous points with exact products), the refusal of
malformed cycles, the enumeration rule, and a differential bound on fixed boxes against
a brute-force box optimum with feasible-point sampling. These hold whatever route
consumes the rows; the MILP route's own tests are ``test_2590_milp_cycle_rows.py``.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
from discopt._relax import cycle_cuts as cc

pytestmark = pytest.mark.smoke


def _cycle_edges(k: int) -> dict[tuple[int, int], int]:
    """A ``k``-cycle on vertices ``0..k-1``; edge ``(i, j)``'s product column is ``k+e``."""
    es = [(min(i, (i + 1) % k), max(i, (i + 1) % k)) for i in range(k)]
    return {e: k + idx for idx, e in enumerate(es)}


def _point(n_cols: int, edges, xs) -> np.ndarray:
    x = np.zeros(n_cols)
    x[: len(xs)] = xs
    for (a, b), w in edges.items():
        x[w] = x[a] * x[b]
    return x


def _lhs(coef: dict[int, float], x: np.ndarray) -> float:
    return sum(v * x[j] for j, v in coef.items())


@pytest.mark.parametrize("k", [3, 4])
def test_binary_assignments_satisfy_every_row_and_each_row_is_tight(k):
    edges = _cycle_edges(k)
    rows = cc.cycle_inequalities(edges, tuple(range(k)))
    # Odd subsets of k edges: 2**(k-1).
    assert len(rows) == 2 ** (k - 1)
    checks = 0
    tight = [False] * len(rows)
    for bits in itertools.product((0.0, 1.0), repeat=k):
        x = _point(2 * k, edges, bits)
        for r, (coef, rhs) in enumerate(rows):
            lhs = _lhs(coef, x)
            assert lhs <= rhs + 1e-12, (bits, coef, rhs)
            tight[r] |= abs(lhs - rhs) <= 1e-12
            checks += 1
    assert checks == 2**k * len(rows)
    # Every row is attained by some binary point: none is slack everywhere.
    assert all(tight)


@pytest.mark.parametrize("k", [3, 4])
def test_continuous_points_with_exact_products_satisfy_every_row(k):
    edges = _cycle_edges(k)
    rows = cc.cycle_inequalities(edges, tuple(range(k)))
    rng = np.random.default_rng(2590)
    checks = 0
    for _ in range(2000):
        x = _point(2 * k, edges, rng.random(k))
        for coef, rhs in rows:
            assert _lhs(coef, x) <= rhs + 1e-12
            checks += 1
    assert checks == 2000 * len(rows)


def test_malformed_cycles_are_refused():
    edges = _cycle_edges(4)
    with pytest.raises(ValueError, match="simple cycle"):
        cc.cycle_inequalities(edges, (0, 1))
    with pytest.raises(ValueError, match="simple cycle"):
        cc.cycle_inequalities(edges, (0, 1, 0, 3))
    # 0-1-2 is an open path of the 4-cycle: edge (0, 2) has no product column.
    with pytest.raises(ValueError, match="no product column"):
        cc.cycle_inequalities(edges, (0, 1, 2))


def test_enumeration_takes_triangles_and_only_chordless_four_cycles():
    k4 = {(a, b): 10 + i for i, (a, b) in enumerate(itertools.combinations(range(4), 2))}
    cycles, capped = cc.enumerate_cycles(k4)
    assert not capped
    assert sorted(cycles) == [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    c4 = _cycle_edges(4)
    cycles, capped = cc.enumerate_cycles(c4)
    assert cycles == [(0, 1, 2, 3)] and not capped
    for cyc in cycles:  # every enumerated cycle builds (its edges all exist)
        assert cc.cycle_inequalities(c4, cyc)
    cycles, capped = cc.enumerate_cycles(k4, max_cycles=2)
    assert len(cycles) == 2 and capped


def _random_multilinear(seed: int, n: int = 6):
    """A signed "agree / disagree" objective ``sum_e c_e t_e`` (spin-glass shape, the
    structure the rows target; a random multilinear objective is rarely frustrated).
    Returned as linear and pairwise coefficients for brute force."""
    rng = np.random.default_rng(seed)
    m = dm.Model(f"ml{seed}")
    x = [m.continuous(f"x{i}", lb=0, ub=1) for i in range(n)]
    pairs = [p for p in itertools.combinations(range(n), 2) if rng.random() < 0.6]
    lin = np.zeros(n)
    quad: dict[tuple[int, int], float] = {}
    for a, b in pairs:
        ce = round(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0)), 2)
        lin[a] += ce
        lin[b] += ce
        quad[(a, b)] = -2.0 * ce
    m.minimize(
        sum(float(lin[i]) * x[i] for i in range(n))
        + sum(v * x[a] * x[b] for (a, b), v in quad.items())
    )
    return m, lin, quad


def _differential_panel(seed: int) -> tuple[int, int]:
    """Bound with rows >= bound without, and <= the true box optimum; no point cut.

    The objective is multilinear (no squares) and the feasible set is the box, so the
    box optimum is attained at a vertex: brute force over the vertices is exact.
    """
    from discopt._relax.uniform_relax import build_uniform_relaxation

    model, lin, quad = _random_multilinear(seed)
    n = len(lin)
    rng = np.random.default_rng(100 + seed)
    checks = moved = 0
    for _ in range(4):
        lo = np.zeros(n)
        hi = np.ones(n)
        for i in range(n):  # fix some coordinates, narrow others
            u = rng.random()
            if u < 0.2:
                lo[i] = hi[i] = float(rng.integers(0, 2))
            elif u < 0.4:
                lo[i], hi[i] = sorted(rng.random(2).round(2))
        rel = build_uniform_relaxation(model, box=(lo, hi))
        milp = rel.model
        bnds = np.asarray(milp._bounds, dtype=float)
        edges = {
            (a, b): w
            for (a, b), w in rel.bilinear_map.items()
            if bnds[a, 0] >= 0 and bnds[a, 1] <= 1 and bnds[b, 0] >= 0 and bnds[b, 1] <= 1
        }
        rows, info = cc.separate_cycle_cuts(
            milp._A_ub, milp._b_ub, milp._c, bnds[:, 0], bnds[:, 1], edges
        )
        sign, off = float(rel.obj_sense_sign), float(rel.obj_offset)
        assert sign == 1.0

        def f(v):
            return float(lin @ v + sum(c * v[a] * v[b] for (a, b), c in quad.items()))

        opt = min(f(np.array(v)) for v in itertools.product(*zip(lo, hi)))
        if info["bound0"] is None:
            continue
        b0 = info["bound0"] + off
        b1 = info["bound"] + off
        assert b1 >= b0 - 1e-7
        assert b1 <= opt + 1e-6, (seed, b1, opt)
        moved += b1 > b0 + 1e-6
        # Feasible-point sampling: vertices and random points of the box, with every
        # product column at its true value, satisfy every returned row.
        n_cols = bnds.shape[0]
        pts = [np.array(v) for v in itertools.product(*zip(lo, hi))]
        pts += [lo + (hi - lo) * rng.random(n) for _ in range(200)]
        for p in pts:
            z = np.zeros(n_cols)
            z[:n] = p
            for (a, b), w in edges.items():
                z[w] = p[a] * p[b]
            for coef, rhs in rows:
                assert _lhs(coef, z) <= rhs + 1e-9
                checks += 1
    return checks, int(moved)


def test_differential_bound_and_feasible_sampling_on_fixed_boxes():
    # A single box may legitimately have no violated row; across the seeds the rows
    # must fire, raise a bound, and be checked (§6: a probe that checks nothing fails).
    checks = moved = 0
    for seed in range(6):
        c, mv = _differential_panel(seed)
        checks += c
        moved += mv
    assert moved > 0, "no box's bound moved: the separator never fired"
    assert checks > 0, "no row was checked against a feasible point"
