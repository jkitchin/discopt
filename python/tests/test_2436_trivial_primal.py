"""#2436: trivial primal points (zero, lower bounds, upper bounds) before the NLP-based
heuristics on the native kernel's seed path, and as a root-end fallback in the Python tree.

Measured before the change on ``main`` (b547772), 30 s: on ``autocorr_bern35-26``
x = 0 passes the model's constraints, SCIP's ``trivial`` heuristic finds it in under
0.1 s, and discopt ended with no point. The kernel's root probe spent the seed's
deadline, so ``_native_kernel_seed`` returned before trying a single candidate; the
Python tree then ran out the budget before its own heuristics. After: the kernel
seeds from x = 0 (obj 0, bound -1.99968e6).
"""

from __future__ import annotations

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt._relax.primal_heuristics import trivial_points, trivial_primal_enabled

FLAG = "DISCOPT_TRIVIAL_PRIMAL"


def test_flag_is_default_on(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert trivial_primal_enabled()
    monkeypatch.setenv(FLAG, "0")
    assert not trivial_primal_enabled()


def test_points_are_zero_lower_upper_clipped_to_the_box():
    lb = np.array([-2.0, 1.0, -np.inf, -np.inf, -5.0])
    ub = np.array([3.0, 4.0, 2.0, np.inf, -1.0])
    pts = trivial_points(lb, ub)
    assert len(pts) == 3
    zero, lo, hi = pts
    # zero clipped: 1 for [1, 4], -1 for [-5, -1]
    np.testing.assert_array_equal(zero, [0.0, 1.0, 0.0, 0.0, -1.0])
    # an infinite lower bound falls back to the finite upper bound, else zero
    np.testing.assert_array_equal(lo, [-2.0, 1.0, 2.0, 0.0, -5.0])
    np.testing.assert_array_equal(hi, [3.0, 4.0, 2.0, 0.0, -1.0])
    for p in pts:
        assert np.all(p >= lb) and np.all(p <= ub)


def test_integer_coordinates_round_into_the_box_and_duplicates_drop():
    lb = np.array([0.5, 0.0])
    ub = np.array([2.5, 1.0])
    pts = trivial_points(lb, ub, np.array([True, True]))
    # zero -> (1, 0); lb -> (1, 0) again, dropped; ub -> (2, 1)
    assert [p.tolist() for p in pts] == [[1.0, 0.0], [2.0, 1.0]]
    # the Rust LP sentinel 1e20 counts as infinite
    pts = trivial_points(np.array([-1e20]), np.array([1e20]))
    assert [p.tolist() for p in pts] == [[0.0]]


def _zero_feasible_model():
    # x = 0 is feasible (0 <= 0) and minimizes nothing in particular; any point with
    # sum(x) >= 1 violates the row.
    m = dm.Model("trivial_zero")
    x = m.integer("x", shape=(3,), lb=-2, ub=2)
    m.subject_to(x[0] * x[1] + x[1] * x[2] + x[0] + x[1] + x[2] <= 0)
    m.subject_to(x[0] + x[1] + x[2] <= 0)
    m.minimize(x[0] * x[1] - x[2])
    return m


def test_kernel_trivial_seed_verifies_and_keeps_the_best(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    m = _zero_feasible_model()
    S.TRIVIAL_PRIMAL_STATS.clear()
    val, pt = S._native_kernel_trivial_seed(m, np.full(3, -2.0), np.full(3, 2.0), 1.0, 0.0, 3)
    # zero (obj 0) passes; lb (-2,-2,-2) gives 4+4-6 = 2 > 0 on row 1; ub violates row 2
    assert val == pytest.approx(0.0)
    np.testing.assert_array_equal(pt, [0.0, 0.0, 0.0])
    assert S.TRIVIAL_PRIMAL_STATS["tried"] == 3
    assert S.TRIVIAL_PRIMAL_STATS["accepted"] == 1
    # internal units: sign * obj - offset
    val, _ = S._native_kernel_trivial_seed(m, np.full(3, -2.0), np.full(3, 2.0), -1.0, 5.0, 3)
    assert val == pytest.approx(-5.0)

    monkeypatch.setenv(FLAG, "0")
    S.TRIVIAL_PRIMAL_STATS.clear()
    assert S._native_kernel_trivial_seed(m, np.full(3, -2.0), np.full(3, 2.0), 1.0, 0.0, 3) == (
        None,
        None,
    )
    assert S.TRIVIAL_PRIMAL_STATS["tried"] == 0


def test_kernel_trivial_seed_rejects_infeasible_points(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    m = dm.Model("trivial_none")
    x = m.integer("x", shape=(2,), lb=-2, ub=2)
    m.subject_to(x[0] * x[1] >= 1)
    m.subject_to(x[0] + x[1] == 2)  # only (1, 1): zero, lb and ub all fail
    m.minimize(x[0])
    S.TRIVIAL_PRIMAL_STATS.clear()
    assert S._native_kernel_trivial_seed(m, np.full(2, -2.0), np.full(2, 2.0), 1.0, 0.0, 2) == (
        None,
        None,
    )
    assert S.TRIVIAL_PRIMAL_STATS["tried"] == 3
    assert S.TRIVIAL_PRIMAL_STATS["accepted"] == 0


def _nonlinear_zero_feasible_model():
    m = _zero_feasible_model()
    # A transcendental row keeps the model off the MILP route (integer bilinears are
    # linearized there); zero still satisfies it.
    y = m.continuous("y", lb=-1, ub=1)
    m.subject_to(dm.exp(y) + y * m._variables[0][0] <= 3)
    return m


def test_kernel_seeds_from_the_trivial_point_when_the_seed_finds_nothing(monkeypatch):
    """Before #2436 an integer model whose seed phase found no point went to a capped
    kernel trial and then to the Python tree; ``autocorr_bern35-26`` ended there with
    no point at 30 s. The trivial point now seeds the kernel's full solve."""
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "1")
    monkeypatch.setattr(S, "_native_kernel_seed", lambda *a, **k: (None, None))
    S.TRIVIAL_PRIMAL_STATS.clear()
    S.KERNEL_SEED_GATE_STATS.clear()
    r = _nonlinear_zero_feasible_model().solve(time_limit=30)
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert S.TRIVIAL_PRIMAL_STATS["accepted"] >= 1
    # #2441 ledger: the kernel's trivial search is charged to ``trivial``
    row = r.solver_stats["heuristics"]["trivial"]
    assert row["calls"] == 1 and row["found"] == 1
    assert S.KERNEL_SEED_GATE_STATS["trial"] == 0  # seeded: no unseeded capped trial
    assert r.status == "optimal" and r.objective <= 1e-9


class _Tree:
    def __init__(self, inc):
        self._inc = inc

    def incumbent(self):
        return self._inc


@pytest.mark.smoke
def test_python_tree_fallback_injects_only_without_an_incumbent(monkeypatch):
    """The Python tree tries the trivial points at the END of the root, and only when
    its heuristics found nothing: an incumbent injected earlier turns every root finder
    into a budget-gated improver, and test_1284 lost its 7-node solve to 2175 nodes."""
    monkeypatch.delenv(FLAG, raising=False)
    m = _nonlinear_zero_feasible_model()
    from discopt.solver import _tree_trivial_fallback

    ev = S._make_evaluator(m)
    lb, ub = np.array([-2.0, -2.0, -2.0, -1.0]), np.array([2.0, 2.0, 2.0, 1.0])
    cl, cu = S._infer_constraint_bounds(m, ev)
    got = []

    def inject(x, obj, *, source):
        assert source == "trivial"
        got.append((x.copy(), obj))
        return True

    # an incumbent already exists: nothing tried
    S.TRIVIAL_PRIMAL_STATS.clear()
    assert (
        _tree_trivial_fallback(_Tree((np.zeros(4), -4.0)), ev, lb, ub, [0], [3], cl, cu, inject)
        == 0
    )
    assert S.TRIVIAL_PRIMAL_STATS["tried"] == 0 and not got
    # none: zero passes, the corners violate sum(x) <= 0 and are rejected before inject
    assert _tree_trivial_fallback(_Tree(None), ev, lb, ub, [0], [3], cl, cu, inject) >= 1
    assert S.TRIVIAL_PRIMAL_STATS["tried"] == 3
    np.testing.assert_array_equal(got[0][0], np.zeros(4))
    # opt-out
    monkeypatch.setenv(FLAG, "0")
    S.TRIVIAL_PRIMAL_STATS.clear()
    assert _tree_trivial_fallback(_Tree(None), ev, lb, ub, [0], [3], cl, cu, inject) == 0
    assert S.TRIVIAL_PRIMAL_STATS["tried"] == 0


def test_trivial_switch_off_skips_the_kernel_seed(monkeypatch):
    """``heuristics={"trivial": False}`` stops the kernel's trivial search: nothing is
    tried and the ledger has no ``trivial`` row."""
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "1")
    monkeypatch.setattr(S, "_native_kernel_seed", lambda *a, **k: (None, None))
    S.TRIVIAL_PRIMAL_STATS.clear()
    r = _nonlinear_zero_feasible_model().solve(time_limit=30, heuristics={"trivial": False})
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert S.TRIVIAL_PRIMAL_STATS["tried"] == 0
    assert "trivial" not in r.solver_stats["heuristics"]
    assert r.status == "optimal" and r.objective <= 1e-9


def test_solve_model_calls_the_tree_fallback_through_its_inject_funnel(monkeypatch):
    """The Python tree calls :func:`_tree_trivial_fallback` once, at the end of the root,
    with the tree's own ``_inject_incumbent``. The spy hides the incumbent the root
    heuristics found so the points reach that funnel, whose offers the ledger records
    under ``trivial``."""
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    orig = S._tree_trivial_fallback
    calls = []

    def spy(tree, *a, **k):
        n = orig(_Tree(None), *a, **k)
        calls.append(n)
        return n

    monkeypatch.setattr(S, "_tree_trivial_fallback", spy)
    r = _nonlinear_zero_feasible_model().solve(time_limit=30)
    assert r.algorithm_route.startswith("spatial-bb"), r.algorithm_route
    assert len(calls) == 1
    row = r.solver_stats["heuristics"]["trivial"]
    assert row["calls"] == 1 and row["offered"] >= 1 and row["rejected"] == 0
    assert r.status == "optimal" and r.objective <= 1e-9
