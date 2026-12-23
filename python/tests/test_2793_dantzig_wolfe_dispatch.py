"""#2793: ``solve(decomposition="dantzig_wolfe")`` and the advisor integration."""

from __future__ import annotations

import subprocess
import sys

import discopt.modeling as dm
import numpy as np
import pytest
from _dw_models import bin_packing, gap, lot_sizing, random_mip
from discopt.decomposition import (
    DantzigWolfeConfig,
    MethodKind,
    analyze_decomposition,
    build_decomposition,
)
from discopt.decomposition.advisor.types import Soundness


def _dw(model):
    found = [
        c for c in analyze_decomposition(model).candidates() if c.method is MethodKind.DANTZIG_WOLFE
    ]
    assert len(found) == 1
    return found[0]


def test_model_solve_dispatches():
    want = gap(0).solve().objective
    res = gap(0).solve(decomposition="dantzig_wolfe")
    assert res.objective == pytest.approx(want) and res.gap_certified
    assert res.algorithm_route.startswith("dantzig_wolfe")
    assert res.solver_stats["dantzig_wolfe"]["blocks"] == 3


def test_options_reach_the_solver():
    opts = dict(stabilization="none", knapsack_oracle=False)
    res = gap(0).solve(decomposition="dantzig_wolfe", dantzig_wolfe_options=opts)
    assert set(res.solver_stats["dantzig_wolfe"]["pricing_calls"]) == {"milp"}
    cfg = DantzigWolfeConfig(max_nodes=1, cuts=False)
    res = gap(0).solve(decomposition="dantzig_wolfe", dantzig_wolfe_options=cfg)
    assert res.solver_stats["dantzig_wolfe"]["nodes"] <= 1
    with pytest.raises(ValueError, match="unknown Dantzig-Wolfe option"):
        gap(0).solve(decomposition="dantzig_wolfe", dantzig_wolfe_options=dict(nope=1))


def test_unknown_decomposition_names_the_method():
    with pytest.raises(ValueError, match="dantzig_wolfe"):
        gap(0).solve(decomposition="dw")


def _alternative(m):
    rec = analyze_decomposition(m).recommendation()
    return next(a for a in rec.alternatives if a.method is MethodKind.DANTZIG_WOLFE)


def test_auto_picks_interchangeable_knapsacks(monkeypatch):
    monkeypatch.delenv("DISCOPT_DW_AUTO", raising=False)
    m = bin_packing(n=6)
    cand = _dw(m)
    assert cand.expected_to_pay and cand.num_blocks == 6
    assert cand.est_soundness is Soundness.PROVEN_EQUIVALENT
    assert analyze_decomposition(m).recommendation().recommendation is MethodKind.DANTZIG_WOLFE
    res = m.solve(decomposition="auto", max_nodes=50)
    assert res.algorithm_route.startswith("dantzig_wolfe") and res.gap_certified
    assert res.objective == pytest.approx(bin_packing(n=6).solve().objective)


def two_sizes():
    """Bins of two sizes at different costs: two kinds of copies."""
    m, w = dm.Model(), [20, 35, 45, 50, 30, 25]
    cap, cost = [100, 100, 100, 150, 150], [10, 10, 10, 14, 14]
    x, y = m.binary("x", shape=(6, 5)), m.binary("y", shape=(5,))
    for i in range(6):
        m.subject_to(dm.sum(x[i, :]) == 1)
    for k in range(5):
        m.subject_to(sum(w[i] * x[i, k] for i in range(6)) <= cap[k] * y[k])
    m.minimize(sum(cost[k] * y[k] for k in range(5)))
    return m


def bulk_bins(n=7, K=5, seed=3):
    """Bin packing with every row added by ``add_linear_constraints``."""
    w = np.random.default_rng(seed).integers(20, 60, n).astype(float)
    m = dm.Model()
    x, y = m.binary("x", shape=(n, K)), m.binary("y", shape=(K,))
    m.add_linear_constraints(np.kron(np.eye(n), np.ones((1, K))), x, "==", np.ones(n))
    cap = np.hstack([np.kron(w[None, :], np.eye(K)), -100.0 * np.eye(K)])
    m.add_linear_constraints(cap, [x, y], "<=", np.zeros(K))
    m.minimize(dm.sum(y))
    return m


@pytest.mark.parametrize("build", [two_sizes, bulk_bins])
def test_auto_picks_several_sizes_and_bulk_rows(build, monkeypatch):
    monkeypatch.delenv("DISCOPT_DW_AUTO", raising=False)
    res = build().solve(decomposition="auto")
    assert res.algorithm_route.startswith("dantzig_wolfe") and res.gap_certified
    assert res.objective == pytest.approx(build().solve().objective)


def test_independent_blocks_in_bulk_rows_get_no_candidate():
    m = dm.Model()
    x = m.integer("x", shape=(4,), lb=0, ub=4)
    m.add_linear_constraints(np.array([[2.0, 3, 0, 0], [0, 0, 3, 2]]), x, "<=", np.array([7.0, 8]))
    m.maximize(dm.sum(x))
    kinds = [c.method for c in analyze_decomposition(m).candidates()]
    assert kinds == [MethodKind.NONE]


def test_the_flag_turns_the_automatic_choice_off(monkeypatch):
    monkeypatch.setenv("DISCOPT_DW_AUTO", "0")
    m = bin_packing(n=6)
    assert analyze_decomposition(m).recommendation().recommendation is not MethodKind.DANTZIG_WOLFE
    assert "DISCOPT_DW_AUTO" in _alternative(m).reason


def _equal_weights():
    """Copies of "at most three items": interchangeable, but with integral corners."""
    m = dm.Model()
    x, y = m.binary("x", shape=(6, 4)), m.binary("y", shape=(4,))
    for i in range(6):
        m.subject_to(dm.sum(x[i, :]) == 1)
    for k in range(4):
        m.subject_to(dm.sum(x[:, k]) <= 3 * y[k])
    m.minimize(dm.sum(y))
    return m


@pytest.mark.parametrize("build", [lambda: gap(0), lambda: lot_sizing(0), _equal_weights])
def test_auto_leaves_other_blocks_to_the_default(build, monkeypatch):
    """Other kinds of blocks were measured not to pay."""
    monkeypatch.delenv("DISCOPT_DW_AUTO", raising=False)
    m = build()
    rec = analyze_decomposition(m).recommendation()
    assert rec.recommendation is not MethodKind.DANTZIG_WOLFE


def test_decomposed_model_solves_and_records_the_pricing():
    m = bin_packing(n=6)
    dec = build_decomposition(m, _dw(m))
    assert dec.num_blocks == 6
    res = dec.solve(time_limit=30, max_iterations=100, nlp_solver="pounce")
    assert res.gap_certified
    how = res.solver_stats["dantzig_wolfe"]["pricing_certificate"]
    assert how in ("exact", "dual_bound")
    assert any(
        ("optimality" if how == "exact" else "dual bound") in c for c in dec.certificate.caveats
    )


def test_no_candidate_without_blocks_or_with_a_continuous_model():
    m = dm.Model()
    x = m.continuous("x", shape=(4,), lb=0, ub=1)
    m.subject_to(x[0] + x[1] <= 1)
    m.subject_to(x[2] + x[3] <= 1)
    m.subject_to(dm.sum(x) <= 1.5)
    m.maximize(dm.sum(x))
    methods = {c.method for c in analyze_decomposition(m).candidates()}
    assert MethodKind.DANTZIG_WOLFE not in methods


def test_annotated_coupling_is_the_border():
    m = random_mip(0)
    cand = _dw(m)
    assert cand.dw_structure.detector == "annotated" and len(cand.dw_structure.coupling_rows) == 3


def test_the_route_needs_neither_jax_nor_highs():
    code = (
        "import sys; sys.modules['jax'] = None; sys.modules['highspy'] = None\n"
        "sys.path.insert(0, 'python/tests')\n"
        "from _dw_models import gap\n"
        "r = gap(0).solve(decomposition='dantzig_wolfe')\n"
        "assert r.gap_certified, r.status\nprint('ok', r.objective)\n"
    )
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0 and out.stdout.startswith("ok"), out.stderr[-2000:]


def test_auto_does_not_pick_lagrangian_for_a_nonlinear_model():
    """It raised NotImplementedError: that route takes linear models only."""
    m = dm.Model("nonlinear blocks")
    x = [m.binary(f"x{k}", shape=(2,)) for k in range(3)]
    y = [m.continuous(f"y{k}", lb=0, ub=2) for k in range(3)]
    for k in range(3):
        m.subject_to(y[k] ** 2 <= x[k][0] + 2 * x[k][1])
        m.subject_to(x[k][0] + x[k][1] <= 1)
    m.subject_to(sum(x[k][0] + x[k][1] for k in range(3)) <= 2)
    m.maximize(sum(y[k] - 0.1 * x[k][1] for k in range(3)))
    assert m.analyze_decomposition().structure().coupling_constraints
    assert "lagrangian" not in [c.method.value for c in m.analyze_decomposition().candidates()]
    res = m.solve(decomposition="auto", time_limit=60)
    assert res.status in ("optimal", "feasible", "iteration_limit")
