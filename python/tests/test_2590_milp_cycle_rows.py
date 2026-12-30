"""#2590: frustrated-cycle rows on the exact binary MILP route (``DISCOPT_MILP_CYCLE_ROWS``).

The pair columns a ``binary.multilinear`` reform creates are read as cycle edges, the
rows are separated on the reform's LP relaxation and appended to it. Checked here:
which columns become edges, that every appended row holds at every binary point with
exact products (so the reform's optimum is kept), the same certified optimum as the
flag-OFF solve on random binary quadratics (brute-force oracle), the issue's
frustrated triangle closing at the root, and the separation loop keeping its rows when
a later LP fails.
"""

from __future__ import annotations

import itertools
import warnings

import discopt.modeling as dm
import discopt.solver as S
import numpy as np
import pytest
from discopt._relax import cycle_cuts as cc

pytestmark = pytest.mark.smoke

FLAG = "DISCOPT_MILP_CYCLE_ROWS"


def _signed_cycle_model(n: int, signs: dict[tuple[int, int], float], card: int | None = None):
    """``min sum_e s_e t_e`` over binaries, ``t_ij = x_i + x_j - 2 x_i x_j`` (a frustrated
    "agree / disagree" objective), optionally with ``sum x <= card``."""
    m = dm.Model("signed_cycle")
    x = [m.binary(f"x{i}") for i in range(n)]
    obj = 0
    for (i, j), s in signs.items():
        t = x[i] + x[j] - 2 * x[i] * x[j]
        obj = obj + (s * t if s > 0 else (-s) * (1 - t))
    m.minimize(obj)
    if card is not None:
        m.subject_to(sum(x) <= card)
    return m


def _brute_force(n: int, signs, card=None) -> float:
    best = np.inf
    for bits in itertools.product((0, 1), repeat=n):
        if card is not None and sum(bits) > card:
            continue
        v = 0.0
        for (i, j), s in signs.items():
            t = bits[i] + bits[j] - 2 * bits[i] * bits[j]
            v += s * t if s > 0 else (-s) * (1 - t)
        best = min(best, v)
    return best


def _triangle_signs():
    # t01 + t12 + (1 - t02): the issue's frustrated triangle, optimum 1.
    return {(0, 1): 1.0, (1, 2): 1.0, (0, 2): -1.0}


def _reform(model):
    red = S._exact_binary_multilinear_milp(model)
    assert red is not None, "the exact binary MILP reform did not apply"
    return red


def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert cc.milp_cycle_rows_enabled() is False
    monkeypatch.setenv(FLAG, "1")
    assert cc.milp_cycle_rows_enabled() is True


def test_pair_edges_are_the_reform_pair_columns():
    red = _reform(_signed_cycle_model(3, _triangle_signs()))
    edges = cc.reform_pair_edges(red)
    assert set(edges) == {(0, 1), (1, 2), (0, 2)}
    refs = cc._flat_refs(red)
    names = {str(refs[z].name) for z in edges.values()}
    assert all(nm.startswith("_bml_z") for nm in names) and len(names) == 3
    # A model with no binary-multilinear work has no reform and no edges.
    assert cc.reform_pair_edges(dm.Model("empty")) == {}


def test_triangle_rows_close_the_root_lp_and_hold_at_every_binary_point():
    red = _reform(_signed_cycle_model(3, _triangle_signs()))
    n_before = len(red._constraints)
    info = cc.add_milp_cycle_rows(red)
    assert info["rows"] >= 1 and len(red._constraints) == n_before + info["rows"]
    assert info["bound0"] == pytest.approx(0.0, abs=1e-9)
    assert info["bound"] == pytest.approx(1.0, abs=1e-9)
    # Every appended row at every binary point with exact pair columns.
    edges = cc.reform_pair_edges(red)
    refs = cc._flat_refs(red)
    checks = 0
    for bits in itertools.product((0.0, 1.0), repeat=3):
        val = {}
        for k in range(3):
            val[id(refs[k])] = bits[k]
        for (i, j), z in edges.items():
            val[id(refs[z])] = bits[i] * bits[j]
        for con in red._constraints[n_before:]:
            body = con.body
            v = _eval_linear(body, refs, val)
            assert v <= 1e-12, (bits, con.name, v)
            checks += 1
    assert checks == 8 * info["rows"]


def _eval_linear(expr, refs, val) -> float:
    """Evaluate a linear body over the model columns at ``val`` (exact, via the LP
    extractor's row form would need a whole model; the sum is small here)."""
    from discopt.modeling.core import BinaryOp, Constant, UnaryOp

    if isinstance(expr, Constant):
        return float(np.asarray(expr.value))
    if isinstance(expr, BinaryOp):
        a = _eval_linear(expr.left, refs, val)
        b = _eval_linear(expr.right, refs, val)
        return {"+": a + b, "-": a - b, "*": a * b}[expr.op]
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        return -_eval_linear(expr.operand, refs, val)
    key = id(expr)
    if key in val:
        return val[key]
    raise AssertionError(f"unexpected node {type(expr).__name__}: {expr!r}")


def _solve(model, flag: str, monkeypatch):
    """Solve with the flag set; returns ``(result, rows added on the solver path)``."""
    monkeypatch.setenv(FLAG, flag)
    # These models are unconstrained binary polynomials, which the exact Boolean
    # elimination route solves before the MILP reform; pin the reform route under test.
    monkeypatch.setenv("DISCOPT_BOOLEAN_ELIMINATION", "0")
    # The rows are added by the Python MILP reform; step the Rust solver aside.
    from discopt import solver

    monkeypatch.setattr(solver, "_crate_declines", lambda options: "a test of the Python routes")
    added: list[int] = []
    real = cc.add_milp_cycle_rows

    def spy(reform, **kw):
        info = real(reform, **kw)
        added.append(info["rows"])
        return info

    monkeypatch.setattr(cc, "add_milp_cycle_rows", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = model.solve(time_limit=60)
    monkeypatch.setattr(cc, "add_milp_cycle_rows", real)
    return r, sum(added)


def test_frustrated_triangle_certifies_the_true_optimum_with_the_rows(monkeypatch):
    r_on, rows_on = _solve(_signed_cycle_model(3, _triangle_signs()), "1", monkeypatch)
    r_off, rows_off = _solve(_signed_cycle_model(3, _triangle_signs()), "0", monkeypatch)
    assert rows_on >= 1 and rows_off == 0
    for r in (r_on, r_off):
        assert r.status == "optimal" and r.gap_certified
        assert r.objective == pytest.approx(1.0, abs=1e-6)
        assert "highs-milp" in str(r.algorithm_route) or "milp" in str(r.algorithm_route)


@pytest.mark.parametrize("seed", range(4))
def test_random_frustrated_models_keep_the_brute_force_optimum(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    n = 7
    signs = {}
    for i, j in itertools.combinations(range(n), 2):
        if rng.random() < 0.6:
            signs[(i, j)] = float(rng.choice([-1.0, 1.0]) * rng.integers(1, 4))
    card = int(rng.integers(2, n)) if seed % 2 else None
    oracle = _brute_force(n, signs, card)
    # The rows themselves: they move the LP and never cut an exact binary point.
    red = _reform(_signed_cycle_model(n, signs, card))
    n_before = len(red._constraints)
    info = cc.add_milp_cycle_rows(red)
    assert info["bound"] is None or info["bound"] <= oracle + 1e-7
    edges = cc.reform_pair_edges(red)
    refs = cc._flat_refs(red)
    checks = 0
    for bits in itertools.product((0.0, 1.0), repeat=n):
        val = {id(refs[k]): bits[k] for k in range(n)}
        for (i, j), z in edges.items():
            val[id(refs[z])] = bits[i] * bits[j]
        for con in red._constraints[n_before:]:
            assert _eval_linear(con.body, refs, val) <= 1e-12
            checks += 1
    assert checks == 2**n * info["rows"]
    # The whole solve: the same certified optimum with and without the rows.
    r_on, rows_on = _solve(_signed_cycle_model(n, signs, card), "1", monkeypatch)
    r_off, rows_off = _solve(_signed_cycle_model(n, signs, card), "0", monkeypatch)
    assert rows_on == info["rows"] and rows_off == 0
    for r in (r_on, r_off):
        assert r.status == "optimal" and r.gap_certified, r.status
        assert r.objective == pytest.approx(oracle, abs=1e-6)


def test_moved_rows_are_kept_when_a_later_lp_fails(monkeypatch):
    red = _reform(_signed_cycle_model(3, _triangle_signs()))
    edges = cc.reform_pair_edges(red)
    calls = {"n": 0}
    real = cc._root_lp

    def flaky(*a, **k):
        calls["n"] += 1
        return real(*a, **k) if calls["n"] <= 2 else None

    import scipy.sparse as sp
    from discopt._relax.problem_classifier import extract_lp_data

    lpd = extract_lp_data(red)
    A = sp.csr_matrix(lpd.A_eq) if sp.issparse(lpd.A_eq) else sp.csr_matrix(np.asarray(lpd.A_eq))
    args = (sp.csr_matrix((0, A.shape[1])), np.zeros(0), np.asarray(lpd.c, float),
            np.asarray(lpd.x_l, float), np.asarray(lpd.x_u, float), edges)  # fmt: skip
    full, info_full = cc.separate_cycle_cuts(*args, eq=(A, np.asarray(lpd.b_eq, float)))
    assert full and info_full["rounds"] >= 1
    monkeypatch.setattr(cc, "_root_lp", flaky)
    rows, info = cc.separate_cycle_cuts(*args, eq=(A, np.asarray(lpd.b_eq, float)))
    # Root LP and round 1 solved; any round-2 failure keeps round 1's rows.
    assert calls["n"] >= 2
    if info["rounds"] >= 1:
        assert rows and info["bound"] > info["bound0"]
    # A failed ROOT LP returns nothing.
    calls["n"] = 10
    rows0, info0 = cc.separate_cycle_cuts(*args, eq=(A, np.asarray(lpd.b_eq, float)))
    assert rows0 == [] and info0["stop"] == "no_lp"
