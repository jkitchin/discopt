"""#2795: time a Rust-route MILP solve spent outside its search.

* ``Model.solve`` withheld 35 % of the budget (#844) from binary-product models that are
  solved as an exact pure MILP, the case the linear models were already exempt from.
* The relaxation duals of a Rust-route MILP came from the interior point (6 s after a 1 s
  search on graphpart_clique-20); they come from the simplex that solved the MILP.
* ``coefficient_tightened`` visits only rows it could rewrite.
"""

from __future__ import annotations

import itertools

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import solver as S
from discopt.solvers import lp_milp_highs as L

pytestmark = pytest.mark.smoke


def _qubo(n: int = 6, integer: bool = False):
    """``min`` of a product objective over binaries (or over integers in [0, 3])."""
    rng = np.random.default_rng(0)
    m = dm.Model()
    x = [m.integer(f"x{i}", lb=0, ub=3) if integer else m.binary(f"x{i}") for i in range(n)]
    q = rng.integers(-5, 6, size=(n, n))
    m.minimize(sum(int(q[i, j]) * x[i] * x[j] for i, j in itertools.combinations(range(n), 2)))
    m.subject_to(sum(x) >= 2, name="card")
    return m, q


def _primary_budget(monkeypatch, model) -> float:
    """The fraction of ``time_limit`` that ``Model.solve`` hands to the solver."""
    seen: list[float] = []

    class _Stop(Exception):
        pass

    def stop(*args, **kwargs):
        seen.append(float(kwargs["time_limit"]))
        raise _Stop

    monkeypatch.setattr(S, "solve_model", stop)
    with pytest.raises(_Stop):
        model.solve(time_limit=1000.0)
    assert len(seen) == 1
    return seen[0] / 1000.0


@pytest.mark.usefixtures("other_routes")
def test_exact_milp_model_keeps_the_whole_budget(monkeypatch):
    monkeypatch.delenv("DISCOPT_EXACT_MILP_FULL_BUDGET", raising=False)
    assert _primary_budget(monkeypatch, _qubo()[0]) > 0.95


@pytest.mark.usefixtures("other_routes")
def test_opt_out_restores_the_reserve(monkeypatch):
    monkeypatch.setenv("DISCOPT_EXACT_MILP_FULL_BUDGET", "0")
    assert 0.6 < _primary_budget(monkeypatch, _qubo()[0]) < 0.66


@pytest.mark.usefixtures("other_routes")
def test_model_that_is_not_an_exact_milp_keeps_the_reserve(monkeypatch):
    monkeypatch.delenv("DISCOPT_EXACT_MILP_FULL_BUDGET", raising=False)
    assert 0.6 < _primary_budget(monkeypatch, _qubo(integer=True)[0]) < 0.66


def test_garbage_is_refused(monkeypatch):
    monkeypatch.setenv("DISCOPT_EXACT_MILP_FULL_BUDGET", "maybe")
    with pytest.raises(ValueError, match="DISCOPT_EXACT_MILP_FULL_BUDGET"):
        S._exact_milp_full_budget(_qubo()[0], None)


def test_expired_probe_answers_no():
    assert S._exact_milp_full_budget(_qubo()[0], deadline=0.0) is False
    assert S._exact_milp_full_budget(_qubo()[0], deadline=None) is True


def test_exact_milp_skips_the_product_scans_and_is_right(monkeypatch):
    """The adopted reformulation is not scanned again, and the optimum is unchanged."""
    from discopt._relax import factorable_reform, integer_product_reform

    monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
    m, q = _qubo()
    want = min(
        sum(int(q[i, j]) * b[i] * b[j] for i, j in itertools.combinations(range(6), 2))
        for b in itertools.product((0, 1), repeat=6)
        if sum(b) >= 2
    )

    def boom(*args, **kwargs):
        raise AssertionError("scanned a model already proven a pure MILP")

    monkeypatch.setattr(factorable_reform, "has_factorable_work", boom)
    monkeypatch.setattr(integer_product_reform, "has_nonconvex_integer_bilinear", boom)
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(want, abs=1e-6)


def test_rust_route_recovers_duals_without_the_interior_point(monkeypatch):
    from discopt.solvers import lp_pounce

    monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")

    def boom(*args, **kwargs):
        raise AssertionError("dual recovery went to the interior point")

    monkeypatch.setattr(lp_pounce, "solve_lp", boom)
    m = dm.Model()
    x, y = m.continuous("x", lb=0, ub=10), m.binary("y")
    m.minimize(2 * x + 3 * y)
    m.subject_to(x + 4 * y >= 5, name="cover")
    r = m.solve(time_limit=60)
    assert r.status == "optimal" and r.objective == pytest.approx(5.0)  # x = 1, y = 1
    assert "Rust MILP" in str(r.algorithm_route)
    assert abs(float(np.ravel(r.constraint_duals["cover"])[0])) == pytest.approx(2.0)


def _random_form(rng: np.random.Generator) -> L.StdForm:
    """Rows of every kind the tightening distinguishes: one-sided either way, with a
    logical of either sign, ranged, equality, open columns, binaries and not."""
    n, m = 6, 8
    a = np.where(rng.random((m, n)) < 0.6, rng.integers(-9, 10, size=(m, n)), 0).astype(float)
    lo = np.zeros(n)
    hi = np.where(rng.random(n) < 0.6, 1.0, rng.integers(2, 6, size=n)).astype(float)
    if rng.random() < 0.3:
        hi[rng.integers(n)] = 1e20
    sign = rng.choice([-1.0, 1.0], size=m)
    s_lo, s_hi = np.zeros(m), np.full(m, 1e20)
    kind = rng.integers(0, 5, size=m)
    s_lo[kind == 1], s_hi[kind == 1] = -1e20, 0.0
    s_hi[kind == 2] = 3.0
    s_hi[kind == 3] = 0.0
    full = sp.csc_matrix(np.hstack([a, np.diag(sign)]))
    return L.StdForm.from_arrays(
        np.zeros(n + m),
        full,
        rng.integers(-5, 25, size=m).astype(float),
        np.r_[lo, s_lo],
        np.r_[hi, s_hi],
        0.0,
        np.arange(n),
    )


def test_coefficient_tightening_screen_changes_nothing(monkeypatch):
    """The vectorized screen leaves every rewrite of the full row loop in place."""
    rng = np.random.default_rng(2795)
    forms = [_random_form(rng) for _ in range(400)]
    got = [L.coefficient_tightened(f) for f in forms]
    kept = []

    def everything(sf, *args):
        kept.append(1)
        return np.ones(sf.m, dtype=bool)

    monkeypatch.setattr(L, "_coef_tighten_candidates", everything)
    rewritten = 0
    for f, (g, k) in zip(forms, got, strict=True):
        w, kw = L.coefficient_tightened(f)
        assert k == kw
        if w is None:
            assert g is None
            continue
        rewritten += 1
        assert (g.A != w.A).nnz == 0
        np.testing.assert_array_equal(g.b, w.b)
    assert kept and rewritten >= 50, (len(kept), rewritten)
