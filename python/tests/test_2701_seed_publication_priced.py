"""#2701: the native kernel must stop against the value of the point it publishes.

The incumbent pricer (#1656, #2000, #2580) offers every McCormick-tight LP point at
its publication-repaired (#1537 E) value. Two other routes hand the tree a verified
point without passing the pricer: the seed (``initial_incumbent``) and the in-tree
primal hook. Those points are NLP solutions verified to ``verify_point``'s
allowance, so their objective can be bought with a residual as well.

Measured on MINLPLib ``kall_circlesrectangles_c1r12`` with highspy blocked: the
seed (0.3396018326, residual 2.4e-9) was the incumbent, the tree closed its gap
against it, publication repaired the point to 0.3396018366, and the pair then
missed the relative gap (rel 1e-4) by 5e-9 relative: ``status='feasible'``, 4 of 4
runs. Both routes now offer the point at its publication-repaired value.
"""

from __future__ import annotations

import sys
from pathlib import Path

import discopt.modeling as dm
import discopt.solver as SV
import numpy as np
import pytest
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.validation.feasibility import repair_point, verify_point

NL = Path(__file__).parent / "data" / "issue_2701" / "kall_circlesrectangles_c1r12.nl"
SOLU_BEST = 0.3396018363  # minlplib.solu


def _hyperbola():
    m = dm.Model("hyperbola")
    x = m.continuous("x", lb=0.5, ub=4.0)
    y = m.continuous("y", lb=0.5, ub=4.0)
    m.subject_to(x * y == 2.0)
    m.minimize(x + y)
    return m


def _repair(m, x):
    return repair_point(m, np.asarray(x, dtype=np.float64), evaluator=make_evaluator(m))


def _residual_point():
    # On the row to 4e-7: inside verify_point's allowance, and repairable.
    return np.array([1.4, 2.0 / 1.4 - 4e-7])


@pytest.mark.unit
def test_publication_priced_returns_the_repaired_point_and_its_value():
    m = _hyperbola()
    x0 = _residual_point()
    assert verify_point(m, x0).ok
    price = SV._native_kernel_incumbent_value(m, None, 1.0, 0.0, 2)
    v, x = price.publication_priced(float(x0.sum()), x0)
    assert price.publication_repaired == 1  # the probe fired
    # the value is the repaired point's, which is what publication reports
    rep = _repair(m, x0)
    assert rep.x is not None
    np.testing.assert_array_equal(x, rep.x)
    assert v == pytest.approx(float(rep.x.sum()), abs=0, rel=1e-15)
    assert v > float(x0.sum())
    assert verify_point(m, x).ok
    # and publication's repair leaves the priced point where it is
    assert _repair(m, x).x is None


@pytest.mark.unit
def test_publication_priced_leaves_an_exact_point_unchanged():
    m = _hyperbola()
    x0 = np.array([2.0, 1.0])
    price = SV._native_kernel_incumbent_value(m, None, 1.0, 0.0, 2)
    v, x = price.publication_priced(3.0, x0)
    assert price.publication_repaired == 0
    assert v == 3.0
    np.testing.assert_array_equal(x, x0)


@pytest.mark.unit
def test_publication_priced_keeps_columns_past_n_orig():
    # A seed may carry lift columns after the originals; only the originals move.
    m = _hyperbola()
    x0 = np.concatenate([_residual_point(), [7.0, -3.0]])
    price = SV._native_kernel_incumbent_value(m, None, 1.0, 0.0, 2)
    _, x = price.publication_priced(float(x0[:2].sum()), x0)
    assert x.shape == x0.shape
    np.testing.assert_array_equal(x[2:], x0[2:])
    assert _repair(m, x[:2]).x is None


@pytest.mark.unit
@pytest.mark.parametrize("as_is", [False, True])
def test_primal_hook_offers_its_point_at_the_publication_value(monkeypatch, as_is):
    # ``x0`` verifies, so with #2894 on the hook takes it without the re-solve.
    monkeypatch.setenv("DISCOPT_NATIVE_HOOK_NEAR", "1" if as_is else "0")
    m = _hyperbola()
    x0 = _residual_point()
    calls = {"n": 0}

    def fake_repair(model, x, source, deadline, **kw):
        calls["n"] += 1
        return x0.copy(), float(x0.sum())

    monkeypatch.setattr(SV, "_native_kernel_repair_point", fake_repair)
    price = SV._native_kernel_incumbent_value(m, None, 1.0, 0.0, 2)
    hook = SV._native_kernel_primal_hook(m, None, 1.0, 0.0, 2, None, price=price)
    out = hook(x0, None)
    assert calls["n"] == (0 if as_is else 1) and out is not None
    v, x = out
    rep = _repair(m, x0)
    assert rep.x is not None
    np.testing.assert_array_equal(np.asarray(x), rep.x)
    assert v == pytest.approx(float(rep.x.sum()), abs=0, rel=1e-15)
    # without the pricer the hook offers the unrepaired value (the pre-#2701 path)
    bare = SV._native_kernel_primal_hook(m, None, 1.0, 0.0, 2, None)
    v0, _ = bare(x0, None)
    assert v0 == float(x0.sum()) < v


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.usefixtures("other_routes")  # the kernel's publication repair
def test_kall_circlesrectangles_c1r12_certifies_without_highspy(monkeypatch):
    monkeypatch.setitem(sys.modules, "highspy", None)
    from discopt.modeling.core import from_nl

    m = from_nl(str(NL))
    r = m.solve(time_limit=60)
    stats = r.solver_stats or {}
    assert stats.get("tree/publication_repaired", 0.0) > 0  # the mechanism fired
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    # the certificate holds on the published pair, at the requested tolerances
    assert stats.get("certificate/published_pair_refused") is None
    assert stats.get("certificate/repair_decertified") is None
    assert r.bound <= r.objective
    assert (r.objective - r.bound) <= 1e-4 * max(abs(r.objective), abs(r.bound))
    assert r.bound <= SOLU_BEST + 1e-9
    assert r.objective == pytest.approx(SOLU_BEST, abs=1e-8)


@pytest.mark.slow
@pytest.mark.correctness
@pytest.mark.requires_rust_solver
def test_kall_circlesrectangles_c1r12_certifies_on_the_default_route(monkeypatch):
    monkeypatch.setitem(sys.modules, "highspy", None)
    from discopt.modeling.core import from_nl

    r = from_nl(str(NL)).solve(time_limit=60)
    assert r.algorithm_route.endswith("rust-spatial: discopt-solver"), r.algorithm_route
    assert r.status == "optimal" and r.gap_certified, (r.status, r.objective, r.bound)
    assert r.bound <= SOLU_BEST + 1e-9
    assert r.objective == pytest.approx(SOLU_BEST, rel=1e-4)
