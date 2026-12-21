"""#2734: GOA's certificate is judged by the tolerances it actually ran to.

``solve_goa`` forwards ``rel_gap`` / ``abs_tol`` to AMP, but ``solve_model``
judged the published pair by the generic ``gap_tolerance`` / ``abs_gap_tolerance``,
so ``mip_nlp_method="goa", rel_gap=0.5`` withdrew a pair direct AMP certifies at
the same request. GOA now records its effective pair (AMP: ``rel_gap`` and
``abs_tol`` > ``abs_gap_tolerance`` > default; convex OA: ``rel_gap`` and the
request, the AMP-only ``abs_tol`` ignored), and ``solve_model`` judges by it. A
loose ``abs_tol`` no longer widens what AMP treats as rounding in the bound order.
"""

from __future__ import annotations

import warnings

import pytest
from discopt.modeling import Model
from discopt.solvers.amp import _amp_abs_gap_with_bound_tolerance

pytestmark = pytest.mark.requires_pounce

GOA = dict(solver="mip-nlp", mip_nlp_method="goa")


def _ring():
    m = Model()
    x = m.continuous("x", shape=(2,), lb=0, ub=2)
    m.subject_to(x[0] ** 2 + x[1] ** 2 >= 2)
    m.minimize(x[0] + x[1])
    return m


def _solve(m, **kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = m.solve(threads=1, time_limit=30, max_iter=100, **kw)
    return r, [str(w.message) for w in seen]


def _refused(r):
    return (r.solver_stats or {}).get("certificate/published_pair_refused")


@pytest.mark.parametrize(
    "opts",
    [
        dict(rel_gap=0.5),
        dict(abs_tol=0.5),
        dict(abs_gap_tolerance=0.5),
        dict(mip_nlp_options={"rel_gap": 0.5}),
        dict(mip_nlp_options={"abs_tol": 0.5}),
    ],
    ids=["rel_gap", "abs_tol", "abs_gap_tolerance", "options-rel_gap", "options-abs_tol"],
)
def test_goa_amp_branch_matches_direct_amp(opts):
    direct_opts = {k: v for k, v in opts.items() if k != "mip_nlp_options"}
    direct_opts.update(opts.get("mip_nlp_options", {}))
    direct = _solve(_ring(), solver="amp", **direct_opts)[0]
    r, msgs = _solve(_ring(), **GOA, **opts)
    assert direct.status == "optimal" and direct.gap_certified
    # The pair this example produces has rel gap ~0.057 and abs gap ~0.081: it
    # meets the 0.5 request, so GOA must not withdraw it.
    assert r.objective - r.bound > 1e-3, (r.objective, r.bound)
    assert r.status == "optimal", (r.status, msgs)
    assert r.gap_certified
    assert _refused(r) is None
    assert not any("ignores solve_model options" in s for s in msgs), msgs


def _open_pair(**kw):
    # max_iter=1 stops AMP with the open pair (measured: 1.41421 vs 1.33333).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _ring().solve(threads=1, time_limit=30, max_iter=1, **GOA, **kw)
    assert r.objective is not None and r.bound is not None
    assert r.objective - r.bound > 0.05, (r.objective, r.bound)
    return r


def test_goa_pair_failing_a_tighter_request_is_not_certified():
    r = _open_pair(rel_gap=1e-4, abs_tol=1e-6)
    assert not r.gap_certified
    assert r.status != "optimal"


def test_explicit_abs_tol_wins_over_abs_gap_tolerance():
    # abs_gap_tolerance alone (0.5) would close the 0.08 pair; the explicit abs_tol
    # and rel_gap ask for 1e-9, which it does not meet.
    r = _open_pair(rel_gap=1e-9, abs_tol=1e-9, abs_gap_tolerance=0.5)
    assert not r.gap_certified
    assert r.status != "optimal"


def test_convex_oa_branch_judges_by_rel_gap_and_ignores_abs_tol():
    from discopt.solvers.oa import solve_goa

    m = Model()
    x = m.continuous("x", lb=-2, ub=2)
    y = m.binary("y")
    m.subject_to(x >= 0.5 - y)
    m.minimize((x - 0.3) ** 2 + y)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = solve_goa(m, time_limit=30, rel_gap=0.25, abs_tol=1e-12)
    assert any("AMP-only GOA option(s) are ignored" in str(w.message) for w in seen)
    assert r._effective_gap_tolerances == (0.25, None)
    r2, _ = _solve(m, **GOA, rel_gap=0.25, abs_tol=1e-12)
    assert r2.status == "optimal" and r2.gap_certified


def test_loose_abs_tol_does_not_excuse_an_inverted_bound():
    # A bound 0.5 above the incumbent is not rounding, whatever abs_tol is.
    assert _amp_abs_gap_with_bound_tolerance(1.5, 1.0, 0.5) == (None, False)
    assert _amp_abs_gap_with_bound_tolerance(1.5, 1.0, 1e-6) == (None, False)
    # Genuine rounding is still absorbed, and a tight abs_tol stays tight.
    assert _amp_abs_gap_with_bound_tolerance(1.0 + 1e-9, 1.0, 0.5) == (0.0, True)
    assert _amp_abs_gap_with_bound_tolerance(1.0 + 1e-7, 1.0, 1e-12) == (None, False)
