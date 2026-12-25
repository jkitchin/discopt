"""#2584: a GAMS ``discopt.opt`` with ``tol`` / ``constr_viol_tol`` keeps the kernel.

The option file forwards those keys as ``pounce_options``. Three defects:

1. ``pounce_options`` was a native-kernel *lever*, so any such solve was routed to
   the Python spatial tree, although #2421 already passes the caller's NLP options
   to every NLP the kernel route makes (and the alias ``ipopt_options``, the same
   dict, never was a lever). Reported: an exact WTN power-chain instance the
   kernel certified in 666 s hit a 3600 s limit with an open gap on the tree.
2. A requested ``constr_viol_tol`` below 1e-6 did not tighten what a certified
   point is held to: every exit gate holds it to 1e-6. ``Model.solve`` now judges
   the published point against the request and withdraws a certificate it fails.
3. Found while fixing 1: on the Python spatial tree a refused POUNCE option was
   swallowed by the heuristics' ``except Exception`` and the solve published
   ``optimal`` with the option dropped. It now refuses the solve.
"""

from __future__ import annotations

import math
import warnings

import discopt.modeling as dm
import numpy as np
import pytest
from discopt.solvers import (
    PounceOptionError,
    option_refusal_scope,
    pending_option_refusal,
    record_option_refusal,
)
from discopt.validation import feasibility
from test_issue_1615_ignored_options import _haverly

pytestmark = pytest.mark.requires_pounce

_TIGHT = {"tol": 1e-9, "constr_viol_tol": 1e-9}


def _solve(m, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = m.solve(time_limit=60, **kw)
    bypass = [w for w in caught if "native spatial branch-and-bound kernel" in str(w.message)]
    return r, bypass


# ── 1. pounce_options stays on the native kernel ─────────────────────────────


@pytest.mark.parametrize("spelling", ["pounce_options", "ipopt_options"])
@pytest.mark.usefixtures("no_presolve_apply")
def test_tight_nlp_options_keep_the_native_kernel(spelling):
    r, bypass = _solve(_haverly(), **{spelling: dict(_TIGHT)})
    assert bypass == [], [str(w.message) for w in bypass]
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert r.status == "optimal"
    assert r.objective == pytest.approx(400.0, abs=1e-6)


def test_kernel_route_nlps_receive_the_pounce_options(monkeypatch):
    """The same spy as #2421's ``ipopt_options`` test, with the ``pounce_options``
    spelling the GAMS link uses: every NLP the kernel route makes sees ``tol``."""
    from discopt.solvers import nlp_pounce

    calls: list[dict] = []
    real = nlp_pounce.solve_nlp

    def spy(*args, **kwargs):
        calls.append(dict(kwargs.get("options") or {}))
        return real(*args, **kwargs)

    monkeypatch.setattr(nlp_pounce, "solve_nlp", spy)
    m = dm.Model("well")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    m.minimize((x**2 - 1) ** 2 + y**2 + 0.3 * x)
    m.subject_to(x + y >= -2)
    r, _ = _solve(m, pounce_options={"tol": 1e-9})
    assert r.algorithm_route.startswith("native-spatial"), r.algorithm_route
    assert calls, "no NLP solve was observed"
    assert all(c.get("tol") == 1e-9 for c in calls), calls


# ── 3. a refused option refuses the solve on every route ─────────────────────


@pytest.mark.parametrize(
    "kw",
    [
        {},  # the native kernel
        {"strategy": "depth_first"},  # the Python spatial tree (used to swallow it)
    ],
)
def test_a_refused_option_refuses_the_solve(kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(PounceOptionError, match="theta_min"):
            _haverly().solve(time_limit=60, pounce_options={"theta_min": 1e-4}, **kw)


def test_refusal_scope_is_shared_by_nested_solves():
    err = PounceOptionError("x")
    assert record_option_refusal(err) is err  # outside a solve: nothing recorded
    with option_refusal_scope() as outer:
        with option_refusal_scope() as inner:
            assert inner is outer
            record_option_refusal(err)
        assert outer == [err] and pending_option_refusal() is err
    assert pending_option_refusal() is None
    with option_refusal_scope() as fresh:
        assert fresh == []


# ── 2. the published point is held to a tighter constr_viol_tol ──────────────


def _row_model():
    m = dm.Model("rows")
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    m.minimize(x + y)
    m.subject_to(x * y == 2)
    return m


def test_absolute_feasibility_excess_measures_rows_and_box():
    from discopt._tape_nlp_evaluator import make_evaluator

    m = _row_model()
    ev = make_evaluator(m)
    n = 0
    exc, where, cmp_ = feasibility.absolute_feasibility_excess(
        m, np.array([1.0, 2.0 + 5e-8]), evaluator=ev
    )
    assert exc == pytest.approx(5e-8, rel=1e-3) and "row 0" in where and cmp_ > 0
    n += 1
    exc, where, _ = feasibility.absolute_feasibility_excess(m, np.array([-3e-8, 2.0]), evaluator=ev)
    # x*y = -6e-8 misses 2 by ~2, which dominates the 3e-8 box violation.
    assert exc == pytest.approx(2.0, rel=1e-6) and "row 0" in where
    n += 1
    exc, _, _ = feasibility.absolute_feasibility_excess(m, np.array([1.0, 2.0]), evaluator=ev)
    assert exc <= 0.0  # exact: only float noise, which is forgiven
    n += 1
    exc, where, _ = feasibility.absolute_feasibility_excess(
        m, np.array([math.nan, 2.0]), evaluator=ev
    )
    assert exc == math.inf
    n += 1
    assert n == 4


def test_a_tight_request_is_measured_and_kept_when_met():
    r, _ = _solve(_haverly(), pounce_options=dict(_TIGHT))
    assert r.status == "optimal" and r.gap_certified
    assert r.solver_stats["certificate/requested_feasibility_excess"] <= 1e-9
    assert "certificate/requested_feasibility_unmet" not in r.solver_stats


@pytest.mark.parametrize("kw", [{}, {"pounce_options": {"constr_viol_tol": 1e-6}}])
def test_no_tighter_request_no_check(kw):
    r, _ = _solve(_haverly(), **kw)
    assert "certificate/requested_feasibility_excess" not in r.solver_stats


def test_a_point_outside_the_request_loses_its_certificate(monkeypatch):
    """The point the route certified at 1e-6 is 1e-7 out: it is published, but as
    ``feasible`` and uncertified; ``bound`` is not touched."""
    base, _ = _solve(_haverly())
    seen = []

    def outside(model, x, *, evaluator, variables=None):
        seen.append(len(x))
        return 1e-7, "constraint row 0", 2

    monkeypatch.setattr(feasibility, "absolute_feasibility_excess", outside)
    r, _ = _solve(_haverly(), pounce_options={"constr_viol_tol": 1e-9})
    assert seen, "the check never ran"
    assert r.status == "feasible" and not r.gap_certified
    assert r.objective == pytest.approx(base.objective, abs=1e-6)
    assert r.bound == pytest.approx(base.bound, abs=1e-6)
    assert r.solver_stats["certificate/requested_feasibility_unmet"] == 1.0
    assert r.solver_stats["certificate/requested_feasibility_excess"] == pytest.approx(1e-7)


# ── found by the #2584 panel: NLP options keep a convex MINLP off #1059 ──────


def _convex_minlp():
    m = dm.Model("convex_minlp")
    x = m.continuous("x", lb=0, ub=4)
    y = m.binary("y")
    m.minimize((x - 2.5) ** 2 + 3 * y)
    m.subject_to(x <= 1 + 3 * y)
    return m


def test_nlp_options_declining_the_convex_route_are_reported():
    import discopt.solver as solver_mod

    assert solver_mod._convex_minlp_auto_route(_convex_minlp())[0] is not None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = _convex_minlp().solve(time_limit=60, pounce_options={"tol": 1e-9})
    hits = [w for w in caught if "MIP-NLP route" in str(w.message)]
    assert len(hits) == 1, [str(w.message) for w in caught]
    assert r.objective == pytest.approx(min(1.5**2, 3.0), abs=1e-6)


@pytest.mark.parametrize(
    ("build", "kw"),
    [
        (_convex_minlp, {}),  # routed: nothing declined
        (_convex_minlp, {"nlp_bb": True}),  # an engine the caller named
        (_haverly, {"pounce_options": {"tol": 1e-9}}),  # nonconvex: never routed
    ],
)
def test_no_route_warning_when_nothing_was_declined_for_nlp_options(build, kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build().solve(time_limit=60, **kw)
    assert not [w for w in caught if "MIP-NLP route" in str(w.message)]
