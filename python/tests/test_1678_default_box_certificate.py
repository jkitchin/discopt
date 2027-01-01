"""#1678 (b) / II.20 -- no certificate may rest on the default ``±9.999e19`` box.

A continuous variable declared without a bound gets ``DEFAULT_VARIABLE_BOUND`` on
that side. #850 had read that number as a declared finite bound, so the spatial tree
certified ``min x - z**2`` s.t. ``z*x <= 3`` (``x`` free, ``z in [-2, 2]``) as
``optimal`` with objective = bound = ``-9.999e19`` and ``gap_certified=True``. That
problem is unbounded (``z = 0``, ``x -> -inf``): a false certificate.

The contract now:

* the default box means "no bound". An LP/MILP that runs off along it is proved
  ``unbounded``, and so is a nonlinear model by the Rust solver. Any other result
  whose point sits on it is ``feasible`` with no dual bound, never ``optimal``, and
  a warning names the variable.
* a bound the user *wrote*, however large (``1e17``, ``9.9e19``), is honoured as
  posed, so the corner certificate of #850 still stands for it.
* models whose answer does not touch the default box are unaffected.
"""

from __future__ import annotations

import warnings

import discopt.modeling as dm
import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("no_shor_step")

_MATCH = "sits on the default variable bound"


def _solve(m, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = m.solve(time_limit=20, **kw)
    return r, [str(w.message) for w in caught]


def _nlp_1678():
    m = dm.Model("nlp_1678")
    x = m.continuous("x")
    z = m.continuous("z", lb=-2, ub=2)
    m.subject_to(z * x <= 3)
    m.minimize(x - z**2)
    return m


def _minlp():
    m = dm.Model("minlp_free")
    x = m.continuous("x")
    k = m.integer("k", lb=0, ub=3)
    m.subject_to(k * x <= 3)
    m.minimize(x - k**2)
    return m


def _nonconvex_qp():
    m = dm.Model("qp_free")
    x = m.continuous("x")
    z = m.continuous("z", lb=-2, ub=2)
    m.minimize(x - z**2)
    return m


def _max_nlp():
    m = dm.Model("max_free")
    x = m.continuous("x")
    z = m.continuous("z", lb=-2, ub=2)
    m.subject_to(z * x >= -3)
    m.maximize(x + z**2)
    return m


_RUNS_OFF = [_nlp_1678, _minlp, _nonconvex_qp, _max_nlp]


@pytest.mark.parametrize("build", _RUNS_OFF)
def test_a_model_that_runs_off_is_unbounded(build):
    """The Rust solver proves it, by a direction in exact arithmetic."""
    r, msgs = _solve(build())
    assert r.status == "unbounded", (r.status, r.objective, r.bound)
    assert r.bound is None and not r.gap_certified
    assert r.solver_stats.get("certificate/default_box_withheld") is None
    assert not any(_MATCH in m for m in msgs), msgs


@pytest.mark.usefixtures("python_routes")
@pytest.mark.parametrize("build", _RUNS_OFF)
def test_no_certificate_on_the_default_box(build):
    r, msgs = _solve(build())
    assert r.status != "optimal", (r.status, r.objective, r.bound)
    assert not r.gap_certified
    assert r.bound is None and r.gap is None
    # The point is still published (it is feasible); only the claim is withdrawn.
    # The stop reason is the route's: the Python tree ends ``feasible``; the native
    # kernel (#2421 admits ``_nlp_1678`` / ``_max_nlp``) runs to the default
    # ``max_nodes`` and ends ``node_limit``.
    assert r.status in ("feasible", "node_limit", "time_limit") and r.x is not None
    # Under load the tree can stop on the time limit before the incumbent reaches
    # the corner; that result is already uncertified and the guard has nothing to
    # withdraw. When the point does sit on the box, the guard must have fired.
    on_box = any(np.any(np.abs(np.asarray(v)) >= 1e19) for v in r.x.values())
    if on_box:
        assert r.solver_stats.get("certificate/default_box_withheld") == 1.0
        assert any(_MATCH in m for m in msgs), msgs
    else:
        assert r.solver_stats.get("certificate/default_box_withheld") is None


def test_a_time_limited_point_on_the_box_is_still_named():
    """The shape CI produced under load: the tree stopped on its time limit after
    the incumbent reached the corner, with no bound and no claim. The guard had
    nothing to withdraw and stayed silent, so the box went unnamed and the
    parametrized test above failed its ``default_box_withheld`` assertion."""
    from discopt.modeling.core import SolveResult

    m = _nlp_1678()
    r = SolveResult(
        status="feasible",
        objective=-9.979e19,
        x={"x": np.asarray(-9.979e19), "z": np.asarray(0.0)},
    )
    assert r.bound is None and not r.gap_certified
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m._withhold_default_box_certificate(r)
    assert r.solver_stats.get("certificate/default_box_withheld") == 1.0
    assert any(_MATCH in str(w.message) for w in caught)
    assert r.status == "feasible" and r.bound is None and not r.gap_certified


def test_an_explicit_huge_bound_is_honoured():
    """The #850 reading survives for a bound the user wrote."""
    m = dm.Model("nlp_explicit")
    x = m.continuous("x", lb=-1e17)
    z = m.continuous("z", lb=-2, ub=2)
    m.subject_to(z * x <= 3)
    m.minimize(x - z**2)
    r, msgs = _solve(m)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-1e17, rel=1e-9)
    assert not any(_MATCH in m for m in msgs)


@pytest.mark.parametrize("backend", ["highs", "rust"])
def test_lp_and_milp_on_the_default_box_are_unbounded(monkeypatch, backend):
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", backend)
    m = dm.Model("lp")
    x = m.continuous("x", lb=0)
    m.minimize(-x)
    r, _ = _solve(m)
    assert r.status == "unbounded", (r.status, r.objective)

    m = dm.Model("milp")
    x = m.continuous("x", lb=0)
    b = m.binary("b")
    m.subject_to(x >= b)
    m.minimize(-x + b)
    r, _ = _solve(m)
    if backend == "highs":
        assert r.status == "unbounded", (r.status, r.objective)
    else:
        # The Rust MILP route has no ray proof; it must at least not certify.
        assert r.status != "optimal" and not r.gap_certified, (r.status, r.objective)


@pytest.mark.parametrize("backend", ["highs", "rust"])
def test_explicit_huge_lp_bound_is_optimal_at_the_corner(monkeypatch, backend):
    monkeypatch.setenv("DISCOPT_LP_MILP_BACKEND", backend)
    m = dm.Model("lp_explicit")
    x = m.continuous("x", lb=0, ub=1e18)
    m.minimize(-x)
    r, _ = _solve(m)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-1e18, rel=1e-9)


def _bounded_free_nlp():
    m = dm.Model("bounded_free")
    x = m.continuous("x")
    y = m.continuous("y")
    m.subject_to(x * y >= 1)
    m.subject_to(x >= 0.5)
    m.minimize(x**2 + y**2)
    return m, 2.0


def _convex_qp_free():
    m = dm.Model("convex_free")
    x = m.continuous("x")
    m.minimize((x - 3) ** 2)
    return m, 0.0


def _degenerate_lp_free():
    m = dm.Model("degenerate_free")
    m.continuous("x", lb=0)  # zero objective coefficient, nothing pushes it
    y = m.continuous("y", lb=1)
    m.minimize(y)
    return m, 1.0


@pytest.mark.parametrize("build", [_bounded_free_nlp, _convex_qp_free, _degenerate_lp_free])
def test_free_variables_away_from_the_box_keep_their_certificate(build):
    m, opt = build()
    r, msgs = _solve(m)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(opt, abs=1e-5)
    assert not any(_MATCH in m for m in msgs)
    assert all(np.all(np.abs(np.asarray(v)) < 1e19) for v in r.x.values())


@pytest.mark.parametrize("route", ["1", "0"])
def test_no_dual_bound_of_the_default_box_without_a_point(monkeypatch, route):
    """An unbounded convex MIQP (#1699) must not publish a bound the size of the
    invented box: ``-1.9998e20`` was measured on the convex-MINLP route, and the
    true infimum is ``-inf``."""
    m = dm.Model("unb_miqp")
    x = m.continuous("x", lb=0)
    y = m.continuous("y", lb=0)
    z = m.integer("z", lb=0, ub=3)
    m.minimize(-x - y + z * z)
    m.subject_to(x - y <= 1)
    r, _ = _solve(m)
    assert r.status != "optimal" and not r.gap_certified, (r.status, r.bound)
    assert r.bound is None or abs(r.bound) < 1e19, (r.status, r.bound)


def test_an_unreferenced_free_variable_does_not_block_the_certificate():
    """A GAMS ``obj =e= f(x)`` folded into the objective leaves ``obj`` referenced
    by nothing, and the solver may report it at the box side. It cannot make the
    problem unbounded, so it must not withdraw the certificate (test_1613's
    semicontinuous cases measured ``feasible`` until the guard skipped it)."""
    import textwrap

    from discopt.modeling.gams_parser import parse_gams

    m = parse_gams(
        textwrap.dedent(
            """
            Semicont Variable x; Variable obj;
            x.lo = 2; x.up = 10;
            Equation e; e.. obj =e= sqr(x - 0.8);
            Model mm /all/; Solve mm using minlp minimizing obj;
            """
        )
    )
    assert m._referenced_variable_names() is not None
    assert "obj" not in m._referenced_variable_names()
    r, msgs = _solve(m)
    assert r.status == "optimal" and r.gap_certified, (r.status, r.x)
    assert r.objective == pytest.approx(0.64, abs=1e-6)
    assert not any(_MATCH in m for m in msgs)
