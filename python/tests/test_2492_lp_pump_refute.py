"""#2492: the LP pump refutes an integer assignment before its sub-NLP
(``DISCOPT_LP_PUMP_REFUTE``).

* :func:`~discopt._relax.lp_feasibility_pump._assignment_refuted` tells apart an
  assignment FBBT refutes, one only the McCormick LP over the propagated box refutes
  (FBBT stalls on it: the proof needs the sum of three rows), and a feasible one;
* :func:`~discopt._relax.nonlinear_bound_tightening.sign_lps_suppressed` switches the
  #1981 sign LPs off inside its block only;
* with the flag on, the pump runs no sub-NLP on a refuted assignment and runs every
  sub-NLP with the sign LPs off; with it off (``=0``; the default is ON since its
  section 5 panel) the same pump hands the sub-NLP a refutable assignment.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._relax import lp_feasibility_pump as lpfp
from discopt._relax import nonlinear_bound_tightening as nbt
from discopt._relax import primal_heuristics as ph
from discopt._relax.term_classifier import classify_nonlinear_terms
from discopt._relax.undercover import _SeedBoxPropagator


def _model() -> dm.Model:
    """``b1 = 1`` is LP-infeasible but not FBBT-infeasible (the three pair rows sum to
    ``x + y + z >= 1.8 > 1.7``); ``b2 = 1`` is FBBT-infeasible (``w >= 0.5``,
    ``w <= 0``). Only ``b1 = b2 = 0`` is feasible. The objective keeps both binaries
    fractional at the LP optimum, so the pump runs."""
    m = dm.Model("refute")
    b1 = m.binary("b1")
    b2 = m.binary("b2")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=0.0, ub=1.0)
    z = m.continuous("z", lb=0.0, ub=1.0)
    w = m.continuous("w", lb=0.0, ub=1.0)
    m.subject_to(x + y >= 1.2 * b1)
    m.subject_to(y + z >= 1.2 * b1)
    m.subject_to(x + z >= 1.2 * b1)
    m.subject_to(x + y + z <= 1.7)
    m.subject_to(w >= 0.5 * b2)
    m.subject_to(w <= 1.0 - b2)
    m.minimize(x * y + w - 2.0 * b1 - 2.0 * b2)
    return m


def _pump_model() -> dm.Model:
    """The root McCormick LP admits ``b1 = 1`` (``x*y <= 0.25`` relaxes to ``w >= 0``,
    ``w >= 2x + 2y - 4`` over ``[0, 2]^2``), but with ``b1`` fixed at 1 the box is
    ``x, y >= 0.75`` and ``x*y >= 0.5625``: refuted. The objective puts the LP optimum
    at ``b1 = 1``, ``b2 = 2/3``, so the pump runs and proposes ``b1 = 1``."""
    m = dm.Model("refute_pump")
    b1 = m.binary("b1")
    b2 = m.binary("b2")
    x = m.continuous("x", lb=0.0, ub=2.0)
    y = m.continuous("y", lb=0.0, ub=2.0)
    w = m.continuous("w", lb=0.0, ub=1.0)
    m.subject_to(x * y <= 0.25)
    m.subject_to(x >= 0.75 * b1)
    m.subject_to(y >= 0.75 * b1)
    m.subject_to(w >= 0.5 * b2)
    m.subject_to(w <= 1.0 - b2)
    m.minimize(w - 2.0 * b1 - 2.0 * b2 + 0.01 * x)
    return m


def _setup(m):
    ev = H._evaluator(m)
    im = np.asarray(H._int_mask(m), dtype=bool)
    lb, ub = (np.asarray(v, dtype=np.float64) for v in ev.variable_bounds)
    return ev, im, lb, ub


@pytest.mark.parametrize("engine", ["auto"])
def test_assignment_refuted_tells_fbbt_lp_and_feasible_apart(engine):
    m = _model()
    _ev, im, lb, ub = _setup(m)
    idx = np.flatnonzero(im)
    assert idx.size == 2
    terms = classify_nonlinear_terms(m)
    prop = _SeedBoxPropagator(m, lb, ub, im)
    assert prop.usable
    deadline = time.perf_counter() + 30.0
    got = {
        (a, b): lpfp._assignment_refuted(
            m, terms, prop, lb, ub, idx, np.array([a, b], dtype=np.float64), deadline, engine
        )
        for a in (0.0, 1.0)
        for b in (0.0, 1.0)
    }
    assert got == {
        (0.0, 0.0): None,
        (1.0, 0.0): "lp",
        (0.0, 1.0): "fbbt",
        (1.0, 1.0): "fbbt",
    }
    # Without a propagator the LP alone still refutes the FBBT case.
    assert (
        lpfp._assignment_refuted(
            m, terms, None, lb, ub, idx, np.array([0.0, 1.0]), deadline, engine
        )
        == "lp"
    )


def test_assignment_refuted_past_deadline_is_no_proof():
    m = _model()
    _ev, im, lb, ub = _setup(m)
    idx = np.flatnonzero(im)
    out = lpfp._assignment_refuted(
        m,
        classify_nonlinear_terms(m),
        None,
        lb,
        ub,
        idx,
        np.array([1.0, 0.0]),
        time.perf_counter() - 1.0,
        "auto",
    )
    assert out is None


def test_sign_lps_suppressed_is_scoped(monkeypatch):
    monkeypatch.delenv("DISCOPT_FBBT_SIGN_DOMAIN", raising=False)
    assert nbt._lp_sign_enabled()
    with nbt.sign_lps_suppressed():
        assert not nbt._lp_sign_enabled()
    assert nbt._lp_sign_enabled()


def test_flag_defaults_on_with_opt_out(monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_PUMP_REFUTE", raising=False)
    assert lpfp.lp_pump_refute_enabled()
    monkeypatch.setenv("DISCOPT_LP_PUMP_REFUTE", "0")
    assert not lpfp.lp_pump_refute_enabled()


def _run_pump(monkeypatch, flag: str):
    monkeypatch.setenv("DISCOPT_LP_PUMP_REFUTE", flag)
    monkeypatch.delenv("DISCOPT_LP_PUMP_CYCLE_LOOP", raising=False)
    monkeypatch.delenv("DISCOPT_FBBT_SIGN_DOMAIN", raising=False)
    m = _pump_model()
    ev, im, lb, ub = _setup(m)
    idx = np.flatnonzero(im)
    real = ph.subnlp
    calls: list[tuple[tuple[float, ...], bool]] = []

    def spy(model, x0, *a, **k):
        calls.append((tuple(np.round(np.asarray(x0)[idx])), nbt._lp_sign_enabled()))
        return real(model, x0, *a, **k)

    monkeypatch.setattr(ph, "subnlp", spy)
    st: dict = {}
    pts = list(
        lpfp.lp_feasibility_pump(
            m,
            lb,
            ub,
            im,
            time.perf_counter() + 30.0,
            evaluator=ev,
            backend=H._backend({}),
            stats=st,
            max_rounds=50,
        )
    )
    return m, calls, st, pts


def test_pump_skips_refuted_assignments_with_flag_on(monkeypatch):
    m, calls, st, _pts = _run_pump(monkeypatch, "1")
    refuted = st.get("refuted_fbbt", 0) + st.get("refuted_lp", 0)
    # The probe fired: the pump proposed at least one refutable assignment.
    assert refuted > 0, st
    assert st["subnlps"] == refuted + len(calls)
    # No sub-NLP ran on an assignment the check refutes (b1 = 1 or b2 = 1), and
    # every one ran without sign LPs.
    assert all(assign == (0.0, 0.0) for assign, _ in calls), calls
    assert all(not sign_on for _, sign_on in calls), calls


def test_pump_refutes_nothing_with_flag_off(monkeypatch):
    _m, calls, st, _pts = _run_pump(monkeypatch, "0")
    assert "refuted_fbbt" not in st and "refuted_lp" not in st
    assert st["subnlps"] == len(calls) > 0
    # The same pump without the flag hands the sub-NLP a refutable assignment.
    assert any(assign != (0.0, 0.0) for assign, _ in calls), calls
    assert all(sign_on for _, sign_on in calls)
