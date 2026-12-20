"""#2694: a reused evaluator kept perspective terms from an earlier solve.

``_decompose_model`` set ``_perspective_oa_terms`` only when the switch was on. With
the switch then turned off and ``x.lb`` lowered, the stale term (valid only while
``x >= 0``) strengthened the tangent by ``1 - y`` and OA certified 0 on a minimum
of -1.
"""

import pytest
from discopt import Model
from discopt.solvers.oa import _decompose_model


def _model(lower):
    m = Model()
    x = m.continuous("x", lb=lower, ub=1)
    y = m.binary("y")
    z = m.binary("z")
    m.subject_to(x <= y)
    m.subject_to(y + z <= 1)
    m.minimize(x**2 + 2 * x + y)
    return m, x


def _solve(m):
    return m.solve(solver="mip-nlp", mip_nlp_method="oa", time_limit=60)


def test_switch_off_clears_terms_on_a_reused_evaluator(monkeypatch):
    m, x = _model(0)
    monkeypatch.setenv("DISCOPT_PERSPECTIVE_OA_CUT", "1")
    ev = _decompose_model(m).evaluator
    assert ev._perspective_oa_terms  # x**2 over the semicontinuous x is lifted
    x.lb = -2
    monkeypatch.setenv("DISCOPT_PERSPECTIVE_OA_CUT", "0")
    d = _decompose_model(m)
    assert d.evaluator._perspective_oa_terms == []
    assert d.evaluator._perspective_epigraph is None
    assert d.evaluator._perspective_row_epigraph is None


def test_reused_model_certifies_the_new_minimum(monkeypatch):
    monkeypatch.setenv("DISCOPT_PERSPECTIVE_OA_CUT", "1")
    m, x = _model(0)
    r1 = _solve(m)
    assert r1.objective == pytest.approx(0.0, abs=1e-6)
    x.lb = -2
    monkeypatch.setenv("DISCOPT_PERSPECTIVE_OA_CUT", "0")
    r2 = _solve(m)
    assert r2.bound <= -1.0 + 1e-6
    assert r2.objective == pytest.approx(-1.0, abs=1e-6)
    monkeypatch.setenv("DISCOPT_PERSPECTIVE_OA_CUT", "1")
    r4 = _solve(m)
    assert r4.objective == pytest.approx(-1.0, abs=1e-6)
    assert r4.bound <= -1.0 + 1e-6
