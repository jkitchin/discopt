"""#2709 follow-up: GBD's dense ``(m, n)`` Jacobian and ``(n, n)`` Hessian sites.

* ``FeasibilityPhaseEvaluator`` (the elastic phase-1 NLP) returned
  ``has_sparse_structure() == False`` unconditionally, so every phase-1 solve took
  the dense callback path: a dense ``(m, n + 1)`` Jacobian and ``(n + 1, n + 1)``
  Hessian per iteration. It now forwards the base evaluator's pattern; these tests
  check the sparse callbacks reproduce the dense ones exactly and that a phase-1
  solve never asks for a dense derivative.
* ``gbd._attempt_recourse`` built the dense Jacobian for ``jac.T @ mu``; above the
  dense cap it now takes the CSR (``solver._jacobian_sized``).
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp

pytestmark = pytest.mark.unit


def _model():
    """Rows of every kind the elastic wrapper splits: ``<=``, ``>=``, a range
    (two elastic rows from one base row), an equality, a duplicate-prone body."""
    m = dm.Model("gbd2709")
    x = m.continuous("x", lb=0.0, ub=5.0)
    y = m.continuous("y", shape=(3,), lb=-2.0, ub=5.0)
    m.subject_to(x + y[0] <= 4.0)
    m.subject_to(y[1] * y[1] - x >= -1.0)
    m.subject_to(y[0] * y[2] + y[2] * y[0] + y[1] == 1.5)
    m.subject_to(dm.exp(y[2]) + x * y[1] <= 9.0)
    m.minimize(y[0] + y[1] + y[2])
    return m


def _phase1():
    from discopt._tape_nlp_evaluator import cached_tape_evaluator
    from discopt.decomposition.benders._feasibility import FeasibilityPhaseEvaluator
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    m = _model()
    ev = cached_tape_evaluator(m)
    cl, cu = (np.asarray(a, float).copy() for a in _infer_constraint_bounds(ev))
    cl[0] = -3.0  # make row 0 a range: two elastic rows from one base row
    lb, ub = (np.array(a, float).copy() for a in ev.variable_bounds)
    lb[0] = ub[0] = 1.0  # pin the master column
    return ev, FeasibilityPhaseEvaluator(ev, cl, cu, lb, ub)


def test_phase1_wrapper_reports_the_base_pattern():
    ev, fe = _phase1()
    assert ev.has_sparse_structure() is True
    assert fe.has_sparse_structure() is True
    assert fe.n_constraints == 6  # 1 range (2 rows) + 1 + equality (2 rows) + 1


@pytest.mark.parametrize("seed", range(3))
def test_phase1_sparse_jacobian_equals_dense(seed):
    _ev, fe = _phase1()
    z = np.random.default_rng(seed).uniform(-1.5, 3.0, fe.n_variables)
    rows, cols = fe.jacobian_structure()
    vals = fe.evaluate_jacobian_values(z)
    assert rows.shape == cols.shape == vals.shape
    got = sp.coo_matrix((vals, (rows, cols)), shape=(fe.n_constraints, fe.n_variables))
    np.testing.assert_array_equal(got.toarray(), fe.evaluate_jacobian(z))


@pytest.mark.parametrize("seed", range(3))
def test_phase1_sparse_hessian_equals_dense_lower_triangle(seed):
    _ev, fe = _phase1()
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1.5, 3.0, fe.n_variables)
    lam = rng.normal(size=fe.n_constraints)
    rows, cols = fe.hessian_structure()
    assert np.all(rows >= cols) and rows.max() < fe.n_variables - 1  # t has none
    vals = fe.evaluate_hessian_values(z, 0.7, lam)
    n = fe.n_variables
    got = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).toarray()
    want = np.tril(fe.evaluate_lagrangian_hessian(z, 0.7, lam))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_phase1_solve_asks_for_no_dense_derivative(monkeypatch):
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator
    from discopt.decomposition.benders import _feasibility as feas
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    try:
        from discopt.solvers.lp_pounce import POUNCE_AVAILABLE
    except ImportError:
        POUNCE_AVAILABLE = False
    if not POUNCE_AVAILABLE:
        pytest.skip("no NLP backend")
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = _model()
    ev = cached_tape_evaluator(m)
    cl, cu = _infer_constraint_bounds(ev)
    lb, ub = (np.array(a, float).copy() for a in ev.variable_bounds)
    lb[0] = ub[0] = 1.0
    dense = [0]

    def refuse(name):
        def _f(*a, **k):
            dense[0] += 1
            raise AssertionError(f"dense {name} called in the phase-1 solve (#2709)")

        return _f

    for name in ("evaluate_jacobian", "evaluate_lagrangian_hessian"):
        monkeypatch.setattr(TapeNLPEvaluator, name, refuse(name))
        monkeypatch.setattr(feas.FeasibilityPhaseEvaluator, name, refuse(name))
    verdict, info = feas.certify_recourse_feasibility(ev, cl, cu, lb, ub)
    assert verdict in ("feasible", "infeasible")
    assert dense[0] == 0


def test_gbd_recourse_gradient_uses_csr_above_the_cap(monkeypatch):
    """``jac.T @ mu`` from the CSR equals the dense product, and the dense
    Jacobian is never built once the model is over the cap."""
    import discopt.solver as solver_mod
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator, cached_tape_evaluator

    m = _model()
    ev = cached_tape_evaluator(m)
    x = np.array([1.0, 0.3, -0.7, 1.1])
    mu = np.array([0.5, 0.0, 1.25, 2.0])
    want = np.asarray(ev.evaluate_jacobian(x)).T @ mu
    monkeypatch.setattr(solver_mod, "_MAX_DENSE_JACOBIAN_ELEMS", 4)
    monkeypatch.setattr(
        TapeNLPEvaluator,
        "evaluate_jacobian",
        lambda self, x: (_ for _ in ()).throw(AssertionError("dense Jacobian (#2709)")),
    )
    jac = solver_mod._jacobian_sized(ev, x)
    assert sp.issparse(jac)
    np.testing.assert_allclose(np.asarray(jac.T @ mu).ravel(), want, rtol=0, atol=1e-14)


def test_gbd_solve_over_the_cap_builds_no_dense_jacobian(monkeypatch):
    """An end-to-end GBD solve with the dense cap at zero: the recourse cut path
    takes the CSR (the phase-1 path is sparse at every size)."""
    import discopt.solver as solver_mod
    from discopt.decomposition.benders import gbd as gbd_mod

    calls = []
    real = solver_mod._jacobian_sized

    def spy(evaluator, x):
        out = real(evaluator, x)
        calls.append(sp.issparse(out))
        return out

    monkeypatch.setattr(solver_mod, "_MAX_DENSE_JACOBIAN_ELEMS", 0)
    monkeypatch.setattr(solver_mod, "_jacobian_sized", spy)

    m = dm.Model("gbd2709_solve")
    y = m.binary("y", shape=(2,))
    x = m.continuous("x", shape=(2,), lb=0.0, ub=4.0)
    m.subject_to(x[0] + x[1] >= 1.5)
    m.subject_to(x[0] * x[0] <= 4.0 * y[0])
    m.subject_to(x[1] * x[1] <= 4.0 * y[1])
    m.minimize(x[0] + 2 * x[1] + 3 * y[0] + 1 * y[1])
    r = gbd_mod.solve_gbd(m, time_limit=30)
    # y1 on, x1 = 1.5: 2 * 1.5 + 1 = 4 (y0 on instead costs 1.5 + 3 = 4.5). The
    # returned point is 3.9999: with y0 = 0 the row x0^2 <= 0 admits x0 = 1e-4 at a
    # violation of 1e-8, which buys 1e-4 of objective. Identical on main.
    assert r.objective == pytest.approx(4.0, rel=1e-4)
    assert calls and all(calls)
