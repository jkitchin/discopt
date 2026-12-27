"""Models with dense matrices: what is read off the matrices is what the expansion says.

``x @ Q @ x`` in 1,000 variables is a million products. Each reading here replaced one that
wrote them out, or took them one by one, in a step that no time limit interrupts
(``docs/dev/performance-plan.md`` section 278).
"""

from __future__ import annotations

import itertools
import logging
import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import _dense_quadratic
from discopt._tape_nlp_evaluator import TapeNLPEvaluator


def _model(n=150, *, goal="convex", rows=2, seed=0, sense="minimize"):
    r = np.random.default_rng(seed)
    m = dm.Model("dense")
    x = m.continuous("x", shape=n, lb=-1, ub=1)

    def matrix():
        a = np.round(r.normal(size=(n, n)), 2)
        return a.T @ a / n if goal == "convex" else a  # not symmetric

    getattr(m, sense)(x @ matrix() @ x + np.round(r.normal(size=n), 2) @ x + 3.0)
    for k in range(rows):
        body = x @ matrix() @ x + np.round(r.normal(size=n), 2) @ x
        m.subject_to(body <= 4.0) if k % 2 else m.subject_to(body >= -4.0)
        m.subject_to(np.round(r.normal(size=(2, n)), 2) @ x <= 1.0)
    return m


# ---------------------------------------------------------------- the Hessian


def _hessians(m, monkeypatch, make=TapeNLPEvaluator):
    """The values with and without the reading, and whether there was one."""
    r = np.random.default_rng(1)
    n = sum(v.size for v in m._variables)
    ev = make(m)
    x, y = r.uniform(-1, 1, n), r.normal(size=ev.n_constraints)
    new = ev.evaluate_hessian_values(x, 1.7, y)
    read = ev._quadratic is not None
    with monkeypatch.context() as patch:
        patch.setattr(_dense_quadratic, "worth_reading", lambda n, entries: False)
        old = make(m).evaluate_hessian_values(x, 1.7, y)
    return np.asarray(new), np.asarray(old), read


@pytest.mark.parametrize("sense", ["minimize", "maximize"])
@pytest.mark.parametrize("goal", ["convex", "indefinite"])
def test_the_hessian_is_that_of_the_tape(monkeypatch, goal, sense):
    new, old, read = _hessians(_model(goal=goal, sense=sense), monkeypatch)
    assert read
    assert np.allclose(new, old, rtol=0.0, atol=1e-12 * np.abs(old).max())
    assert np.abs(old).max() > 0.1


def test_the_hessian_is_that_of_jax(monkeypatch):
    pytest.importorskip("jax")
    from discopt._relax.nlp_evaluator import NLPEvaluator

    new, old, read = _hessians(_model(), monkeypatch, make=NLPEvaluator)
    assert read
    assert np.allclose(new, old, rtol=0.0, atol=1e-12 * np.abs(old).max())


def _cubic(m, x):
    m.minimize(dm.sum(x) ** 3)


def _vector_row(m, x):
    m.minimize(dm.sum(x) ** 2)
    m.subject_to(x[:2] * x[2:4] <= 1.0)


@pytest.mark.parametrize("build", [_cubic, _vector_row])
def test_another_model_keeps_the_hessian_of_the_tape(monkeypatch, build):
    m = dm.Model("m")
    build(m, m.continuous("x", shape=150, lb=-1, ub=1))
    new, old, read = _hessians(m, monkeypatch)
    assert not read and np.array_equal(new, old)


def test_a_small_or_a_sparse_model_is_not_read(monkeypatch):
    asked = []
    monkeypatch.setattr(_dense_quadratic, "read", lambda ev: asked.append(1))
    m = dm.Model("sparse")
    x = m.continuous("x", shape=3000, lb=-1, ub=1)
    m.minimize(dm.sum(x[1:] * x[:-1]) + dm.sum(x**2))
    for m in (m, _model(n=30)):
        ev = TapeNLPEvaluator(m)
        ev.evaluate_hessian_values(np.zeros(ev.n_variables), 1.0, np.zeros(ev.n_constraints))
    assert not asked
    assert not _dense_quadratic.worth_reading(139, 139 * 140 // 2)
    assert _dense_quadratic.worth_reading(141, 141 * 142 // 2)


def test_a_new_parameter_value_is_a_new_hessian():
    m = dm.Model("m")
    x = m.continuous("x", shape=150, lb=-1, ub=1)
    p = m.parameter("p", value=2.0)
    m.minimize(p * dm.sum(x) ** 2)
    ev = TapeNLPEvaluator(m)
    first = ev.evaluate_hessian_values(np.zeros(150), 1.0, np.zeros(0))
    p.value = 5.0
    again = ev.evaluate_hessian_values(np.zeros(150), 1.0, np.zeros(0))
    assert np.allclose(first, 4.0) and np.allclose(again, 10.0)


def test_coefficients_that_are_not_those_of_the_gradient_are_refused(monkeypatch, caplog):
    from discopt._relax import problem_classifier as pc

    real = pc._objective_quadratic_form

    def wrong(model, arena):
        i, j, d, *rest = real(model, arena)
        d = np.array(d)
        d[len(d) // 2] += 0.01
        return (i, j, d, *rest)

    monkeypatch.setattr(pc, "_objective_quadratic_form", wrong)
    with caplog.at_level(logging.WARNING, logger="discopt._dense_quadratic"):
        new, old, read = _hessians(_model(), monkeypatch)
    assert not read and np.array_equal(new, old)
    assert sum("disagree" in rec.message for rec in caplog.records) == 1


# ---------------------------------------------------------------- the terms and the pattern


@pytest.mark.parametrize("inner", ["left", "right"])
@pytest.mark.parametrize("same", [True, False])
def test_the_terms_of_a_matrix_product_are_those_of_its_expansion(monkeypatch, inner, same):
    from discopt._relax import term_classifier as tc

    r = np.random.default_rng(3)
    m = dm.Model("m")
    before = m.continuous("before", shape=2)
    x = m.continuous("x", shape=4)
    y = x if same else m.continuous("y", shape=3)
    q = r.normal(size=(4, y.size)) * (r.random((4, y.size)) < 0.7)  # some entries are zero
    form = (x @ q) @ y if inner == "left" else x @ (q @ y)
    m.minimize(form + before[0] * x[1] + before[1] ** 2)
    m.subject_to(dm.exp(before[0]) * (x @ np.ones((4, y.size)) @ y) <= 9.0)

    asked, real = [], tc._matrix_product_columns
    monkeypatch.setattr(
        tc, "_matrix_product_columns", lambda *a: asked.append(real(*a)) or asked[-1]
    )
    new = tc._classify_nonlinear_terms_python(m)
    assert any(columns is not None for columns in asked)
    monkeypatch.setattr(tc, "_matrix_product_columns", lambda *a: None)
    old = tc._classify_nonlinear_terms_python(m)
    for name in ("bilinear", "trilinear", "multilinear", "monomial", "partition_candidates"):
        assert getattr(new, name) == getattr(old, name)  # the order too
    assert len(new.general_nl) == len(old.general_nl)
    assert len(new.bilinear) == (7 if same else 13)


def test_only_a_plain_quadratic_form_has_such_factors():
    from discopt._relax.term_classifier import _matrix_product_columns

    m = dm.Model("m")
    x = m.continuous("x", shape=3)
    q = np.ones((3, 3))
    assert _matrix_product_columns(x @ q @ x, m) is not None
    for other in (x @ x, (2 * x) @ q @ x, x @ (np.nan * q) @ x, q[0] @ x):
        assert _matrix_product_columns(other, m) is None


def test_pairs_of_columns_are_those_of_a_set(monkeypatch):
    from discopt._relax import sparsity

    monkeypatch.setattr(sparsity, "_MAX_PENDING_PAIRS", 20)
    r = np.random.default_rng(0)
    for _ in range(50):
        n = int(r.integers(1, 12))
        pairs, expected = sparsity._Pairs(n), set()
        for _ in range(int(r.integers(0, 8))):
            left, right = (
                {int(v) for v in r.integers(0, n, int(r.integers(1, 5)))} for _ in range(2)
            )
            pairs.add_block(left, right)
            expected |= {(min(p), max(p)) for p in itertools.product(left, right)}
        i, j = pairs.arrays()
        assert list(zip(i.tolist(), j.tolist())) == sorted(expected)


def test_the_quadratic_form_of_the_objective_is_read_once():
    from discopt._relax import problem_classifier as pc
    from discopt._repr_cache import readonly_model_repr

    m = _model(rows=0)
    reads = []

    class Arena:
        def objective_quadratic_form(self):
            reads.append(1)
            return readonly_model_repr(m).objective_quadratic_form()

    first = pc._objective_quadratic_form(m, Arena())
    assert pc._objective_quadratic_form(m, Arena()) is first and len(reads) == 1
    m.subject_to(dm.sum(m._variables[0]) <= 1)
    pc._objective_quadratic_form(m, Arena())
    assert len(reads) == 2


# ---------------------------------------------------------------- the convexity of a form


def test_a_matrix_keeps_the_proof_of_its_convexity(monkeypatch):
    """Each of 6 classifications of a solve took the eigenvalues of it again."""
    from discopt._relax.convexity import Curvature, classify_expr, eigenvalue

    proofs, real = [], eigenvalue.psd_proved
    monkeypatch.setattr(eigenvalue, "psd_proved", lambda q: proofs.append(1) or real(q))
    m = dm.Model("m")
    x = m.continuous("x", shape=4)
    q = np.eye(4) + 0.1
    for sign, curvature, once in ((1.0, Curvature.CONVEX, 1), (-1.0, Curvature.CONCAVE, 2)):
        form = x @ (sign * q) @ x
        proofs.clear()
        assert classify_expr(form, m) == classify_expr(form, m) == curvature
        assert len(proofs) == once
    # The end of the solve may cut a proof short, so its absence is not an answer to keep.
    form = x @ np.diag([1.0, -1.0, 1.0, 1.0]) @ x
    proofs.clear()
    assert classify_expr(form, m) == classify_expr(form, m) == Curvature.UNKNOWN
    assert len(proofs) == 4


def test_an_exact_proof_ends_with_the_solve():
    """160,000 updates of a dense matrix of 200 rows take 5 s."""
    from discopt._relax.convexity.eigenvalue import exact_psd
    from discopt._relax.deadline import deadline_scope

    q = np.ones((30, 30)) + np.eye(30)
    assert exact_psd(q, budget=10**6) is True
    with deadline_scope(0.0):
        assert exact_psd(q, budget=10**6) is None
        assert exact_psd(q) is True  # without a budget it is asked to finish
        assert exact_psd(-q, budget=10**6) is False


def test_equal_arrays_have_equal_hashes():
    from discopt._relax.convexity.patterns import _expr_struct_eq
    from discopt._relax.convexity.rules import _struct_hash
    from discopt.modeling.core import Constant

    a, b = Constant(np.array([0.0, 1.0])), Constant(np.array([-0.0, 1.0]))
    assert _expr_struct_eq(a, b) and _struct_hash(a, {}) == _struct_hash(b, {})
    assert _struct_hash(a, {}) != _struct_hash(Constant(np.array([1e-13, 1.0])), {})


# ---------------------------------------------------------------- the ends of the walks


def test_writing_a_matrix_product_out_ends_at_the_deadline(monkeypatch):
    """3 s for 1,000 rows, between two looks at the clock."""
    from discopt._relax import binary_multilinear_reform as reform
    from discopt._relax import canonical_expr, scalarize
    from discopt._relax.presolve_deadline import WalkDeadline, WalkDeadlineReached

    m = dm.Model("m")
    x = m.continuous("x", shape=300, lb=0, ub=1)
    form = x @ np.ones((300, 300)) @ x
    m.minimize(form)
    built, real = [], scalarize._elem_matmul
    monkeypatch.setattr(scalarize, "_elem_matmul", lambda *a: built.append(1) or real(*a))
    past = time.perf_counter() - 1.0
    with pytest.raises(canonical_expr.RelaxationBuildAborted):
        canonical_expr.canonicalize(m, abort_deadline=past)
    with pytest.raises(WalkDeadlineReached):
        reform._witness_scan(form, WalkDeadline(past))
    assert not built
    assert scalarize.scalar_matmul_contraction(form) is not None and len(built) == 300


def test_a_relaxer_that_the_deadline_stops_is_no_failure(caplog):
    from discopt._relax import _fallback
    from discopt._relax.mccormick_lp import MccormickLPRelaxer
    from discopt._relax.obbt import obbt_tighten_root
    from discopt._relax.presolve_deadline import WalkDeadlineReached
    from discopt._relax.root_reduce import _root_lp_bound

    past = time.perf_counter() - 1.0
    m = _model(n=20, goal="indefinite", rows=0)
    with pytest.raises(WalkDeadlineReached):
        MccormickLPRelaxer(m, build_incremental=False, terms_deadline=past)
    lb, ub = -np.ones(20), np.ones(20)
    with caplog.at_level(logging.DEBUG, logger="discopt.solver"):
        assert _root_lp_bound(m, lb, ub, past) is None
        out = obbt_tighten_root(m, lb, ub, deadline=past)
    assert np.array_equal(out.lb, lb) and np.array_equal(out.ub, ub)
    told = [rec for rec in caplog.records if "McCormick LP relaxer setup" in rec.message]
    assert told and all(rec.levelno == logging.INFO for rec in told)
    assert not any("relaxer setup" in site for site in _fallback.FALLBACK_WARNINGS.seen)
    assert _root_lp_bound(m, lb, ub, time.perf_counter() + 60.0) is not None


def test_a_model_without_integers_has_none_to_branch_on_first(monkeypatch):
    from discopt import solver
    from discopt._relax import term_classifier

    m = _model(n=20, rows=0)
    monkeypatch.setattr(term_classifier, "classify_nonlinear_terms", None)
    assert solver._branch_priority_integer_vars(m) == frozenset()


def test_the_early_look_at_convexity_has_a_limit():
    from discopt import solver

    m = dm.Model("m")
    x = [m.continuous(f"x{i}", lb=-1, ub=1) for i in range(60)]
    m.minimize(dm.sum([a * b for a, b in itertools.combinations(x, 2)]))
    assert solver._plainly_nonconvex(m, 60.0) is True
    assert solver._plainly_nonconvex(m, 0.0) is False  # not decided


# ---------------------------------------------------------------- the MIP-NLP methods


def _switched(n=40):
    m = dm.Model("switched")
    x, b = m.continuous("x", shape=n, lb=0, ub=1), m.binary("b")
    m.minimize(x @ (np.eye(n) + 0.01) @ x - b)
    m.subject_to(dm.sum(x) >= 1.0 + b)
    return m


@pytest.mark.parametrize("method", ["oa", "goa", "fp", "ecp", "lp_nlp_bb"])
def test_a_method_gets_the_time_its_set_up_leaves(monkeypatch, method):
    """It started with the whole ``time_limit``, whatever the reading of the model took."""
    from discopt.solvers import mip_nlp, oa

    given = []

    class Clock:
        now = 0.0

        def perf_counter(self):
            Clock.now += 1.0  # every look at the clock costs a second
            return Clock.now

    def solve(*args, **kwargs):
        given.append(kwargs["time_limit"])
        raise KeyboardInterrupt

    for name in ("solve_oa", "solve_goa", "solve_feasibility_pump", "solve_lp_nlp_bb"):
        for module in (oa, mip_nlp):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, solve)
    monkeypatch.setattr(mip_nlp, "time", Clock())
    with pytest.raises(KeyboardInterrupt):
        mip_nlp.solve_mip_nlp(_switched(), time_limit=100.0, method=method)
    assert len(given) == 1 and 0.0 < given[0] < 100.0


def test_a_set_up_past_the_limit_ends_the_method():
    from discopt.solvers import oa
    from discopt.solvers.oa import SolveResult

    late = time.perf_counter() - 10.0
    out = oa._set_up(_switched(120), late, 1.0)
    assert isinstance(out, SolveResult) and out.status == "time_limit" and out.x is None
    assert 9.0 < out.wall_time < 40.0
    # Too small for the set-up to matter: the method may find its point.
    assert not isinstance(oa._set_up(_switched(10), late, 1.0), SolveResult)
    assert not isinstance(oa._set_up(_switched(120), time.perf_counter(), 60.0), SolveResult)
