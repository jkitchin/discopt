"""#2709: dense ``(m, n)`` Jacobians on paths that need only a few nonzeros.

The NLP-BB root-cut stage classified linear rows by comparing two dense Jacobians
(7.2 GiB on MINLPLib topopt-*, 14,323 x 33,600 with 256,608 nonzeros) and raised
``MemoryError`` out of ``Model.solve``. Every check here is of one of two kinds:

* the path never calls the dense ``evaluate_jacobian`` when the evaluator's sparse
  form is exact (it is made to raise), and
* the sparse arm gives exactly what the dense arm gives (same rows, same cuts, same
  arrays), obtained by hiding ``sparse_jacobian_is_exact``.

Adjacent sites with the same defect, fixed alongside: the root stage's OA tangents
(a whole dense Jacobian per row), strong branching's LP, the exit gate's row scale,
``screen_jacobian`` on the cut-augmented evaluator, ``separate_oa_cuts_report``,
``oa._within_soc_outer`` and ``heuristics._row_form``.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp

pytestmark = pytest.mark.unit


def _issue_model(n: int = 16):
    """The issue's reproduction: convex, binaries, mostly linear sparse rows."""
    m = dm.Model(f"issue2709_{n}")
    x = [m.continuous(f"x{i}", lb=0, ub=10) for i in range(n)]
    b = [m.binary(f"b{i}") for i in range(n)]
    for f, y in zip(x, b):
        m.subject_to(f <= 8 * y)
        m.subject_to(f * f <= 16)
    m.subject_to(sum(x) >= 3)
    m.minimize(sum(x) + 2.5 * sum(b))
    return m


class _DenseOnly:
    """Forwards everything but the sparse-exactness declaration: the dense arm."""

    def __init__(self, ev):
        self._ev = ev

    def __getattr__(self, name):
        if name in ("sparse_jacobian_is_exact", "evaluate_sparse_jacobian"):
            raise AttributeError(name)
        return getattr(self._ev, name)


@pytest.fixture
def no_dense_jacobian(monkeypatch):
    """Make the tape's dense Jacobian raise; return a counter of attempts."""
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    calls = [0]

    def _refuse(self, x):
        calls[0] += 1
        raise AssertionError("dense evaluate_jacobian called (#2709)")

    monkeypatch.setattr(TapeNLPEvaluator, "evaluate_jacobian", _refuse)
    return calls


def _root(model, ev):
    from discopt.solvers._root_cuts import _RootLP

    n = len(np.concatenate([np.atleast_1d(v.lb).ravel() for v in model._variables]))
    lb = np.concatenate([np.atleast_1d(v.lb).ravel() for v in model._variables]).astype(float)
    ub = np.concatenate([np.atleast_1d(v.ub).ravel() for v in model._variables]).astype(float)
    is_int = np.zeros(n, bool)
    is_int[n // 2 :] = True
    return _RootLP(model, ev, lb, ub, is_int, is_int.copy(), False)


# ── the root-cut stage ───────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(6))
def test_sparse_linear_row_mask_matches_dense_isclose(seed):
    """``_linear_rows_sparse`` is the dense predicate, entry for entry: duplicates,
    explicit zeros, one-sided patterns, infinities, NaN and rtol-borderline pairs."""
    from discopt.solvers._root_cuts import _linear_rows_sparse

    rng = np.random.default_rng(seed)
    m, n = 40, 30
    a = sp.random(m, n, density=0.15, random_state=rng, format="coo")
    b = a.copy()
    b.data = b.data.copy()
    # Perturb some entries far, some just inside / outside isclose's tolerance.
    k = b.data.size
    far = rng.choice(k, size=k // 6, replace=False)
    b.data[far] += 1.0
    edge = rng.choice(k, size=k // 6, replace=False)
    b.data[edge] = a.data[edge] * (1 + rng.choice([0.5e-5, 2e-5], size=edge.size))
    # An entry in one pattern only, a duplicate, an explicit zero, non-finite values.
    a = sp.coo_matrix(
        (
            np.r_[a.data, 0.3, 0.2, 0.0, np.inf, 1.0],
            (np.r_[a.row, 1, 2, 3, 4, 5], np.r_[a.col, 0, 0, 0, 0, 0]),
        ),
        shape=(m, n),
    )
    b = sp.coo_matrix(
        (
            np.r_[b.data, 0.2, 0.0, np.inf, np.nan],
            (np.r_[b.row, 2, 3, 4, 5], np.r_[b.col, 0, 0, 0, 0]),
        ),
        shape=(m, n),
    )
    g0 = rng.normal(size=m)
    g0[7] = np.inf
    ja, jb = a.toarray(), b.toarray()
    finite = np.isfinite(g0) & np.all(np.isfinite(ja), axis=1) & np.all(np.isfinite(jb), axis=1)
    want = finite & np.all(np.isclose(ja, jb, atol=1e-9), axis=1)
    got = _linear_rows_sparse(a.tocsr(), b.tocsr(), g0)
    assert want.any() and (~want).any()  # both outcomes are exercised
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("n", [8, 32])
def test_root_lp_never_builds_a_dense_jacobian(n, no_dense_jacobian):
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = _issue_model(n)
    root = _root(m, cached_tape_evaluator(m))
    assert no_dense_jacobian[0] == 0
    assert root.A_le.shape == (n + 1, 2 * n)  # n coupling rows + the sum row
    assert len(root.nl_rows) == n


@pytest.mark.parametrize("n", [8, 32])
def test_root_lp_sparse_arm_is_the_dense_arm(n):
    """Bound-neutral: the same rows, coefficients and right-hand sides."""
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = _issue_model(n)
    ev = cached_tape_evaluator(m)
    sparse_root = _root(m, ev)
    dense_root = _root(m, _DenseOnly(ev))
    checked = 0
    for name in ("A_le", "b_le", "A_eq", "b_eq", "lb_sep", "ub_sep"):
        np.testing.assert_array_equal(getattr(sparse_root, name), getattr(dense_root, name))
        checked += 1
    assert sparse_root.nl_rows == dense_root.nl_rows
    assert checked == 6


def test_oa_tangent_reads_one_row_not_the_dense_jacobian(no_dense_jacobian):
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = _issue_model(8)
    ev = cached_tape_evaluator(m)
    root = _root(m, ev)
    x = np.full(16, 0.5)
    x[:8] = 9.0  # x_i^2 = 81 > 16: every nonlinear row is violated
    viol = root.nonlinear_violations(x)
    assert viol and all(v > 0 for v in viol.values())
    for i in viol:
        a, rhs = root.oa_tangent(i, x)
        # The tangent of x_j^2 <= 16 at x_j = 9: 18 x_j <= 18*9 - (81 - 16).
        j = int(np.flatnonzero(a)[0])
        assert a[j] == pytest.approx(18.0) and rhs == pytest.approx(18 * 9 - 65.0)
    assert no_dense_jacobian[0] == 0


def test_dense_arm_refuses_before_evaluating_over_budget(monkeypatch):
    """No exact sparse form: the footprint is checked before either dense call."""
    from discopt._tape_nlp_evaluator import cached_tape_evaluator
    from discopt.solvers import _root_cuts as rc

    m = _issue_model(8)
    ev = _DenseOnly(cached_tape_evaluator(m))
    calls = [0]

    def _count(x):
        calls[0] += 1
        raise AssertionError("dense Jacobian evaluated over budget")

    ev.evaluate_jacobian = _count
    monkeypatch.setattr(rc, "ROOT_CUTS_DENSE_MAX_BYTES", 1024)
    with pytest.raises(rc.RootCutsNotApplicable, match="2709"):
        _root(m, ev)
    assert calls[0] == 0


def test_stage_declines_when_its_dense_lp_would_not_fit(monkeypatch, no_dense_jacobian):
    from discopt._tape_nlp_evaluator import cached_tape_evaluator
    from discopt.solvers import _root_cuts as rc

    m = _issue_model(8)
    need = rc._dense_stage_bytes(16, 9, 8)
    monkeypatch.setattr(rc, "ROOT_CUTS_DENSE_MAX_BYTES", need - 1)
    with pytest.raises(rc.RootCutsNotApplicable, match="budget"):
        _root(m, cached_tape_evaluator(m))
    monkeypatch.setattr(rc, "ROOT_CUTS_DENSE_MAX_BYTES", need)
    _root(m, cached_tape_evaluator(m))


@pytest.mark.parametrize("budget", [None, 1024])
def test_issue_reproduction_solves(budget, monkeypatch):
    """The issue's script, ``nlp_bb=True``: returns the optimum whether the stage
    runs (sparse) or is declined for size; a dense comparison never happens."""
    from discopt.solvers import _root_cuts as rc

    if budget is not None:
        monkeypatch.setattr(rc, "ROOT_CUTS_DENSE_MAX_BYTES", budget)
    original = np.isclose
    dense_compares = [0]

    def probe(a, b, *args, **kwargs):
        if np.ndim(a) == 2:
            dense_compares[0] += 1
        return original(a, b, *args, **kwargs)

    monkeypatch.setattr(rc.np, "isclose", probe)
    r = _issue_model(16).solve(threads=1, time_limit=30, nlp_bb=True)
    assert r.status == "optimal"
    # sum(x) >= 3 with x_i <= 8 b_i: one binary on, x = 3, objective 5.5.
    assert r.objective == pytest.approx(5.5, abs=1e-6)
    assert dense_compares[0] == 0


# ── adjacent sites ───────────────────────────────────────────────────────────


def _augmented(n=8):
    from discopt._relax.cutting_planes import CutPool, LinearCut
    from discopt._tape_nlp_evaluator import cached_tape_evaluator
    from discopt.solver import _AugmentedEvaluator

    m = _issue_model(n)
    ev = cached_tape_evaluator(m)
    pool = CutPool()
    coeffs = np.zeros(2 * n)
    coeffs[0] = 1.0
    coeffs[n] = -2.0
    pool.add(LinearCut(coeffs=coeffs, rhs=1.0, sense="<="))
    coeffs2 = np.zeros(2 * n)
    coeffs2[1] = 3.0
    pool.add(LinearCut(coeffs=coeffs2, rhs=0.5, sense=">="))
    return ev, _AugmentedEvaluator(ev, pool)


def test_augmented_evaluator_sparse_jacobian_is_its_dense_one():
    ev, aug = _augmented()
    assert aug.sparse_jacobian_is_exact is True
    x = np.linspace(0.1, 0.9, 16)
    js = aug.evaluate_sparse_jacobian(x)
    assert sp.issparse(js)
    np.testing.assert_array_equal(js.toarray(), aug.evaluate_jacobian(x))
    assert js.shape == (ev.n_constraints + 2, 16)


def test_screen_jacobian_is_sparse_on_the_augmented_evaluator(no_dense_jacobian):
    from discopt.validation.feasibility import screen_jacobian

    _ev, aug = _augmented()
    assert sp.issparse(screen_jacobian(aug, np.full(16, 0.5)))
    assert no_dense_jacobian[0] == 0


def test_jacobian_sized_switches_to_csr_above_the_cap(monkeypatch):
    import discopt.solver as solver_mod
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = _issue_model(8)
    ev = cached_tape_evaluator(m)
    x = np.linspace(0.1, 0.9, 16)
    small = solver_mod._jacobian_sized(ev, x)
    assert isinstance(small, np.ndarray)
    monkeypatch.setattr(solver_mod, "_MAX_DENSE_JACOBIAN_ELEMS", 10)
    big = solver_mod._jacobian_sized(ev, x)
    assert sp.issparse(big)
    np.testing.assert_array_equal(big.toarray(), small)


def test_exit_gate_scale_sparse_equals_dense(monkeypatch):
    """``_nonlinear_point_excess`` returns the same excess on either arm, including
    a point with a non-finite coordinate (dense rows go NaN through ``0 * inf``)."""
    import discopt.solver as solver_mod
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = _issue_model(8)
    ev = cached_tape_evaluator(m)
    rows = ev.n_constraints
    cl, cu = [-1e20] * rows, [0.0] * rows
    x_inf = np.r_[np.full(8, 4.2), np.full(8, 0.5)]
    x_inf[3] = np.inf
    pts = [
        np.r_[np.full(8, 4.2), np.full(8, 0.5)],
        np.r_[np.full(8, 4.0 + 1e-7), np.ones(8)],
        x_inf,
    ]
    checked = 0
    with np.errstate(all="ignore"):
        for x in pts:
            monkeypatch.setattr(solver_mod, "_MAX_DENSE_JACOBIAN_ELEMS", 1_000_000)
            dense = solver_mod._nonlinear_point_excess(ev, x, cl, cu, tol=1e-9)
            monkeypatch.setattr(solver_mod, "_MAX_DENSE_JACOBIAN_ELEMS", 10)
            sparse = solver_mod._nonlinear_point_excess(ev, x, cl, cu, tol=1e-9)
            assert repr(dense) == repr(sparse)
            checked += 1
    assert checked == 3


def test_separate_oa_cuts_report_reads_rows_sparsely(no_dense_jacobian):
    from discopt._relax.cutting_planes import separate_oa_cuts_report
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = _issue_model(8)
    ev = cached_tape_evaluator(m)
    x = np.r_[np.full(8, 9.0), np.full(8, 0.5)]
    rep = separate_oa_cuts_report(ev, x)
    assert len(rep.cuts) >= 8
    assert no_dense_jacobian[0] == 0


def test_separate_oa_cuts_report_sparse_equals_dense():
    from discopt._relax.cutting_planes import separate_oa_cuts_report
    from discopt._tape_nlp_evaluator import cached_tape_evaluator

    m = _issue_model(8)
    ev = cached_tape_evaluator(m)
    x = np.r_[np.full(8, 9.0), np.full(8, 0.5)]
    a = separate_oa_cuts_report(ev, x)
    b = separate_oa_cuts_report(_DenseOnly(ev), x)
    assert a.rows == b.rows and len(a.cuts) == len(b.cuts) > 0
    for ca, cb in zip(a.cuts, b.cuts, strict=True):
        np.testing.assert_array_equal(ca.coeffs, cb.coeffs)
        assert ca.rhs == cb.rhs and ca.sense == cb.sense


def test_jacobian_row_abs_max_matches_dense():
    from discopt._tape_nlp_evaluator import cached_tape_evaluator
    from discopt.solvers.oa import _jacobian_row_abs_max

    m = _issue_model(8)
    ev = cached_tape_evaluator(m)
    x = np.linspace(-0.5, 3.0, 16)
    np.testing.assert_array_equal(
        _jacobian_row_abs_max(ev, x), _jacobian_row_abs_max(_DenseOnly(ev), x)
    )


def test_row_form_uses_the_sparse_jacobian(monkeypatch):
    from discopt import heuristics
    from discopt._tape_nlp_evaluator import TapeNLPEvaluator

    def milp():
        m = dm.Model("milp2709")
        x = m.integer("x", lb=0, ub=5, shape=(6,))
        m.subject_to(x[0] + 2 * x[1] - x[5] <= 4)
        m.subject_to(3 * x[2] + x[3] >= 2)
        m.subject_to(x[4] - x[0] == 1)
        m.minimize(dm.sum(x))
        return m

    with monkeypatch.context() as mp:  # the dense arm, for the reference
        mp.setattr(TapeNLPEvaluator, "sparse_jacobian_is_exact", False)
        want, _ = heuristics._row_form(milp())
    calls = [0]

    def _refuse(self, x):
        calls[0] += 1
        raise AssertionError("dense evaluate_jacobian called (#2709)")

    monkeypatch.setattr(TapeNLPEvaluator, "evaluate_jacobian", _refuse)
    got, _ = heuristics._row_form(milp())
    assert calls[0] == 0
    assert want is not None and got is not None
    for a, b in zip(want, got, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_convex_node_lp_honours_the_deadline(monkeypatch):
    """The per-node certificate LP is bounded by the solve deadline: with the deadline
    passed it is not solved, and otherwise it gets the time that is left. Unbounded,
    one node LP on topopt-cantilever_60x40_50 ran minutes past a 600 s limit once the
    root-cut stage stopped raising."""
    import time

    from discopt.solvers import convex_node_bound as cnb
    from discopt.solvers import lp_simplex

    if not lp_simplex.SIMPLEX_AVAILABLE:
        pytest.skip("Rust simplex binding unavailable")
    J = sp.csr_matrix(np.array([[1.0, 1.0]]))
    args = (J, np.zeros(2), np.ones(2), np.array([1.0]), np.array([2.0]), np.array([1.0, 2.0]))
    seen = []
    real = lp_simplex.solve_lp

    def spy(*a, **k):
        seen.append(k.get("time_limit"))
        return real(*a, **k)

    monkeypatch.setattr(lp_simplex, "solve_lp", spy)
    y, why = cnb._simplex_dual(*args, deadline=time.perf_counter() - 1.0)
    assert y is None and "deadline" in why and seen == []
    y, val = cnb._simplex_dual(*args, deadline=time.perf_counter() + 30.0)
    assert y is not None and val == pytest.approx(1.0)
    assert len(seen) == 1 and 0.0 < seen[0] <= 30.0
    y, _val = cnb._simplex_dual(*args)
    assert y is not None and seen[-1] is None
