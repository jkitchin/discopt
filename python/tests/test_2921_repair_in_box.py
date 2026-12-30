"""#2921: a point published inside its box has rows as clean as the solver's own point.

An interior-point solve relaxes each bound by about 1e-8, so its point can sit that far
outside the box with every row met. The report then moves it inside. On a row with large
coefficients that move is a violation of 1e-4, which ``verify_point`` accepts because it
allows 1e-6 of the row's largest term: MINLPLib ``popdynm25`` was published with 700 rows
up to 9.2e-5 off. The repair now restores the rows inside the box.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import discopt.validation.feasibility as F
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import solver as _solver
from discopt._tape_nlp_evaluator import make_evaluator
from discopt.modeling import core

BIG = 1e4
OUT = 1e-8


def _steep(weight=1.0):
    """``y = BIG x`` with ``x <= 1`` and the objective ``weight * y + z^2``."""
    m = dm.Model("steep")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.continuous("y", lb=-1e6, ub=1e6)
    z = m.continuous("z", lb=0.5, ub=2.0)
    m.minimize(weight * y + z**2)
    m.subject_to(BIG * x - y == 0.0)
    m.subject_to(z * x <= 2.0)
    return m


#: Outside ``x <= 1`` by :data:`OUT`, on the row to rounding.
_POINT = np.array([1.0 + OUT, BIG * (1.0 + OUT), 0.5])


def test_the_clipped_point_passes_the_check_with_a_large_violation():
    """What let these points through: the allowance grows with the row's terms."""
    m = _steep()
    clipped = np.clip(_POINT, [0.0, -1e6, 0.5], [1.0, 1e6, 2.0])
    off = abs(BIG * clipped[0] - clipped[1])
    assert off == pytest.approx(BIG * OUT, rel=1e-3) and off > 50 * F.ABS_TOL
    assert F.verify_point(m, clipped).ok


def test_the_rows_are_restored_inside_the_box():
    m = _steep(weight=0.0)
    rep = F.repair_point(m, _POINT, evaluator=make_evaluator(m))
    assert rep.x is not None, rep.reason
    assert rep.x[0] <= 1.0 and 0.5 <= rep.x[2] <= 2.0
    assert abs(BIG * rep.x[0] - rep.x[1]) <= 1e-11
    assert rep.excess_before == pytest.approx(BIG * OUT, rel=1e-3)


@pytest.mark.parametrize("weight, moved", [(1.0, False), (-1.0, True), (1e-3, True)])
def test_not_at_the_price_of_the_objective(weight, moved):
    """Row ``BIG x + t = BIG``: outside the box ``t`` is 1e-4 lower than any point in it
    allows. Giving that back costs the objective ``weight * 1e-4``, and past 1e-6 the
    solver's own point stays."""
    m = dm.Model("price")
    x = m.continuous("x", lb=0.0, ub=1.0)
    t = m.continuous("t", lb=-10.0, ub=10.0)
    m.minimize(weight * t)
    m.subject_to(BIG * x + t == BIG)
    outside = np.array([1.0 + OUT, -BIG * OUT])
    rep = F.repair_point(m, outside, evaluator=make_evaluator(m))
    assert (rep.x is not None) is moved, rep.reason
    if moved:
        assert rep.x[0] <= 1.0 and abs(BIG * rep.x[0] + rep.x[1] - BIG) <= 1e-11


@pytest.mark.parametrize("shape", [(30, 50, 20), (50, 30, 25), (40, 40, 40), (60, 120, 35)])
def test_the_direct_step_is_the_minimum_norm_one(shape):
    m, n, rank = shape
    rng = np.random.default_rng(2921)
    left = sp.random(m, rank, density=0.3, random_state=rng, format="csr")
    right = sp.random(rank, n, density=0.3, random_state=rng, format="csr")
    scale = sp.diags(10.0 ** rng.integers(-3, 4, size=m))
    a = (scale @ left @ right).tocsr()
    b = a @ rng.standard_normal(n)
    step = F._min_norm_direct(a, b)
    assert step is not None
    want = np.linalg.pinv((left @ right).toarray(), rcond=1e-10) @ (
        sp.diags(1 / scale.diagonal()) @ b
    )
    assert np.max(np.abs(step - want)) <= 1e-6 * (1.0 + np.max(np.abs(want)))


def test_the_direct_step_declines_what_it_cannot_solve(monkeypatch):
    a = sp.csr_matrix(np.array([[1.0, 1.0], [2.0, 2.0]]))
    assert F._min_norm_direct(a, np.array([1.0, 2.0])) == pytest.approx([0.5, 0.5])
    # Inconsistent: no solution, and LSQR's least-squares step is used instead.
    assert F._min_norm_direct(a, np.array([1.0, 0.0])) is None
    step = F._min_norm_lstsq_sparse(a, np.array([1.0, 0.0]))
    assert step == pytest.approx(np.linalg.pinv(a.toarray()) @ [1.0, 0.0])
    # Too large to start, since one factorization cannot be stopped.
    monkeypatch.setattr(F, "REPAIR_DIRECT_NONZEROS", 3)
    assert F._min_norm_direct(a, np.array([1.0, 2.0])) is None


def _slow_for_lsqr(n=400):
    """A chain of differences: LSQR needs about ``n`` iterations, a factorization none."""
    a = sp.diags([1.0, -1.0], [0, 1], shape=(n, n + 1)).tocsr()
    return a, a @ np.sin(np.arange(n + 1.0))


@pytest.mark.parametrize("why", ["solved", "no memory", "singular"])
def test_a_system_lsqr_is_slow_on_is_factored(why, monkeypatch):
    a, b = _slow_for_lsqr()
    asked = []
    real = F._min_norm_direct
    monkeypatch.setattr(F, "_min_norm_direct", lambda *x: asked.append(real(*x)) or asked[-1])
    if why != "solved":
        error = MemoryError() if why == "no memory" else RuntimeError("Factor is exactly singular")

        def refuse(*args, **kwargs):
            raise error

        monkeypatch.setattr("scipy.sparse.linalg.splu", refuse)
        assert F._min_norm_lstsq_sparse(a, b, finish=False) is None
    step = F._min_norm_lstsq_sparse(a, b)
    assert len(asked) >= 1 and (asked[-1] is None) is (why != "solved")
    assert np.max(np.abs(step - np.linalg.pinv(a.toarray()) @ b)) <= 1e-9


def test_the_columns_go_first_only_where_that_is_clearly_less(monkeypatch):
    """At a tie that order took 117 s on MINLPLib parabol_p, and SuperLU's own 0.12 s."""
    from scipy.sparse import linalg

    orders = []
    real = linalg.splu
    monkeypatch.setattr(
        linalg, "splu", lambda K, **how: orders.append(how.get("permc_spec")) or real(K, **how)
    )
    rng = np.random.default_rng(2921)
    chain, _ = _slow_for_lsqr()
    long_rows = sp.random(30, 900, density=0.1, random_state=rng, format="csr")
    long_columns = sp.vstack([sp.identity(300), sp.identity(300), sp.csr_matrix((1, 300))]).tolil()
    long_columns[:, 0] = 1.0
    for a in (chain, long_rows, long_columns.tocsr()):
        b = a @ rng.standard_normal(a.shape[1])
        step = F._min_norm_direct(a, b)
        assert np.max(np.abs(a @ step - b)) <= 1e-6 * np.max(np.abs(b))
    assert orders == [None, "MMD_AT_PLUS_A", None]


def test_a_few_long_rows_are_not_factored(monkeypatch):
    """The factors of 40 rows over 10,000 columns took 3.9 s and 260 MB; LSQR 14 iterations."""
    rng = np.random.default_rng(2921)
    a = sp.random(40, 10_000, density=0.075, random_state=rng, format="csr")
    b = a @ rng.standard_normal(10_000)
    direct = F._min_norm_direct
    monkeypatch.setattr(F, "_min_norm_direct", lambda *x: pytest.fail("factored"))
    step = F._min_norm_lstsq_sparse(a, b)
    assert np.max(np.abs(a @ step - b)) <= 1e-9 * np.max(np.abs(b))
    # The order the factorization takes on long rows keeps it cheap too.
    t0 = time.perf_counter()
    assert direct(a, b) == pytest.approx(step, abs=1e-9)
    assert time.perf_counter() - t0 < 2.0


def test_a_system_past_the_iterative_limit_is_still_repaired(monkeypatch):
    """It was declined as too large; ``popdynm100`` has 32 times the limit."""
    m = _steep(weight=0.0)
    monkeypatch.setattr(F, "REPAIR_DENSE_SVD_CELLS", 0)
    monkeypatch.setattr(F, "REPAIR_MAX_CELLS", 0)
    finishes = []
    real = F._min_norm_lstsq_sparse

    def spy(*args, finish=True):
        finishes.append(finish)
        return real(*args, finish=finish)

    monkeypatch.setattr(F, "_min_norm_lstsq_sparse", spy)
    rep = F.repair_point(m, _POINT, evaluator=make_evaluator(m))
    assert rep.x is not None and abs(BIG * rep.x[0] - rep.x[1]) <= 1e-11
    assert finishes and not any(finishes), "LSQR may run to its limit on a large system"


@pytest.mark.parametrize("why", ["unsolved", "too many nonzeros"])
def test_a_large_system_nothing_cheap_solves_is_declined(why, monkeypatch):
    m = _steep(weight=0.0)
    monkeypatch.setattr(F, "REPAIR_DENSE_SVD_CELLS", 0)
    monkeypatch.setattr(F, "REPAIR_MAX_CELLS", 0)
    if why == "unsolved":
        monkeypatch.setattr(F, "_min_norm_lstsq_sparse", lambda *a, finish: None)
    else:
        monkeypatch.setattr(F, "REPAIR_DIRECT_NONZEROS", 0)
        monkeypatch.setattr(F, "_min_norm_lstsq_sparse", lambda *a, **k: pytest.fail("started"))
    rep = F.repair_point(m, np.array([1.0, BIG + 1e-4, 0.5]), evaluator=make_evaluator(m))
    assert rep.x is None and "too large" in rep.reason


@pytest.mark.usefixtures("python_routes")
def test_a_search_that_overran_does_not_cancel_the_repair(monkeypatch):
    """The solve keeps time back for the repair, and it gets it after an overrun too."""
    limit = 3.0
    left = []
    repair, search = F.repair_point, _solver.solve_model
    t0 = time.perf_counter()

    def late(*args, **kwargs):
        result = search(*args, **kwargs)
        time.sleep(max(0.0, t0 + limit + 0.05 - time.perf_counter()))
        return result

    def spy(*args, deadline=None, **kwargs):
        left.append(deadline - time.perf_counter())
        return repair(*args, deadline=deadline, **kwargs)

    monkeypatch.setattr(core, "_REPAIR_RESERVE_S", 1.0)  # so the cap decides
    monkeypatch.setattr(_solver, "solve_model", late)
    monkeypatch.setattr(F, "repair_point", spy)
    m = dm.Model("late")
    x = m.continuous("x", lb=0.0, ub=4.0, shape=(2,))
    m.subject_to(x[0] * x[1] * dm.exp(x[0]) >= 1.0)
    m.minimize(x[0] + x[1])
    t0 = time.perf_counter()
    r = m.solve(time_limit=limit)
    assert time.perf_counter() - t0 > limit, "the search was not late"
    assert r.x is not None
    # The last call is the published point's; the ones before belong to the early pass.
    assert left and 0.0 < left[-1] <= 0.05 * limit
