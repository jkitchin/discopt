"""The big-M hull pass proves the same rows without HiGHS.

``_relax/bigm_hull._LP`` solves the option LPs whose optimal basis
:func:`_basis_multipliers` re-solves in exact arithmetic. It used to be HiGHS or,
without ``highspy``, ``scipy.optimize.linprog`` per call, which reports no basis; and
``DISCOPT_LP_ENGINE=rust`` still ran HiGHS here. Measured on ``rsyn0805m``: 49 proven
rows with HiGHS, 28 with the ``linprog`` fallback (2.64 s against 0.46 s). On
``rsyn0810m02m`` (MINLPLib) the convex-MINLP route then needed 2,356 nodes instead
of 140. The pass now runs the in-house simplex (``_RustLP``) whenever the engine
switch does not name HiGHS.

These tests pin: the engine follows the switch (no HiGHS model is built when it
names Rust or when ``highspy`` is absent), the Rust path proves the same 49 rows on
``rsyn0805m``, and ``_RustLP`` returns the optimum, a basis whose exact multipliers
prove it, and the right status on infeasible and unbounded LPs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from discopt._relax import bigm_hull as BH

RSYN = Path(__file__).parent / "data" / "issue_2588" / "rsyn0805m.nl"
HIGHS_POOL = 49  # proven rows with HiGHS (test_2588_bigm_hull)


def _no_highs(monkeypatch, how: str) -> None:
    if how == "engine_switch":
        monkeypatch.setenv("DISCOPT_LP_ENGINE", "rust")
    else:  # an install without highspy, as the no-HiGHS CI lane runs
        monkeypatch.setitem(sys.modules, "highspy", None)
        monkeypatch.delenv("DISCOPT_LP_ENGINE", raising=False)


@pytest.mark.parametrize("how", ["engine_switch", "highspy_absent"])
def test_option_lp_runs_on_the_rust_engine(monkeypatch, how):
    _no_highs(monkeypatch, how)
    lp = BH._LP(np.array([[1.0, 1.0]]), np.array([1.0]), None, None, [(0.0, None)] * 2)
    assert lp.h is None, "a HiGHS model was built although the engine is Rust"
    assert lp.rust is not None


@pytest.mark.parametrize("how", ["engine_switch", "highspy_absent"])
def test_rust_path_proves_the_highs_pool_on_rsyn0805m(monkeypatch, how):
    from discopt.modeling.core import from_nl

    _no_highs(monkeypatch, how)
    solves = [0]
    real = BH._RustLP.solve

    def counted(self, c):
        solves[0] += 1
        return real(self, c)

    monkeypatch.setattr(BH._RustLP, "solve", counted)
    pool, rep = BH.compute_hull_cuts(from_nl(str(RSYN)))
    assert solves[0] > 0, "the Rust LP path never ran"
    assert len(pool) == HIGHS_POOL  # linprog fallback: 28
    assert not rep.abandoned


def test_rust_lp_optimum_basis_and_exact_proof():
    # max x0 + 2 x1  s.t.  x0 + x1 <= 4,  x0 - x1 <= 2,  x1 <= 3,  x >= 0, x0 free above
    A = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 1.0]])
    b = np.array([4.0, 2.0, 3.0])
    bounds = [(0.0, None), (0.0, None)]
    alpha = np.array([1.0, 2.0])
    lp = BH._LP(A, b, None, None, bounds)
    lp.rust = BH._RustLP(A, b, None, None, bounds)
    lp.h = None
    st, fun, x, y = lp.solve_with_duals(-alpha)
    assert st == 0 and fun == pytest.approx(-7.0)
    np.testing.assert_allclose(x, [1.0, 3.0], atol=1e-9)
    assert y is not None and lp.last_basis is not None
    lam = BH._basis_multipliers(alpha, A, lp.last_basis)
    assert lam is not None and all(v >= 0 for v in lam.values())
    bound, unpaid = BH._exact_bound(alpha, A, b, bounds, lam)
    assert not unpaid and bound == 7  # exact, not approximately 7
    # A second objective reuses the stored basis and still answers correctly.
    st2, fun2, x2, _ = lp.solve_with_duals(np.array([-1.0, 0.0]))
    assert st2 == 0 and fun2 == pytest.approx(-3.0)
    np.testing.assert_allclose(x2, [3.0, 1.0], atol=1e-9)


def test_rust_lp_reports_infeasible_and_unbounded():
    inf = BH._RustLP(np.array([[1.0], [-1.0]]), np.array([1.0, -2.0]), None, None, [(None, None)])
    assert inf.solve(np.array([1.0]))[0] == 2  # x <= 1 and x >= 2
    unb = BH._RustLP(np.array([[1.0]]), np.array([1.0]), None, None, [(None, None)])
    assert unb.solve(np.array([1.0]))[0] == 3  # min x with only x <= 1
