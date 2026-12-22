"""#2538: an FBBT infeasibility verdict must hold at the solver's 1e-6 tolerance.

The row ``5*y*y - 0.53*y >= rhs + d``, with ``y`` in ``[0.76, 3.83]`` and ``rhs`` the
double value of the body at ``y = 3.83``, is tight at that corner. For ``0 < d <= 1e-6``
the model is infeasible in exact arithmetic but feasible within tolerance:
``verify_point`` accepts ``y = 3.83`` for ``d`` within its exact-residual allowance
(``d = 1e-12``) and a point just past the bound, inside the bounds tolerance, beyond it.

Measured on ``6e641f2`` before the fix: with an unused integer ``z`` in the model (which
sends it to the root-FBBT path), ``d = 1e-9`` was certified ``infeasible`` by root FBBT
(``gap_certified=True``, 0 nodes). The emptiness test on a row allowed ``FEAS_TOL`` but
backward propagation used the exact rhs, and with ``y`` in two opposing terms the cut grew
~72x per sweep (``y`` box after sweeps 1-3: ``[3.745, 3.83]``, ``[3.8276, 3.83]``,
``[3.82994, 3.82999]``, then empty).

The fix (``crates/discopt-core/src/presolve/fbbt.rs::fbbt_sweeps_confirmed``) lets a
refutation stand only when propagation against the rows widened by ``FEAS_TOL`` also
empties the box; the worklist engines (``probe_worklist``, ``fbbt_fp``) do the same. A
miss beyond the tolerance is still refuted.
"""

from __future__ import annotations

import discopt.modeling as dm
import pytest
from discopt._rust import model_to_repr
from discopt.validation.feasibility import verify_point

A, B, U = 5.0, 0.53, 3.83
RHS = A * U * U - B * U  # the row's value at y = U, in doubles
FEAS_TOL = 1e-6


def _model(d: float, *, unused_z: bool = True) -> dm.Model:
    m = dm.Model("r2538")
    y = m.continuous("y", lb=0.76, ub=U)
    if unused_z:
        m.integer("z", lb=0, ub=2)
    m.subject_to(A * y * y - B * y >= RHS + d)
    m.minimize(y)
    return m


@pytest.mark.parametrize("d", [0.0, 1e-12, 1e-11, 1e-9, 1e-7])
def test_root_fbbt_keeps_the_tolerance_feasible_corner(d):
    lb, ub = model_to_repr(_model(d)).fbbt(max_iter=20, tol=1e-9)
    assert lb[0] <= ub[0] + FEAS_TOL, f"FBBT refuted a tolerance-feasible model: {lb}, {ub}"
    assert lb[0] <= U <= ub[0], f"y box [{lb[0]!r}, {ub[0]!r}] excludes y = {U}"


@pytest.mark.parametrize("d", [2e-6, 1e-4])
def test_root_fbbt_still_refutes_a_miss_beyond_tolerance(d):
    lb, ub = model_to_repr(_model(d)).fbbt(max_iter=20, tol=1e-9)
    assert any(lo - hi > FEAS_TOL for lo, hi in zip(lb, ub)), (lb, ub)


@pytest.mark.parametrize(("d", "past_bound"), [(1e-12, 0.0), (1e-9, 1e-10)])
def test_solve_does_not_certify_infeasible(d, past_bound):
    # The witness that the model is not infeasible. At d = 1e-9 it is no longer
    # y = U itself: the row misses there by exactly 1e-9 with y on its bound (no
    # move absorbs it, #1254), which only the cancellation-noise allowance forgave
    # until #2773 re-judged rational rows exactly. y = U + 1e-10, inside the
    # bounds tolerance, satisfies the row.
    m = _model(d)
    assert verify_point(m, [U + past_bound, 0.0], with_objective=True).ok
    r = m.solve(time_limit=20)
    assert r.status != "infeasible", (r.status, r.algorithm_route)
    if r.status == "optimal":
        assert r.objective == pytest.approx(U, abs=1e-5)


def test_solve_certifies_a_miss_beyond_tolerance():
    r = _model(1e-3).solve(time_limit=20)
    assert r.status == "infeasible", (r.status, r.algorithm_route)
