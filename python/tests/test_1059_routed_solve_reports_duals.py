"""#1059: the auto-route must not silently drop the duals the caller used to get.

The MIP-NLP family returns a point and a bound and no multipliers -- its master
is a MILP and its subproblems are solved on an integer-fixed model it does not
keep. Every other exit in ``solver.py`` reports duals, so when the route
graduated to default-ON the same ``.solve()`` that used to return
``constraint_duals`` started returning ``None``. Measured on both a convex MIQP
(``ProblemClass.MIQP`` -> QP path) and a convex ``exp()`` MINLP (-> NLP-BB), so
it was not confined to one class.

That is a silent capability loss, which is the defect class CLAUDE.md §3
forbids, and it is the reason ``_recover_nlp_duals_at_incumbent`` exists: pin the
integer columns at the incumbent and re-solve the resulting convex NLP for its
multipliers, exactly as ``_solve_nlp_bb`` already does at its own exit.

The auto-route was deleted on 2026-12-27 (the Rust solver answers these models); the
test now pins the known row dual of the default solve, and the recovery's own guards.
"""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest


def _miqp_with_a_known_dual():
    """min (x-0.5)^2 + (y-2)^2 s.t. x + y >= 5.

    With ``y`` at its incumbent 3 the relaxation is min (x-0.5)^2 s.t. x >= 2,
    whose multiplier on the row is 3. Same fixture as
    ``test_solver_duals.test_miqp_returns_relaxation_duals_at_incumbent``; the
    y-centre is offset so the optimum is unique and the dual is therefore not
    tie-dependent.
    """
    m = dm.Model("miqp_duals")
    m.continuous("x", lb=0.0, ub=10.0)
    m.integer("y", lb=0, ub=10)
    x, y = m._variables[0], m._variables[1]
    m.minimize((x - 0.5) ** 2 + (y - 2.0) ** 2)
    m.subject_to(x + y >= 5, name="c1")
    return m


def _convex_exp_minlp():
    m = dm.Model("convex_exp_duals")
    x = m.continuous("x", lb=0, ub=5)
    y = m.binary("y")
    m.minimize(dm.exp(x) + 3 * y)
    m.subject_to(x + y >= 1, name="c1")
    return m


def _scalar(name, duals):
    v = np.asarray(duals[name], dtype=float).ravel()
    assert v.size == 1, f"{name} is not a scalar dual: shape {v.shape}"
    return float(v[0])


@pytest.mark.parametrize(
    "build, dual",
    [(_miqp_with_a_known_dual, 3.0), (_convex_exp_minlp, float(np.e))],
)
def test_a_default_solve_reports_the_row_dual(build, dual):
    """The default solve (the Rust solver's convex class since 2026-12-27, which
    recovers the multipliers at its incumbent) reports the dual of ``c1``: 3 for the
    MIQP (see its builder) and e for ``exp(x) + 3y`` at ``x = 1, y = 0``."""
    res = build().solve(time_limit=30)
    assert res.status == "optimal"
    assert res.constraint_duals is not None, "the default solve dropped constraint_duals"
    assert _scalar("c1", res.constraint_duals) == pytest.approx(dual, abs=1e-3)


def test_recovery_refuses_a_point_of_the_wrong_width():
    """A mismatched layout returns no duals rather than duals named after the
    wrong rows -- the #941 failure mode this module's guard exists to prevent."""
    from discopt.solver import _recover_nlp_duals_at_incumbent

    m = _miqp_with_a_known_dual()
    cd, bdl, bdu = _recover_nlp_duals_at_incumbent(m, np.zeros(7), time_budget=1.0)
    assert (cd, bdl, bdu) == (None, None, None)


def test_bound_duals_on_integer_columns_are_zeroed():
    """The fixing bounds price the act of fixing, not bound activity in the
    model the user declared. Same convention as ``_solve_nlp_bb``."""
    from discopt.solver import _recover_nlp_duals_at_incumbent

    m = _miqp_with_a_known_dual()
    x_flat = np.array([2.0, 3.0])
    cd, bdl, bdu = _recover_nlp_duals_at_incumbent(m, x_flat, time_budget=5.0)
    assert cd is not None, "recovery failed on the incumbent; nothing to assert"
    assert _scalar("c1", cd) == pytest.approx(3.0, abs=1e-3)
    for d in (bdl, bdu):
        assert d is not None
        assert np.all(np.asarray(d["y"], dtype=float) == 0.0)
