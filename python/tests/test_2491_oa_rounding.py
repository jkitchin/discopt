"""#2491: ``oa_rounding`` -- the linear rows' MILP with elastic linearizations of the
nonlinear rows and the SOS1 sets, then a sub-NLP on its integers."""

from __future__ import annotations

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._relax import primal_heuristics as ph
from discopt.validation.feasibility import verify_point


def _trap():
    """The linear rows' nearest assignment to the reference, ``y = (1, 0)``, forces
    ``x >= 2.5`` and ``x**2 <= 1``: infeasible. ``y2 = 1`` lifts the cap."""
    m = dm.Model("oa_trap")
    y = m.binary("y", shape=(2,))
    x = m.continuous("x", lb=0.0, ub=3.0)
    m.subject_to(y[0] + y[1] >= 1)
    m.subject_to(x >= 2.0 * y[0] + 0.5)
    m.subject_to(x**2 <= 1.0 + 8.0 * y[1])
    m.minimize(x + 0.1 * y[1])
    return m


REF = np.array([0.9, 0.1, 2.0])


def test_linear_rows_alone_pick_the_infeasible_assignment():
    m = _trap()
    xm = ph._linear_rounding_milp(m, REF, ph._get_integer_mask(m), None)
    assert list(np.round(xm[:2])) == [1.0, 0.0]
    assert ph.linear_rounding(m, REF) is None


def test_oa_cuts_move_the_assignment_and_complete():
    m = _trap()
    st: dict = {}
    out = ph.oa_rounding(m, REF, stats=st)
    assert out is not None, st
    assert verify_point(m, out[0]).ok
    assert out[0][1] == pytest.approx(1.0)
    assert st["round"] == 0 and st["nonlinear_rows"] >= 1


def test_oa_cut_rows_are_first_order_linearizations():
    m = _trap()
    ev = H._evaluator(m)
    lb, ub = (np.asarray(v, float) for v in ph._get_variable_bounds(m))
    rows = ph._nonlinear_rows(ev, lb, ub)
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    cl, cu = _infer_constraint_bounds(ev)
    A, b = ph._oa_cuts(ev, REF, rows, np.asarray(cl), np.asarray(cu))
    assert A.shape[0] == len(rows) == 1
    # g(x) = x^2 - 1 - 8 y2 <= 0 at x = 2, y2 = 0.1: 4x - 8 y2 <= cu - (g - J x) = 5.
    assert np.allclose(A.toarray(), [[0.0, -8.0, 4.0]])
    assert b == pytest.approx([5.0])


def test_milp_keeps_sos1_sets():
    m = dm.Model("sos_milp")
    s = m.continuous("s", shape=(4,), lb=0.0, ub=1.0)
    m.subject_to(dm.sum(s[i] for i in range(4)) >= 0.5)
    m.sos1([s[i] for i in range(4)], name="one")
    z = m.integer("z", lb=0, ub=2)
    m.subject_to(z >= 1)
    m.minimize(z + dm.sum(s[i] for i in range(4)))
    lb, ub = (np.asarray(v, float) for v in ph._get_variable_bounds(m))
    sos = ph._sos1_sets(m, lb, ub)
    assert len(sos) == 1
    ref = np.array([0.2, 0.2, 0.2, 0.2, 1.0])
    xm = ph._linear_rounding_milp(m, ref, ph._get_integer_mask(m), None, sos1=sos)
    assert int(np.sum(xm[:4] > 1e-9)) <= 1
    assert xm[:4].sum() >= 0.5 - 1e-9


@pytest.mark.parametrize("engine", ["rust", "highs"])
def test_engine_choice_follows_lp_engine(monkeypatch, engine):
    pytest.importorskip("highspy")
    monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    assert ph._oa_milp_engine() == engine


def test_declines_without_nonlinear_rows_or_sos():
    m = dm.Model("lin")
    y = m.binary("y", shape=(2,))
    m.subject_to(y[0] + y[1] >= 1)
    m.minimize(y[0] + 2 * y[1])
    r = H.oa_rounding(m, time_limit=5.0)
    assert r.status == "declined"


def test_phase_runs_oa_rounding_before_linear_rounding():
    import discopt.solver as S

    names = [n for n, _ in S._HEUR_FIRST_SCHEDULE]
    assert names.index("oa_rounding") < names.index("linear_rounding")


def test_switch_off_skips_it(monkeypatch):
    from discopt.solver_tuning import SolverTuning

    monkeypatch.setenv("DISCOPT_HEUR_OA_ROUNDING", "off")
    assert not SolverTuning().heuristic_runs("oa_rounding")
    monkeypatch.delenv("DISCOPT_HEUR_OA_ROUNDING")
    assert SolverTuning().heuristic_runs("oa_rounding")
