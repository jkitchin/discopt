"""HiGHS 1.16.1 ends the process on small MIPs with a wide range of coefficients.

Its MIP solver scales a row by its largest continuous entry. An integer entry that passes 1e15
by that makes its LP solver refuse the matrix, which nothing looks at: the search goes on with
an empty LP and reads past the end of its solution. ``_optional_highs.mip_refusal`` finds such
a model first. The model below has the point ``c0 = 0, c3 = 1, c6 = K + 0.1``; HiGHS without
presolve calls it infeasible.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import discopt
import discopt.modeling as dm
import numpy as np
import pytest
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.requires_highs

K = 93744523383.4917
_RUNS = ("run_checked", "run_highs")


def _model(k: float = K):
    m = dm.Model("wide")
    c0 = m.binary("c0")
    c3 = m.continuous("c3", lb=0.0)
    c5 = m.continuous("c5", lb=-1e20, ub=1e20)
    c6 = m.continuous("c6", lb=-1e20, ub=1e20)
    m.minimize(-1.235 * c0 - 8.955 * c3 + c5 / 3.0 + 1.9785321799833122 * c6)
    m.subject_to(-k * c3 + c6 == 0.1)
    m.subject_to(0.551 * c0 - 2.0 * c3 - c5 + 3.333333333333333e-07 * c6 == 1e6 / 3.0)
    m.subject_to(1e6 / 3.0 * c0 - 4.0 * c3 <= 0.791)
    m.subject_to(-2.0 * c0 - c3 <= -1.0)
    return m


def _highs(k: float = K, presolve: str = "choose"):
    """The same model as an object of ``highspy``."""
    import highspy

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("presolve", presolve)
    inf = highspy.kHighsInf
    for lo, hi, cost in [
        (0.0, 1.0, -1.235),
        (0.0, inf, -8.955),
        (-inf, inf, 1.0 / 3.0),
        (-inf, inf, 1.9785321799833122),
    ]:
        h.addVar(lo, hi)
        h.changeColCost(h.getNumCol() - 1, cost)
    h.changeColIntegrality(0, highspy.HighsVarType.kInteger)
    third = 1e6 / 3.0
    for lo, hi, entries in [
        (0.1, 0.1, {1: -k, 3: 1.0}),
        (third, third, {0: 0.551, 1: -2.0, 2: -1.0, 3: 3.333333333333333e-07}),
        (-inf, 0.791, {0: third, 1: -4.0}),
        (-inf, -1.0, {0: -2.0, 1: -1.0}),
    ]:
        index = np.array(list(entries), dtype=np.int32)
        h.addRow(lo, hi, len(entries), index, np.array(list(entries.values())))
    return h


def test_the_highs_engine_reports_an_error_and_the_process_lives():
    """In a process of its own: without the check this one ends with a segmentation fault."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from test_highs_wide_matrix import _model\n"
        "r = _model().solve(time_limit=20)\n"
        "print('ANSWER', r.status, r.gap_certified)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, os.path.dirname(__file__)],
        env={**os.environ, "DISCOPT_LP_ENGINE": "highs"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "ANSWER error False" in done.stdout
    assert "bring the coefficients of each constraint closer together" in done.stderr


def test_the_default_engine_finds_the_optimum():
    """At ``c0 = 0, c3 = 1``. It has no proof for ``K``, but does for 1e10."""
    for k, proved in ((1e10, True), (K, False)):
        m = _model(k)
        r = m.solve(time_limit=30, max_nodes=50)
        point = np.concatenate([np.ravel(r.value(v)) for v in m._variables])
        assert verify_point(m, point).ok
        c6 = k + 0.1
        c5 = -2.0 + c6 / 3e6 - 1e6 / 3.0
        optimum = -8.955 + c5 / 3.0 + 1.9785321799833122 * c6
        assert r.objective == pytest.approx(optimum, rel=1e-9)
        assert r.status == "optimal" if proved else r.status != "infeasible"
        assert r.bound is None or r.bound <= optimum * (1.0 + 1e-9)


def test_a_refused_run_leaves_no_answer_behind():
    import highspy
    from discopt._optional_highs import last_refusal, run_checked, run_highs

    for run in (run_checked, run_highs):
        h = _highs(k=10.0)
        assert run(h, mip=True) == highspy.HighsStatus.kOk
        assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        assert last_refusal(h) is None
        h.changeCoeff(0, 1, -K)
        assert run(h, mip=True) == highspy.HighsStatus.kError
        assert h.getModelStatus() == highspy.HighsModelStatus.kNotset
        assert not h.getInfo().valid
        assert "1e+15" in last_refusal(h)


@pytest.mark.parametrize("k, refused", [(10.0, False), (1e10, False), (K, True), (1e12, True)])
def test_which_models_are_refused(k, refused):
    """HiGHS answers the first two and crashes on the others."""
    from discopt._optional_highs import mip_refusal

    assert (mip_refusal(_highs(k)) is not None) == refused


@pytest.mark.parametrize("entry, refused", [(1e7, False), (1e9, True)])
def test_without_presolve_the_model_is_scaled_as_given(entry, refused):
    """The row ``3.3e-7 x + entry z == 5``: the scaled entry is ``entry * 2**22``."""
    import highspy
    from discopt._optional_highs import mip_refusal

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("presolve", "off")
    h.addVar(0.0, highspy.kHighsInf)
    h.addVar(0.0, 1.0)
    h.changeColIntegrality(1, highspy.HighsVarType.kInteger)
    h.addRow(5.0, 5.0, 2, np.array([0, 1], dtype=np.int32), np.array([3.3e-7, entry]))
    assert (mip_refusal(h) is not None) == refused
    h.changeColIntegrality(1, highspy.HighsVarType.kContinuous)
    assert mip_refusal(h) is None  # an LP is scaled otherwise


def test_a_failed_run_gives_the_lazy_master_no_bound():
    """``mip_dual_bound`` of a run that failed is a stale 0.0. The optimum is near -8.955 K."""
    from discopt.solvers import SolveStatus
    from discopt.solvers.milp_highs import solve_milp_with_lazy_cuts

    third = 1e6 / 3.0
    res = solve_milp_with_lazy_cuts(
        c=np.array([-1.235, 8.955, 1.0 / 3.0, 1.9785321799833122]),
        A_ub=np.array([[third, -4.0, 0.0, 0.0], [-2.0, -1.0, 0.0, 0.0]]),
        b_ub=np.array([0.791, -1.0]),
        A_eq=np.array([[0.0, -K, 0.0, 1.0], [0.551, -2.0, -1.0, 3.333333333333333e-07]]),
        b_eq=np.array([0.1, third]),
        bounds=[(0.0, 1.0), (0.0, 1e19), (-1e19, 1e19), (-1e19, 1e19)],
        integrality=np.array([1, 0, 0, 0]),
        lazy_callback=lambda x: [],
        time_limit=20.0,
    )
    assert res.status == SolveStatus.ERROR
    assert res.bound is None and res.x is None


def test_every_run_says_whether_its_model_has_integers():
    """Where a model can have an integer column, ``run_checked`` and ``run_highs`` get ``mip``:
    without it a new call would not look at the matrix."""
    package = Path(discopt.__file__).parent
    checked, silent = 0, []
    for path in sorted(package.rglob("*.py")):
        source = path.read_text()
        if "kInteger" not in source or path.name == "_optional_highs.py":
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in _RUNS:
                checked += 1
                if [k.arg for k in node.keywords] != ["mip"]:
                    silent.append(f"{path.relative_to(package)}:{node.lineno}")
    assert checked >= 10, f"found only {checked} runs"
    assert not silent


# ``min -x`` over ``1e16 x + y <= 3.5e16``: HiGHS may have it with presolve, which removes the
# row, and not without.
_ONE_ROW = dict(
    c=np.array([-1.0, 0.0]),
    A_ub=np.array([[1e16, 1.0]]),
    b_ub=np.array([3.5e16]),
    bounds=[(0, 10), (0, 5)],
    integrality=np.array([1, 0]),
)


def test_the_in_house_engine_checks_what_highs_must_not_solve_without_presolve():
    from discopt.solvers import SolveStatus
    from discopt.solvers.milp_highs import solve_milp, solve_milp_with_lazy_cuts

    res = solve_milp(**_ONE_ROW)
    assert (res.status, res.objective) == (SolveStatus.OPTIMAL, -3.0)
    assert res.bound == pytest.approx(-3.0, abs=1e-9) and res.bound <= -3.0
    none = solve_milp(**{**_ONE_ROW, "bounds": [(4, 10), (0, 5)]})
    assert none.status == SolveStatus.INFEASIBLE

    res = solve_milp_with_lazy_cuts(**_ONE_ROW, lazy_callback=lambda x: [])
    assert (res.status, res.objective) == (SolveStatus.OPTIMAL, -3.0)
    check = res.callback_stats["presolve_cross_check"]
    assert "1e+15" in check["refused"] and check["confirmed_by"] == "simplex"


def test_a_refused_second_solve_confirms_no_false_bound():
    """Its ``mip_dual_bound`` is a stale 0.0, which agrees with any claim below 0."""
    import highspy
    from discopt.solvers import SolveStatus
    from discopt.solvers.milp_highs import _cross_check_lazy_master, _lp_as_arrays

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.addVar(0.0, 10.0)
    h.addVar(0.0, 5.0)
    h.changeColCost(0, -1.0)
    h.changeColIntegrality(0, highspy.HighsVarType.kInteger)
    h.addRow(
        -highspy.kHighsInf, 3.5e13, 2, np.array([0, 1], dtype=np.int32), np.array([1e13, 1e-3])
    )
    assert _lp_as_arrays(h.getLp(), highspy)["integrality"].tolist() == [1, 0]
    status, bound, check = _cross_check_lazy_master(
        h, highspy, SolveStatus.OPTIMAL, -2.0, 20.0, -2.0
    )
    assert status == SolveStatus.ITERATION_LIMIT
    assert bound == pytest.approx(-3.0, abs=1e-9) and "refused" in check


def test_the_reduction_of_an_iis_has_no_proof_then():
    from discopt._iis_reduce import _highs_reduced
    from scipy.sparse import csr_matrix

    row = csr_matrix(np.array([[1e13, 1e-3]]))
    lo, hi = np.array([4.0, 0.0]), np.array([10.0, 5.0])
    for scale, proved in ((1e-13, True), (1.0, None)):
        sides = np.array([-np.inf]), np.array([3.5e13 * scale])
        ints = np.array([True, False])
        assert _highs_reduced(row * scale, *sides, lo, hi, ints, 20.0, None, None) is proved
