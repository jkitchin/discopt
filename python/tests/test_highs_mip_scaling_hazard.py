"""A projection MILP that kills the process inside HiGHS 1.16 is refused at the seam.

HiGHS's MIP presolve (``HPresolve::scaleMIP``) scales each row holding a continuous
column so its largest continuous ``|a_ij|`` is about 1 and leaves integer columns
alone. A hull eps-perspective row (a big-M near 3e13 on a binary beside 1e-8 terms)
leaves presolve with an integer coefficient near 3e21, past HiGHS's own
``large_matrix_value`` (1e15): the MIP solver's LP relaxation is then refused by
``passModel``, the root LP is empty, and RENS dereferences it (SIGSEGV in
``HighsSearch::evaluateNode``). Measured on the nonconvex pump's projection of gdplib
``syngas`` under ``gdp_method="hull"``, which killed ``Model.solve``.

``solve_milp_point`` now refuses such a model before HiGHS sees it
(:func:`~discopt.solvers.milp_highs._mip_row_scaling_hazard`), answering ``ERROR`` so
the pump's engine fallback moves that projection to the Rust engine. The fixture is
the dumped syngas projection delta-debugged *through this seam* on the unguarded tree
(every reduction crashed 2/2), so the subprocess test below fails before the guard
(the child dies with a signal) and passes after it.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

pytestmark = pytest.mark.requires_highs

FIXTURE = Path(__file__).parent / "data" / "highs_mip_scaling_hazard.npz"


def _load():
    d = np.load(FIXTURE)
    A = sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
    bounds = list(zip(d["lb"].tolist(), d["ub"].tolist()))
    return d["c"], A, d["b_ub"], bounds, d["integrality"]


def test_fixture_point_milp_does_not_kill_the_process():
    """The seam runs in a child: a HiGHS segfault fails this test, not the runner."""
    pytest.importorskip("highspy")
    code = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(Path(__file__).parent)!r})
        from test_highs_mip_scaling_hazard import _load
        from discopt.solvers import milp_highs
        c, A, b, bounds, integ = _load()
        r = milp_highs.solve_milp_point(c, A_ub=A, b_ub=b, bounds=bounds,
                                        integrality=integ, time_limit=20.0,
                                        gap_tolerance=0.05, max_nodes=500)
        print("STATUS", r.status.value)
        print("REFUSAL", (r.callback_stats or {{}}).get("highs_refusal", ""))
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240)
    assert out.returncode == 0, (
        f"child exited {out.returncode} (a negative code or >= 128 is a signal: the "
        f"HiGHS crash)\nstdout:\n{out.stdout}\nstderr:\n{out.stderr[-2000:]}"
    )
    assert "STATUS error" in out.stdout, out.stdout
    assert "large_matrix_value" in out.stdout, out.stdout


def test_guard_flags_the_fixture_and_names_a_mixed_row():
    from discopt.solvers.milp_highs import _mip_row_scaling_hazard

    c, A, b, bounds, integ = _load()
    hit = _mip_row_scaling_hazard(A.tocsc(), integ, 1e15)
    assert hit is not None
    row, ratio = hit
    assert ratio * np.sqrt(2.0) >= 1e15
    cols = A.indices[A.indptr[row] : A.indptr[row + 1]]
    flags = np.asarray(integ, dtype=bool)[cols]
    assert flags.any() and not flags.all(), "the flagged row must mix integer and continuous"


def test_guard_is_a_ratio_test():
    """Flags on the integer/continuous ratio only: invariant under row scaling, blind to
    pure rows, and silent below the window."""
    from discopt.solvers.milp_highs import _mip_row_scaling_hazard

    integ = np.array([1, 0, 0])
    hazard = np.array([[3e13, -1e-8, 1e-8]])
    for s in (1.0, 2.0**-20, 2.0**20):
        assert _mip_row_scaling_hazard(sp.csc_matrix(hazard * s), integ, 1e15) is not None
    # Same magnitudes with the integer column continuous (or all integer): no presolve
    # scaling grows any entry relative to the others, so no hazard.
    assert _mip_row_scaling_hazard(sp.csc_matrix(hazard), np.array([0, 0, 0]), 1e15) is None
    assert _mip_row_scaling_hazard(sp.csc_matrix(hazard), np.array([1, 1, 1]), 1e15) is None
    # A large but in-window ratio (1e13) is left alone; the threshold includes the
    # sqrt(2) of power-of-two rounding.
    assert _mip_row_scaling_hazard(sp.csc_matrix([[1e5, 1e-8]]), np.array([1, 0]), 1e15) is None
    assert (
        _mip_row_scaling_hazard(sp.csc_matrix([[1e15 / 1.4, 1.0]]), np.array([1, 0]), 1e15)
        is not None
    )
    assert (
        _mip_row_scaling_hazard(sp.csc_matrix([[1e15 / 1.5, 1.0]]), np.array([1, 0]), 1e15) is None
    )


def test_ordinary_point_milp_is_untouched():
    """A model with no such row still goes to HiGHS and comes back optimal."""
    pytest.importorskip("highspy")
    from discopt.solvers import SolveStatus, milp_highs

    c = np.array([-1.0, -1.0])
    A = sp.csr_matrix(np.array([[2.0, 1.0], [1.0, 2.0]]))
    b = np.array([4.0, 4.0])
    res = milp_highs.solve_milp_point(
        c, A_ub=A, b_ub=b, bounds=[(0, 10), (0, 10)], integrality=np.array([1, 0])
    )
    assert res.status == SolveStatus.OPTIMAL
    assert not (res.callback_stats or {}).get("highs_refusal")
    # x0 integer: x0 = 1, x1 = 1.5 (the LP optimum 4/3, 4/3 is fractional).
    assert res.objective == pytest.approx(-2.5, abs=1e-6)


def test_public_solve_milp_is_not_guarded():
    """The guard is scoped to the point-only entry; ``solve_milp`` is unchanged."""
    import inspect

    from discopt.solvers import milp_highs

    src = inspect.getsource(milp_highs.solve_milp)
    assert "refuse_scaling_hazard" not in src
