"""#2614: three ways a ``gdp_method="hull"`` solve failed outside the node LP.

A hull lowering's eps-perspective rows (``v / ((1 - eps) y + eps)``, ``eps = 1e-8``)
put coefficients near ``1e14`` and bounds near ``1e16`` into the McCormick
relaxation. On the ``test_1858_disjunct_rhs`` battery, seeds 0-119, that broke three
primal heuristics:

* the nonconvex pump handed such projections to HiGHS 1.16.x, which segfaulted the
  whole process (10 of 120 seeds; a 14 x 14 reduction crashes standalone HiGHS 1.16.0
  and 1.16.1, and 1.15.1 answers ``Infeasible``). Pinned: a projection past
  :data:`~discopt._relax.nonconvex_pump.HIGHS_PROJECTION_SCALE_LIMIT` skips HiGHS;
* the LP feasibility pump let HiGHS's refusal of a row it would silently drop a term
  of (:class:`~discopt.solvers.milp_highs.HighsUnrepresentableRow`) abort the solve
  (seed 56). Pinned: the pump drops that engine and keeps going;
* ``lp_dive`` raised ``AttributeError`` on a model with declared disjunctions (its
  relaxer reads ``.body``). Pinned: it dives on the big-M lowering and verifies the
  point on the declared model.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import discopt.modeling as dm
import numpy as np
import pytest
import scipy.sparse as sp
from discopt import heuristics
from discopt._relax import nonconvex_pump as ncp
from discopt._relax.lp_feasibility_pump import lp_feasibility_pump
from discopt._relax.primal_heuristics import _get_integer_mask, _get_variable_bounds
from discopt.solvers.milp_highs import HighsUnrepresentableRow, _fit_rows_to_window
from discopt.validation.feasibility import verify_point

HERE = os.path.dirname(__file__)


def _ring():
    """Three binaries pairwise covering, and a nonconvex row in ``x``."""
    m = dm.Model("ring_2614")
    y = [m.binary(f"y{i}") for i in range(3)]
    x = m.continuous("x", lb=-2, ub=2)
    m.subject_to(y[0] + y[1] >= 1)
    m.subject_to(y[1] + y[2] >= 1)
    m.subject_to(y[0] + y[2] >= 1)
    m.subject_to(x * x + y[0] + y[1] + y[2] <= 3.5)
    m.subject_to(x * x >= 0.25)
    m.minimize(y[0] + y[1] + y[2] + x)
    return m


# ------------------------------------------------------------- nonconvex pump screen


def test_projection_scale_reads_coefficients_rhs_and_finite_bounds():
    A = sp.csr_matrix(np.array([[1.0, -3e13], [0.0, 2.0]]))
    assert ncp._projection_scale(A, np.array([1.0, -5.0]), [(0, 1), (None, 4)]) == 3e13
    assert ncp._projection_scale(A * 0, np.array([np.inf, -7e15]), [(0, 1)]) == 7e15
    # Infinite and absent bounds are not magnitudes.
    big = [(-np.inf, 9e16), (None, np.inf)]
    assert ncp._projection_scale(sp.csr_matrix((1, 2)), np.zeros(1), big) == 9e16


def _pump_with_engines(monkeypatch, limit):
    from discopt.solvers.milp_simplex import solve_milp as rust_milp

    calls: list[str] = []

    def highs(*a, **k):
        calls.append("highs")
        return rust_milp(*a, **k)

    def rust(*a, **k):
        calls.append("rust")
        return rust_milp(*a, **k)

    monkeypatch.setattr(ncp, "_projection_milp_solvers", lambda: (("highs", highs), ("rust", rust)))
    monkeypatch.setattr(ncp, "HIGHS_PROJECTION_SCALE_LIMIT", limit)
    m = _ring()
    st = ncp.PumpStats()
    pts = list(ncp.nonconvex_pump(m, time.perf_counter() + 60.0, stats=st))
    return m, pts, st, calls


def test_nonconvex_pump_keeps_highs_for_an_ordinary_projection(monkeypatch):
    """The wiring control: within the limit the projection goes to HiGHS first."""
    _m, _pts, st, calls = _pump_with_engines(monkeypatch, ncp.HIGHS_PROJECTION_SCALE_LIMIT)
    assert st.milp_solves >= 1
    assert calls and calls[0] == "highs"
    assert st.highs_screened == 0


def test_nonconvex_pump_screens_highs_past_the_scale_limit(monkeypatch):
    """Past the limit no projection reaches HiGHS, and the pump still finds its point."""
    m, pts, st, calls = _pump_with_engines(monkeypatch, 0.5)  # the ring's scale is 3.5
    assert st.milp_solves >= 1
    assert st.highs_screened == st.milp_solves
    assert "highs" not in calls and "rust" in calls
    assert pts and any(verify_point(m, p).ok for p in pts)


@pytest.mark.slow
@pytest.mark.requires_highs
def test_hull_battery_seed_that_crashed_highs_solves():
    """Seed 35 under ``hull`` segfaulted in the pump's HiGHS projection (rc -11).
    Run in a child so a crash fails this test instead of the worker. 20 s measured."""
    code = (
        "import sys, warnings\n"
        f"sys.path.insert(0, {HERE!r})\n"
        "import test_1858_disjunct_rhs as T\n"
        "m = T._battery_model(35, raw=False)\n"
        "with warnings.catch_warnings():\n"
        "    warnings.simplefilter('ignore')\n"
        "    r = m.solve(gdp_method='hull', time_limit=200)\n"
        "print('RES', r.status, repr(r.objective), flush=True)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=280)
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])
    res = [ln for ln in out.stdout.splitlines() if ln.startswith("RES")]
    assert res, out.stdout[-2000:]
    _, status, obj = res[-1].split()
    assert status == "optimal"
    assert float(obj) == pytest.approx(-7.55, abs=1e-6)


# ------------------------------------------------------------ LP pump: HiGHS refusal


def test_highs_row_refusal_is_its_own_value_error():
    a = sp.csr_matrix(np.array([[1e11, -1e-14]]))
    with pytest.raises(HighsUnrepresentableRow, match="unbounded on the binding side"):
        _fit_rows_to_window(
            a, np.array([1.0]), np.zeros(2), np.array([10.0, np.inf]), 1e-9, 1e15, equality=False
        )
    assert issubclass(HighsUnrepresentableRow, ValueError)


def test_lp_pump_drops_an_engine_that_refuses_the_projection(monkeypatch):
    import discopt._relax.lp_feasibility_pump as P
    import discopt._relax.milp_relaxation as MR

    calls: list[str] = []
    real = MR.MilpRelaxationModel.solve

    def solve(self, *a, backend="auto", **k):
        calls.append(backend)
        if backend == "refuses":
            raise HighsUnrepresentableRow("cannot add this lazy cut to the HiGHS master")
        return real(self, *a, backend="simplex", **k)

    monkeypatch.setattr(P, "_projection_engines", lambda: ("refuses", "simplex"))
    monkeypatch.setattr(MR.MilpRelaxationModel, "solve", solve)
    m = _ring()
    lb, ub = _get_variable_bounds(m)
    stats: dict = {}
    pump = lp_feasibility_pump(
        m, lb, ub, _get_integer_mask(m), time.perf_counter() + 20.0, stats=stats
    )
    pts = list(pump)
    assert stats["engines_refused"] == 1
    assert calls.count("refuses") == 1, "a refusing engine is dropped for the pump"
    assert calls.count("simplex") >= 1
    assert all(verify_point(m, p).ok for p in pts)


def test_lp_pump_does_not_catch_other_value_errors(monkeypatch):
    """Only the refusal is an engine's "no point"; any other error still surfaces."""
    import discopt._relax.lp_feasibility_pump as P
    import discopt._relax.milp_relaxation as MR

    def solve(self, *a, **k):
        raise ValueError("a bug")

    monkeypatch.setattr(P, "_projection_engines", lambda: ("simplex",))
    monkeypatch.setattr(MR.MilpRelaxationModel, "solve", solve)
    m = _ring()
    lb, ub = _get_variable_bounds(m)
    with pytest.raises(ValueError, match="a bug"):
        list(lp_feasibility_pump(m, lb, ub, _get_integer_mask(m), time.perf_counter() + 20.0))


# ------------------------------------------------------------- lp_dive on a GDP model


def _gdp_model():
    """Two disjuncts, each a nonconvex row; the declared model, not lowered."""
    m = dm.Model("dive_gdp_2614")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    z = m.binary("z")
    m.either_or([[x * y >= 1, x >= 0.5], [x * x + y * y <= 1, y <= -0.2]])
    m.subject_to(x + y + z >= -1)
    m.minimize(x + 2 * y + z)
    return m


def test_lp_dive_dives_a_model_with_declared_disjunctions():
    m = _gdp_model()
    n = len(m._variables)
    r = heuristics.lp_dive(m, time_limit=20.0)
    assert r.status == "found", (r.reason, r.stats)
    assert r.verified and r.x_flat is not None
    assert r.stats.get("lowered") == "big-m"
    assert len(m._variables) == n, "the declared model is not changed"
    assert verify_point(m, r.x_flat, with_objective=True).ok
