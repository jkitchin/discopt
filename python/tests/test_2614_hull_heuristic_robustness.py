"""#2614: three ways a ``gdp_method="hull"`` solve failed outside the node LP.

A hull lowering's eps-perspective rows (``v / ((1 - eps) y + eps)``, ``eps = 1e-8``)
put coefficients near ``1e14`` and bounds near ``1e16`` into the McCormick
relaxation. On the ``test_1858_disjunct_rhs`` battery, seeds 0-119, that broke three
primal heuristics:

* the nonconvex pump handed such projections to HiGHS 1.16.x, which segfaulted the
  whole process (10 of 120 seeds). Main's ``solve_milp_point`` scaling guard
  (``_mip_row_scaling_hazard``, #2632) now refuses those projections and the pump
  moves them to the Rust engine; this branch's own coarser screen was removed in its
  favour (with it disabled and both #2614 hull flags off, all 120 seeds ran without a
  crash, the guard refusing 84 of 97 projections it saw). Pinned: seed 35 solves;
* the LP feasibility pump let HiGHS's refusal of a row it would silently drop a term
  of (:class:`~discopt.solvers.milp_highs.HighsRowRefusal`) abort the solve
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
from discopt._relax.lp_feasibility_pump import lp_feasibility_pump
from discopt._relax.primal_heuristics import _get_integer_mask, _get_variable_bounds
from discopt.solvers.milp_highs import HighsRowRefusal, _fit_rows_to_window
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


# ------------------------------------------------------------- nonconvex pump crash


@pytest.mark.slow
@pytest.mark.requires_highs
def test_hull_battery_seed_that_crashed_highs_solves():
    """Seed 35 under ``hull`` segfaulted in the pump's HiGHS projection (rc -11).
    With both hull flags off it still reaches the #2632 guard.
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
    # The flags' lowering keeps this projection off HiGHS; their opt-out is the
    # eps-perspective lowering that crashed.
    env = dict(os.environ, DISCOPT_HULL_LIFT_NONCONVEX="0", DISCOPT_HULL_HOMOGENIZE_CONVEX="0")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=280, env=env
    )
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])
    res = [ln for ln in out.stdout.splitlines() if ln.startswith("RES")]
    assert res, out.stdout[-2000:]
    _, status, obj = res[-1].split()
    assert status == "optimal"
    assert float(obj) == pytest.approx(-7.55, abs=1e-6)


# ------------------------------------------------------------ LP pump: HiGHS refusal


def test_highs_row_refusal_is_its_own_value_error():
    a = sp.csr_matrix(np.array([[1e11, -1e-14]]))
    with pytest.raises(HighsRowRefusal, match="unbounded on the binding side"):
        _fit_rows_to_window(
            a, np.array([1.0]), np.zeros(2), np.array([10.0, np.inf]), 1e-9, 1e15, equality=False
        )
    assert issubclass(HighsRowRefusal, ValueError)


def test_lp_pump_drops_an_engine_that_refuses_the_projection(monkeypatch):
    import discopt._relax.lp_feasibility_pump as P
    import discopt._relax.milp_relaxation as MR

    calls: list[str] = []
    real = MR.MilpRelaxationModel.solve

    def solve(self, *a, backend="auto", **k):
        calls.append(backend)
        if backend == "refuses":
            raise HighsRowRefusal("cannot add this lazy cut to the HiGHS master")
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


@pytest.mark.requires_highs
def test_lp_dive_on_an_sos1_array_variable():
    """#2633 review (pre-existing): ``lp_dive`` handed ``propagate_box`` a flat box
    (one entry per scalar), but the Rust repr keeps one interval per variable block,
    so any array variable raised ``propagate_box: lb/ub must have N entries``. The box
    now goes through each block's hull and back (``_lp_dive._propagate``)."""
    m = dm.Model("sos1_array_2633")
    x = m.continuous("x", shape=(4,), lb=0, ub=5)
    m.sos1(x)
    m.subject_to(x[0] + x[1] + x[2] + x[3] >= 2)
    m.minimize(x[0] + 2 * x[1] + 3 * x[2] + 0.5 * x[3] * x[3])
    # One worker: several race and the first point ends the dive, so on a loaded machine
    # it is sometimes 4 or 6 (12 of 120 runs, #2892), feasible but not the first in order.
    r = heuristics.lp_dive(m, time_limit=30, threads=1)
    assert r.status == "found", (r.status, r.reason)
    assert verify_point(m, np.asarray(r.x_flat)).ok
    assert r.objective == pytest.approx(2.0, abs=1e-6)
