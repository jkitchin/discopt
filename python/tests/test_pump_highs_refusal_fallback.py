"""A HiGHS row refusal on the nonconvex pump's projection falls back to Rust.

``_prepare_cut_row`` / ``_fit_rows_to_window`` refuse a row that HiGHS cannot take
without silently changing it: a coefficient at or below ``small_matrix_value`` that no
exact power-of-two rescaling lifts, on a column unbounded on the binding side. That
refusal is correct and stays. Measured on gdplib ``gdp_col`` under the hull lowering
(G6.1 rerun on ``e4ea4877a``): the refusal was raised from the pump's projection MILP
inside the heuristics-first phase and escaped ``Model.solve`` as a ``ValueError``,
although the projection has a Rust engine behind HiGHS for exactly the case "HiGHS
could not solve this" (#2491). ``solve_milp_point`` -- the point-only entry, whose
callers verify the point downstream and never read a bound -- now answers a refusal
with an ``ERROR`` result carrying the reason, which the pump's fallback acts on. The
bound-publishing ``solve_milp`` still raises.

Since #2868 the projection runs on Rust first under ``auto`` and reaches HiGHS only
after a Rust ``error``, so a refusal now matters on the HiGHS opt-in
(``DISCOPT_LP_ENGINE=highs``): there it must still be answered, not raised.
"""

from __future__ import annotations

import numpy as np
import pytest
from discopt.solvers import SolveStatus

pytestmark = pytest.mark.requires_highs


def _refused_row():
    """min y s.t. 1e-30 * x - y <= 0, x free, y in [0, 1]: x's term is below
    HiGHS's window, cannot be lifted (the row's other entry caps the scale), and x is
    unbounded on the binding side, so no right-hand side can absorb it."""
    import scipy.sparse as sp

    c = np.array([0.0, 1.0])
    A = sp.csr_matrix(np.array([[1e-30, -1.0]]))
    b = np.array([0.0])
    bounds = [(-np.inf, np.inf), (0.0, 1.0)]
    return c, A, b, bounds


def test_public_solve_milp_still_refuses_loudly():
    pytest.importorskip("highspy")
    from discopt.solvers import milp_highs

    c, A, b, bounds = _refused_row()
    with pytest.raises(milp_highs.HighsRowRefusal, match="small_matrix_value"):
        milp_highs.solve_milp(c, A_ub=A, b_ub=b, bounds=bounds, integrality=np.array([0, 1]))
    # Still a ValueError, so every existing ``except ValueError`` keeps working.
    assert issubclass(milp_highs.HighsRowRefusal, ValueError)


def test_point_entry_answers_a_refusal_with_error():
    pytest.importorskip("highspy")
    from discopt.solvers import milp_highs

    c, A, b, bounds = _refused_row()
    res = milp_highs.solve_milp_point(
        c, A_ub=A, b_ub=b, bounds=bounds, integrality=np.array([0, 1])
    )
    assert res.status == SolveStatus.ERROR
    assert res.x is None and res.bound is None
    assert "small_matrix_value" in str((res.callback_stats or {}).get("highs_refusal", ""))


@pytest.mark.parametrize("engine", ["auto", "highs"])
def test_pump_projection_survives_a_highs_refusal(monkeypatch, engine):
    """``auto``: the projections run on Rust and never reach the refusing HiGHS.
    ``highs`` (the opt-in, no fallback): every projection's refusal is answered as an
    ``error`` and the pump moves on, instead of raising out of the solve."""
    pytest.importorskip("highspy")
    import time

    import discopt.modeling as dm
    from discopt._relax import nonconvex_pump as ncp
    from discopt.solvers import milp_highs
    from discopt.validation.feasibility import verify_point

    for k in ("DISCOPT_LP_ENGINE", "DISCOPT_LP_MILP_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    if engine == "highs":
        monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
    monkeypatch.setenv("DISCOPT_NCPUMP_PROJECTION_ENGINE", "1")
    calls = {"n": 0}
    real = milp_highs._stack_rows

    def refuse(*a, **k):
        # Every projection hits a genuine refusal: route the call through the real
        # ``_prepare_cut_row`` on the refused row, so the exception is the one HiGHS's
        # window produces and not a stand-in.
        calls["n"] += 1
        c, A, b, bounds = _refused_row()
        lb = np.array([lo for lo, _ in bounds])
        ub = np.array([hi for _, hi in bounds])
        real(A, b, None, None, 2, 1e30, window=(lb, ub, 1e-9, 1e15))
        raise AssertionError("the refused row was accepted")

    monkeypatch.setattr(milp_highs, "_stack_rows", refuse)

    m = dm.Model("pump_refusal")
    y = [m.binary(f"y{i}") for i in range(3)]
    x = m.continuous("x", lb=-2, ub=2)
    m.subject_to(y[0] + y[1] >= 1)
    m.subject_to(y[1] + y[2] >= 1)
    m.subject_to(y[0] + y[2] >= 1)
    m.subject_to(x * x + y[0] + y[1] + y[2] <= 3.5)
    m.subject_to(x * x >= 0.25)
    m.minimize(y[0] + y[1] + y[2] + x)

    st = ncp.PumpStats()
    pts = list(ncp.nonconvex_pump(m, time.perf_counter() + 60.0, stats=st))
    assert st.milp_solves > 0, "the pump made no MILP projection (section 6)"
    assert st.engine_fallbacks == 0
    if engine == "auto":
        assert calls["n"] == 0, calls
        assert set(st.milp_engines) == {"rust"}, st.milp_engines
    else:
        assert calls["n"] == st.milp_solves, (calls, st.milp_solves)
        assert set(st.milp_engines) == {"highs"}, st.milp_engines
    for p in pts:
        assert verify_point(m, p).ok
