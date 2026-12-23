"""#2491: the nonconvex pump's MILP projection follows the pure-MILP engine switch,
and the heuristics-first phase starts the pump from the box midpoint.

Both are primal-only: the pump's points are candidates that pass the shared
``verify_point`` gate, so neither change can affect a bound. The tests pin the
routing (which engine answered each projection), the opt-outs, and the start the
phase hands the pump.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import heuristics as H
from discopt._relax import nonconvex_pump as ncp
from discopt.validation.feasibility import verify_point


def _ring():
    """Three binaries, pairwise covers, a nonconvex row: the pump has to project."""
    m = dm.Model("ncp2491_ring")
    y = [m.binary(f"y{i}") for i in range(3)]
    x = m.continuous("x", lb=-2, ub=2)
    m.subject_to(y[0] + y[1] >= 1)
    m.subject_to(y[1] + y[2] >= 1)
    m.subject_to(y[0] + y[2] >= 1)
    m.subject_to(x * x + y[0] + y[1] + y[2] <= 3.5)
    m.subject_to(x * x >= 0.25)
    m.minimize(y[0] + y[1] + y[2] + x)
    return m


def _engines(monkeypatch, **env) -> list[str]:
    for k in (
        "DISCOPT_NCPUMP_PROJECTION_ENGINE",
        "DISCOPT_LP_ENGINE",
        "DISCOPT_LP_MILP_BACKEND",
    ):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return [name for name, _ in ncp._projection_milp_solvers()]


def test_opt_out_and_rust_switch_keep_the_rust_engine(monkeypatch):
    assert _engines(monkeypatch, DISCOPT_NCPUMP_PROJECTION_ENGINE="0") == ["rust"]
    assert _engines(monkeypatch, DISCOPT_LP_ENGINE="rust") == ["rust"]
    assert _engines(monkeypatch, DISCOPT_LP_MILP_BACKEND="rust") == ["rust"]


@pytest.mark.requires_highs
def test_default_is_rust_with_the_switch_fallback(monkeypatch):
    pytest.importorskip("highspy")
    assert _engines(monkeypatch) == ["rust", "highs"]  # #2868: Rust first, HiGHS on error
    # An explicit HiGHS selection means "HiGHS, and tell me when it fails".
    assert _engines(monkeypatch, DISCOPT_LP_ENGINE="highs") == ["highs"]
    assert _engines(monkeypatch, DISCOPT_LP_MILP_BACKEND="highs") == ["highs"]


def _pump(monkeypatch, flag: str, engine: str | None = None):
    monkeypatch.delenv("DISCOPT_LP_ENGINE", raising=False)
    monkeypatch.delenv("DISCOPT_LP_MILP_BACKEND", raising=False)
    if engine is not None:
        monkeypatch.setenv("DISCOPT_LP_ENGINE", engine)
    monkeypatch.setenv("DISCOPT_NCPUMP_PROJECTION_ENGINE", flag)
    st = ncp.PumpStats()
    m = _ring()
    pts = list(ncp.nonconvex_pump(m, time.perf_counter() + 60.0, stats=st))
    assert st.milp_solves > 0, "the pump made no MILP projection (section 6)"
    assert len(st.milp_engines) == st.milp_solves
    for p in pts:
        assert verify_point(m, p).ok
    return st


@pytest.mark.requires_highs
def test_projections_run_on_rust_by_default_and_on_highs_when_asked(monkeypatch):
    pytest.importorskip("highspy")
    st = _pump(monkeypatch, "1")
    assert set(st.milp_engines) == {"rust"}, st.milp_engines
    assert st.engine_fallbacks == 0
    st = _pump(monkeypatch, "1", engine="highs")
    assert set(st.milp_engines) == {"highs"}, st.milp_engines
    assert st.engine_fallbacks == 0


def test_projections_run_on_rust_when_opted_out(monkeypatch):
    st = _pump(monkeypatch, "0")
    assert set(st.milp_engines) == {"rust"}, st.milp_engines


def _small_minlp():
    m = dm.Model("hf2491")
    x = m.continuous("x", shape=(3,), lb=0.0, ub=4.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x[0] * x[1] + y >= 2.0)
    m.subject_to(x[2] ** 2 + x[0] <= 6.0)
    m.minimize((x[0] - 1.0) ** 2 + x[1] * x[2] + y)
    return m


def _phase_starts(monkeypatch, flag: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """Run the heuristics-first phase with every heuristic stubbed to record its
    start and find nothing; return the starts, the shared start and the midpoint."""
    import discopt.solver as S

    monkeypatch.setenv("DISCOPT_HEUR_FIRST_PUMP_MIDPOINT", flag)
    m = _small_minlp()
    shared = np.array([1.25, 0.5, 0.75, 2.0])
    monkeypatch.setattr(H, "_relaxation_start", lambda *a, **k: (shared.copy(), "stub"))
    seen: dict = {}

    def stub(name):
        def run(model, *, start=None, **kw):
            seen[name] = np.asarray(start, dtype=np.float64).copy()
            return H.HeuristicResult(name, "not_found")

        return run

    for name, _share in S._HEUR_FIRST_SCHEDULE:
        monkeypatch.setattr(H, name, stub(name))
    assert S._heur_first_point(m, 30.0) is None
    assert "nonconvex_pump" in seen, "the phase did not reach the pump (section 6)"
    return seen, shared, H._clipped_midpoint(m)


def test_phase_starts_the_pump_at_the_midpoint(monkeypatch):
    seen, shared, mid = _phase_starts(monkeypatch, "1")
    assert not np.array_equal(shared, mid), "fixture: the two starts must differ"
    np.testing.assert_array_equal(seen["nonconvex_pump"], mid)
    for name, x in seen.items():
        if name != "nonconvex_pump":
            np.testing.assert_array_equal(x, shared, err_msg=name)


def test_phase_pump_midpoint_opt_out(monkeypatch):
    seen, shared, _mid = _phase_starts(monkeypatch, "0")
    np.testing.assert_array_equal(seen["nonconvex_pump"], shared)


@pytest.mark.parametrize("flag,expect", [("1", True), ("0", False)])
def test_lean_relaxation_flag_reaches_the_build(monkeypatch, flag, expect):
    from discopt._relax import milp_relaxation as MR

    orig = MR.build_milp_relaxation
    seen: list = []

    def spy(*a, **k):
        seen.append(k.get("skip_convex_lift", False))
        return orig(*a, **k)

    monkeypatch.setattr(MR, "build_milp_relaxation", spy)
    monkeypatch.setenv("DISCOPT_NCPUMP_LEAN_RELAXATION", flag)
    st = ncp.PumpStats()
    m = _ring()
    pts = list(ncp.nonconvex_pump(m, time.perf_counter() + 60.0, stats=st))
    assert seen == [expect], seen
    assert st.milp_solves > 0, "the pump made no MILP projection (section 6)"
    for p in pts:
        assert verify_point(m, p).ok


@pytest.mark.requires_highs
def test_highs_projection_runs_no_presolve_free_cross_solve(monkeypatch):
    """The projection uses only the point, so ``milp_highs``' #1634 bound cross-check
    (a second, presolve-free solve) must not run: it doubled each projection's cost and
    was where highspy segfaulted (``test_1858_disjunct_rhs`` seed 41, hull)."""
    pytest.importorskip("highspy")
    import discopt.solvers.milp_highs as MH

    def boom(*a, **k):
        raise AssertionError("the projection ran the presolve-free cross-solve")

    monkeypatch.setattr(MH, "_cross_check_presolve", boom)
    monkeypatch.setattr(MH, "_recover_from_error", boom)
    st = _pump(monkeypatch, "1", engine="highs")
    assert set(st.milp_engines) == {"highs"}, st.milp_engines
