"""#2491: the LP-guided dive heuristic (``heuristics.lp_dive``, ``discopt._lp_dive``)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from discopt import Model, heuristics
from discopt.validation.feasibility import verify_point

pytestmark = pytest.mark.requires_highs


def _model() -> Model:
    """``x * x == y`` with ``y`` integer in ``[3, 10]``, ``x <= 2.5``, a binary ``z``:
    feasible integers 3..6 (interior to ``y``'s box)."""
    m = Model("lp_dive_small")
    x = m.continuous("x", lb=0.0, ub=2.5)
    y = m.integer("y", lb=3, ub=10)
    z = m.binary("z")
    m.subject_to(x * x == y)
    m.subject_to(x + z <= 3.0)
    m.minimize((x - 2.2) ** 2 + z)
    return m


def test_registered_and_default_off():
    from discopt.solver_tuning import DEFAULT_OFF_HEURISTICS, HEURISTIC_KEYS, SolverTuning

    assert "lp_dive" in heuristics.available()
    assert "lp_dive" in HEURISTIC_KEYS
    assert "lp_dive" in DEFAULT_OFF_HEURISTICS
    assert not SolverTuning().heuristic_runs("lp_dive")
    assert SolverTuning().with_heuristics({"lp_dive": True}).heuristic_runs("lp_dive")


def test_finds_a_verified_point_and_restores_bounds():
    m = _model()
    before = [(np.array(v.lb, copy=True), np.array(v.ub, copy=True)) for v in m._variables]
    r = heuristics.lp_dive(m, time_limit=20.0)
    assert r.status == "found", (r.reason, r.stats)
    assert r.verified and r.x_flat is not None
    assert verify_point(m, r.x_flat, with_objective=True).ok
    assert r.stats["nodes"] >= 1 and r.stats["completions"] >= 1
    for (lb0, ub0), v in zip(before, m._variables):
        np.testing.assert_array_equal(lb0, np.asarray(v.lb))
        np.testing.assert_array_equal(ub0, np.asarray(v.ub))


def test_infeasible_model_returns_no_point():
    m = Model("lp_dive_infeasible")
    x = m.continuous("x", lb=0.0, ub=1.0)
    y = m.integer("y", lb=0, ub=3)
    m.subject_to(x * x >= y + 2.0)
    m.minimize(x)
    r = heuristics.lp_dive(m, time_limit=10.0)
    assert r.status in ("not_found", "time_limit") and r.x_flat is None


def test_needs_a_time_limit():
    r = heuristics.lp_dive(_model())
    assert r.status == "declined" and "time_limit" in r.reason


@pytest.mark.parametrize("on", [False, True])
def test_solve_runs_it_only_when_on_and_the_phase_found_nothing(on, monkeypatch):
    """``Model.solve`` calls ``lp_dive`` only under ``DISCOPT_HEUR_LP_DIVE=on`` and
    only when the heuristics-first phase returned no point."""
    import discopt.solver as S

    calls = []
    real = heuristics.lp_dive

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(heuristics, "lp_dive", spy)
    monkeypatch.setattr(S, "_heur_first_point", lambda *a, **k: None)
    # The #2471 early-primal pass finds this model's point first, and the
    # heuristics-first block (where lp_dive hooks in) is skipped when it does.
    monkeypatch.setenv("DISCOPT_HEUR_EARLY_PRIMAL", "off")
    if on:
        monkeypatch.setenv("DISCOPT_HEUR_LP_DIVE", "on")
    else:
        monkeypatch.delenv("DISCOPT_HEUR_LP_DIVE", raising=False)
    r = _model().solve(time_limit=20.0)
    assert bool(calls) is on
    assert r.objective is not None


def test_failed_assignment_keeps_the_rest_of_its_box():
    """A failed integral leaf must not discard the other assignments in its box: the
    dive used to drop the node and report "search exhausted" on gastrans582_warm15_95,
    whose reference point was inside the box (section 147.12)."""
    import time

    from discopt import _lp_dive

    # The root LP is integral (y = 0), so a dropped root ends the search.
    m = Model("lp_dive_integral_root")
    x = m.continuous("x", lb=0.0, ub=3.0)
    y = m.integer("y", lb=0, ub=5)
    m.subject_to(x * x == y)
    m.minimize(y)
    seen = []

    def complete(lo, hi, x_lp):
        seen.append(int(round(lo[1])))
        if len(seen) == 1:
            return None  # reject the first assignment the dive reaches
        return np.clip(x_lp, lo, hi)

    stats: dict = {}
    pt = _lp_dive.search(m, time.perf_counter() + 30.0, complete, threads=1, stats=stats)
    assert pt is not None, stats
    assert len(seen) == 2 and seen[0] != seen[1], seen


def test_branch_integral_children_cover_the_box():
    from discopt._lp_dive import _branch_integral

    lo, hi = np.array([0.0, 0.0, 3.0]), np.array([1.0, 1.0, 10.0])
    ints = np.array([1, 2])
    stack: list = []
    _branch_integral(stack, lo, hi, None, ints, np.array([False, True]), np.array([1.0, 5.0]))
    boxes = sorted((float(a[2]), float(b[2])) for a, b, _ in stack)
    assert boxes == [(3.0, 4.0), (5.0, 5.0), (6.0, 10.0)]
    # The child that moves the integer off its failed value is explored first.
    assert stack[-1][0][2] == 6.0


def _kernel_engine(m):
    import highspy
    from discopt._lp_dive import _KernelNodeLP, make_node_lp
    from discopt._relax.model_utils import flat_variable_bounds

    lb, ub = flat_variable_bounds(m)
    stats: dict = {}
    eng = make_node_lp(m, highspy, np.asarray(lb, float), np.asarray(ub, float), stats)
    assert isinstance(eng, _KernelNodeLP), stats
    return eng


def test_kernel_node_lp_is_the_kernels_lp():
    """``SpatialNodeLp.assemble`` solved on HiGHS reaches the optimum the kernel's own
    node solve reports on the same box (the same polytope, another engine)."""
    import inspect

    from discopt import _rust
    from discopt._relax.spatial_producer import build_spatial_kernel_spec

    m = _model()
    eng = _kernel_engine(m)
    spec = build_spatial_kernel_spec(m)
    keys = set(inspect.signature(_rust.solve_spatial_node_py).parameters)
    lo, hi = eng.lo0.copy(), eng.hi0.copy()
    hi[0] = 2.0  # a sub-box, so the envelopes are regenerated
    ref = _rust.solve_spatial_node_py(
        **{k: v for k, v in spec.items() if k in keys},
        lo=lo,
        hi=hi,
        cut_ptr=np.zeros(1, np.int64),
        cut_cols=np.zeros(0, np.int64),
        cut_coeffs=np.zeros(0),
        cut_rhs=np.zeros(0),
    )
    st, x, _ = eng.solve(lo, hi, None, float("inf"))
    assert st == "optimal" and str(ref["status"]).lower().endswith("optimal")
    assert abs(float(eng.c @ x) - float(ref["obj"])) <= 1e-7 * (1 + abs(ref["obj"]))


def test_refute_box_refutes_only_an_empty_box():
    import time

    from discopt._lp_dive import refute_box

    m = Model("refute")
    x = m.continuous("x", lb=-3.0, ub=3.0)
    y = m.integer("y", lb=0, ub=9)
    m.subject_to(x * x == y + 0.5)  # y = 9 needs |x| = 2.9; y = 8.5 is not integral
    m.minimize(x)
    eng = _kernel_engine(m)

    def box(yv, xlo):
        lo, hi = eng.lo0.copy(), eng.hi0.copy()
        lo[1] = hi[1] = yv
        lo[0] = xlo
        return lo, hi

    dl = time.perf_counter() + 30.0
    # x in [2.95, 3]: x*x >= 8.70 > 0.5 + 8 = 8.5, so y = 8 has no point there.
    verdict, _, n = refute_box(eng, *box(8, 2.95), dl, 200)
    assert verdict == "refuted", (verdict, n)
    # y = 8 with x free: x = +-sqrt(8.5) is feasible, so it must not be refuted.
    verdict, _, n = refute_box(eng, *box(8, -3.0), dl, 200)
    assert verdict != "refuted", (verdict, n)


def test_dive_uses_the_kernel_engine_when_the_producer_takes_the_model(monkeypatch):
    r = heuristics.lp_dive(_model(), time_limit=20.0)
    assert r.stats.get("engine") == "kernel", r.stats
    monkeypatch.setenv("DISCOPT_LP_DIVE_KERNEL", "0")
    r = heuristics.lp_dive(_model(), time_limit=20.0)
    assert r.stats.get("engine") == "python", r.stats


def test_kernel_propagation_includes_the_dag_fbbt():
    """The kernel engine runs the model's DAG FBBT on the original columns before its
    lifted pass, so its bounds there are never looser than the DAG FBBT's alone."""
    from discopt._repr_cache import readonly_model_repr

    m = _model()
    eng = _kernel_engine(m)
    lo, hi = eng.lo0.copy(), eng.hi0.copy()
    hi[0] = 2.0  # x <= 2 forces y = x*x <= 4, so y in [3, 4]
    out = eng.propagate(lo, hi)
    assert out is not None
    dag = readonly_model_repr(m).propagate_box(lo[:3].copy(), hi[:3].copy())
    n0 = eng.n_orig
    assert np.all(out[0][:n0] >= np.asarray(dag[0]) - 1e-9)
    assert np.all(out[1][:n0] <= np.asarray(dag[1]) + 1e-9)
    assert out[1][1] <= 4.0 + 1e-9


def _verify_calls_on(monkeypatch, delay: float = 0.0):
    """Patch ``verify_point`` to log (and optionally delay) every call."""
    import time

    import discopt.validation.feasibility as F

    real = F.verify_point
    calls: list = []

    def spy(model, x, *a, **k):
        if delay:
            time.sleep(delay)
        calls.append(np.array(x, dtype=np.float64, copy=True))
        return real(model, x, *a, **k)

    monkeypatch.setattr(F, "verify_point", spy)
    return calls


def test_the_found_point_is_verified_once(monkeypatch):
    """The completion verifies its point on the declared model and the result is
    reused: verifying it again at the end cost a second ``verify_point`` (0.06 s on
    gastrans582_mild11, run after the deadline when the find was late)."""
    calls = _verify_calls_on(monkeypatch)
    r = heuristics.lp_dive(_model(), time_limit=20.0)
    assert r.status == "found", (r.reason, r.stats)
    same = [c for c in calls if c.shape == r.x_flat.shape and np.allclose(c, r.x_flat)]
    assert len(same) == 1, len(same)


def test_a_late_completion_leaves_time_to_verify(monkeypatch):
    """A completion NLP that runs to its cap must still leave the verification its
    measured time before the deadline. Measured on gastrans582_mild11 at 30 s: the
    NLP returned at 30.25 s and two verifications took the heuristic to 30.46 s."""
    import time

    from discopt import heuristics as H

    delay = 0.4
    _verify_calls_on(monkeypatch, delay=delay)
    real_backend = H._backend
    caps: list = []

    def slow_backend(options):
        be = real_backend(options)

        def call(ev, x0, options=None, **k):
            out = be(ev, x0, options=options, **k)
            cap = float((options or {}).get("max_wall_time", 0.0))
            caps.append(cap)
            time.sleep(cap)  # an NLP that uses its whole cap
            return out

        return call

    monkeypatch.setattr(H, "_backend", slow_backend)
    limit = 6.0
    t0 = time.perf_counter()
    r = H.lp_dive(_model(), time_limit=limit)
    wall = time.perf_counter() - t0
    assert caps, "no completion NLP ran"
    assert r.status == "found", (r.reason, r.stats)
    assert wall <= limit + 0.3, (wall, caps)


def test_propagate_box_time_limit_returns_a_box_inside_the_input():
    """``propagate_box(..., time_limit_ms)`` (#2491): a limited call still returns a
    valid box (never a refusal on account of the limit); unlimited is unchanged."""
    from discopt import _lp_dive
    from discopt._repr_cache import readonly_model_repr
    from discopt.heuristics import _box

    m = _model()
    rep = readonly_model_repr(m)
    lb, ub = (np.asarray(a, dtype=np.float64) for a in _box(m))
    full = rep.propagate_box(lb.copy(), ub.copy())
    same = rep.propagate_box(lb.copy(), ub.copy(), None)
    assert full is not None and same is not None
    assert np.array_equal(full[0], same[0]) and np.array_equal(full[1], same[1])
    lim = rep.propagate_box(lb.copy(), ub.copy(), 1)
    assert lim is not None
    assert np.all(np.asarray(lim[0]) >= lb) and np.all(np.asarray(lim[1]) <= ub)
    assert _lp_dive._ms_left(None) is None
    assert _lp_dive._ms_left(0.0) == 1  # a deadline long past still gets 1 ms


def test_kernel_spec_build_gets_the_dive_deadline(monkeypatch):
    """The producer's relaxation builds are bounded by the dive's deadline (#2491):
    without it the spec took 51.2 s inside a 20 s ``lp_dive`` on routingdelay_bigm."""
    pytest.importorskip("highspy")
    import discopt._relax.spatial_producer as SP

    seen = []

    def spy(model, bounds=None, deadline=None):
        seen.append(deadline)
        return None  # declined, as a build stopped at its deadline is

    monkeypatch.setattr(SP, "build_spatial_kernel_spec", spy)
    m = _model()
    t = time.perf_counter()
    heuristics.lp_dive(m, time_limit=5.0)
    assert len(seen) == 1 and seen[0] is not None
    assert t < seen[0] <= t + 5.0 + 0.5


def test_node_lps_survive_an_earlier_highs_solve():
    """HiGHS's thread scheduler is process-wide: a ``Highs`` set to ``threads=1``
    after a default solve has started it returns kError on every ``run``, and each
    node LP was dropped as ``unknown`` (#2491). A fresh process, so that the earlier
    solve is the first one, whatever ran before this test."""
    pytest.importorskip("highspy")
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import highspy, numpy as np, sys
        sys.path.insert(0, sys.argv[1])
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = 1, 0
        lp.col_cost_ = np.array([1.0])
        lp.col_lower_, lp.col_upper_ = np.array([0.0]), np.array([1.0])
        lp.integrality_ = [highspy.HighsVarType.kInteger]
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.passModel(lp)
        assert h.run() == highspy.HighsStatus.kOk
        import test_2491_lp_dive as T
        from discopt import heuristics
        r = heuristics.lp_dive(T._model(), time_limit=20.0)
        assert r.status == "found", (r.reason, r.stats)
        assert not r.stats.get("lp_other_status"), r.stats
        print("OK")
        """
    )
    import os

    out = subprocess.run(
        [sys.executable, "-c", code, os.path.dirname(__file__)],
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert out.returncode == 0 and "OK" in out.stdout, out.stderr[-2000:]


def _spy_backend(monkeypatch, rewrite=None):
    """Wrap the completion backend: log each start point, optionally rewrite the result."""
    import dataclasses

    from discopt import heuristics as H

    real_backend = H._backend
    starts: list = []

    def wrapped(options):
        be = real_backend(options)

        def call(ev, x0, options=None, **k):
            starts.append(np.array(x0, dtype=np.float64, copy=True))
            out = be(ev, x0, options=options, **k)
            return out if rewrite is None or out is None else dataclasses.replace(out, **rewrite)

        return call

    monkeypatch.setattr(H, "_backend", wrapped)
    return starts


def _slack_model() -> Model:
    """A completion box that is not a point once ``y`` is fixed: ``x + w == y + 0.5``
    leaves ``x`` and ``w`` a segment, so the LP point and the midpoint differ."""
    m = Model("lp_dive_slack")
    x = m.continuous("x", lb=0.0, ub=10.0)
    w = m.continuous("w", lb=0.0, ub=10.0)
    y = m.integer("y", lb=1, ub=4)
    m.subject_to(x + w == y + 0.5)
    m.subject_to(x * x <= 2.0 * y)
    m.minimize((x - 3.0) ** 2 + w + y)
    return m


def test_completion_starts_from_the_node_lp_point(monkeypatch):
    """The completion NLP starts at the node's LP point clipped to its box, not the
    box midpoint. On the 16 gastrans582 assignments SCIP proves feasible this took
    the completions from 61 s to 44 s in total, slowest 15 s to 10 s (#2491)."""
    from discopt import _lp_dive

    seen: list = []
    real_search = _lp_dive.search

    def search(model, deadline, complete, **k):
        def logged(lo, hi, x_lp):
            seen.append((np.array(lo), np.array(hi), np.array(x_lp, dtype=np.float64)))
            return complete(lo, hi, x_lp)

        return real_search(model, deadline, logged, **k)

    monkeypatch.setattr(_lp_dive, "search", search)
    starts = _spy_backend(monkeypatch)
    m = _slack_model()
    r = heuristics.lp_dive(m, time_limit=20.0)
    assert r.status == "found", (r.reason, r.stats)
    assert seen and starts
    lo, hi, x_lp = seen[0]
    np.testing.assert_allclose(starts[0], np.clip(x_lp, lo, hi))
    mid = np.clip(heuristics._clipped_midpoint(m), lo, hi)
    assert not np.allclose(starts[0], mid), "the probe needs an LP point off the midpoint"


def test_completion_start_falls_back_to_the_midpoint():
    m = _model()
    lo, hi = heuristics._box(m)
    mid = np.clip(heuristics._clipped_midpoint(m), lo, hi)
    for bad in (None, np.zeros(1), np.full(lo.shape, np.nan)):
        np.testing.assert_array_equal(heuristics._completion_start(m, lo, hi, bad), mid)
    far = hi + 5.0
    np.testing.assert_array_equal(heuristics._completion_start(m, lo, hi, far), hi)


def test_a_capped_completion_iterate_is_verified_and_kept(monkeypatch):
    """A completion NLP its cap stopped returns its iterate; the dive puts it to the
    shared gate instead of discarding it. Here every completion is relabelled
    TIME_LIMIT: before, no completion was accepted; now the verified iterate is."""
    from discopt.solvers import SolveStatus

    _spy_backend(monkeypatch, rewrite={"status": SolveStatus.TIME_LIMIT})
    m = _model()
    r = heuristics.lp_dive(m, time_limit=20.0)
    assert r.status == "found", (r.reason, r.stats)
    assert verify_point(m, r.x_flat, with_objective=True).ok
