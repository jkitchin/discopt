"""#2956: a POUNCE node wave never starts, or is granted time, past the solve deadline.

``solve_model`` (and ``_solve_nlp_bb``) read the remaining time at the top of the
iteration, prepare the nodes, then hand that stale, floored allowance to
``_solve_batch_pounce``, which added it to a fresh clock reading. When node
preparation ate the rest of the budget, the wave's deadline still lay one whole
allowance in the future, so ``pounce.solve_nlp_batch`` started after expiry with a
multi-second ``max_wall_time`` (reported: 52.7 ms past expiry with 3.65 s granted).

The fix passes the live absolute solve deadline in and caps the wave with it; the
serial fallback and the convex polish re-solve honour the same cap.

Deterministic: the clock is a test clock (``solver.time`` with a ``perf_counter``
offset), advanced past the deadline at entry to the first node wave, which is what
an expensive preparation step does.
"""

from __future__ import annotations

import time as _real_time

import discopt.solver as S
import numpy as np
import pytest

pounce = pytest.importorskip("pounce")

_SENTINEL = 1e29


class _Clock:
    """``time`` with a ``perf_counter`` that can be pushed forward."""

    def __init__(self):
        self.offset = 0.0

    def perf_counter(self):
        return _real_time.perf_counter() + self.offset

    def __getattr__(self, name):
        return getattr(_real_time, name)


def _spatial_model():
    """The reporter's model: 51 continuous variables, nonconvex objective."""
    import discopt.modeling as dm

    m = dm.Model("i2956")
    x = [m.continuous(f"x{i}", lb=0, ub=1) for i in range(51)]
    m.minimize(-sum(x[i] * x[i - 1] for i in range(51)))
    m.subject_to(sum(x) <= 25.5)
    return m


def test_spatial_wave_does_not_start_after_preparation_spends_the_budget(
    monkeypatch, python_routes
):
    """End to end through ``solve_model``'s batch branch (Python spatial path)."""
    monkeypatch.setenv("DISCOPT_NATIVE_SPATIAL_KERNEL", "0")
    clock = _Clock()
    monkeypatch.setattr(S, "time", clock)

    state = {"in_first_wave": False, "fired": 0, "jump_at": None}
    late_starts: list[tuple[float, float]] = []
    late_deadlines: list[float] = []

    real_wave = S._solve_batch_pounce

    def wave(*a, **kw):
        if state["fired"]:
            return real_wave(*a, **kw)
        # Node preparation ran over: the solve deadline is now long past.
        state["fired"] += 1
        clock.offset += 1.0e6
        state["jump_at"] = clock.perf_counter()
        state["in_first_wave"] = True
        try:
            return real_wave(*a, **kw)
        finally:
            state["in_first_wave"] = False

    real_by_deadline = S._solve_nlp_batch_by_deadline

    def by_deadline(fn, problems, x0s, options, deadline, **kw):
        if state["in_first_wave"] and deadline > state["jump_at"]:
            late_deadlines.append(deadline - state["jump_at"])
        return real_by_deadline(fn, problems, x0s, options, deadline, **kw)

    real_batch = pounce.solve_nlp_batch

    def batch(problems, *a, **kw):
        if state["in_first_wave"]:
            late_starts.append(
                (clock.perf_counter() - state["jump_at"], kw["options"]["max_wall_time"])
            )
        return real_batch(problems, *a, **kw)

    monkeypatch.setattr(S, "_solve_batch_pounce", wave)
    monkeypatch.setattr(S, "_solve_nlp_batch_by_deadline", by_deadline)
    monkeypatch.setattr(pounce, "solve_nlp_batch", batch)

    _spatial_model().solve(time_limit=10, threads=1)

    # Section 6: the probe must have reached a node wave.
    assert state["fired"] == 1, "no POUNCE node wave was reached; the probe measured nothing"
    assert not late_deadlines, (
        f"wave deadline {late_deadlines[0]:.3f} s past a clock already beyond the solve deadline"
    )
    assert not late_starts, (
        "pounce.solve_nlp_batch started after the solve deadline "
        f"(at +{late_starts[0][0]:.4f} s, max_wall_time={late_starts[0][1]:.3f} s)"
    )


def _evaluator():
    import discopt.modeling as dm
    from discopt.solvers.nlp_ipopt import _infer_constraint_bounds

    m = dm.Model("i2956_unit")
    x = m.continuous("x", lb=-5, ub=5)
    y = m.continuous("y", lb=-5, ub=5)
    m.minimize((x - 1) ** 2 + (y - 2) ** 2 + x * y)
    m.subject_to(x + y >= 1)
    ev = S._make_evaluator(m)
    cl, cu = _infer_constraint_bounds(ev)
    return ev, list(zip(cl.tolist(), cu.tolist()))


def _wave(ev, cb, n, solve_deadline, convex=False):
    excl = np.zeros(n, dtype=bool)
    out = S._solve_batch_pounce(
        ev,
        [[-5.0, -5.0]] * n,
        [[5.0, 5.0]] * n,
        list(range(n)),
        ev.n_variables,
        cb,
        {"max_iter": 200, "max_wall_time": 30.0},
        convex=convex,
        excl_out=excl,
        solve_deadline=solve_deadline,
    )
    return out, excl


def _raise_batch(*a, **kw):
    raise RuntimeError("forced whole-batch failure (#2956 test)")


def test_wave_deadline_is_capped_by_the_solve_deadline(monkeypatch):
    ev, cb = _evaluator()
    seen: list[float] = []
    real = S._solve_nlp_batch_by_deadline

    def rec(fn, problems, x0s, options, deadline, **kw):
        seen.append(deadline)
        return real(fn, problems, x0s, options, deadline, **kw)

    monkeypatch.setattr(S, "_solve_nlp_batch_by_deadline", rec)
    solve_deadline = _real_time.perf_counter() + 5.0
    (_, lbs, _, _, _), _ = _wave(ev, cb, 2, solve_deadline)
    assert len(seen) == 1
    assert seen[0] <= solve_deadline
    assert np.all(lbs < _SENTINEL), "an unexpired wave must still solve its nodes"


def test_serial_fallback_starts_nothing_after_the_deadline(monkeypatch):
    ev, cb = _evaluator()
    monkeypatch.setattr(S, "_solve_nlp_batch_by_deadline", _raise_batch)
    calls: list[float] = []

    def node(*a, **kw):
        calls.append(a[5]["max_wall_time"])
        raise AssertionError("serial node NLP started after the solve deadline")

    monkeypatch.setattr(S, "_solve_node_nlp_pounce", node)
    (ids, lbs, sols, feas, trusted), excl = _wave(ev, cb, 3, _real_time.perf_counter() - 1.0)
    assert calls == []
    # Skipped nodes: what an unstarted wave instance reports, never an exclusion.
    assert np.all(lbs >= _SENTINEL)
    assert not excl.any()
    assert not feas.any()
    assert np.all(np.isfinite(sols)) and np.all(sols >= -5.0) and np.all(sols <= 5.0)
    assert list(ids) == [0, 1, 2]


def test_serial_fallback_grant_is_what_is_left(monkeypatch):
    ev, cb = _evaluator()
    monkeypatch.setattr(S, "_solve_nlp_batch_by_deadline", _raise_batch)
    real_node = S._solve_node_nlp_pounce
    grants: list[float] = []

    def node(*a, **kw):
        grants.append(a[5]["max_wall_time"])
        return real_node(*a, **kw)

    monkeypatch.setattr(S, "_solve_node_nlp_pounce", node)
    solve_deadline = _real_time.perf_counter() + 2.0
    (_, lbs, _, _, _), _ = _wave(ev, cb, 2, solve_deadline)
    assert len(grants) == 2
    # The caller offered 30 s; only what is left of the 2 s deadline may be granted.
    assert all(0.0 < g <= 2.0 for g in grants), grants
    assert np.all(lbs < _SENTINEL)


def test_every_batch_pounce_call_site_passes_the_solve_deadline():
    """Both orchestrator callers (``solve_model``, ``_solve_nlp_bb``) cap their waves.

    Structural, like the C-47 call-site guard: the end-to-end test above drives only
    ``solve_model``'s branch, and a site that omits the keyword silently restores
    the uncapped ``now + max_wall_time`` deadline.
    """
    import ast
    from pathlib import Path

    tree = ast.parse(Path(S.__file__).read_text())
    sites = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_solve_batch_pounce"
    ]
    assert len(sites) >= 2, f"expected the two orchestrator call sites, found {len(sites)}"
    unwired = [n.lineno for n in sites if not any(k.arg == "solve_deadline" for k in n.keywords)]
    assert not unwired, f"_solve_batch_pounce call sites without solve_deadline: {unwired}"
