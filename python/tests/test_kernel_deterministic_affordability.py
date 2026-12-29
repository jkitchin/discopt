"""``solve(deterministic=True)`` reaches the native kernel's one wall-clock decision.

The kernel's reliability pass (``SpatialTreeConfig::pseudocost_reliability``) ran only
when ~128 more nodes (512 until #2911) fit in the time left, measured on the wall clock.
That made the branching order, and so a node-capped bound, a function of machine speed
even under ``deterministic=True``: tspn10 at ``max_nodes=300`` returned three different
bounds in three identical runs, on unmodified main as well, and three identical ones once
the test always passed. ``deterministic`` now reaches the kernel and makes the pass
unconditional; the solve's ``time_limit`` still stops the search.
"""

from __future__ import annotations

import time

import discopt._rust as _rust
import discopt.modeling as dm
import pytest

_TIMING_KEYS = ("time_limit_s", "bound_time_extension_s", "incumbent_time_extension_s")


def _model() -> dm.Model:
    m = dm.Model("kernel_det")
    n = 6
    y = [m.integer(f"y{i}", lb=0, ub=7) for i in range(n)]
    x = [m.continuous(f"x{i}", lb=-3, ub=4) for i in range(n)]
    m.minimize(
        sum(x[i] * y[i] - 0.37 * (i + 1) * y[i] + 0.5 * x[i] * x[(i + 1) % n] for i in range(n))
    )
    m.subject_to(sum(y) <= 17.5)
    m.subject_to(sum(x[i] * y[(i + 2) % n] for i in range(n)) >= -9.3)
    return m


def _capture_main_calls(monkeypatch, deterministic: bool) -> list[dict]:
    """Solve the model and return the kwargs of every kernel call that branches by
    pseudocost with reliability (the main search)."""
    orig = _rust.solve_spatial_tree_py
    calls: list[dict] = []

    def spy(**kw):
        if kw.get("pseudocost_reliability"):
            calls.append({k: v for k, v in kw.items() if not callable(v)})
        return orig(**kw)

    monkeypatch.setattr(_rust, "solve_spatial_tree_py", spy)
    res = _model().solve(time_limit=60, deterministic=deterministic)
    monkeypatch.setattr(_rust, "solve_spatial_tree_py", orig)
    assert "native-spatial" in str(res.algorithm_route), res.algorithm_route
    assert calls, "the main kernel search never ran with the reliability pass"
    return calls


@pytest.mark.usefixtures("other_routes")
def test_deterministic_is_handed_to_the_kernel(monkeypatch):
    det = _capture_main_calls(monkeypatch, deterministic=True)
    assert all(c.get("deterministic") is True for c in det)
    free = _capture_main_calls(monkeypatch, deterministic=False)
    assert all("deterministic" not in c for c in free)


@pytest.mark.usefixtures("other_routes")
def test_reliability_pass_does_not_read_the_clock_under_deterministic(monkeypatch):
    spec = _capture_main_calls(monkeypatch, deterministic=True)[0]
    for k in (*_TIMING_KEYS, "max_nodes", "deterministic"):
        spec.pop(k, None)
    # The limit below is a multiple of the reference's wall time, and the affordability
    # test leaves the root cut loop's time out (#2904). With the loop in the reference the
    # limit would be long against the nodes and the clock would not bind.
    spec["mip_cut_rounds_root"] = 0
    n_nodes = 5

    def key(r):
        return (r["node_count"], r["n_lp_solves"], r["bound"])

    _rust.solve_spatial_tree_py(**spec, max_nodes=n_nodes)  # warm-up, untimed
    t0 = time.perf_counter()
    ref = _rust.solve_spatial_tree_py(**spec, max_nodes=n_nodes)  # no deadline
    t_ref = time.perf_counter() - t0
    # A limit 8x the whole reference search: it never binds, but at node i the
    # affordability test asks for 128 * (elapsed / i) <= time left, which fails at an
    # even pace for every i < ~16 -- so the wall-clock test skips the pass on all 5 nodes.
    limit = 8.0 * t_ref
    clocked = _rust.solve_spatial_tree_py(
        **spec, max_nodes=n_nodes, time_limit_s=limit, deterministic=False
    )
    det = _rust.solve_spatial_tree_py(
        **spec, max_nodes=n_nodes, time_limit_s=limit, deterministic=True
    )
    assert ref["node_count"] == n_nodes
    # The probe fired: at this limit the clock does change the search.
    assert key(clocked) != key(ref), key(ref)
    # Under deterministic the search is the unlimited one, bit for bit.
    assert key(det) == key(ref)
