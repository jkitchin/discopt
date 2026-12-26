"""#2892: two causes of ending with no feasible point where SCIP proves optimality.

* The native spatial kernel searched in pure best-bound order. On a model whose bound
  climbs slowly no box got narrow enough for its LP point to be McCormick-tight, so
  the tree never met a point it could accept (MINLPLib ``wastewater05m2``/``15m2``).
  ``DISCOPT_KERNEL_PLUNGE`` makes it follow one child while the gap is wide.
* The convex kernel's "would the convex-MINLP route take this model" probe ran outside
  the solve's deep-recursion scope. A row with a long sum raised ``RecursionError`` in
  it, which reads as "not proven convex", and the kernel then kept the whole time limit
  on a model the route solves (MINLPLib ``ibs2``).
"""

from __future__ import annotations

import pathlib

import discopt.modeling as dm
import pytest
from discopt import _rust
from discopt import solver as S
from discopt._relax.spatial_producer import build_spatial_kernel_spec
from discopt.modeling import from_nl

_NL = pathlib.Path(__file__).parent / "data" / "issue2892_wastewater05m2.nl"
#: ``=opt=`` in ``minlplib.solu`` (minimize).
_OPT = 229.7008394


def _kernel(max_nodes: int, **plunge):
    spec = build_spatial_kernel_spec(from_nl(str(_NL)))
    assert spec is not None, "the fixture must be a native-kernel model"
    spec = {k: v for k, v in spec.items() if not k.startswith("meta_")}
    return _rust.solve_spatial_tree_py(
        **spec,
        max_nodes=max_nodes,
        warm_start_children=True,
        undecided_unpropagated_retry=True,
        node_lp_slack_retry=True,
        **S._kernel_spatial_branching_kwargs(),
        **plunge,
    )


def test_plunging_meets_a_point_best_bound_order_does_not():
    """No heuristic and no seed: the only points are the tree's own LP points."""
    off = _kernel(600)
    on = _kernel(600, **S._KERNEL_PLUNGE_KWARGS)
    assert off["node_count"] == on["node_count"] == 600
    assert off["incumbent"] is None
    assert on["incumbent"] is not None
    assert on["incumbent"] >= _OPT - 1e-4
    # Order only: both stopped searches still bound the optimum from below.
    assert off["bound"] <= _OPT and on["bound"] <= _OPT


@pytest.mark.usefixtures("other_routes")
def test_flag_default_on_and_opt_out(monkeypatch):
    seen: list[dict] = []
    real = _rust.solve_spatial_tree_py

    def spy(**kw):
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(_rust, "solve_spatial_tree_py", spy)

    def solve():
        seen.clear()
        m = dm.Model("p")
        x = m.continuous("x", shape=(2,), lb=-2, ub=2)
        m.subject_to(x[0] * x[1] >= 1)
        m.subject_to(x[0] + x[1] <= 2.5)
        m.minimize(x[0] * x[1] - x[0] + 0.3 * x[1] ** 3)
        r = m.solve(time_limit=30)
        assert (r.algorithm_route or "").startswith("native-spatial"), r.algorithm_route
        return r

    monkeypatch.delenv("DISCOPT_KERNEL_PLUNGE", raising=False)
    on = solve()
    assert any(kw.get("plunge") == "narrower" for kw in seen)
    monkeypatch.setenv("DISCOPT_KERNEL_PLUNGE", "0")
    off = solve()
    assert seen and not any("plunge" in kw for kw in seen)
    assert on.status == off.status == "optimal"
    assert on.objective == pytest.approx(off.objective, abs=1e-3)


@pytest.mark.parametrize(
    "bad",
    [{"plunge": "sideways"}, {"plunge_min_gap": float("nan")}, {"plunge_max_quot": -1.0}],
)
def test_bad_plunge_settings_are_refused(bad):
    with pytest.raises(ValueError, match="plunge"):
        _kernel(1, **bad)


def test_route_probe_gets_the_deep_recursion_headroom():
    """A kernel-eligible convex MINLP with one 1500-term row is deferred to the route.

    Before the fix the probe caught ``RecursionError`` and answered ``None``."""
    from discopt.solvers import _convex_kernel as ck

    n = 1500
    m = dm.Model("deep_row")
    x = m.continuous("x", shape=(n,), lb=0, ub=4)
    y = m.binary("y")
    row = 2.0 * y
    for i in range(n):
        row = row + (1.0 + i % 3) * x[i]
    m.minimize(y + x[0])
    m.subject_to(row <= 9 * n)
    m.subject_to(x[0] + 2 * y >= 1)
    m.subject_to(dm.exp(x[1] - x[0]) + y <= 3)
    assert ck.build_convex_spec(m) is not None, "the model must be kernel-eligible"
    reason = S._convex_route_preempts_kernel(m, {}, time_limit=60)
    assert reason is not None and reason.startswith("mip-nlp/"), reason
