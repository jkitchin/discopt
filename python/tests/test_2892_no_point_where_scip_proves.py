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

_NL = pathlib.Path(__file__).parent / "data" / "issue2892_wastewater05m2.nl"
#: ``=opt=`` in ``minlplib.solu`` (minimize).
_OPT = 229.7008394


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
