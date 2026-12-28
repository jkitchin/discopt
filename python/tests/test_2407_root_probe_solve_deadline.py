"""#2407: root-setup ``solve_at_node`` calls are capped at the solve's own end.

``MccormickLPRelaxer.solve_at_node`` anchors its ``time_limit`` AFTER the cold
build, and clamps the anchor to ``solve_deadline`` only when one is passed (#1989).
The node loops passed it; the root McCormick probe, both root cut-pool captures,
the root-fixpoint repool and the fallback's separated candidate did not. Under
``deterministic=True`` the probe's grant is the whole role-1 remainder at entry, so
a build that outlived the solve handed the LPs a fresh grant past ``time_limit``
(the issue measured an LP entered at 30.08 s of a 30 s solve with 13.6 s).

That the cap works once passed is pinned by
``test_1989_node_retry_deadline.test_solve_deadline_caps_the_post_build_grant``;
these tests pin that the callers pass it.
"""

from __future__ import annotations

import ast
import os
import sys
import time
from pathlib import Path

import discopt._relax.mccormick_lp as mlp
import pytest
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.usefixtures("python_routes")

DATA = os.path.join(os.path.dirname(__file__), "data", "minlplib_nl")
PKG = Path(mlp.__file__).resolve().parents[1]

#: Call sites allowed to omit ``solve_deadline``, with the reason. Keyed by
#: package-relative path; the value is the number of such calls in that file.
_EXEMPT = {
    # ``_root_lp_bound`` passes no ``time_limit`` at all, so there is no post-build
    # re-anchor to cap; it is a convergence probe the solver runs with
    # ``measure_bound=False``, i.e. never on the solve path.
    "_relax/root_reduce.py": 1,
}


def _solve_at_node_calls(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "solve_at_node"
        ):
            yield node


def test_every_solve_at_node_call_passes_solve_deadline():
    missing: dict[str, list[int]] = {}
    n_calls = 0
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        for call in _solve_at_node_calls(path):
            n_calls += 1
            if not any(kw.arg == "solve_deadline" for kw in call.keywords):
                missing.setdefault(rel, []).append(call.lineno)
    # CLAUDE.md §6: the scan must have seen the call sites it polices.
    assert n_calls >= 10, n_calls
    offenders = {rel: lines for rel, lines in missing.items() if len(lines) != _EXEMPT.get(rel, 0)}
    assert not offenders, (
        "solve_at_node calls without solve_deadline= (its time_limit is re-anchored "
        f"after the cold build and can outlive the solve, #2407): {offenders}"
    )


@pytest.mark.parametrize("deterministic", [True, False])
def test_root_probe_is_capped_at_the_solve_end(monkeypatch, deterministic):
    """End to end on ``ex7_3_1``, which runs the root probe and the node loop."""
    # The #2610 open-box kernel route solves this model before either runs.
    monkeypatch.setenv("DISCOPT_KERNEL_SUBLEVEL_BOX", "0")
    real = mlp.MccormickLPRelaxer.solve_at_node
    calls: list[tuple[int, float | None]] = []

    def spy(self, node_lb, node_ub, time_limit=None, **kw):
        caller = sys._getframe(1)
        if caller.f_code.co_filename.endswith(os.path.join("discopt", "solver.py")):
            calls.append((caller.f_lineno, kw.get("solve_deadline")))
        return real(self, node_lb, node_ub, time_limit, **kw)

    monkeypatch.setattr(mlp.MccormickLPRelaxer, "solve_at_node", spy)
    time_limit = 20.0
    t0 = time.perf_counter()
    m = from_nl(os.path.join(DATA, "ex7_3_1.nl"))
    m.solve(deterministic=deterministic, time_limit=time_limit, threads=1)
    t1 = time.perf_counter()

    assert calls, "the solve never reached solve_at_node (CLAUDE.md §6)"
    sites = {line for line, _ in calls}
    assert len(sites) >= 2, f"expected the root probe and a node loop, saw lines {sites}"
    for line, deadline in calls:
        assert deadline is not None, f"solver.py:{line} passed no solve_deadline"
        # The solve's own end: its clock starts after this test's ``t0``.
        assert t0 < deadline <= t1 + time_limit, (line, deadline - t0)
