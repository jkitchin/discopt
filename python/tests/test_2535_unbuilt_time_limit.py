"""#2535: a pump whose relaxation build its deadline cut reports ``time_limit``.

Both pumps build the McCormick relaxation under ``abort_deadline``; when the deadline
cuts the build they reported ``declined``. The heuristics-first phase's second pass
reruns only heuristics that stopped on time, so a pump whose first-pass cap was too
short for its build never got the longer cap it needed. Measured at ``time_limit=30``,
2 runs per arm, run alternately: crudeoil_lee2_08 found 0/2 -> 2/2 (the pump, in the second
pass), crudeoil_lee4_08 0/2 -> 1/2. A build that fails with time left is still a
decline.
"""

from __future__ import annotations

import time

import discopt.modeling as dm
import pytest
from discopt import heuristics
from discopt._relax import milp_relaxation
from discopt._relax.canonical_expr import RelaxationBuildAborted


def _model():
    m = dm.Model("unbuilt")
    x = m.continuous("x", lb=0.0, ub=4.0)
    z = m.integer("z", lb=0, ub=4)
    m.subject_to(x * x >= z + 0.5)
    m.subject_to(x + z <= 5.0)
    m.minimize((x - 1.0) ** 2 + z)
    return m


def _cut_build(monkeypatch, *, wait: bool):
    """The build raises ``RelaxationBuildAborted``: at its abort deadline (``wait``),
    or at once, with time left."""
    calls = []

    def build(*args, abort_deadline=None, **kwargs):
        calls.append(abort_deadline)
        if wait and abort_deadline is not None:
            time.sleep(max(0.0, abort_deadline - time.perf_counter()) + 0.01)
        raise RelaxationBuildAborted("cut")

    monkeypatch.setattr(milp_relaxation, "build_milp_relaxation", build)
    return calls


@pytest.mark.smoke
@pytest.mark.parametrize("name", ["nonconvex_pump", "lp_feasibility_pump"])
def test_a_build_the_deadline_cut_is_a_time_limit(monkeypatch, name):
    calls = _cut_build(monkeypatch, wait=True)
    r = getattr(heuristics, name)(_model(), time_limit=0.5)
    assert calls, "the relaxation build never ran"
    assert r.status == "time_limit", (r.status, r.reason)
    assert r.x_flat is None


@pytest.mark.smoke
@pytest.mark.parametrize("name", ["nonconvex_pump", "lp_feasibility_pump"])
def test_a_build_that_fails_with_time_left_is_a_decline(monkeypatch, name):
    calls = _cut_build(monkeypatch, wait=False)
    r = getattr(heuristics, name)(_model(), time_limit=30.0)
    assert calls, "the relaxation build never ran"
    assert r.status == "declined", (r.status, r.reason)
