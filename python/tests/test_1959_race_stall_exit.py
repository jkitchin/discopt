"""#1959: the lift race's lift slice ends when the MILP engine stalls with no incumbent.

Inside the #1940 race's opening lift slice, the native MILP engine's #291 stall guard
deferring with no incumbent used to hand the rest of the slice to the Python MILP tree
on the lifted model, which never produced an incumbent or a certificate there
(``scripts/panel_1959_race_stall_exit.py``). ``DISCOPT_IPX_RACE_STALL_EXIT`` ended the
slice at the deferral. Since the Python MILP tree was retired, the engine itself returns
its no-incumbent result with its valid bound at the end of its budget, so the flag and
its branch are gone. These tests pin:

* that only the two opening SLICES are marked as such, never the continuation;
* on the #1940 dense integer QP, that the race still certifies the optimum and the
  lift slice ends on the engine's own result (with the no-incumbent marker when it has
  no incumbent).
"""

from __future__ import annotations

import os
import time
import types

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import solver as S
from discopt.modeling.core import from_nl

DATA = os.path.join(os.path.dirname(__file__), "data")

STALL_ROUTE = "no incumbent; searched the whole budget"


def _nl(name):
    for d in ("minlplib", "minlplib_nl"):
        p = os.path.join(DATA, d, f"{name}.nl")
        if os.path.exists(p):
            return from_nl(p)
    raise AssertionError(f"{name}.nl not found")


def _fake(obj, bound, certified):
    return S.SolveResult(
        status="optimal" if certified else "time_limit",
        objective=obj,
        bound=bound,
        gap_certified=certified,
        node_count=10,
        bound_valid=bound is not None,
    )


@pytest.mark.smoke
def test_only_the_opening_slices_are_marked_as_slices(monkeypatch):
    seen = []
    script = {
        "lift": [_fake(None, 1.0, False)],
        "unlifted": [_fake(10.0, 5.0, False), _fake(10.0, 10.0, True)],
    }

    def stub(**kw):
        arm = S._IPX_RACE_ARM.get()
        seen.append((arm, S._IPX_RACE_IN_SLICE.get()))
        return script[arm].pop(0)

    monkeypatch.setattr(S, "solve_model", stub)
    entry = dict(
        model=types.SimpleNamespace(name="m"),
        time_limit=60.0,
        max_nodes=1000,
        gap_tolerance=1e-4,
        kwargs={},
    )
    r = S._ipx_lift_race(entry, time.perf_counter(), False)
    assert r.gap_certified
    assert seen == [("lift", True), ("unlifted", True), ("unlifted", False)]
    assert S._IPX_RACE_IN_SLICE.get() is False, "the mark leaked out of the race"


def _dense_qp(n, seed):
    rng = np.random.default_rng(seed)
    m = dm.Model(f"dense_qp_n{n}_s{seed}")
    x = [m.integer(f"x{i}", lb=0, ub=10) for i in range(n)]
    m.minimize(
        sum(float(rng.normal()) * x[i] * x[j] for i in range(n) for j in range(i + 1, n)) + sum(x)
    )
    m.subject_to(sum(x) >= n)
    return m


@pytest.mark.slow
@pytest.mark.correctness
def test_dense_qp_race_ends_its_lift_slice_on_the_stall_and_certifies(monkeypatch):
    """#1940's dense integer QP, n=15 seed 0. The lift slice's engine stalls with
    no incumbent; the slice must end there, and the un-lifted arm certifies the
    same optimum as before. The race is the Python route's, so that route is named
    (``test_1940_lift_race.py`` has the default on this model)."""
    monkeypatch.setattr(S, "_crate_declines", lambda options: "a test of the Python routes")
    monkeypatch.delenv("DISCOPT_IPX_CHEAP_FIRST", raising=False)
    monkeypatch.delenv("DISCOPT_IPX_RACE", raising=False)
    slices = []
    real = S.solve_model

    def spy(*a, **k):
        r = real(*a, **k)
        if S._IPX_RACE_ARM.get() is not None:
            slices.append((S._IPX_RACE_ARM.get(), r.algorithm_route or "", r.objective))
        return r

    monkeypatch.setattr(S, "solve_model", spy)
    r = _dense_qp(15, 0).solve(time_limit=60.0)
    assert r.status == "optimal" and r.gap_certified
    assert r.objective == pytest.approx(-1060.5575443498, rel=1e-6)
    assert r.bound <= r.objective + 1e-6 * abs(r.objective)
    assert slices and slices[0][0] == "lift"
    # The lift slice ends on the MILP engine's own result, never a hand-off.
    assert slices[0][1].startswith("native-milp: discopt monolithic Rust MILP engine"), slices
    # #2226: the engine now finds an incumbent inside the slice (measured 2026-11-17:
    # ``feasible`` -567.45 at bound -1888.25 after 13 nodes, 5.0 s), so the
    # no-incumbent exit is no longer reached on this instance. When it is, the route
    # must say so.
    if slices[0][2] is None:
        assert STALL_ROUTE in slices[0][1], slices


@pytest.mark.slow
@pytest.mark.correctness
def test_engine_no_incumbent_exit_returns_its_valid_bound():
    """#2226 review: the dense-QP lift slice above now finds an incumbent, so its
    no-incumbent branch no longer fires there. This forces the same engine exit with a
    work budget (no clock): #2224's permuted Lights-Out fixture has no incumbent after
    20 nodes with HiGHS's branching weights (measured 2026-11-18 with the since-retired
    ``DISCOPT_MILP_PREINC_SCORE=0``, now the only behaviour: bound 27.0, the optimum,
    deterministic over repeated runs, ~1.6 s). The exit must carry the route
    marker, no point, and a bound that is valid (never above the optimum 27).

    #2239: the node cap stopped it, so the exit is labelled ``node_limit`` (status and
    termination). Before the fix the driver's ``NodeLimit`` meant "budget spent" for
    nodes and clock alike and this exit read ``time_limit``.
    """
    fixture = os.path.join(DATA, "issue_2224", "enlight8_perm3.mps.gz")
    r = dm.from_mps(fixture).solve(
        nlp_solver="simplex", max_nodes=20, deterministic=True, time_limit=600
    )
    assert STALL_ROUTE in (r.algorithm_route or ""), r.algorithm_route
    assert r.objective is None and not r.gap_certified, r
    assert r.status == "node_limit", r.status
    assert r.termination == "node_limit", r.termination
    assert r.bound is not None and r.bound <= 27.0 + 1e-6, r.bound
