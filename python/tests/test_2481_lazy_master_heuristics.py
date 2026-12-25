"""#2481: the in-house MILP engine runs its primal heuristics under a lazy separator.

Before #2481 a lazy hook switched off the driver's pre-root heuristics and every
heuristic on its sub-MIP base, so the LP/NLP-BB master found a point only where a
node LP came out integral (``fo9``: 0 separator calls in 7,813 master nodes).
``DISCOPT_MILP_LAZY_HEUR`` (default ON) runs them, and every point they find goes
through the separator (the fixed NLP) before it can become the incumbent.

The profile counters that show it are process-global and armed at start-up, so each
solve runs in its own interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_TLS2 = Path(__file__).parent / "data" / "minlplib_nl" / "tls2.nl"
_TLS2_OPT = 5.3  # minlplib.solu
_FLAY02M = _TLS2.with_name("flay02m.nl")

# The route under test is the convex single tree. Since #2487 ``tls2`` is solved as
# its exact pure MILP by default (it has one); the documented opt-out keeps it here.
_ROUTE_ENV = {"DISCOPT_CONVEX_ROUTE_EXACT_MILP_FIRST": "0"}

_PROBE = r"""
import json, sys
import numpy as np
import discopt._rust as R
from discopt.modeling.core import from_nl
from discopt.warm_start import check_feasibility
m = from_nl(sys.argv[1])
r = m.solve(time_limit=60)
p = R.profile_counters_py()
feas = None
if r.x is not None:
    flat = np.concatenate([np.asarray(r.x[v.name], float).ravel() for v in m._variables])
    feas = check_feasibility(m, flat, tol=1e-5)[0]
print("RESULT " + json.dumps(dict(
    status=r.status, obj=r.objective, bound=r.bound, route=r.algorithm_route, feas=feas,
    separated=p["LazyHeurSeparated"], accepted=p["LazyHeurAccepted"],
    folded=p["CutLpFolded"])))
"""


def _solve_tls2(flag: str | None, cut_lp_lazy: str | None = None, instance: Path = _TLS2) -> dict:
    env = dict(
        os.environ,
        DISCOPT_PROFILE="1",
        # The HiGHS primal phase is off so the in-house engine's own points are measured.
        DISCOPT_LP_NLP_BB_HIGHS_PRIMAL_PHASE="0",
        **_ROUTE_ENV,
    )
    env.pop("DISCOPT_MILP_LAZY_HEUR", None)
    # The route under test is reported without the presolve route's prefix.
    env["DISCOPT_PRESOLVE_APPLY"] = "0"
    if flag is not None:
        env["DISCOPT_MILP_LAZY_HEUR"] = flag
    env.pop("DISCOPT_MILP_CUT_LP_LAZY", None)
    if cut_lp_lazy is not None:
        env["DISCOPT_MILP_CUT_LP_LAZY"] = cut_lp_lazy
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, str(instance)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert lines, p.stderr[-2000:]
    out = json.loads(lines[0][len("RESULT ") :])
    # The route under test is the convex single tree on the in-house master.
    assert out["route"] and out["route"].startswith("mip-nlp/lp_nlp_bb"), out["route"]
    assert "master=simplex" in out["route"], out["route"]
    return out


@pytest.fixture(scope="module")
def tls2_runs() -> dict:
    """One solve per arm, shared by the tests below (the solves are the setup)."""
    return {flag: _solve_tls2(flag) for flag in ("0", "1", None)}


@pytest.mark.parametrize("flag", ["0", "1", None])
def test_tls2_certifies_with_a_verified_point_every_arm(tls2_runs, flag):
    out = tls2_runs[flag]
    assert out["status"] == "optimal"
    assert out["feas"] is True
    assert out["obj"] == pytest.approx(_TLS2_OPT, abs=1e-4)
    assert out["bound"] <= _TLS2_OPT + 1e-4


def test_heuristic_points_reach_the_separator_only_under_the_flag(tls2_runs):
    on, off = tls2_runs["1"], tls2_runs["0"]
    # Section 6: the counters fired.
    assert on["separated"] > 0
    assert on["accepted"] <= on["separated"]
    assert off["separated"] == 0 and off["accepted"] == 0


@pytest.fixture
def lazy_tree(monkeypatch):
    """These models' nonlinear part fits the #2895 term block, and the route then goes
    straight to plain MILP rounds. The tests using this are about the lazy tree."""
    monkeypatch.setenv("DISCOPT_OA_SEPARABLE_EPIGRAPH", "0")


@pytest.mark.usefixtures("lazy_tree")
def test_a_heuristic_point_becomes_the_incumbent_only_under_the_flag():
    """Whether a separated point *wins* depends on the search path, so it is asked of an
    instance whose path is stable. ``tls2`` accepted 2 of 10 until its unbounded columns
    got implied bounds (#2803), which moved its cuts slightly: 0 of 8 since, same optimum.
    ``flay02m`` has no unbounded column and accepts 1 of 3 before and after.
    """
    on = _solve_tls2("1", instance=_FLAY02M)
    off = _solve_tls2("0", instance=_FLAY02M)
    assert 0 < on["accepted"] <= on["separated"]
    assert off["separated"] == 0 and off["accepted"] == 0
    assert on["status"] == off["status"] == "optimal"
    assert on["feas"] is True
    assert on["obj"] == pytest.approx(off["obj"], abs=1e-4)


def test_the_flag_is_on_by_default(tls2_runs):
    assert tls2_runs[None]["separated"] > 0


def test_garbage_flag_is_refused():
    env = dict(os.environ, DISCOPT_MILP_LAZY_HEUR="maybe", **_ROUTE_ENV)
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, str(_TLS2)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "RESULT " not in p.stdout
    assert "DISCOPT_MILP_LAZY_HEUR" in p.stderr


# #2481 class 2: ``DISCOPT_MILP_CUT_LP_LAZY`` folds the node-GMI pool cuts into the
# lazy master's shared LP (the ``DISCOPT_MILP_CUT_LP`` policy pure MILPs already run).


@pytest.fixture(scope="module")
def tls2_cut_lp_runs() -> dict:
    return {flag: _solve_tls2(None, cut_lp_lazy=flag) for flag in ("0", "1", None)}


@pytest.mark.parametrize("flag", ["0", "1", None])
def test_tls2_certifies_with_and_without_cut_lp_under_lazy(tls2_cut_lp_runs, flag):
    out = tls2_cut_lp_runs[flag]
    assert out["status"] == "optimal"
    assert out["feas"] is True
    assert out["obj"] == pytest.approx(_TLS2_OPT, abs=1e-4)
    assert out["bound"] <= _TLS2_OPT + 1e-4


def test_cut_lp_folds_rows_under_lazy_only_with_the_flag(tls2_cut_lp_runs):
    # Section 6: the fold fired (44 rows on tls2 when this was written), and the
    # lazy master folds none without the flag.
    assert tls2_cut_lp_runs["1"]["folded"] > 0
    assert tls2_cut_lp_runs["0"]["folded"] == 0


def test_cut_lp_under_lazy_is_on_by_default(tls2_cut_lp_runs):
    assert tls2_cut_lp_runs[None]["folded"] > 0


def test_garbage_cut_lp_lazy_flag_is_refused():
    env = dict(os.environ, DISCOPT_MILP_CUT_LP_LAZY="maybe", **_ROUTE_ENV)
    p = subprocess.run(
        [sys.executable, "-c", _PROBE, str(_TLS2)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert "RESULT " not in p.stdout
    assert "DISCOPT_MILP_CUT_LP_LAZY" in p.stderr
