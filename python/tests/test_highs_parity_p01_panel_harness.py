"""highs-parity P0.1: the LP/MILP panel harness refuses rows it would mis-report.

``discopt_benchmarks/scripts/lp_milp_panel.py`` is the instrument every R1 parity number
(``docs/dev/highs-parity-plan.md`` §1.3) comes from. These pin the four P0.1 additions as
pure functions -- no solve, no HiGHS reference files:

* a subprocess-arm row answered by the other engine's route raises (a HiGHS-arm solve the
  route declined and passed on to the Rust engine would otherwise be reported as a HiGHS
  measurement, CLAUDE.md §8);
* the arm order rotates so each arm leads one round;
* the load gate withholds walls when any sampled load exceeds it;
* the INF panel's verdict check flags a returned point or a contradicting verdict, and
  accepts an honest refusal.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SCRIPTS = Path(__file__).resolve().parents[2] / "discopt_benchmarks" / "scripts"


@pytest.fixture(scope="module")
def panel():
    pytest.importorskip("highspy")
    sys.path.insert(0, str(_SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(
            "lp_milp_panel_p01", _SCRIPTS / "lp_milp_panel.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(_SCRIPTS))
    # Load marker: the P0.1 route check must be the code under test.
    assert hasattr(mod, "check_route"), "lp_milp_panel.py predates P0.1"
    return mod


def _row(route: str, env: str) -> dict:
    return {"route": route, "env_backend": env, "algorithm_route": "x", "status": "optimal"}


@pytest.mark.parametrize("arm, route", [("R", "rust"), ("H", "highs")])
def test_matching_route_passes(panel, arm, route):
    panel.check_route("inst", arm, _row(route, route))


@pytest.mark.parametrize("arm", ["R", "H"])
def test_presolve_answered_row_is_kept_as_neither_engine(panel, arm):
    # Root presolve proved infeasibility before the LP/MILP dispatch (gams10am on the
    # INF panel, measured): neither engine ran, so the row is not a wrong-route row.
    panel.check_route("inst", arm, _row("presolve", panel.ARM_BACKEND[arm]))
    with pytest.raises(RuntimeError, match="expects route"):
        panel.check_route("inst", arm, _row("presolve", None))


@pytest.mark.parametrize(
    "arm, route, env",
    [
        ("H", "rust", "highs"),  # the HiGHS route declined; the Rust engine answered
        ("R", "highs", "rust"),  # the opt-out was ignored
        ("H", "highs", "rust"),  # the subprocess ran under the wrong env
        ("R", "rust", None),  # env not propagated
    ],
)
def test_wrong_route_row_raises(panel, arm, route, env):
    with pytest.raises(RuntimeError, match="expects route"):
        panel.check_route("inst", arm, _row(route, env))


def test_arm_order_rotates_so_each_arm_leads_once(panel):
    arms = ["R", "H", "H0"]
    orders = [panel.arm_order(arms, r) for r in range(3)]
    assert orders == [["R", "H", "H0"], ["H", "H0", "R"], ["H0", "R", "H"]]
    assert sorted(o[0] for o in orders) == sorted(arms)
    assert panel.arm_order(arms, 3) == arms


def test_load_gate_withholds_walls_on_either_sample(panel):
    assert panel.load_ok(None, 50.0, 50.0)
    assert panel.load_ok(2.0, 1.0, 2.0)
    assert not panel.load_ok(2.0, 2.5, 1.0)  # start over the gate
    assert not panel.load_ok(2.0, 1.0, 2.5)  # end over the gate


@pytest.mark.parametrize(
    "status, oracle, wrong",
    [
        ("optimal", "Infeasible", True),
        ("feasible", "Infeasible", True),
        ("unbounded", "Infeasible", True),
        ("infeasible", "Unbounded", True),
        ("optimal", "Unbounded", True),
        ("infeasible", "Infeasible", False),
        ("Infeasible", "Infeasible", False),  # H0's HiGHS spelling
        ("unbounded", "Unbounded", False),
        ("error", "Infeasible", False),  # an honest refusal is not a wrong answer
        ("time_limit", "Infeasible", False),
    ],
)
def test_inf_panel_verdicts(panel, status, oracle, wrong):
    assert bool(panel._incorrect_inf({"status": status}, oracle)) is wrong


def test_kind_filter(panel):
    assert panel._kind_reject("lp", 3) == "has integer columns"
    assert panel._kind_reject("milp", 0) == "no integer columns"
    assert panel._kind_reject("lp", 0) is None
    assert panel._kind_reject("milp", 2) is None
    assert panel._kind_reject("inf", 2) is None
    assert panel._kind_reject("any", 0) is None


# P0.3: the run JSON is written after every instance and an interrupted run can resume
# (a container restart killed the first MIPLIB-38 baseline 13/38 in, losing every row).
def _summ(name, panel, executed, wrong, wall_ok, routes=("rust",)):
    return {"name": name, "panel": panel, "executed": executed, "incorrect_solves": wrong,
            "wall_valid": wall_ok, "R": {"routes": list(routes)}}  # fmt: skip


def test_tally_recomputes_totals_from_rows(panel):
    rows = [
        _summ("a", "L", 9, 0, True),
        _summ("b", "L", 9, 1, False),
        _summ("c", "INF", 9, 0, True, routes=("presolve",)),
    ]
    t = panel.tally(rows, ["R", "H", "H0"])
    assert t["executed"] == 27
    assert t["incorrect_count"] == 1
    assert t["executed_by_panel"] == {"L": 18, "INF": 9}
    assert t["walls_gated"] == 1
    assert t["presolve_answered"] == {"R": 1}


def _args(**kw):
    base = {k: None for k in ("manifest", "panel", "instances", "arms", "rounds",
                              "time_limit", "gap", "max_nodes", "h0_subprocess",
                              "load_gate")}  # fmt: skip
    base.update({"arms": "R,H,H0", "rounds": 3, "time_limit": 20.0, **kw})
    return base


def test_resume_rows_appends_only_to_the_same_run(panel, tmp_path, monkeypatch):
    f = tmp_path / "run.json"
    rows = [_summ("a", "M", 9, 0, True)]
    panel._write_run(f, {"commit": "abc"}, _args(), rows, ["R"], complete=False)
    assert panel.resume_rows(f, "abc", _args()) == rows
    # A later commit that leaves the code under test alone (a harness-only commit, or a
    # rebase that carries no solver change) may resume; one that changes it may not.
    trees = {"abc": "t1", "def": "t1", "ghi": "t2"}
    monkeypatch.setattr(
        panel, "code_fingerprint", lambda c: {p: trees[c] for p in panel.CODE_UNDER_TEST}
    )
    monkeypatch.setattr(panel, "_git", lambda *a, **k: "")  # no uncommitted changes
    assert panel.resume_rows(f, "def", _args()) == rows
    with pytest.raises(SystemExit, match="one solver"):
        panel.resume_rows(f, "ghi", _args())
    monkeypatch.setattr(panel, "_git", lambda *a, **k: " M python/discopt/solver.py")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        panel.resume_rows(f, "def", _args())
    with pytest.raises(SystemExit, match="arguments differ"):
        panel.resume_rows(f, "abc", _args(time_limit=5.0))
    panel._write_run(f, {"commit": "abc"}, _args(), rows, ["R"], complete=True)
    with pytest.raises(SystemExit, match="complete run"):
        panel.resume_rows(f, "abc", _args())
    with pytest.raises(SystemExit, match="does not exist"):
        panel.resume_rows(tmp_path / "missing.json", "abc", _args())


def test_resumed_run_keeps_every_earlier_header(panel, tmp_path):
    # Nothing left to solve: the resume only finalises, so no solver runs here.
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"members": [{"name": "a", "panel": "M", "path": "x"}]}))
    out = tmp_path / "run.json"
    head = panel._header()["commit"]
    first = {"commit": head, "load": [9.0, 9.0, 9.0]}
    args = {"manifest": str(man), "panel": None, "instances": "", "arms": "R", "rounds": 1,
            "time_limit": 20.0, "gap": panel.GAP, "max_nodes": 100_000_000,
            "h0_subprocess": False, "load_gate": None}  # fmt: skip
    panel._write_run(out, first, args, [_summ("a", "M", 1, 0, True)], ["R"], complete=False)
    rc = panel.main(["run", "--manifest", str(man), "--arms", "R", "--rounds", "1",
                     "--out", str(out), "--resume"])  # fmt: skip
    assert rc == 0
    d = json.loads(out.read_text())
    assert d["complete"] is True and d["executed"] == 1
    assert d["header"]["resumed_from"] == [first]


def test_seam_arm_requires_the_rust_std_engine_on_the_verified_route(panel):
    """highs-parity P2.6: arm S is the verified LP route with the Rust engine behind the
    seam. A row the HiGHS engine answered, or one run without the engine env, is refused."""
    row = {"route": "seam-rust", "env_backend": "highs", "env_std_engine": "rust",
           "algorithm_route": "x", "status": "optimal"}  # fmt: skip
    panel.check_route("inst", "S", row)
    panel.check_route("inst", "S", {**row, "route": "presolve"})
    for bad in ({"route": "highs"}, {"route": "rust"}, {"env_std_engine": None},
                {"env_backend": "rust"}):  # fmt: skip
        with pytest.raises(RuntimeError):
            panel.check_route("inst", "S", {**row, **bad})
    with pytest.raises(RuntimeError):  # H must not carry the Rust engine env
        panel.check_route("inst", "H", {**row, "route": "highs"})


def test_arm_env_parses_a_derived_arm_and_refuses_malformed_specs(panel):
    """#2700: ``--arm-env`` derives an arm from a base route plus env vars, so a flag ON vs
    OFF A/B is one interleaved panel. Anything ambiguous is refused, never guessed."""
    got = panel.parse_arm_env(["RN=R:DISCOPT_HIGHS_NODE_BASIS=1;DISCOPT_X=0"])
    assert got == {"RN": ("R", {"DISCOPT_HIGHS_NODE_BASIS": "1", "DISCOPT_X": "0"})}
    for bad in [
        "RN",  # no base
        "RN=R",  # no assignment
        "RN=Q:A=1",  # unknown base
        "R=R:A=1",  # shadows a built-in arm
        "H0=R:A=1",
        "RN=R:A",  # not VAR=VAL
        "RN=R:DISCOPT_LP_MILP_BACKEND=highs",  # would contradict the base's route
    ]:
        with pytest.raises(SystemExit):
            panel.parse_arm_env([bad])
    with pytest.raises(SystemExit, match="taken"):
        panel.parse_arm_env(["RN=R:A=1", "RN=H:A=1"])


def test_derived_arm_runs_its_base_route_with_its_env(panel, monkeypatch):
    seen = {}

    class _P:
        returncode = 0
        stdout = 'RESULT {"route": "rust", "env_backend": "rust", "status": "optimal"}\n'
        stderr = ""

    def fake_run(cmd, env, **k):
        seen["cmd"], seen["env"] = cmd, env
        return _P()

    monkeypatch.setattr(panel.subprocess, "run", fake_run)
    monkeypatch.setitem(panel.DERIVED, "RN", ("R", {"DISCOPT_HIGHS_NODE_BASIS": "1"}))
    a = type("A", (), {"time_limit": 1.0, "gap": 1e-4, "max_nodes": 10})()
    res = panel._run_sub("x.mps", "RN", a)
    assert seen["env"]["DISCOPT_HIGHS_NODE_BASIS"] == "1"
    assert seen["env"]["DISCOPT_LP_MILP_BACKEND"] == "rust"
    assert seen["cmd"][3:5] == ["x.mps", "R"]  # the worker runs the base arm
    assert res["arm_env"] == {"DISCOPT_HIGHS_NODE_BASIS": "1"}
    panel.check_route("inst", "RN", res)  # checked against R's route
    with pytest.raises(RuntimeError, match="expects route"):
        panel.check_route("inst", "RN", _row("highs", "highs"))
