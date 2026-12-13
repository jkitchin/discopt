"""The SCIP-parity scoreboard's summary logic: wins in both directions, majority
verdicts over repetitions, PAR1 SGM, oracle checks, and the empty-input exit."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "scip_parity_scoreboard.py"
_spec = importlib.util.spec_from_file_location("scip_parity_scoreboard", _SCRIPT)
sb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sb)

pytestmark = pytest.mark.smoke


def d(name, rep, status="optimal", obj=1.0, wall=1.0, cert=None):
    return {
        "name": name,
        "rep": rep,
        "solver": "discopt",
        "status": status,
        "objective": obj,
        "wall": wall,
        "gap_certified": status == "optimal" if cert is None else cert,
    }


def s(name, rep, status="optimal", obj=1.0, wall=1.0):
    return {
        "name": name,
        "rep": rep,
        "solver": "scip",
        "status": status,
        "objective": obj,
        "wall": wall,
    }


def test_pair_outcome_is_symmetric_and_ordered():
    # point beats proof beats speed, in either direction
    assert sb.pair_outcome(d("a", 0, "time_limit", None), s("a", 0)) == ("scip", "point")
    assert sb.pair_outcome(d("a", 0), s("a", 0, "timelimit", None)) == ("discopt", "point")
    assert sb.pair_outcome(d("a", 0, "time_limit"), s("a", 0)) == ("scip", "proof")
    assert sb.pair_outcome(d("a", 0), s("a", 0, "timelimit")) == ("discopt", "proof")
    assert sb.pair_outcome(d("a", 0, wall=30.0), s("a", 0, wall=0.1)) == ("scip", ">=10x")
    assert sb.pair_outcome(d("a", 0, wall=0.1), s("a", 0, wall=30.0)) == ("discopt", ">=10x")
    # 10x but under the 2 s floor is a tie; so is both uncertified with points
    assert sb.pair_outcome(d("a", 0, wall=1.5), s("a", 0, wall=0.01)) == (None, None)
    assert sb.pair_outcome(d("a", 0, "time_limit"), s("a", 0, "timelimit")) == (None, None)
    # SCIP's gaplimit certifies; discopt's gap_certified does at any status
    assert sb.certified(s("a", 0, "gaplimit"))
    assert sb.certified(d("a", 0, "feasible", cert=True))


def test_sgm_and_par1():
    assert sb.sgm([0.0, 0.0]) == pytest.approx(0.0)
    assert sb.sgm([1.0, 3.0]) == pytest.approx((2.0 * 4.0) ** 0.5 - 1.0)
    assert sb.par1(d("a", 0, "time_limit", wall=31.0), 30.0) == 30.0
    assert sb.par1(d("a", 0, wall=4.0), 30.0) == 4.0


def test_summarize_majority_unstable_and_both_directions():
    pop = [("a", "g1"), ("b", "g2"), ("c", "g2")]
    recs = []
    for rep in range(3):
        # a: SCIP wins by proof every rep
        recs += [d("a", rep, "time_limit"), s("a", rep)]
        # b: discopt wins by point in reps 0,1, tie in rep 2 -> majority discopt, unstable
        recs += [d("b", rep), s("b", rep, "timelimit", None) if rep < 2 else s("b", rep)]
        # c: tie throughout
        recs += [d("c", rep), s("c", rep)]
    out = sb.summarize(recs, pop, 30.0)
    assert out["verdicts"] == {"scip:proof": 1, "discopt:point": 1, "tie": 1}
    assert out["unstable"] == ["b"]
    assert out["wins_by_group"] == {"scip": {"g1": 1}, "discopt": {"g2": 1}}
    assert [out["per_rep"][r]["pairs"] for r in range(3)] == [3, 3, 3]
    assert out["per_rep"][0]["discopt_certified"] == 2
    assert out["per_rep"][0]["scip_certified"] == 2
    assert out["per_rep"][2]["scip_certified"] == 3


def test_wrong_certified_answer_is_listed():
    pop = [("a", "g")]
    recs = [d("a", 0, obj=5.0), s("a", 0, obj=1.0)]
    out = sb.summarize(recs, pop, 30.0, oracle={"a": ("=opt=", 1.0)})
    assert [(w[0], w[1]) for w in out["wrong"]] == [("a", "discopt")]


def test_empty_results_exit_nonzero(tmp_path):
    pop = tmp_path / "pop.tsv"
    pop.write_text("a\tg\n")
    runs = tmp_path / "runs.jsonl"
    runs.write_text("")
    cp = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT),
            "summarize",
            "--pop",
            str(pop),
            "--out",
            str(runs),
            "--solu",
            str(tmp_path / "none.solu"),
        ],
        capture_output=True,
        text=True,
    )
    assert cp.returncode == 3, cp.stderr
    assert "measured nothing" in cp.stderr


def test_population_is_deterministic(tmp_path, monkeypatch):
    nl = tmp_path / "nl"
    nl.mkdir()
    names = [f"p{i}" for i in range(20)]
    for n in names + ["x"]:
        (nl / f"{n}.nl").write_text("")
    bench = tmp_path / "bench"
    bench.mkdir()
    (bench / "problems_short.txt").write_text("# header\n" + "\n".join(names) + "\n")
    g50 = tmp_path / "g50.txt"
    g50.write_text("x\nmissing_one\n")
    extra = tmp_path / "extra.tsv"
    extra.write_text("p0\tloss\n")
    monkeypatch.setattr(sb, "BENCH", bench)
    monkeypatch.setattr(sb, "GLOBAL50", g50)
    a = sb.build_population([extra], 5, 7, ["short"], nl)
    b = sb.build_population([extra], 5, 7, ["short"], nl)
    assert a == b
    assert a[0] == ("p0", "loss") and a[1] == ("x", "global50")
    assert len(a) == 7 and ("missing_one", "global50") not in a
    assert json.dumps(a)  # plain data


def test_unverified_discopt_point_is_not_a_win():
    # discopt reports a point that failed verify_point; SCIP times out with none.
    rec = dict(d("a", 0, "feasible", obj=1.0), verified=False)
    out = sb.summarize([rec, s("a", 0, "timelimit", None)], [("a", "g")], 30.0)
    r = out["per_rep"][0]
    assert r.get("discopt_wins", 0) == 0
    assert r.get("discopt_point", 0) == 0
    assert ("a", "discopt", 0, "WRONG_UNVERIFIED_POINT") in [tuple(w) for w in out["wrong"]]


def test_wrong_discopt_optimal_is_not_a_proof_win():
    # discopt "proves" 5.0 on a min problem whose optimum is 1.0; SCIP only has 1.0.
    recs = [d("a", 0, obj=5.0), s("a", 0, "timelimit", obj=1.0)]
    out = sb.summarize(recs, [("a", "g")], 30.0, oracle={"a": ("=opt=", 1.0)})
    r = out["per_rep"][0]
    assert r.get("discopt_wins", 0) == 0
    assert r.get("discopt_certified", 0) == 0
    assert out["verdicts"].get("discopt:proof", 0) == 0
    assert r.get("scip_wins_point", 0) == 1
    assert any(w[1] == "discopt" and str(w[3]).startswith("WRONG") for w in out["wrong"])
