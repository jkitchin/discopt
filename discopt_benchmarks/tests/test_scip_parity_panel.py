"""SP-0: the SCIP-parity panel's classifier, analysis gate and discopt child.

``scip_parity_panel.py`` produces the plan's scoreboard (docs/dev/scip-parity-plan.md
§5). These tests pin the scoring rules the plan relies on -- SCIP ``gaplimit`` is
optimal, a finite bound crossing a known value is ``wrong`` at any status, an
incumbent that is not ``verify_point``-clean fails ``analyze`` -- and run one real
discopt child end to end, so the result-line contract cannot drift unnoticed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "scip_parity_panel.py"
_spec = importlib.util.spec_from_file_location("scip_parity_panel", _SCRIPT)
panel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(panel)

NL_DIR = Path(__file__).resolve().parents[2] / "python" / "tests" / "data" / "minlplib_nl"
OPT = 7.66718007  # ex1221, MINLPLib =opt=


@pytest.mark.parametrize(
    "row,ref,maximize,want",
    [
        ({"status": "optimal", "objective": OPT, "bound": OPT}, {"opt": OPT}, False, "solved"),
        ({"status": "gaplimit", "objective": OPT, "bound": OPT}, {"opt": OPT}, False, "solved"),
        ({"status": "optimal", "objective": 8.0, "bound": 8.0}, {"opt": OPT}, False, "wrong"),
        # a bound above a proven minimum is wrong even when nothing is claimed
        ({"status": "time_limit", "objective": 9.0, "bound": 8.0}, {"opt": OPT}, False, "wrong"),
        ({"status": "time_limit", "objective": 9.0, "bound": 7.0}, {"opt": OPT}, False, "feasible"),
        ({"status": "time_limit", "objective": 7.0, "bound": 9.0}, {"opt": OPT}, True, "feasible"),
        ({"status": "time_limit", "objective": 7.0, "bound": 6.0}, {"opt": OPT}, True, "wrong"),
        ({"status": "infeasible"}, {"inf": True}, False, "solved"),
        ({"status": "infeasible"}, {"opt": OPT}, False, "wrong"),
        ({"status": "optimal", "objective": 1.0}, {"inf": True}, False, "wrong"),
        ({"status": "optimal", "objective": OPT, "killed": "rss"}, {"opt": OPT}, False, "other"),
        ({"status": "time_limit"}, {"opt": OPT}, False, "other"),
    ],
)
def test_classify(row, ref, maximize, want):
    assert panel.classify(row, ref, maximize) == want


def _solu(tmp_path, *lines):
    path = tmp_path / "minlplib.solu"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_a_proved_minimum_replaces_a_published_value_below_it(tmp_path):
    """``emfl050_5_5``: the published point misses its rows by 1e-8, and its value is 1.05e-4
    below the minimum. The right answers of two solvers were scored wrong for it."""
    solu = _solu(
        tmp_path,
        "=best= emfl050_5_5 18.9116528900",
        "=bestdual= emfl050_5_5 18.9055091500",
        "=opt= ex1221 7.66718007",
    )
    ref = panel.load_reference(solu)
    assert ref["ex1221"] == {"opt": OPT}

    def score(objective, bound, status="optimal"):
        row = {"status": status, "objective": objective, "bound": bound}
        return panel.classify(row, ref["emfl050_5_5"], False)

    assert score(18.91363529626712, 18.913632595056704) == "solved"  # discopt
    assert score(18.91358, 18.9135) == "solved"  # SCIP
    # It is still a reference: both sides of it are wrong.
    assert score(18.9100, 18.9100) == "wrong"
    assert score(18.9170, 18.9170) == "wrong"
    assert score(18.9300, 18.9170, "time_limit") == "wrong"


def test_a_published_value_that_has_changed_is_kept(tmp_path):
    solu = _solu(tmp_path, "=best= emfl050_5_5 18.9136329500")
    assert panel.load_reference(solu)["emfl050_5_5"] == {"best": 18.91363295}


def test_the_ends_of_a_proved_minimum_agree():
    for published, low, high in panel.PROVED_MINIMA.values():
        assert published < low <= high <= low + 1e-7


def test_bucket():
    ref = {"opt": OPT}
    assert panel.bucket({"objective": None}, ref, False) == "A"
    assert panel.bucket({"objective": OPT, "bound": 7.0}, ref, False) == "B"
    assert panel.bucket({"objective": 9.0, "bound": 7.0}, ref, False) == "C"
    assert panel.bucket({"objective": 9.0, "bound": OPT}, ref, False) == "D"


def _write(tmp_path, rows):
    out = tmp_path / "run"
    out.mkdir(parents=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    solu = tmp_path / "x.solu"
    solu.write_text(f"=opt=  ex1221  {OPT}\n")
    sense = tmp_path / "instancedata.csv"
    sense.write_text("name;objsense\nex1221;min\n")
    return ["analyze", "--out", str(out), "--solu", str(solu), "--sense-csv", str(sense)]


def _scip_row():
    return {
        "name": "ex1221",
        "arm": "scip",
        "status": "optimal",
        "objective": OPT,
        "bound": OPT,
        "wall": 1.0,
        "pyscipopt_version": "x",
    }


def _discopt_row(**kw):
    row = {"name": "ex1221", "arm": "discopt", "status": "optimal", "objective": OPT}
    row.update(bound=OPT, wall=1.0, verified=True, time_limit=30.0)
    row.update(kw)
    return row


def test_analyze_gates(tmp_path, capsys):
    assert panel.main(_write(tmp_path / "a", [_discopt_row(), _scip_row()])) == 0
    assert "split both/scip-only/discopt-only/neither: 1 / 0 / 0 / 0" in capsys.readouterr().out
    # an incumbent whose verification did not pass fails the run
    assert panel.main(_write(tmp_path / "b", [_discopt_row(verified=False), _scip_row()])) == 1
    # an incumbent never verified at all also fails it
    row = _discopt_row()
    del row["verified"]
    assert panel.main(_write(tmp_path / "c", [row, _scip_row()])) == 1
    # a wrong answer fails it
    assert panel.main(_write(tmp_path / "d", [_discopt_row(objective=9.0), _scip_row()])) == 1
    # no executed rows fails it
    assert panel.main(_write(tmp_path / "e", [_scip_row()])) == 2


def test_analyze_refuses_mixed_scip_versions(tmp_path):
    other = {**_scip_row(), "name": "ex1222", "pyscipopt_version": "y"}
    rows = [_discopt_row(), _scip_row(), {**_discopt_row(), "name": "ex1222"}, other]
    with pytest.raises(SystemExit, match="mix pyscipopt versions"):
        panel.main(_write(tmp_path, rows))


def test_analyze_counts_scip_rows_without_a_result_line(tmp_path, capsys):
    # A SCIP child that died before printing (read error, RSS kill) reports no
    # pyscipopt version. Before the fix this read as a version mix and refused
    # the whole panel; it must count as unsolved and be listed instead.
    dead = {"name": "ex1222", "arm": "scip", "error": "no result line", "killed": "rss"}
    rows = [_discopt_row(), _scip_row(), {**_discopt_row(), "name": "ex1222"}, dead]
    assert panel.main(_write(tmp_path, rows)) == 0
    out = capsys.readouterr().out
    assert "SCIP rows without a result line: 1" in out
    assert "ex1222 error=no result line killed=rss" in out
    assert "scip     solved 1" in out


TINY = {"ex1221": 7.66718007, "nvs01": 12.46966882, "st_e13": 2.0}


def test_discopt_child_end_to_end(tmp_path):
    (tmp_path / "names").write_text("\n".join(TINY) + "\n")
    out = tmp_path / "run"
    argv = ["run", "--out", str(out), "--corpus", str(NL_DIR)]
    argv += ["--names-file", str(tmp_path / "names"), "--arms", "discopt"]
    argv += ["--time-limit", "20", "--workers", "1", "--max-load", "1000"]
    argv += ["--python", f"discopt={sys.executable}"]
    assert panel.main(argv) == 0
    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    assert sorted(r["name"] for r in rows) == sorted(TINY)
    for r in rows:
        assert r["rc"] == 0 and r["killed"] is None, r.get("stderr_tail")
        assert r["status"] == "optimal" and r["verified"] is True, r
        assert abs(r["objective"] - TINY[r["name"]]) <= 1e-4 * max(1.0, abs(TINY[r["name"]]))
        assert r["route"] and r["discopt_file"].endswith("__init__.py")
        assert {"git_commit", "solver_commit", "solver_dirty"} <= r.keys()
    # rerun resumes: nothing left to execute
    assert panel.main(argv) == 0
    assert len((out / "results.jsonl").read_text().splitlines()) == len(TINY)


def test_analyze_reports_kills_crashes_and_missing_oracle(tmp_path, capsys):
    killed = {"name": "ex1221", "arm": "discopt", "killed": "timeout", "rc": -9}
    killed.update(error="no result line", wall=90.0, time_limit=30.0)
    assert panel.main(_write(tmp_path / "a", [killed, _scip_row()])) == 0
    out = capsys.readouterr().out
    assert "discopt killed or no result: 1 {'timeout': 1}" in out
    assert "discopt  solved 0" in out
    # a non-zero exit the harness did not cause fails the run
    crash = {"name": "ex1221", "arm": "discopt", "rc": 1, "error": "no result line"}
    crash.update(stderr_tail="Traceback\nValueError: boom", wall=2.0, time_limit=30.0)
    assert panel.main(_write(tmp_path / "b", [crash, _scip_row()])) == 1
    assert "CRASHED ex1221 rc=1 ['ValueError: boom']" in capsys.readouterr().out
    # an instance without an oracle row is counted, not silently scored
    argv = _write(tmp_path / "c", [_discopt_row(), _scip_row()])
    Path(argv[argv.index("--solu") + 1]).write_text("=opt=  other  1.0\n")
    assert panel.main(argv) == 0
    assert "no oracle in solu: 1 instances" in capsys.readouterr().out


def test_missing_instance_fails_loudly(tmp_path):
    (tmp_path / "names").write_text("no_such_instance\n")
    argv = ["run", "--out", str(tmp_path / "run"), "--corpus", str(NL_DIR)]
    argv += ["--names-file", str(tmp_path / "names")]
    with pytest.raises(SystemExit, match="missing .nl"):
        panel.main(argv)


def test_repetitions_are_permuted_and_resumable(tmp_path):
    (tmp_path / "names").write_text("ex1221\n")
    out = tmp_path / "run"
    argv = ["run", "--out", str(out), "--corpus", str(NL_DIR)]
    argv += ["--names-file", str(tmp_path / "names"), "--arms", "a,b", "--time-limit", "20"]
    argv += ["--workers", "1", "--max-load", "1000", "--reps", "2", "--permute"]
    if hasattr(os, "sched_setaffinity"):
        argv.append("--pin")
    assert panel.main(argv) == 0
    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    assert sorted((r["arm"], r["rep"], r["permuted"]) for r in rows) == [
        ("a", 0, False),
        ("a", 1, True),
        ("b", 0, False),
        ("b", 1, True),
    ]
    original = (NL_DIR / "ex1221.nl").read_text(encoding="latin-1")
    assert (out / "permuted" / "ex1221_p1.nl").read_text(encoding="latin-1") != original
    for r in rows:
        assert r["status"] == "optimal" and r["verified"] is True, r
        assert r["objective"] == pytest.approx(OPT, rel=1e-4) and r["cpu_s"] > 0
        assert r["maximize"] is False
        assert (r["core"] is not None) == ("--pin" in argv)
    # A rerun finds every repetition done.
    assert panel.main(argv) == 0
    assert len((out / "results.jsonl").read_text().splitlines()) == 4


def _pair(name, rep, base_wall, cand_wall, **cand):
    base = {"name": name, "rep": rep, "arm": "h", "status": "optimal", "objective": 2.0}
    base.update(bound=2.0, solve_wall=base_wall, wall=base_wall, verified=True)
    return [base, {**base, "arm": "r", "solve_wall": cand_wall, "wall": cand_wall, **cand}]


def _compare(tmp_path, rows):
    out = tmp_path / "run"
    out.mkdir(parents=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    solu = tmp_path / "x.solu"
    solu.write_text("=opt= p 2.0\n=opt= q 2.0\n")
    return panel.main(
        ["compare", "--out", str(out), "--solu", str(solu), "--base", "h", "--cand", "r"]
    )


def test_compare_counts_and_ratio(tmp_path, capsys):
    late = {"status": "feasible", "bound": 1.0, "gap_certified": False}
    rows = [
        *_pair("p", 0, 1.0, 2.0),
        *_pair("p", 1, 1.0, 8.0),  # p: ratio 4
        *_pair("q", 0, 4.0, 1.0),  # q: ratio 1/4, its other repetition not certified by r
        *_pair("q", 1, 4.0, 30.0, **late),
    ]
    assert _compare(tmp_path / "a", rows) == 0
    out = capsys.readouterr().out
    assert "h: certified 4/4" in out and "r: certified 3/4" in out
    assert "geomean 1.000 [0.250, 4.000] over 2 instances" in out
    assert "r certified less often: 1 ['q']" in out
    # A bound past the optimum is wrong, for a maximization the other way round.
    past = {**late, "bound": 3.0}
    assert _compare(tmp_path / "b", _pair("p", 0, 1.0, 1.0, **past)) == 1
    assert _compare(tmp_path / "c", _pair("p", 0, 1.0, 1.0, maximize=True, **past)) == 0
    assert _compare(tmp_path / "d", _pair("p", 0, 1.0, 1.0, verified=False)) == 1
    assert _compare(tmp_path / "e", _pair("p", 0, 1.0, 1.0)[:1]) == 2
