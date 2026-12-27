"""The MINLPLib profile figures: scoring, curves and the gate on an empty run.

``minlplib_profiles.py`` draws the release figures in ``docs/_static/benchmarks`` from a
``scip_parity_panel.py`` run. These tests pin that a wrong answer is never plotted as
solved, that the solve clock (not the process wall) is the default cost, and that the
curves end at the solved fraction.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "minlplib_profiles.py"
_spec = importlib.util.spec_from_file_location("minlplib_profiles", _SCRIPT)
prof = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prof)

REF = {"a": {"opt": 1.0}, "b": {"opt": 2.0}, "c": {"opt": 3.0}}


def _row(name, arm, status, obj, wall, solve):
    return {
        "name": name,
        "arm": arm,
        "status": status,
        "objective": obj,
        "bound": obj,
        "wall": wall,
        "solve_wall": solve,
        "time_limit": 30.0,
        **(
            {"scip_version": "10.0", "pyscipopt_version": "6"}
            if arm == "scip"
            else {"discopt_version": "9.9"}
        ),
    }


ROWS = [
    _row("a", "d", "optimal", 1.0, 2.0, 1.0),
    _row("a", "scip", "optimal", 1.0, 1.0, 0.5),
    _row("b", "d", "optimal", 2.0, 4.0, 2.0),
    _row("b", "scip", "optimal", 9.0, 0.1, 0.1),  # wrong: never counted as solved
    {**_row("c", "d", "time_limit", 5.0, 30.0, 30.0), "bound": 2.0},  # open, bound valid
    _row("c", "scip", "time_limit", None, 30.0, 30.0),
]


def _by():
    by: dict = {}
    for r in ROWS:
        by.setdefault(r["name"], {})[r["arm"]] = r
    return by


def test_wrong_is_unsolved_and_solve_clock_is_the_cost():
    names, cost, counts = prof.cost_matrix(_by(), ["d", "scip"], REF, {}, "solve")
    assert names == ["a", "b", "c"]
    assert counts["scip"]["wrong"] == 1 and counts["d"]["solved"] == 2
    np.testing.assert_array_equal(cost["d"], [1.0, 2.0, np.inf])
    np.testing.assert_array_equal(cost["scip"], [0.5, np.inf, np.inf])
    _, wall, _ = prof.cost_matrix(_by(), ["d", "scip"], REF, {}, "wall")
    np.testing.assert_array_equal(wall["d"], [2.0, 4.0, np.inf])


def test_curves():
    _, cost, _ = prof.cost_matrix(_by(), ["d", "scip"], REF, {}, "solve")
    curves, nsolved = prof.performance_profile(cost, np.array([1.0, 2.0, 100.0]))
    assert nsolved == 2  # c is solved by neither
    np.testing.assert_allclose(curves["scip"], [0.5, 0.5, 0.5])
    np.testing.assert_allclose(curves["d"], [0.5, 1.0, 1.0])  # 'a' at ratio 2, 'b' at 1
    data = prof.data_profile(cost, np.array([0.4, 1.0, 30.0]))
    np.testing.assert_allclose(data["d"], [0.0, 1 / 3, 2 / 3])
    np.testing.assert_allclose(data["scip"], [0.0, 1 / 3, 1 / 3])


def test_main_writes_figures_and_refuses_an_empty_run(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    out = tmp_path / "run"
    out.mkdir()
    (out / "results.jsonl").write_text("\n".join(json.dumps(r) for r in ROWS))
    solu = tmp_path / "s.solu"
    solu.write_text("=opt= a 1.0\n=opt= b 2.0\n=opt= c 3.0\n")
    sense = tmp_path / "i.csv"
    sense.write_text("name;objsense\na;min\nb;min\nc;min\n")
    figs = tmp_path / "figs"
    args = [
        "--out",
        str(out),
        "--solu",
        str(solu),
        "--sense-csv",
        str(sense),
        "--arm",
        "d",
        "--figdir",
        str(figs),
    ]
    assert prof.main(args) == 0
    assert "EXECUTED: 6 rows" in capsys.readouterr().out
    assert sorted(p.name for p in figs.iterdir()) == [
        "minlplib_data_profile_solve.png",
        "minlplib_performance_profile_solve.png",
    ]
    (out / "results.jsonl").write_text("")
    assert prof.main(args) == 2


def test_baron_rows_join_as_a_third_arm(tmp_path):
    """``--baron-from`` adds the ``baron`` arm, labelled from its own version field."""
    base = tmp_path / "panel.jsonl"
    base.write_text("\n".join(json.dumps(r) for r in ROWS))
    baron = tmp_path / "baron.jsonl"
    brow = {**_row("a", "baron", "optimal", 1.0, 0.3, 0.2), "baron_version": "25.12.10"}
    baron.write_text(json.dumps(brow) + "\n" + json.dumps({**brow, "name": "b", "arm": "x"}))
    by = prof.load_rows(base, baron_from=baron)
    assert by["a"]["baron"]["baron_version"] == "25.12.10"
    assert "x" not in by["b"]  # only baron rows are taken from that file
    names, cost, counts = prof.cost_matrix(by, ["d", "scip", "baron"], REF, {}, "solve")
    assert names == ["a"]  # instances missing an arm are left out
    assert cost["baron"][0] == 0.2 and counts["baron"]["solved"] == 1
    assert prof._label(by, names, "baron") == "BARON 25.12.10"
    assert prof._label(by, names, "d") == "discopt 9.9"


def test_cli_rows_join_and_can_be_the_discopt_curve(tmp_path, capsys):
    """``--cli-from`` adds the command's rows; with ``--arm cli`` they are the discopt curve,
    labelled by the commit, and a wrong command row fails the run as a wrong discopt row does."""
    pytest.importorskip("matplotlib")
    out = tmp_path / "run"
    out.mkdir()
    (out / "results.jsonl").write_text("\n".join(json.dumps(r) for r in ROWS))
    cli = tmp_path / "cli.jsonl"
    crow = {**_row("a", "cli", "optimal", 1.0, 0.2, 0.1), "solver_commit": "e1ce1bb3f0123"}
    cli.write_text("\n".join(json.dumps({**crow, "name": n}) for n in "abc"))
    by = prof.load_rows(out / "results.jsonl", cli_from=cli)
    names, cost, counts = prof.cost_matrix(by, ["d", "cli", "scip"], REF, {}, "solve")
    assert counts["cli"] == {"solved": 1, "wrong": 2}  # b and c are not at 1.0
    assert prof._label(by, names, "cli") == "discopt-solver e1ce1bb3f"
    solu = tmp_path / "s.solu"
    solu.write_text("=opt= a 1.0\n=opt= b 2.0\n=opt= c 3.0\n")
    sense = tmp_path / "i.csv"
    sense.write_text("name;objsense\na;min\nb;min\nc;min\n")
    base = ["--out", str(out), "--solu", str(solu), "--sense-csv", str(sense)]
    base += ["--cli-from", str(cli), "--figdir", str(tmp_path / "f")]
    assert prof.main([*base, "--arm", "cli"]) == 1
    assert "EXECUTED: 6 rows" in capsys.readouterr().out  # cli and scip, 3 instances each
    assert prof.main([*base, "--arm", "d"]) == 1  # a fourth curve, still gated
    assert "EXECUTED: 9 rows" in capsys.readouterr().out


def test_cli_panel_parses_the_result_block():
    spec = importlib.util.spec_from_file_location(
        "minlplib_cli_panel", _SCRIPT.parent / "minlplib_cli_panel.py"
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    so = (
        "status:    optimal\nobjective: 0.29162949977187624\nbound:     0.2916292058568044\n"
        "gap:       0.0001%\nnodes:     13027\ntime:      28.279 s\n"
    )
    assert cli.parse(so) == {
        "status": "optimal",
        "objective": 0.29162949977187624,
        "bound": 0.2916292058568044,
        "solve_wall": 28.279,
        "nodes": 13027.0,
    }
    assert cli.parse("thread panicked")["status"] == "error"
