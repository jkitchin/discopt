"""The solved-by-class figures: how an instance gets its class, the counts, and the gates."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "minlplib_class_figures.py"
_spec = importlib.util.spec_from_file_location("minlplib_class_figures", _SCRIPT)
fig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fig)

META = """name;probtype;convex;nbinvars;nintvars;objsense
a;MBNLP;True;3;0;min
b;QCP;False;0;0;min
c;NLP;;0;0;min
"""


def _meta(tmp_path, text=META):
    p = tmp_path / "instancedata.csv"
    p.write_text(text)
    return p


def _row(name, arm, obj, status="optimal"):
    version = {"scip_version": "10.0"} if arm == "scip" else {"discopt_version": "9.9"}
    return {
        "name": name,
        "arm": arm,
        "status": status,
        "objective": obj,
        "bound": obj,
        "wall": 1.0,
        "solve_wall": 1.0,
        "time_limit": 30.0,
        **version,
    }


def _run(tmp_path, rows):
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    solu = tmp_path / "x.solu"
    solu.write_text("=opt= a 1.0\n=opt= b 2.0\n=opt= c 3.0\n=opt= gone 4.0\n")
    figdir = tmp_path / "figs"
    argv = ["--out", str(tmp_path), "--solu", str(solu), "--figdir", str(figdir)]
    return fig.main([*argv, "--instance-csv", str(_meta(tmp_path))]), figdir


def test_classes(tmp_path):
    classes, unknown = fig.load_classes(_meta(tmp_path))
    assert classes == {
        "a": ("integer", "general", "convex"),
        "b": ("continuous", "quadratic", "nonconvex"),
        "c": ("continuous", "general", "nonconvex"),
    }
    assert unknown == {"c"}
    with pytest.raises(ValueError, match="unknown probtype"):
        fig.load_classes(_meta(tmp_path, META.replace("QCP", "SDP")))


def test_counts_leave_out_an_instance_without_a_class(tmp_path):
    classes, _ = fig.load_classes(_meta(tmp_path))
    cost = {"d": np.array([1.0, 1.0, np.inf, 1.0]), "s": np.array([np.inf, 1.0, 1.0, 1.0])}
    labels, size, solved = fig.solved_by_class(["a", "gone", "b", "c"], cost, classes)
    assert labels == [c for c in fig.CLASSES if c in classes.values()]
    assert size.sum() == 3
    by = {k: dict(zip(labels, v.tolist(), strict=True)) for k, v in solved.items()}
    assert [by["d"][classes[n]] for n in "abc"] == [1, 0, 1]
    assert [by["s"][classes[n]] for n in "abc"] == [0, 1, 1]


def test_draws_both_figures(tmp_path, capsys):
    arms = ("discopt", "scip")
    objs = {"a": 1.0, "b": 2.0, "c": 3.0, "gone": 4.0}
    rc, figdir = _run(tmp_path, [_row(n, k, v) for n, v in objs.items() for k in arms])
    out = capsys.readouterr().out
    assert rc == 0
    assert "LEFT OUT, not in instancedata.csv: gone" in out
    assert {p.name for p in figdir.iterdir()} == {
        "minlplib_class_dots.png",
        "minlplib_class_radar.png",
    }


def test_wrong_answer_and_empty_run_fail(tmp_path):
    rc, _ = _run(tmp_path, [_row("a", "discopt", 9.0), _row("a", "scip", 1.0)])
    assert rc == 1
    rc, _ = _run(tmp_path, [_row("a", "discopt", 1.0)])  # no instance has both arms
    assert rc == 2
