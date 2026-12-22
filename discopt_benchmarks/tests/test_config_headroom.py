"""The configuration-headroom experiment: its statistics and its refusals.

``config_headroom.py`` decides whether a settings recommender is worth building, so the
two ways it could mislead are pinned here: calling timing noise headroom, and reporting
"no headroom" from a run that measured nothing.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "config_headroom", _ROOT / "discopt_benchmarks" / "scripts" / "config_headroom.py"
)
ch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch)

N, K = 200, 8
FAMS = [f"f{i}" for i in range(N)]


def _noise(seed, reps=2, sd=0.3):
    rng = np.random.default_rng(seed)
    level = rng.normal(1.0, 1.0, size=(N, 1, 1))
    return level + rng.normal(0.0, sd, size=(N, K, reps))


def test_noise_alone_is_not_headroom():
    """Identical configurations: the naive virtual best reports a gain, ours does not."""
    hs = [ch.headroom(_noise(s), FAMS, boot=400) for s in range(5)]
    assert min(h["naive_gain"] for h in hs) > 0.15
    assert max(abs(h["gain"]) for h in hs) < 0.08
    assert "GO" not in {ch.verdict(h["ci"], 0.10) for h in hs}


def test_planted_complementarity_is_found():
    s = _noise(1, sd=0.1)
    s[np.arange(N), np.arange(N) % K] -= 0.7  # each instance has its own best setting
    h = ch.headroom(s, FAMS, boot=400)
    assert h["gain"] == pytest.approx(1 - np.exp(-0.7 * 7 / 8), abs=0.05)
    assert ch.verdict(h["ci"], 0.10) == "GO"


def test_uniformly_better_setting_is_not_per_instance_headroom():
    """A better default is a reason to change the default, not to learn a selector."""
    s = _noise(2, sd=0.05)
    s[:, 3] -= 0.7
    h = ch.headroom(s, FAMS, boot=400)
    assert h["single_vs_default"] == pytest.approx(1 - np.exp(-0.7), abs=0.03)
    assert ch.verdict(h["ci"], 0.10) == "STOP"


def test_families_weigh_equally():
    s = np.zeros((101, 2, 2))
    s[:100, 1] = 1.0  # one family of 100 prefers the default
    s[100, 1] = -3.0  # one family of 1 prefers the other setting
    h = ch.headroom(s, ["big"] * 100 + ["small"], boot=50)
    assert h["config_vs_default"][1] == pytest.approx(1 - np.exp((1.0 - 3.0) / 2))


def test_verdict_boundaries():
    assert ch.verdict((0.11, 0.3), 0.10) == "GO"
    assert ch.verdict((-0.02, 0.09), 0.10) == "STOP"
    assert ch.verdict((0.05, 0.2), 0.10) == "INCONCLUSIVE"


def test_select_takes_one_per_family_first():
    names = [f"syn{i:02d}m" for i in range(50)] + ["alan", "4stufen", "nvs01", "nvs02"]
    got = ch.select_names(names, 4, seed=0)
    assert {ch.family(n) for n in got} == {"syn", "alan", "stufen", "nvs"}
    assert got == ch.select_names(names[::-1], 4, seed=0)
    assert len(ch.select_names(names, 999, seed=0)) == len(names)


def test_every_configured_variable_is_read_by_the_solver():
    """A misspelled variable would make a configuration a silent copy of the default."""
    src = "\n".join(p.read_text() for p in (_ROOT / "python" / "discopt").rglob("*.py"))
    used = {k for env in ch.CONFIGS.values() for k in env}
    assert used
    for k in used:
        assert re.search(rf'\(\s*"{k}"', src), f"{k} is never read"


# --- analyze, on synthetic rows ------------------------------------------------ #

NAMES = ["aa1", "bb1", "cc1"]


def _row(name, cfg, rep, **kw):
    row = {
        "name": name, "arm": f"{cfg}@{rep}", "env": ch.CONFIGS[cfg], "time_limit": 30.0,
        "discopt_file": "x", "solver_commit": "c", "solver_dirty": False, "status": "optimal",
        "objective": 1.0, "bound": 1.0, "verified": True, "solve_wall": 5.0, "parse_s": 0.0,
        "nodes": 10 if cfg == "default" else 20, "route": "r", "killed": None,
    }  # fmt: skip
    return {**row, **kw}


def _rows(**kw):
    return [_row(n, c, r, **kw) for n in NAMES for c in ("default", "python_rich") for r in (1, 2)]


def _analyze(tmp_path, rows, min_families="2"):
    (tmp_path / "names.txt").write_text("\n".join(NAMES))
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "s.solu").write_text("".join(f"=opt= {n} 1.0\n" for n in NAMES))
    (tmp_path / "i.csv").write_text("name;objsense\n" + "".join(f"{n};min\n" for n in NAMES))
    return ch.main(
        ["analyze", "--out", str(tmp_path), "--solu", str(tmp_path / "s.solu"),
         "--instancedata", str(tmp_path / "i.csv"), "--bootstrap", "50",
         "--min-families", min_families]
    )  # fmt: skip


def test_analyze_clean_run(tmp_path, capsys):
    assert _analyze(tmp_path, _rows()) == 0
    out = capsys.readouterr().out
    assert "VERDICT: STOP" in out and "3/3" in out


def test_analyze_removes_an_unsound_configuration(tmp_path, capsys):
    rows = _rows()
    for r in rows:
        if r["name"] == "aa1" and r["arm"] == "python_rich@2":
            r.update(objective=2.0, bound=2.0, solve_wall=0.1)
    assert _analyze(tmp_path, rows) == 1
    out = capsys.readouterr().out
    assert "UNSOUND python_rich on aa1" in out and "VERDICT" not in out


def test_analyze_gives_no_verdict_on_an_incomplete_run(tmp_path, capsys):
    assert _analyze(tmp_path, _rows()[:-1]) == 0
    assert "VERDICT: none, the run is incomplete" in capsys.readouterr().out


def test_analyze_gives_no_verdict_on_a_handful_of_families(tmp_path, capsys):
    assert _analyze(tmp_path, _rows(), min_families="50") == 0
    assert "VERDICT: none, 3 families is too few" in capsys.readouterr().out


def test_analyze_gives_no_verdict_when_nothing_changed(tmp_path, capsys):
    assert _analyze(tmp_path, _rows(nodes=10)) == 2
    assert "NO EFFECT SEEN" in capsys.readouterr().out


def test_analyze_refuses_a_broken_install(tmp_path):
    rows = [
        {k: v for k, v in r.items() if k != "discopt_file"}
        | {"error": "no result line", "status": None, "objective": None, "stderr_tail": "boom"}
        for r in _rows()
    ]
    with pytest.raises(SystemExit, match="broken install"):
        _analyze(tmp_path, rows)


def test_analyze_refuses_a_redefined_configuration(tmp_path):
    rows = _rows()
    rows[2]["env"] = {"DISCOPT_RLT": "2"}
    with pytest.raises(SystemExit, match="today's definition"):
        _analyze(tmp_path, rows)


def test_run_refuses_one_repetition_and_stray_settings(tmp_path, monkeypatch):
    base = ["run", "--corpus", "x", "--out", str(tmp_path)]
    with pytest.raises(SystemExit, match="at least 2"):
        ch.main([*base, "--reps", "1"])
    monkeypatch.setenv("DISCOPT_RLT", "1")
    with pytest.raises(SystemExit, match="unset"):
        ch.main(base)
