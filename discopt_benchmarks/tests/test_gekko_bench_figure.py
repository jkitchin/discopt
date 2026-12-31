"""The scoring behind the figure of discopt against the solvers of GEKKO."""

import json

import pytest
from discopt_benchmarks.scripts import gekko_bench_figure as fig

INSTANCES = {
    "a": {"nbinvars": "3", "nintvars": "0", "probtype": "MBNLP", "convex": "False"},
    "b": {"nbinvars": "", "nintvars": "", "probtype": "QCP", "convex": "True"},
}


def _row(case, arm, seconds=0.5, verdict="matched", said="optimal"):
    if arm == "discopt":
        said = f"0 discopt-solver 0.1.0: {said}"
    return {
        "case": case,
        "arm": arm,
        "elapsed_s": seconds,
        "verdict": verdict,
        "termination": said,
        "limit_s": 30.0,
    }


def _write(path, rows):
    (path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _rows():
    whole = [a for a in fig.ARMS if a not in fig.CONTINUOUS_ONLY]
    return [_row("X2/a", a) for a in whole] + [_row("X2/b", a) for a in fig.ARMS]


def test_found_fast_and_proved_are_counted_apart(tmp_path):
    rows = _rows()
    rows[0] = _row("X2/a", "discopt", seconds=2.0)
    rows[1] = _row("X2/a", "SCIP", seconds=36.0)  # later than the limit allows
    rows[2] = _row("X2/a", "EOPT", said="feasible")
    _write(tmp_path, rows)
    models, limit = fig.load(tmp_path)
    size, have = fig.count(models, INSTANCES, limit, late=5.0)
    cls = ("integer", "general", "nonconvex")
    assert size == {
        cls: 1,
        cls[:1]: 1,
        ("continuous", "quadratic", "convex"): 1,
        ("continuous",): 1,
    }
    got = {a: [have[cls, a, p] for p in fig.PANELS] for a in ("discopt", "SCIP", "EOPT", "CPOPT")}
    # CPOPT says "optimal" of a local solution, which proves nothing.
    assert got == {"discopt": [1, 0, 1], "SCIP": [0, 0, 0], "EOPT": [1, 1, 0], "CPOPT": [1, 1, 0]}


def test_arms_on_different_models_are_refused(tmp_path):
    _write(tmp_path, _rows()[1:])
    models, limit = fig.load(tmp_path)
    with pytest.raises(SystemExit, match="discopt"):
        fig.count(models, INSTANCES, limit, late=5.0)


def test_markers_that_would_overlap_move_apart():
    shift = fig.spread({"discopt": 50.0, "SCIP": 50.0, "EOPT": 90.0}, 3.0, 40.0)
    assert shift["discopt"] == shift["EOPT"] == 0
    assert abs(shift["SCIP"]) * 40 >= 8.3
