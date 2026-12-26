"""The BARON arm's trace parsing and status mapping (no GAMS needed).

``minlplib_baron_panel.py`` turns a GAMS ``traceopt=3`` record into a panel row that
``scip_parity_panel.classify`` scores. These tests pin the mapping that decides what
counts as a certificate: model status 1 is ``optimal``; 4, 10 and 19 assert
infeasibility; 5 (locally infeasible) does not; ``NA`` and the 1e300 sentinels become
``None`` rather than numbers.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bp = _load("minlplib_baron_panel")
panel = _load("scip_parity_panel")

HEADER = "* Trace Record Definition\n* GamsSolve\n*\n"


def _trace(ms, ss, obj, est, direction=0):
    return HEADER + (
        f"x.gms,MINLP,BARON,CONOPT,CPLEX,46381.6,{direction},25,27,12,87,3,NA,"
        f"{ms},{ss},{obj},{est},0.33,0,0,77,#\n"
    )


def test_parse_optimal_record():
    row = bp.row_from_trace(bp.parse_trace(_trace(1, 1, "48.98", "48.98")))
    assert row["status"] == "optimal" and row["objective"] == 48.98 and row["bound"] == 48.98
    assert row["solve_wall"] == 0.33 and row["nodes"] == 77 and row["maximize"] is False


@pytest.mark.parametrize(
    "ms,obj,want_status,want_obj",
    [
        (8, "5.0", "time_limit", 5.0),  # integer solution, bound open
        (2, "5.0", "time_limit", 5.0),  # locally optimal is not a certificate
        (4, "NA", "infeasible", None),
        (19, "NA", "infeasible", None),
        (5, "NA", "no_solution", None),  # locally infeasible asserts nothing
        (14, "1e+300", "no_solution", None),
    ],
)
def test_status_mapping(ms, obj, want_status, want_obj):
    row = bp.row_from_trace(bp.parse_trace(_trace(ms, 3, obj, "-1e+300")))
    assert row["status"] == want_status and row["objective"] == want_obj
    assert row["bound"] is None  # the -1e300 sentinel is no bound


def test_rows_score_with_the_panel_classifier():
    ref = {"opt": 48.98}
    opt = bp.row_from_trace(bp.parse_trace(_trace(1, 1, "48.98", "48.98")))
    assert panel.classify(opt, ref, False) == "solved"
    open_ = bp.row_from_trace(bp.parse_trace(_trace(8, 3, "50.0", "40.0")))
    assert panel.classify(open_, ref, False) == "feasible"
    # a bound above a known minimum is wrong, whatever the status
    bad = bp.row_from_trace(bp.parse_trace(_trace(8, 3, "50.0", "49.5")))
    assert panel.classify(bad, ref, False) == "wrong"
    mx = bp.row_from_trace(bp.parse_trace(_trace(1, 1, "3", "3", direction=1)))
    assert mx["maximize"] is True


def test_trace_must_hold_one_record():
    with pytest.raises(ValueError):
        bp.parse_trace(HEADER)
    with pytest.raises(ValueError):
        bp.parse_trace(_trace(1, 1, "1", "1") + _trace(1, 1, "1", "1").split("*\n")[-1])
