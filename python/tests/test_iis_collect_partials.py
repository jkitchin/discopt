"""collect_partials: at the portfolio's cut-off, members still running hand back
their last confirmed subsystem instead of being killed, and the incomplete
answers that could still end smaller get the anytime post-pass.

Measured on MIPcc27 neos-3426909-dingo (3600 s): CIB-l completed alone at 2368 s
with 1891; the five others were killed at the cut-off, CIB holding a confirmed
1867 (the Gurobi reference size). With collection the answer is 1867, passed by
the official checker with every element certified.
"""

import subprocess
import sys
import time

import numpy as np
import pytest
import scipy.sparse as sp
from discopt._iis_milp import (
    MilpIIS,
    _anytime_floor,
    _partials_to_polish,
    _post_pass,
    milp_iis_arrays,
)


def _arrays():
    # x <= 0 and x >= 1, x integer in [-10, 10], plus a redundant row x <= 5.
    A = sp.csr_matrix(np.array([[1.0], [1.0], [1.0]]))
    return (
        A,
        np.array([-1e20, 1.0, -1e20]),
        np.array([0.0, 1e20, 5.0]),
        {0: np.array([0]), 1: np.array([1]), 2: np.array([2])},
        np.array([-10.0]),
        np.array([10.0]),
        np.array([True]),
    )


# A member that would run for 600 s, checking its clock like the filter does, and
# then return the whole model as an incomplete answer (the whole model is
# infeasible, so that is a sound anytime answer).
_SLOW = """
import time, discopt._iis_milp as M
def slow(arrays, **kw):
    t_end = time.perf_counter() + 600.0
    while time.perf_counter() < t_end:
        time.sleep(0.02)
    return M.MilpIIS(constraints=[0, 1, 2], bounds=[(0, "lower"), (0, "upper")],
                     integrality=[0], complete=False, proven_irreducible=False)
M._milp_iis_arrays = slow
time.sleep(3.0)  # slow to start: the cut-off comes before the handler is armed
M._portfolio_child()
"""


def _slow_second_member(monkeypatch):
    real = subprocess.Popen
    calls = {"n": 0}

    def popen(args, *a, **kw):
        k = calls["n"]
        calls["n"] += 1
        if k == 1 and list(args[:2]) == [sys.executable, "-c"]:
            prefix = args[2].split("from discopt._iis_milp import")[0]
            args = [sys.executable, "-c", prefix + "\n" + _SLOW]
        return real(args, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", popen)
    return calls


def _run(collect):
    return milp_iis_arrays(
        _arrays(),
        iis_engine="highs",
        portfolio=("ICB", "ICB-r"),
        workers=2,
        threads=2,
        total_time_limit=900.0,
        grace=1.0,
        grace_window=(0.0, 0.0),
        collect_partials=collect,
    )


def test_cut_member_hands_back_its_answer(monkeypatch):
    calls = _slow_second_member(monkeypatch)
    t0 = time.perf_counter()
    res = _run(True)
    assert time.perf_counter() - t0 < 60, "the cut member must stop at the signal"
    assert calls["n"] >= 2, calls
    assert sorted(res.constraints) == [0, 1]
    out = {m["order"]: m for m in res.members}
    assert out["ICB"]["outcome"] == "ok" and out["ICB"]["complete"] is True
    assert out["ICB-r"]["outcome"] == "cut", res.members
    assert out["ICB-r"]["complete"] is False and out["ICB-r"]["size"] == 6
    assert "cut_s" in out["ICB-r"]
    # Its answer is kept as a confirmed fallback, as any incomplete answer is.
    assert any(sorted(f.constraints) == [0, 1, 2] for f in res.fallbacks or [])


def test_without_collection_the_member_is_abandoned(monkeypatch):
    _slow_second_member(monkeypatch)
    res = _run(False)
    out = {m["order"]: m["outcome"] for m in res.members}
    assert out == {"ICB": "ok", "ICB-r": "abandoned"}, res.members


def _two_cores():
    # Rows 0, 1: x <= 0, x >= 1 (IIS of 2). Rows 2, 3, 4: y <= 0, y + z >= 1,
    # z <= 0 (IIS of 3). Continuous columns in [-10, 10].
    A = sp.csr_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0],
            ]
        )
    )
    return (
        A,
        np.array([-1e20, 1.0, -1e20, 1.0, -1e20]),
        np.array([0.0, 1e20, 0.0, 1e20, 0.0]),
        {i: np.array([i]) for i in range(5)},
        np.full(3, -10.0),
        np.full(3, 10.0),
        np.zeros(3, dtype=bool),
    )


@pytest.mark.parametrize("collect, want", [(True, [0, 1]), (False, [2, 3, 4])])
def test_post_pass_takes_a_smaller_partial(collect, want):
    partial = MilpIIS(
        constraints=[0, 1], bounds=[], integrality=[], complete=False, proven_irreducible=False
    )
    res = MilpIIS(constraints=[2, 3, 4], bounds=[], integrality=[], fallbacks=[partial])
    out = _post_pass(
        _two_cores(),
        res,
        None,
        1,
        None,
        time.perf_counter() + 60.0,
        1e-6,
        30.0,
        "highs",
        collect,
    )
    assert sorted(out.constraints) == want


def test_anytime_floor_and_pruning():
    # 2 rows, bounds on continuous column 5 and integer column 7, integer 7 held.
    r = MilpIIS(
        constraints=[0, 1],
        bounds=[(5, "lower"), (7, "lower"), (7, "upper")],
        integrality=[7],
        complete=False,
    )
    assert _anytime_floor(r) == 3  # rows + the continuous column's bound
    big = MilpIIS(constraints=list(range(10)), bounds=[], integrality=[], complete=False)
    done = MilpIIS(constraints=[0, 1, 2], bounds=[], integrality=[], complete=True)
    best = MilpIIS(constraints=[0, 1, 2, 3], bounds=[], integrality=[], fallbacks=[big, r, done])
    # r (floor 3 < 4) can still win; big (floor 10) and the complete answer cannot.
    assert _partials_to_polish(best) == [r]
    assert _partials_to_polish(MilpIIS([0], [], [], complete=False, fallbacks=[r])) == []


def test_collect_partials_needs_a_portfolio():
    with pytest.raises(ValueError, match="collect_partials"):
        milp_iis_arrays(_arrays(), collect_partials=True)


def test_entry_collects_partials(tmp_path, monkeypatch):
    import discopt._iis_milp as engine
    import discopt.mipcc as mipcc

    seen = []

    def capture(*a, **k):
        seen.append(k.get("collect_partials", "missing"))
        raise TimeoutError("stop here")

    monkeypatch.setattr(engine, "milp_iis_arrays", capture)
    mps = tmp_path / "m.mps"
    mps.write_text(
        "NAME m\nROWS\n N obj\n L r0\n G r1\nCOLUMNS\n"
        "    MARKER 'MARKER' 'INTORG'\n    x obj 1 r0 1\n    x r1 1\n"
        "    MARKER 'MARKER' 'INTEND'\nRHS\n    rhs r0 0 r1 1\n"
        "BOUNDS\n LO bnd x -10\n UP bnd x 10\nENDATA\n"
    )
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    monkeypatch.delenv("MIPCC_COLLECT_PARTIALS", raising=False)
    assert mipcc.main([str(mps), str(tmp_path / "a.json")]) == 0
    monkeypatch.setenv("MIPCC_COLLECT_PARTIALS", "0")
    assert mipcc.main([str(mps), str(tmp_path / "b.json")]) == 0
    assert seen == [True, False]


# A post-pass worker that ignores its deadline on the 2-row partial (as a HiGHS
# solve in flight or a stuck worker would) and is normal otherwise.
_STUCK = """
import time, discopt._iis_milp as M
real = M._polish
def polish(arrays, res, **kw):
    if sorted(res.constraints) == [0, 1]:
        time.sleep(600.0)
    return real(arrays, res, **kw)
M._polish = polish
M._portfolio_child()
"""


def test_parallel_partial_post_pass_is_capped(monkeypatch):
    """enlight11 (3600 s): an uncapped partial's post-pass ran ~800 s for nothing."""
    import discopt._iis_milp as M

    real = subprocess.Popen

    def popen(args, *a, **kw):
        if list(args[:2]) == [sys.executable, "-c"]:
            prefix = args[2].split("from discopt._iis_milp import")[0]
            args = [sys.executable, "-c", prefix + "\n" + _STUCK]
        return real(args, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(M, "_PARTIAL_POLISH_S", 1.0)
    monkeypatch.setattr(M, "_COLLECT_WAIT_S", 1.0)
    partial = MilpIIS(
        constraints=[0, 1], bounds=[], integrality=[], complete=False, proven_irreducible=False
    )
    res = MilpIIS(constraints=[2, 3, 4], bounds=[], integrality=[], fallbacks=[partial])
    t0 = time.perf_counter()
    out = M._polish_answers_parallel(
        _two_cores(),
        res,
        2,
        time.perf_counter() + 120.0,
        dict(cert_tol=1e-6, time_limit=30.0, engine="highs"),
        partials=[partial],
    )
    assert time.perf_counter() - t0 < 30.0, "the stuck partial post-pass was not cut at its cap"
    assert sorted(out.constraints) == [2, 3, 4]


def test_sequential_partial_post_pass_gets_the_cap(monkeypatch):
    import discopt._iis_milp as M

    seen = []
    real = M._polish

    def polish(arrays, r, **kw):
        if not r.complete:
            seen.append(kw["deadline"] - time.perf_counter())
        return real(arrays, r, **kw)

    monkeypatch.setattr(M, "_polish", polish)
    partial = MilpIIS(
        constraints=[0, 1], bounds=[], integrality=[], complete=False, proven_irreducible=False
    )
    res = MilpIIS(constraints=[2, 3, 4], bounds=[], integrality=[], fallbacks=[partial])
    M._post_pass(
        _two_cores(), res, None, 1, None, time.perf_counter() + 600.0, 1e-6, 30.0, "highs", True
    )
    assert len(seen) == 1 and seen[0] <= M._PARTIAL_POLISH_S + 1e-6, seen
