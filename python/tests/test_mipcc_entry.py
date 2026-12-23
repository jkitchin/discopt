"""The MIPcc27 entry program (``python -m discopt.mipcc INSTANCE SOLUTION``).

The competition discards a run that exits non-zero, times out, or leaves no
solution, and rejects a whole file for one wrong certificate
(``PROGRAM_INTERFACE.md`` / ``SOLUTION_FORMAT.md`` of the MIPcc27 kit). These
tests pin those properties: the written file follows the format (relaxed
elements listed, kept ones certified by the checker's own rule), a failing or
out-of-time engine still exits 0 with the whole model as the answer, and the
watchdog ends the process before the limit.
"""

import json
import os
import subprocess
import sys
import textwrap

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import mipcc

highspy = pytest.importorskip("highspy")


def _readme_example(tmp_path):
    """SOLUTION_FORMAT.md's example: c1 and c2 conflict, c3 is redundant."""
    m = dm.Model("ex")
    x1 = m.integer("x1", lb=0, ub=10)
    x2 = m.integer("x2", lb=0, ub=10)
    m.subject_to(x1 + x2 <= 1.5, name="c1")
    m.subject_to(x1 + x2 >= 2.5, name="c2")
    m.subject_to(x1 - x2 <= 0, name="c3")
    m.minimize(0 * x1)
    path = tmp_path / "ex.mps"
    m.to_mps(str(path))
    return str(path)


def _check(data, doc):
    """Independent re-implementation of the checker's certificate rule on the
    written file (names, not indices); returns the number of certificates checked."""
    rn, cn = data["row_names"], data["col_names"]
    col = {c: j for j, c in enumerate(cn)}
    A = data["A"].toarray()
    rows = doc.get("rows", {})
    cols = doc.get("columns", {})

    def kept(entry):
        return entry.get("action", "keep") == "keep"

    keep_row = [kept(rows.get(r, {})) for r in rn]
    held = [
        bool(data["is_int"][j]) and kept(cols.get(c, {}).get("integrality", {}))
        for j, c in enumerate(cn)
    ]
    lb_k = [held[j] or kept(cols.get(c, {}).get("lower_bound", {})) for j, c in enumerate(cn)]
    ub_k = [held[j] or kept(cols.get(c, {}).get("upper_bound", {})) for j, c in enumerate(cn)]

    def viol(x, skip):
        act = A @ x
        v = []
        for i, r in enumerate(rn):
            if keep_row[i] and ("row", r) != skip:
                lo, hi = data["row_lo"][i], data["row_hi"][i]
                v.append(max(lo - act[i] if lo > -1e20 else 0, act[i] - hi if hi < 1e20 else 0))
        for j, c in enumerate(cn):
            if lb_k[j] and ("lb", c) != skip and data["col_lb"][j] > -1e20:
                v.append(data["col_lb"][j] - x[j])
            if ub_k[j] and ("ub", c) != skip and data["col_ub"][j] < 1e20:
                v.append(x[j] - data["col_ub"][j])
            if held[j] and ("int", c) != skip:
                v.append(abs(x[j] - round(x[j])))
        return max(v, default=0.0)

    def point(cert):
        x = np.zeros(len(cn))
        for name, val in cert.items():
            x[col[name]] = val
        return x

    n = 0
    for r, e in rows.items():
        if "certificate" in e:
            x = point(e["certificate"])
            i = rn.index(r)
            act = A[i] @ x
            own = max(data["row_lo"][i] - act, act - data["row_hi"][i])
            assert viol(x, ("row", r)) <= 1e-5 and own > 1e-5, r
            n += 1
    for c, e in cols.items():
        j = col[c]
        for key, tag in (("lower_bound", "lb"), ("upper_bound", "ub"), ("integrality", "int")):
            if "certificate" in e.get(key, {}):
                x = point(e[key]["certificate"])
                if tag == "int":
                    held[j] = False
                    own = abs(x[j] - round(x[j]))
                    assert viol(x, ("int", c)) <= 1e-5 and own > 1e-5, c
                    held[j] = True
                else:
                    own = data["col_lb"][j] - x[j] if tag == "lb" else x[j] - data["col_ub"][j]
                    assert viol(x, (tag, c)) <= 1e-5 and own > 1e-5, c
                n += 1
    return n


@pytest.mark.smoke
def test_readme_example_gives_a_certified_iis_in_the_competition_format(tmp_path, monkeypatch):
    inst = _readme_example(tmp_path)
    out = tmp_path / "sol.json"
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    monkeypatch.setenv("MIPCC_THREADS", "2")
    assert mipcc.main([inst, str(out)]) == 0
    doc = json.loads(out.read_text())
    assert set(doc) <= {"rows", "columns"}
    rows = doc["rows"]
    assert rows["c3"] == {"action": "relax"}
    assert rows["c1"]["action"] == "keep" and rows["c2"]["action"] == "keep"
    # Integralities and the integer columns' bounds are not needed: relaxed and
    # listed as such (unlisted would mean "keep").
    for c in ("x1", "x2"):
        assert doc["columns"][c]["integrality"] == {"action": "relax"}
        assert doc["columns"][c]["lower_bound"] == {"action": "relax"}
        assert doc["columns"][c]["upper_bound"] == {"action": "relax"}
    assert _check(mipcc.read_mps(inst), doc) == 2  # both kept rows certified


def test_record_line_reports_irreducibility_and_uncertified_elements(tmp_path, monkeypatch, capsys):
    """The bench record says whether the answer was proven irreducible and how
    many kept elements were written with no certificate (pre-#2339 main gave
    complete answers with, e.g., 14 of 20 uncertified on MIPcc27 osun)."""
    inst = _readme_example(tmp_path)
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    monkeypatch.setenv("MIPCC_THREADS", "2")
    assert mipcc.main([inst, str(tmp_path / "sol.json")]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("mipcc: {")]
    assert len(lines) == 1
    rec = json.loads(lines[0][len("mipcc: ") :])
    assert rec["complete"] is True and rec["proven"] is True
    assert rec["size"] == 2 and rec["n_uncertified"] == 0


def test_certificate_rule_matches_the_checker():
    data = dict(
        A=__import__("scipy.sparse").sparse.csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0]])),
        row_lo=np.array([-1e20, 2.5]),
        row_hi=np.array([1.5, 1e20]),
        col_lb=np.array([0.0, 0.0]),
        col_ub=np.array([10.0, 10.0]),
        is_int=np.array([False, False]),
    )
    rows = np.array([True, True])
    none = np.zeros(2, dtype=bool)
    ok = mipcc.certificate_ok
    # Drops c1: (3, 0) satisfies c2 and violates c1 by 1.5.
    assert ok(data, rows, none, none, none, ("constraint", 0), np.array([3.0, 0.0]))
    # Within the 1e-5 tolerance of c1: it does not violate c1, so it proves nothing.
    assert not ok(data, rows, none, none, none, ("constraint", 0), np.array([1.5 + 5e-6, 0.0]))
    # Violates the other kept row (c2) by more than the tolerance.
    assert not ok(data, rows, none, none, none, ("constraint", 0), np.array([2.0, 0.0]))
    # Inside the checker's tolerance but at its edge: dropped, not risked. c1
    # violated by 1.5e-5 (> 1e-5, but not > 2e-5), and c2 satisfied but with
    # another row violated by 0.8e-5 (<= 1e-5, but not <= 0.5e-5).
    only_c1 = np.array([True, False])
    assert not ok(data, only_c1, none, none, none, ("constraint", 0), np.array([1.5 + 1.5e-5, 0.0]))
    assert ok(data, only_c1, none, none, none, ("constraint", 0), np.array([1.5 + 3e-5, 0.0]))
    data3 = dict(data, row_lo=np.array([-1e20, 2.5 + 0.8e-5]))
    assert not ok(data3, rows, none, none, none, ("constraint", 0), np.array([3.0, -0.5]))


@pytest.mark.parametrize("exc", [TimeoutError("budget"), RuntimeError("engine bug")])
def test_engine_failure_still_exits_zero_with_the_whole_model(tmp_path, monkeypatch, exc, capsys):
    inst = _readme_example(tmp_path)
    out = tmp_path / "sol.json"

    def boom(*a, **k):
        raise exc

    import discopt._iis_milp as engine

    monkeypatch.setattr(engine, "milp_iis_arrays", boom)
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    assert mipcc.main([inst, str(out)]) == 0
    assert json.loads(out.read_text()) == {}  # every element kept: the full model
    assert "full model" in capsys.readouterr().out


def test_watchdog_exits_before_the_limit(tmp_path):
    inst = _readme_example(tmp_path)
    out = tmp_path / "sol.json"
    script = tmp_path / "slow.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import sys, time
            import discopt._iis_milp as engine
            from discopt import mipcc
            engine.milp_iis_arrays = lambda *a, **k: time.sleep(600)
            sys.exit(mipcc.main([{inst!r}, {str(out)!r}]))
            """
        )
    )
    env = dict(os.environ, MIPCC_TIME_LIMIT="12")
    p = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=60, env=env
    )
    assert p.returncode == 0, p.stderr
    assert "hard stop" in p.stdout
    assert json.loads(out.read_text()) == {}
    lo, hard = mipcc.budget(12.0)
    assert hard < 12.0 and lo < hard


def test_solution_is_a_world_readable_regular_file_replacing_a_symlink(tmp_path):
    """PROGRAM_INTERFACE.md: SOLUTION must be a regular file (a symlink is
    rejected), and the harness, running as another uid than the container's,
    must be able to read it. mkstemp's 0600 made the answer unreadable to it."""
    target = tmp_path / "elsewhere.json"
    target.write_text("untouched")
    out = tmp_path / "sol.json"
    out.symlink_to(target)
    mipcc.write_atomic(str(out), {"rows": {}})
    st = os.lstat(out)
    import stat

    assert stat.S_ISREG(st.st_mode), "the symlink must be replaced, not written through"
    assert stat.S_IMODE(st.st_mode) == 0o644
    assert target.read_text() == "untouched"
    assert json.loads(out.read_text()) == {"rows": {}}
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".mipcc_")] == []


def test_budget_leaves_a_margin():
    for limit in (12.0, 60.0, 600.0, 3600.0):
        engine, hard = mipcc.budget(limit)
        assert engine < hard < limit
    assert mipcc.budget(3600.0)[0] >= 3420.0  # a margin, not a large share of the hour


def test_budget_leaves_time_for_the_checker_settings_re_solve_2225():
    """An engine that runs to its budget must still leave the checker-settings
    re-solve of its answer some time before the exit margin. With a 10 s floor on
    the margin that window was 0 s at every limit up to 200 s, so on MIPcc27 `dell`
    at 120 s an answer the official checker rejects (feasible within 1e-5) was
    written unchecked."""
    for limit in (40.0, 60.0, 120.0, 200.0, 600.0, 3600.0):
        engine, hard = mipcc.budget(limit)
        assert hard - mipcc._EXIT_MARGIN_S - engine >= 5.0, limit
    # Four public instances needed 16-33 s at 600 s, where the window was 10 s.
    assert mipcc.budget(600.0) == (540.0, 585.0)
    assert mipcc.budget(3600.0) == (3420.0, 3540.0)


def test_watchdog_stands_down_after_an_in_process_main(tmp_path):
    """A watchdog left behind by an in-process main() killed the pytest worker
    that ran it, mid-way through an unrelated test, when the hard stop came."""
    inst = _readme_example(tmp_path)
    out = tmp_path / "sol.json"
    script = tmp_path / "inproc.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import time
            from discopt import mipcc
            assert mipcc.main([{inst!r}, {str(out)!r}]) == 0
            time.sleep(10)  # past the hard stop (limit 12 s, launch to here)
            print("ALIVE")
            """
        )
    )
    env = dict(os.environ, MIPCC_TIME_LIMIT="12")
    p = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=90, env=env
    )
    assert p.returncode == 0, p.stderr
    assert "ALIVE" in p.stdout and "hard stop" not in p.stdout


def test_an_in_process_call_long_after_import_keeps_its_budget(tmp_path):
    """The hard stop was measured from the module's import: an in-process call
    made later than the limit after the import found it already past, and the
    watchdog os._exit'ed the caller (a pytest worker, in the smoke run)."""
    inst = _readme_example(tmp_path)
    out = tmp_path / "sol.json"
    script = tmp_path / "late.py"
    script.write_text(
        textwrap.dedent(
            f"""
            from discopt import mipcc
            mipcc._T_LAUNCH -= 1000.0  # imported "1000 s ago", limit 60 s
            assert mipcc.main([{inst!r}, {str(out)!r}]) == 0
            print("ALIVE")
            """
        )
    )
    env = dict(os.environ, MIPCC_TIME_LIMIT="60")
    p = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=env
    )
    assert p.returncode == 0, p.stderr
    assert "ALIVE" in p.stdout and "hard stop" not in p.stdout
    assert json.loads(out.read_text())["rows"]["c3"] == {"action": "relax"}


def test_checker_settings_catch_a_subsystem_feasible_within_tolerance():
    """#2145 review (borderline zone): a set infeasible in truth -- an integer
    column with ub = 2.9999999 and a row x >= 3 -- is feasible within the
    checker's 1e-5, so submitting it would fail the run. The entry re-solves the
    final set with the checker's own settings and rejects it; a clearly
    infeasible set is accepted."""
    from types import SimpleNamespace

    import scipy.sparse as sp

    def data(ub):
        return dict(
            A=sp.csr_matrix(np.array([[1.0]])),
            row_lo=np.array([3.0]),
            row_hi=np.array([1e20]),
            col_lb=np.array([0.0]),
            col_ub=np.array([ub]),
            is_int=np.array([True]),
        )

    res = SimpleNamespace(constraints=[0], bounds=[], integrality=[0])
    assert mipcc.checker_rejects(data(2.9999999), res, 30.0) is True
    assert mipcc.checker_rejects(data(2.5), res, 30.0) is False


def test_the_answer_is_written_before_the_checker_settings_solve(tmp_path, monkeypatch, capsys):
    """#2145 follow-up: the checker-settings solve ran before the answer was
    written, so an overrun into the watchdog (or an exception) left only the
    full-model fallback on disk. Now the answer is on disk while it runs."""
    inst = _readme_example(tmp_path)
    out = tmp_path / "sol.json"
    seen = {}

    def checking(data, sub, time_limit, cancel=None):
        seen["on_disk"] = json.loads(out.read_text())
        seen["time_limit"] = time_limit
        raise RuntimeError("checker-settings solve failed")

    monkeypatch.setattr(mipcc, "checker_verdict", checking)
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "3600")
    assert mipcc.main([inst, str(out)]) == 0  # the failure is reported, exit 0
    assert seen["on_disk"]["rows"]["c3"] == {"action": "relax"}  # the answer, not {}
    assert json.loads(out.read_text()) == seen["on_disk"]  # and it stays
    # ... and the failure message names what is on disk, not "the full model".
    printed = capsys.readouterr().out
    assert "answer is the confirmed subsystem" in printed
    assert "full model" not in printed
    assert seen["time_limit"] <= mipcc.CHECKER_RACE_CAP_S


def _gap_data():
    """A model with two conflicts (#2225 held-out run, netlib gran): rows 0-1,
    ``x >= 1`` and ``x <= 1 - 8e-6``, are infeasible in truth but feasible within
    the checker's absolute 1e-5; rows 2-4, ``y1 + y2 >= 3``, ``y1 <= 1``,
    ``y2 <= 1``, are infeasible to the checker too."""
    import scipy.sparse as sp

    A = sp.csr_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
    )
    big = 1e20
    return dict(
        A=A,
        row_lo=np.array([1.0, -big, 3.0, -big, -big]),
        row_hi=np.array([big, 1.0 - 8e-6, big, 1.0, 1.0]),
        col_lb=np.array([-10.0, 0.0, 0.0]),
        col_ub=np.array([10.0, 10.0, 10.0]),
        is_int=np.zeros(3, dtype=bool),
        row_names=["g1", "g2", "c1", "c2", "c3"],
        col_names=["x", "y1", "y2"],
    )


def test_checker_verdict_mirrors_the_checker_on_a_tolerance_gap():
    """The gap pair is "feasible" to the checker's solve (with a point within 1e-5),
    the clear conflict "infeasible"."""
    from types import SimpleNamespace

    data = _gap_data()
    gap = SimpleNamespace(constraints=[0, 1], bounds=[], integrality=[])
    v, x = mipcc.checker_verdict(data, gap, 30.0)
    assert v == "feasible" and x is not None
    assert abs(x[0] - 1.0) <= 1e-5
    clear = SimpleNamespace(constraints=[2, 3, 4], bounds=[], integrality=[])
    assert mipcc.checker_verdict(data, clear, 30.0)[0] == "infeasible"


def test_a_rejected_answer_is_repaired_not_replaced_by_the_full_model():
    """#2225 held-out run (netlib qual / gran): the engine's answer is infeasible in
    truth but feasible within the checker's 1e-5, and pre-fix main then wrote the
    whole model. With no confirmed fallback, the entry adds back the elements the
    checker's point violates and filters the result with the checker's own solve:
    here exactly the clear conflict, which the checker passes."""
    import time
    from types import SimpleNamespace

    data = _gap_data()
    res = SimpleNamespace(
        constraints=[0, 1], bounds=[], integrality=[], certificates={}, fallbacks=None
    )
    log: dict = {}
    got = mipcc._checked_answer(data, res, time.perf_counter() + 60.0, log)
    assert got is not None and log["chosen"] == "repair", log
    assert got.constraints == [2, 3, 4] and got.bounds == [] and got.integrality == []
    assert mipcc.checker_verdict(data, got, 30.0)[0] == "infeasible"


def test_a_rejected_answer_falls_back_to_a_confirmed_alternative():
    """A confirmed fallback the checker passes is preferred to a repair."""
    import time
    from types import SimpleNamespace

    data = _gap_data()
    alt = SimpleNamespace(constraints=[2, 3, 4], bounds=[], integrality=[], certificates={})
    res = SimpleNamespace(
        constraints=[0, 1], bounds=[], integrality=[], certificates={}, fallbacks=[alt]
    )
    log: dict = {}
    assert mipcc._checked_answer(data, res, time.perf_counter() + 60.0, log) is alt
    assert log == {"verdicts": ["feasible", "infeasible"], "chosen": "fallback 1"}


def _race(monkeypatch, verdicts, n_fallbacks=1, window=1.5, threads=4):
    """``_checked_answer`` on an answer of 2 rows and fallbacks of 3, 4, ... (the
    gap model has 5 rows), with ``checker_verdict`` scripted by row count: a missing
    entry never decides. Returns ``(chosen size or None, log, rejected, threads)``."""
    import time
    from types import SimpleNamespace

    def verdict(data, sub, time_limit, cancel=None):
        v = verdicts.get(len(sub.constraints))
        if v is not None:
            return v, None
        stop = time.perf_counter() + time_limit
        while time.perf_counter() < stop and not (cancel is not None and cancel.is_set()):
            time.sleep(0.005)
        return "timeout", None

    def cand(size, **kw):
        return SimpleNamespace(
            constraints=list(range(size)), bounds=[], integrality=[], certificates={}, **kw
        )

    monkeypatch.setattr(mipcc, "checker_verdict", verdict)
    monkeypatch.setattr(mipcc, "CHECKER_RACE_AFTER_S", 0.1)
    monkeypatch.setattr(mipcc, "_repair", lambda *a, **k: None)
    log, rejected, started = {}, [], []
    got = mipcc._checked_answer(
        _gap_data(),
        cand(2, fallbacks=[cand(3 + k) for k in range(n_fallbacks)]),
        time.perf_counter() + window,
        log,
        on_reject=lambda: rejected.append(1),
        threads=threads,
        started=started,
    )
    for t in started:
        t.join(5.0)
        assert not t.is_alive()  # every solve is told to stop
    return None if got is None else len(got.constraints), log, bool(rejected), len(started)


def test_an_undecided_answer_gives_way_to_a_smaller_set_than_the_whole_model(monkeypatch):
    """Public instances 3, 13 and 22 at 600 s: the checker-settings solve of the
    answer ran out of time, its fallbacks were never tried, and the whole model was
    written. A fallback found infeasible in the meantime is the answer instead."""
    size, log, rejected, _ = _race(monkeypatch, {3: "infeasible", 5: "infeasible"})
    assert size == 3 and not rejected
    assert log == {
        "verdicts": ["timeout", "infeasible"],
        "whole": "infeasible",
        "chosen": "fallback 1",
    }


def test_an_undecided_answer_loses_only_to_a_verified_whole_model(monkeypatch):
    """With no subsystem decided, the whole model is written only if the checker's
    solve finds IT infeasible: undecided too, it is no safer than the answer."""
    assert _race(monkeypatch, {5: "infeasible"})[0] is None
    size, log, rejected, _ = _race(monkeypatch, {})
    assert size == 2 and not rejected and log["undecided"] is True


@pytest.mark.parametrize("bad", ["feasible", "unknown"])
def test_a_rejected_answer_is_never_kept(monkeypatch, bad):
    """A genuine failure (a point within 1e-5, a solve error) is not a timeout: the
    answer goes, whether or not anything else is decided."""
    assert _race(monkeypatch, {2: bad})[::2] == (None, True)
    assert _race(monkeypatch, {2: bad, 3: bad, 4: "infeasible"}, n_fallbacks=2)[0] == 4


def test_a_decided_answer_is_checked_alone(monkeypatch):
    size, log, _, n = _race(monkeypatch, {2: "infeasible"})
    assert size == 2 and n == 1 and log == {"verdicts": ["infeasible"], "chosen": "answer"}


def test_checker_verdict_tells_a_timeout_from_a_failure():
    import threading
    from types import SimpleNamespace

    data = _gap_data()
    clear = SimpleNamespace(constraints=[2, 3, 4], bounds=[], integrality=[])
    assert mipcc.checker_verdict(data, clear, 0.0)[0] == "timeout"
    stop = threading.Event()
    stop.set()
    assert mipcc.checker_verdict(data, clear, 30.0, cancel=stop)[0] == "timeout"


def test_the_whole_model_is_on_disk_when_it_beats_an_undecided_answer(tmp_path, monkeypatch):
    """An undecided answer stays on disk while the others are checked; when the whole
    model wins, the file must say so."""
    inst = _readme_example(tmp_path)
    out = tmp_path / "sol.json"
    monkeypatch.setattr(mipcc, "_checked_answer", lambda *a, **k: None)
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    assert mipcc.main([inst, str(out)]) == 0
    assert json.loads(out.read_text()) == {}


def test_the_entry_writes_a_checker_infeasible_answer_on_a_tolerance_gap(tmp_path, monkeypatch):
    """End to end on the gap model (as an MPS file): pre-fix main wrote the whole
    model (``{}``); now the answer on disk is one the checker's solve finds
    infeasible, and smaller than the whole model."""
    m = dm.Model("gap")
    x = m.continuous("x", lb=-10, ub=10)
    y1 = m.continuous("y1", lb=0, ub=10)
    y2 = m.continuous("y2", lb=0, ub=10)
    m.subject_to(x >= 1, name="g1")
    m.subject_to(x <= 1 - 8e-6, name="g2")
    m.subject_to(y1 + y2 >= 3, name="c1")
    m.subject_to(y1 <= 1, name="c2")
    m.subject_to(y2 <= 1, name="c3")
    m.minimize(0 * x)
    inst = str(tmp_path / "gap.mps")
    m.to_mps(inst)
    data = mipcc.read_mps(inst)
    assert data["row_hi"][data["row_names"].index("g2")] == 1 - 8e-6  # read exactly
    out = tmp_path / "sol.json"
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    monkeypatch.setenv("MIPCC_THREADS", "2")
    assert mipcc.main([inst, str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc != {}  # not the whole model
    kept = [r for r in data["row_names"] if doc["rows"][r].get("action", "keep") == "keep"]
    assert kept == ["c1", "c2", "c3"], kept


def test_a_checker_solve_error_is_a_predicted_failure(tmp_path, monkeypatch, capsys):
    """#2225 held-out run (chinneck misc06inf): HiGHS ended the checker-settings
    solve of the answer in ``kError`` ("untransformed violations"), pre-fix main
    raised, and the answer stayed on disk -- and the official checker, making the
    same solve, scored it UNKNOWN (a failure). Stub: the solve of the answer's
    two rows errors; any other set solves normally. The entry must not write the
    answer the checker errs on."""
    inst = _readme_example(tmp_path)
    out = tmp_path / "sol.json"
    real = mipcc.run_checked
    errored = []

    def run(h):
        if h.getLp().num_row_ == 2:  # the answer {c1, c2}
            errored.append(1)
            return highspy.HighsStatus.kError  # no solve: no status, no point
        return real(h)

    monkeypatch.setattr(mipcc, "run_checked", run)
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    monkeypatch.setenv("MIPCC_THREADS", "2")
    assert mipcc.main([inst, str(out)]) == 0
    assert errored
    doc = json.loads(out.read_text())
    printed = capsys.readouterr().out
    assert "run failed" not in printed
    # Not the answer {c1, c2} the checker errs on: c3 is added back (a set the
    # checker's solve finds infeasible), or at worst the whole model.
    assert doc == {} or doc["rows"]["c3"]["action"] == "keep"
    assert doc != {}  # the repair found a smaller one


def test_entry_iis_probes_follow_the_engine_switch(tmp_path, monkeypatch, capsys):
    """The entry's probes follow ``DISCOPT_LP_ENGINE``: the Rust driver under ``auto``
    since #2868 (#2225 had given the entry its own HiGHS choice, later folded into the
    switch), and an explicit ``DISCOPT_IIS_ENGINE`` still wins."""
    import discopt._iis_milp as engine

    seen = []
    real = engine.milp_iis_arrays

    def spy(*a, **k):
        seen.append(k.get("iis_engine"))
        return real(*a, **k)

    monkeypatch.setattr(engine, "milp_iis_arrays", spy)
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    monkeypatch.delenv("DISCOPT_IIS_ENGINE", raising=False)
    monkeypatch.delenv("DISCOPT_LP_ENGINE", raising=False)
    inst = _readme_example(tmp_path)
    assert mipcc.main([inst, str(tmp_path / "a.json")]) == 0
    monkeypatch.setenv("DISCOPT_IIS_ENGINE", "highs")
    assert mipcc.main([inst, str(tmp_path / "b.json")]) == 0
    assert seen == ["rust", "highs"]
    out = capsys.readouterr().out
    assert '"engine": "highs"' in out and '"engine": "rust"' in out


def test_entry_iis_engine_is_rust_with_or_without_highspy(monkeypatch):
    import sys

    monkeypatch.delenv("DISCOPT_IIS_ENGINE", raising=False)
    monkeypatch.delenv("DISCOPT_LP_ENGINE", raising=False)
    from discopt._iis_milp import _resolve_iis_engine

    assert _resolve_iis_engine(None) == "rust"
    monkeypatch.setitem(sys.modules, "highspy", None)
    assert _resolve_iis_engine(None) == "rust"
    monkeypatch.setenv("DISCOPT_LP_ENGINE", "highs")
    monkeypatch.delitem(sys.modules, "highspy")
    assert _resolve_iis_engine(None) == "highs"


_BIG_ENTRY = (
    "NAME big\nROWS\n N obj\n G c1\n G c2\nCOLUMNS\n x obj 1 c1 3606374111163430\n"
    " y c2 1\nRHS\n r c1 1e16 c2 2\nBOUNDS\n UP b x 1\n UP b y 10\nENDATA\n"
)


@pytest.mark.requires_highs
def test_a_matrix_entry_past_1e15_is_read_and_explained(tmp_path, monkeypatch, capsys):
    """MIPLIB control30-5-10-4 has entries up to 6e23. The checker reads them
    (``large_matrix_value=inf``); the entry used to refuse the file at the reader,
    and past the reader HiGHS's ``passModel`` refused the model unchecked, so the
    engine reported "could not prove the model infeasible" in under a second.
    Here ``3.6e15 x >= 1e16`` with ``x <= 1`` is the IIS; ``y >= 2`` is not.

    The checker's *solve* of a subsystem, though, passes the model with HiGHS's
    default ``large_matrix_value`` (1e15), so it cannot decide any subsystem that
    keeps c1: measured, the official checker scores the IIS {c1, x <= 1} UNKNOWN
    (a failure). The entry predicts that (#2225) and writes the whole model,
    which the checker accepts; the engine's answer is still in the record line."""
    inst = tmp_path / "big.mps"
    inst.write_text(_BIG_ENTRY)
    out = tmp_path / "sol.json"
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    monkeypatch.setenv("MIPCC_THREADS", "2")
    monkeypatch.setenv("DISCOPT_IIS_ENGINE", "highs")
    assert mipcc.main([str(inst), str(out)]) == 0
    printed = capsys.readouterr().out
    assert "do not find any confirmed subsystem infeasible" in printed, printed
    assert json.loads(out.read_text()) == {}
    data = mipcc.read_mps(str(inst))
    from types import SimpleNamespace

    iis = SimpleNamespace(constraints=[0], bounds=[(0, "upper")], integrality=[])
    assert mipcc.checker_verdict(data, iis, 30.0)[0] == "unknown"


@pytest.mark.requires_highs
def test_highs_backend_refuses_loudly_when_highs_rejects_the_model(monkeypatch):
    """A ``passModel`` error must raise, not leave an empty model behind whose
    every probe reads as "undecided" (the control30 failure)."""
    import highspy
    import scipy.sparse as sp
    from discopt import _iis_backend

    monkeypatch.setattr(highspy.Highs, "passModel", lambda self, lp: highspy.HighsStatus.kError)
    with pytest.raises(RuntimeError, match="refused the IIS model"):
        _iis_backend.HighsBackend(
            sp.csr_matrix(np.array([[1.0]])),
            np.array([3.0]),
            np.array([1e20]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([False]),
        )


def test_portfolio_wait_opt_in_selects_the_scaled_wait(tmp_path, monkeypatch, capsys):
    """MIPCC_PORTFOLIO_WAIT=scaled is the opt-in that trades size for time (no
    floor, clamp(10 t, 10, 300) s after the first completion); the default keeps
    the fast wait's floor, and an unknown name refuses loudly (the entry's
    failure path: traceback on stderr, the whole model as the answer)."""
    import discopt._iis_milp as engine

    seen = []
    real = engine.milp_iis_arrays

    def spy(*a, **k):
        seen.append((k["grace"], k["grace_window"], k["grace_floor"]))
        return real(*a, **k)

    monkeypatch.setattr(engine, "milp_iis_arrays", spy)
    monkeypatch.setenv("MIPCC_TIME_LIMIT", "60")
    inst = _readme_example(tmp_path)
    monkeypatch.delenv("MIPCC_PORTFOLIO_WAIT", raising=False)
    assert mipcc.main([inst, str(tmp_path / "a.json")]) == 0
    monkeypatch.setenv("MIPCC_PORTFOLIO_WAIT", "scaled")
    assert mipcc.main([inst, str(tmp_path / "b.json")]) == 0
    assert seen == [engine.PORTFOLIO_WAITS[mipcc.PORTFOLIO_WAIT], (11.0, (10.0, 300.0), 0.0)]
    monkeypatch.setenv("MIPCC_PORTFOLIO_WAIT", "nope")
    capsys.readouterr()
    assert mipcc.main([inst, str(tmp_path / "c.json")]) == 0
    err = capsys.readouterr().err
    assert "ValueError: MIPCC_PORTFOLIO_WAIT='nope'" in err and len(seen) == 2
