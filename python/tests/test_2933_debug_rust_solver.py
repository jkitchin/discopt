"""#2933: the debugger on the solves of the Rust solver, from ``Model.solve``.

``debug=`` used to send a model away from the Rust solver, so it showed another search than
the plain solve, and ``debug.attach()`` was passed over in silence there. Now both listen to
the solve that runs without them. The command engine of the Rust side has its own tests in
``crates/discopt-solver/src/debug/tests.rs``; these are for what ``Model.solve`` and
``discopt.debug`` make of it.
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import discopt.modeling as dm
import numpy as np
import pytest
from discopt import debug
from discopt.debug import _crate
from discopt.debug.engine import Control
from discopt.debug.jsonproto import JsonFrontend
from discopt.debug.repl import ReplFrontend
from discopt.debug.trace import FIGURES
from discopt.modeling.core import from_nl

pytestmark = pytest.mark.requires_rust_solver

DATA = Path(__file__).parent / "data" / "minlplib_nl"
#: A model for each class of the crate, one of them through ``presolve-apply``.
MODELS = ("nvs13", "ex1226", "alan", "gbd")


def _load(name):
    return from_nl(str(DATA / f"{name}.nl"))


def _ncnlp():
    m = dm.Model("ncnlp")
    x = m.continuous("x", lb=-3, ub=3)
    y = m.continuous("y", lb=-3, ub=3)
    m.minimize(x**4 - 3 * x**2 + y**2 + x * y)
    return m


def _facts(r):
    return r.algorithm_route, r.node_count, r.objective, r.bound, r.status


class Program:
    """A client of the JSON protocol: it says ``says`` and keeps what it hears."""

    def __init__(self, *says):
        self.says = iter(says)
        self.heard: list[dict] = []
        self.frontend = JsonFrontend(
            read_fn=lambda: next(self.says, None), write_fn=self.heard.append
        )

    def session(self, **how):
        return debug.make_session("json", frontend=self.frontend, **how)

    def answer(self, command):
        return next(
            e for e in self.heard if e["event"] == "result" and e["command"].startswith(command)
        )

    def of(self, kind):
        return [e for e in self.heard if e["event"] == kind]


class Asked:
    """A frontend of someone's own, which goes on to every checkpoint."""

    def __init__(self, do=None, then=Control.STEPI):
        self.seen, self.do, self.then = [], do, then

    def interact(self, ctx, session):
        self.seen.append(ctx)
        if self.do is not None:
            self.do(ctx, session)
        return self.then


# ── the same solve ──────────────────────────────────────────────────────────


@pytest.mark.smoke
@pytest.mark.parametrize("name", MODELS)
def test_a_debugger_shows_the_solve_that_runs_without_it(name, tmp_path):
    plain = _facts(_load(name).solve(time_limit=60))
    assert "rust-" in plain[0], plain
    out = io.StringIO()
    looks = ["print var", "print terms", "diagnose", "viz tree", "stepi"] * 3 + ["continue"]
    ways = {
        "prompt": debug.make_session(frontend=ReplFrontend(script=looks, out=out)),
        "json": Program(*looks).session(),
        "own": debug.DebugSession(Asked()),
        "record": debug.record(tmp_path / "t.jsonl", page=tmp_path / "t.html"),
    }
    for way, session in ways.items():
        assert _facts(_load(name).solve(time_limit=60, debug=session)) == plain, way
        assert session.checkpoints_seen > 0, way
    # ``attach`` is another way to say it, not another debugger.
    program = Program("stepi", "continue")
    with debug.attach(program.session()) as session:
        assert _facts(_load(name).solve(time_limit=60)) == plain
    assert session.checkpoints_seen > 0
    assert program.heard[0]["event"] == "hello"
    assert "diagnose" in out.getvalue() or "viz" in out.getvalue()


def test_the_rust_solver_can_be_named_too():
    plain = _load("ex1226").solve(solver="rust")
    program = Program("step", "print model", "continue")
    seen = _load("ex1226").solve(solver="rust", debug=program.session())
    assert _facts(seen) == _facts(plain)
    assert program.answer("print model")["ok"]


def _lp():
    m = dm.Model("lp")
    x = m.continuous("x", shape=3, lb=0, ub=10)
    m.maximize(3 * x[0] + 2 * x[1] + x[2])
    m.subject_to(x[0] + x[1] + x[2] <= 12, name="cap")
    m.subject_to(x[0] - x[1] <= 2, name="lead")
    return m


def _infeasible_lp():
    m = _lp()
    m.subject_to(m._variables[0][0] + m._variables[0][1] >= 30)
    return m


def _convex():
    m = dm.Model("convex")
    x = m.continuous("x", lb=-5, ub=5)
    y = m.continuous("y", lb=-5, ub=4)
    m.minimize(x**2 + dm.exp(y) + 7)
    m.subject_to(x + y >= 1)
    return m


def _geometric():
    m = dm.Model("geometric")
    x = m.continuous("x", lb=0.1, ub=10)
    y = m.continuous("y", lb=0.1, ub=10)
    m.minimize(x * y + 4 / (x * y**0.5) + x**2)
    m.subject_to(x * y**2 <= 20)
    return m


def _logic():
    m = dm.Model("logic")
    x = m.continuous("x", lb=0, ub=10)
    y = m.continuous("y", lb=0, ub=10)
    m.either_or([[x <= 3, y >= 5], [x >= 6, y <= 2]], name="sides")
    m.minimize((x - 4.4) ** 2 + (y - 3) ** 2)
    return m


#: The classes of the crate that ``MODELS`` leaves out, their routes and their searches.
OTHERS = {
    _lp: ("rust-lp", "linear"),
    _infeasible_lp: ("rust-lp", "linear"),
    _convex: ("rust-convex", "convex"),
    _geometric: ("rust-geometric", "convex"),
    _logic: ("rust-logic", None),
}


@pytest.mark.smoke
@pytest.mark.parametrize("build", OTHERS)
def test_every_class_of_the_crate_is_heard(build, tmp_path, monkeypatch):
    """A method without a tree too: it pauses at its end, with the answer."""
    # A lane of CI sets this, which names a route that the crate stands in for.
    monkeypatch.delenv("DISCOPT_LP_ENGINE", raising=False)
    route, method = OTHERS[build]
    plain = build().solve()
    assert plain.algorithm_route.startswith(route)
    program = Program("print point", "print model", "diagnose", "viz tree", "continue")
    trace = tmp_path / "t.jsonl"
    session = program.session(trace=trace)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        seen = build().solve(debug=session)
    assert _facts(seen) == _facts(plain)
    for side in ("constraint_duals", "bound_duals_lower", "bound_duals_upper", "x"):
        a, b = getattr(seen, side), getattr(plain, side)
        assert (a is None) == (b is None) and set(a or ()) == set(b or ()), side
        for name in a or ():
            np.testing.assert_array_equal(a[name], b[name])
    assert session.checkpoints_seen > 0
    for command in ("print model", "diagnose", "viz tree"):
        assert program.answer(command)["ok"], command
    assert program.answer("print point")["ok"] == (plain.x is not None)
    kept = debug.Trace(trace).summary
    assert (kept["status"], kept["nodes"]) == (plain.status, plain.node_count)
    began = [e for e in map(json.loads, trace.read_text().splitlines()) if e["event"] == "search"]
    assert method is None or began[-1]["method"] == method


def test_one_local_solve_that_proves_nothing_is_not_shown(monkeypatch, tmp_path):
    """Another method goes on from its point. The debugger is not told of a solve that is over,
    and the trace is not said to be written."""
    from discopt import _rust

    def build():
        m = dm.Model("open")
        x = m.continuous("x", lb=-5, ub=5)
        y = m.continuous("y", lb=-5, ub=4)
        m.minimize(x**2 + dm.exp(y))
        m.subject_to(x + y >= 1)
        return m

    ended, solve = [], _rust.solve_convex_once_py

    def told(*args, **kw):
        raw = solve(*args, **kw)
        ended.append((raw["status"], raw["debug"]["steps"]))
        return raw

    plain = build().solve(gap_tolerance=0.0, abs_gap_tolerance=0.0)
    monkeypatch.setattr(_rust, "solve_convex_once_py", told)
    program = Program("continue")
    with pytest.warns(UserWarning, match="fired no debugger checkpoints"):
        seen = build().solve(
            gap_tolerance=0.0,
            abs_gap_tolerance=0.0,
            debug=program.session(trace=tmp_path / "t.jsonl"),
        )
    assert ended == [("unresolved", 0)]
    assert _facts(seen) == _facts(plain) and not program.heard


def test_an_attached_debugger_without_a_tree_is_told_so(monkeypatch):
    """As for ``debug=`` (#2042): the LP route in Python has nothing to step through."""
    monkeypatch.setenv("DISCOPT_LP_CRATE", "0")
    m = dm.Model("lp")
    x = m.continuous("x", lb=0, ub=4)
    m.maximize(x)
    with debug.attach(debug.DebugSession(Asked())):
        with pytest.warns(UserWarning, match="fired no debugger checkpoints") as caught:
            m.solve()
    assert [w.filename for w in caught if "checkpoints" in str(w.message)] == [__file__]


@pytest.mark.requires_highs
def test_a_debugger_that_changes_the_engine_says_so():
    """HiGHS has no pauses. The Rust engine solved the model instead, and nobody was told."""
    m = dm.Model("knapsack")
    x = m.binary("x", shape=(6,))
    m.subject_to(dm.sum([w * x[i] for i, w in enumerate([5, 7, 4, 3, 9, 6])]) <= 15)
    m.maximize(dm.sum([v * x[i] for i, v in enumerate([8, 11, 6, 4, 13, 9])]))
    plain = m.solve(milp_backend="highs")
    assert plain.algorithm_route.startswith("highs-milp")
    with pytest.warns(UserWarning, match="HiGHS has no pauses"):
        seen = m.solve(milp_backend="highs", debug=debug.DebugSession(None))
    assert not seen.algorithm_route.startswith("highs")
    assert seen.objective == pytest.approx(plain.objective)


def test_an_attached_session_ends_with_its_block():
    outer, inner = debug.DebugSession(Asked()), debug.DebugSession(Asked())
    with debug.attach(outer):
        _ncnlp().solve(debug=inner)
        assert debug.current() is outer
        n = inner.checkpoints_seen
        _ncnlp().solve()
    assert debug.current() is None
    assert inner.checkpoints_seen == n > 0 and outer.checkpoints_seen > 0


def _nested_cubic():
    """MINLPLib's ex8_5_3 with its cubic in nested form, where the Rust solver finds no upper
    end for ``z`` and so no bound."""
    m = dm.Model("nested_cubic")
    x0, x1, z, a, b = (m.continuous(name) for name in ("x0", "x1", "z", "a", "b"))
    mixing = dm.log(x0) * x0 + dm.log(x1) * x1
    departure = dm.log(z - b) + dm.log(b / z + 1) * a / b
    m.minimize(z + 5.04643 * x0 + 0.366877 * x1 + mixing - departure - 1)
    m.subject_to(z * (z * (z - 1) + a - b - b**2) - a * b == 0)
    m.subject_to(a == 1.04633 * x0**2 + 1.159644 * x0 * x1 + 0.379615 * x1**2)
    m.subject_to(b == 0.0771517 * x0 + 0.0765784 * x1)
    m.subject_to(x0 + x1 == 1)
    return m


def test_a_route_that_goes_on_is_the_one_without_a_debugger(tmp_path, monkeypatch):
    """The Rust solver gives up on this model at a node limit, with no bound, and the native
    kernel goes on. That one gives way to a debugger that is attached: the solve then ended
    on the Python tree, with another answer than without the debugger."""
    # Most of the time went to its local solves, on the route that goes on. Its own flag
    # would take the model away from the Rust solver, and with it what is tested here.
    from discopt._relax import consensus_multistart

    asked = []
    monkeypatch.setattr(
        consensus_multistart,
        "consensus_multistart_candidates",
        lambda *args, **kw: asked.append(1) or [],
    )

    def solved(**kw):
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            result = _nested_cubic().solve(max_nodes=40, **kw)
        return result, [str(w.message) for w in told if "debug" in str(w.message)]

    alone, silent = solved()
    assert alone.algorithm_route.startswith("native-spatial") and not silent
    trace = tmp_path / "t.jsonl"
    seen, told = solved(debug=debug.record(trace))
    assert _facts(seen) == _facts(alone)
    assert len(told) == 1 and "'node_limit'" in told[0] and seen.algorithm_route in told[0]
    assert debug.Trace(trace).summary["nodes"] == 40
    # The same with a session that is attached, which stays so for the next solve.
    session = debug.record(tmp_path / "u.jsonl")
    with debug.attach(session):
        attached, told = solved()
        assert debug.current() is session
    assert _facts(attached) == _facts(alone) and len(told) == 1
    assert len(asked) >= 3, "the heuristic is called by another name now"


def test_a_pause_takes_no_time_of_the_solve():
    """Someone who looks for 1.5 s in a solve of 1 s still gets the whole solve."""
    alone = _load("nvs13").solve(time_limit=1.0)
    waits = [1.5]
    seen = _load("nvs13").solve(
        time_limit=1.0,
        debug=debug.DebugSession(Asked(lambda *_: time.sleep(waits.pop() if waits else 0))),
    )
    assert not waits
    # Not the nodes: with a limit, parts of the solve are given shares of the time left.
    assert seen.status == alone.status == "optimal"
    assert seen.objective == pytest.approx(alone.objective)
    assert seen.wall_time < 1.0


# ── how it goes on ──────────────────────────────────────────────────────────


def test_quit_ends_the_whole_solve():
    program = Program("step", "quit")
    session = program.session()
    r = _load("nvs05").solve(time_limit=60, debug=session)
    assert r.status in ("feasible", "unknown") and r.termination == "interrupted"
    assert r.node_count <= 3 and "rust-spatial" in r.algorithm_route  # no other route went on
    assert session.stop_requested
    # The next solve does not listen to a session that is over.
    n = len(program.heard)
    assert _ncnlp().solve(debug=session).status == "optimal"
    assert len(program.heard) == n


def test_breakpoints_stay_for_the_next_solve():
    program = Program("break 4", "break if gap<1e-12", "break var x0", "continue", "detach")
    session = program.session()
    _load("nvs13").solve(debug=session)
    assert session.engine.iter_breaks == {4} and session.carried == ["break var x0"]
    assert [c.raw for c in session.engine.conditions] == ["gap<1e-12"]
    assert session.detached
    # They are there for another one, on either kind of route.
    session._detached = False
    session.resume_as("continue")
    program.says = iter(["continue"] * 50)
    program.heard.clear()
    _load("nvs13").solve(debug=session)
    assert program.of("pause")[0]["iter"] == 4


def test_on_error_waits_for_an_end_without_an_optimum():
    out = io.StringIO()
    session = debug.make_session("on-error", frontend=ReplFrontend(script=["info"], out=out))
    assert _load("ex1226").solve(debug=session).status == "optimal"
    assert out.getvalue() == ""
    r = _load("nvs05").solve(debug=session, max_nodes=3)
    assert r.termination == "node_limit"
    assert "the solve is over: node_limit" in out.getvalue()
    assert "[terminated]" in out.getvalue()  # ``info`` was read


@pytest.mark.parametrize("error", [ValueError, RuntimeError, KeyboardInterrupt])
def test_an_error_of_a_frontend_reaches_the_caller(error):
    """The crate refuses a model with ``ValueError``; this one is not a refusal."""

    def fail(ctx, session):
        raise error("from the frontend")

    with pytest.raises(error, match="from the frontend"):
        _ncnlp().solve(debug=debug.DebugSession(Asked(fail)))
    assert debug.current() is None
    assert _ncnlp().solve().status == "optimal"


# ── a frontend of someone's own ─────────────────────────────────────────────


def test_a_frontend_sees_boxes_points_and_the_whole_engine():
    boxes, answers = [], []

    def look(ctx, session):
        if ctx.batch_lb is not None and str(ctx.checkpoint) == "before_import":
            assert ctx.batch_lb.shape == ctx.batch_ub.shape == (1, len(ctx.names))
            assert np.all(ctx.batch_lb <= ctx.batch_ub)
            boxes.append((ctx.batch_ids[0], ctx.result_lbs, ctx.result_sols))
            run = session.engine.execute
            for command in ("print relax 0", "print node 0", "print terms", "diagnose", "foo"):
                answers.append((command, run(command, ctx, session)))

    asked = Asked(look)
    r = _load("nvs13").solve(debug=debug.DebugSession(asked))
    assert len(boxes) >= r.node_count - 1
    assert any(x is not None and x.shape == (1, len(asked.seen[0].names)) for *_, x in boxes)
    assert {c for c, a in answers if a.ok} == {
        "print relax 0", "print node 0", "print terms", "diagnose"
    }  # fmt: skip
    # The Rust solver's words, from the Python engine.
    assert any(a.data and "findings" in a.data for c, a in answers if c == "diagnose")
    end = asked.seen[-1]
    assert str(end.checkpoint) == "terminated" and "error" not in end.extra
    assert end.incumbent_obj == pytest.approx(r.objective)


def test_a_console_is_for_its_own_pause():
    kept = []
    _ncnlp().solve(debug=debug.DebugSession(Asked(lambda ctx, _: kept.append(ctx.command))))
    with pytest.raises(RuntimeError, match="gone on"):
        kept[0]("info")


# ── the same protocol on both engines ───────────────────────────────────────

#: What a client of the Python engine asked for before there was another one.
SESSION = (
    "info", "print bound", "print nodes", "break 3", "break if gap<1e-9", "break on new_incumbent",
    "watch gap", "step", "stepi", "print node 0", "print nodes", "print incumbent", "print stats",
    "tbreak 4", "break", "continue", "stop-at after_process", "continue", "print created",
    "print relax", "inject 0", "foo", "print", "help", "break clear", "detach",
)  # fmt: skip


def _shape(value):
    """The keys of an event, two levels deep."""
    if not isinstance(value, dict):
        return set()
    return {(k, k2) for k, v in value.items() for k2 in (v if isinstance(v, dict) else [""])}


@pytest.mark.parametrize("crate", ["1", "0"])
def test_a_recorded_client_is_served_by_both_engines(crate, monkeypatch):
    for which in ("SPATIAL", "CONTINUOUS"):
        monkeypatch.setenv(f"DISCOPT_{which}_CRATE", crate)
    program = Program(*(json.dumps({"cmd": c, "id": k}) for k, c in enumerate(SESSION)))
    r = _ncnlp().solve(debug=program.session())
    assert r.status == "optimal"
    assert ("rust-spatial" in r.algorithm_route) == (crate == "1"), r.algorithm_route
    hello, *rest = program.heard
    assert hello["event"] == "hello" and hello["protocol"] == "discopt-dbg/1"
    assert hello["engine"] == ("rust" if crate == "1" else "python")
    assert hello["steering"] == {"allowed": False, "why": debug.READ_ONLY}
    from discopt.debug.jsonproto import _capabilities

    old = set(_capabilities()) - {"safe_steer"}
    assert old <= set(hello["capabilities"])
    # Every command is answered, in order, with its id.
    answers = [e for e in rest if e["event"] == "result"]
    assert [(a["request_id"], a["command"]) for a in answers] == list(enumerate(SESSION))
    keys = {"event", "request_id", "command", "ok", "output", "data"}
    assert all(keys <= set(a) for a in answers)
    assert {a["command"] for a in answers if not a["ok"]} >= {"inject 0", "foo"}
    assert {a["command"] for a in answers if not a["ok"]} <= {
        "inject 0", "foo", "print", "print relax", "print node 0", "print created"
    }  # fmt: skip
    # A pause has the fields that it had.
    pauses = [e for e in rest if e["event"] == "pause"]
    fields = {"checkpoint", "iter", "nodes", "open_nodes", "incumbent", "bound", "gap"}
    fields |= {"elapsed", "n_batch", "reason"}
    assert len(pauses) >= 4 and all(fields <= set(p) for p in pauses)
    batch = {"ids", "parent", "depth", "branch_var", "branch_side", "branch_value", "status"}
    with_batch = [p["batch"] for p in pauses if "batch" in p]
    assert with_batch and all(set(b) == batch for b in with_batch)
    json.dumps(program.heard, allow_nan=False)


# ── steering ────────────────────────────────────────────────────────────────


def test_only_a_person_lets_a_program_steer():
    """An agent cannot give itself leave: ``allow_steer`` is not for it to say (#2933)."""
    says = ["step", "step", "hint x", "inject x=1 y=-0.5", "inject", "continue"]
    program = Program(*says)
    plain = _ncnlp().solve()
    r = _ncnlp().solve(debug=program.session())
    for command in ("hint", "inject"):
        a = program.answer(command)
        assert not a["ok"] and a["output"] == [debug.READ_ONLY]
    assert _facts(r) == _facts(plain)
    assert "debug/steered" not in (r.solver_stats or {})
    assert debug.make_session("json").allow_steer is False
    assert debug.make_session(True).allow_steer is True


@pytest.mark.parametrize("crate", ["1", "0"])
def test_a_steered_search_says_so_and_keeps_its_proof(crate, monkeypatch):
    for which in ("SPATIAL", "CONTINUOUS"):
        monkeypatch.setenv(f"DISCOPT_{which}_CRATE", crate)
    plain = _ncnlp().solve()
    program = Program("step", "stepi", "stepi", "print nodes", "hint 1 1", "inject 0", "continue")
    session = program.session(allow_steer=True)
    if crate == "1":
        program.says = iter(["step", "stepi", "hint y", "inject x=1 y=-0.5", "continue"])
        assert not program.heard
    else:

        class Hint(Asked):
            def interact(self, ctx, session):
                if ctx.batch_ids is not None and not session.steered:
                    run = session.engine.execute
                    found = run(f"hint {ctx.batch_ids[0]} 1", ctx, session)
                    program.heard.append({"event": "result", "command": "hint", **vars(found)})
                return Control.STEPI

        session = debug.DebugSession(Hint())
    r = _ncnlp().solve(debug=session)
    if crate == "1":
        assert program.heard[0]["steering"] == {"allowed": True, "warning": debug.STEERING}
    first = program.answer("hint")
    assert first["ok"] and debug.STEERING in " ".join(first["output"])
    assert "hint" in r.solver_stats["debug/steered"]
    assert r.status == plain.status == "optimal"
    assert r.objective == pytest.approx(plain.objective, abs=1e-6)
    assert r.bound <= plain.objective + 1e-6


# ── traces ──────────────────────────────────────────────────────────────────


def test_a_trace_answers_as_the_solve_did(tmp_path):
    file = tmp_path / "run.jsonl"
    r = _load("nvs13").solve(debug=debug.record(file))
    trace = debug.Trace(file)
    assert trace.summary["nodes"] == r.node_count
    assert trace.summary["incumbent"] == pytest.approx(r.objective)
    assert f"nodes={r.node_count}" in repr(trace) and "optimal" in repr(trace)
    assert all({"code", "severity", "text"} <= set(f) for f in trace.diagnose())
    drawn = 0
    for view in ("tree", "progress", "terms", "box", "branching", "open", "time"):
        data = trace.viz(view)
        assert data["view"] == view, data
        drawn += 1
    assert drawn == 7
    assert trace.run("print node 1").ok and not trace.run("print node 1000000").ok
    with pytest.raises(ValueError, match="no view"):
        trace.viz("nothing")
    page = Path(trace.page(tmp_path / "page.html")).read_text()
    assert page.startswith("<!doctype html>") and "http" not in page.split("<style")[0]
    shown = trace._repr_html_()
    assert shown.startswith("<iframe") and "&lt;!doctype html&gt;" in shown
    # One picture each, all of them known to the page, which would else show none.
    cards = re.search(r"const CARDS = \{(.*?)\}", page).group(1)
    known = {name.split(":")[0].strip() for name in cards.split(",")} | {"findings", "time"}
    assert known == set(FIGURES) and all(f'only === "{v}"' in page for v in ("findings", "time"))
    for view in FIGURES:
        figure = trace.show(view, height=300)
        assert figure.page.count(f'<html lang="en" data-only="{view}">') == 1
        assert "height: 300px" in figure._repr_html_()
    with pytest.raises(ValueError, match="findings, progress"):
        trace.show("nothing")
    with pytest.raises(ValueError, match="html"):
        trace.page(tmp_path / "page.txt")
    with pytest.raises(OSError):
        debug.Trace(tmp_path / "none.jsonl")


def test_a_trace_that_is_not_written_is_said(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        debug.record()
    with pytest.warns(UserWarning, match="no-such") as caught:
        _ncnlp().solve(debug=debug.record(tmp_path / "no-such" / "t.jsonl"))
    assert __file__ in [w.filename for w in caught]
    # Another route writes none.
    monkeypatch.setenv("DISCOPT_SPATIAL_CRATE", "0")
    monkeypatch.setenv("DISCOPT_CONTINUOUS_CRATE", "0")
    with pytest.warns(UserWarning, match="only the Rust solver writes one"):
        _ncnlp().solve(debug=debug.record(tmp_path / "t.jsonl"))
    assert not (tmp_path / "t.jsonl").exists()


def test_replay_speaks_to_a_program(tmp_path):
    file = tmp_path / "run.jsonl"
    _ncnlp().solve(debug=debug.record(file))
    program = Program("print gap", "resolve")
    debug.replay(file, program.session())
    assert program.answer("print gap")["ok"]
    assert not program.answer("resolve")["ok"]
    with pytest.raises(ValueError, match="built-in"):
        debug.replay(file, debug.DebugSession(Asked()))


# ── a process of its own ────────────────────────────────────────────────────


def _child(*args, **how):
    return subprocess.Popen(
        [sys.executable, "-m", "discopt.debug", *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **how,
    )


def test_a_program_drives_a_solve_through_pipes(tmp_path):
    """Its standard output is the protocol alone, and it can pause a solve that runs."""
    page = tmp_path / "page.html"
    how = ("--json", "--time-limit", "120", "--allow-steer", "--view", str(page))
    child = _child(str(DATA / "nvs05.nl"), *how)
    timer = threading.Timer(100, child.kill)
    timer.start()
    try:

        def say(**what):
            child.stdin.write(json.dumps(what) + "\n")
            child.stdin.flush()

        def hear(kind):
            for line in child.stdout:
                event = json.loads(line)
                if event["event"] == kind:
                    return event
            raise AssertionError(child.stderr.read())

        hello = hear("hello")
        assert hello["capabilities"]["pause_command"] is True
        assert hello["steering"]["allowed"] is True
        assert hear("pause")["checkpoint"] == "iter_start"
        say(cmd="continue", id=1)
        assert hear("result")["ok"]
        time.sleep(0.2)
        say(cmd="pause", id=2)
        stopped = hear("pause")
        assert stopped["nodes"] > 0
        say(cmd="quit", id=3)
        assert hear("terminated")["nodes"] >= stopped["nodes"]
        out, err = child.communicate()
        for line in out.splitlines():
            json.loads(line)
        assert "status=" in err and debug.STEERING in err
        assert page.read_text().startswith("<!doctype html>")
    finally:
        timer.cancel()
        child.kill()


def test_what_a_frontend_needs_is_read_from_the_session():
    """The built-in prompt and JSON lend their input and output; anything else is asked."""
    own = debug.DebugSession(Asked())
    assert _crate.Bridge(own).kind == "guide"
    assert _crate.Bridge(debug.record("t")).kind == "quiet"
    assert _crate.Bridge(Program().session()).kind == "json"
    assert _crate.Bridge(debug.make_session(script=[])).kind == "screen"

    class Mine(debug.DebugSession):
        def on_checkpoint(self, ctx):
            self.checkpoints_seen += 1
            return False

    assert _crate.Bridge(Mine(Program().frontend)).kind == "guide"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = Mine(Program().frontend)
        assert _ncnlp().solve(debug=quiet).status == "optimal"
