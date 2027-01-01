"""#2933: debug sessions for an agent, :mod:`discopt.debug.sessions`.

Each session is a real child process with a real solve. The MCP tools over them are tested in
``test_mcp_server.py``.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from conftest import PYTHON_ROUTES_PRELUDE
from discopt.debug import READ_ONLY, STEERING, sessions
from discopt.debug.sessions import SessionError, Sessions

DATA = Path(__file__).parent / "data" / "minlplib_nl"

#: A script that prints and reads, neither of which may touch the protocol.
OPEN = """
import discopt.modeling as dm
print("chatter on stdout")
try:
    input()
except EOFError:
    print("and nothing to read")
m = dm.Model("open")
x = m.continuous("x", lb=0.1, ub=4)
y = m.continuous("y", lb=0.5, ub=50)
z = m.continuous("z", lb=0.1, ub=0.4)
m.minimize(x * y - dm.log(y - z) + dm.sin(3 * x) * z)
m.subject_to(x * y >= 1)
"""

LP = """
import discopt.modeling as dm
m = dm.Model("lp")
x = m.continuous("x", lb=0, ub=4)
m.maximize(x)
"""


@pytest.fixture
def server():
    s = Sessions()
    yield s
    s.kill_all()


rust = pytest.mark.requires_rust_solver


@rust
def test_an_agent_finds_what_holds_a_solve_back(server):
    """MINLPLib's mhw4d with nothing but the answers of the tools: it gets no bound, the findings
    name the part of the objective without an end, and bounds on what it is made of are the cure."""
    file = DATA.parent / "issue_2421" / "mhw4d.nl"
    start = server.start(path=str(file), time_limit=60)
    assert start["state"] == "paused" and start["engine"] == "rust", start
    assert start["steering"] == {"allowed": False, "why": READ_ONLY}
    sid = start["session_id"]
    ran = server.command(sid, "run 300")
    assert ran["outcome"] == "paused" and ran["at"]["nodes"] == 300, ran
    assert ran["at"]["bound"] is None
    assert ran["at"]["incumbent"] == pytest.approx(0.02931083, abs=1e-6)
    findings = server.command(sid, "diagnose")["data"]["findings"]
    assert findings[0]["code"] == "no_bound", findings
    assert "(x1 - x2)^3" in findings[0]["message"], findings
    (ends,) = [f for f in findings if f["code"] == "open_variable"]
    assert "x0, x1, x2, x3, x4" in ends["message"], ends
    # They say where to look on, and these commands work.
    for finding in findings:
        assert finding["next"]
        for command in finding["next"]:
            assert server.command(sid, command)["ok"], command
    server.close(sid)
    # No optimum is outside of these (docs/notebooks/debug_stuck_solve.ipynb).
    fixed = f"""
import numpy as np
from discopt.modeling.core import from_nl
m = from_nl({str(file)!r})
x0, x1 = m._variables[:2]
x0.lb, x0.ub = np.full(np.shape(x0.lb), -2.0), np.full(np.shape(x0.ub), 4.0)
x1.lb, x1.ub = np.full(np.shape(x1.lb), -4.0), np.full(np.shape(x1.ub), 6.0)
"""
    sid = server.start(source=fixed, time_limit=60)["session_id"]
    end = server.command(sid, "continue", timeout=60)
    assert end["outcome"] == "over" and end["at"]["status"] == "optimal", end
    assert end["at"]["bound"] == pytest.approx(0.02931, abs=1e-5)
    # Nothing goes on from the end: "continue" there would only end the session.
    for command in ("continue", "run +10", "step"):
        with pytest.raises(SessionError, match="the solve is over"):
            server.command(sid, command)
    assert server.command(sid, "info")["ok"]
    done = server.close(sid)
    assert done["state"] == "finished" and done["result"]["node_count"] < 300, done


@rust
def test_an_answer_goes_to_the_command_that_asked(server):
    """A second call that pauses the solve while the first is still sending its command: the
    first one took the answer to that ``pause`` for its own."""
    sid = server.start(path=str(DATA / "nvs05.nl"), time_limit=60)["session_id"]
    session = server._all[sid]
    send, others = session._send, []

    def send_and_another_call_comes_in(message):
        send(message)
        if message["cmd"] == "print bound":
            others.append(session._ask("print model"))

    session._send = send_and_another_call_comes_in
    said = server.command(sid, "print bound")
    assert len(others) == 1 and said["ok"], said
    session._send = send
    assert said["output"] == server.command(sid, "print bound")["output"]


@rust
def test_no_command_waits_without_an_end(server):
    sid = server.start(path=str(DATA / "nvs05.nl"), time_limit=200)["session_id"]
    began = time.monotonic()
    ran = server.command(sid, "continue", timeout=0.5)
    assert ran["outcome"] == "paused_by_timeout" and ran["state"] == "paused", ran
    assert time.monotonic() - began < 0.5 + sessions.PAUSE_GRACE_S
    assert ran["at"]["nodes"] > 0
    # Another call may pause it before that, and nothing else.
    with ThreadPoolExecutor(1) as pool:
        going = pool.submit(server.command, sid, "continue", timeout=60)
        while server.state(sid)["state"] != "running":
            time.sleep(0.01)
        with pytest.raises(SessionError, match="busy"):
            server.command(sid, "info")
        assert server.command(sid, "pause")["outcome"].startswith("paused")
        ran = going.result(timeout=20)
    assert ran["outcome"] == "paused" and ran["state"] == "paused", ran
    # It goes on from there.
    more = server.command(sid, "step 3")
    assert ran["at"]["nodes"] < more["at"]["nodes"] <= ran["at"]["nodes"] + 3
    closed = server.close(sid)
    assert closed["closed"] and closed["result"]["termination"] == "interrupted"
    with pytest.raises(SessionError, match="no session"):
        server.command(sid, "info")


@rust
def test_pictures_have_text_numbers_and_a_page(server, tmp_path):
    trace = tmp_path / "run.jsonl"
    start = server.start(path=str(DATA / "nvs05.nl"), max_nodes=200, trace=str(trace))
    sid = start["session_id"]
    assert server.command(sid, "continue", timeout=60)["outcome"] == "over"
    small = server.viz(sid, "branching", page=True)
    assert small["ok"] and small["output"] and small["data"]["view"] == "branching"
    assert Path(small["page"]).read_text().startswith("<!doctype html>")
    # A tree of 200 nodes is cut, and the whole of it is in a file.
    tree = server.viz(sid, "tree")
    assert len(json.dumps(tree["data"])) <= sessions.DATA_CHARS
    assert tree["truncated"], tree
    whole = json.loads(Path(tree["full"]).read_text())
    assert len(whole["data"]["nodes"]) == 200 > len(tree["data"]["nodes"])
    assert not server.viz(sid, "nothing")["ok"]
    server.close(sid)
    # The trace answers like the solve.
    again = server.start(replay=str(trace))
    assert again["state"] == "over" and again["at"]["nodes"] == 200
    sid = again["session_id"]
    assert server.viz(sid, "branching")["data"] == small["data"]
    assert server.command(sid, "print node 7")["data"]["id"] == 7
    assert not server.command(sid, "resolve")["ok"]


@rust
def test_only_the_person_who_starts_the_server_lets_it_steer(server):
    sid = server.start(source=OPEN)["session_id"]
    for command in ("inject x=1", "hint x"):
        answer = server.command(sid, command)
        assert not answer["ok"] and answer["output"] == [READ_ONLY]
    allowed = Sessions(allow_steer=True)
    try:
        start = allowed.start(source=OPEN)
        assert start["steering"] == {"allowed": True, "warning": STEERING}
        # A point that is no better changes nothing, and is not counted.
        answer = allowed.command(start["session_id"], "inject x=1 y=2 z=0.2")
        assert answer["ok"] and answer["data"]["accepted"] is False
        answer = allowed.command(start["session_id"], "hint x")
        assert answer["ok"] and STEERING in " ".join(answer["output"])
        done = allowed.close(start["session_id"])["result"]
        assert done["steered"] == "hint x" and done["warning"] == STEERING, done
    finally:
        allowed.kill_all()
    # No argument of a tool can ask for it.
    import inspect

    assert "allow_steer" not in inspect.signature(Sessions.start).parameters
    assert STEERING in sessions.GUIDE and "--allow-steer" in sessions.GUIDE


def test_the_python_engine_is_served_too(server):
    # The solve runs in a child process, kept on the Python routes by the prelude.
    start = server.start(source=PYTHON_ROUTES_PRELUDE + OPEN, time_limit=30)
    assert start["state"] == "paused" and start["engine"] == "python", start
    sid = start["session_id"]
    assert server.command(sid, "print bound")["ok"]
    assert server.command(sid, "step")["outcome"] in ("paused", "over")
    assert not server.command(sid, "diagnose")["ok"]
    end = server.command(sid, "continue", timeout=60)
    assert end["outcome"] in ("over", "finished"), end


@rust
def test_a_solve_without_a_tree_waits_at_its_end(server, monkeypatch):
    monkeypatch.delenv("DISCOPT_LP_ENGINE", raising=False)  # it names another route
    start = server.start(source=LP)
    assert start["state"] == "over" and start["at"]["status"] == "optimal", start
    sid = start["session_id"]
    assert server.command(sid, "print point")["ok"] and server.command(sid, "diagnose")["ok"]
    assert "had no nodes" in server.command(sid, "viz tree")["output"][0]
    with pytest.raises(SessionError, match="the solve is over"):
        server.command(sid, "step")
    assert server.close(sid)["result"]["status"] == "optimal"


def test_a_route_that_tells_nothing_ends_at_once(server):
    # The solve runs in a child process, kept on the Python routes by the prelude.
    start = server.start(source=PYTHON_ROUTES_PRELUDE + LP)
    assert start["state"] == "finished" and "no search tree" in start["note"], start
    assert start["result"]["status"] == "optimal"
    with pytest.raises(SessionError, match="has finished"):
        server.command(start["session_id"], "info")


def test_a_wrong_model_is_said_and_a_crash_is_survived(server):
    gone = server.start(path="/no/such/model.nl")
    assert gone["state"] == "finished" and "note" not in gone
    assert gone["ok"] is False and "no such file" in gone["error"], gone
    crash = "import os, sys\nprint('last words', file=sys.stderr)\nsys.stderr.flush()\nos._exit(7)"
    dead = server.start(source=crash)
    assert dead["state"] == "died" and dead["ok"] is False, dead
    assert "last words" in dead["stderr_tail"] and "code 7" in dead["stderr_tail"]
    with pytest.raises(SessionError, match="exactly one"):
        server.start(path="a.nl", source="b")
    with pytest.raises(SessionError):
        sessions.seconds(float("nan"))


def test_a_session_that_died_has_its_last_words(server, monkeypatch):
    """Two threads read the child. The one of its answers said that it had died before the other
    one had read why, so ``stderr_tail`` had the exit code alone now and then."""
    keep = sessions._Session._keep_log

    def late(self):
        self._process.wait()
        time.sleep(0.5)
        keep(self)

    monkeypatch.setattr(sessions._Session, "_keep_log", late)
    words = "import os, sys; sys.stderr.write('last words\\n'); sys.stderr.flush(); os._exit(7)"
    dead = server.start(source=words)
    assert dead["state"] == "died"
    said = dead["stderr_tail"].splitlines()
    assert "last words" in said and "code 7" in said[-1], said


@pytest.mark.skipif(os.name != "posix", reason="needs the program sleep")
def test_a_process_left_behind_does_not_hold_up_the_news(server, monkeypatch):
    """What the child started has its stderr too, and may run on."""
    monkeypatch.setattr(sessions, "STARTUP_S", 30.0)  # by then ``start`` answers anyway
    left = (
        "import os, subprocess, sys\n"
        "p = subprocess.Popen(['sleep', '100'], stdin=subprocess.DEVNULL)\n"
        "print(p.pid, file=sys.stderr, flush=True)\n"
        "os._exit(7)"
    )
    dead = server.start(source=left)
    assert dead["state"] == "died" and "code 7" in dead["stderr_tail"], dead
    pid = next(int(line) for line in dead["stderr_tail"].splitlines() if line.isdigit())
    os.kill(pid, signal.SIGKILL)


def test_there_is_a_limit_on_sessions(server, monkeypatch):
    monkeypatch.setattr(sessions, "MAX_SESSIONS", 1)
    first = server.start(source=OPEN)["session_id"]
    with pytest.raises(SessionError, match=f"close one of {first}"):
        server.start(source=OPEN)
    assert [s["session_id"] for s in server.overview()] == [first]
    assert server.state(first)["state"] == "paused"
    server.close(first)
    assert server.overview() == []
    assert server.start(source=LP)["state"] in ("over", "finished")


def test_a_child_ends_with_its_server():
    """Nobody waits for a solve whose server has gone."""
    child = subprocess.Popen(
        [sys.executable, "-m", "discopt.debug.sessions"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env={**os.environ},
    )
    options = {"time_limit": 300.0}
    spec = {"path": str(DATA / "nvs05.nl"), "options": options, "allow_steer": False}
    try:
        out, _ = child.communicate(json.dumps(spec) + "\n" + '"continue"\n', timeout=60)
    finally:
        child.kill()
    last = json.loads(out.splitlines()[-1])
    assert last["event"] == "finished" and last["result"]["ok"], last


@rust
def test_a_script_answers_for_all_its_commands(server, tmp_path):
    """Its commands have no id of their own, so what they said was dropped, and the answer
    came before the solve had gone on."""
    file = tmp_path / "look.dbg"
    file.write_text("print gap\n# not a command\nstep 3\nprint nonsense\nprint node\n")
    sid = server.start(path=str(DATA / "nvs05.nl"), time_limit=60)["session_id"]
    ran = server.command(sid, f"source {file}")
    asked = [e["command"] for e in ran["data"]]
    assert asked == ["print gap", "step 3", "print nonsense", "print node"], ran
    assert [e["ok"] for e in ran["data"]] == [True, True, False, True] and not ran["ok"]
    assert "> print gap" in ran["output"] and ran["outcome"] == "paused"
    assert ran["at"]["nodes"] == 3, ran
    # The next answer is that of its own command.
    assert server.command(sid, "print bound")["output"][0].startswith("bound")
    file.write_text("continue\n")
    server.command(sid, f"source {file}", timeout=0.5)
    assert server.state(sid)["state"] in ("paused", "over")


@rust
def test_odd_arguments_are_answered(server):
    source = """
import discopt.modeling as dm
m = dm.Model("odd")
x = m.continuous("x" * 5000, lb=-2, ub=2)
m.minimize(x**3 - dm.sin(3 * x))
"""
    sid = server.start(source=source, time_limit=60)["session_id"]
    # A wait too long for a clock is a long one.
    assert server.command(sid, "info", timeout=1e300)["ok"]
    assert server.command(sid, "continue", timeout=float("inf"))["state"] == "over"
    with pytest.raises(SessionError, match="the solve is over"):
        server.command(sid, "STEP")
    said = server.command(sid, "print var " + "x" * 5000)
    assert max(map(len, said["output"])) <= sessions.LINE_CHARS + 3, said
    assert "output[]: 1000 characters" in said["truncated"]
    assert "x" * 5000 in json.loads(Path(said["full"]).read_text())["output"][0]


@pytest.mark.unit
def test_a_long_answer_is_cut_where_it_is_long():
    value = {"a": list(range(9)), "b": [{"c": list(range(5))}] * 2, "d": "text"}
    small, cut = sessions.fit(value, 3)
    assert small == {"a": [0, 1, 2], "b": [{"c": [0, 1, 2]}] * 2, "d": "text"}
    assert cut == ["a: 3 of 9", "b[].c: 3 of 5"]
    assert sessions.fit(value, 9) == (value, [])
