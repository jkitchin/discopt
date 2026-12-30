"""Tests for the interactive branch-and-bound debugger (``discopt.debug``).

Covers three things:
  * pure-logic units (command engine, condition parsing, safe-steer) with a
    fake tree, no solver — marked ``unit``;
  * end-to-end checkpoint firing on a real spatial-McCormick solve;
  * the correctness gate: a no-op debugger is **bound-neutral** (identical
    ``node_count`` and objective vs. no debugger), per CLAUDE.md §5.
"""

from __future__ import annotations

import discopt as do
import numpy as np
import pytest
from discopt import debug
from discopt.debug.context import DebugContext
from discopt.debug.engine import Control, DebugCommandEngine
from discopt.debug.session import DebugSession


@pytest.fixture(autouse=True)
def _pin_python_route(python_routes):
    # The assertions here belong to the Python spatial tree they were measured on. A
    # default solve is answered by the Rust solver, whose debugger (#2933) is tested in
    # test_2933_debug_rust_solver.py; it certifies this module's vehicle at its root, so
    # a script waiting for node 2 never pauses.
    pass


# ── fakes ───────────────────────────────────────────────────────────────────


class FakeTree:
    """Minimal stand-in for PyTreeManager used by the unit tests."""

    def __init__(self, inc=None, stats=None):
        self._inc = inc
        self._stats = stats or {
            "total_nodes": 7,
            "open_nodes": 3,
            "global_lower_bound": 4.2,
            "gap": 0.12,
        }
        self.hint = None

    def stats(self):
        return self._stats

    def incumbent(self):
        return self._inc

    def inject_incumbent(self, sol, obj):
        if self._inc is None or obj < self._inc[1]:
            self._inc = (np.asarray(sol, dtype=float), float(obj))
            return True
        return False

    def set_branch_hints(self, ids, vhint):
        self.hint = (list(ids), list(vhint))


class RecordingFrontend:
    """Records every checkpoint it is asked to interact at, then resumes."""

    def __init__(self, control=Control.CONTINUE, walk=False):
        self.hits: list[str] = []
        self._control = control
        self._walk = walk

    def interact(self, ctx, session):
        self.hits.append(ctx.checkpoint.value)
        if self._walk and ctx.checkpoint.value != "terminated":
            return Control.STEPI
        return self._control


def _true_obj(x):
    """The 'true objective' the fake validator evaluates: sum + 2.9."""
    return float(np.sum(x)) + 2.9


def _fake_validator(feasible=True):
    """Validator double matching discopt.debug.steer.Validator: the candidate
    is 'feasible' iff requested, and its true objective is _true_obj(x) — which
    deliberately differs from the relaxation bound in result_lbs."""

    def validate(x):
        xv = np.asarray(x, dtype=np.float64).copy()
        if not feasible:
            return False, xv, float("nan")
        return True, xv, _true_obj(xv)

    return validate


def _batch_ctx(tree, checkpoint, validator=None):
    return DebugContext.build(
        checkpoint,
        tree=tree,
        iteration=0,
        elapsed=0.1,
        batch_lb=np.array([[0.0, 0.0]]),
        batch_ub=np.array([[1.0, 1.0]]),
        batch_ids=np.array([11]),
        result_lbs=np.array([3.5]),
        result_sols=np.array([[0.5, 0.5]]),
        result_feas=np.array([True]),
        validator=validator,
    )


# ── unit: command engine ─────────────────────────────────────────────────────


@pytest.mark.unit
def test_conditional_breakpoint_fires_on_metric():
    eng = DebugCommandEngine()
    tree = FakeTree()
    sess = DebugSession(RecordingFrontend())
    ctx = DebugContext.build(debug.Checkpoint.ITER_START, tree=tree, iteration=0)
    eng.execute("break if gap<0.2", ctx, sess)
    assert eng.hit_reason(ctx) == "condition: gap<0.2"
    # A condition that does not hold does not fire.
    eng2 = DebugCommandEngine()
    eng2.execute("break if gap<0.05", ctx, sess)
    assert eng2.hit_reason(ctx) is None


@pytest.mark.unit
def test_compound_condition_and_rejects_or():
    eng = DebugCommandEngine()
    sess = DebugSession(RecordingFrontend())
    ctx = DebugContext.build(
        debug.Checkpoint.ITER_START, tree=FakeTree(inc=(np.zeros(2), 5.0)), iteration=12
    )
    eng.execute("break if iter>10 && gap<0.2", ctx, sess)
    assert eng.hit_reason(ctx) is not None
    res = eng.execute("break if gap<0.2 || iter>3", ctx, sess)
    assert any("||" in line for line in res.output)


@pytest.mark.unit
def test_iteration_breakpoint_and_tbreak_one_shot():
    eng = DebugCommandEngine()
    sess = DebugSession(RecordingFrontend())
    ctx5 = DebugContext.build(debug.Checkpoint.ITER_START, tree=FakeTree(), iteration=5)
    eng.execute("tbreak 5", ctx5, sess)
    assert eng.hit_reason(ctx5) == "iteration 5"
    # one-shot: does not fire a second time
    assert eng.hit_reason(ctx5) is None


# ── unit: safe steer ─────────────────────────────────────────────────────────


@pytest.mark.unit
def test_inject_adopts_validated_true_objective_not_relax_bound():
    """An adopted incumbent carries the validator's TRUE objective, never the
    relaxation bound in result_lbs (which would fabricate an incumbent)."""
    tree = FakeTree(inc=(np.array([1.0, 2.0]), 5.05))
    ctx = _batch_ctx(tree, debug.Checkpoint.BEFORE_IMPORT, validator=_fake_validator())
    adopted, obj, reason = ctx.steer.inject(ctx.result_sols[0])
    assert adopted is True
    assert reason == "adopted"
    # true objective 3.9 = _true_obj([0.5, 0.5]); relax bound is 3.5.
    assert obj == pytest.approx(3.9)
    assert tree.incumbent()[1] == pytest.approx(3.9)
    assert tree.incumbent()[1] != pytest.approx(float(ctx.result_lbs[0]))


@pytest.mark.unit
def test_inject_rejects_non_improving_candidate():
    tree = FakeTree(inc=(np.array([1.0, 2.0]), 1.0))
    ctx = _batch_ctx(tree, debug.Checkpoint.BEFORE_IMPORT, validator=_fake_validator())
    adopted, obj, reason = ctx.steer.inject(ctx.result_sols[0])
    assert adopted is False
    assert obj == pytest.approx(3.9)
    assert "not strictly improving" in reason
    assert tree.incumbent()[1] == pytest.approx(1.0)


@pytest.mark.unit
def test_inject_rejects_infeasible_candidate():
    """A candidate the validator rules infeasible never reaches the tree."""
    tree = FakeTree(inc=(np.array([1.0, 2.0]), 5.05))
    validator = _fake_validator(feasible=False)
    ctx = _batch_ctx(tree, debug.Checkpoint.BEFORE_IMPORT, validator=validator)
    adopted, obj, reason = ctx.steer.inject(ctx.result_sols[0])
    assert adopted is False
    assert obj is None
    assert "infeasible" in reason
    assert tree.incumbent()[1] == pytest.approx(5.05)  # untouched


@pytest.mark.unit
def test_inject_refuses_without_validator():
    """No validator wired => inject refuses loudly rather than trusting the
    caller (certificate safety, CLAUDE.md §1)."""
    tree = FakeTree()
    ctx = _batch_ctx(tree, debug.Checkpoint.BEFORE_IMPORT)  # validator=None
    assert ctx.steer.can_inject is False
    with pytest.raises(RuntimeError, match="no candidate validator"):
        ctx.steer.inject(ctx.result_sols[0])
    # The engine command reports it as unavailable instead of raising.
    eng = DebugCommandEngine()
    sess = DebugSession(RecordingFrontend())
    res = eng.execute("inject 0", ctx, sess)
    assert any("inject unavailable" in line for line in res.output)
    assert tree.incumbent() is None  # nothing was injected


@pytest.mark.unit
def test_inject_refuses_nonfinite():
    tree = FakeTree()
    ctx = _batch_ctx(tree, debug.Checkpoint.BEFORE_IMPORT, validator=_fake_validator())
    with pytest.raises(ValueError):
        ctx.steer.inject(np.array([np.nan, 0.0]))


@pytest.mark.unit
def test_hint_records_reordering():
    tree = FakeTree()
    ctx = _batch_ctx(tree, debug.Checkpoint.BEFORE_IMPORT)
    ctx.steer.hint([11], [1])
    assert tree.hint == ([11], [1])


# ── unit: fire hot-path ──────────────────────────────────────────────────────


@pytest.mark.unit
def test_fire_is_noop_when_detached():
    debug.detach()
    assert debug.fire(debug.Checkpoint.ITER_START, tree=FakeTree()) is False
    assert not debug.is_attached()


@pytest.mark.unit
def test_quit_requests_stop():
    class QuitFrontend:
        def interact(self, ctx, session):
            return Control.QUIT

    sess = DebugSession(QuitFrontend())
    debug.attach(sess)
    try:
        stop = debug.fire(debug.Checkpoint.ITER_START, tree=FakeTree(), iteration=0)
        assert stop is True
        assert sess.stop_requested
    finally:
        debug.detach()


# ── end-to-end on a real spatial-McCormick solve ─────────────────────────────


def _spatial_model():
    """A nonconvex MINLP (transcendental + bilinear) that routes to the
    spatial-McCormick B&B loop instrumented by the debugger."""
    m = do.Model("dbg_e2e")
    x = m.continuous("x", lb=0.1, ub=4.0)
    y = m.continuous("y", lb=0.1, ub=4.0)
    z = m.integer("z", lb=0, ub=3)
    m.subject_to(x * y + z >= 3.0)
    m.subject_to(y == do.exp(x) - 1.0)
    m.minimize(x + 0.5 * y + 0.3 * z)
    return m


@pytest.mark.smoke
@pytest.mark.requires_pounce
def test_checkpoints_fire_in_lifecycle_order():
    fe = RecordingFrontend(walk=True)
    debug.attach(DebugSession(fe))
    try:
        res = _spatial_model().solve(time_limit=20.0)
    finally:
        debug.detach()
    assert res.status == "optimal"
    seen = set(fe.hits)
    # every wired checkpoint is reached
    for cp in (
        "iter_start",
        "after_select",
        "before_import",
        "after_process",
        "terminated",
    ):
        assert cp in seen, f"{cp} never fired; saw {seen}"
    # order within an iteration is select -> import -> process
    i_sel = fe.hits.index("after_select")
    assert fe.hits.index("before_import") > i_sel
    assert fe.hits.index("after_process") > fe.hits.index("before_import")


@pytest.mark.smoke
@pytest.mark.requires_pounce
def test_no_op_debugger_is_bound_neutral():
    """CLAUDE.md §5: an attached no-op debugger must not perturb the search."""
    base = _spatial_model().solve(time_limit=20.0)

    debug.attach(DebugSession(RecordingFrontend(control=Control.CONTINUE)))
    try:
        dbg = _spatial_model().solve(time_limit=20.0)
    finally:
        debug.detach()

    assert dbg.node_count == base.node_count
    assert dbg.objective == base.objective  # exact, not approx


@pytest.mark.smoke
@pytest.mark.requires_pounce
def test_inject_cannot_corrupt_certificate(capsys):
    """Regression for the unvalidated-inject hole: steering ``inject`` at the
    BEFORE_IMPORT checkpoint must never change the certified optimum. The
    candidate (a relaxation solution) is validated against the original
    problem; an infeasible point is rejected outright, and a feasible one is
    injected with its true evaluated objective — so the certificate is
    identical either way. Before the fix, the relaxation *bound* was adopted
    as the incumbent objective and the solve certified a wrong optimum."""
    base = _spatial_model().solve(time_limit=20.0)
    assert base.status == "optimal"

    script = ["stop-at steer", "continue", "inject 0", "continue"]
    debug.attach(debug.make_session(script=script))
    try:
        res = _spatial_model().solve(time_limit=20.0)
    finally:
        debug.detach()

    err = capsys.readouterr().err
    assert "inject node[0]" in err, "the inject command never ran"
    assert res.status == "optimal"
    assert res.objective == pytest.approx(base.objective, rel=1e-6, abs=1e-6)


@pytest.mark.smoke
@pytest.mark.requires_pounce
def test_scripted_repl_end_to_end(capsys):
    """Drive the human REPL with a scripted command stream (no TTY)."""
    script = [
        "info",
        "break if nodes>=2",
        "continue",
        "print bound",
        "continue",
    ]
    sess = debug.make_session(script=script)
    debug.attach(sess)
    try:
        res = _spatial_model().solve(time_limit=20.0)
    finally:
        debug.detach()
    assert res.status == "optimal"
    err = capsys.readouterr().err
    assert "paused at" in err
    assert "discopt-dbg" in err


# ── JSON agent protocol ──────────────────────────────────────────────────────


def _drive_json(model, commands):
    """Run ``model`` under the JSON frontend fed ``commands``; return events."""
    import json as _json

    from discopt.debug.jsonproto import JsonFrontend

    it = iter(commands)

    def read():
        try:
            c = next(it)
        except StopIteration:
            return None
        return c if isinstance(c, str) else _json.dumps(c)

    events: list[dict] = []
    fe = JsonFrontend(read_fn=read, write_fn=events.append)
    debug.attach(DebugSession(fe))
    try:
        res = model.solve(time_limit=20.0)
    finally:
        debug.detach()
    return res, events


@pytest.mark.unit
def test_json_command_parsing_forms():
    from discopt.debug.jsonproto import _parse_command

    assert _parse_command("continue") == ("continue", None)
    assert _parse_command('"continue"') == ("continue", None)
    assert _parse_command('{"cmd": "print", "args": ["node", "0"], "id": 7}') == (
        "print node 0",
        7,
    )
    assert _parse_command('{"cmd": "break if gap<0.2", "id": 8}') == (
        "break if gap<0.2",
        8,
    )
    cmd, rid = _parse_command('{"nope": 1, "id": 3}')
    assert cmd is None and rid == 3


@pytest.mark.smoke
@pytest.mark.requires_pounce
def test_json_protocol_handshake_and_events():
    import json as _json

    res, events = _drive_json(
        _spatial_model(),
        [
            {"cmd": "info", "id": 1},
            {"cmd": "break", "args": ["if", "nodes>=2"], "id": 2},
            "continue",
            {"cmd": "print", "args": ["bound"], "id": 3},
            "continue",
            "continue",
        ],
    )
    assert res.status == "optimal"

    # hello handshake is first and self-describing.
    hello = events[0]
    assert hello["event"] == "hello"
    assert hello["protocol"] == "discopt-dbg/1"
    assert "iter_start" in hello["checkpoints"]
    assert "new_incumbent" in hello["events"]
    assert hello["capabilities"]["mutate_iterate"] is False
    assert hello["capabilities"]["safe_steer"] is True

    kinds = [e["event"] for e in events]
    assert "pause" in kinds
    assert "terminated" in kinds
    # request_id is echoed on results.
    results = {e["request_id"]: e for e in events if e["event"] == "result"}
    assert results[1]["command"] == "info"
    assert results[3]["output"] == ["bound = 1.04943"]
    # the whole stream is strict-JSON clean (no Infinity/NaN).
    for e in events:
        _json.loads(_json.dumps(e, allow_nan=False))


# ── pure-Rust MILP fast-path (PyO3 checkpoint hook) ──────────────────────────


def _tree_knapsack():
    """A 30-item, 3-row binary multi-knapsack the root does not close (23 nodes,
    0.11 s, 2026-12-04). The 10-item knapsack these debugger tests used is closed at
    the root since the root rounds' NS bounds floor the root node
    (``DISCOPT_MILP_ROOT_ROUND_BOUND``), so the tree checkpoints never fired. The
    capacities were 216.5 / 216.5 / 192.5 until ``DISCOPT_MILP_ROW_SIDE_ROUND``
    rounded those sides to integers and closed that model at the root too; integer
    capacities leave the rounding nothing to do on the rows as written."""
    vals = [
        51,
        23,
        15,
        24,
        30,
        50,
        32,
        14,
        26,
        40,
        50,
        46,
        59,
        19,
        54,
        12,
        37,
        23,
        20,
        42,
        25,
        38,
        23,
        17,
        47,
        31,
        43,
        43,
        57,
        31,
    ]
    rows = [
        [
            12,
            27,
            37,
            38,
            35,
            28,
            18,
            18,
            6,
            11,
            16,
            17,
            25,
            22,
            29,
            36,
            35,
            32,
            39,
            16,
            36,
            37,
            12,
            21,
            24,
            29,
            29,
            8,
            21,
            8,
        ],
        [
            38,
            12,
            20,
            35,
            23,
            28,
            22,
            34,
            25,
            27,
            20,
            19,
            25,
            23,
            32,
            25,
            21,
            35,
            12,
            20,
            22,
            36,
            20,
            26,
            7,
            34,
            20,
            22,
            8,
            29,
        ],
        [
            27,
            16,
            31,
            23,
            6,
            12,
            14,
            8,
            22,
            6,
            23,
            29,
            25,
            20,
            14,
            36,
            16,
            34,
            20,
            18,
            29,
            39,
            32,
            25,
            8,
            31,
            32,
            19,
            17,
            11,
        ],
    ]
    caps = [218, 218, 194]
    m = do.Model("dbg_tree_knapsack")
    xs = [m.integer(f"x{i}", lb=0, ub=1) for i in range(len(vals))]
    for w, cap in zip(rows, caps):
        m.subject_to(sum(wi * xi for wi, xi in zip(w, xs)) <= cap)
    m.maximize(sum(v * xi for v, xi in zip(vals, xs)))
    return m


def _pure_milp_model():
    """A pure binary knapsack that routes to the Rust ``solve_milp`` fast-path
    (``nlp_solver='simplex'``) — the loop that runs entirely in Rust."""
    m = do.Model("dbg_milp")
    xs = [m.integer(f"x{i}", lb=0, ub=1) for i in range(10)]
    vals = [8, 5, 3, 6, 4, 7, 9, 2, 5, 6]
    wts = [5, 3, 2, 4, 3, 5, 6, 1, 2, 4]
    m.subject_to(sum(w * xi for w, xi in zip(wts, xs)) <= 14)
    m.maximize(sum(v * xi for v, xi in zip(vals, xs)))
    return m


@pytest.mark.smoke
def test_rust_milp_hook_fires_across_pyo3():
    fe = RecordingFrontend(walk=True)
    debug.attach(DebugSession(fe))
    try:
        res = _tree_knapsack().solve(time_limit=15.0, nlp_solver="simplex")
    finally:
        debug.detach()
    assert res.status == "optimal"
    seen = set(fe.hits)
    # the Rust hook fires the aggregate checkpoints (no per-node batch on this path)
    assert "iter_start" in seen
    assert "after_process" in seen
    assert "terminated" in seen


@pytest.mark.smoke
def test_rust_milp_hook_is_bound_neutral():
    """A no-op debugger must not perturb the pure-Rust MILP search."""
    base = _pure_milp_model().solve(time_limit=15.0, nlp_solver="simplex")

    debug.attach(DebugSession(RecordingFrontend(control=Control.CONTINUE)))
    try:
        dbg = _pure_milp_model().solve(time_limit=15.0, nlp_solver="simplex")
    finally:
        debug.detach()

    assert dbg.node_count == base.node_count
    assert dbg.objective == base.objective


@pytest.mark.smoke
def test_rust_milp_quit_stops_early():
    class QuitFrontend:
        def interact(self, ctx, session):
            return Control.QUIT

    debug.attach(DebugSession(QuitFrontend()))
    try:
        res = _pure_milp_model().solve(time_limit=15.0, nlp_solver="simplex")
    finally:
        debug.detach()
    # Aborted before proving optimality -> a valid, uncertified partial result:
    # never a false "optimal"/"infeasible", and no fallback engine silently
    # resumes a solve the user quit.
    assert res.status in ("feasible", "node_limit", "time_limit", "unknown")


# ── on-error mode & protocol honesty ─────────────────────────────────────────


@pytest.mark.smoke
@pytest.mark.requires_pounce
def test_on_error_pauses_only_on_failure():
    """``debug="on-error"``: no pause on a certified optimum; exactly one
    pause at TERMINATED when the solve fails (error = the final status)."""
    ok = RecordingFrontend()
    debug.attach(DebugSession(ok, enter_on_error=True))
    try:
        res = _spatial_model().solve(time_limit=20.0)
    finally:
        debug.detach()
    assert res.status == "optimal"
    assert ok.hits == [], "on-error session paused on a successful solve"

    # time_limit=0.0 fails deterministically: the loop's first elapsed check
    # breaks immediately, so even a fully warm solve cannot certify (a small
    # positive limit races the JAX cache and flakes on fast machines).
    fail = RecordingFrontend()
    debug.attach(DebugSession(fail, enter_on_error=True))
    try:
        res = _spatial_model().solve(time_limit=0.0)
    finally:
        debug.detach()
    assert res.status != "optimal"
    assert fail.hits == ["terminated"], f"expected one terminated pause, got {fail.hits}"


@pytest.mark.unit
def test_handshake_advertises_only_wired_checkpoints():
    """Every checkpoint in the hello handshake has a live fire-site — no dead
    vocabulary a client could wait on forever."""
    from discopt.debug.jsonproto import JsonFrontend

    hello = JsonFrontend()._hello()
    assert hello["checkpoints"] == [
        "iter_start",
        "after_select",
        "before_import",
        "after_process",
        "incumbent_found",
        "terminated",
    ]


@pytest.mark.unit
def test_stop_at_unwired_checkpoint_errors_cleanly():
    eng = DebugCommandEngine()
    sess = DebugSession(RecordingFrontend())
    ctx = DebugContext.build(debug.Checkpoint.ITER_START, tree=FakeTree(), iteration=0)
    res = eng.execute("stop-at tighten", ctx, sess)
    assert res.ok is False
    assert any("error" in line for line in res.output)


@pytest.mark.smoke
@pytest.mark.requires_pounce
def test_json_result_ok_flag():
    """Agents can branch on ``ok``: False for unknown/unavailable commands,
    True for successful ones."""
    res, events = _drive_json(
        _spatial_model(),
        [
            {"cmd": "bogus", "id": 1},
            {"cmd": "inject", "args": ["0"], "id": 2},  # no batch at iter_start
            {"cmd": "info", "id": 3},
            "continue",
            "continue",
        ],
    )
    assert res.status == "optimal"
    results = {e["request_id"]: e for e in events if e["event"] == "result"}
    assert results[1]["ok"] is False
    assert results[2]["ok"] is False
    assert results[3]["ok"] is True


# ── nits: run-N one-shot, strict make_session ────────────────────────────────


@pytest.mark.unit
def test_run_is_one_shot_and_break_del_clears_temp():
    """`run N` pauses once at iteration N without leaving a breakpoint behind,
    and `break del N` clears one-shot breaks too."""
    eng = DebugCommandEngine()
    sess = DebugSession(RecordingFrontend())
    ctx0 = DebugContext.build(debug.Checkpoint.ITER_START, tree=FakeTree(), iteration=0)
    res = eng.execute("run 3", ctx0, sess)
    assert res.control is Control.CONTINUE
    assert 3 in eng.temp_breaks and 3 not in eng.iter_breaks
    ctx3 = DebugContext.build(debug.Checkpoint.ITER_START, tree=FakeTree(), iteration=3)
    assert eng.hit_reason(ctx3) == "iteration 3"
    assert eng.hit_reason(ctx3) is None  # consumed: nothing left behind
    # break del also clears a pending one-shot
    eng.execute("run 7", ctx0, sess)
    eng.execute("break del 7", ctx0, sess)
    ctx7 = DebugContext.build(debug.Checkpoint.ITER_START, tree=FakeTree(), iteration=7)
    assert eng.hit_reason(ctx7) is None


@pytest.mark.unit
def test_run_counts_from_the_start_or_from_here():
    """``run 5`` at iteration 20 would run to the end; it is refused, and ``run +5`` is
    what was meant (#2933)."""
    eng = DebugCommandEngine()
    sess = DebugSession(RecordingFrontend())
    ctx = DebugContext.build(debug.Checkpoint.ITER_START, tree=FakeTree(), iteration=20)
    refused = eng.execute("run 5", ctx, sess)
    assert not refused.ok and refused.control is not Control.CONTINUE and not eng.temp_breaks
    assert "run +" in refused.output[0]
    assert eng.execute("run +5", ctx, sess).control is Control.CONTINUE
    assert eng.temp_breaks == {25}


@pytest.mark.unit
def test_make_session_rejects_unknown_mode():
    """A typo'd debug= string raises instead of silently opening the REPL."""
    with pytest.raises(ValueError, match="unknown mode"):
        debug.make_session("jsn")
    with pytest.raises(ValueError, match="unknown mode"):
        debug.make_session("onerror")
    # The documented forms still work.
    assert debug.make_session(True) is not None
    assert debug.make_session("on-error").enter_on_error is True


# ── nits: thread-local attachment ────────────────────────────────────────────


@pytest.mark.unit
def test_attachment_is_thread_local():
    """Attaching in one thread must not leak into another: each thread's solves
    see only its own session."""
    import threading

    sess = DebugSession(RecordingFrontend())
    debug.attach(sess)
    try:
        seen_in_thread = []

        def worker():
            seen_in_thread.append(debug.current())
            # Attaching in the worker must not clobber the main thread either.
            debug.attach(DebugSession(RecordingFrontend()))
            debug.detach()

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        assert seen_in_thread == [None], "main-thread session leaked into worker"
        assert debug.current() is sess, "worker attach/detach clobbered main thread"
    finally:
        debug.detach()


# ── nits: Ctrl-C on the pure-Rust path aborts, not swallowed ─────────────────


@pytest.mark.smoke
def test_rust_milp_keyboard_interrupt_aborts():
    """KeyboardInterrupt raised by the frontend on the pure-Rust MILP path
    stops the search and re-raises — it must not be swallowed into a
    normal-looking result."""

    class InterruptFrontend:
        def interact(self, ctx, session):
            raise KeyboardInterrupt

    debug.attach(DebugSession(InterruptFrontend()))
    try:
        with pytest.raises(KeyboardInterrupt):
            _pure_milp_model().solve(time_limit=15.0, nlp_solver="simplex")
    finally:
        debug.detach()
    # The debugger machinery is still healthy afterward.
    res = _pure_milp_model().solve(time_limit=15.0, nlp_solver="simplex")
    assert res.status == "optimal"
