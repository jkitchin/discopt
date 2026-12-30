"""Phase 0 certification-observability instrumentation (cert:T0.1, cert:T0.2).

Pins the producers added to make the certification loop measurable:

* T0.1 — ``root_gap`` / ``root_time`` are populated on every discopt benchmark
  row, and ``evaluate_phase_gate`` computes ``root_gap_ratio_vs_baron`` without
  a KeyError (with and without a reference solver).
* T0.2 — opt-in bound-trajectory recording produces a monotone-in-time,
  bound-non-decreasing (min sense) trajectory, downsampled to the configured
  cap, and is *off* by default so the standard solve path is unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import tomllib

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

from benchmarks.metrics import (  # noqa: E402
    BenchmarkResults,
    SolveResult,
    SolveStatus,
    closed_within_10_nodes_fraction,
    evaluate_phase_gate,
    root_gap_populated_fraction,
    root_gap_ratio,
)
from benchmarks.runner import (  # noqa: E402
    BenchmarkConfig,
    BenchmarkRunner,
    SolverConfig,
    _downsample_trajectory,
)

# A small spatial-B&B instance that opens a tree (so the root snapshot fires and
# a multi-point trajectory is produced).
_SPATIAL_INSTANCE = "gear"


def _make_runner(**cfg_kwargs) -> tuple[BenchmarkRunner, SolverConfig]:
    solver = SolverConfig(name="discopt", command="", solver_type="internal")
    cfg = BenchmarkConfig(
        suite_name="cert-test",
        time_limit=60,
        num_runs=1,
        solvers=[solver],
        **cfg_kwargs,
    )
    return BenchmarkRunner(cfg), solver


def _run(instance: str, **cfg_kwargs) -> SolveResult:
    runner, solver = _make_runner(**cfg_kwargs)
    if runner._find_nl_file(instance) is None:
        pytest.skip(f"{instance}.nl not vendored")
    return runner._run_discopt(solver, instance, 0)


# ─────────────────────────── T0.1 ───────────────────────────


@pytest.mark.smoke
def test_root_gap_and_time_populated():
    """A discopt row carries a non-null, sane root_gap/root_time."""
    res = _run(_SPATIAL_INSTANCE)
    assert res.status == SolveStatus.OPTIMAL
    assert res.root_time is not None and res.root_time >= 0.0
    assert res.root_gap is not None
    # A gap is a non-negative relative quantity; the root bound is on the
    # correct side of the incumbent.
    assert res.root_gap >= -1e-12
    # The root cannot have taken longer than the whole solve.
    assert res.root_time <= res.wall_time + 1e-6


@pytest.mark.smoke
def test_root_gap_ratio_gate_no_keyerror():
    """evaluate_phase_gate computes root_gap_ratio_vs_baron with and without a
    baron reference — never a KeyError, per T0.1's test clause."""
    res = _run(_SPATIAL_INSTANCE)
    baron = SolveResult(
        instance=res.instance,
        solver="baron",
        status=res.status,
        objective=res.objective,
        bound=res.bound,
        root_gap=(res.root_gap or 0.0) * 0.9 + 1e-6,
    )

    class _Bench:
        instance_info: dict = {}

        def get_results(self, name):
            return [res] if name == "discopt" else []

        def get_solvers(self):
            # The evaluator derives reference columns from the panel when the caller
            # supplies none (#1420); a stub standing in for BenchmarkResults has to
            # answer this. Here there is no reference column — the test passes
            # `reference_solvers` explicitly in the arm that needs one.
            return ["discopt"]

    gate_cfg = {
        "criteria": {
            "rg": {"max": 1.3, "suite": "global50", "metric": "root_gap_ratio_vs_baron"}
        }
    }
    # With a baron reference: a finite ratio, no exception.
    ok, crits = evaluate_phase_gate(
        "cert", _Bench(), gate_cfg, reference_solvers={"baron": [baron]}
    )
    assert len(crits) == 1
    import math

    assert not math.isnan(crits[0].actual)
    # Without any reference solver: still no KeyError (actual is NaN → fails).
    ok2, crits2 = evaluate_phase_gate("cert", _Bench(), gate_cfg, reference_solvers=None)
    assert len(crits2) == 1


def test_root_gap_ratio_skips_nulls():
    """The ratio metric skips rows with a null root_gap on either side."""
    a = [SolveResult(instance="i1", solver="discopt", status=SolveStatus.OPTIMAL, root_gap=0.2)]
    b = [SolveResult(instance="i1", solver="baron", status=SolveStatus.OPTIMAL, root_gap=None)]
    import math

    assert math.isnan(root_gap_ratio(a, b))


# ─────────────────────────── T0.2 ───────────────────────────


def test_downsample_trajectory_preserves_endpoints_and_cap():
    pts = [[float(i), i, -100.0 + i, None if i < 3 else 5.0] for i in range(1200)]
    ds = _downsample_trajectory(pts, 500)
    assert len(ds) <= 500
    assert ds[0] == pts[0] and ds[-1] == pts[-1]
    assert all(ds[i][0] <= ds[i + 1][0] for i in range(len(ds) - 1))
    # Small inputs pass through unchanged.
    small = [[0.0, 0, -1.0, None], [1.0, 1, -0.5, 2.0]]
    assert _downsample_trajectory(small, 500) == small


@pytest.mark.smoke
def test_trajectory_recorded_when_opted_in():
    res = _run(_SPATIAL_INSTANCE, record_trajectory=True, trajectory_max_points=500)
    traj = res.trajectory
    assert traj is not None and len(traj) >= 1
    assert len(traj) <= 500
    times = [p[0] for p in traj]
    bounds = [p[2] for p in traj]
    # Monotone in t; bound non-decreasing in the internal minimization sense.
    assert all(times[i] <= times[i + 1] for i in range(len(times) - 1))
    assert all(bounds[i] <= bounds[i + 1] + 1e-9 for i in range(len(bounds) - 1))


@pytest.mark.smoke
def test_trajectory_off_by_default():
    """Default config records no trajectory (keeps the default path bound-neutral)."""
    res = _run(_SPATIAL_INSTANCE)
    assert res.trajectory is None


# ─────────────────────────── T0.3 ───────────────────────────


@pytest.mark.smoke
def test_reduction_separation_timers_present_and_bounded(monkeypatch):
    """On a spatial instance ``solver_stats`` carries the instrumentation schema:
    per-family reduction/separation *timers* (``reduce/`` / ``separate/``,
    cumulative seconds) and per-source cut *counts* (``cuts/``, added by the P3.1b
    cut-measurement work #417 and consumed by the p3_1* scripts). All values are
    non-negative floats; the timers sum to no more than the wall time; at least one
    timer is strictly positive (cert:T0.3).

    Plus per-decision cut-pool telemetry (``pool/gate_*``, cut-inheritance gating)
    and the ``row_filter/`` counters (#1039/#1150). ``gap_criterion`` is the one
    string entry (#1243).

    NOTE (schema, not a weakening): the ``sum(values) <= wall_time`` invariant is
    only meaningful for the *timer* families — ``cuts/`` values are counts and
    ``pool/`` values are categorical decision codes, not seconds — so it is asserted
    over the timer keys, and the non-timer keys are checked for non-negativity
    separately. Before #417/#563 broadened the schema, ``solver_stats`` held timers
    only; this test and the SolveResult docstring were the laggards. FOLLOW-UP:
    categorical ``pool/`` telemetry arguably belongs in its own field rather than a
    float-timer dict — tracked separately; this test pins the current shipped schema."""
    import discopt.modeling as dm

    runner, _ = _make_runner()
    nl = runner._find_nl_file(_SPATIAL_INSTANCE)
    if nl is None:
        pytest.skip(f"{_SPATIAL_INSTANCE}.nl not vendored")
    # The reduce/ and separate/ timers are the Python spatial tree's instrumentation.
    # Since #764 gear runs on the Rust solver (1 node, 0.29 s, measured
    # 2026-12-09), which emits neither, so pin the tree whose timers this test is about.
    import discopt.solver as _solver

    monkeypatch.setattr(_solver, "_crate_declines", lambda options: "the Python tree's timers")
    result = dm.from_nl(nl).solve(time_limit=30, gap_tolerance=1e-4, max_nodes=100_000)

    stats = result.solver_stats
    assert stats is not None and len(stats) > 0
    _TIMER_FAMILIES = ("reduce/", "separate/")
    # ``row_filter/`` (#1039/#1150) is COUNTS -- invocations and rows dropped by the
    # candidate-A row filter -- so it belongs here and not above: it is not seconds,
    # and admitting it to the timer families would corrupt the ``sum <= wall_time``
    # invariant below. It is emitted unconditionally, zeros included, precisely so a
    # dormant filter is distinguishable from an unwired counter, which is why it now
    # reaches this schema check on every spatial solve.
    # ``bound_provenance/`` (#1278 F) is also COUNTS -- certified nodes per bound
    # source -- emitted only when non-zero.
    # ``certificate/`` (#1551) holds the certificate guards' diagnostics: the
    # objective's float evaluation error at the incumbent (a non-negative width,
    # recorded on every certified solve the check applies to) and 0/1 flags.
    # ``recentre/`` (#1537 C, ``DISCOPT_RECENTRE``) holds COUNTS and 0/1 flags:
    # ``variables_moved`` and ``mapped_point_refused``, present only when the pass ran.
    # ``tree/`` (#1978) is COUNTS: ``py_spatial_score_picks``, the node selections
    # the Python-tree spatial score decided, present only when it is registered.
    # ``rlt_strip/`` (#1990) is COUNTS: the RLT strip-and-retry's ``retries`` and
    # ``certified``, emitted (zeros included) whenever the retry is enabled.
    _NON_TIMER_FAMILIES = (
        "cuts/",
        "pool/",
        "row_filter/",
        "bound_provenance/",
        "certificate/",
        "recentre/",
        "tree/",
        "rlt_strip/",
        # ``budget/`` (#1870 and later) is seconds the budget *reserved or extended*,
        # not time measured, so it is not a timer family.
        "budget/",
    )
    _KNOWN = _TIMER_FAMILIES + _NON_TIMER_FAMILIES
    # ``gap_criterion`` (#1243) is the one documented non-numeric entry: which arm
    # of the convergence test the returned pair meets, present only when one does.
    crit = stats.pop("gap_criterion", None)
    assert crit in (None, "absolute", "relative"), f"gap_criterion={crit!r}"
    # The #1551 guard's skip reason is the other string entry, present only when
    # the evaluation-error check did not apply.
    skipped = stats.pop("certificate/objective_eval_error_skipped", None)
    assert skipped is None or isinstance(skipped, str), f"skip reason={skipped!r}"
    # #1537 E's incumbent repair records why it did not run (``repair_skipped``)
    # or why it declined (``repair_declined``) as strings, present only then.
    # ``recentre/skipped`` (#1537 C) is the reason the recentring pass refused a
    # model it was asked to recentre, present only then.
    for key in ("certificate/repair_skipped", "certificate/repair_declined", "recentre/skipped"):
        why = stats.pop(key, None)
        assert why is None or isinstance(why, str), f"{key}={why!r}"
    # ``root/status`` (#1236 review finding 8) names the kernel's root arm as a string.
    root_status = stats.pop("root/status", None)
    assert root_status is None or isinstance(root_status, str), f"root/status={root_status!r}"
    # ``heuristics`` (#2441) is the per-heuristic ledger, a nested dict: one dict of
    # non-negative counters per heuristic, plus two summary entries.
    heur = stats.pop("heuristics", None)
    assert heur is None or isinstance(heur, dict), f"heuristics={heur!r}"
    n_heur = 0
    for name, entry in (heur or {}).items():
        if name == "incumbent_source":
            assert entry is None or isinstance(entry, str), f"incumbent_source={entry!r}"
        elif name == "time_to_first_feasible":
            assert entry is None or (isinstance(entry, float) and entry >= 0.0), entry
        elif name == "switches_not_applied":
            assert isinstance(entry, (list, tuple)), f"switches_not_applied={entry!r}"
        else:
            assert isinstance(entry, dict), f"heuristics[{name!r}]={entry!r}"
            n_heur += 1
            assert all(isinstance(v, (int, float)) and v >= 0 for v in entry.values()), (
                f"heuristics[{name!r}]={entry!r}"
            )
    assert heur is None or n_heur > 0, "the heuristics ledger names no heuristic"
    # Every other entry is a non-negative float in a known instrumentation family.
    assert all(isinstance(v, float) and v >= 0.0 for v in stats.values()), (
        f"non-float solver_stats: { {k: v for k, v in stats.items() if not isinstance(v, float)} }"
    )
    assert all(k.startswith(_KNOWN) for k in stats), (
        f"unexpected solver_stats keys: {[k for k in stats if not k.startswith(_KNOWN)]}"
    )
    timers = {k: v for k, v in stats.items() if k.startswith(_TIMER_FAMILIES)}
    # At least one timer is strictly positive (the solve did some reduction/separation).
    assert any(v > 0.0 for v in timers.values())
    # The instrumented timer phases are a subset of the wall clock (counts excluded).
    assert sum(timers.values()) <= result.wall_time + 1e-6


# ─────────────────────────── T0.5 ───────────────────────────


def test_root_gap_populated_fraction():
    rows = [
        SolveResult(instance="a", solver="discopt", status=SolveStatus.OPTIMAL, root_gap=0.1),
        SolveResult(instance="b", solver="discopt", status=SolveStatus.OPTIMAL, root_gap=0.0),
        SolveResult(instance="c", solver="discopt", status=SolveStatus.TIME_LIMIT, root_gap=None),
    ]
    assert root_gap_populated_fraction(rows) == pytest.approx(2 / 3)
    assert root_gap_populated_fraction([]) == 0.0


def _load_cert0_gate_config():
    toml = Path(__file__).resolve().parents[1] / "config" / "benchmarks.toml"
    with open(toml, "rb") as fh:
        return tomllib.load(fh)["gates"]["cert0"]


def test_cert0_gate_config_present_and_evaluates():
    """The [gates.cert0] criteria wire the T0.5 metric + the zero-slack
    correctness guard, and evaluate green on a synthetic all-covered, all-correct
    panel."""
    gate = _load_cert0_gate_config()
    crit = gate["criteria"]
    assert crit["root_gap_coverage"]["metric"] == "root_gap_populated_fraction"
    assert crit["root_gap_coverage"]["min"] == 0.9
    # Correctness stays a zero-slack gate.
    assert crit["zero_incorrect"]["metric"] == "incorrect_count"
    assert crit["zero_incorrect"]["max"] == 0

    rows = [
        SolveResult(
            instance=f"i{i}", solver="discopt", status=SolveStatus.OPTIMAL,
            objective=float(i), root_gap=0.01 * i,
        )
        for i in range(10)
    ]
    bench = BenchmarkResults(suite="cert0", timestamp="t")
    for r in rows:
        bench.add_result(r)
    optima = {f"i{i}": float(i) for i in range(10)}

    ok, crits = evaluate_phase_gate("cert0", bench, gate, known_optima=optima)
    by = {c.name: c for c in crits}
    assert by["root_gap_coverage"].actual == pytest.approx(1.0)
    assert by["root_gap_coverage"].passed
    assert by["zero_incorrect"].actual == 0
    assert by["zero_incorrect"].passed
    assert ok


def test_cert0_gate_fails_on_incorrect():
    """zero_incorrect must fail when an OPTIMAL row disagrees with the oracle —
    the check is never weakened."""
    gate = _load_cert0_gate_config()
    rows = [
        SolveResult(
            instance="i0", solver="discopt", status=SolveStatus.OPTIMAL,
            objective=99.0, root_gap=0.0,
        )
    ]
    bench = BenchmarkResults(suite="cert0", timestamp="t")
    for r in rows:
        bench.add_result(r)
    ok, crits = evaluate_phase_gate("cert0", bench, gate, known_optima={"i0": 0.0})
    by = {c.name: c for c in crits}
    assert by["zero_incorrect"].actual >= 1
    assert not by["zero_incorrect"].passed
    assert not ok


# ─────────────────────── T2.6: closed_within_10_nodes_fraction ───────────────────────

def _opt(name: str, nodes: int) -> SolveResult:
    """A proved-optimal discopt row with a given node count."""
    return SolveResult(
        instance=name, solver="discopt", status=SolveStatus.OPTIMAL,
        objective=1.0, bound=1.0, node_count=nodes,
    )


def test_closed_within_10_nodes_fraction_known_counts():
    """A fixture with known node counts yields the known fraction: of 4 proved
    rows, 3 close in ≤ 10 nodes (0, 7, 10) and 1 does not (153) → 3/4 = 0.75."""
    rows = [_opt("root_fathom", 0), _opt("cheap", 7), _opt("edge", 10), _opt("st_e36", 153)]
    assert closed_within_10_nodes_fraction(rows) == pytest.approx(0.75)


def test_closed_within_10_nodes_fraction_boundary_and_zero():
    """node_count == threshold counts as closed; a run that opens 11 nodes does
    not; node_count == 0 (root fathom / convex fast path) is the tightest close."""
    assert closed_within_10_nodes_fraction([_opt("x", 10)]) == pytest.approx(1.0)
    assert closed_within_10_nodes_fraction([_opt("x", 11)]) == pytest.approx(0.0)
    assert closed_within_10_nodes_fraction([_opt("x", 0)]) == pytest.approx(1.0)


def test_closed_within_10_nodes_fraction_denominator_is_proved_only():
    """The denominator is *proved-optimal* rows only — feasible (uncertified
    tail) and errored rows are excluded, so a large feasible tree does not dilute
    the metric. Of the two OPTIMAL rows here (both ≤ 10 nodes) the fraction is
    1.0 even though a feasible 900-node row is present."""
    rows = [
        _opt("a", 3),
        _opt("b", 8),
        SolveResult(instance="tail", solver="discopt", status=SolveStatus.FEASIBLE,
                    objective=1.0, bound=0.0, node_count=900),
        SolveResult(instance="err", solver="discopt", status=SolveStatus.ERROR),
    ]
    assert closed_within_10_nodes_fraction(rows) == pytest.approx(1.0)


def test_closed_within_10_nodes_fraction_empty_is_zero():
    """No proved-optimal rows → 0.0 (an honest 'nothing closed', not a NaN)."""
    assert closed_within_10_nodes_fraction([]) == pytest.approx(0.0)
    tail_only = [SolveResult(instance="t", solver="discopt", status=SolveStatus.FEASIBLE,
                             objective=1.0, node_count=500)]
    assert closed_within_10_nodes_fraction(tail_only) == pytest.approx(0.0)


def _load_cert2_gate_config():
    toml = Path(__file__).resolve().parents[1] / "config" / "benchmarks.toml"
    with open(toml, "rb") as fh:
        return tomllib.load(fh)["gates"]["cert2"]


def test_cert2_suite_and_gate_wired():
    """[suites.global50] resolves and [gates.cert2] wires the T2.6 metrics with
    the recorded corrections (existing geomean_ratio_vs_baron name; new
    closed_within_10_nodes_fraction; root_gap_ratio_vs_baron; zero-slack incorrect)."""
    toml = Path(__file__).resolve().parents[1] / "config" / "benchmarks.toml"
    with open(toml, "rb") as fh:
        cfg = tomllib.load(fh)

    # Every cert gate references suite "global50" — the suite table must exist.
    assert "global50" in cfg["suites"]
    assert cfg["suites"]["global50"]["instance_list"] == "config/baron_global50.txt"

    crit = _load_cert2_gate_config()["criteria"]
    assert crit["root_gap_vs_baron"]["metric"] == "root_gap_ratio_vs_baron"
    assert crit["root_gap_vs_baron"]["max"] == 1.3
    assert crit["geomean_vs_baron"]["metric"] == "geomean_ratio_vs_baron"
    assert crit["tree_closed_fraction"]["metric"] == "closed_within_10_nodes_fraction"
    assert crit["tree_closed_fraction"]["min"] == 0.30
    assert crit["zero_incorrect"]["metric"] == "incorrect_count"
    assert crit["zero_incorrect"]["max"] == 0


def test_cert2_gate_dispatch_evaluates_new_metric():
    """evaluate_phase_gate dispatches closed_within_10_nodes_fraction — a panel
    where 3/4 proved rows close in ≤ 10 nodes reads 0.75 and passes the ≥ 0.30
    criterion; the zero-slack correctness guard also passes on a correct panel."""
    gate = _load_cert2_gate_config()
    rows = [_opt("root_fathom", 0), _opt("cheap", 7), _opt("edge", 10), _opt("st_e36", 153)]
    bench = BenchmarkResults(suite="cert2", timestamp="t")
    for r in rows:
        bench.add_result(r)
    optima = {r.instance: 1.0 for r in rows}
    ok, crits = evaluate_phase_gate("cert2", bench, gate, known_optima=optima)
    by = {c.name: c for c in crits}
    assert by["tree_closed_fraction"].actual == pytest.approx(0.75)
    assert by["tree_closed_fraction"].passed
    assert by["zero_incorrect"].actual == 0
    assert by["zero_incorrect"].passed
