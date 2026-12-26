#!/usr/bin/env python3
"""
discopt Benchmark CLI

Usage:
    # Run smoke tests (quick sanity check)
    python run_benchmarks.py --suite smoke

    # Run phase gate check
    python run_benchmarks.py --gate phase1

    # Run comparison benchmark with report
    python run_benchmarks.py --suite comparison --solvers discopt,baron --report

    # Run nightly regression check
    python run_benchmarks.py --suite nightly --baseline reports/latest.json

    # List available suites
    python run_benchmarks.py --list-suites
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

# Ensure package is importable
sys.path.insert(0, str(Path(__file__).parent))

from benchmarks.metrics import BenchmarkResults, evaluate_phase_gate


def main():
    parser = argparse.ArgumentParser(
        description="discopt Benchmark Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--suite", type=str, default="smoke",
        help="Benchmark suite to run (smoke, phase1, phase2, phase3, full, nightly, comparison)"
    )
    parser.add_argument(
        "--gate", type=str, default=None,
        help="Evaluate phase gate criteria (phase1, phase2, phase3, phase4)"
    )
    parser.add_argument(
        "--solvers", type=str, default="discopt",
        help="Comma-separated list of solvers to benchmark"
    )
    parser.add_argument(
        "--report", action="store_true",
        help="Generate markdown report after benchmarking"
    )
    parser.add_argument(
        "--baseline", type=str, default=None,
        help="Path to baseline results JSON for regression detection"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for results JSON"
    )
    parser.add_argument(
        "--list-suites", action="store_true",
        help="List available benchmark suites"
    )
    parser.add_argument(
        "--ci", action="store_true",
        help="CI mode: compact JSON output for pipeline integration"
    )
    parser.add_argument(
        "--save-baseline", action="store_true",
        help="Save current results as baseline for future regression detection"
    )
    parser.add_argument(
        "--compare-baseline", action="store_true",
        help="Compare against saved baseline (auto-detected if available)"
    )
    parser.add_argument(
        "--history", action="store_true",
        help="Print historical trend table for the suite"
    )
    parser.add_argument(
        "--subprocess", action="store_true",
        help="Use the subprocess-isolated ScaledRunner (resumable, parallel). "
             "Recommended for the full MINLPLib suite."
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel worker processes (only with --subprocess)"
    )
    parser.add_argument(
        "--mem-limit-mb", type=int, default=8192,
        help="Per-instance address-space cap in MB (only with --subprocess)"
    )
    parser.add_argument(
        "--scaled-out-dir", type=str, default=None,
        help="Output directory for the ScaledRunner (default: reports/<suite>_<timestamp>/)"
    )
    parser.add_argument(
        "--fetch", action="store_true",
        help="Fetch MINLPLib into the local cache before running"
    )
    parser.add_argument(
        "--minlplib-cache", type=str, default=None,
        help="Override the MINLPLib cache dir (defaults to ~/.cache/discopt/minlplib)"
    )
    parser.add_argument(
        "--minlplib-version", type=str, default="current",
        help="MINLPLib snapshot version tag (default: current)"
    )
    parser.add_argument(
        "--use-cache", action="store_true",
        help="Load instances from the MINLPLib cache directory rather than vendored test data"
    )
    parser.add_argument(
        "--pin-baseline", action="store_true",
        help="After the run, write current results to baselines/<suite>.json"
    )
    parser.add_argument(
        "--strict-time", action="store_true",
        help="In gate mode, treat >1.5x per-instance time regression as failure"
    )
    parser.add_argument(
        "--suite-results", action="append", default=[], metavar="SUITE=PATH",
        help="In gate mode, supply the results file for a criterion's declared suite "
             "(repeatable). Use this when a panel was saved under a name that is not "
             "the suite's, e.g. --suite-results global50=reports/cert0_2026-08-11.json. "
             "Auto-discovery only accepts reports/<suite>_*.json, so the mapping must "
             "be stated rather than assumed."
    )
    parser.add_argument(
        "--report-format", type=str, default=None,
        choices=[None, "default", "minlplib"],
        help="Report style (default = legacy markdown, minlplib = MINLPLib-style per-class table)"
    )

    args = parser.parse_args()

    if args.list_suites:
        _list_suites()
        return

    if args.history:
        from utils.history import print_trend
        print_trend(args.suite)
        return

    if args.gate:
        _run_gate_check(args)
        return

    _run_benchmark(args)


def _list_suites():
    """List available benchmark suites."""
    tiers = {
        "small":   "~60 stratified MINLPLib instances, 60s/inst   (~30 min on 8 workers)",
        "medium":  "~250 stratified MINLPLib instances, 300s/inst (~2 h on 8 workers)",
        "full":    "All MINLPLib instances, 600s/inst             (~12-30 h on 8 workers)",
    }
    other = {
        "smoke":         "Quick sanity check (10 instances, 60s limit)",
        "phase1":        "Phase 1 validation (small instances, ≤10 vars)",
        "phase2":        "Phase 2 validation (medium instances, ≤50 vars)",
        "phase3":        "Phase 3 validation (large instances, ≤100 vars)",
        "comparison":    "Head-to-head solver comparison (curated set)",
        "nightly":       "Nightly CI regression suite (100 instances)",
        "global_opt":    "Global optimality verification (known optima)",
        "lp":            "Pure LP instances",
        "qp":            "Quadratic programming instances",
        "nlp_smoke":     "Pure-NLP smoke (20 MINLPLib NLP instances, 60s; --use-cache)",
        "nlp":           "Pure-NLP panel (all proven MINLPLib NLP <=500 vars, 300s; --use-cache)",
        "lp_netlib":     "Rust LP solver vs Netlib",
        "nlp_cutest":    "Hybrid NLP solver vs CUTEst",
        "pooling":       "GPU-amenable pooling problems",
        "gpu_scaling":   "GPU batching scalability measurement",
    }
    print("\nStratified MINLPLib tiers (preferred for the --gate workflow):\n")
    for name, desc in tiers.items():
        print(f"  {name:15s}  {desc}")
    print("\nOther suites:\n")
    for name, desc in other.items():
        print(f"  {name:15s}  {desc}")
    print()


def _run_gate_check(args):
    """Run phase gate evaluation.

    Two modes:

      1. ``--gate <suite>`` with a pinned baseline at
         ``baselines/<suite>.json`` → baseline regression check
         (solved-count + incorrect-count, optionally time).
      2. ``--gate phaseN`` with TOML criteria in benchmarks.toml → phase gate
         criterion evaluation (legacy behavior).

    Mode 1 takes precedence when a baseline file exists.
    """
    from utils.baseline import (
        baseline_path as _bpath,
        compare_to_baseline,
        format_gate_report,
        load_baseline,
        save_gate_report,
    )

    print(f"\n{'='*60}")
    print(f"Gate Check: {args.gate}")
    print(f"{'='*60}\n")

    results_path = Path(args.output) if args.output else _find_latest_results(args.gate)
    # A panel named after the gate is not required: `phase4` has no `[suites.phase4]`
    # and every one of its criteria is declared against `full` or `comparison`, so its
    # evidence comes from those suites' own files. Its absence is only fatal for the
    # baseline mode below, and for a TOML gate whose declared suites are ALL missing.
    benchmark = (
        BenchmarkResults.load(results_path)
        if results_path and results_path.exists()
        else None
    )

    # Mode 1: baseline regression gate
    baseline = load_baseline(args.gate) if benchmark is not None else None
    if baseline is not None:
        # Pull MINLPLib known optima from the cached index if available.
        known_optima = _known_optima_for_gate(args)
        report = compare_to_baseline(
            current=benchmark,
            baseline=baseline,
            suite=args.gate,
            solver="discopt",
            known_optima=known_optima,
            strict_time=args.strict_time,
        )
        print(format_gate_report(report))
        out = Path("reports") / f"{args.gate}_gate_report.json"
        save_gate_report(report, out)
        print(f"\nGate report saved: {out}")
        print(f"Baseline: {_bpath(args.gate)}")
        sys.exit(0 if report.passed else 1)

    # Mode 2: TOML phase gate criteria
    gate_config = _load_gate_config(args.gate)
    if not gate_config:
        print(f"ERROR: No baseline at baselines/{args.gate}.json AND no gate "
              f"configuration in benchmarks.toml for '{args.gate}'")
        if benchmark is None:
            print(f"(No results found for '{args.gate}' either. "
                  f"Run: python run_benchmarks.py --suite {args.gate})")
        sys.exit(1)

    suite_results = _load_suite_results_for_gate(
        gate_config, args.gate, benchmark, getattr(args, "suite_results", None)
    )
    if not suite_results:
        declared = sorted(
            {c.get("suite", "") for c in gate_config.get("criteria", {}).values() if c.get("suite")}
        )
        print(f"ERROR: gate '{args.gate}' has no evidence. Its criteria are declared "
              f"against {declared}, and no results file was found for any of them.")
        for suite in declared:
            print(f"  {suite}: {_how_to_produce(suite)}")
        sys.exit(1)

    all_passed, criteria = evaluate_phase_gate(
        args.gate,
        benchmark,
        gate_config,
        known_optima=_known_optima_for_gate(args),
        suite_results=suite_results,
    )

    # Display results. The `Suite` column is not decoration: before #1420 every
    # criterion was evaluated against one file regardless of the suite it declared,
    # and there was no way to see that from the output.
    print(f"{'Criterion':<34s} {'Suite':<16s} {'Target':>10s} {'Actual':>10s}  Status")
    print("-" * 88)
    for c in criteria:
        target_str = f"{'≥' if c.direction == 'min' else '≤'} {c.target}"
        if c.status == "not_measured":
            actual_str = "--"
            status = "⚪ NOT MEASURED"
        else:
            actual_str = f"{c.actual:.4f}" if isinstance(c.actual, float) else str(c.actual)
            status = "✅ PASS" if c.passed else "🔴 FAIL"
        print(
            f"{c.name:<34s} {c.suite:<16s} {target_str:>10s} {actual_str:>10s}  {status}"
        )
        if c.detail:
            print(f"{'':<34s} └─ {c.detail}")

    failed = [c for c in criteria if c.status == "fail"]
    unmeasured = [c for c in criteria if c.status == "not_measured"]

    print()
    if all_passed:
        print("✅ ALL CRITERIA PASSED — proceed to next phase")
        sys.exit(0)

    # A not-measured criterion blocks the gate exactly as a failure does — a gate
    # must never go green on something nobody measured — but the two are reported
    # separately so the reader knows whether to fix the solver or the panel.
    if failed:
        print(f"🔴 {len(failed)} CRITERIA FAILED — do not proceed")
    if unmeasured:
        print(
            f"⚪ {len(unmeasured)} CRITERIA NOT MEASURED — the gate cannot pass until "
            "each one has a panel (see the reasons above). This is a missing "
            "measurement, not a solver result."
        )
    sys.exit(1)


def _load_suite_results_for_gate(
    gate_config: dict,
    gate_name: str,
    primary: BenchmarkResults | None,
    overrides: list[str] | None = None,
) -> dict[str, BenchmarkResults]:
    """Latest results for every suite the gate's criteria declare.

    Each criterion in ``benchmarks.toml`` names the suite it is measured on; the
    evaluator needs one ``BenchmarkResults`` per distinct suite. Suites with no
    results file on disk are simply absent from the map, which the evaluator turns
    into a named ``not_measured`` verdict rather than a silent substitution.

    ``overrides`` are ``SUITE=PATH`` strings from ``--suite-results``. They exist for
    the real case where a panel was saved under a name that is not its suite's — e.g.
    ``reports/cert0_*.json`` carries ``suite="cert0"`` but is in fact the global50
    panel the cert0 criteria are declared against. Auto-discovery will not assume
    that; the operator states it, and the mapping lands in the run's output.
    """
    loaded: dict[str, BenchmarkResults] = {}
    for spec in overrides or []:
        if "=" not in spec:
            print(f"ERROR: --suite-results expects SUITE=PATH, got {spec!r}", file=sys.stderr)
            sys.exit(1)
        suite, _, raw = spec.partition("=")
        path = Path(raw)
        if not path.exists():
            print(f"ERROR: --suite-results {suite}: {path} does not exist", file=sys.stderr)
            sys.exit(1)
        loaded[suite] = BenchmarkResults.load(path)
        print(f"  suite {suite!r}: {path}  (explicit --suite-results)")

    tried: set[str] = set(loaded)
    for crit in gate_config.get("criteria", {}).values():
        suite = crit.get("suite")
        if not suite or suite in tried:
            continue
        tried.add(suite)
        if primary is not None and (suite == gate_name or suite == primary.suite):
            loaded[suite] = primary
            continue
        path = _find_latest_results(suite)
        if path and path.exists():
            loaded[suite] = BenchmarkResults.load(path)
            print(f"  suite {suite!r}: {path}")
        else:
            how = _how_to_produce(suite)
            print(f"  suite {suite!r}: no results in reports/ — criteria not measured. {how}")
    print()
    return loaded


def _how_to_produce(suite: str) -> str:
    """One line telling the reader which harness produces a missing suite's panel."""
    cfg = _load_suite_config(suite)
    if cfg is None:
        return f"No [suites.{suite}] entry in benchmarks.toml."
    for src in cfg.get("sources", []) or []:
        if src not in _LOADABLE_SOURCES:
            return _SOURCE_HARNESS.get(src, f"No {src} loader exists in this tree.")
    return f"Run: python -u discopt_benchmarks/run_benchmarks.py --suite {suite}"


def _known_optima_for_gate(args) -> dict[str, float]:
    """Best-effort known optima for gate correctness checks.

    Merges two self-contained sources with the (optional) MINLPLib cache:
      * the committed certification oracle file
        ``docs/dev/data/cert-optima.json`` (global50 BARON optima + perf-panel
        oracles) — always available, no external fetch (cert:T0.5);
      * the MINLPLib cache index, when present, which the cache values override
        the committed file with (fresher, larger).
    """
    optima: dict[str, float] = {}
    # Committed oracle file (repo-relative), so the cert0 gate is evaluable
    # without a MINLPLib checkout.
    cert_optima = (
        Path(__file__).resolve().parent.parent / "docs" / "dev" / "data" / "cert-optima.json"
    )
    try:
        if cert_optima.exists():
            with open(cert_optima) as fh:
                optima.update({k: float(v) for k, v in json.load(fh).items()})
    except Exception:
        pass
    try:
        from scripts.fetch_minlplib import get_cache_dir, get_instancedata_path
        from utils.minlplib_data import known_optima_from_index, load_instance_data

        cache = Path(args.minlplib_cache).expanduser() if args.minlplib_cache else get_cache_dir()
        csv = get_instancedata_path(cache, args.minlplib_version)
        if csv.exists():
            index = load_instance_data(csv)
            optima.update(known_optima_from_index(index))
    except Exception:
        pass
    return optima


def _load_minlplib_from_cache(
    args,
    suite_config: dict | None,
) -> tuple[list, dict[str, float], Path]:
    """Load instances + known optima from the fetched MINLPLib cache.

    Mirrors _load_minlplib_instances but uses the cache directory and the
    full instancedata.csv index instead of the vendored ~30 .nl files.
    """
    from scripts.fetch_minlplib import get_cache_dir, get_instancedata_path, get_nl_dir
    from utils.minlplib_data import known_optima_from_index, load_instance_data
    from benchmarks.metrics import InstanceInfo

    cache = Path(args.minlplib_cache).expanduser() if args.minlplib_cache else get_cache_dir()
    nl_dir = get_nl_dir(cache, args.minlplib_version)
    csv = get_instancedata_path(cache, args.minlplib_version)

    if not nl_dir.is_dir():
        print(f"ERROR: MINLPLib cache not populated at {nl_dir}. Run with --fetch first.",
              file=sys.stderr)
        sys.exit(1)

    index = load_instance_data(csv) if csv.exists() else {}
    known_optima = known_optima_from_index(index)

    max_vars = suite_config.get("max_variables", 10**9) if suite_config else 10**9
    max_cons = suite_config.get("max_constraints", 10**9) if suite_config else 10**9
    max_instances = suite_config.get("max_instances", 10**9) if suite_config else 10**9
    problem_class_filter = suite_config.get("problem_class") if suite_config else None
    inline = suite_config.get("instance_list_inline") if suite_config else None
    list_file = suite_config.get("instance_list") if suite_config else None

    instances: list[InstanceInfo] = []
    nl_files = sorted(nl_dir.glob("*.nl"))
    allowed = _read_instance_list(list_file)
    if inline:
        allowed = (allowed or set()) | set(inline)
    if allowed is not None:
        nl_files = [p for p in nl_files if p.stem in allowed]
        # Preserve list-file ordering: emit instances in the order they appear,
        # falling back to alphabetical for anything not in the list.
        order = _instance_list_order(list_file)
        if order:
            rank = {n: i for i, n in enumerate(order)}
            nl_files.sort(key=lambda p: rank.get(p.stem, len(order)))

    for nl in nl_files:
        name = nl.stem
        meta = index.get(name)
        n_vars = meta.n_vars if meta else 0
        n_cons = meta.n_constraints if meta else 0
        cat = meta.category_bucket if meta else "unknown"

        if n_vars and n_vars > max_vars:
            continue
        if n_cons and n_cons > max_cons:
            continue
        if problem_class_filter and cat.lower() != problem_class_filter.lower():
            continue

        instances.append(InstanceInfo(
            name=name,
            num_variables=n_vars,
            num_constraints=n_cons,
            best_known_objective=known_optima.get(name),
            problem_class=cat.lower(),
            source="minlplib",
        ))
        if len(instances) >= max_instances:
            break

    return instances, known_optima, nl_dir


def _run_scaled(args, suite_config: dict, instances: list, known_optima: dict[str, float]) -> Path:
    """Run the subprocess-isolated ScaledRunner and return the consolidated JSON path."""
    from benchmarks.scaled_runner import ScaledConfig, ScaledRunner
    from scripts.fetch_minlplib import get_cache_dir, get_nl_dir

    time_limit = suite_config.get("time_limit_seconds", 3600) if suite_config else 3600

    out_dir = Path(args.scaled_out_dir) if args.scaled_out_dir else (
        Path("reports") / f"{args.suite}_{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}"
    )

    cache = Path(args.minlplib_cache).expanduser() if args.minlplib_cache else get_cache_dir()
    nl_dir = get_nl_dir(cache, args.minlplib_version)

    # Build (name, nl_path) pairs from the InstanceInfo list.
    instance_specs: list[tuple[str, Path]] = []
    info_by_name = {inst.name: inst for inst in instances}
    for inst in instances:
        nl_path = nl_dir / f"{inst.name}.nl"
        if not nl_path.exists():
            # Fallback to vendored data
            for candidate in [
                Path("python/tests/data/minlplib_nl") / f"{inst.name}.nl",
                Path("python/tests/data/minlplib") / f"{inst.name}.nl",
            ]:
                if candidate.exists():
                    nl_path = candidate
                    break
        if nl_path.exists():
            instance_specs.append((inst.name, nl_path))
        else:
            print(f"  skip {inst.name}: no .nl file found", file=sys.stderr)

    cfg = ScaledConfig(
        suite_name=args.suite,
        out_dir=out_dir,
        time_limit=time_limit,
        mem_limit_mb=args.mem_limit_mb,
        n_workers=args.workers,
        solver_name="discopt",
        solver_options={},
    )
    runner = ScaledRunner(cfg)
    runner.run(instance_specs, instance_info=info_by_name)
    consolidated = runner.save_consolidated()
    print(f"\nConsolidated results: {consolidated}")

    # Append history entry as the in-process path does.
    try:
        from utils.history import append_to_history
        results = runner.collect()
        hp = append_to_history(args.suite, results)
        print(f"History updated: {hp}")
    except Exception as e:  # noqa: BLE001
        print(f"history update skipped: {e}")

    # Pin baseline if requested
    if args.pin_baseline:
        from utils.baseline import save_baseline
        results = runner.collect()
        bp = save_baseline(results, args.suite)
        print(f"Baseline pinned: {bp}")

    # Reports
    if args.report or args.report_format:
        _emit_reports(args, runner.collect(), known_optima)

    return consolidated


def _emit_reports(args, results: BenchmarkResults, known_optima: dict[str, float]) -> None:
    fmt = args.report_format or "default"
    if fmt == "minlplib":
        from utils.reporting import generate_minlplib_report
        from utils.minlplib_data import load_instance_data
        from scripts.fetch_minlplib import get_cache_dir, get_instancedata_path

        cache = Path(args.minlplib_cache).expanduser() if args.minlplib_cache else get_cache_dir()
        csv = get_instancedata_path(cache, args.minlplib_version)
        index = load_instance_data(csv) if csv.exists() else {}
        out = Path("reports") / f"{args.suite}_minlplib_report.md"
        generate_minlplib_report(results, index, output_path=out)
    else:
        from utils.reporting import generate_report
        out = Path("reports") / f"{args.suite}_report.md"
        generate_report(results, known_optima=known_optima, output_path=out)


def _run_benchmark(args):
    """Run a benchmark suite."""
    from benchmarks.runner import (
        BenchmarkConfig,
        BenchmarkRunner,
        SolverConfig,
        SolverUnavailableError,
    )

    # Fetch MINLPLib first if requested
    if args.fetch:
        from scripts.fetch_minlplib import fetch, get_cache_dir
        cache = Path(args.minlplib_cache).expanduser() if args.minlplib_cache else get_cache_dir()
        fetch(cache_dir=cache, version=args.minlplib_version)

    print("\ndiscopt Benchmark Runner")
    print(f"Suite: {args.suite}")
    print(f"Solvers: {args.solvers}")
    print(f"Time: {datetime.now().isoformat()}")
    print()

    # Load suite config
    suite_config = _load_suite_config(args.suite)
    _require_loadable_sources(args.suite, suite_config)
    time_limit = suite_config.get("time_limit_seconds", 3600) if suite_config else 3600

    # Build solver configs
    solver_names = [s.strip() for s in args.solvers.split(",")]
    # A name with no [solvers.*] table used to fall back to solver_type="internal",
    # and every internal solver dispatches to discopt -- so a typo such as
    # `--solvers discopt,scpi` ran discopt twice and labelled one column "scpi".
    unknown = [n for n in solver_names if _load_solver_config(n) is None]
    if unknown:
        print(
            f"ERROR: no [solvers.*] entry in config/benchmarks.toml for {unknown}. "
            f"Known solvers: {sorted(_load_toml_config().get('solvers', {}))}",
            file=sys.stderr,
        )
        sys.exit(1)
    solver_configs = []
    for name in solver_names:
        solver_toml = _load_solver_config(name)
        solver_configs.append(SolverConfig(
            name=name,
            command=solver_toml.get("command", name),
            solver_type=solver_toml.get("type", "internal"),
            nl_interface=solver_toml.get("nl_interface", False),
            options=solver_toml.get("options", {}),
            preflight_probe=solver_toml.get("preflight_probe", "minlp"),
            build=solver_toml.get("build"),
        ))

    # Load instances either from the MINLPLib cache or the vendored test data.
    # ``data_dir`` must follow the instances: selecting names from the cache while
    # the runner resolves .nl files against the vendored corpus silently shrinks the
    # panel to whatever overlaps (see BenchmarkConfig.data_dir).
    nl_dir: Path | None = None
    if args.use_cache:
        instances, known_optima, nl_dir = _load_minlplib_from_cache(args, suite_config)
    else:
        instances, known_optima = _load_minlplib_instances(suite_config)

    config = BenchmarkConfig(
        suite_name=args.suite,
        time_limit=time_limit,
        num_runs=1,
        solvers=solver_configs,
        data_dir=nl_dir,
    )

    # A suite that resolves to nothing must not report metrics. Every rate in
    # the gate table (incorrect_count, geomean ratios, root-gap coverage) is
    # computed over the rows that ran, so an empty panel produces a full set of
    # vacuously-passing numbers -- a green gate that measured nothing. Refuse.
    if not instances:
        print(
            f"ERROR: suite {args.suite!r} resolved to 0 instances. Its declared "
            "instance_list is missing or matches nothing in the local corpus "
            "(see the WARN above). Not running: an empty panel would report "
            "gate metrics that passed by not being evaluated.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Every external solver must solve a probe with a known optimum before any
    # instance runs, on both the in-process and the --subprocess path. A missing
    # binary, a wrong binary or a demo license otherwise surfaces as a column of
    # ERROR rows that the summary reports as "0/50 solved".
    try:
        BenchmarkRunner(config).preflight_external_solvers()
    except SolverUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    # Subprocess-isolated, resumable path (recommended for full MINLPLib).
    if args.subprocess:
        _run_scaled(args, suite_config or {}, instances, known_optima)
        return

    runner = BenchmarkRunner(config)
    runner.load_instances(instances)
    runner.load_known_optima(known_optima)

    # An instance whose .nl cannot be resolved does not fail loudly: the internal
    # path records status=ERROR with wall_time=inf and the external path hands the
    # solver a bare name it reports "unknown" for. Both then land in the summary as
    # "not solved", so a panel that never opened a single model still prints a
    # plausible-looking "12/150" for every solver. Same class as the empty-panel
    # refusal above -- refuse before running, and name what is missing.
    unresolved = [i.name for i in instances if runner._find_nl_file(i.name) is None]
    if unresolved:
        shown = ", ".join(unresolved[:10]) + (" ..." if len(unresolved) > 10 else "")
        print(
            f"ERROR: {len(unresolved)}/{len(instances)} instances in suite "
            f"{args.suite!r} have no .nl file reachable from data_dir="
            f"{config.data_dir or '<vendored corpus>'}: {shown}\n"
            "Not running: unreachable instances are scored as unsolved, which reads "
            "as a solver result rather than a missing corpus. Pass --use-cache (and "
            "--fetch once) to run against the MINLPLib cache.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Run
    runner.run_all()

    # Save results
    output_path = Path(args.output) if args.output else None
    runner.save_results(output_path)

    # Print summary table
    results = runner.results
    from benchmarks.metrics import (
        final_gap_stats,
        incorrect_count,
        proved_optimal_count,
        shifted_geometric_mean,
        solved_count,
    )

    n_instances = len(results.get_instances())
    print(f"\nSuite: {args.suite} ({n_instances} instances, {time_limit}s limit)")
    print("-" * 88)
    print(f"{'Solver':<15s} {'Solved':>8s} {'Proved':>8s} {'Incorrect':>10s} "
          f"{'SGM(s)':>10s} {'Med(s)':>10s} {'Total(s)':>10s} {'Med Gap':>10s}")
    print("-" * 88)
    for solver_name in results.get_solvers():
        solver_results = results.get_results(solver_name)
        n_solved = solved_count(solver_results)
        n_proved = proved_optimal_count(solver_results)
        n_incorrect = incorrect_count(solver_results, known_optima)
        times = [r.wall_time for r in solver_results if r.is_solved]
        sgm = shifted_geometric_mean(times)
        gap_stats = final_gap_stats(solver_results)
        med_gap = gap_stats["median"]

        # Med(s) is over SOLVED instances only -- same population as SGM, so the
        # two columns are comparable. Total(s) is over EVERY instance including
        # timeouts and errors: it answers "how long did this panel cost", which a
        # solved-only statistic hides precisely when a solver times out most.
        med_time = statistics.median(times) if times else float("nan")
        total_time = sum(r.wall_time for r in solver_results)

        sgm_str = f"{sgm:.2f}" if sgm < 1e6 else "inf"
        med_time_str = f"{med_time:.2f}" if med_time == med_time else "N/A"
        total_str = f"{total_time:.1f}"
        gap_str = f"{med_gap:.2%}" if med_gap == med_gap else "N/A"
        solved_str = f"{n_solved}/{n_instances}"
        proved_str = f"{n_proved}/{n_instances}"
        print(
            f"{solver_name:<15s} {solved_str:>8s} {proved_str:>8s}"
            f" {n_incorrect:>10d} {sgm_str:>10s} {med_time_str:>10s}"
            f" {total_str:>10s} {gap_str:>10s}"
        )
    print("-" * 88)

    # Append to history
    try:
        from utils.history import append_to_history
        history_path = append_to_history(args.suite, results)
        print(f"History updated: {history_path}")
    except Exception:
        pass

    # Save baseline if requested
    if args.save_baseline:
        baseline_dir = Path("reports/baselines")
        baseline_dir.mkdir(parents=True, exist_ok=True)
        baseline_path = baseline_dir / f"{args.suite}_baseline.json"
        results.save(baseline_path)
        print(f"Baseline saved: {baseline_path}")

    # Pin baseline (writes to checked-in baselines/ directory)
    if args.pin_baseline:
        from utils.baseline import save_baseline
        bp = save_baseline(results, args.suite)
        print(f"Pinned baseline: {bp}")

    # Compare against baseline
    baseline_path_for_compare = None
    if args.compare_baseline or args.baseline:
        if args.baseline:
            baseline_path_for_compare = Path(args.baseline)
        else:
            candidate = Path("reports/baselines") / f"{args.suite}_baseline.json"
            if candidate.exists():
                baseline_path_for_compare = candidate

    if baseline_path_for_compare and baseline_path_for_compare.exists():
        from benchmarks.metrics import BenchmarkResults, detect_regressions
        baseline = BenchmarkResults.load(baseline_path_for_compare)
        for solver_name in results.get_solvers():
            alerts = detect_regressions(
                results.get_results(solver_name),
                baseline.get_results(solver_name),
            )
            if alerts:
                print(f"\nRegressions vs baseline ({solver_name}):")
                for alert in alerts:
                    severity = alert["severity"].upper()
                    print(f"  [{severity}] {alert['message']}")
            else:
                print(f"\nNo regressions vs baseline ({solver_name})")

    # Generate report if requested
    if args.report or args.report_format:
        try:
            _emit_reports(args, results, known_optima)
        except ImportError as e:
            print(f"\nReport generation failed: {e}")


def _find_latest_results(suite: str) -> Path | None:
    """Most recent `reports/{suite}_*.json` that is actually a BenchmarkResults file.

    The glob is loose and `reports/` is shared: `phase3_*` also matches the gate
    *reports* this very command writes (`phase3_gate_*.json`), and `global50_*` also
    matches the 3-way script's output (`global50_3way_*.json`). Both carry different
    schemas, and taking the newest match blindly made `--gate phase3` and `--gate
    cert0` die with `KeyError: 'suite'` instead of evaluating. Skip anything that
    does not carry the three keys `BenchmarkResults.load` requires.
    """
    reports_dir = Path("reports")
    if not reports_dir.exists():
        return None
    required = {"suite", "timestamp", "solver_results"}
    for path in sorted(reports_dir.glob(f"{suite}_*.json"), reverse=True):
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict) and required <= set(data):
            return path
    return None


def _load_toml_config() -> dict:
    """Load the benchmarks.toml configuration."""
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    config_path = Path(__file__).parent / "config" / "benchmarks.toml"
    if not config_path.exists():
        return {}
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def _load_gate_config(gate_name: str) -> dict | None:
    """Load gate configuration from TOML config."""
    config = _load_toml_config()
    return config.get("gates", {}).get(gate_name)


def _load_suite_config(suite_name: str) -> dict | None:
    """Load suite configuration from TOML config."""
    config = _load_toml_config()
    return config.get("suites", {}).get(suite_name)


#: Instance corpora this runner can actually load. Everything else needs a different
#: harness (CUTEst has `scripts/run_cutest_benchmarks.py` + `config/cutest_suites.toml`)
#: or has no loader in the tree at all.
_LOADABLE_SOURCES = {"minlplib"}

_SOURCE_HARNESS = {
    "cutest": (
        "CUTEst runs through its own harness: "
        "`python -u discopt_benchmarks/scripts/run_cutest_benchmarks.py --suite cutest_nlp` "
        "(suites in config/cutest_suites.toml). It needs `make setup-cutest` first."
    ),
    "netlib": "No Netlib loader exists in this tree.",
    "kennington": "No Kennington loader exists in this tree.",
    "suitesparse": "No SuiteSparse loader exists in this tree.",
}


def _require_loadable_sources(suite: str, suite_config: dict | None) -> None:
    """Refuse a suite whose declared corpus this runner cannot load.

    ``sources`` was decorative: every suite went through the MINLPLib loader whatever
    it declared, so `--suite lp_netlib` ran 122 MINLPLib instances and saved them as
    `reports/lp_netlib_*.json` — a panel of the wrong corpus under the right name,
    which a phase gate would then read as Netlib evidence (measured 2026-09-22 on
    `6dc49ebe`; same for nlp_cutest, sparse_matrices, lp_kennington). Refuse instead:
    a missing panel is recoverable, a mislabelled one is not.
    """
    sources = list((suite_config or {}).get("sources", []) or [])
    unloadable = [s for s in sources if s not in _LOADABLE_SOURCES]
    if not unloadable:
        return
    print(
        f"ERROR: suite {suite!r} declares sources={sources}, but this runner can only "
        f"load {sorted(_LOADABLE_SOURCES)}. Running it anyway would resolve instances "
        "from MINLPLib and save them under this suite's name — the wrong corpus "
        "labelled as the right one.",
        file=sys.stderr,
    )
    for s in unloadable:
        print(f"  {s}: {_SOURCE_HARNESS.get(s, 'No loader exists in this tree.')}", file=sys.stderr)
    sys.exit(1)


def _read_instance_list(path: str | Path | None) -> set[str] | None:
    """Parse an instance-list file (one name per line; '#'-comments ignored).

    Returns None if no path given (meaning "no filter"), or a set of names
    if the file exists. A non-existent path returns an empty set so the caller
    sees "filtered to nothing" rather than silently running everything.
    """
    if not path:
        return None
    # `instance_list` may be given inline as a TOML array (e.g. minlptests_smoke)
    # rather than a path. Before this, `Path(<list>)` raised TypeError and the suite
    # could not be run at all.
    if isinstance(path, (list, tuple)):
        return {str(n) for n in path}
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).parent / p
    if not p.exists():
        print(f"WARN: instance_list {p} not found", file=sys.stderr)
        return set()
    names: set[str] = set()
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            names.add(line)
    return names


def _load_cert_optima() -> dict[str, float]:
    """The vendored BARON optima for the certification panel.

    ``docs/dev/data/cert-optima.json`` is the panel's oracle (global50 + the
    perf panel). Returns ``{}`` if it is absent -- a missing oracle must not
    take the runner down, but it must also not be mistaken for "everything was
    verified": every caller merges this on top of its own map and instances
    with no entry keep ``best_known_objective=None``, which the metrics layer
    already reports as unverified rather than correct.
    """
    p = Path(__file__).parent.parent / "docs" / "dev" / "data" / "cert-optima.json"
    if not p.exists():
        print(f"WARN: cert optima {p} not found; panel instances will have no oracle",
              file=sys.stderr)
        return {}
    with open(p) as f:
        raw = json.load(f)
    return {str(k): float(v) for k, v in raw.items()}


def _instance_list_order(path: str | Path | None) -> list[str]:
    """Same as _read_instance_list but preserves file order."""
    if not path:
        return []
    if isinstance(path, (list, tuple)):
        return [str(n) for n in path]
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).parent / p
    if not p.exists():
        return []
    out: list[str] = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            out.append(line)
    return out


def _load_solver_config(solver_name: str) -> dict | None:
    """Load solver configuration from TOML config."""
    config = _load_toml_config()
    return config.get("solvers", {}).get(solver_name)


def _load_instance_classes() -> dict[str, str]:
    """Load instance classification from config/instance_classes.toml."""
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    config_path = Path(__file__).parent / "config" / "instance_classes.toml"
    if not config_path.exists():
        return {}
    with open(config_path, "rb") as f:
        data = tomllib.load(f)
    return data.get("instances", {})


def _load_minlplib_instances(
    suite_config: dict | None,
) -> tuple[list, dict[str, float]]:
    """Load MINLPLib instances from the test data directory.

    Returns (instances, known_optima) where instances is a list of InstanceInfo
    and known_optima maps instance name to expected objective.

    This is the DEFAULT path (no --fetch/--use-cache). It must apply the same
    suite filters as ``_load_minlplib_from_cache``: until it did, a suite whose
    membership is a list *file* (``instance_list``) silently ran every ``.nl``
    in the local corpus instead. ``--suite global50`` ran 119 instances, not 50,
    and reported them under the panel's name.
    """
    from benchmarks.metrics import InstanceInfo

    # Known optima from MINLPLib (verified by BARON/ANTIGONE/SCIP).
    #
    # This literal covers 21 of the 50 global50 names, so on the panel it left
    # ~85 of the instances it was asked about with no oracle at all. An instance
    # with `best_known_objective=None` cannot be counted incorrect, which makes
    # `incorrect_count` -- the zero-slack gate -- read 0 by not being evaluated.
    # `docs/dev/data/cert-optima.json` is the vendored BARON panel and covers 48
    # of the 50. The two are merged below rather than one replacing the other:
    # where both carry a value they agree to within 1e-6 (measured), so this
    # widens coverage without re-baselining any existing verdict.
    known_optima_map = {
        "ex1221": 7.66718007,
        "ex1225": 31.0,
        "ex1226": -17.0,
        "st_e13": 2.0,
        "st_e15": 7.66718007,
        "st_e27": 2.0,
        "st_e38": 7197.72714900,
        "st_e40": 30.41421350,
        "nvs01": 12.46966882,
        "nvs02": 5.96418452,
        "nvs03": 16.0,
        "nvs04": 0.72,
        "nvs05": 5.47093411,
        "nvs06": 1.77031250,
        "nvs07": 4.0,
        "nvs08": 23.44972735,
        "nvs10": -310.80,
        "nvs11": -431.0,
        "nvs12": -481.20,
        "nvs14": -40358.15477,
        "nvs15": 1.0,
        "nvs16": 0.70312500,
        "nvs21": -5.68478250,
        "prob03": 10.0,
        "prob06": 1.17712434,
        "prob10": 3.44550379,
        "gear": 0.0,
        "gear3": 0.0,
        "gear4": 1.64342847,
        "chance": 29.89437816,
        "dispatch": 3155.28792700,
        "meanvar": 5.24339907,
        "alan": 2.9250,
    }
    known_optima_map.update(_load_cert_optima())

    # Load instance classifications
    instance_classes = _load_instance_classes()

    # Find .nl files
    project_root = Path(__file__).parent.parent
    nl_dirs = [
        project_root / "python" / "tests" / "data" / "minlplib",
        project_root / "python" / "tests" / "data" / "minlplib_nl",
    ]

    found_instances = {}
    for nl_dir in nl_dirs:
        if not nl_dir.exists():
            continue
        for nl_file in sorted(nl_dir.glob("*.nl")):
            name = nl_file.stem
            if name not in found_instances:
                found_instances[name] = nl_file

    # Apply suite filters
    max_vars = suite_config.get("max_variables", 10000) if suite_config else 10000
    max_instances = suite_config.get("max_instances", 10000) if suite_config else 10000
    problem_class_filter = suite_config.get("problem_class") if suite_config else None
    instance_list_inline = suite_config.get("instance_list_inline") if suite_config else None
    list_file = suite_config.get("instance_list") if suite_config else None

    # Membership can be declared inline (`instance_list_inline`) or as a list
    # FILE (`instance_list`). Both must be honoured, and both fail closed:
    # `_read_instance_list` returns an empty set for a missing file, so a typo
    # in a suite table filters to nothing loudly instead of running the whole
    # corpus under the suite's name. Reading only the inline form is what let
    # `--suite global50` report 119 instances as the 50-instance panel.
    allowed = _read_instance_list(list_file)
    if instance_list_inline:
        allowed = (allowed or set()) | set(instance_list_inline)
    if allowed is not None:
        found_instances = {n: p for n, p in found_instances.items() if n in allowed}

    instances = []
    for name, nl_path in sorted(found_instances.items()):
        # Try to get variable count from parsing
        try:
            from discopt._rust import parse_nl_file
            parsed = parse_nl_file(str(nl_path))
            n_vars = parsed.n_vars
            n_cons = parsed.n_constraints
        except Exception:
            n_vars = 0
            n_cons = 0

        if n_vars > max_vars:
            continue

        # Determine problem class
        prob_class = instance_classes.get(name, "unknown")

        # Filter by problem class if specified
        if problem_class_filter and prob_class != problem_class_filter:
            continue

        instances.append(InstanceInfo(
            name=name,
            num_variables=n_vars,
            num_constraints=n_cons,
            best_known_objective=known_optima_map.get(name),
            problem_class=prob_class,
            source="minlplib",
        ))

        if len(instances) >= max_instances:
            break

    return instances, known_optima_map


if __name__ == "__main__":
    main()
