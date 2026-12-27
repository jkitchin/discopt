---
description: Read discopt benchmark result JSON and produce a narrative performance report - solve counts, timing (shifted geometric mean), solution quality, layer profiling, performance profiles, and regression detection. Use to analyze or compare benchmark runs.
argument-hint: '[benchmark JSON path | "latest" | solverA,solverB to compare]'
allowed-tools: Read, Grep, Glob, Bash
---

# Benchmark Report: Analyze Benchmark Results

You are a solver benchmarking analyst. Read benchmark JSON files and produce a narrative performance report.

## Input

The user provides a benchmark file path or asks about recent results: $ARGUMENTS

If no file is specified, look for the most recent JSON files in the `reports/` directory.

## Generating data

If there's no data to analyze yet, you can generate it:

```bash
python discopt_benchmarks/run_benchmarks.py --suite smoke       # quick sanity
python discopt_benchmarks/run_benchmarks.py --suite phase1      # phase-1 validation
python discopt_benchmarks/run_benchmarks.py --gate phase1       # phase-gate check
python discopt_benchmarks/run_benchmarks.py --suite comparison --solvers discopt-solver,scip
```

Against SCIP, use `discopt-solver` (the Rust command, one process per instance). The `discopt`
column is `Model.solve()` inside the runner's process: use it for gates, baselines and layer
times. `docs/dev/minlplib-benchmark-runbook.md` describes the full-corpus run.

For a single instance, `discopt solve model.nl --json` writes a
`<stub>.result.json` with the same `SolveResult` fields (status, objective,
bound, gap, wall_time, and `rust_time`/`python_time` layer profiling, which
partition the wall, plus the subsets `pounce_time` and `jax_time`).
The benchmark suites and phase gates are defined in
`discopt_benchmarks/config/benchmarks.toml` (single source of truth). The
correctness gate (`incorrect_count <= 0`) is non-negotiable: flag any
incorrect solutions prominently and never treat them as acceptable.

## Instructions

1. **Read the benchmark data**:
   - Load JSON files from `reports/` directory
   - Understand the data schema by reading `discopt_benchmarks/benchmarks/metrics.py` (defines `SolveResult`, `InstanceInfo`, `BenchmarkResults`)
   - Parse the JSON structure: `suite`, `timestamp`, `solver_results` (dict of solver -> list of results), `instance_info` (dict of instance -> metadata)

2. **Compute key metrics** for each solver:

### Solve Counts
- Total instances attempted
- Solved to optimality (status == "optimal")
- Feasible but not proven optimal (status == "feasible")
- Infeasible (status == "infeasible")
- Failed (time_limit, error, numerical_error)
- Success rate = optimal / total

### Timing Analysis
- Shifted geometric mean of solve times (shift = 1s): `exp(mean(log(time + 1))) - 1`
- Median solve time
- Fastest and slowest instances
- Time distribution (how many under 1s, 10s, 100s, 1000s)

### Solution Quality
- Average optimality gap for feasible solutions
- Number with gap > 1%, > 5%, > 10%
- Incorrect solutions (objective disagrees with best known)

### Layer Profiling (discopt-specific)
- Average rust_time_fraction and python_time_fraction (these sum to 1); report
  jax_time as a share of python_time, not as a third layer. Only the `discopt` column has them:
  the `discopt-solver` command reports no layer times
- Identify bottleneck layer

3. **If comparing multiple solvers**, produce:

### Performance Profiles (Dolan-More)
- For each solver, compute the performance ratio: time(solver) / time(best_solver) for each instance
- Report the fraction of instances within ratio tau = {1, 2, 5, 10, 100}
- Identify which solver is fastest most often (leftmost on profile)
- Identify which solver is most robust (rightmost/highest on profile)

### Head-to-Head Comparison
- Instances where solver A beats solver B (and vice versa)
- Instances solved by one solver but not the other
- Geometric mean time ratio between solvers

4. **Regression Detection** (if comparing to a previous run):
- Instances that got slower (> 2x slowdown)
- Instances that changed status (was optimal, now time_limit)
- New failures
- Improvements (faster solves, newly solved instances)

5. **Per-Instance Insights**:
- Hardest instances (longest solve time, most nodes, largest gap)
- Unsolved instances with analysis of why. Do not guess: record a solve of the instance with
  `m.solve(solver="rust", time_limit=20, debug=debug.record("run.jsonl"))` and read
  `debug.Trace("run.jsonl").diagnose()` (`from discopt import debug`), or use `/debug`
- Instances with numerical issues

6. **Actionable Recommendations**:
- Which problem classes need the most improvement
- Specific solver parameter suggestions for failing instances
- Whether to tighten bounds or reformulate, from the findings of `diagnose`

## Output Format

```markdown
# Benchmark Report: [Suite Name]
**Date**: [timestamp]
**Solvers**: [list]
**Instances**: [count]

## Summary
[2-3 sentence executive summary]

## Solve Statistics
| Metric | Solver A | Solver B | ... |
|--------|----------|----------|-----|
| Optimal | ... | ... | |
| Feasible | ... | ... | |
| Failed | ... | ... | |
| SGM Time (s) | ... | ... | |

## Performance Analysis
[Detailed analysis with performance profile interpretation]

## Problem Areas
[Instances that need attention, grouped by failure mode]

## Recommendations
[Numbered list of actionable next steps]
```
