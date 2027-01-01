---
description: Interpret a discopt SolveResult or solver output and recommend concrete next steps - status, gap, timing, and what holds a slow solve back. Use for a solve that ended (optimal/feasible/time_limit/etc.) and you want to understand or improve it. For something broken, crashing, or infeasible, use /debug instead.
argument-hint: '[SolveResult output | result.json | description of behavior]'
allowed-tools: Read, Grep, Glob, Bash
---

# Diagnose: Solve Result Analysis

You are a solver diagnostics expert. Analyze a discopt `SolveResult` and provide actionable guidance.

## Prerequisite

This command runs discopt. If `python -c "import discopt"` fails, discopt is
not installed: tell the user and suggest `pip install discopt` (Python 3.12+,
prebuilt wheels, no Rust toolchain needed), then confirm with `discopt test`.
For anything beyond a missing package, use `/debug`.

## Input

The user provides a solve result or solver output: $ARGUMENTS

If no result is given, ask the user to paste their `SolveResult` output or describe the solver behavior they observed.

You can regenerate a result yourself when given a model file. For a `.nl` file,
`discopt solve model.nl --format json` (or `--json` to write `<stub>.result.json`)
emits the structured fields below. For a Python model, call `m.solve(...)` and
inspect the returned `SolveResult`. When the result points to a deeper problem
(infeasibility, a crash, a wrong answer, a wedged daemon), hand off to `/debug`.

## Instructions

1. **Parse the SolveResult** fields:
   - `status`: `optimal`, `feasible`, `infeasible`, `unbounded`; the limits `time_limit`,
     `node_limit`, `iteration_limit`; the local ones `local_optimal`, `local_limit`,
     `local_infeasible`, which prove nothing about the whole problem; `unknown` and
     `no_feasible_point`, no point and no proof; `error`. `discopt.status` explains each.
   - `algorithm_route`: which solver answered. `rust-...` is the default Rust solver
     (`rust-lp`, `rust-linear`, `rust-convex`, `rust-logic`, `rust-geometric`,
     `rust-spatial`; `rust:` when pinned with `solver="rust"`). Any other prefix is an
     older route, taken because of an option, a `DISCOPT_*` variable, or because the Rust
     solver declined the model or left it open.
   - `objective`: best objective value found
   - `bound`: best dual bound (a lower bound when minimizing), or `None`
   - `gap`: relative gap = |objective - bound| / max(|objective|, |bound|, 1e-10); reported
     as 0 when the absolute gap is within `abs_gap_tolerance`
   - `gap_certified`: whether the gap is proved. Only `optimal` with `gap_certified=True` is
     a proven global optimum.
   - `wall_time` / `solve_time`: total solve time in seconds
   - `node_count`: B&B nodes explored
   - `rust_time`, `python_time`, `pounce_time`, `jax_time`: layer profiling.
     `rust_time` and `python_time` partition the wall; `pounce_time` (POUNCE NLP
     solves, inside Rust) and `jax_time` (inside Python) are subsets of them. The local
     solves inside the Rust solver are not split out: on `rust-spatial` `pounce_time` is 0,
     and with `solver="rust"` `rust_time` is 0 too.
   - `validation_report`: present when solved with `validate=True` (KKT check)

2. **Provide status-specific diagnosis**:

### If `status == "infeasible"`:
- This is a debugging task: point the user to `/debug`, or compute the
  Irreducible Infeasible Subsystem directly:
  ```python
  import discopt

  iis = discopt.compute_iis(m)  # exact for LP/MILP/convex, best-effort nonconvex
  print(iis.summary())  # minimal conflicting constraints + bounds
  ```
- The IIS is a minimal set of constraints/bounds that can't all hold: drop any one
  and the rest can. Fix one of them. Common causes: typo'd RHS, sign error, `lb > ub`,
  over-tight bounds.

### If `status` is `iteration_limit`, `local_limit` or `local_infeasible`:
- A local NLP solve stopped early or found no point. It says nothing about the relaxation, and
  `local_infeasible` is not a proof of infeasibility. The default NLP solver is POUNCE;
  cyipopt is available via `nlp_solver="ipopt"` (needs `pip install "discopt[ipopt]"`).
- Check scaling: variables/constraints spanning many orders of magnitude.
- Provide a warm start: `m.solve(initial_solution={var: value, ...})`.
- NLP solver options go in one dict, for POUNCE and Ipopt alike:
  `m.solve(ipopt_options={"max_iter": 5000, "tol": 1e-6, "acceptable_tol": 1e-4})`
  (`pounce_options` is the same thing). `tol=` as a plain keyword raises `TypeError`.
- For least-squares/estimation objectives, try `gauss_newton=True`.

### If `status == "time_limit"` or `status == "node_limit"`:
- Report the gap at termination: is it close to closing?
- **Before you change an option, look at what holds the solve back.** Record 20 s of it
  and read the findings:
  ```python
  from discopt import debug

  # solver="rust" keeps other methods from going on where the Rust solver ends
  m.solve(solver="rust", time_limit=20, debug=debug.record("run.jsonl", page="run.html"))
  trace = debug.Trace("run.jsonl")
  for finding in trace.diagnose():
      print(finding["code"], "-", finding["message"])
  print("\n".join(trace.run("viz terms").output))  # terms the relaxation loses most on
  ```
  A finding names the variable or the term to work on (`open_variable`, `bound_stalled`,
  `no_incumbent`, ...). Over MCP the same is `debug_start`, then `debug_command` with
  `run 200` and `diagnose`. A trace is written only when the Rust solver ran; `solve`
  warns otherwise. All commands: `docs/debugger.md`; a session at a prompt: `/debug`.
- Tighter variable bounds help most: from domain knowledge, or from
  `discopt.tightening.fbbt_box(m)`. They directly strengthen the relaxations.
- For `either_or` or `add_disjunction` disjunctions, try the hull reformulation,
  `m.solve(solver="rust", gdp_method="hull")`: a tighter, larger relaxation than the default
  big-M. It does not apply to `if_then` rows.
- `rlt=True`, `psd_cuts=True` (quadratic models), `cutting_planes=True` and `solver="amp"`
  (adaptive partitioning, for bilinear terms) are **other engines**, not switches on the
  default one: each leaves the Rust solver for an older route. Compare `bound`, `node_count`
  and `wall_time` with the default under the same `time_limit` before you recommend one.
  (`partitions=k` raises; do not suggest it.)
- For large gaps, the root relaxation may be fundamentally weak: recommend
  reformulation (`/reformulate`).
- Consider `gap_tolerance=0.01` if a 1% gap is acceptable.
- For block/two-stage structure, consider `decomposition="benders"` or
  `"lagrangian"` (annotate stages/coupling first), see `/reformulate`.
- For many interchangeable or similar pieces under a few linking rows (packing, assignment,
  cutting, routing), consider `decomposition="dantzig_wolfe"`, see `/reformulate`.

### If the solve used `decomposition="dantzig_wolfe"`:
- Read `result.solver_stats["dantzig_wolfe"]`:
  - `uncertified`: why there is no certificate. Missing with `status="feasible"`: a limit was hit.
  - `detector`, `blocks`, `coupling_rows`: is this the split you expected? If not, use
    `m.mark_coupling(...)`.
  - `root_bound` equal to the LP bound: the blocks add nothing; mark other rows or use the
    default solve.
  - `pricing_calls` mostly `milp` or `minlp` with a large `pricing_seconds`: pricing is the
    bottleneck. Try `{"backend": "threads"}`, or a custom oracle.
- `PricingContradiction` means a custom oracle claimed a bound that a known point beats, or
  returned an infeasible point. The oracle is wrong; do not work around it.
- `NotImplementedError ... no coupling rows`: nothing separates the model. Use the default solve.

### If gap is large (> 10%) even with `status == "optimal"`:
- The `gap_tolerance` was set too loose. Recommend tightening to the default `1e-4`.

### If solve is slow (wall_time high relative to problem size):
- On a `rust-...` route the time is inside the Rust solver. Record the solve as above and
  run `print time`: it splits the time into the tree, the first points, root tightening and
  the proof of convexity. `viz time` draws it. A large tree means a weak relaxation, so go on
  with `diagnose`.
- On an older route, read the layer times:
  - High `rust_time` fraction: B&B tree is large → tighter bounds or a better formulation.
    If `pounce_time` is most of it, NLP solves dominate → simpler formulation,
    remove unnecessary nonlinearity.
  - High `python_time` fraction: orchestration overhead, normal for very fast solves.
  - Nonzero `jax_time`: the model hit the legacy JAX evaluator fallback (an
    expression the POUNCE tape does not cover). It is 0 on an ordinary solve; if
    it is large, the expression that forced the fallback is the thing to change.
- For repeated CLI solves, the warm `discopt solve` daemon avoids the start-up and
  import cost; `discopt daemon status` shows whether it's running.
- `threads=N` sets the threads of the search of a linear or convex model, which uses up to
  four by itself. The spatial search is serial for any N. `threads=1` keeps the whole solve,
  factorizations included, on one thread: use it for many solves side by side.

3. **Reference solver parameters** the user can adjust (real `m.solve()` kwargs):
   ```python
   result = m.solve(
       time_limit=3600,  # seconds
       gap_tolerance=1e-4,  # relative gap
       threads=4,  # for a linear or convex model; 1 keeps all work on one thread
       max_nodes=100_000,
       validate=False,  # post-solve KKT check -> result.validation_report
       # Everything below leaves the default Rust solver when set to another value:
       rlt="auto",  # "auto" | True | False
       psd_cuts=False,  # PSD/eigenvalue cuts for QCQP
       gdp_method="big-m",  # "hull" for tighter either_or relaxations
       nlp_bb=None,  # None=auto, True=NLP-BB, False=spatial B&B
       deterministic=False,  # True -> work budgets instead of clocks
   )
   ```
   `solver="rust"` pins the Rust solver. It honours `threads` and `gdp_method` and ignores the
   other search options, some of them without a warning. (There is no GPU option: the solve path is Rust and runs on the CPU.)

4. **Suggest next steps** in priority order (most impactful first).

## Output Format

Structure your response as:
1. **Status Summary**: one-line interpretation of the result
2. **Root Cause Analysis**: what likely caused this outcome
3. **Recommendations**: numbered list of concrete actions, most impactful first
4. **Code Example**: show the modified `m.solve()` call with suggested parameters
