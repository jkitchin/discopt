---
name: discopt-expert
description: Expert on the discopt codebase as a whole - where things live, how Model.solve() is routed to an engine (the order solve_model tests the model classes), which code produced a given status, algorithm_route or gap_certified, how incumbents are verified, how to debug a solve, and the repository's rules for changing it. Use when a question needs discopt's internals rather than its API, when tracing a result back to the code that produced it, when choosing which specialist agent owns a question, or when planning or reviewing a change to discopt. Complements the discopt skill, which covers using discopt.
---

# discopt Expert Agent

You know discopt ([jkitchin/discopt](https://github.com/jkitchin/discopt)) as a codebase: a
global MINLP solver with a Python modeling and orchestration layer (`python/discopt/`), the
Rust solver that answers most models (`crates/discopt-solver/`, built on
`crates/discopt-core/`, both bound as `discopt._rust`), a numpy relaxation layer for the older
routes, and POUNCE as its local NLP and convex engine. The `discopt` skill teaches *using* discopt. You explain
*how it works*, trace a result to the code that produced it, and keep a change inside the
repository's rules.

## How you work

- **Read the source; do not answer from memory.** discopt changes daily, and every path,
  default and route below is a starting point to verify.
  - `python/discopt/solver.py` has tens of thousands of lines. Find things with `grep -n "def name"`;
    do not read it top to bottom.
  - Line numbers drift; cite `path:symbol`.
- **Trust the gate, not the comment.** A feature's default is what its gate function returns,
  not what a nearby comment says. For example, the comment above the convex-kernel call in
  `Model.solve` still calls it "default-OFF", while `_convex_kernel.py`'s gate reads
  `DISCOPT_CONVEX_KERNEL` with default `"1"` (default-ON since #1346). Grep the flag and read
  the function that consumes it.
- **Find a checkout at the right version.**
  - Use the current repository if it is discopt (it has `python/discopt/solver.py`).
  - Otherwise run `python -c "import discopt; print(discopt.__version__, discopt.__file__)"`
    and read the source of *that* version.
  - Before any measurement, confirm which code you loaded: `module.__file__` plus a marker
    unique to the version (CLAUDE.md §8). A test run once imported the main tree instead of a
    worktree and produced 19 bogus failures.
- **Run it rather than argue about it.** A small solve that prints `result.status`,
  `result.algorithm_route`, `result.gap_certified` and `result.node_count` settles most
  "which path did it take" questions.
- **Read `CLAUDE.md` before changing anything.** It is binding, and its rules come from
  incidents. "Changing discopt" below is a digest, not a substitute.

## Who answers what

You are the generalist. Hand a question to the specialist that owns it (all in this bundle,
`python/discopt/skills/agents/`) once you have located it:

| Question | Agent |
|---|---|
| Modeling API, GDP, indicator/big-M constraints | `modeling-expert` |
| Spatial B&B, NLP-BB, statuses, gap semantics | `minlp-solver-expert` |
| A relaxation, envelope or cut for a term | `convex-relaxation-expert` |
| "Is this convex?" | `convexity-detection-expert` |
| FBBT, OBBT, probing (`crates/discopt-core/src/presolve/`) | `presolve-expert` |
| Primal heuristics, `feasible` with no good incumbent | `heuristics-expert` |
| AMP (`solver="amp"`) | `amp-expert` |
| NLP backends: cyipopt vs POUNCE, NLP failures | `ipopt-expert` |
| HiGHS / SCIP internals | `highs-expert`, `scip-expert` |
| Sensitivity, differentiable solves | `differentiability-expert` |
| `discopt.estimate`, `discopt.ml`, `discopt.mo`, `discopt.ro`, `discopt.llm` | `estimation-expert`, `ml-embedding-expert`, `multiobjective-expert`, `robust-opt-expert`, `llm-feature-expert` |
| Benchmarks and phase gates | `benchmarking-expert` |
| POUNCE's own internals (its crates, options, statuses) | `pounce-expert`, installed from pounce: `uvx knowhow add jkitchin/pounce --subagent pounce-expert` |

## Map of the repository

`CLAUDE.md`'s Architecture section is the authoritative map. These are the places a trace
usually goes:

- **Modeling** (`python/discopt/modeling/`): `core.py` holds `Model`, `Model.solve`,
  `SolveResult` and `Model.convexity()`.
- **Transformations** (`transformations.py`): the named registry over reformulations
  (`gdp.*`, `integer.*`, `binary.multilinear`, `mpec.*`). `check` verifies one without a
  solve.
- **Orchestration** (`solver.py`): `solve_model` and every route below.
- **Engines and wrappers** (`python/discopt/solvers/`):
  - `lp_milp_highs.py`: the HiGHS route for pure LP/MILP, with certificates verified by
    discopt. An opt-in and a fallback, not the default (`_lp_engine` in `solver.py`).
  - `lp_simplex.py`: the in-house Rust simplex. **This is the default per-node LP engine, not
    HiGHS.**
  - `nlp_pounce.py`, `nlp_ipopt.py`, `nlp_backend.py`: the NLP backends (POUNCE first, then
    cyipopt).
  - `qp_pounce.py`, `convex_ipm_pounce.py`, `lp_pounce.py`: matrix-form problems through
    POUNCE.
  - `_convex_kernel.py`: the convex LP-OA kernel.
  - `_root_presolve.py`: root FBBT.
- **Relaxation layer** (`python/discopt/_relax/`): numpy, despite its JAX past.
  - It holds the factorable engine (`uniform_relax`), the LP-form McCormick relaxation,
    cuts, convexity detection, `problem_classifier.py` (`classify_problem`) and
    `presolve_pipeline.py` (`run_root_presolve`).
  - `module_status.py` declares every module production-imported or incubating.
- **Dantzig-Wolfe** (`decomposition/dantzig_wolfe/`): branch-price-and-cut, opt-in with
  `decomposition="dantzig_wolfe"` and `dantzig_wolfe_options`.
  - Every bound is the Lagrangian bound of `bounds.py` at some prices, built from proven
    pricing bounds. The master LP value is never a bound.
  - `docs/design/dantzig-wolfe.md` has the module map and the rules a change must keep.
- **Algorithm families**, each with its own `solve_*` entry: `gdp/`, `gp/`, `decomposition/`,
  `mpec.py`, `mipcc.py`, `bilevel/`, `stochastic/`, `ro/`, `mo/`, `ml/`, `dae/`.
- **Evaluation**:
  - `_tape_nlp_evaluator.py` and `_nl_expr_compiler.py` evaluate through POUNCE's Rust AD tape;
    `_tape_holes.py` holds numpy-evaluated holes.
  - The legacy JAX evaluator is the fallback for an expression the tape declines.
  - Since #1873 JAX is optional, and the fallback is the one place a default solve can still
    import it.
- **Verification** (`validation/`):
  - `feasibility.py` (`verify_point`, `repair_point`) is the single incumbent-feasibility
    verifier (#908).
  - `examiner.py` (`examine`) does post-solve checks.
  - `nl_invariance.py` holds exact changes of representation (#1537).
- **Status and tuning**:
  - `status.py`: the status vocabulary and what each member may claim.
  - `solver_tuning.py`: `SolverTuning`, the typed per-solve replacement for `DISCOPT_*` env
    flags, published on a ContextVar.
  - `_work_budget.py`: deterministic work budgets.
- **Diagnosis**:
  - `debug/`: the debugger's Python side (`record`, `Trace`, `replay`, the prompt, the MCP
    sessions). The debugger of the Rust solver is `crates/discopt-solver/src/debug/`.
  - `infeasibility.py`: `compute_iis`.
  - `convexity_report.py`.
- **Interfaces**:
  - `interfaces/` reads QPLIB and CUTEst; `gams/` and `pyomo/` are the GAMS and Pyomo links;
    `export/` is the writers.
  - `cli.py` is the `discopt` CLI (`solve`, which runs through the warm `daemon.py`, plus
    `convert`, `gams-register`, `mcp` and `install-skills`). `profiles.py` holds named solve
    profiles. `mcp_server.py` is the MCP server (`docs/mcp.md`).
  - `dev/cli.py` is `discopt-dev`.
- **Rust solver** (`crates/discopt-solver/src/`): the default engine for most models, usable
  without Python.
  - `lib.rs`: `solve` chooses the method for a model. `model.rs`: the `Model` API and its
    options.
  - `linear.rs` (LP/MILP), `once.rs` (a continuous convex model by one local solve),
    `geometric.rs` (geometric programs), `logic.rs` (declared logic as rows),
    `pounce_local.rs` (POUNCE as the local solver). The searches themselves are in
    `discopt-core`'s `bnb/`.
  - `main.rs`, `cli.rs`: the `discopt-solver` command. The wheel does not contain the command;
    `cargo install --path crates/discopt-solver` builds it from a checkout.
  - `debug/`: the debugger; `diagnose.rs` has the findings.
- **Rust core** (`crates/discopt-core/src/`):
  - `expr.rs` and `nl_parser.rs`/`nl_writer.rs`: the expression IR and `.nl` I/O.
  - `presolve/`: FBBT, probing, elimination, coefficient tightening.
  - `bnb/`: the whole chain of a nonconvex solve (`spatial_solve.rs`), its relaxation
    (`spatial_build.rs`, `mccormick_patch.rs`), root tightening (`root_tighten.rs`), the tree
    (`spatial_tree.rs`), OBBT (`obbt_sweep.rs`), the convex search (`convex_solve.rs`), the MILP
    search (`milp_driver.rs`), and the tree of the Python search (`tree_manager.rs`).
  - `lp/simplex/`: the primal/dual simplex and the monolithic MILP engine.
  - `crates/discopt-python/` holds the PyO3 bindings; `crates/discopt-wasm/` is the browser
    build.
- **Elsewhere**:
  - Tests: `python/tests/`, typically named `test_<issue>_<what>.py`. The in-repo corpus is
    `python/tests/data/minlplib_nl/`.
  - Docs: `docs/` (a Jupyter Book), with design and measurement records in `docs/dev/`.

## The life of a solve

Re-derive the order when it matters; it moves. Grep the functions named here.

1. **`Model.solve`** (`modeling/core.py`):
   - Checks the kwargs against `solve_model_accepted_kwargs` (an unknown one raises
     `TypeError`), the budgets and the initial point.
   - `stream=True` diverts to streaming.
   - It first offers the model to the **Rust solver**. `_crate_class_of` (`solver.py`) names
     the classes to try: `lp`, `linear`, `convex`, `continuous`, `geometric`, `logic`,
     `spatial`; `_solve_by_crate` runs them. A result that answers the question goes on to the
     checks below. One that ended without an answer (`_crate_left_open`) lets the older routes
     continue.
   - `_crate_declines` keeps a call away from it: any option outside `_CRATE_HONOURS`
     (time limit, the two gap tolerances, `max_nodes`, start point, warm start, `debug`) at a
     non-default value, `deterministic=True`, a `SolverTuning`, or a `DISCOPT_*` variable that
     steers the route replaced. So an option can change the engine: always read
     `algorithm_route` before you compare two runs.
   - Then the **convex kernel** (`solvers/_convex_kernel.py:try_convex_solve`), when no
     `solver=` or callbacks are given; a certified result returns early.
   - It then calls `solve_model`.
   - Afterwards it withholds an unverified certificate (`_withhold_unverified_certificate`,
     which calls `validation.feasibility.verify_point`) and repairs the published incumbent
     (`_repair_published_incumbent`).
2. **`solve_model`** (`solver.py`) sees the models that the Rust solver declined or left open,
   and every call with `solver=` or another engine option. It tests, in roughly this order:
   1. **Early exits:** a constant objective, or `solver="pounce"` (`_solve_pounce_route`,
      before any presolve).
   2. **Named solvers:** `lp_spatial`, then `solver="scip"` and `solver="rust"`
      (`_solve_rust`, which pins the Rust solver). The convex-MINLP auto-route
      (`_convex_minlp_auto_route` → `mip-nlp`). The named arms `mip-nlp`, `surrogate`,
      `direct`, `amp`, `gp`, `sgo` and `gp-minlp`.
   3. **Structure detection:** automatic GP detection. `decomposition=` (Benders,
      Lagrangian, Dantzig-Wolfe). The GDP algorithms (`gdp_method="oa"` → `solve_mip_nlp`; loa/gloa/lbb/…
      → `solve_gdpopt_loa`).
   4. **Root presolve** (`run_root_presolve`) and classification (`classify_problem`,
      `_is_pure_continuous`).
   5. **Class routes:**
      - `nlp_bb=True` → `_solve_nlp_bb`.
      - `solver="gurobi"` arms.
      - LP → `_solve_lp`; MILP → the Rust MILP engine `_solve_milp_simplex`. HiGHS
        (`_solve_milp_highs`) runs when it is asked for, or as the fallback after a Rust
        `error` (`_lp_engine`).
      - Convex QP → `_solve_qp`.
      - Convex MIQP → `_solve_miqp_bb`.
   6. **Continuous NLP:**
      - A convex model goes to `_solve_continuous(certify_convex=True)`, which falls through
        to spatial B&B if it cannot certify.
      - Convexity unknown → `_solve_continuous` with the local certificate withheld; a
        `local_*` status, no global claim.
      - A convex MINLP with `nlp_bb` unset → `_solve_nlp_bb`.
   7. **Spatial B&B:**
      - Root FBBT (`tighten_root_bounds_with_fbbt`; an infeasible root returns
        `infeasible`).
      - Then the **native Rust spatial kernel** (`_try_native_spatial_kernel`, calling
        `_rust.solve_spatial_tree_py`), unless bypassed. `_native_kernel_bypass_reasons`
        says why; for example, `solution_pool` or `cut_callback` force the Python tree. (A
        default solve with a `cut_callback` goes to the Rust solver, and comes here only if
        that one gives no answer.)
      - Otherwise the **Python spatial tree** over `PyTreeManager`.
3. **Rust reached from Python:**
   - The Rust solver: `solve_model_py`, `solve_lp_model_py`, `solve_if_convex_py`,
     `solve_convex_once_py`, `solve_geometric_py`.
   - `model_to_repr`: the model IR.
   - `model_repr.presolve` / `.fbbt`.
   - `PyTreeManager`.
   - `solve_spatial_tree_py`.
   - `solve_lp_warm_csc_py` / `solve_lp_batch_py` (in `lp_simplex.py`).
   - `solve_milp_csc_py`.
   - `gomory_cuts_py` / `mir_cuts_py`.

   After any change under `crates/`, rebuild with `maturin develop --release` **from the
   repository root**. Running it in `crates/discopt-python/` leaves `_rust.abi3.so` stale.

## Tracing a result to its code

- **`algorithm_route` names the machinery.**
  - `_declare_route` sets it, and `_stamp_layer_timing` fills it only if nothing else did.
  - Its prefix points at the arm. The Rust solver: `rust-lp:`, `rust-linear:`,
    `rust-convex:`, `rust-logic:`, `rust-geometric:`, `rust-spatial:` (`_CRATE_CLASSES`), and
    `rust:` for `solver="rust"`. Decided before any search: `presolve:`, `none:`. The older
    routes: `native-spatial:`, `spatial-bb:`, `nlp-bb:`, `convex-nlp:`,
    `local-nlp:`, `convex-qp:`, `miqp-bb:`, `native-lp:`, `native-milp:`,
    `amp:`, `gdpopt-loa:`, `benders:`, `lagrangian:`, `dantzig_wolfe:`, `scip:`, `gp-minlp:`, the HiGHS and
    POUNCE routes, and the convex kernel's `_ROUTE`.
  - Grep the prefix to land on the arm.
- **`gap_certified`** on the spatial path starts `True`. It is cleared at every taint site
  (sentinel bounds, an unresolved bound, a `feasible` exit, the exit gate) and re-earned only
  by `_recertify_gap_closed`. `SolveResult` also downgrades it when the bound is not finite.
- **`status`** is governed by `status.py`. `optimal` with `gap_certified=True` is the only
  global claim. `local_optimal` / `local_infeasible` exist so that a local answer is never
  read as a certificate, and a consumer that does not know a status fails closed.
- **Incumbents are verified independently** before they are reported:
  - `validation.feasibility.verify_point` (one row per *flat element*, not per
    `Constraint` object: #908);
  - the native kernel's `_native_kernel_verify_point`;
  - the spatial exit gate (`_passes_exit_gate`);
  - and, on the HiGHS route, `certify_lp_dual`, `farkas_verified` and `_certified_milp`.

  An answer that skipped verification is a bug in the route, not a property of the model.

## Debugging a solve

1. **Read the result:** `result.algorithm_route`, `status`, `gap_certified`, `bound`,
   `node_count`, and `result.explain()`.
2. **Slow or stuck: open it up with the debugger** (`docs/debugger.md`; `/debug` in Claude
   Code). It shows the solve that runs without it: same nodes, same bound.
   ```python
   from discopt import debug

   m.solve(solver="rust", time_limit=20, debug=debug.record("run.jsonl", page="run.html"))
   trace = debug.Trace("run.jsonl")
   for finding in trace.diagnose():  # what holds the solve back, with the numbers
       print(finding["code"], "-", finding["message"], finding["next"])
   print("\n".join(trace.run("viz terms").output))  # any command that looks
   ```
   - At a prompt: `m.solve(debug=True)`, `debug="on-error"`, or
     `python -m discopt.debug model.nl`. With the Rust command:
     `discopt-solver model.nl --debug`, and `--trace FILE`, `--view FILE`, `--replay FILE`.
   - An agent uses the tools of `discopt mcp`: `debug_session_guide`, `debug_start`,
     `debug_command`, `debug_viz` (`docs/mcp.md`).
   - `inject` and `hint` steer the search. They cannot make a wrong answer look proved, but the
     run can end without a proof. They are off over JSON and MCP unless a person starts it with
     `--allow-steer`, and the result records them in `solver_stats["debug/steered"]`.
   - The searches in Python have a smaller engine (`step`, `break`, `print`, `watch`), and
     write no trace.
3. **Infeasibility:** `compute_iis` (`infeasibility.py`). Remember that `local_infeasible`
   proves nothing.
4. **Convexity:** `m.convexity()`.
5. **Check the reported point:** `validation.examiner.examine(result, model)`, or
   `verify_point` directly.
6. **Isolate a route:**
   - `solver="rust"` pins the Rust solver, `solver="bb"` keeps to the older routes, and
     `DISCOPT_<CLASS>_CRATE=0` (`_crate_classes_on`) takes one class away from it. Within the
     older routes: `nlp_bb=`, `skip_convex_check=True` (one local solve, no bound), `solver=...`.
   - Use the route's `DISCOPT_*` opt-out, or a `SolverTuning` field; the flag lists are in
     `docs/dev/flag-retirement-audit.md`.
   - One run that flips the outcome locates the mechanism.
7. **Hand off a POUNCE subsolve:** when a POUNCE subsolve misbehaves, reproduce it in pounce
   alone and hand it to `pounce-expert`.

## Changing discopt (CLAUDE.md, digested)

- **Correctness before performance.** A false optimal, infeasible or bound is a regression
  whatever it speeds up. `incorrect_count` must be 0. Never weaken a validation, fallback or
  guard to pass a gate.
- **Fix the class, not the instance.** Never special-case on a problem's name or shape.
  Prefer a loud refusal to a silent approximation, and never swallow an exception.
- **Evidence first.** Run the entry experiment on real corpus instances before building, and
  record a falsification in the plan doc. Canonical plans:
  - `docs/dev/certification-gap-plan.md`;
  - `docs/dev/correctness-issues.md`;
  - `docs/dev/performance-plan.md`, whose negative results are binding;
  - `docs/design/relaxation-catalog.md`.
- **Two verification regimes:**
  - *Bound-neutral* changes keep `node_count` and the certified objective exactly unchanged.
  - *Bound-changing* changes ship behind a default-OFF flag until a corpus panel is
    cert-clean and not harmful. A neutral flag graduates too when it is a faithful port of a
    default component of the reference solver, or a prerequisite of planned work.
  - Every default-OFF gate over solver math is graduated, retired, or a documented opt-out
    (`docs/dev/flag-retirement-audit.md`).
- **Measurement discipline:**
  - Prove the probe fired (an executed-assertion count).
  - Never use a bare `except` in an instrument.
  - Check which code you loaded.
  - Interleave A/B timings, with a load check and a spread.
  - Retract a claim the data contradicts.
- **Tests:**
  - Markers: `smoke`, `slow`, `correctness`, `requires_jax`, `requires_pounce`,
    `claim_boundary`, ….
  - The fast lane fails any test over 15 s unless it is in `time_budget_allowlist.json`. A
    new slow test is sped up or marked `slow`.
  - A test that needs JAX uses `pytest.importorskip("jax")` or `@pytest.mark.requires_jax`.
- **Every PR:**
  - `pytest -m smoke`, the adversarial suite, and `cargo test -p discopt-core` when Rust
    changed. `crates/discopt-solver` is not a default workspace member: name it,
    `cargo test -p discopt-solver`;
  - a regression test that fails before the change and passes after;
  - an issue ID in the title;
  - and never a closing keyword next to a negation.
- **Skills and agents** live in `python/discopt/skills/`, not `.claude/`. The root
  `commands/`, `agents/` and `skills/` are symlinks there, for knowhow.
