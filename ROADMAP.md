# Development Roadmap

discopt followed a 4-phase development plan. Phases 1-4 are complete. Phases 5-8 track ongoing and future extensions; many items in 5-8 are already shipped (see status columns).

> **These tables record each task as it was completed, not the architecture as it
> stands.** Several were later superseded, and the rows are deliberately left
> as-written rather than back-edited. Where they disagree with the tree, the tree
> wins. The ones that mislead most often, as of v0.19.0:
>
> - **JAX is optional, and it is not the default evaluator.** Since #1873 it is
>   the `discopt[jax]` extra; `jax`/`jaxlib` are not in `[project] dependencies`.
>   T8's "JIT-compiled grad/Hessian/Jacobian via JAX" is now the POUNCE Rust AD
>   tape (`_tape_nlp_evaluator.py`); `DISCOPT_NLP_EVAL=jax` is the opt-out. T4's
>   DAG compiler and T19's batch relaxation evaluator are numpy. The `_relax`
>   directory was named `_jax` before the removal, so its name is not a guide.
>   An ordinary nonlinear solve imports zero `jax` modules, *unless* the model
>   holds an expression with no POUNCE tape opcode. `build_evaluator` then falls
>   back to the legacy JAX evaluator, and that fallback is on the default path.
>   Measured on a `dm.external` block nested inside another one's argument:
>   `sys.modules` goes from 0 to 222 `jax` entries. (The v0.9.0 example,
>   `dm.norm(X, 2)` of a matrix, no longer loads JAX: since #1903 the spectral
>   norm and `dm.external` are numpy-evaluated holes in the tape.) Without the
>   extra, a JAX-only path raises `MissingJaxError`.
> - **The McCormick-NLP relaxation route was retired in #1873** — T6's relaxation
>   compiler, the JAX `mccormick`/`envelopes`/`alphabb` primitives, and the
>   piecewise/learned (ICNN)/Taylor envelope modes behind `partitions=`. T5's
>   function count and Phase 3's rows describe that route. Relaxations are now
>   the numpy factorable engine and the LP-form McCormick relaxation
>   (`mccormick_lp`); piecewise relaxation survives as the relaxation inside AMP,
>   and `partitions=` is refused with an error pointing at the measurement
>   (`docs/dev/nlp-mccormick-route-retirement.md`).
> - **The pure-JAX IPM (T17) has been retired**, so T9a's "replaced by T17" no
>   longer describes anything live. `nlp_solver="ipm"` survives only as a
>   back-compat alias. The NLP backends are `pounce` and `cyipopt`.
> - **HiGHS is not the per-node LP engine** (T7), and since v0.18.0 it is not
>   the default anywhere else either. The MINLP per-node default is the in-house
>   Rust primal/dual simplex, and `DISCOPT_LP_ENGINE=auto` (the default) also
>   sends pure LP, pure MILP and IIS to the Rust engine (#2868), re-solving on
>   HiGHS only when the Rust route returns `error` and `highspy` imports.
>   `DISCOPT_LP_ENGINE=highs` is the opt-in. `highspy` stays a core dependency
>   for that fallback, the opt-ins and the convex route's SOC outer block. The
>   convex-MINLP OA master is the in-house lazy master (#2237).
>   Phase 8's "eliminate HiGHS" goal is superseded; see its header.
> - **Most models are now solved by the Rust crate `discopt-solver`** (T11-T14),
>   since v0.19.0 (#2610, #2914). `Model.solve()` sends it LPs, MILPs, convex and
>   nonconvex nonlinear models, and models with declared logic or complementarity.
>   The Python branch-and-bound loop of T14 takes the models the crate refuses and
>   the options only it has. `solver="rust"` asks for the crate, and
>   `SolveResult.algorithm_route` says which one ran.

## Phase 1: Working Solver (complete)

| Task                     | Status      | Description                                        |
|--------------------------|-------------|----------------------------------------------------|
| T0 Architectural spike   | Done        | Rust-JAX GPU batch latency validation              |
| T1 Cargo workspace       | Done        | discopt-core + discopt-python, maturin builds      |
| T2 Expression IR         | Done        | Rust expression graph + PyO3 bindings              |
| T3 .nl parser            | Done        | AMPL .nl file parser in Rust                       |
| T4 JAX DAG compiler      | Done        | Expression-to-JAX compilation                      |
| T5 McCormick relaxations | Superseded  | 19 JAX relaxation functions; retired in #1873 for the numpy factorable engine |
| T6 Relaxation compiler   | Retired     | jit+vmap relaxation compilation; McCormick-NLP route retired in #1873 |
| T7 HiGHS LP wrapper      | Done        | LP solver with warm-start support                  |
| T8 NLP evaluator         | Done        | JIT-compiled grad/Hessian/Jacobian via JAX         |
| T9 cyipopt NLP wrapper   | Done        | Ipopt interface for continuous relaxations         |
| T10 CI/CD                | Done        | GitHub Actions, ruff, mypy, cargo                  |
| T11 B&B tree             | Done        | Rust node pool, branching, pruning                 |
| T12 Batch dispatch       | Done        | Zero-copy Rust-Python array transfer               |
| T13 FBBT/presolve        | Done        | Interval arithmetic, probing, Big-M simplification |
| T14 Solver orchestrator  | Done        | End-to-end Model.solve() via B&B                   |
| T15 MINLPLib validation  | Done        | 34 solvable instances, zero incorrect              |
| T16 Phase 1 gate         | Done        | All criteria pass                                  |
| T9a Rust Ipopt (ripopt)  | Superseded  | Old ripopt crate replaced by T17 pure-JAX IPM and POUNCE |
|                          |             |                                                    |

## Phase 2: GPU + Differentiability (complete)

| Task                                 | Status | Description                                                |
|--------------------------------------|--------|------------------------------------------------------------|
| T19 Batch relaxation evaluator       | Done   | jax.vmap-based batch McCormick evaluation                  |
| T21 OBBT bound tightening            | Done   | LP-based bound tightening with HiGHS warm-start            |
| T22 Differentiable solving (Level 1) | Done   | custom_jvp + envelope theorem for parameter sensitivity    |
| T20 Multi-start heuristics           | Done   | Multi-start NLP solving + feasibility pump                 |
| T23 Differentiable solving (Level 3) | Done   | Implicit differentiation at active set via KKT             |
| T25 Benchmark runner                 | Done   | Performance metrics, batch scaling, JSON export            |
| T17 GPU-batched IPM                  | Retired | Pure-JAX IPM solver with augmented KKT, vmap batch solving; replaced by POUNCE |
| T24 GPU IPM in solver loop           | Retired | Batch IPM in B&B loop; node waves now run on POUNCE (`solve_qp_batch`) |

## Phase 3: Competitive Performance (complete)

| Task                    | Status | Description                                             |
|-------------------------|--------|---------------------------------------------------------|
| Piecewise McCormick     | Superseded | k-partition splitting; the `partitions=` route was retired in #1873. Piecewise relaxation lives on as the adaptive refinement inside AMP |
| alphaBB underestimators | Superseded | The sampled-Hessian αBB was unsound (C-17) and retired; αBB is now an interval-Hessian underestimator checked by `test_alphabb_bound_soundness.py` |
| Cutting planes (RLT/OA) | Done   | Bilinear RLT cuts, gradient OA, separation oracles (numpy separator) |
| Solver integration      | Done   | `cutting_planes` parameter; `partitions` is refused (#1873) |
|                         |        |                                                         |

## Phase 4: Polish + Release (complete)

| Task                              | Status      | Description                                               |
|-----------------------------------|-------------|-----------------------------------------------------------|
| POUNCE integration                | Done        | Pure-Rust Ipopt port via Python bindings (`nlp_solver="pounce"`); default single-solve backend, replaced the old ripopt crate |
| CUTEst interface                  | Done        | PyCUTEst evaluator for NLP benchmarking                   |
| Documentation + example notebooks | Done        | 70 notebooks, Jupyter Book site builds with zero warnings |
| Release engineering               | Done        | Published on PyPI, maturin build, CI auto-publish on tags |
| Tiered Python test suite          | Done        | Fast PR-tier + full + integration markers (#69)           |
| Examiner / KKT validator          | Done        | `Model.solve(validate=True)`, dual recovery (#55, #83)    |
| Optimization course + tutor CLI   | Done        | 30-lesson curriculum + `discopt tutor` (#85); now the discopt-course plugin (#430) |

## Phase 5: Problem Class Coverage

New problem types to make discopt competitive across the full optimization landscape.

| Task                              | Status  | Description                                                                  |
|-----------------------------------|---------|------------------------------------------------------------------------------|
| SOCP support                      | Planned | Second-order cone constraints, conic solver integration (SCS/Clarabel)       |
| Semidefinite programming (SDP)    | Planned | Matrix variables, PSD cone constraint, MOSEK/SCS backend                     |
| Conic programming (general)       | Planned | Exponential cone, power cone for entropy/GP formulations                     |
| Stochastic programming            | Done    | `discopt.stochastic`: extensive form, L-shaped, progressive hedging, multistage, SAA, risk measures (CVaR), and distributionally-robust variants |
| Robust optimization               | Done    | Box/ellipsoidal/polyhedral uncertainty sets, adjustable robust counterparts  |
| Multi-objective optimization      | Done    | Weighted sum, AUGMECON2 ε-constraint, weighted Tchebycheff, NBI, NNC via `discopt.mo`; hypervolume / IGD / spread / ε indicators. Evolutionary/Bayesian/interactive methods remain future work. |
| Bilevel optimization              | Done    | `discopt.bilevel`: KKT and strong-duality reformulations of the follower, including certified/convex-NLP followers |
| Complementarity problems (MPEC)   | Done    | `Model.complementarity(x, y)` (elementwise over vectors/arrays) via GDP disjunction (default), Scholtes regularization, or SOS1, plus the box-bounded **MCP** form `Model.mcp(F, z, lb=..., ub=...)`. v0.9.0 made the relation first-class: durable source provenance on the model (`_lowered_complementarities` is model state, not a solve-local detail), names unique on the model, and `mpec.solve_mpec` returns **one** type whichever method is chosen. Source complementarity residuals are reported, and an iteration-limited iterate is no longer promoted to `"local_optimal"` |
| Derivative-free optimization      | Done    | `solver="direct"` (DIRECT sampling search over black-box `dm.custom` bodies) and `solver="surrogate"` (model-based search for expensive black boxes); both explicitly **non-certifying**, and a governed DIRECT variant runs as a root primal heuristic (v0.8.0) |
| Geometric programming             | Done    | `discopt.gp`: posynomial detection with an exact log-space convex reformulation (auto-routed), plus GP-structured MINLPs via integer B&B over exact convex log-space node relaxations (`solver="gp-minlp"`) |

## Phase 6: Solver and Algorithm Improvements

| Task                              | Status  | Description                                                                  |
|-----------------------------------|---------|------------------------------------------------------------------------------|
| QP-specific solver                | Done    | HiGHS QP wrapper + POUNCE QP IPM; convex QP fast path (the JAX IPM QP path was retired) |
| Benders decomposition             | Done    | Classical (linear recourse, complete-dual cuts) **and Generalized** (convex-NLP recourse, Lagrangian-dual cuts) Benders via `solve(decomposition="benders")`; nonlinear models auto-dispatch to GBD. Cuts stay sound under inexact interior-point subproblem solves; nonconvex GBD withholds the bound. GBD certifies recourse infeasibility with a feasibility-phase NLP before excluding any first-stage point (never mistakes a transient solver failure for infeasibility). **Multicut** (per-block η + cuts, parallel per-block recourse via `BendersConfig.backend`) and opt-in **in-out stabilization** + cut management |
| Lagrangian relaxation             | Done    | Coupling-constraint dual via `solve(decomposition="lagrangian")`; **subgradient**, a real **level-bundle** method (`method="bundle"`, QP level projection + reliable dual stopping test) and the plain **Kelley** cutting plane (`method="kelley"`), primal recovery. The relaxed subproblem is **block-separable** and runs per block through the parallel comm layer (`backend="threads"`); equality couplings dualize with a single free multiplier |
| Lagrangian B&B node-bound hook    | Done    | `solve(lagrangian_bound=True)` combines per-node Lagrangian dual bounds with the MILP B&B node LP bound |
| Dantzig-Wolfe / branch-and-price  | Done    | Branch-price-and-cut via `solve(decomposition="dantzig_wolfe")`: structure detection, stabilized column generation with safe Lagrangian bounds, knapsack / MILP / global-MINLP / route pricing and custom oracles, compatible branching, cuts and primal heuristics (`docs/design/dantzig-wolfe.md`, #2793). Opt-in: automatic selection is behind `DISCOPT_DW_AUTO`, default off. |
| Decomposition Advisor             | In progress | Automatic decomposition-as-a-transformation pass: `model.analyze_decomposition()` analyzes structure, discovers exploitable blocks, scores/ranks candidates, explains the recommendation, and reformulates via `decompose()`. **Shipped:** graph infrastructure (`decomposition/graph/`, Rust kernels in `crates/discopt-core/src/decomp/`), block detection + candidate generators (`advisor/`, incl. an **Outer-Approximation** candidate that outranks GBD on convex MINLP), method-aware scoring, explained recommendation + counterfactuals, reformulation IR (`ir/`, `DecomposedModel.solve()` wrapping the Benders/GBD/OA/Lagrangian drivers) whose `SoundnessCertificate` now runs the convexity classifier, parallel execution actually consumed by the drivers (`parallel/`), the learning loop wired end-to-end (`learning/`: `solve(decomposition="auto", record_decomposition=True)` records telemetry; a store auto-wires the instance-based policy), `.dec` (GCG) import/export, and `solve(decomposition="auto")`. **Remaining:** KaHyPar hypergraph border detection (optional dep), Geoffrion feasibility cuts for non-binary GBD masters, weight calibration from telemetry, wiring the Rust CC/SCC bindings from Python, and the additional methods (Dantzig–Wolfe / ADMM / Schur / PH). Design spec: `docs/design/decomposition-advisor.md`; walkthrough: `docs/notebooks/decomposition_advisor.ipynb`; remediation plan: `docs/dev/decomposition-remediation-plan.md` |
| Global optimization beyond B&B    | Done    | AMP (Adaptive Multivariate Partitioning) global MINLP solver (#23, #86)      |
| Convex NLP fast path              | Done    | SUSPECT-style convexity detector + convex-NLP fast path (#46). The convex **kernel** graduated to default-ON in v0.9.0 (#1346) after its §5 panel; `DISCOPT_CONVEX_KERNEL=0` remains the opt-out |
| Structural presolve pipeline      | Done    | 22 structural passes wired into the root presolve pipeline (#53)             |
| Convexification roadmap M1-M11    | Done    | M2/M3 arithmetics, M4/M5/M9/M10 root passes, M6 eigenvalue bound (#51)       |
| Deadline-aware JAX IPM            | Retired | Wall-clock `time_limit` inside JAX `while_loop`s (#80); retired with the JAX IPM |

## Phase 7: Modeling API and Infrastructure

| Task                              | Status  | Description                                                                  |
|-----------------------------------|---------|------------------------------------------------------------------------------|
| Set and index abstractions        | Done    | Named sets, indexed variables/constraints, set algebra for sparse models     |
| Piecewise-linear functions        | Done    | SOS2 constraints in modeling API                                             |
| Native indicator constraints      | Done    | `_IndicatorConstraint` class in modeling API                                 |
| Warm-starting API                 | Done    | `m.solve(initial_solution=...)` with validation; v0.9.0 added the **primal-dual** warm start and `SolveResult.kkt` (#1247), and `from_nl` now keeps a `.nl` file's initial point so a round-trip preserves it (#1222) |
| Export formats (MPS/LP)           | Done    | `to_mps()`, `to_lp()` in `discopt.export`, GAMS writer                      |
| Callback and cut generation API   | Done    | Lazy constraint, incumbent, and node callbacks in B&B                        |
| Infeasibility analysis (IIS)      | Done    | `compute_iis()` via deletion filtering in `discopt.infeasibility`            |
| Pyomo import                      | Done    | `from_pyomo()` converter for Var, Constraint, Objective, GDP constructs      |
| GAMS import                       | Done    | `from_gams()` reader for .gms scalar models                                 |
| GAMS solver link                  | Done    | `discopt.gams`: run discopt *as* a GAMS solver via the GMO/GEV control-file link |
| Named composite functions         | Done    | `dm.register_function` — a user-named composite the relaxer treats as **one atom** rather than re-deriving envelopes term by term (v0.9.0) |
| Batched independent solves        | Done    | `dm.solve_batch` — many small independent global solves, optionally in parallel (v0.9.0) |
| Optimization-as-a-block           | Done    | `dm.argmin` (inner NLP as a block of an outer model) and `dm.argmin_kkt` (the lowered arm of the same trade) (#1216) |
| NumPy-shaped modeling surface     | Done    | Vector `min`/`max` (#1238) and the #1233/#1234/#1235 gap-closing batch, so array expressions behave the way the NumPy they resemble does (v0.9.0) |
| FAIR provenance                   | Done    | A `.dopt` document records its schema id and provenance, and result files carry a validation report (#1266) |
| Generalized disjunctive programming | Done  | Indicators, nested blocks, OR semantics and disjunctive state; new lowerings and reformulations; native GDPopt-style `loa`, `gloa`, `lbb`, `ric`, `enumerate` and `ldsda`; `discopt.pyomo.gdp.from_pyomo_gdp` converts a Pyomo GDP model (v0.10.0) |
| Model serialization               | Done    | `Model` pickles; schema version policy with `discopt upgrade-model`; schemas 1.5–1.7 cover logical, GDP and indexed state; the reader is fuzz-hardened (v0.10.0) |
| Transformation registry           | Done    | `discopt.transformations` (`apply_to`, `create_using`, `check`) and `Model.clone()`, so a reformulation is verified without a whole-solve A/B (#1486) |
| Declared piecewise-linear functions | Done  | `Model.piecewise` / `dm.piecewise` and `dm.nonlinear_to_pwl` (v0.10.0) |
| External functions                | Done    | `dm.external` with caller-supplied derivatives, evaluated in numpy on the default path (#1478, #1903) |
| Solver selection                  | Done    | `solver="scip"` (whole model to SCIP), `solver="pounce"` (one POUNCE IPM solve), `milp_backend="highs"\|"native"` (v0.10.0) |
| Model introspection               | Done    | `Model.convexity()` → `ConvexityReport`, `Model.to_latex()`, `SolveResult.termination` and `.solve_report` (v0.10.0) |
| Optional JAX                      | Done    | JAX moved to the `discopt[jax]` extra; CI runs the smoke lane with JAX uninstalled (#1873) |

## Phase 8: POUNCE-Only Solver Stack

The original goal was to eliminate HiGHS as a runtime dependency so discopt ships as a
complete pip-installable solver on a single in-house engine (POUNCE), with end-to-end
differentiability and a batch-first (CPU multicore; GPU opportunistic) architecture.
**Superseded in part (v0.10.0):** `highspy` is a core dependency again, because pure
LP/MILP models are routed to HiGHS with discopt-verified certificates (#1229, #1538) and
the convex-MINLP route uses a HiGHS master. The in-house engine remains the MINLP node
engine and the `milp_backend="native"` opt-out. The rows below record the work as done. Detailed plan, phase exit
gates, and risk register: [docs/design/pounce-only-roadmap.md](docs/design/pounce-only-roadmap.md).

| Task                                   | Status      | Description                                                              |
|----------------------------------------|-------------|--------------------------------------------------------------------------|
| P0 POUNCE universal continuous engine  | Done        | Pure-LP path, Farkas-certificate infeasibility, bound trust-gate, HiGHS demoted to CI oracle. Batch NLP and QP node waves live on `pounce-solver` ≥0.5.0 (MIQP node QP waves via `solve_qp_batch`, ~8× geomean) |
| P1 Self-hosted integer B&B             | Done        | MILP/MIQP via Rust B&B + POUNCE relaxations; incumbent purification; root reduced-cost fixing; HiGHS-free in POUNCE-only mode |
| P2 Crossover + root cuts               | Done        | Pure-Rust IPM-to-basis crossover + basis recovery; GMI/MIR cuts wired and correct. Open: c-MIR aggregation + upper-bound complementation; cross-round re-separation |
| P3 Cut and heuristic suite             | Mostly done | Cover/lifted-cover/clique cuts, diving/RINS/local-branching/feasibility-pump, conflict analysis all shipped. Open: flow-cover and implied-bound cuts |
| P4 Retire remaining HiGHS consumers    | Done        | OA/GDP masters, OBBT, McCormick-LP, partition-selection, DOE (now the discopt-doe plugin), RO → selector/POUNCE; `[pounce]`-only install fully functional. End state: HiGHS-optional at runtime (kept as default-when-installed + CI oracle) |
| P5 Parity push + differentiable MILP   | Mostly done | Differentiable MILP/MIQP shipped (KKT implicit diff through fixed-integer relaxation); warm-started Rust simplex closed the MILP gap to ~1–4× HiGHS on knapsack-class. Open: benchmark-gated parity at MIPLIB/MINLPLib scale |

Detailed status, increment-level history, and the remaining open items for each
task live in [docs/design/pounce-only-roadmap.md](docs/design/pounce-only-roadmap.md).

## Where the work is now (post-v0.10.0)

Phases 1–4 are closed. Of 5–8, most rows are `Done`; what remains, and is the
place to start, is:

- **Phase 8 P5 — benchmark-gated parity at MIPLIB/MINLPLib scale.** The largest
  open item, and the one the release comparison keeps pointing at. Everything else
  in P0–P4 is shipped or nearly so.
- **Phase 8 P2/P3 cut gaps** — c-MIR aggregation with upper-bound complementation,
  cross-round re-separation, flow-cover and implied-bound cuts.
- **Phase 6 Decomposition Advisor** — the one `In progress` row. Remaining:
  KaHyPar hypergraph border detection, Geoffrion feasibility cuts for non-binary
  GBD masters, weight calibration from telemetry, wiring the Rust CC/SCC bindings
  from Python, and the additional methods. Dantzig–Wolfe / branch-and-price has
  shipped as an opt-in route — see its row.
- **Phase 5 conic coverage** — SOCP, SDP and the general conic families are the
  only rows still `Planned`. Nothing else in Phase 5 is open. (v0.10.0 recognizes
  squared-form second-order cones as convex, #1936, but there is no conic solver.)

Two standing disciplines are not roadmap rows but gate work in these areas:
`docs/dev/flag-retirement-audit.md` (every default-OFF gate over solver math is
Graduated, Retired, or a documented opt-out — CLAUDE.md §5) and
`docs/dev/correctness-issues.md` (the prioritized correctness backlog, which
outranks performance work touching the same layer).
