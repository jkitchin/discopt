# Comparison of Optimization Frameworks

This document compares discopt to established optimization frameworks across several dimensions: modeling API, solver architecture, differentiability, extensibility, and target use cases. The goal is to help users understand when discopt is the right tool and when an alternative is better suited.

## Overview

| Framework | Language | Type | Scope | License |
|-----------|----------|------|-------|---------|
| **discopt** | Python/Rust | Solver + modeling API | MINLP (global) | Open source |
| **Pyomo** | Python | Modeling language | LP–MINLP (via solvers) | BSD |
| **JuMP** | Julia | Modeling language | LP–MINLP (via solvers) | MPL-2.0 |
| **BARON** | GAMS/AMPL | Solver | MINLP (global) | Commercial |
| **SCIP** | C/Python | Solver + modeling API | MILP/MINLP | Apache 2.0 |
| **CVXPY** | Python | Modeling language | Convex (DCP) | Apache 2.0 |
| **Bonmin/Couenne** | C++/AMPL | Solvers | MINLP | EPL |
| **Gurobi** | C/Python/Julia | Solver | LP/QP/MILP/MIQP | Commercial |

## Modeling API Comparison

### discopt

```python
import discopt.modeling as dm

m = dm.Model("blending")
x = m.continuous("flow", shape=(3,), lb=0, ub=100)
y = m.binary("active", shape=(2,))

m.minimize(cost @ x + fixed_cost @ y)
m.subject_to(A @ x <= b, name="mass_balance")
m.subject_to(x[0] * x[1] <= 50 * y[0], name="bilinear")
result = m.solve()
print(result.value(x))
```

discopt uses a lightweight algebraic API where operator overloading builds a lazy expression DAG. Variables are created with `m.continuous()`, `m.binary()`, or `m.integer()`, and constraints are formed by comparing expressions with `<=`, `>=`, or `==`. Mathematical functions live in the `dm` namespace (`dm.exp`, `dm.log`, `dm.sin`, etc.). The DAG is compiled to a Rust IR (for structure detection and B&B tree management) and to a POUNCE AD tape in Rust (for derivatives). JAX is an optional extra (`discopt[jax]`), used only by the differentiable-layer and custom-function features and by a legacy evaluator fallback for the rare expression the tape cannot represent.

Indexed summation uses a functional pattern:

```python
dm.sum(lambda i: cost[i] * x[i], over=range(n))
```

The API also supports GDP (generalized disjunctive programming) constraints:

```python
m.if_then(y[0], [x[0] >= 10, x[1] <= 50])
m.either_or([[x[0] >= 5], [x[1] >= 5]])
```

`either_or` is *select-one*: exactly one disjunct is selected and enforced, and the
feasible set projects onto the union of the disjuncts — an unselected disjunct's
constraints may still happen to hold. See
[disjunction semantics](disjunction_semantics.md).

### Pyomo

```python
from pyomo.environ import *

m = ConcreteModel()
m.x = Var(range(3), within=NonNegativeReals, bounds=(0, 100))
m.y = Var(range(2), within=Binary)
m.obj = Objective(expr=sum(cost[i]*m.x[i] for i in range(3))
                       + sum(fixed_cost[j]*m.y[j] for j in range(2)),
                  sense=minimize)
m.capacity = Constraint(expr=sum(A[0,i]*m.x[i] for i in range(3)) <= b[0])
solver = SolverFactory('baron')
result = solver.solve(m)
```

Pyomo provides a full algebraic modeling language in Python with `ConcreteModel`/`AbstractModel`, `Set`, `Param`, `Block`, and `RangeSet` abstractions. It is the most feature-rich Python modeling framework, supporting stochastic programming (PySP), GDP (Pyomo.GDP), DAE systems, and multi-objective optimization. The cost is verbosity and a steeper learning curve.

### JuMP (Julia)

```julia
using JuMP, BARON

m = Model(BARON.Optimizer)
@variable(m, 0 <= x[1:3] <= 100)
@variable(m, y[1:2], Bin)
@objective(m, Min, cost' * x + fixed_cost' * y)
@constraint(m, A * x .<= b)
@NLconstraint(m, x[1] * x[2] <= 50 * y[1])
optimize!(m)
value.(x)
```

JuMP uses Julia macros (`@variable`, `@constraint`, `@objective`) to provide a concise algebraic syntax that reads close to mathematical notation. It interfaces with 80+ solvers through MathOptInterface. JuMP does not include a solver itself; it is purely a modeling layer.

### CVXPY

```python
import cvxpy as cp

x = cp.Variable(3, nonneg=True)
y = cp.Variable(2, boolean=True)
prob = cp.Problem(cp.Minimize(cost @ x + fixed_cost @ y),
                  [A @ x <= b])
prob.solve(solver=cp.GUROBI)
```

CVXPY enforces disciplined convex programming (DCP) rules at model construction time. If an expression violates convexity rules, it raises an error before solving. This gives strong mathematical guarantees but excludes nonconvex problems entirely.

### API Summary

| Feature | discopt | Pyomo | JuMP | CVXPY |
|---------|---------|-------|------|-------|
| Syntax style | Operator overloading | Algebraic components | Julia macros | Operator overloading |
| Verbosity | Low | High | Low | Low |
| Nonlinear support | Full | Full | Full | Convex only (DCP) |
| Array/matrix variables | Native (numpy shapes) | Via indexed sets | Native (Julia arrays) | Native |
| GDP / logical constraints | Built-in | Pyomo.GDP extension | DisjunctiveProgramming.jl | No |
| Parameter sensitivity | Built-in (differentiable) | Limited | No | cvxpylayers (convex) |
| Learning curve | Low | Moderate–High | Low (Julia required) | Low |

## Solver Architecture

This is the fundamental difference. discopt is a **solver** with an integrated modeling API. Pyomo, JuMP, and CVXPY are **modeling languages** that dispatch to external solvers.

### discopt: Integrated Solver Stack

```
Python modeling API  /  discopt-solver command (.nl, .lp, .mps)
    │
    ├──→ Rust solver (asked first, for LP to nonconvex MINLP)
    │        ├──→ presolve, FBBT / OBBT (bound tightening)
    │        ├──→ convexity proof, McCormick relaxations, cuts
    │        ├──→ in-house simplex (LPs) and MILP engine
    │        ├──→ branch and bound, primal heuristics
    │        └──→ POUNCE (local NLP solves, AD tape)
    │
    └──→ engines behind it, for options and models it does not take
             ├──→ numpy relaxation layer (McCormick / alphaBB / RLT)
             ├──→ spatial B&B in Python
             ├──→ MIP-NLP decomposition, AMP, NLP-BB
             └──→ HiGHS (LP/MILP fallback)
```

The solver owns the entire pipeline: the expression DAG, derivative computation, convex relaxations, bound tightening, branching, cutting planes, and primal heuristics. This tight integration enables features that are impossible when modeling and solving are separated (differentiable solving, solver-aware relaxations and cuts).

### Pyomo / JuMP: Modeling Layer + External Solver

```
Modeling API
    │
    └──→ Solver interface (MathOptInterface / SolverFactory)
             │
             ├──→ BARON, SCIP, Gurobi, CPLEX, Ipopt, ...
             └──→ (solver handles everything internally)
```

The modeling layer constructs a problem representation and passes it to an external solver as a black box. The user has no control over (or visibility into) the solver's internal relaxation strategy, branching decisions, or derivative computation.

**Pros of the modeling-layer approach:**
- Access to world-class commercial solvers (Gurobi, CPLEX, BARON)
- Solver-agnostic models — switch solvers by changing one line
- Mature, battle-tested solvers with decades of engineering
- Large user communities and extensive documentation

**Pros of the integrated-solver approach (discopt):**
- Differentiable solving — gradients flow through the solve
- Composable relaxations — swap McCormick for alphaBB
- Full visibility — inspect/modify any solver component from Python
- No compiler toolchain needed — the solver core is Rust; its one native third-party dependency, HiGHS (`highspy`), installs as a prebuilt wheel

### BARON: Monolithic Global Solver

BARON is the gold standard for deterministic global optimization of nonconvex MINLPs. It uses range reduction (FBBT/OBBT), convex relaxations (McCormick, alphaBB), and a branch-and-reduce algorithm. BARON is a closed-source commercial solver accessed through GAMS or AMPL.

Key differences from discopt:
- BARON uses Fortran/C internals; discopt uses Rust (plus HiGHS as the fallback for a pure LP or MILP)
- BARON has 25+ years of algorithmic refinement; discopt is newer
- BARON provides no differentiability; discopt provides implicit KKT differentiation
- BARON requires a commercial license; discopt is open source

### SCIP: Open-Source Constraint Integer Programming

SCIP is the strongest open-source solver for MILP and increasingly MINLP. It provides a plugin architecture for adding custom branching rules, cutting planes, and heuristics. SCIP is written in C with Python bindings (PySCIPOpt).

Key differences from discopt:
- SCIP's plugin system requires C/C++ for performance-critical components
- SCIP has no autodiff — uses finite differences or user-supplied derivatives for NLP
- SCIP has a much larger community and broader validation
- discopt's relaxation framework is more compositional (McCormick + alphaBB, with RLT and OA cuts)

## Feature Comparison Matrix

| Feature | discopt | Pyomo+BARON | JuMP+BARON | SCIP | CVXPY | Gurobi |
|---------|---------|-------------|------------|------|-------|--------|
| **Problem classes** |
| LP/MILP | Yes | Yes | Yes | Yes | Yes | Yes |
| QP/MIQP | Yes | Yes | Yes | Yes | Yes (convex) | Yes |
| NLP | Yes | Yes | Yes | Yes | Yes (convex) | No |
| Nonconvex MINLP | Yes | Yes | Yes | Yes | No | No |
| GDP | Yes | Yes (Pyomo.GDP) | Yes (ext) | No | No | Indicator ctrs |
| **Solver features** |
| Global optimality | Yes | Yes | Yes | Partial | Yes (convex) | Yes (convex) |
| Differentiable solve | Yes | No | No | No | Yes (convex) | No |
| Automatic derivatives | Yes (Rust AD tape) | Solver-dependent | Solver-dependent | Finite diff | N/A | N/A |
| McCormick relaxations | 19+ operations | BARON internal | BARON internal | Limited | N/A | N/A |
| alphaBB relaxations | Yes | BARON internal | BARON internal | No | N/A | N/A |
| Cutting planes (OA/RLT) | Yes | Solver-dependent | Solver-dependent | Yes | N/A | Yes |
| FBBT/OBBT | Yes (Rust+Python) | BARON internal | BARON internal | Yes | N/A | Yes |
| Warm-start NLP | Yes | Solver-dependent | Solver-dependent | N/A | N/A | Yes |
| **Ecosystem** |
| Solver-agnostic models | No (integrated) | Yes (80+ solvers) | Yes (80+ solvers) | No | Yes (15+ solvers) | No |
| .nl file import | Yes | Yes | Yes | Yes | No | No |
| LLM integration | Yes | No | No | No | No | No |
| Progress during a solve | Log, callbacks, debugger | Limited | No | Callbacks | No | Callbacks |
| Sensitivity analysis | Built-in (KKT) | Via suffixes | Via duals | Via duals | Via layers | Via duals |
| **Practical** |
| License | Open source | Commercial (BARON) | Commercial (BARON) | Apache 2.0 | Apache 2.0 | Commercial |
| Language | Python | Python | Julia | C/Python | Python | Multi-language |
| External C/Fortran deps | HiGHS (prebuilt wheel) | Yes (BARON) | Yes (BARON) | Yes (SCIP) | Solver-dependent | Yes |
| Maturity | Research | Production | Production | Production | Production | Production |

## Sweet Spots: When to Use What

### Use discopt when:

- **You need gradients through the solve.** If the optimization problem is a layer inside a larger differentiable pipeline (decision-focused learning, predict-then-optimize, bilevel optimization), discopt is the only framework that provides exact gradients through nonconvex MINLP via implicit KKT differentiation. CVXPY + cvxpylayers handles the convex case; discopt extends this to nonconvex problems.

- **You want a self-contained, extensible solver.** Every component (relaxations, branching, cutting planes, NLP subsolves) is accessible from Python. You can swap McCormick for alphaBB, add custom cutting planes, or experiment with branching rules without writing C code. This makes discopt well-suited for optimization research.

- **You want no compiler toolchain.** The solver core is Rust and Python; its only native third-party dependency, HiGHS, installs as a prebuilt `highspy` wheel. No BLAS/LAPACK linking, no Fortran compiler. This simplifies deployment in containers, CI, and teaching environments.

- **You're solving small-to-medium nonconvex MINLPs** (up to a few hundred variables) where global optimality matters and you want an open-source solution.

### Use Pyomo when:

- **You need the broadest modeling expressiveness.** Pyomo supports stochastic programming, DAE systems, GDP, bilevel optimization, and multi-objective optimization through extensions. No other Python framework matches its breadth.

- **You need to switch between solvers.** Pyomo's `SolverFactory` lets you try BARON, SCIP, Gurobi, Ipopt, and others without changing the model. This is invaluable for benchmarking and when you need commercial solver performance.

- **You have a large team with existing Pyomo models.** Migration costs are real. Pyomo has extensive documentation, textbooks, and a large user base.

- **You're working on structured problems** (blocks, scenarios, decomposition) where Pyomo's `Block` and `Suffix` abstractions are needed.

### Use JuMP when:

- **You want the most concise algebraic syntax.** JuMP's macro-based DSL (`@variable`, `@constraint`, `@objective`) is arguably the cleanest algebraic modeling syntax available. It reads almost like LaTeX.

- **You need Julia-ecosystem integration.** If your pipeline is in Julia (DifferentialEquations.jl, Flux.jl, etc.), JuMP is the natural choice. The MathOptInterface provides type-stable, zero-overhead solver access.

- **You need access to 80+ solver backends.** JuMP has the largest solver ecosystem, including BARON, Gurobi, CPLEX, HiGHS, Ipopt, SCIP, and many specialized solvers.

- **Performance of the modeling layer matters and your model is written row by row.** A compiled language builds a per-row model object far more cheaply than CPython can. Note the qualifier: in discopt the per-row object is avoidable. An array-valued constraint body (`m.subject_to(dm.exp(x) + y <= b)` with `x` of shape `(n,)`) is one Python object for the whole family, and at 100,000 rows that measures at parity with a compiled Rust modelling layer -- 0.91-1.27x, model to written `.nl`, and 40-60x leaner in retained memory (`docs/dev/performance-plan.md` §48, §50). The gap a compiled language closes is the gap between *per-element* idioms.

### Use BARON when:

- **Deterministic global optimality on hard MINLPs is the priority.** BARON has 25+ years of algorithmic refinement and consistently wins on hard benchmark instances (MINLPLib). For production global optimization, it remains the gold standard.

- **You have a commercial license and need reliability.** BARON's range reduction, relaxation tightening, and branching heuristics are the result of decades of research. It handles numerical difficulties that younger solvers struggle with.

- **Your problem is medium-to-large** (hundreds to thousands of variables) and you need the tightest possible bounds and fastest convergence to global optimality.

### Use SCIP when:

- **You want the strongest open-source MILP/MINLP solver.** SCIP is the leading open-source solver for mixed-integer programming and increasingly handles nonlinear constraints.

- **You need a plugin architecture in C/C++.** SCIP's design allows custom branching rules, constraint handlers, separators, and heuristics at the C level, giving maximum performance for solver extensions.

- **You're doing academic research on solver algorithms.** SCIP's open codebase and plugin system make it the standard platform for publishing new MILP/MINLP algorithms.

### Use CVXPY when:

- **Your problem is convex.** CVXPY's DCP rules catch modeling errors at construction time, guaranteeing that the problem is solvable to global optimality. If your problem fits within DCP, CVXPY is the simplest and safest choice.

- **You need differentiable convex optimization layers.** cvxpylayers provides well-tested, efficient differentiation through convex programs. For convex problems, this is more mature than discopt's differentiable solve.

- **You want the fastest path from math to code.** CVXPY's API is minimal and intuitive. A convex problem can be formulated and solved in 5 lines.

### Use Gurobi when:

- **You're solving LP, QP, MILP, or MIQP at scale.** Gurobi is the fastest commercial solver for these problem classes, routinely handling models with millions of variables and constraints.

- **You need enterprise-grade support and reliability.** Gurobi provides commercial support, deterministic behavior, and extensive tuning parameters.

- **Your problem is linear or quadratic.** If your problem doesn't have general nonlinear constraints, Gurobi (or CPLEX) will outperform any MINLP solver by orders of magnitude.

## Summary Table: Problem Class to Recommended Tool

| Problem Class | Best Choice | Runner-Up | Notes |
|---------------|-------------|-----------|-------|
| LP/MILP (large scale) | **Gurobi** / CPLEX | HiGHS (open source) | Commercial solvers dominate |
| QP/MIQP | **Gurobi** | CPLEX, SCIP | Gurobi's barrier solver is fastest |
| Convex NLP | **CVXPY** + MOSEK | Pyomo + Ipopt | DCP guarantees + conic solvers |
| Nonconvex NLP | **Pyomo** + BARON | discopt, SCIP | BARON for hard instances |
| MINLP (global) | **BARON** | SCIP, discopt | BARON is gold standard |
| MINLP + ML pipeline | **discopt** | — | Only option for differentiable MINLP |
| Differentiable optimization | **discopt** (nonconvex), **cvxpylayers** (convex) | — | Depends on convexity |
| Research / extensible solver | **discopt** or **SCIP** | — | Python-accessible vs. C plugins |
| Teaching / prototyping | **CVXPY** (convex), **discopt** (nonconvex) | JuMP | Simplest APIs |

## Performance on MINLPLib

discopt-solver against SCIP 10.0.2 and BARON 25.12.10 on all 1,610 MINLPLib instances, 30 s
each, one thread, relative gap `1e-4`. An instance counts as solved when the solver
proves it optimal (or infeasible) and the answer agrees with `minlplib.solu`; a wrong
answer counts as unsolved.

Software and machine, as run (each figure carries the same list as a footnote):

- **discopt-solver** 0.1.0 (the `discopt-solver` crate), built with `cargo --release`
  from this repository at `7dab128ec` (discopt 0.19.0, POUNCE 0.25.0), run on 30 December
  2026 together with SCIP.
- **SCIP** 10.0.2 (git `b8eaf989f9`), its own `scip` binary from Homebrew, with SoPlex
  8.0.1 as the LP solver, PaPILO 3.0.0, Ipopt 3.14.19, CppAD 20180000.0 and Nauty
  2.8.8.
- **BARON** 25.12.10 (built 2025-12-10) under GAMS 53.2.0, floating network license.
  Its subsolvers are those GAMS ships with it: CLP/CBC and CPLEX for LP/MIP; MINOS,
  SNOPT, IPOPT and FILTERSQP for NLP. These are the rows of its run of 26 December 2026,
  on the same machine.
- **Machine**: Apple M4 Pro (14 cores), 64 GB, macOS 26.6.2. All three are native
  arm64 binaries, run with one thread.

How the three were run, and why it is set up this way:

- **discopt and SCIP are paired.** For each instance one worker runs both commands
  back to back, in an order drawn per instance from a fixed seed, so the two see the
  same machine load (`discopt_benchmarks/scripts/minlplib_paired_panel.py`). Both read
  the same `.nl` file in a fresh process, with one thread, a 30 s limit, relative gap
  `1e-4` and absolute gap `1e-6`. Both are killed at 60 s or past 8 GB of memory, and
  nothing else is set: each runs its defaults otherwise. Four pairs ran at once.
- **SCIP is its own binary**, not called through Python, so neither solver pays an
  interpreter's start-up.
- **BARON runs alone through GAMS**, one instance at a time, on the MINLPLib `.gms`
  source of each instance, with `optcr=1e-4`, `optca=1e-6` and `reslim=30`. The
  standalone BARON binary has only a demo license, which refuses models over 10
  variables, so GAMS is the only way to run it in full. It therefore did not share the
  machine load in the same way. Its clock counts in hundredths of a second, hence the
  steps at the left of its curves.
- **Every answer is scored the same way**, against `minlplib.solu` with
  `scip_parity_panel.classify`. A proof that disagrees with the reference counts as
  wrong, however small the miss. The wrong rows are listed below with the size of the
  miss, so a miss at the tolerance can be told from a real error.
- **Four references are corrected**, for every solver: those of the `emfl` models. The
  points MINLPLib has for them miss their constraints by up to 1e-8, and their values are
  below the true minimum for it. That minimum is known from a proof in exact arithmetic that
  relies on no solver (`discopt_benchmarks/scripts/issue2893_emfl_exact_optimum.py`), and is
  used instead. For `emfl050_5_5` it lies between 18.913632936 and 18.913632956, where
  MINLPLib has 18.911653.

Solved, of 1,610 (30 s):

- **discopt-solver**: 913, with no wrong answer. Median solve time over the solved
  instances was 0.15 s.
- **SCIP**: 837, with 9 wrong. Median 0.34 s.
- **BARON**: 795, with 10 wrong. Median 0.19 s.

A median over solved instances favours a solver that gives up on the slow ones, so here
are the sums over all 1,610, with an unsolved or wrong instance charged the full 30 s:

- **discopt-solver**: 6.3 h of solve time, shifted geometric mean 5.2 s.
- **SCIP**: 7.2 h, 6.9 s.
- **BARON**: 7.3 h, 6.8 s.

The wrong answers:

- **discopt-solver**: none.
- **SCIP**
  - `glider50`, `glider100`, `glider200`, `glider400`: claimed infeasible, but they
    have a known optimum.
  - `waterno2_03`: claimed optimal at 130.84 against 115.00, a 12% miss.
  - `ex1252a`: stopped at the gap limit at 131453 against 128894, a 1.9% miss.
  - `ex8_5_4`, `ex8_5_3`, `st_qpc-m3b`: misses of 1e-6 to 5e-6 absolute, at or
    just past the tolerance.
- **BARON**
  - `hda`: claimed infeasible, but it has a known optimum.
  - `ex1252`, `ex7_3_5`, `nvs05`: misses of 42%, 39% and 7%. SCIP run through GAMS on
    the same `.gms` files proves the reference optimum on all three, so the source is
    not the cause.
  - `ibs2`, `gasnet`, `maxmineig2`, `ex8_5_3`, `gear2`: misses of 2e-6 to 6e-4
    relative.
  - `emfl050_5_5`: a bound that crosses MINLPLib's value at the time limit. This row was
    not scored again with the corrected reference.

Until January 2027 this page counted `emfl050_5_5` as wrong for discopt-solver (18.91363)
and SCIP (18.91358), by MINLPLib's value. Both are right. The figures below are from before
that correction: each of the two solves one more than they show.

"One thread" is what each solver was asked for, not a limit the machine enforced. In
discopt-solver the linear algebra of the interior-point solver could still use more cores
(it no longer does with `threads=1`), and SCIP was also seen above one core on some models. To see what that is worth to
discopt, the 189 instances it had proved in 2 s or more were run again, once by default
and once with `RAYON_NUM_THREADS=1`, which does hold it to one core: 186 and 182 of them
were proved within 30 s. The default used clearly more than one core on 30 of the 189.
Four instances depend on it (`clay0205hfsg`, `rsyn0840m04m`, `sssd22-08persp` and
`watercontamination0303`), and the largest slowdown without it was 4.4 times
(`sssd20-08persp`). SCIP was not held to one core in the same way.

Which instances each solves:

![Instances each solver solves](_static/benchmarks/minlplib_venn.png)

All three solve 677 instances, and together they solve 1,002. discopt-solver alone solves
70, SCIP alone 30 and BARON alone 36. Many of those are whole model families:
`autocorr_bern`, `rsyn` and `sssd` for discopt, `squfl`, `p_ball` and `gastrans` for SCIP,
`crudeoil_lee` and `arki` for BARON.

Three instances that discopt-solver proved before this release, `oil2`,
`routingdelay_bigm` and `blend531`, now take longer than 30 s (issue #3006).

The share each solves, by problem class. A class says whether the model has integer
variables, whether it is quadratic or more general, and whether it is convex:

![Share of instances solved, by problem class](_static/benchmarks/minlplib_class_dots.png)

discopt-solver solves the most in five of the six classes; SCIP is ahead on convex
integer quadratic models, 118 to 114.

The figures are redrawn at each release (`docs/dev/minlplib-benchmark-runbook.md` §7–§9).

Solve time, from each solver's own clock:

![Performance profile, solve time](_static/benchmarks/minlplib_performance_profile_solve.png)

![Data profile, solve time](_static/benchmarks/minlplib_data_profile_solve.png)

Process wall time, which also charges start-up and the model read. The median of wall
minus solve time was 0.006 s for discopt-solver, 0.04 s for SCIP and 0.42 s for BARON,
whose wall includes GAMS itself. On easy instances that difference decides the ratio,
which is why the solve-time figures come first:

![Performance profile, wall time](_static/benchmarks/minlplib_performance_profile_wall.png)

![Data profile, wall time](_static/benchmarks/minlplib_data_profile_wall.png)

### At 60 s

**This run is of an earlier build**, `5c2243d95` (discopt 0.18.1.dev0, POUNCE 0.24.1, 27
December 2026), and was not repeated for 0.19.0. At 30 s that build solved 876. Compare
the three solvers within this section, not discopt here with discopt above.

The machine and settings are the same, with a 60 s limit (and so a kill at 90 s for
discopt and SCIP), and every instance ran from scratch.

Solved, of 1,610 (60 s):

- **discopt-solver**: 912, with no wrong answer. Median solve time over the solved
  instances was 0.18 s.
- **SCIP**: 878, with 9 wrong. Median 0.44 s.
- **BARON**: 828, with 13 wrong. Median 0.21 s.

The wrong answers are those of the 30 s run, plus three of BARON's:

- **SCIP**: the same nine.
- **BARON**: the same ten, and `product` (claimed optimal, relative miss 1.7e-3),
  `qspp_0_12_0_1_10_1` and `qspp_0_14_0_1_10_1` (the bound reported at the time
  limit crosses the reference by 15–18%).

![Instances each solver solves, 60 s](_static/benchmarks/minlplib_60s/minlplib_venn.png)

All three solve 691, and together they solve 1,027. The exclusive wins are the same
families as at 30 s: `autocorr_bern` for discopt, `gastrans` and `squfl` for SCIP,
`crudeoil_lee` and `arki` for BARON. The instances SCIP or BARON proves and discopt
does not are tracked, by class, in issue #2953.

![Performance profile, solve time, 60 s](_static/benchmarks/minlplib_60s/minlplib_performance_profile_solve.png)

![Data profile, solve time, 60 s](_static/benchmarks/minlplib_60s/minlplib_data_profile_solve.png)

The median of wall minus solve time was 0.006 s for discopt-solver, 0.04 s for SCIP
and 0.38 s for BARON:

![Performance profile, wall time, 60 s](_static/benchmarks/minlplib_60s/minlplib_performance_profile_wall.png)

![Data profile, wall time, 60 s](_static/benchmarks/minlplib_60s/minlplib_data_profile_wall.png)
