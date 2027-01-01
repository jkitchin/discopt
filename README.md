# discopt

[![PyPI](https://img.shields.io/pypi/v/discopt)](https://pypi.org/project/discopt/)
[![CI](https://github.com/jkitchin/discopt/actions/workflows/ci.yml/badge.svg)](https://github.com/jkitchin/discopt/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jkitchin/discopt/graph/badge.svg?token=B3Y6LAtox9)](https://codecov.io/gh/jkitchin/discopt)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.19762815-blue)](https://doi.org/10.5281/zenodo.19762815)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/discopt?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/discopt)

[![discopt](https://github.com/jkitchin/discopt/blob/main/discopt.png?raw=true)](https://github.com/jkitchin/discopt/blob/main/discopt.png?raw=true)



A Mixed-Integer Nonlinear Programming (MINLP) solver built on a Rust core with
Python orchestration. Solves MINLPs by spatial Branch and Bound over rigorous
convex relaxations, with an in-house primal/dual simplex for the per-node LPs and
a Rust automatic-differentiation tape (via POUNCE) for objective, gradient,
Jacobian, and Hessian evaluation.

## Features

- **Algebraic modeling API** -- continuous, binary, and integer variables with operator overloading
- **A solver written in Rust** -- `Model.solve()` hands most models, from an LP to a nonconvex MINLP, to the crate `crates/discopt-solver` as a whole: relaxations, search, cuts and local solves run without Python. `algorithm_route` in the result names what answered; the older engines take a model when an option asks for one of them, when the crate cannot represent it, or when it leaves the model open ([how the default engine is chosen](docs/global_optimization.md#how-the-default-engine-is-chosen))
- **A command of its own** -- `discopt-solver model.nl` solves a file with no Python, with flags as those of `scip` ([docs/discopt_solver.md](docs/discopt_solver.md))
- **A debugger for solves** -- step through the search, see the tree and the bounds, and ask `diagnose` what holds a slow solve back ([docs/debugger.md](docs/debugger.md))
- **Help with a model that is hard** -- `discopt report` says what came of a solve: the solution and what limits it, where the search is stuck, or which constraints contradict each other. `discopt review` names the structure of a model, and the Claude Code agent `minlp-strategy-expert` works on one hard problem with both ([docs/strategy.md](docs/strategy.md))
- **Rust AD tape for NLP evaluation** -- objective, gradient, constraint Jacobian, and Lagrangian Hessian (dense and sparse) come from a POUNCE-backed tape with no JAX on the path; `DISCOPT_NLP_EVAL=jax` restores the legacy JAX evaluator
- **In-house LP/MILP engine** -- pure-Rust primal/dual simplex with warm starts and a sparse LU basis (a Rust port of HiGHS's `HFactor` by default, `feral` as the opt-out); it solves pure LPs and MILPs and the LP of every MINLP node. A HiGHS route (discopt-verified certificates) is the automatic fallback for a pure LP or MILP that the Rust engine gives no answer to (`DISCOPT_LP_ENGINE=highs` selects HiGHS, `=rust` pins the Rust engine)
- **NLP backends** -- POUNCE (pure-Rust Ipopt port, the default) finds the local solutions; cyipopt (Ipopt) is the optional alternative. `"ipm"`/`"sparse_ipm"` are deprecated aliases of POUNCE (they warn)
- **Convex relaxations** -- an LP-form McCormick relaxation with lifted bilinear/multilinear terms (exact multilinear hull via RLT) plus a table of univariate envelopes in the uniform factorable engine (`exp`/`log` family, trig and inverse trig, hyperbolics and their inverses, `erf`, `log1p`, `sigmoid`/`softplus`, `entropy`, ...); every univariate function the API exposes except `sign` gets a certified dual bound. Rigorous alphaBB underestimators and G-convexity / convex-transformable relaxations; adaptive McCormick partitioning via AMP (below)
- **Certified global MINLP** -- Adaptive Multivariate Partitioning (`solver="amp"`) for nonconvex bilinear/trilinear/signomial/trig models, and a signomial global optimizer (`DISCOPT_SGO`) for mixed-sign signomial and integer-signomial problems
- **Decomposition solvers** -- MIP-NLP family (`solver="mip-nlp"`: OA, ECP, FP, GOA, LP/NLP-BB), Benders and Generalized Benders (GBD), Lagrangian decomposition, Dantzig-Wolfe branch-price-and-cut, and an automatic structure/decomposition advisor
- **Derivative-free optimization** -- `solver="direct"` (sampling search over black-box `dm.custom` bodies) and `solver="surrogate"` (surrogate-model search); both are explicitly non-certifying, and a governed variant runs as a root heuristic
- **External functions / grey box** -- `dm.external(fn, jac=..., hess=...)` embeds a compiled simulator, subprocess or legacy kernel whose values *and* derivatives you supply, the analogue of Pyomo's `ExternalGreyBoxModel`; the default tape evaluator calls those numpy callables directly (#1903), so the block solves on the ordinary NLP path without JAX (a block nested inside another one's argument still needs `discopt[jax]`). An external block is opaque to the relaxation layer, so it is `status="feasible"` with no dual bound and is refused outright with integer/binary variables, by contract
- **Neural network & tree embedding** -- embed trained feedforward networks (ReLU, sigmoid, tanh, and softplus / squareplus / Swish / GELU with a sharpness `beta`) as MINLP constraints via big-M, partition-based (Tsay et al.), extended convex-hull (Anderson et al., or big-M plus their ideal cuts), complementarity, full-space, and reduced-space formulations; decision trees and gradient-boosted ensembles via per-leaf MILP encoding; interval-arithmetic bound propagation; ONNX / scikit-learn / PyTorch readers. Trainable surrogates (`ml.trainable`, `ml.surrogate`) emit symbolic weights so a surrogate can be fit *simultaneously* with a physics model
- **Generalized disjunctive programming** -- `BooleanVar`, propositional logic operators (`land`, `lor`, `lnot`, `atleast`, `atmost`, `exactly`), `either_or()`, `if_then()`; reformulated via big-M, multiple big-M (LP-tightened), hull, or Logic-based Outer Approximation (`gdp_method="loa"`), with a disjunct-selection primal constructor on by default
- **Piecewise-linear functions** -- `m.piecewise(x, breakpoints, values)` (or `dm.piecewise`) declares a tabulated univariate function (a pump curve, a tariff, a property table) and returns a variable equal to it; lowered to an *exact* MILP encoding -- `"incremental"`, `"log"` (Gray-code, logarithmically many binaries), `"disaggregated"`, or `"sos2"` -- so solves stay certified. An input whose domain escapes the breakpoint span is refused rather than silently clamped
- **Nonlinear-to-PWL transformation** -- `dm.nonlinear_to_pwl(model)` replaces every univariate nonlinear term (`exp(x)`, `x**4 - 3*x**2`, a valve-point ripple) by a piecewise-linear MILP construct. `mode="outer"` (default) is a *rigorous outer approximation* -- per-segment error bands from interval arithmetic and interval-AD mean-value tapers -- so its bound is valid for the original model, and it certifies only when a verified incumbent meets that bound, refining the partition until it does; `mode="approximate"` uses the chord interpolant and never claims a bound
- **Complementarity / MPEC** -- `Model.complementarity(x, y)` (elementwise over vectors/arrays) solved globally with or without bounds on `x` and `y` (default: big-M where both have one, else a branch on the pair), or by Scholtes regularization, SOS1, or natively (`discopt.mpec.solve_mpec(method="native")`); `discopt.mpec.solve_mpec_multistart` for fast local solutions
- **Bilevel programming** -- KKT and strong-duality reformulations of the follower problem, including certified/convex-NLP followers
- **Stochastic programming** -- extensive form, L-shaped, progressive hedging, multistage, SAA, risk measures, and distributionally-robust variants
- **Geometric programming** -- posynomial detection with an exact log-space convex reformulation (auto-routed), plus GP-structured MINLPs solved by integer B&B over exact convex log-space node relaxations (`solver="gp-minlp"`)
- **Robust & multi-objective optimization** -- uncertainty sets with affine decision rules; scalarization (weighted-sum, ε-constraint, Tchebycheff, NBI, NNC) with Pareto-front analysis
- **Parameter estimation** -- weighted-least-squares estimation with exact Fisher-information Jacobians; model-based design of experiments (D/A/E-optimality, identifiability, model discrimination) is available via the [discopt-doe](https://github.com/jkitchin/discopt-doe) plugin
- **Presolve** -- FBBT (interval arithmetic, probing, Big-M simplification, integrality-aware snapping, periodic-variable reduction), reverse-FBBT auxiliary cascade, substitution-graph aggregation with postsolve, OBBT with LP warm-start
- **Cutting planes** -- reformulation-linearization (RLT, a first-class `rlt=True` option), PSD/SOC cuts for QCQP, GMI cuts, and outer approximation (OA); the structure-gated `rlt="auto"` policy is the default
- **Primal heuristics** -- multi-start NLP, SCIP's locks heuristic, an LP feasibility pump, undercover, diving (including a nonlinear fix-and-propagate dive), RINS, RENS, local branching, QUBO/Ising local search, one-hot swap local search for graph-partition MIQPs; a cheap root pass (trivial and lock points, Feasibility Jump, fix-and-propagate dives) runs before setup, and each heuristic is also callable on its own from `discopt.heuristics`
- **Infeasibility diagnosis** -- irreducible infeasible subsystem (`compute_iis`; on linear models `include_integrality=True` also isolates integrality, with SAT, parity and exact certificates and a parallel `portfolio=` of deletion orders) and conflict analysis / no-good cuts
- **Differentiable optimization** -- parameter sensitivity via envelope theorem and KKT implicit differentiation, including differentiable MILP/MIQP (fix-and-differentiate)
- **scipy-style API** -- `discopt.linprog`, `milp`, `qp` and `minimize` take scipy's arguments and return a scipy-style result
- **Model import & export** -- read AMPL `.nl` (Rust parser), GAMS `.gms`, and QPLIB native format; write `.nl`, `.lp`, `.mps`, and GAMS
- **Named composites** -- `dm.register_function(name, lower)` names a composite the Python relaxation layer envelopes as ONE atom instead of term by term, so cancellations between terms survive into the bound; the model still carries the primitive lowering, so evaluation, `.nl` export and presolve are untouched
- **Batch solving** -- `dm.solve_batch(models, workers=N)` runs many small independent global solves, optionally in parallel
- **Embedded inner problems** -- `dm.argmin` places an inner NLP as a block of an outer model, with `dm.argmin_kkt` as its lowered (stationarity-constraint) arm
- **Vector reductions** -- `xs.max()` / `xs.min()` reduce a shaped operand, alongside the element-wise `dm.maximum` / `dm.minimum`
- **Model persistence with provenance** -- `Model.save("m.dopt")` / `discopt.load(...)` round-trip a model with a recorded schema id and FAIR provenance
- **Pyomo solver plugin** -- use discopt from existing Pyomo models via `SolverFactory("discopt")` (`pip install discopt[pyomo]`); see [docs/notebooks/pyomo_solver.ipynb](docs/notebooks/pyomo_solver.ipynb)
- **GAMS solver link** -- run discopt *as* a GAMS solver through the GMO/GEV API (`discopt gams-register`, `discopt gams-daemon`); see [docs/gams_solver_link.md](docs/gams_solver_link.md)
- **Warm solve daemon** -- `discopt solve model.nl` routes through a persistent daemon that keeps the process warm across solves
- **Dynamic optimization** -- DAE collocation (Radau/Legendre), finite differences, and method-of-lines for optimal control, parameter estimation, and PDE-constrained optimization, with multi-experiment trajectory fitting
- **Benchmark interfaces** -- CUTEst (NLP test set), MINLPLib `.nl`, and QPLIB (453 quadratic instances, 390 nonconvex, with reference solution vectors)
- **LLM integration** (optional) -- conversational model building, diagnostics, and reformulation suggestions
- **Extensive test suite** -- Rust and Python tests, with known optima, adversarial models and a corpus of MINLPLib instances

## Quick Start

```python
from discopt import Model

m = Model("example")
x = m.continuous("x", lb=0, ub=5)
y = m.continuous("y", lb=0, ub=5)
z = m.binary("z")

m.minimize(x**2 + y**2 + z)
m.subject_to(x + y >= 1)
m.subject_to(x**2 + y <= 3)

result = m.solve()
print(result.status)     # "optimal"
print(result.objective)  # 0.5
print(result.x)          # {"x": array(0.5), "y": array(0.5), "z": array(0.)}
```

## Architecture

```
discopt-solver model.nl  ---------------------+
                                              v
Model.solve()  -->  Python orchestrator  -->  Rust solver (crates/discopt-solver)
                        |                       presolve, relaxations, cuts, search
                        |                       in-house simplex (LPs), POUNCE (NLPs)
                        |                          |
                        v                          v
                    other engines, for an option that asks for one, a model
                    the Rust solver cannot represent, or one it leaves open:
                      LP/MILP engine, HiGHS, MIP-NLP family, NLP-BB,
                      native spatial kernel, spatial B&B in Python, AMP, ...
```

**Rust solver** (`crates/discopt-solver`): the whole solve of an LP, MILP, NLP or MINLP
without Python, as a library, as the command `discopt-solver`, and as what
`Model.solve()` asks first. It builds on `discopt-core` and on the POUNCE crates.

**Rust core** (`crates/discopt-core`): Expression IR, Branch and Bound tree (node
pool, branching, pruning), the spatial and convex searches, the MILP engine, in-house
primal/dual simplex with a sparse LU basis (a port of HiGHS's `HFactor`; `feral` is the
opt-out), .nl file parser, FBBT/presolve (interval arithmetic, probing, Big-M
simplification).

**Rust-Python bindings** (`crates/discopt-python`): PyO3 bindings with zero-copy numpy
array transfer for the Rust solver, the B&B tree manager, expression IR, batch dispatch,
and .nl parser.

**NLP evaluation** (`python/discopt/_tape_nlp_evaluator.py`, `_nl_expr_compiler.py`):
objective, gradient, constraints, Jacobian, and Lagrangian Hessian (dense and sparse)
from a POUNCE Rust AD tape. This is the default. `dm.external` blocks and the spectral
norm `dm.norm(X, 2)` of a matrix are evaluated by numpy as *holes* in the tape and
folded back in by the chain rule (#1903); expressions the tape still declines (an
opaque `dm.custom` body, a `dm.external` nested inside another) fall back to the JAX
evaluator, and
`DISCOPT_NLP_EVAL=jax` selects it wholesale. A tape-representable solve does not import
JAX -- not on the LP, QP, MIQP and simplex-MILP paths, and not on the nonlinear ones
either. **That fallback is the exception, and it is on the default path**: a plain
`Model.solve()` of a `dm.external` nested inside another one's argument, with no
`import jax` on the caller's side, takes `sys.modules` from 0 to 222 `jax` entries. "A default solve does not import
JAX" is true of the tape-representable majority, not of every model. JAX is the optional
`discopt[jax]` extra (#1873); without it, such a model refuses with an `ImportError` that
names the construct the tape has no opcode for and the extra to install.

**Relaxation layer** (`python/discopt/_relax`): DAG compiler, the uniform factorable
relaxation engine, the LP-form McCormick relaxation, alphaBB, cutting planes and
convexity detection. This layer is
**numpy**, and serves the engines behind the Rust solver, which has relaxations of its
own: a solve that the Rust solver answers loads presolve and convexity code from here, and
no envelope or cut code. JAX is
imported only by the legacy evaluator fallback, the `dm.custom` reduced-space engine
and the optional differentiable-solve subsystem. (A McCormick-NLP relaxation route
with its piecewise, Taylor/Chebyshev and learned envelope variants was retired in
#1873: its bound never changed a result on the corpus. See
`docs/dev/nlp-mccormick-route-retirement.md`.)

**Solver wrappers** (`python/discopt/solvers`): POUNCE (pure-Rust Ipopt port) for
LP/QP/NLP, the in-house simplex LP/MILP backends, cyipopt for Ipopt, AMP, the MIP-NLP
decomposition family, GDPopt-LOA, the DFO backends (`direct`, `surrogate`), and an
optional Gurobi backend. HiGHS (`highspy`) is a core dependency: a pure LP or MILP
takes the in-house Rust engine and falls back to the verified HiGHS route
(`lp_milp_highs.py`) if that gives no answer. `DISCOPT_LP_ENGINE=highs` selects HiGHS
outright, and `DISCOPT_LP_ENGINE=rust` (or an install without `highspy`, such as the
browser build) uses the in-house engine with no fallback.

**Interfaces** (`python/discopt/interfaces`): PyCUTEst-based evaluator for NLP
benchmarking against the CUTEst test set, and a native QPLIB reader.

**Orchestrator** (`python/discopt/solver.py`): `Model.solve()` classifies the model, asks
the Rust solver, and checks its point again on the model as you declared it. Where another
engine has to take the model, it runs that one and keeps the better point and bound.

## NLP Backends

| Backend                        | Implementation                        | Use Case                                    |
|--------------------------------|---------------------------------------|---------------------------------------------|
| `pounce` (default)             | Pure-Rust Ipopt port                  | Local solves of any continuous model or subproblem |
| `ipopt` / `cyipopt`            | Ipopt via cyipopt                     | The same, with Ipopt's own code; needs `discopt[ipopt]` |
| `simplex`                      | In-house Rust simplex                 | A MILP, on the engine behind the Rust solver; nonlinear subproblems stay on POUNCE |
| `ipm` / `sparse_ipm`           | Back-compat aliases                   | POUNCE for NLP/MINLP, the simplex for LP/MILP |

`nlp_solver` names the solver of the nonlinear subproblems. LPs, MILPs and the LP of each
node run on the in-house simplex whatever it says. Any value but the default also takes the
model from the Rust solver to the engines in Python.

```python
result = model.solve()                       # POUNCE where a local solve is needed
result = model.solve(nlp_solver="ipopt")     # Ipopt via cyipopt
```

## Benchmarks

The numbers below are the committed outputs of
[`docs/notebooks/benchmarks_by_class.ipynb`](docs/notebooks/benchmarks_by_class.ipynb)
(Python 3.12, CPU, median of 3 runs including setup). Absolute times are
machine-dependent -- the notebook is the reproducible source, and these rows are
copied from it rather than re-timed here. All solvers agree on the objective
value. The NLP row's discopt arm is the notebook's `IPM` column, which is the
default backend the alias now resolves to (POUNCE).

| Problem Class | discopt | Comparison | Notes |
|---------------|---------|------------|-------|
| **LP** (n=100) | 0.2521s | HiGHS 0.0016s, scipy 0.0021s | Algebraic extraction, no autodiff |
| **QP** (n=100) | 0.4434s | scipy SLSQP 0.0238s | -- |
| **MILP** (n=25, 8 int) | 0.0208s | HiGHS MIP 0.0018s | B&B + LP relaxation, correct objectives |
| **MIQP** (n=10) | 0.019s | forced NLP path 0.800s | QP-specialized path: 41.2x speedup |
| **NLP** (n=20, Rosenbrock) | 0.1328s | cyipopt 0.1378s | Two implementations of the same IPM |
| **MINLP** (n=10) | 0.027s (batch=1) | 0.029s (batch=16) | These trees close in 1-5 nodes, so batching has nothing to fill |

HiGHS (C++ simplex) and scipy remain faster on the LP/MILP classes, as expected for
mature production codes; discopt's value on these classes is that they are reachable
from the same model object as the MINLP path.

**Against other solvers.** On the 1,225 MINLPLib models of
[GEKKO-bench](https://github.com/BYU-PRISM/GEKKO-bench), 30 s and one core each, discopt finds
the best-known solution of 987 and proves 829 optimal, SCIP 913 and 718. CPOPT, GEKKO's fastest
solver on continuous models, is faster there and proves nothing. The rules, the tables and the
limits of the comparison are in
[discopt_benchmarks/GEKKO_BENCH.md](discopt_benchmarks/GEKKO_BENCH.md); the comparison with SCIP
and BARON on all of MINLPLib is in [docs/comparison.md](docs/comparison.md).

See the benchmark notebooks for full scaling plots and details:
- [Benchmarks by Problem Class](docs/notebooks/benchmarks_by_class.ipynb) -- LP, QP, MILP, MIQP, NLP, MINLP
- [NLP Backend Comparison](docs/notebooks/ipm_vs_ipopt.ipynb) -- POUNCE vs Ipopt

## Installation

Requires Python 3.12+; building from source additionally needs Rust 1.89+.
The wheel holds the Rust solver, so nothing else has to be built. POUNCE, the default
solver of nonlinear subproblems, is a pure-Rust Ipopt port installed as a
core dependency, with no system libraries needed. **HiGHS** (`highspy`) is a core
dependency too: pure LP and MILP models go to discopt's in-house Rust engine, and
the verified HiGHS route is the fallback where that gives no answer. Select the engine with
`DISCOPT_LP_ENGINE=auto|highs|rust` (default `auto`; `highs` selects HiGHS outright). **JAX is optional** (the `discopt[jax]` extra, #1873):
a default solve does not import it (see the NLP-evaluation note above). It is needed
for a model with no tape opcode (`dm.custom`, a `dm.external` nested inside another
one's argument), `DISCOPT_NLP_EVAL=jax`, and the features that use JAX autodiff on
purpose -- `discopt.estimate` for a response the tape cannot represent (#2367),
`discopt.sensitivity`, `dm.argmin`/`dm.implicit`, the differentiable and
parametric layers, sIPOPT sensitivity and trainable `discopt.ml` surrogates (`train()`).
Without it each of
those raises an `ImportError` naming the extra. cyipopt is an optional fallback that
needs the Ipopt C library.

```bash
pip install discopt

# JAX-backed features (dm.custom, estimation, sensitivity, differentiable layers, ...)
pip install "discopt[jax]"

# Optional cyipopt fallback (needs the Ipopt C library; macOS: brew install ipopt)
pip install "discopt[ipopt]"
```

On macOS, `cyipopt` and `torch` (the `torch` extra, for
`discopt.ml.readers.torch_reader`) usually bring two different OpenMP runtimes
(torch's wheel ships one; cyipopt's Ipopt often links Homebrew's) and cannot be
loaded into one process: the second aborts it. discopt
detects this and raises `OpenMPRuntimeConflictError` instead (#2205). Use the two in
separate processes, or use the default `nlp_solver="pounce"` where torch is needed.

From a source checkout:

```bash
# Build Rust-Python bindings (from the repo root, not crates/discopt-python/)
maturin develop --release

# Run the fast default PR battery
cargo test -p discopt-core
cargo test -p discopt-solver    # the Rust solver; takes longer to build
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 make test
```

`make test` matches the PR CI gate: ordinary non-slow tests plus the
`pr_correctness` subset. Full correctness, integration, and benchmark markers
remain available through the explicit Make targets.

Optional extras: `jax`, `ipopt`, `gurobi`, `scip`, `pyomo`, `gams`, `cutest`, `llm`,
`mcp`, `sdp`, `nn` (ONNX), `ml` (scikit-learn), `torch`, `xgboost`, `lightgbm`, `gnn`,
`learned`, `plot`, `sympy`, `dev`, `all`.
`pounce` and `highs` also exist as no-op back-compat aliases -- both packages are
core dependencies now, so neither extra installs anything extra.

### Solving nonconvex MINLPs with AMP

`Model.solve()` searches nonconvex models (bilinear, trilinear, signomial, trig) with
spatial branch and bound, and proves the global optimum where the gap closes. Adaptive
Multivariate Partitioning (AMP) is a second method with a proof of its own, worth a try
where the default leaves a gap:

```python
import discopt.modeling as dm

m = dm.Model("bilinear")
x = m.continuous("x", lb=1.0, ub=5.0)
y = m.continuous("y", lb=1.0, ub=5.0)
m.minimize(x * y - 2 * x - 3 * y)  # nonconvex: the bilinear term is indefinite
m.subject_to(x + y <= 7.0)
m.subject_to(x - y >= -3.0)

result = m.solve(solver="amp", rel_gap=1e-4)
print(result.status, result.objective, result.gap)
# optimal -9.999999997139021 8.361666517911542e-06   (global minimum -10 at x=1, y=4)
```

`status="optimal"` is the certificate: AMP closed the gap below `rel_gap`, so
the value is proven global, not merely the best point found. When AMP cannot close
the gap within `max_iter` it returns `status="feasible"` and a `result.gap` you
can read -- an honest refusal to certify, never a false `optimal`.

AMP iterates a piecewise-McCormick / convex-hull MILP relaxation against an
NLP subproblem and refines the partition where the relaxation gap is
largest. At every iteration `LB_k <= global_opt <= UB_k`, so termination at
`gap <= rel_gap` yields a certified global optimum.

Common tuning knobs (all keyword-only on `Model.solve(solver="amp", ...)`):

| Option | Default | Effect |
| --- | --- | --- |
| `rel_gap` | `1e-4` | Relative optimality gap stop criterion |
| `max_iter` | `100` | Hard cap on partition-refinement iterations |
| `n_init_partitions` | `4` | Initial partitions per discretized variable |
| `convhull_formulation` | `"disaggregated"` | `"sos2"` or `"facet"` for tighter relaxations |
| `convhull_ebd` | `False` | Logarithmic Gray-code embedded SOS2 binaries |
| `presolve_bt` | `True` | OBBT/FBBT bound tightening before the first MILP |
| `obbt_at_root` | `True` | Strengthen variable bounds at the root |
| `milp_solver` | `"auto"` | MILP master backend: `"auto"`, `"simplex"`, `"pounce"`, `"highs"`, or `"gurobi"` |
| `partition_method` | `"adaptive"` | How to pick which variable/interval to refine |

Gurobi can be used as AMP's MILP-master subsolver without changing the global
algorithm:

```python
result = m.solve(solver="amp", milp_solver="gurobi", rel_gap=1e-4)
```

This does not translate general nonlinear expressions into Gurobi nonlinear
constraints; discopt still builds and certifies the global MINLP relaxation.

A worked end-to-end example with a non-trivially nonconvex model and the
tuning knobs above is in `docs/notebooks/amp_global_minlp.ipynb`.

### AMP Test Suites

Routine AMP development uses a fast default regression battery. The fast
environment uses solver-independent checks plus MILP relaxations on the in-house
backends, and excludes optional cyipopt, longer Alpine, MINLPTests, and
incidence-style AMP benchmark coverage. AMP and PR-fast Make targets run pytest
through `scripts/run_memory_capped_pytest.sh`, which applies a 32 GB
address-space cap with `prlimit` when available. Override with
`PYTEST_MEMORY_LIMIT_MB=...`, or set `PYTEST_MEMORY_LIMIT_MB=0` to disable the
cap. The broad `make test-quick` dev-loop target remains uncapped and excludes
`memory_heavy` tests.

```bash
make test-amp-fast
```

Alpine-reference, MINLPTests, cyipopt, and incidence-style AMP checks are
opt-in because they can require optional solvers and longer solve budgets:

```bash
# Uses a fresh .venv and pixi-provided solver libraries rather than a local Python env.
pixi exec -s python=3.12 -s ipopt -s pkg-config -s c-compiler -s cxx-compiler -s gfortran -- \
  uv venv --allow-existing .venv
source .venv/bin/activate
uv pip install maturin pytest pytest-timeout numpy scipy jax jaxlib cyipopt
uv pip install -e ".[dev,ipopt]"
maturin develop
make test-amp-integration
```

For WSL or memory-constrained machines, keep PR-fast AMP/JAX runs capped and
use a bounded xdist worker count rather than `-n auto`. For the single-process
AMP integration suite, disable the virtual-address cap to avoid XLA
`std::bad_alloc` aborts from address-space reservations:

```bash
PYTEST_MEMORY_LIMIT_MB=32768 PYTEST_XDIST_WORKERS=2 make test
PYTEST_MEMORY_LIMIT_MB=0 make test-amp-integration
```

WSL users should also set explicit memory and swap limits in `.wslconfig` so a
single uncapped compile-heavy test cannot restart the host session. A stricter
12 GB cap is useful for reproducing memory pressure, but the JAX/XLA CPU stack
used by the relaxation layer can reserve more than 12 GB of virtual address
space during AMP runs; use the `memory_heavy` marker selection when running with
tighter caps.

The full Python test suite remains available with `make test-all`.

## Plugins

discopt keeps its core lean and ships domain-specific application builders and
teaching tools as separate **plugin packages**. Each is a PEP 420 namespace
package: once installed, its modules import under `discopt.<name>` unchanged,
and any CLI verbs it registers (through the `"discopt.cli"` entry-point group)
become available as `discopt <subcommand>`. Some are on PyPI; the rest install
directly from the repository.

| Plugin | Install | Provides |
|---|---|---|
| **[discopt-doe](https://github.com/jkitchin/discopt-doe)** | `pip install discopt-doe` | Model-based **design of experiments** — D/A/E-optimality, identifiability, model discrimination — as a `discopt doe ...` CLI loop (templates/new/status/fit/extend/gui) around an `.xlsx` workbook, with an optional Streamlit GUI. |
| **[discopt-aggregation](https://github.com/jkitchin/discopt-aggregation)** | `pip install discopt-aggregation` | **Variable aggregation** (reduced-space presolve): substitutes variables defined by equality constraints to yield a smaller reduced-space formulation, then recovers them from the solution ([Naik et al., arXiv:2502.13869](https://arxiv.org/abs/2502.13869)). Exposes `aggregate`/`solve` under `discopt.aggregation`. |
| **[discopt-apps](https://github.com/jkitchin/discopt-apps)** | `pip install "git+https://github.com/jkitchin/discopt-apps.git"` | **Application builders** for the modeling language: AC optimal power flow (`discopt.opf`) and the pooling problem in pq-formulation (`discopt.pooling`). Both moved out of the core package. |
| **[discopt-course](https://github.com/jkitchin/discopt-course)** | `pip install "git+https://github.com/jkitchin/discopt-course.git"` | An **optimization course** plus an interactive `discopt tutor ...` CLI (`discopt.course`) that walks through modeling and solving exercises. |

```bash
# Example: add the design-of-experiments plugin
pip install discopt-doe
discopt doe --help          # the plugin's verbs are now under the `discopt` CLI
```

Dependent packages are tracked in
[`.github/dependents.yml`](.github/dependents.yml); each discopt release
automatically re-runs their CI and opens a review issue so breakage surfaces
early (see [docs/dev/dependents.md](docs/dev/dependents.md)).

**Writing a plugin?** You can have discopt automatically exercise your package
against every new core release. Ask to be added to
[`.github/dependents.yml`](.github/dependents.yml), and copy
[`.github/dependent-ci-template.yml`](.github/dependent-ci-template.yml) into
your repo as `.github/workflows/discopt-integration.yml` — it listens for the
`discopt-updated` dispatch and runs your tests against discopt `main` (with a
weekly fallback), so you find out immediately if a discopt release breaks you.
Details in [docs/dev/dependents.md](docs/dev/dependents.md).

## Command-Line Interface

After installation, the `discopt` command is available on your PATH:

```bash
discopt about            # Version and installation info
discopt test             # Smoke-test the install
discopt solve model.nl   # Solve a .nl model (warm-routed through the solve daemon)
discopt report model.nl  # Solve and say what came of it (--explain: and why)
discopt review model.nl  # Name the structure of a model, without a solve
discopt convert in.gms out.nl
discopt upgrade-model m.dopt   # Rewrite a saved model at the current format (--check: dry run)
discopt daemon status    # Control the warm solve daemon (serve/stop/kill/status)
discopt gams-register    # Register discopt as a GAMS solver
discopt gams-daemon      # Control the warm GAMS solver daemon
discopt gams-verify      # Run the packaged .gms corpus through GAMS with solver=discopt
discopt install-skills   # Install Claude Code slash commands and agents
discopt mcp              # Serve discopt to MCP clients such as Claude Desktop
```

`discopt solve` accepts the usual solve controls as flags (`--profile`,
`--time-limit`, `--gap`, `--threads`, `--solver`, `--rlt`, `--tuning`,
`--json`, `--sol`). [docs/mcp.md](docs/mcp.md) has the MCP server.

External packages can add subcommands through the `"discopt.cli"` entry-point
group (see the protocol notes in `python/discopt/cli.py`). For example, the
[discopt-doe](https://github.com/jkitchin/discopt-doe) plugin
(`pip install discopt-doe`) adds
`discopt doe ...` — a model-based design-of-experiments loop
(templates/new/status/fit/extend/gui) around an `.xlsx` workbook, with an
optional Streamlit GUI. See [Plugins](#plugins) above for the full list.

A separate `discopt-dev` script ships developer-only commands used from inside
a discopt source checkout (literature scanner, adversary tester, the arXiv /
OpenAlex search helpers and the report writer they call):

```bash
# Search arXiv for recent papers
discopt-dev search-arxiv 'all:"spatial branch and bound"' --max-results 10 --start-date 2026-01-01

# Search OpenAlex
discopt-dev search-openalex "McCormick relaxation" --from-date 2026-01-01 --to-date 2026-03-31

# Write a report from stdin
echo "report content" | discopt-dev write-report reports/output.md
```

All `discopt-dev` search subcommands output structured JSON. `discopt-dev
lit-scan` drives them through a `/discoptbot` Claude Code slash command to find
and summarize relevant new papers; that command and `/adversary` are dev-only and
are deliberately never shipped by `discopt install-skills`, so `lit-scan` works
only where a `.claude/commands/discoptbot.md` is present in the source tree.

### Without Python

`discopt-solver` is the same Rust solver as a program of its own, for files. It has no
Python to start, which is most of the time `discopt solve` takes on a small model:

```bash
cargo install --path crates/discopt-solver    # Rust 1.89 or newer; no Python needed

discopt-solver model.nl time_limit=60 rel_gap=1e-6    # .nl, .mps or .lp
discopt-solver -f model.nl -s my.set -l run.log -q    # flags as those of scip
discopt-solver --help                                 # all flags and settings
```

`discopt-solver stub -AMPL` writes `stub.sol`, AMPL's protocol for solvers, so Pyomo can
call it: `SolverFactory("asl:discopt-solver")`.

`discopt-solver model.nl --debug` opens its debugger: step through the search, see the tree and
the bounds, and ask `diagnose` what holds a slow solve back. `--trace` and `--view run.html` keep a
solve to look at later ([docs/debugger.md](docs/debugger.md)).

It always uses the Rust solver. `discopt solve` begins with it too, and goes on with other methods
of the Python package where it gives no answer. The page of the command, with a first run, its
settings and its exit codes, is [docs/discopt_solver.md](docs/discopt_solver.md).

From Rust, use the crate `discopt-solver` ([its README](crates/discopt-solver/README.md)), or write
the model with [oximo](https://crates.io/crates/oximo) and solve it with
[`oximo-discopt`](crates/oximo-discopt/README.md).

## Documentation

Tutorial notebooks are available in `docs/notebooks/`:

- **Quickstart**, **Modeling Guide**, **Sets and Indexing** -- basic modeling and solving
- **Problem-class tutorials** -- LP, QP, MILP, MIQP, MINLP, GDP, DAE, robust, multi-objective, complementarity/MPEC, bilevel, stochastic, pooling, geometric programming
- **Solver backends** -- OA, MIP-NLP, Benders, GBD, Lagrangian, Dantzig-Wolfe, the decomposition advisor, AMP global MINLP, DIRECT and surrogate DFO, POUNCE, cyipopt, and solver selection
- **Advanced Features** -- relaxations, presolve, bound tightening, cutting planes, convexity detection, symbolic envelopes, primal heuristics, IIS/conflict analysis, callbacks, warm starts, the debugger, export formats
- **Global Optimization** -- which problems discopt can and can't certify as global
- **Applications** -- neural network embedding, neural DAEs, AC OPF, decision-focused learning, parameter estimation
- **Appendix** -- solver comparison, the GAMS solver link, references

Full documentation is built with Jupyter Book: `jupyter-book build docs/`

## Related projects

discopt is not the only tool in any of these spaces, and for several of them it
is the newer one. This section is here so you can tell quickly whether discopt
is the right fit or whether one of these is -- and, where discopt overlaps with
an established package, what the difference actually is.

**Design of experiments and parameter estimation.** discopt does
weighted-least-squares estimation with exact Fisher-information Jacobians in the
core, and model-based DoE (D/A/E-optimality, identifiability, estimability,
model discrimination) in the [discopt-doe](https://github.com/jkitchin/discopt-doe)
plugin.

| Project | What it does |
|---|---|
| [**Pyomo.DoE**](https://pyomo.readthedocs.io/en/stable/explanation/analysis/doe/doe.html) | Model-based DoE for Pyomo models: builds the FIM from model sensitivities and optimizes A/D/E-optimality, including for dynamic (Pyomo.DAE) models. The closest analogue to `discopt.doe`; if your model is already in Pyomo, start here. |
| [**pydex**](https://github.com/salvadorgarciamunoz/pydex) | Optimal experiment design over a candidate grid: D/A/E/V-optimal, CVaR and pseudo-Bayesian criteria, continuous or apportioned to exact designs. It takes a *simulator* -- any Python function, a scipy ODE integration, or a Pyomo.DAE model -- and gets sensitivities by finite differences or the implicit function theorem, so it applies where there is no closed-form algebraic response. The OED problem itself is formulated in Pyomo, so any Pyomo-accessible solver can solve it. (This is [salvadorgarciamunoz/pydex](https://github.com/salvadorgarciamunoz/pydex), a fork of [the original](https://github.com/KennedyPutraKusumo/pydex) by Kusumo et al.) |
| [**Pyomo parmest**](https://pyomo.readthedocs.io/en/stable/explanation/analysis/parmest/index.html) | Parameter estimation for Pyomo models with bootstrap and likelihood-ratio confidence regions. |

**Open-source solvers.** These are what discopt is validated and benchmarked against; see
[Benchmarks](#benchmarks) above, and
[discopt_benchmarks/GEKKO_BENCH.md](discopt_benchmarks/GEKKO_BENCH.md) for SCIP and the solvers
of GEKKO on 1,225 MINLPLib models.

| Project | Notes |
|---|---|
| [**SCIP**](https://github.com/scipopt/scip) | Open-source (Apache-2.0) constraint-integer programming with spatial B&B. It reads `.nl` directly, so it is the one external global solver that runs inside discopt's own benchmark harness. Several of discopt's MINLP primal heuristics, its symmetry reductions and its dual-proof analysis are derived from SCIP 10.0.2; see [Third-party code](#third-party-code). |
| [**HiGHS**](https://github.com/ERGO-Code/HiGHS) | High-performance LP/MIP/QP. discopt uses it as the fallback for models it classifies as *pure* LP/MILP when its Rust engine gives no answer (or as the engine outright with `DISCOPT_LP_ENGINE=highs`), and verifies the certificate itself; its own Rust simplex drives the MINLP node LPs. Much of discopt's Rust MILP engine (LU factorization, presolve, cut separators, search, heuristics) is translated from or derived from HiGHS; see [Third-party code](#third-party-code). |
| [**Couenne**](https://github.com/coin-or/Couenne) | COIN-OR's spatial branch-and-bound global solver for nonconvex MINLPs, built on factorable reformulation and McCormick envelopes -- the same relaxation machinery discopt's `_relax/` layer implements. |
| [**Alpine.jl**](https://github.com/lanl-ansi/Alpine.jl) | Julia/JuMP global solver built on adaptive multivariate partitioning -- the same AMP idea behind discopt's `solver="amp"`. |
| [**EAGO.jl**](https://github.com/PSORLab/EAGO.jl) | Julia global and robust optimization with McCormick relaxations and an extensible B&B. |
| [**GEKKO**](https://github.com/BYU-PRISM/GEKKO) | Python package (MIT) for optimization and dynamic systems, with its own solvers in the wheel: **EOPT** (LP to MINLP, built on the open-source [GEKKO-RS](https://github.com/abe-mart/gekko-rust), MIT or Apache-2.0), **CPOPT** (LP to MINLP, fast local solutions), **APOPT** and **BPOPT**, next to an Ipopt build. All are free to use, but not all are open source: CPOPT, APOPT and BPOPT come as compiled binaries, and [GEKKO's paper](https://doi.org/10.3390/pr6080106) (2018) says that its back end is not open source. |

**Commercial global solver.**

| Project | Notes |
|---|---|
| [**BARON**](https://minlp.com/baron-solver) | The reference commercial global MINLP solver, and the one discopt's standard head-to-head panel compares against (run through GAMS, since the AMPL binary ships demo-licensed). |

**NLP and automatic differentiation.**

| Project | Notes |
|---|---|
| [**POUNCE**](https://github.com/jkitchin/pounce) | Pure-Rust port of Ipopt, and discopt's default NLP solver and AD tape. Usable standalone. |
| [**Ipopt**](https://github.com/coin-or/Ipopt) / [**cyipopt**](https://github.com/mechmotum/cyipopt) | The interior-point NLP solver POUNCE ports, and its Python bindings -- available in discopt as `nlp_solver="cyipopt"`. |
| [**CasADi**](https://github.com/casadi/casadi) | Symbolic framework for numeric optimization with forward/reverse AD and C-code generation. Overlaps discopt's modeling and DAE layers; it is a framework for building solvers rather than a global MINLP solver itself. |

**Modeling layers.** discopt has its own algebraic modeling API, but it does not
require you to switch to it.

| Project | Notes |
|---|---|
| [**Pyomo**](https://github.com/Pyomo/pyomo) | discopt registers itself as a Pyomo solver -- `SolverFactory("discopt")` after `pip install discopt[pyomo]`. See [docs/notebooks/pyomo_solver.ipynb](docs/notebooks/pyomo_solver.ipynb). |
| [**JuMP**](https://github.com/jump-dev/JuMP.jl) | The Julia modeling layer; the front end for Alpine.jl and EAGO.jl above. |
| [**CVXPY**](https://github.com/cvxpy/cvxpy) | Disciplined convex programming. If your problem is DCP-compliant and has no integers, CVXPY is the more direct route. |

**Machine-learning surrogates in optimization.** discopt's `discopt.ml` is
explicitly inspired by OMLT, and adds a *trainable* regime in which surrogate
weights are decision variables fit simultaneously with a physics model.

| Project | Notes |
|---|---|
| [**OMLT**](https://github.com/cog-imperial/OMLT) | Embeds trained neural networks and gradient-boosted trees into Pyomo models (big-M, full-space, reduced-space, and ONNX import). |
| [**gurobi-machinelearning**](https://github.com/Gurobi/gurobi-machinelearning) | The same idea against Gurobi, with scikit-learn, Keras and PyTorch readers. |

**Benchmark libraries.**

| Project | Notes |
|---|---|
| [**MINLPLib**](https://www.minlplib.org/) | The MINLP instance library and its reference optima. discopt reads its `.nl` and `.gms` files directly and uses `minlplib.solu` as the correctness oracle. |
| [**QPLIB**](https://qplib.zib.de/) | 453 quadratic instances (390 nonconvex), read natively by `discopt.interfaces.qplib`. Unlike MINLPLib it ships reference solution *vectors*, so an incumbent can be feasibility-verified directly. |

## Development History

See [ROADMAP.md](ROADMAP.md) for the full development roadmap and task history.

## Third-party code

discopt translates selected algorithms from other open-source solvers into Rust (or
Python) instead of linking them, and credits each one:

- **[HiGHS](https://github.com/ERGO-Code/HiGHS)** (MIT): the default LU factorization,
  the MILP and LP presolves, the MILP cut separators and pool, the MILP search,
  branching and primal heuristics, Feasibility Jump, the LP and MPS readers, and parts
  of the primal and dual simplex.
- **[SCIP](https://github.com/scipopt/scip)** 10.0.2 (Apache-2.0): NLP diving, the
  MPEC heuristic, constraint-consensus multistart, orbital and orbitopal symmetry
  reduction, and dual-proof analysis; the linear-shift repair and Undercover are
  written from SCIP's description and the published method.
- **[pdqsort](https://github.com/orlp/pdqsort)** (zlib), as vendored by HiGHS.

Each derived file names its source, copyright and license in its header.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists them with the license texts and
ships in every sdist and wheel.

## License

[Eclipse Public License 2.0 (EPL-2.0)](LICENSE); third-party parts as above.
