# Rust models with oximo

[oximo](https://crates.io/crates/oximo) is a modeling library for Rust, much as JuMP is for Julia:
variables, constraints and objectives are written with macros, and a backend solves them.
`oximo-discopt` makes discopt's Rust solver one of those backends. It takes LP, MILP, NLP and
MINLP models, convex or not, and proves the global optimum. There is no Python in it and no
library to install.

The crate is in the discopt repository and not on crates.io:

```toml
[dependencies]
oximo-core = "0.9"
oximo-solver = "0.9"
oximo-discopt = { git = "https://github.com/jkitchin/discopt" }
```

## A first model

Haverly's pooling problem {cite:p}`Haverly1978` multiplies a quality by a flow, which makes it
nonconvex. A local solver can stop at a profit of 0 or 100. The best is 400, and the bound proves it.

```{literalinclude} ../crates/oximo-discopt/examples/pooling.rs
:language: rust
:start-at: fn main
:end-before: "#[test]"
```

```text
profit 400.00, and no plan makes more than 400.00
```

`r.termination` is `Optimal` only with a proof: `r.best_bound` is within the gap of
`r.objective()`, 1e-4 relative or 1e-6 absolute unless you set `rel_gap` or `abs_gap`. When a limit
ends the solve, the result has the best point so far and a bound that is valid all the same.

## What it takes

| oximo | with this backend |
|---|---|
| linear, quadratic and nonlinear constraints and objectives | yes |
| integer, binary, semi-continuous and semi-integer variables | yes |
| second-order cones, SOS1 and SOS2, indicator constraints | yes |
| disjunctions (`oximo-gdp`) | by oximo's big-M or hull reformulation |
| smooth functions, `abs`, `min`, `max`, `signpow`, `normcdf`, `centropy` | yes |
| `a^b` with a variable `b` | where `a` is proven not to be negative |
| `atan2(y, x)`, which jumps where `y = 0` and `x < 0` | where `x > 0` or a sign of `y` is proven |
| complementarity | oximo has no constraint for it; see below |
| `floor`, `ceil`, `trunc`, `round`, `fract`, `%` | refused |
| positive semidefinite constraints | refused |

A model with something that is refused gives an error that names it. Nothing is approximated.
`Discopt::new().validate_model(&m, &opts)` tells without a solve. What is to be proven follows
from the bounds of the variables and the constraints.

## Choices: disjunctions

Which of two reactors to build: each has its own conversion and cost, and only the constraints of
the one that is built hold. {doc}`disjunction_semantics` says what a
disjunction means.

```{literalinclude} ../crates/oximo-discopt/examples/disjunction.rs
:language: rust
:start-at: "let first = disjunct!"
:end-before: "let cost ="
:dedent: 4
```

## Complementarity

oximo has no constraint for `0 <= x`, `0 <= y`, `x y = 0`. Write the rest of the model in oximo,
translate it, and add the condition to the solver's own model. Here a follower answers a leader:
its quantity is 0 or its marginal profit is. {doc}`complementarity_semantics` has more on such
models.

```{literalinclude} ../crates/oximo-discopt/examples/complementarity.rs
:language: rust
:start-at: fn main
:end-before: "#[test]"
```

`translate` also opens up what else the solver has and oximo has no words for: decompositions,
sensitivities, lazy constraints and the debugger ({doc}`debugger`).

## Solving again

`Discopt::new().persistent()` keeps the solver's model between solves. A changed parameter, bound,
coefficient or side is made on that model, and the next solve starts from the last solution.

```{literalinclude} ../crates/oximo-discopt/examples/what_if.rs
:language: rust
:start-at: "let mut kept"
:end-before: "// More hours"
:dedent: 4
```

## Prices and more than one solution

A model without integers has duals by default: `dual_of(constraint)` is what one more unit of its
side is worth. With integers ask for them by `.duals(true)`; they are those of the problem with
every choice fixed as in the solution. `.solutions(5)` gives the five best points, each with
another choice of the integers.

```{literalinclude} ../crates/oximo-discopt/examples/prices_and_pool.rs
:language: rust
:start-at: "/// Two products"
:end-before: "/// A knapsack"
```

## Why there is no solution

`compute_iis` gives constraints and variable bounds that contradict each other, and that do not once
any one of them is left out.

```text
irreducible infeasible subsystem (4 members)

constraints (1)
  volume

variable bounds (3)
  radius (lower bound)
  radius (upper bound)
  height (upper bound)
```

## Why a solve does not end

`translate` gives the solver's own model, and `native::debug::solve` solves that one with the
{doc}`debugger <debugger>`. Here it only writes a trace, and `diagnose` says afterwards what held
the search back: a cube of a difference whose variables have no bounds.

```{literalinclude} ../crates/oximo-discopt/examples/stuck.rs
:language: rust
:start-at: "// The debugger takes"
:end-before: "std::fs::remove_file"
:dedent: 4
```

With the Python package, `discopt report run.jsonl --explain` makes a readable page of the same
trace ({doc}`strategy`). Two bounds that follow from the model itself end this search at once; the
example derives them.

## Options

```rust
let opts = DiscoptOptions::default()
    .time_limit(Duration::from_secs(60)) // for all of the call, pool and duals too
    .threads(4)
    .rel_gap(1e-6)
    .solutions(5)
    .param("nlp.max_iter", 200.0);       // any option of the solver
```

## Run the examples

They are in
[`crates/oximo-discopt/examples`](https://github.com/jkitchin/discopt/tree/main/crates/oximo-discopt/examples),
and each checks its own answer:

```bash
git clone https://github.com/jkitchin/discopt && cd discopt
cargo run --release -p oximo-discopt --example pooling
```

| Example | Shows |
|---|---|
| `pooling` | a nonconvex model and its proof |
| `disjunction` | a choice between two units, by `oximo-gdp` |
| `complementarity` | a condition oximo has no constraint for |
| `what_if` | one model solved again with other data |
| `prices_and_pool` | duals, and the five best solutions |
| `infeasible` | which constraints contradict each other |
| `stuck` | a search that does not end, and what it lacks |

The crate's
[README](https://github.com/jkitchin/discopt/blob/main/crates/oximo-discopt/README.md) has the
details of each part.
