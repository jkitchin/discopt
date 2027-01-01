# oximo-discopt

[discopt](https://github.com/jkitchin/discopt)'s Rust solver as a backend of the modeling
library [oximo](https://crates.io/crates/oximo): LP, MILP, NLP and MINLP models, convex or
not, to a proven global optimum. All of it is Rust; there is no library to install.

```rust
use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_solver::Solver;

let m = Model::untyped("pooling");
variable!(m, 0.0 <= x <= 4.0);
variable!(m, 0 <= n <= 3, Int);
constraint!(m, cap, x * n <= 5.0);
objective!(m, Max, x + 2.0 * n);

let r = Discopt::new().solve(&m, &DiscoptOptions::default())?;
assert!((r.objective().unwrap() - 23.0 / 3.0).abs() < 1e-3); // n = 3, x = 5/3
assert!(r.best_bound.unwrap() >= r.objective().unwrap()); // nothing is better than this
# Ok::<(), oximo_solver::SolverError>(())
```

The crate is not on crates.io. In a `Cargo.toml`:

```toml
oximo-core = "0.9"
oximo-solver = "0.9"
oximo-discopt = { git = "https://github.com/jkitchin/discopt" }
```

## What it takes

| oximo | here |
|---|---|
| Linear, quadratic and nonlinear rows and objectives, `lo <= body <= hi` | yes |
| Integer, binary, semi-continuous and semi-integer variables | yes |
| Second-order cones, standard and rotated | yes |
| SOS1 and SOS2, indicator constraints | yes |
| Disjunctions (`oximo-gdp`) | by oximo's own reformulations |
| All smooth functions, `abs`, `min`, `max`, `signpow`, `normcdf`, `centropy` | yes |
| `a^b` with a variable `b` | where `a` is proven not to be negative |
| `atan2(y, x)`, which jumps where `y = 0` and `x < 0` | where `x > 0` or a sign of `y` is proven |
| `floor`, `ceil`, `trunc`, `round`, `fract`, `%` | refused |
| Positive semidefinite constraints | refused |

A model with something else in it is an error that names it, before any solve:
`Discopt::new().validate_model(&m, &opts)` says the same without one. Nothing is approximated.
What is to be proven follows from the bounds of the variables and the rows.

- **Semi-variables** are 0 or in `[max(threshold, lower), upper]`. A fixed one has its value,
  0 included.
- **Indicators and ordered sets** need no big-M from you. Where a row has no finite bound
  the solver branches on the switch or the set instead, which is slower.
- **The value of a function** is that of its exact argument. `log 0` and `1 / 0` have none, so
  a point with one is not feasible.

`examples/` has seven models that say more, from a pooling problem to the prices of a plan:
`cargo run -p oximo-discopt --example pooling`. The page
[Rust models with oximo](../../docs/oximo.md) goes through them.

## The answer

`termination` is `Optimal` only with a proof: `best_bound` is within the gap of `objective`, 1e-4
relative or 1e-6 absolute by default. After a limit there are the best point found and a
bound that is valid all the same. It is `Feasible` too where rounding inside of the objective,
as next to `log(0)`, leaves more than the gap; `raw_log` says so then. Every point has been checked on the model as written, with
rows within 1e-6 of their scale.

```rust
# use oximo_discopt::DiscoptOptions;
use oximo_solver::UniversalOptionsExt;
use std::time::Duration;

let opts = DiscoptOptions::default()
    .time_limit(Duration::from_secs(60)) // for all of the call, pool and duals too
    .threads(4)
    .rel_gap(1e-6)
    .solutions(5)                        // the five best, each with another choice of integers
    .param("nlp.max_iter", 200.0);       // any option of `discopt_solver::Model::set_option`
```

**Duals.** `dual` and `reduced_costs` are the rates of the objective per unit of a side or a
bound, in the model's own sense; cones have dual vectors in `soc_dual`. A model without
choices has them by default. For one with integers, sets or indicators ask with
`.duals(true)`: they are those of the problem with every choice fixed as in the solution.
Where the solution has no multipliers, as `min sqrt(x)` at 0, there are none and `raw_log`
says so. A nonlinear row with two sides is two constraints of oximo, each with its own dual.

## Solving again

`Discopt::new().persistent()` keeps the solver's model between solves. A changed bound,
parameter, coefficient or side, or a constraint switched on or off, is made on that model,
and a solve starts from the last solution, or from the variables' initial values if one of those
was changed since. `build_count` and `reuse_count` tell how often it
was built and kept.

```rust
use oximo_core::prelude::*;
use oximo_discopt::{Discopt, DiscoptOptions};
use oximo_solver::{PersistentSolver, Solver};

let m = Model::untyped("again");
variable!(m, 0.0 <= x <= 10.0);
param!(m, price = 2.0);
objective!(m, Max, price * x - x.powf(2.0));
let mut kept = Discopt::new().persistent();
let opts = DiscoptOptions::default();
assert!((kept.solve(&m, &opts)?.objective().unwrap() - 1.0).abs() < 1e-3);
price.set_param_value(6.0).unwrap();
assert!((kept.solve(&m, &opts)?.objective().unwrap() - 9.0).abs() < 1e-3);
assert_eq!((kept.build_count(), kept.reuse_count()), (1, 1));
# Ok::<(), oximo_solver::SolverError>(())
```

## Why there is no solution

`Discopt` implements `InfeasibilityDiagnosis`: `compute_iis` gives constraints and variable bounds
that have no solution together and do without any one of them. It takes a solve per
constraint, and is an error where a limit leaves one of them open.

## The rest of the solver

`Discopt::new().translate(&m)` gives the `discopt_solver::Model` and its variables and constraints
in oximo's order, for what oximo has no words for: complementarity, decompositions,
sensitivities, lazy constraints and the debugger. `oximo_discopt::native` is that crate.

```rust
use oximo_core::prelude::*;
use oximo_discopt::Discopt;

let m = Model::untyped("contact");
variable!(m, 0.0 <= gap <= 6.0);
variable!(m, 0.0 <= force <= 2.0);
constraint!(m, load, gap + 2.0 * force >= 5.0);
objective!(m, Min, gap + force);
let mut t = Discopt::new().translate(&m).unwrap();
assert!((t.model.solve().unwrap().objective.unwrap() - 3.0).abs() < 1e-6);
let (gap, force) = (t.variables[0], t.variables[1]);
// gap >= 0, force >= 0 and gap * force = 0.
t.model.add_complementarity(0.0, gap, f64::INFINITY, force).unwrap();
assert!((t.model.solve().unwrap().objective.unwrap() - 5.0).abs() < 1e-6);
```

## Tests

`cargo test -p oximo-discopt`. Random models against SCIP, HiGHS and sampled points are in
`discopt_benchmarks/scripts/oximo_fuzz`.
