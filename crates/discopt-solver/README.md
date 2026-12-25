# discopt-solver

Solves LP, MILP, NLP and MINLP models to a proven global optimum, convex or not, from
Rust: no Python, no C or Fortran library, no system BLAS or LAPACK. It builds for Linux,
macOS, Windows and `wasm32-wasip1`.

```rust
use discopt_solver::{Model, ObjectiveSense, SolveStatus, VarType};

let mut m = Model::new();
let x = m.add_var(VarType::Continuous, 0.0, 4.0)?;
let n = m.add_var(VarType::Integer, 0.0, 3.0)?;
m.add_constraint(f64::NEG_INFINITY, x * n, 5.0)?;
m.set_objective(ObjectiveSense::Maximize, x + 2.0 * n)?;
let s = m.solve()?;
assert_eq!(s.status, SolveStatus::Optimal);
assert_eq!(s.value(n)?, 3.0); // with x = 5/3
# Ok::<(), discopt_solver::ModelError>(())
```

- Expressions of `+ - * /`, constant powers, `exp`, `log`, `sqrt`, `sin`, `cos`, `tanh`,
  `erf` and `abs`, and functions of your own (`Function`, `Operator`).
  A certificate is then only as good as the range and the estimators you give:
  run `check_operator` on them in your tests.
- Indicator constraints, and SOS constraints of type 1 and 2.
- Bounds, types, coefficients, sides, variables and constraints can change between solves.
- Start points, limits, gaps, a seed, an interrupt flag, a log callback, and every option
  of the NLP solver by name.
- The bound is valid however a solve ends, and each point is checked on the model itself.

A variable that is a factor of a product needs finite bounds, given or implied by the
constraints; a model without them is refused with the reason.

The search is that of [discopt](https://github.com/jkitchin/discopt)
(`discopt-core`); [POUNCE](https://crates.io/crates/pounce-rs) finds the feasible points of
nonlinear models. EPL-2.0. Needs Rust 1.88.
