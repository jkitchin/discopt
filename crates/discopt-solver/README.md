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

- Expressions of `+ - * /`, powers (a variable exponent needs a base that is not
  negative), `min`, `max`, `abs`, `sign`, exponentials, logarithms, roots, the
  trigonometric and hyperbolic functions and their inverses, `erf`, `sigmoid`,
  `softplus`, the signed power `sign(t) |t|^p` (`signed_pow`, `cbrt`), the normal
  distribution function with its lower tail (`norm_cdf`, `log_norm_cdf`), entropies (`xlogx`,
  `entropy`, `centropy`), the angle `atan2` where the bounds and rows keep it off its jump, and
  functions of your own (`Function`, `Operator`).
  A certificate is then only as good as the range and the estimators you give:
  run `check_operator` on them in your tests. `refusal` tells without a solve whether an
  angle or a variable exponent can leave its part of the domain.
- Arrays of variables, numbers and expressions (`Array`, `add_vars`, `add_constraints`) with
  entrywise operators, broadcasting, `matmul`, `dot`, `sum` and `norm`.
- Indicator constraints and either-or constraints over any expression, nested too, SOS
  constraints of type 1 and 2, semi-continuous variables, complementarity, second-order cones
  (`add_norm`, `add_rotated_norm`).
- Logic over 0/1 variables (`Formula`, `add_logic`), which can be names of cases, and
  piecewise linear functions (`add_piecewise`).
- Disjunctions as big-M rows, as a hull or in between (option `disjunctions`), merged
  (`combine_disjunctions`), or solved over their cases without such rows: by branch and
  bound (`solve_cases`), with a master problem (`solve_logic_oa`), or by a quick search for a
  good point (`solve_case_search`, `solve_choice_search`).
- Bounds, types, coefficients, sides, variables and constraints can change between solves.
- Start points, limits, gaps, a seed, an interrupt flag, a log callback, and every option
  of the NLP solver by name.
- The bound is valid however a solve ends, and each point is checked on the model itself.
- Multipliers and reduced costs (`multipliers`), constraints written only once a point
  breaks them (`solve_with`, or `solve_separated` inside the tree), how the solution moves
  with a side or a bound (`sensitivity`), the best few solutions (`solve_pool`), a local solve that
  claims nothing (`solve_local`), and a smallest set of constraints that has no solution
  (`infeasible_subsystem`).
- A whole LP, MILP or QP from sparse arrays (`Model::from_arrays`), a block of rows in the same form
  (`add_rows`), and the model that presolve leaves, as arrays again (`presolve`).
- For a linear program, its basis out and in (`solve_lp`, `set_basis`), the rays that prove it unbounded
  or infeasible, the rows and columns of its tableau (`Tableau`), and how far each cost, bound and side
  can go before the basis changes (`Ranging`).
- Several objectives by priority and weight, each with a tolerance (`solve_objectives`).
- Benders, Dantzig-Wolfe and Lagrangian decomposition with valid bounds, outer approximation
  over several trees for convex models (`solve_outer_approximation`) and as a search for
  points of any model (`solve_outer_point`), and two searches for functions known by values
  only (`solve_direct`, `solve_surrogate`).
- Bounds from one relaxation of the products of variables (`solve_relaxation`): Shor's or a linear
  one with products of rows. They can settle a nonconvex model without a search, power flow
  among them. The option `relaxation` tries one before each solve.
- Polynomials over 0/1 variables without constraints (QUBO, max-cut, spin glasses and higher
  degrees) solved exactly and in whole numbers where their structure allows it: by eliminating
  the variables where few of them meet at a time, and by fixing signs where nearly all meet
  and there are at most 64. Where it does not, they start from a good point.
- Phase equilibrium, and other models made of functions without a scale of their own, by the
  tangent plane criterion: the balances are priced at the multipliers of the best point, and
  each phase is searched on the faces of its box only.
- Power flow in networks, also in polar coordinates and with lines that can be switched, by
  semidefinite relaxations with proved bounds, in a tree over the switches.
- Equations with a convex side each, as in models of growth with production functions: a proof by
  the multipliers of the best point and no search, where the objective presses on those sides.
- MPS, CPLEX-LP and `.nl` files as a model to edit (`ModelFile`), and `.nl` files solved
  as they are (`solve_nl`), with complementarity constraints, SOS sets, logical constraints
  (and, or, not, implication, counts, all different), `if` and the remainder. Functions that a
  `.nl` file imports are given by the caller (`ModelFile::read_with`).

Models written with the modeling library [oximo](https://crates.io/crates/oximo) go through
[`oximo-discopt`](https://github.com/jkitchin/discopt/tree/main/crates/oximo-discopt).

## Command line

`cargo install --path crates/discopt-solver` puts the command `discopt-solver` on your path:

```text
discopt-solver model.nl time_limit=60 rel_gap=1e-6    a .nl, .mps or .lp file
discopt-solver -f model.nl -s my.set -l run.log -q    flags as those of scip
discopt-solver stub -AMPL                             AMPL's protocol, as Pyomo calls it: writes stub.sol
```

The settings are the options of `Model::set_option`. `discopt-solver --help` lists those for a file,
and the documentation of `Model::set_option` lists all; the command takes them all.

## Debugger

```text
discopt-solver model.nl --debug                       step through the search, with a prompt
discopt-solver model.nl --trace r.jsonl --view r.html keep the solve, and draw it as a page
discopt-solver --replay r.jsonl                       look at it again
discopt-solver model.nl --debug-json                  the same for a program or an agent
```

`diagnose` says what holds a solve back, `viz` draws the tree, the bounds and the relaxations, and
`help` lists the other commands. A solve under it has the same nodes, value and bound as without.
From Rust it is `debug::solve`. [All of it](https://github.com/jkitchin/discopt/blob/main/docs/debugger.md).

## Bounds

A variable needs no bounds. Give them where you know them: without any, the search has to
bound the box itself from the best point it finds, and may end without a proof.

The search is that of [discopt](https://github.com/jkitchin/discopt)
(`discopt-core`); [POUNCE](https://crates.io/crates/pounce-rs) finds the feasible points of
nonlinear models. EPL-2.0. Needs Rust 1.89.
