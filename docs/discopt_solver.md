# The discopt-solver command

`discopt-solver` reads a model file and solves it to a proven global optimum. It is one program,
written in Rust. It starts no Python and needs no license file, no C or Fortran library and no BLAS
or LAPACK. If you know the `scip` command, you know most of it.

It takes LP, MILP, NLP and MINLP models, convex or not. A plain `Model.solve()` in Python begins
with the same solver for most models ({ref}`choosing-the-engine`). The command is the way to it from
a shell, from AMPL or Pyomo, and in a benchmark.

## Get it

Build it from a checkout of the repository, with Rust 1.89 or newer:

```bash
git clone https://github.com/jkitchin/discopt.git
cd discopt
cargo install --path crates/discopt-solver
```

The wheel from `pip install discopt` does not have this command. It has the solver itself, and these
use it without the command:

- `Model.solve()` for most models, and `Model.solve(solver="rust")` for this solver and no other
- `python -m discopt.debug model.nl`, its debugger

`discopt solve model.nl`, which the wheel does have, runs `Model.solve()` on a file. It has to start
Python or reach its daemon first, and goes on with other methods where the Rust solver gives no answer.

## A first run

`haverly.nl` is a small pooling problem. It is not convex, and it is in the checkout:

```text
$ discopt-solver python/tests/data/minlplib_nl/haverly.nl
discopt-solver 0.1.0: python/tests/data/minlplib_nl/haverly.nl
    0.00s  solving a model with 12 variables and 9 constraints
     time      nodes      open             bound              best       gap
    0.01s*        0         1                 -              -400         -
    0.02s         1         2       -2005.66192              -400     80.1%
    0.03s         2         3       -2005.66192              -400     80.1%
    0.04s         4         3         -1891.292              -400     78.9%
    0.04s         8         3       -834.537491              -400     52.1%
    0.04s        16         7       -547.937708              -400     27.0%
    0.05s        32         9       -406.906932              -400      1.7%
    0.06s  optimal objective -4.000000000e2 bound -4.000371072e2 nodes 63 time 0.063 s

status:    optimal
objective: -399.99999998245903
bound:     -400.0371072062668
gap:       0.0093%
nodes:     63
time:      0.063 s
solution:  (variables not 0)
  x0 = 0.00000000043538827274348293
  x1 = 100.00000000229704
  x2 = 1.000000000025059
  ...
```

- `best` is the value of the best solution so far. A `*` marks a row with a new one.
- `bound` is what is proved: no solution has a better value. `-` means that nothing is proved yet.
- `open` is the number of parts of the search space still to look at, and `gap` the distance between
  `best` and `bound`, relative to `best`.

The search ends when the gap is at most `rel_gap`, or the distance itself at most `abs_gap`. The screen
shows up to 20 variables that are not 0. `-w FILE` writes them all.

### The status

| Status | What it says |
|---|---|
| `optimal` | the solution is feasible, and within the gap of the global optimum |
| `infeasible` | no point meets all constraints |
| `unbounded`, `infeasible_or_unbounded` | the objective improves without end, or would if there were a feasible point; only for linear models |
| `time_limit`, `node_limit`, `interrupted` | the search was ended early |
| `unresolved` | nothing was left that could be split and the gap is still open, or the best point is past every bound the solver could prove: the model may have no least value |

Only the first three rows are proofs. In the others `bound` still holds, and `objective` is the best
solution that was found, if there is one.

A linear model is taken with the numbers as the machine has them. If its costs are a multiple of a
constraint but for the last digit, as `0.1 x + 0.2 y + 0.30000000000000004 z` and `x + 2 y + 3 z >= 5`
are, and its variables have no bounds, the objective can improve for ever by less than any tolerance.
Such a model is `unbounded`, where solvers that take a cost of `1e-17` for 0 say `optimal`. The command
and the Rust library give the solution those find with it, and `Model.solve()` in Python gives none.
Bounds on the variables give the model an optimum.

That is decided in exact arithmetic. Where thousands of rows tie, or some hundred that hang together, it
can be too much work, and an `optimal` of such a model holds up to rounding only. A line `warning:` says
so, in the `.sol` file too, `Outcome::warning` in the Rust library, and a `UserWarning` in Python.

## Model files

| Ending | Format | What it cannot say here |
|---|---|---|
| `.nl` | AMPL's, as text or binary, with complementarity constraints, SOS sets, logical constraints (`and`, `or`, `not`, `==>`, counts, `alldiff`), `if` and the remainder | functions without a valid relaxation, such as `floor` and `round`, and imported functions are refused; there are no names, so the variables are `x0`, `x1`, ... |
| `.lp` | CPLEX's LP format | the objective can be quadratic, the constraints not |
| `.mps` | free MPS format | linear only |

A condition of a `.nl` file may be a strict inequality between numbers that are not whole. Every
point of an answer then keeps it, and where the best value is only approached and never reached, as
in `min x` with `x > 1`, the status is `unresolved` with the best point found and a valid bound.
`discopt.modeling.from_nl` in Python reads files without conditions only.

An `.lp` file is easy to write by hand. This one has a product in its objective, so it is not convex:

```text
Minimize
  cost: - 2 x - 3 y + [ 2 x * y ] / 2
Subject To
  total: x + y <= 7
  diff: x - y >= -3
Bounds
  1 <= x <= 5
  1 <= y <= 5
End
```

```text
$ discopt-solver blend.lp -q
status:    optimal
objective: -9.999999997139023
bound:     -10.000000000113607
gap:       0.0000%
nodes:     1
time:      0.006 s
solution:  (variables not 0)
  x = 1.0000441805158335
  y = 4.000044180061294
```

From Python, `m.to_nl("model.nl")` writes the file for a model ({doc}`notebooks/export_formats`).

## Options and settings

The options are those of `scip` where it has one:

| Option | What it does |
|---|---|
| `-f FILE` | the model; the same as giving `FILE` alone |
| `-s FILE` | read settings from `FILE` |
| `-l FILE` | copy the output to `FILE`, the progress even with `-q` |
| `-w FILE` | write the solution to `FILE` |
| `-q` | no progress, only the result |
| `-r SEED` | the same as `random_seed=SEED` |
| `-AMPL` | work as a solver for AMPL, see below |
| `--color WHEN` | `auto` (in a terminal), `always` or `never` |

Settings are `NAME=VALUE` after the model:

```bash
discopt-solver model.nl time_limit=60 rel_gap=1e-6
```

| Setting | Default | |
|---|---|---|
| `time_limit` | `inf` | seconds for the solve; reading the file is not counted |
| `rel_gap` | `1e-4` | relative gap at which a solution is optimal |
| `abs_gap` | `1e-6` | absolute gap that is enough by itself |
| `max_nodes` | `inf` | nodes of the search |
| `threads` | `0` | for linear and convex models; 0 is one per CPU, at most 4. The search of a nonconvex model has one thread. With 1 the local solver's factorizations have one too |
| `random_seed` | `0` | another whole number shuffles variables and constraints, to see how much of a time is luck |
| `log` | `1` | 0 is `-q` |
| `nlp.NAME` | | the option `NAME` of POUNCE, the solver of the local problems, such as `nlp.max_iter=500` |

`discopt-solver --help` lists the others, which try more on a hard model before or during its search.
A name or a value that does not exist is an error, and nothing is solved.

### A file of settings

One setting per line, and `#` starts a comment:

```text
# settings for the pooling models
time_limit = 60
rel_gap = 1e-3      # one part in a thousand is enough
nlp.max_iter = 500
```

```bash
discopt-solver -f haverly.nl -s my.set -l run.log -w haverly.txt -q
```

The command line goes before the file, so `rel_gap=0.5` after the model name wins over the line above.

### The solution file

`-w` writes the form that SCIP writes and reads. All variables are in it:

```text
solution status: optimal
objective value: -399.99999998245903
x0 0.00000000043538827274348293
x1 100.00000000229704
x2 1.000000000025059
...
```

## As a solver for AMPL and Pyomo

With `-AMPL` the command speaks the protocol of AMPL's solvers. It solves `stub.nl` and writes
`stub.sol`:

```bash
discopt-solver stub -AMPL time_limit=60
```

Settings also come from the environment variable `discopt_options`, separated by spaces. The command
line goes before a file of settings, and that before the variable:

```bash
discopt_options="rel_gap=0.5 log=0" discopt-solver stub -AMPL
```

Pyomo calls it through its `asl` interface, once `discopt-solver` is on your path:

```python
import pyomo.environ as pyo

model = pyo.ConcreteModel()
model.x = pyo.Var(bounds=(1, 5))
model.y = pyo.Var(bounds=(1, 5))
model.cost = pyo.Objective(expr=model.x * model.y - 2 * model.x - 3 * model.y)
model.total = pyo.Constraint(expr=model.x + model.y <= 7)
model.diff = pyo.Constraint(expr=model.x - model.y >= -3)

solver = pyo.SolverFactory("asl:discopt-solver")
solver.options["time_limit"] = 60
result = solver.solve(model)
print(result.solver.termination_condition, pyo.value(model.cost))
# optimal -9.999999997139021
```

The `.sol` file has the values of the variables, and no multipliers. The message in it, which is
`result.solver.message` in Pyomo, has the status, the objective and the bound. {doc}`notebooks/pyomo_solver`
shows the other way, the plugin that runs `Model.solve()` in the process of Pyomo.

## Exit codes and Ctrl-C

| Code | |
|---|---|
| 0 | the solve ended, however it did; read the status |
| 1 | a file cannot be read or written |
| 2 | a mistake on the command line or in a setting |
| 3 | the solver does not cover the model |

So a script must read the status and not the code to know whether there is a proof: a model that is
infeasible, and a solve that met its time limit, end with 0 as well.

Ctrl-C ends the search and still prints the best solution and bound so far, with the status
`interrupted`. A second Ctrl-C ends the process at once.

## Debugger

When a model does not close its gap, the debugger says what holds it back:

```bash
discopt-solver model.nl --debug                            # pause at the first node, with a prompt
discopt-solver model.nl --debug-on-interrupt               # pause when you press Ctrl-C
discopt-solver model.nl --debug-on-error time_limit=60     # pause at an end without a proof
discopt-solver model.nl --trace run.jsonl --view run.html  # keep the solve, and draw it as a page
discopt-solver --replay run.jsonl                          # look at it again
```

At the prompt, `run 200` goes to node 200, `diagnose` says what stands out, and `help` lists the rest.
It only looks: the search is the one of a plain solve. {doc}`debugger` has all of it, `--debug-json` for
programs included.

## The Rust library

The command is a thin layer over the crate `discopt_solver`, in which a program builds a model, solves it,
changes it and solves it again:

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
```

`ModelFile::read` reads the same files as the command, and `Model::set_option` takes the same settings and
a few more, all of which its documentation lists. The crate also has indicator, either-or and SOS
constraints, logic, multipliers, sensitivities, several solutions, decompositions and functions of your
own. Its
[README](https://github.com/jkitchin/discopt/blob/main/crates/discopt-solver/README.md) lists what there is.
A program takes the crate from a checkout of the repository, by its path.

A program that makes its models as matrices needs no expressions. These calls do what those of the C
interface of HiGHS do:

| HiGHS | `discopt_solver` |
|---|---|
| `Highs_passLp`, `Highs_passMip`, `Highs_passHessian` | `Model::from_arrays` with `ModelArrays`; `Model::set_quadratic_objective` for the objective of a model that is there |
| `Highs_addRows` | `Model::add_rows` |
| `Highs_presolve`, `Highs_getPresolvedLp` | `Model::presolve`, a `PresolvedModel` with arrays that `from_arrays` reads, names, and `solution` for the way back |
| `Highs_getBasis`, `Highs_setBasis` | `LpAnswer::basis`, `Model::set_basis` |
| `Highs_getPrimalRay`, `Highs_getDualRay` | `LpAnswer::primal_ray`, `LpAnswer::dual_ray` |
| `Highs_getBasicVariables`, `Highs_getBasisInverseRow`, `Highs_getBasisInverseCol`, `Highs_getBasisSolve`, `Highs_getBasisTransposeSolve`, `Highs_getReducedRow`, `Highs_getReducedColumn` | `LpAnswer::tableau`, a `Tableau` with `basic`, `inverse_row`, `inverse_column`, `solve`, `solve_transposed`, `row`, `column` |
| `Highs_getRanging` | `LpAnswer::ranging`, a `Ranging` with `cost`, `lower_bound`, `upper_bound`, `lower_side`, `upper_side` |
| `Highs_passLinearObjectives` | `Model::solve_objectives` with a list of `Objective`, which need not be linear |

An `LpAnswer` is what `Model::solve_lp` returns.
