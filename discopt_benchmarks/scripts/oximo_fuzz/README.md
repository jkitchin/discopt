# Random oximo models against the Rust solver's claims

`main.rs` writes random models with oximo, solves them with `crates/oximo-discopt` and tries to
refute what comes back. It is kept as source, like `../oximo_arm`: it needs SCIP, which the
repo's Cargo workspace should not. Build it in a scratch crate:

```bash
cargo new --bin oximo_fuzz && cd oximo_fuzz
cargo add oximo-core oximo-solver oximo-highs
cargo add oximo-scip --no-default-features --features system  # SCIPOPTDIR: a SCIP 9 or 10
cargo add oximo-discopt --path <repo>/crates/oximo-discopt
cp <this dir>/*.rs src/
cat >> Cargo.toml <<'T'
[profile.release]
debug-assertions = true   # the solver checks its own shortcuts; its times mean nothing then
overflow-checks = true
T
cargo run --release -- --seeds 0..100000 --budget 60 2>/dev/null
```

SCIP from conda-forge does (`SCIPOPTDIR=$CONDA_PREFIX`, and `LIBCLANG_PATH` for its bindings);
the `bundled` feature of `oximo-scip` downloads one from GitHub. SCIP writes to the standard error
stream.

| Flag, with its default | |
|---|---|
| `--family a,b` | of `lp milp scaled choices qp cones nlp minlp allops poly tight edits`; all by default |
| `--seeds 0..100` | a model is given by its family and seed |
| `--budget 60` | seconds after which no new model is taken |
| `--time 5`, `--others 1` | seconds per solve of discopt and of the others; `--others 0` leaves those out |
| `--jobs 4` | models at a time |
| `--show`, `--no-shrink`, `--hard-only` | print the model and the claims; as found; proven defects only |

`tight` has rows that hold with equality at a planted point. `edits` changes numbers of one
model several times and compares the solver that keeps it with a new one. `scaled` has
coefficients of very different sizes.

## What is checked

The models have an evaluator of their own here, written apart from oximo's and discopt's.

**Hard** findings are proven by a point and end the run with exit code 1: an infeasible point, a
wrong objective, a bound beyond a feasible point's value, `Infeasible` for a model that has a
point, `Optimal` with a gap, a panic, an error that is no refusal, a solve far past its limit.
The points come from the generator, all solvers, sampling and a walk downhill from the best.

**Soft** findings need a look: another answer than SCIP or HiGHS has, no answer where they have one,
a refusal by name, and multipliers that miss the first-order conditions by more than 1 %. The
other solver may be the one that is wrong, or have used its tolerance. "No multipliers" is
right where a slope is infinite, as for `min sqrt(x)` at 0.

The run ends with a table of the models per family, how many claims were compared with
something, and the findings. It exits with 2 if nothing was compared. Each finding is
shrunk to the smallest model that still has it. To run one again:

```bash
cargo run --release -- --family nlp --seeds 109..110 --show 2>/dev/null
```

## What it has found

Each has a regression test in the repo. A panic it can still report is a debug assertion of
`pounce-common` 0.24.1 (`pd_perturbation.rs:495`; `--family allops --seeds 1000546..1000547`),
which a normal release build does not have.

- A row could be missed by any amount next to a point where a function has an infinite slope:
  `6 sin(sqrt(t)) + ... <= -2.58` at `t = 2e-15` was accepted when off by 2.6, and 1.40
  reported as the optimum of a model whose best value is 1.06.
- `log((1 - 3 x) y)` over `x >= 1, y >= 0` has no value anywhere; `y = -2e-12`, inside the bound's
  tolerance, gives it one, and that was reported as optimal.
- `min sin(cosh(x^4))` was -1.3e85.
- `Model::multipliers` could belong to another optimal solution than the one asked for.
- The multiplier of a bound could be that of a column the solver adds for `|x|`: 92.7 for 0 in
  `min x |x|` at 0.
- `Model::solve_pool` applied the time limit to each solution, not to all of them.
