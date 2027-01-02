# Random oximo models against the Rust solver's claims

`main.rs` writes random models with oximo, solves them with `crates/oximo-discopt` and tries to
refute what comes back. It is a crate of its own, outside of the repo's workspace. In this
directory:

```bash
cp ../../../Cargo.lock .   # the versions that discopt is built with
cargo run --release -- --seeds 0..100000 --budget 60
```

CI runs a few seeds of it. With `--features others` it also asks SCIP and HiGHS, which finds
more: `SCIPOPTDIR` has to name a SCIP 9 or 10.

SCIP from conda-forge does (`SCIPOPTDIR=$CONDA_PREFIX`, and `LIBCLANG_PATH` for its bindings);
the `bundled` feature of `oximo-scip` downloads one from GitHub. SCIP writes to the standard error
stream, so `2>/dev/null` helps.

All solvers run in one process, and SCIP can end it: `free(): invalid pointer` or a segmentation
fault, minutes into a run, in `~SoPlexBase` under `SCIPfree` (10.1 from conda-forge). `--others 0`
goes without it.

The flags, with their defaults:

- `--seeds 0..100`: a model is given by its family and seed.
- `--family a,b`: some of `lp milp scaled choices qp cones nlp minlp allops poly tight edits
  wide bowls twins`. All by default.
- `--budget 60`: seconds after which no new model is taken.
- `--time 5`: seconds for a solve of discopt.
- `--others 1`: seconds for one of SCIP or HiGHS; 0 leaves them out.
- `--jobs 4`: models at a time.
- `--show` prints the model and the claims, `--no-shrink` leaves a finding as it is, and
  `--hard-only` reports proven defects only.

`tight` has rows that hold with equality at a planted point. `edits` changes numbers of one
model several times and compares the solver that keeps it with a new one. `scaled` has
coefficients of very different sizes. `wide` has a small planted point and ranges that reach up to 1e10.
`bowls` has convex models over variables without bounds, some of them without an optimum.
`twins` has products of two functions of one inner part, such as `(0.3 x)^4 exp(-(0.3 x)^2)`.

## What is checked

The models have an evaluator of their own here, written apart from oximo's and discopt's.

**Hard** findings are proven by a point and end the run with exit code 1: an infeasible point, a
wrong objective, a bound beyond a feasible point's value, `Infeasible` for a model that has a
point, `Optimal` with a gap, a panic, an error that is no refusal, a solve far past its limit.
The points come from the generator, all solvers, sampling and a walk downhill from the best.
They may miss a row by 1e-14 of its side. Where a row sets `x^2`, that is worth 1e-7 in `x`, so a
point counts against a bound only if it is still better where small moves make the miss least. If
it is not, the finding is soft.

**Soft** findings need a look: another answer than SCIP or HiGHS has, no answer where they have one,
a refusal by name, and multipliers that miss the first-order conditions by more than 1 %. The
other solver may be the one that is wrong, or have used its tolerance. "No multipliers" is
right where a slope is infinite, as for `min sqrt(x)` at 0.

The run ends with a table of the models per family, how many claims were compared with
something, and the findings. It exits with 2 if nothing was compared. Each finding is
shrunk to the smallest model that still has it. To run one again:

```bash
cargo run --release -- --family nlp --seeds 109..110 --show
```

## What it has found

Each has a regression test in the repo. A panic it can still report is a debug assertion of
`pounce-common` 0.24.1 (`pd_perturbation.rs:495`; `--family allops --seeds 1000546..1000547`).
A build without debug assertions goes on from there, and can then factor the same matrix again
and again.

- An optimum could be cut off when a column's range is large: a cut is made by shifting columns
  to their bounds, and at 1e9 that rounds by 1e-7, which rounding coefficients to whole numbers
  can turn into whole units. 452 was reported for a model whose optimum is 430. HiGHS has the
  same arithmetic and does it too. Bounds from other columns, clique bounds, and the presolve's
  rounding of integer rows had the same fault.
- The presolve could list a row twice for a column it had cancelled there and then put back.
  The row then counted twice in the column's reduced cost, which fixed the column at the wrong
  bound: 8.40 was reported for a model whose optimum is 7.80.
- A model without a least value could be "optimal". A row `0.25 x + ... <= 4` over a free `x`
  gave the relaxation `x >= -1.4e20`, and `min x / 2 + y^2` ended at -7e19. With an integer in
  the model, the engine's search for a point behind "unbounded" kept the caller's cutoff and
  found none, which was read as a proof that the best point so far is optimal.
- Convex models over variables without bounds had their optimum at once and never a bound.
- `min (x - 3 y - 4)^4` over free variables had no bound: the range of a whole power was taken
  from its factors, `[-81, 81]` for `t^4` over `[-3, 3]`.
- `log(normcdf(t))` lost the lower tail, which `(1 + erf) / 2` rounds away: `log10(normcdf(-x))
  <= -20` had no point although it holds from 9.26 up.
- The adapter compares the objective with the solver's at the same point and returned an error
  where only rounding was between them: at `log(log(1 + t^2))` near `t = 0`, or at the sine of
  1e40. And where that rounding left a gap, next to `log(0)`, the result was still "optimal".
- Multipliers could be off by a fifth where the active constraints depend on each other.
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
- A bound of a box could be cut because of the last digit of a number in an equality, and the
  optimum with it: -3.9088 was proved for a model whose optimum is -3.9390.
