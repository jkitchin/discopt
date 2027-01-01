# discopt and POUNCE against the solvers of GEKKO

[GEKKO](https://github.com/BYU-PRISM/GEKKO) 2.0 comes with solvers of its own (CPOPT, EOPT,
APOPT, BPOPT) and an IPOPT build. Its authors publish how they do, next to SCIP and HiGHS, on
[GEKKO-bench](https://github.com/BYU-PRISM/GEKKO-bench): 4,197 GEKKO scripts, of which 3,890
are translations of public `.nl`, `.mps` and `.qplib` sets. This page says how to run discopt
and POUNCE on it under the same rules, what came out, and what the numbers do not say.

| File | What it does |
|---|---|
| `scripts/gekko_bench_panel.py` | writes each GEKKO model as `.nl`, runs the solvers, checks every returned point, scores the rows |
| `scripts/gekko_bench_figure.py` | draws the MINLPLib part by problem class and prints the table behind it |
| `tests/test_gekko_bench_figure.py` | the scoring rules of the figure |

## Rules

They are GEKKO-bench's own, so that a row here means what a published row means:

- One solve at a time per CPU, with a time limit for the solver. The timer starts with the
  solve call; Python start-up, building the model and checking the point are outside it.
- The status that a solver reports does not count. Its point is put into a *fresh* copy of the
  GEKKO model: every row, bound and integer has to hold to 1e-4 (scaled).
- A model is **found** if the objective is then within `max(1e-5, 1e-4 |reference|)` of the
  catalog's reference, or better.
- A model is **proved** if it is found and the solver also claims global optimality. GEKKO-bench
  has no such count. It is added here because it is what a global solver is for. discopt, SCIP
  and, on models with integers, EOPT make that claim. CPOPT, APOPT, IPOPT and POUNCE are local
  solvers, and EOPT reports its continuous answers as local ones.

discopt, POUNCE and SCIP read one `.nl` file, written from the expressions that GEKKO sends to
its own solvers. `check` reads each file back with GEKKO-bench's reader and compares every row,
bound and integer flag with the GEKKO model at random points: 3,945 models and 18,078,121
values, no difference.

## How to run it

```bash
git clone https://github.com/BYU-PRISM/GEKKO-bench <bench>
pip install gekko==2.0.0 pyscipopt numpy matplotlib
cargo build --release -p discopt-solver          # in crates/; pounce: its own repository

P=discopt_benchmarks/scripts/gekko_bench_panel.py
python -u $P check --bench <bench> --suite full --workers 3

# The core suite at the published 10 s
python -u $P run --bench <bench> --suite core --out <core> --workers 3 --pin \
    --arms discopt,pounce,CPOPT,EOPT,IPOPT,APOPT,SCIP \
    --discopt-solver <discopt-solver> --pounce <pounce>

# MINLPLib (the suite's set X2) at 30 s
python -u $P run --bench <bench> --suite full --sets X2 --time-limit 30 --out <x2> \
    --arms discopt,pounce,pounce-multistart,CPOPT,EOPT,IPOPT,APOPT,SCIP \
    --workers 3 --pin --discopt-solver <discopt-solver> --pounce <pounce>

python $P analyze --out <x2>
python discopt_benchmarks/scripts/gekko_bench_figure.py --out <x2> \
    --instance-csv instancedata.csv \
    --png docs/_static/benchmarks/minlplib_gekko_dots.png
```

`run` appends to `results.jsonl` and goes on where it stopped. Leave one core free of workers.
The results stay out of the repository; `instancedata.csv` is MINLPLib's.

## MINLPLib at 30 s (December 2026)

discopt-solver 0.1.0 (its default solve, one thread), POUNCE 0.25.0, GEKKO 2.0.0 and SCIP
10.1.1, on a shared 4-core Linux machine with three workers pinned to a core each. The set has
1,250 models. 22 have no reference and three (`st_e14`, `st_e28`, `st_e29`) are not in the
suite's list, which leaves 1,225, and every solver ran all of them. GEKKO-bench takes no model
with more than 5,000 variables or 5,000 rows, so MINLPLib's largest are not in it.

![Share of models found and proved, by problem class](../docs/_static/benchmarks/minlplib_gekko_dots.png)

| 759 models with integers | found | proved | found in 1 s | SGM, s |
|---|---:|---:|---:|---:|
| **discopt** | **549** | **495** | **287** | **4.71** |
| SCIP | 506 | 427 | 215 | 6.93 |
| EOPT | 473 | 285 | 252 | 6.72 |
| CPOPT | 372 | - | 124 | 14.09 |
| APOPT | 162 | - | 139 | 14.94 |

| 466 continuous models | found | proved | found in 1 s | SGM, s |
|---|---:|---:|---:|---:|
| **discopt** | **438** | **334** | 268 | 2.43 |
| SCIP | 407 | 291 | 237 | 3.73 |
| CPOPT | 369 | - | **356** | **1.21** |
| POUNCE, several starts | 368 | - | 305 | 1.73 |
| EOPT | 310 | - | 309 | 2.21 |
| POUNCE | 297 | - | 292 | 2.62 |
| IPOPT | 265 | - | 256 | 3.66 |
| APOPT | 220 | - | 215 | 5.30 |

SGM is the geometric mean of the time, shifted by 1 s, where a model that is not found counts as
30 s. Over all 1,225 models discopt finds 987 and SCIP 913; 881 are found by at least one of
GEKKO's solvers.

What to take from it:

- discopt finds and proves the most, with integers and without.
- On continuous models the local solvers are much faster. CPOPT finds 356 models in a second and
  discopt 268, because discopt also spends time on the proof. If a good local answer is enough,
  a local solver is the better tool.
- One solve of CPOPT finds more than one solve of POUNCE (369 against 297). Several starts close
  that gap (368).
- EOPT is close to discopt within the first second on models with integers (252 against 287),
  and falls back on proofs.
- 72 models are found by another solver and not by discopt, ten of them in less than 5 s:
  `hvycrash`, `water`, `polygon25`, `ann_cumene_exp`, `wager`, `deb10`,
  `portfol_shortfall050_68`, `carton7`, `waterund22` and `kall_ellipsoids_tc05a`.
- One claim of optimality was wrong: SCIP's on `portfol_roundlot`.

## The core suite at 10 s

GEKKO-bench's core suite has 454 models. These are the 355 that are translations of a file and
have a reference. Models found:

| | LP (54) | QP (55) | NLP (122) | MILP (51) | MIQP (34) | MINLP (39) |
|---|---:|---:|---:|---:|---:|---:|
| discopt | 52 | 55 | 114 | 39 | 26 | 31 |
| SCIP | 53 | 54 | 93 | 40 | 25 | 30 |
| EOPT | 52 | 55 | 97 | 32 | 27 | 29 |
| CPOPT | 52 | 53 | 103 | 29 | 17 | 17 |
| APOPT | 48 | 49 | 81 | 17 | 19 | 9 |
| POUNCE | 52 | 51 | 96 | - | - | - |
| IPOPT | 51 | 45 | 82 | - | - | - |

## What the numbers do not say

- **One run on one machine.** There is no spread, so a difference of a few models between two
  solvers means nothing, nor does a small one in time.
- **A reference is not always an optimum.** Where MINLPLib knows only a best point, "found" means
  that point or a better one.
- **"Proved" is not "new".** In `minlplib.solu`, `=bestdual=` is the *third-best* bound listed, so
  a model without `=opt=` can still be closed. Read the instance's page before calling a proof
  new: the 16 models that discopt proved in this run and that have no `=opt=` are all closed there.
- **discopt uses its tolerance.** On `p_ball_20b_5p_2d_m` and `p_ball_30b_5p_2d_m` its objective
  is 0.01 % and 0.07 % better than the true optimum, with a point that is feasible to 1e-6.
- **GEKKO drops points at the time limit.** When CPOPT, APOPT or IPOPT runs out of time, GEKKO
  returns nothing even if the solver has a point. In the 30 s run the panel reads the point from
  the results file and counts it, which favours those solvers; `analyze` prints a second line
  without these points. The 10 s run was made before that and does not count them.
- **POUNCE applies its limit to each start**, so with several starts it is stopped from outside at
  the limit and then has no answer.
- **Not HiGHS.** It takes no nonlinear model; the published rows have it on the LPs and MILPs.
