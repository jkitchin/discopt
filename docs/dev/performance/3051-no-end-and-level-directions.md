# Objectives without an end along a curve, and directions along which nothing changes (#3051)

Three classes of models that stayed open after `3051-ties-on-open-columns.md`: an objective such as `x^3`, integer models with a
flat relaxation over unbounded integers, and `(x - y)^2 + x - y`. "Before" is the commit `df2d17b60`; the release binary of the
`discopt-solver` command, 1 thread.

**Directions along which nothing changes (`level.rs`).** If a model, objective and rows, has the same value at `x` and at `x + t d`
for every `t`, a box that is open along `d` has the same bound after every split across it. `moves.rs` reads these directions
exactly, from the polynomials and the arguments of functions. A direction may also give the rows more room, as long as the objective
stays the same. The columns they make superfluous are fixed. For integers the rest of the lattice is kept: a few values, or one
integer, in place of the free ones. The reduced model is solved and its point moved back, all in rational arithmetic.

300 random integer models with 2 or 3 free integers, 1 or 2 rows `a x >= b` with entries up to 9, and an objective that is a sum of
the rows, 2 s each:

| | before | after |
|---|---|---|
| left open at the limit | 25 | 0 |
| `min 18 y - 27 x`, `6 y - 9 x >= 1` | 86,943 nodes, point 18, bound 9 | 1 node, optimal 9 |
| `min 26 x + 18 z`, two rows | 72,273 nodes, point 42, bound 30 | 1 node, optimal 32 |

2,317 models with more columns, rows and bounds (`flat2` generator): 2 open, where HiGHS leaves more open. In 10 models the two
solvers differ, and the points of discopt are feasible in exact arithmetic and better. `(x - y)^2 + x - y` closes at the root;
before it took 5 s without a bound. 8,488 random models made of such lines: none left open, and the values agree with the ones of
the same model in a box.

**A row may be a domain too.** `sqrt(10 - z) + x <= 0` has room without end for a free `x`, and keeps `z <= 10`. The first version
dropped it, and `max z + sin(u - v)` was called `unbounded`; the review of the pull request found it. A row with a function that has
no value somewhere, or a quotient, now stays, and directions that it changes along are not used. 251 random models whose box is kept
by such rows, 2 s, against `main`: the same answer wherever `main` has one, 45 more proved, 70 open on both.

**Curves (`curves.rs`, `growth.rs`).** From a feasible point along a line, or to a pole, the equations and active rows are followed
as functions of `t`: each column becomes a sum of `c e^(k t) t^p (ln t)^q` with exact exponents and an interval for `c`. The model is
`unbounded` if all rows hold and the objective falls below everything for all large `t`, by the largest term. Nothing is decided by
evaluating at a large number.

| model | before | after |
|---|---|---|
| `x^3`, `x y` with `-1 <= y <= 1`, `5 x - y` under `y <= x^2` | `feasible` at a point near the end of the box | `unbounded`, 0.01 s |
| `x^3 - x^2` over the integers, `-ln(x + 1)` | time limit | `unbounded`, 0.01 s |

1,412 random models with open sides, compared with the same model in boxes of 30, 300 and 3,000: no wrong `unbounded`.

**When it is asked.** At first it ran before each nonconvex search and cost up to 0.57 s (`rsyn0805m`). Now the spatial search asks
once it has no bound at the root, and again after 20 nodes without one (`SolveOptions::no_end`). The look at curves itself is
limited to 1/20 of the time and 0.5 s.

**Retracted: "a model whose root has a bound pays nothing".** That sentence stood here and was wrong. To see whether the root has a
bound, the first version solved the whole root relaxation once more, and that LP had no deadline. Every model with an open objective
variable, as in `min t` with `t >= f(x)`, paid for a second root LP. Where one LP takes longer than the limit, the solve ran on
after it. The panel of this pull request (186 small models, 2 s) could not show that: all of their root LPs are short.
A run over MINLPLib found it: 23 models were killed at 60 s with a limit of 30 s (`arki0014`, `autocorr_bern50-50`, `55-41`, `55-55`,
`60-45`, `60-60`, `eg_all_s`, `eg_disc_s`, `eg_disc2_s`, `eg_int_s`, `faclay60`, `70`, `75`, `80`, `gams03`, `hadamard_8`,
`nuclear10a`, `nuclear10b`, `nuclear49a`, `parabol_p`, `parabol5_2_2`, `_3`, `_4`). None of them was solved before.

The question is now whether the relaxation has a direction that the objective falls along, and takes only the columns with an open
side. Most often the signs of the rows answer it without an LP (`Program::seems_to_fall`); else a small LP in the unit box does,
with a deadline and a work limit. Wall time with a limit of 30 s, release binary, 4 cores, 2 or 3 at a time:

| | before #3051 | with #3051 | now |
|---|---|---|---|
| the 23 models | 27.0 to 30.3 s | killed at 60 s | 26.8 to 30.2 s |

Status, objective, bound and nodes are those from before #3051 in all 23. The one exception is the point of `faclay70`, which comes
in the last second: before #3051 it was there in some runs and not in others, and now in none with 30 s, but with 40 s. On this
machine `faclay80` and `parabol5_2_2` stopped in time with #3051 too, as they did not reach the tree in 30 s. With 60 s, they and
`parabol5_2_3` and `_4` were still running at 130 s, and now stop at 56.7 to 58.7 s.

700 random models with open sides (the generator of the curves, 2 s): the same status on both, 251 of them `unbounded`. 118 large
MINLPLib models with a limit of 10 s: none runs on. 19 take 12 s or more, for steps that do not ask for the time. 0.19.0 takes 10.6 s
or more on each of these, and over 30 s on `watercontamination0202` and `0303`, as now. The largest increases are `optcdeg2`
(12.3 to 15.2 s) and `cont6-qq` (11.3 to 12.5 s), and both came before #3051.

**What the other looks cost.** `level.rs` and `falls.rs` read all rows, each for up to 1 s, even if one column of 2,416 can move
(`faclay70`, 109,481 rows). What has no column that can move is no longer read, and `level.rs` stops at once if no such column
occurs nonlinearly. More than 20,000 open columns are not read at all. `dtoc5` (99,999 open columns, 10 s) was `optimal` in 7.2 s
before #3051, reached the limit with it, and is `optimal` in 7.4 s again. What is left costs `faclay70` about 0.4 s of 30 s.

**Large models.** With 100,000 free columns and rows and a nonlinear objective the looks took 11 s of 15 s, as reading the model and
writing the linear program of its directions did not obey their limit. They do now, and a program of more than 200,000 entries is
not solved: 14.3 s and 985 MB, where `main` takes 13.8 s and 854 MB.

**No change elsewhere.** 186 `.nl` models of `python/tests/data` with `time_limit=2 deterministic=1 threads=1`: every model that ends
before the limit has the same status, objective, bound and nodes, 18.6 s and 18.8 s together. None of them uses the new parts.

**What stays open.** Decimal data over unbounded integers, where 0.1 and 1/3 tie only nearly in the numbers stored (seeds 134, 170,
100044). `tan(x)` at its pole. Equations that are nonlinear in every column that could follow. A nonconvex model that is bounded, but
has open sides on which a term has no estimate, has the right point and no bound.
