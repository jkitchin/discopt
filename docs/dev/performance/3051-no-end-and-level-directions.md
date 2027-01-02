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
bound, the search solves the relaxation of the root once more. A model with an open objective variable, as in `min t` with
`t >= f(x)`, pays for that LP. It had no deadline at first, and 32 of the 1,610 MINLPLib models ran on after a limit of 30 s. The
panel below (186 small models, 2 s) could not show that: their root LPs are short. Since #3052 the LP has at most a tenth of the time
that is left, and is not solved where the box alone bounds the objective.

**What the looks before the search cost.** `level.rs` and `falls.rs` read all rows, each for up to 1 s, even if one column of 2,416
can move (`faclay70`, 109,481 rows). Now what has no column that can move is not read, `level.rs` stops at once if no such column
occurs nonlinearly or is an integer, `falls.rs` stops if the box bounds the objective, and a model with more than 20,000 open columns
is not read for level directions at all. Before is `cd1a28cab`; release binary of the command, 4 cores:

| | before | after |
|---|---|---|
| `dtoc5` (99,999 open columns), to `optimal`, 5 runs each in turn | 8.33 s (sd 0.07) | 6.33 s (sd 0.09) |
| `faclay70`, stack samples in the two looks, 30 s | 8 of 90 | 0 of 90 |
| `faclay60`, the same | 6 of 93 | 0 of 102 |

700 random models with open sides (the generator of the curves, 2 s): the same status on both, 275 of them `unbounded`. The 186 models
below: the same status, objective, bound and nodes wherever the limit is not reached.

**Large models.** With 100,000 free columns and rows and a nonlinear objective the looks took 11 s of 15 s, as reading the model and
writing the linear program of its directions did not obey their limit. They do now, and a program of more than 200,000 entries is
not solved: 14.3 s and 985 MB, where `main` takes 13.8 s and 854 MB.

**No change elsewhere.** 186 `.nl` models of `python/tests/data` with `time_limit=2 deterministic=1 threads=1`: every model that ends
before the limit has the same status, objective, bound and nodes, 18.6 s and 18.8 s together. None of them uses the new parts.

**What stays open.** Decimal data over unbounded integers, where 0.1 and 1/3 tie only nearly in the numbers stored (seeds 134, 170,
100044). `tan(x)` at its pole. Equations that are nonlinear in every column that could follow. A nonconvex model that is bounded, but
has open sides on which a term has no estimate, has the right point and no bound.
