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
once it has no bound at the root, and again after 20 nodes without one (`SolveOptions::no_end`). A model whose root has a bound pays
nothing. One whose root has none pays about 8 ms, and the whole look is limited to 1/20 of the time and 0.5 s.

**Large models.** With 100,000 free columns and rows and a nonlinear objective the looks took 11 s of 15 s, as reading the model and
writing the linear program of its directions did not obey their limit. They do now, and a program of more than 200,000 entries is
not solved: 14.3 s and 985 MB, where `main` takes 13.8 s and 854 MB.

**No change elsewhere.** 186 `.nl` models of `python/tests/data` with `time_limit=2 deterministic=1 threads=1`: every model that ends
before the limit has the same status, objective, bound and nodes, 18.6 s and 18.8 s together. None of them uses the new parts.

**What stays open.** Decimal data over unbounded integers, where 0.1 and 1/3 tie only nearly in the numbers stored (seeds 134, 170,
100044). `tan(x)` at its pole. Equations that are nonlinear in every column that could follow. A nonconvex model that is bounded, but
has open sides on which a term has no estimate, has the right point and no bound.
