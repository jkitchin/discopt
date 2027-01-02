# Values past 1e14, and models that are open on a side (#3054, #3055)

Two issues about variables without bounds. In #3054 a wrong answer was certified, because large numbers are rounded. In #3055
small models kept a gap for ever. "Before" is the commit `cd1a28cab`. Measured with the release binary of the `discopt-solver`
command on 4 cores, 1 thread for each solve.

**What is true of such a model.** `1/3` is stored 1.9e-17 short, so a direction that is level on paper gains a little in each step,
and 1e15 steps gain a whole unit. All claims below are judged by the numbers as they are stored, in exact arithmetic. By these the
"optimal" of a search near 0 can be false: in 1a of #3055 the best of small integers is 4.525, and integers near 1e14 keep all rows
and reach 4.5. HiGHS and the code before called 4.667 optimal in a model where such a point is worth 4.2.

## A point that misses its rows (#3054 A)

Each row was forgiven what its own rounding hides. At 1e16 that is a few units in each, and the objective gains by all of them
together. `PointCheck::stands` asks of a proven point with large values whether a point near it keeps all rows, or whether the
objective gains no more than the gap when every row gives by what it may miss, a linear program on the tangents. If neither holds, the
status is `unresolved`. To refuse every large point would be wrong: 360 random models with optima up to 1e15 keep their status.

## Cuts on open columns (#3054 B)

A cut row with a coefficient off by 3e-15 cuts off points 1e15 out. On a column with two bounds the error is paid for on the
right-hand side; on an open one nothing did. Now each separator (the HiGHS port, Gomory, c-MIR, MIR, the kernel's cuts, conflict rows
and the substitution of slacks) keeps the error of its sums, and rounds the coefficient to the safe side, pays on the bound that there
is, or drops the cut. A test makes cuts on random rows over open columns and asks points at 1e15 in exact arithmetic: the arithmetic
of HiGHS cuts points off by up to 203, and now none by more than 1.5e-11. The replays of HiGHS's own cuts stay bit-identical, as they
run with its rules.

185 `.nl` models of `python/tests/data`, 2 s, `deterministic=1`: no proof lost, one gained at the limit, 28,840 nodes before and
28,810 now. Three models differ in nodes (`nvs05` 209 to 193, twice, and `nvs20` 47 to 49).

## Integers that tie only nearly (#3055, class 1)

Hypothesis: with `x = x' + t d`, `d` level in the fractions meant and `t` a column of its own, scaled by a power of 2 so that its
coefficients are about 1, a search sees 1e15 steps as one more column. Entry experiment, by hand for the three models of the issues:
1 to 2 nodes each, where the search had run to its limit with 287,903 nodes.

`Level::near` finds `d` from the simplest fraction within 2^-50 of each number, and takes the gains from the numbers stored, exactly,
or not at all. The model in `x'` and `t` is a relaxation: `t` is not whole, and rows that gain room along a direction are left out.
Its bound holds as it is. For a point the same model is solved with these rows back, and `t` so short that whole numbers can still be
written down (2^53), then a tenth and a hundredth of it.

| | before | after |
|---|---|---|
| 1a | 287,903 nodes, 4.525, bound 4.5 | `optimal` 4.5, 3 nodes |
| 1b | -1.1444, no bound | `optimal` -1.28889, 4 nodes |
| #3054 B | 3.0556, false bound 3.0197 | 2.9154, bound 2.6043, at the limit |
| 900 random models (2 to 4 columns, 1 to 3 rows of thirds and tenths), 2 s | 857 closed, 10 falsely | 881 closed, none falsely |

Points, bounds and `unbounded` of the 900 were judged in exact arithmetic, against the points of all solvers. HiGHS closes 887, by its
own tolerances. Four models lose their `optimal`: the relaxation has better values there, at points that cannot be written
down or were not found in the time. One of them has a better point now. B stays open for that reason: its best whole numbers are near
1e19, where doubles are 2,048 apart.

**Falsified on the way.** A point search without the rows that were left out needs 1e15 steps of repair in models with several
directions, and these cost more than the gap. And the bound of a search that a limit ended was not checked for an objective
without end: seed 3197 falls by 2e-16 in a step, and had the bound -0.6. `linear.rs` now checks it as it does an `optimal`.

`Model.solve()` takes back a proof if the objective has terms so large that floating point cannot tell it to the gap (#1551), as in
1a. For an answer of the MILP engine the value is now computed in fractions, and the proof is judged by that.

## A pole at a multiple of pi (#3055, class 2)

`growth.rs` keeps a multiple of pi beside its terms, as a fraction, so that `tan(pi/2 - 1/t)` is known to grow like `t`.
`curves.rs` takes the zeros of `sin` and `cos` of a line of one column as poles: those at the ends of the box and next to 0.
`min tan(x)` on `[1, 2]` is `unbounded` at once, and so are `1 / sin(x)`, `log(cos(x))` and `max y` with `y <= tan(x)`.

## A row that fails far out (#3055, class 3)

`ends.rs` takes an open side of a column and asks whether a nonlinear row fails for every value past `t`, for the other columns
anywhere in their boxes, by the order of its terms (`growth.rs`). Then it looks for a small power of 2 for `t`. Both models of the
issue are proved in at most one node. 3,000 random rows: no point past an end keeps its row.

**What stays open.** Nearly level directions in a model with functions of the columns that move, and continuous models: the former have
no exact way along `d`, the latter end in a linear program. An end is found only for a column by itself, not for a sum of two.
