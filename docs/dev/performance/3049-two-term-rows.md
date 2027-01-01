# An equation of two terms, used to write other rows shorter (2027-01-01)

*Question*: `hvycrash` (landing of a spacecraft, 201 variables, 150 rows) has a listed value of -0.2185 and one listed bound, -2.185e8. The search here finds the value at once and has no bound at all after 30 s and 170 nodes.

*Structure*: the objective is a sum of 50 controls `s`. Each is given by `c cos(x) / (d z^2) - s + r = 0`, and another row of the same step is `-1 / z - cos(x) / (d z^3) = 0`. The second says that `cos(x) / (d z^2)` is -1 wherever both have a value, and then `s` is a number. Each row by itself leaves it anywhere, and no end of `z` is small enough to help.

*Entry experiment*: a count of the rows that could be written shorter in this way. Of the nonconvex models in the library 28 have such rows, among them nine of the `waterno2` family.

*Built* (`discopt-solver/src/twins.rs`), before the other rules of `rewrite.rs`: an equation with two terms and no number says `a = -b`. A term of another row that is `g a`, with both read as products of powers, becomes `-g b` if that has fewer functions, powers or factors.

1. *One after the other.* Every step uses an equation that the model has at that time. The first version shortened all rows by the equations as they were given, and two equations each written by the other say nothing any more.
2. *Nothing is divided by what may be 0.* `x y = x z` does not say that `y w` is `z w`, as `x` may be 0. A factor counts as not 0 if the given model divides by it or its ends say so.
3. *A common denominator goes.* Of `a / z + b / z^3 = 0` only `a + b / z^2 = 0` is kept. With the denominator a point with `z` = 1e7 misses the row by less than any tolerance, and the local solver went there.
4. *For the bound only.* The local solver reads the rows as they were, and so does the step that closes open ends of variables. `gancns` is a system of equations without an objective; with the shorter rows no point of it was found.

*Measured*, all 28 models, one thread, 30 s, main (`7e334d251`) and this:

- `hvycrash` is proved in 0.8 s at the root. None is lost: 10 proved for 9.
- The bounds of `waterno2_03`, `04`, `06`, `09`, `12` and `18` go from 73.5, 62.6, 30.8, 45.6, 39.4 and 4.1 to 98.1, 74.3, 53.6, 69.9, 80.6 and 64.4. They are minimised, and stay open.
- `nvs01` needs 31 nodes for 1 (0.03 s for 0.01). The bounds of `contvar`, `gasnet`, `ex7_3_5` and `ex8_4_7` are 0.2 to 1.2 % lower after 30 s.

*A wrong box, found in review*: an open side that only the longer rows close was closed on the rewritten model, and the box went to the shorter one column by column if both had as many. Both can have columns of their own, for a `max` for example, and these need not stand for the same expression. Then the ends of one were given to another. A model with the optimum 22.69 was called infeasible, and for the 165th of a series of random models of this shape the bound was above the value of a point. Now the box is made for the model as given and is used for its variables only: a best point of it is in there, and with the values of the other columns it is a point of the rewritten model. The local solver reads the longer rows only if neither model has columns of its own. Of the 28 models the same 11 are solved within 7 s as before.

*A term times 0* was counted as one of the two and then divided by, which ended the program. It is left out now.

*From Python*: `Model.solve()` did not prove `hvycrash` at first (no bound after 30 s). A model from Python has each row as `left - right == 0`, and the 0 was read as a third term. A number on the left now counts to the right side, and the model takes 1.4 s there.

*Check*: the point of `hvycrash` in arithmetic with 40 digits, from the text of the model: no row is off by more than 3.3e-14, no end of a variable is passed, and each of the 50 steps gives -0.00437 to the objective by the argument above, to 8e-17.

*Verdict*: on by default, `DISCOPT_TWO_TERM_ROWS=0` leaves the rows as they are. One new proof.
