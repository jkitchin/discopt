# Products of two variables at most: one local solve is the proof (2027-01-01)

*Question*: `cont6-qq` is an optimal control problem with an elliptic differential equation, 79,998 variables and 40,397 rows. The best listed bound is 1.30510 for a value of 1.31200. In 30 s the solver here did not get through presolve, and no tree will help: two children of a box with 39,601 products are as open as it was.

*Structure*: the control at a place stands beside the state at the same place, and nothing else is a product. With a price on every row the Lagrange function is a sum of 39,601 functions of two variables and some of one. The least value of each over its rectangle is known in closed form, whatever its curvature: at the edge, or where the slope is 0 if it is a bowl.

*Entry experiment* (Python, from the `.gms` text, multipliers by a linear solve at the listed point): 1.3119964795 for a value of 1.3119964856. 829 of the pairs are not convex. Shifting those until they are costs 5.5e-3, which is 40 times the gap allowed; over their box each is worth what it has at the point.

*Built*:

- `certificate.rs`: blocks of one and two variables are minimised exactly over their box. An open end is allowed where the square is positive. Larger blocks are shifted until they are semidefinite, as before.
- `dyadic.rs`: numbers `m 2^e` with a whole `m` of any size. The sum of 300,000 products in fractions took 20 s, all of it in bringing them to lowest terms. Here it is 1 s with everything else, and still exact.
- `pairs.rs`: continuous quadratic models in which no product joins a variable to two others. One local solve from the middle of the box, then one from the start if there is one, and the sum at their multipliers. It comes before presolve. What the point misses of the rows is priced, and if that is worth more than the gap the bound is not used.

*Measured*: `cont6-qq` is proved in 15.5 s with one thread, bound 1.3119964794, of which the local solve takes 8 s. All 96 models of the library with such products, one thread, 30 s, off and on: 88 and 89 proved, none lost, no bound beyond the value of the other. `dtoc5` takes 5.9 s for 21.5 s. 11 models are proved without a node, all but `cont6-qq`, `dtoc5` and `gilbert` with at most 31 variables. For the others the step costs a few milliseconds.

*A limit for the local solve*: 100 iterations. Without a feasible point it goes on far longer for nothing: one solve in a test of random complementarity models took 1.7 s for 0.7 s without the step, and that test ran into its limit of 5 s in CI. With the limit it is 0.8 s. The steps of second derivatives and of running sums (`3049-second-order.md`, `3049-running-sums.md`) have the same limit. All their proofs on the library are kept with 100 iterations, and those on all but the three largest models with 50.

*Not proved*: `parabol5_2_2` and `parabol5_2_3` (40,401 variables, 200 squares in the rows) have values of 5.133e-4. Gurobi has closed both (its bound on their pages is the value), so they would not be new. The bounds here are now -5.4e-4 and 7.7e-5 for -0.27 and -0.16 before. What is left does not come from the accuracy of the multipliers: with tolerances of 1e-10 and 1e-12 it is the same. Squares with a negative price cost that price times the width of the box squared, and there the states have to be seen as functions of the controls. `parabol_p` has states without ends and no bound yet for the same reason.

*Falsified on the way*: starting the local solve from the point of an earlier step. On `cont6-qq` it diverged from there and converges from the middle of the box.

*Verdict*: on by default, `pairs = 0` switches it off. One new proof.
