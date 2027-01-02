# Quadratic assignment: a small assignment problem for each choice (2027-01-02)

*Question*: `qap` and `qapw` of MINLPLib place 15 things on 15 places, and each pair of things costs what flows between them times the distance. The best listed bounds are 305681 and 306622 for a best value of 388214, which is 21 % off.

*Structure*: once one thing has its place, what its pairs cost is linear in the places of the others. So a choice costs at least what an assignment problem with one thing less says, and the best assignment of all costs at least what one more assignment problem over these values says (Gilmore 1962, Lawler 1963). Each pair of choices may split its cost between the two problems that read it, and lines of the small problems may pass costs to the large one. That is the dual of the first level of the reformulation of Adams and Johnson (1994), climbed as in Hahn and Grant (1998).

*Entry experiment*: a program outside the solver climbed that dual for `qap` and searched a tree over the places: closed in seconds. Single steps that only move what the small problems leave got stuck far below the relaxation, and a smoothing did not.

*Built*: `assignments.rs`.

- Rows that say "exactly one" and "at most one" of 0/1 variables give things and places. Some choices may be missing and there may be more places than things. Costs may be in the objective, or in a column that an equation or one row ties to it.
- The climb moves along projections for a temperature (Benamou et al. 2015), in single precision, four temperatures deep. What it finds is only a way to split the costs.
- The bound is then worked out in whole numbers: costs are multiples of one unit, or rounded down to 2^-40 of the largest, and the small problems are solved exactly. The bound has no rounding but that one, which is counted.
- A tree over the places, by the thing whose choices cost most. Its parts are the same for any number of threads.
- Points come from a walk over exchanges of two places that may not go back for a while (Taillard 1991).

*Measured*: `qap` and `qapw` 4.0 s with two threads and 6,790 nodes, from a bound of 352326 at the root. With gaps of 0 the bound is 388214. Of the 1,560 smallest models of the library no other one is read.

*Outside the library*: 48 problems of QAPLIB (Burkard, Karisch and Rendl 1997), written as `.lp` files. 13 were used while the step was tuned. The other 35 were run once at the end, 60 s with the step and 20 s without, four threads:

| | proved |
|---|---|
| with the step | 26 of 35, 20 of them in under 2 s |
| without | 2 of 35 |

With the step 26 problems with 12 to 22 things are closed, among them `had20` (31 s), `scr20` (20 s) and `nug17` (27 s). Open are `bur26b`, `esc16b`, `esc16c`, `esc16d`, `had18`, `nug18`, `nug21`, `rou20` and `tai20b`. No bound is above the optimum that QAPLIB lists, and the value is that optimum on 34 of the 35, all but `bur26b`. Without the step the bound is 0 on nearly all.

*The literature*: `qap` and `qapw` are `tai15a` of QAPLIB, which lists the optimum. So these two are new for the solvers on the list, and not new to mathematics.

*Checked*: a reader of its own of the `.gms` text finds the 50,625 costs of `tai15a` in both models. The tests compare 60 made-up assignments in six forms with a list of all, the small problems with a list of theirs, and the bound of a search that was stopped with the best value.

*Limits*: 4 to 40 places, and no row but those of the assignment. Where many assignments cost the same because the places are a grid or the corners of a cube (`esc16`), the tree visits all of them; no symmetry is used.

*Verdict*: on by default, `assignments = 0` switches it off. Two new proofs.
