# A whole box by one matrix (2027-01-01)

*Question*: `pindyck` (GAMS model library, a cartel with an exhaustible resource over 16 periods) has 116 variables and 96 equations, 32 of them not linear. The best listed bound is -1437.9 for a value of -1170.486, 23 % off. The tree had -2083 after 8 s. Which structure do the solvers not use?

*Survey* (Python): for the 89 open continuous models with at most 3,000 variables, the second derivatives of the Lagrange function at the best point, on the directions that the rows leave free. In `pindyck` all 16 of these bend upwards, and still do 40 units away from the best prices. The model is convex in its prices. A relaxation takes the equations one by one and does not see it.

*The test*: for feasible points `x0` and `x = x0 + d`, with multipliers `k` at `x0`,

- `f(x) - f(x0) = L'(x0) d + 1/2 d' H d`, where `H` is the integral of `2 (1 - t) L''(x0 + t d)` for `t` from 0 to 1,
- `0 = J d`, where `J` is the integral of `c'(x0 + t d)`.

Both are exact. Over a box `H` and `J` are interval matrices. The second line gives the variables that follow as `d_y = Y d_u`, with `Y` in an interval matrix too. If the form that is left in `d_u` is positive semidefinite for all matrices in these intervals, no point of the box is better than `x0`. Only the two ends of the line have to be feasible, so nothing is asked of the feasible set. That a region around such a point can be left out of a search is known (Schichl and Neumaier 2005; Schichl, Markót and Neumaier 2014). Here the box is given, and the question is whether all of it goes.

*What made it work* (`pindyck`, on the ends from interval propagation; the remainder has to be below the middle):

| form | middle | remainder |
|---|---|---|
| second derivatives in the prices, one box | 0.204 | 0.899 |
| the line in 16 parts, each with the ends it can reach | 0.217 | 0.250 |
| the same in 64 parts | 0.217 | 0.232 |
| all variables, averaged rows solved for those that follow, 16 parts | 0.220 | 0.198 |

*Built*: `second_order.rs` in the core (the test) and in the solver crate (one local solve, interval propagation with the value as a cutoff, the test). Every step is rounded to the safe side. Approximate inverses are only numbers, and what they miss is added to the remainder. The variables that follow are chosen by elimination with the largest entry first, where a column whose slopes do not move counts 100 times as much. Two other orders are tried if that one fails. A model that is proven convex is left to the convex solver.

*Measured*: all 429 continuous models of MINLPLib with at most 400 variables and scalar data, 10 s, one thread, three at a time, before (`e8f6094cd`) and after. One is gained: `pindyck` had -2047.6 after 10 s, and is proved in 0.04 s without a node. None is lost, and in 846 comparisons no bound is beyond the value of the other version. 340 are proved before. `kall_diffcircles_10`, which is at the limit of 10 s, was proved in 2 of 6 runs after and in none of 6 before, and is not counted. The test proves 21 models on its own and says nothing for 336. The 342 solved ones were run again with the final version, with the same result and no contradiction in 682 comparisons.

*What it costs*: where the test says nothing its time is lost. The 340 models that both versions solve take 182.9 s before and 196.2 s after (7 %, or 0.04 s per model). The most is 0.84 s, for `pooling_digabel19` (2.67 to 3.51 s), nearly all of it the local solve. A first version tried all three choices of free variables in any case. Now a middle matrix that bends down ends the test, as it does so for every choice: `camshape200` 0.75 to 0.31 s, for 0.15 s without the test.

*Tests that can fail*: each part of the remainder (the spread of the second derivatives, of the slopes, their cross terms, the weights along the line) was left out in turn. At first two of these went unnoticed, as the random systems had mixed derivatives that do not move. 600 random functions whose mixed derivatives do were added, and now each of them makes a test fail.

*A second program* (Python, from the `.gms` text, with derivatives, ends and a choice of variables of its own, in double precision): middle 0.553, remainder 0.452, so it holds there too. All of 34,676 random feasible points lie in its ends, and none is better.

*Falsified on the way*:

- Adding `K J + J' K'` to `H` in place of solving for the variables that follow is as general and simpler. But with the best `K` that was found it only holds in a box of 3 % of the size.
- Ends by convex relaxations with the value as a cutoff bring `pindyck` from a bound of -1414.7 to -1282.8 in two rounds of 128 problems each. The test needs none of it.

*Left for later*: `cesam2cent`, for which no bound at all is listed, holds in a box of 10 % of the size and not in one of 25 %. `ex8_4_7` (29.0473, best listed bound 29.0437) does not hold at 3 % yet. They need tighter ends first, or a tree that uses the test in its nodes.

*Verdict*: on by default, `second_order = 0` switches it off. One new proof.
