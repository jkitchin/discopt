# Stages that hand on two numbers: dynamic programming with bounds (2027-01-01)

*Question*: `catmix100` to `catmix800` mix two catalysts along a reactor. 101 to 801 controls `u_k` in [0, 1] each multiply two concentrations. A local solver has the value -0.04806 at once. The search keeps a gap in every product and gets no useful bound in 30 s, and the best listed bounds are off by 38 %, 51 %, 1,270 % and 3,000 %.

*Structure*: for given controls everything is linear. What a stage hands on is as many numbers `m` as rows link it to the next, here two, and the least cost `V(m)` to come from there is the least of many linear functions: concave, and `V(a m) = a V(m)`. So `V` is a function of one direction. Three facts give lower bounds of it, stage by stage from the last:

- between two directions of a grid `V` is at least the linear function through two lower bounds;
- for a control in `[a, b]` the next `m` is on a line between its ends but for `(b - a)^2 / 8` times a second derivative, and on a line a concave function is least at an end;
- `V(m + e) >= V(m) + V(e)`, which bounds what is off the line.

Both errors are of the second order. The number of controls only enters as a factor.

*Entry experiment*: the recursion in Python for `catmix100`, 4,001 directions and 200 intervals of the control, gave -0.048075 for -0.048069, in 1.5 s. Prices on the linking rows alone, as in sections 315 and 316 of `performance-plan.md` and in `3042-time-step.md`, leave 350 % (20 stages), and quadratic functions of `m` in place of prices 1.7 %.

*Which narrow models are of this kind*: 15 open models are a row of parts with at most 5 variables between two of them, and at most one row over all. In `catmix` the states are linear for given controls. In `chain` they are too, but the length is one row over all stages: with a price on it a loop below some height pays, and a gap stays. `camshape`, `ex8_4_7`, `hvycrash`, `lukvle10` and `pindyck` have states that are not linear.

*Built* (`discopt-solver/src/stages.rs`, option `stages`), before the other methods for nonconvex models:

1. *Controls*: integers, what stands in a function or a power, and one side of every product. Of the two sides it is the one with fewer variables, or the one in fewer rows.
2. *Stages*: grown from rows that give their states without others, each stage from those of the last. Where a control is on both sides of a link (midpoint rule) the states themselves are handed on, and else what the rows make of them. One control per stage, and at most two numbers, or one where constants stand beside the states, as 1 is then a state too.
3. *What the stages do not hold*, ends of states, inequalities and equations over several stages, gets the price it has at the best point.
4. *Bound*: first roughly for the whole plane, 250 directions per quarter. Then only for the cone of directions that can be reached, from the first stage on, with the rough one for what is off the line. Directions and intervals grow by what each leaves of the gap. All numbers are intervals, or carry 1e-12 of their size for rounding.
5. *Point*: the controls that are best by the tables are a start for a local solve. `catmix800` gets its best point this way.

*Measured*, one thread, 30 s: `catmix100` 0.5 s, `catmix200` 0.9 s, `catmix400` 1.6 s, `catmix800` 6.2 s, all proved in three sweeps, with bounds -0.0480712, -0.0480625, -0.0480592 and -0.0480588. Of the 1,017 models of the library that got to the nonconvex search in a probe of 10 s each, these four are such chains. For the others the look takes 12 ms on average and at most 0.5 s. The 75 models in the repository at 8 s: 60 proved with the step and without, 123 s both ways.

80 random models of nine kinds, 6 s, one thread, step off and on (two of those with ends of states have no point, and both versions say so):

| kind | off | on |
|---|---|---|
| mixing, trapezoid rule | 3 of 8, 30.5 s | 8 of 8, 0.6 s |
| mixing, midpoint rule | 5 of 8, 24.1 s | 8 of 8, 0.7 s |
| harvest of one stock | 7 of 8, 6.4 s | 8 of 8, 0.1 s |
| switched linear system | 8 of 8, 4.7 s | 8 of 8, 4.7 s |
| ends of states in the way | 13 of 16, 10.5 s | 14 of 16, 0.7 s |
| pumps | 8 of 8, 11.0 s | 8 of 8, 0.1 s |
| fixed last state | 1 of 8, 42.3 s | 4 of 8, 24.5 s |
| budget over all controls | 8 of 8, 0.1 s | 8 of 8, 0.2 s |
| limit on a sum of states | 6 of 8, 12.9 s | 7 of 8, 6.6 s |

No bound is beyond the point of the other version (312 comparisons).

*What the random models showed*: the first version proved all four `catmix` and little else.

- In a `.nl` file linear rows come last, and a control that only stands next to a fixed state is in no product. A matching of rows and states then began at the wrong end. Stages are grown now.
- Ends of states were left out without a price: the bound of a harvest with a full stock was 22.3 for 3.90. With the price it is 3.9017.
- Outside of a cone nothing is known, which was `-inf`, and `0 * -inf` is no number. `min` passes over that, so a choice could have dropped out of the minimum. No bound was wrong from it, as the cones hold all that can occur. Unknown is a number of its own now, and a sweep that reaches it gives no bound.
- Another method took the explicit Euler rule first. This one is exact in what it takes, so it is first now, and what it leaves open goes on as before.

*Limits*: a price on a fixed end or a limit can leave a gap, as for 4 of 8 models with a fixed last state. Three numbers between stages would need a grid over a plane. Controls without ends are refused.

*Verdict*: on by default. Four new proofs.
