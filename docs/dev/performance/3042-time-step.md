# A time step that multiplies everything: divide it out (2027-01-01)

*Question*: `lnts50` to `lnts400` ask for the least time `N h` in which a push in a free direction brings a body to a given height and speed. A local solver has the answer at once. The search splits `h` and every state, 2 `N` products `h v` and `h cos u` each keep a gap, and after 15 s `lnts50` is still at 0.453 for 0.5547. Listed bounds are 0.3 to 0.5 % away for the three larger ones.

*Structure*: give every variable a degree, `h` the degree 1. If all terms of each row have one degree, `x_j = (h/H)^d_j z_j` turns the row into a power of `h/H` times the same row at `h = H`. Speeds have the degree 1, heights 2, angles 0. No product with `h` is left, and the ends of variables become rows: `v_N = 45` is `z = 45 H/h`. Every term then reads one variable.

*Entry experiment*: the bound in closed form is within 1e-8 of the best known value on all four (`performance-plan.md` section 316, at the end). How many models have this form: of 1,609 in the library, 1,392 could be looked at, and 15 in about ten families fall apart into single variables when one is divided out and did not before. Most are small and long solved.

*Built* (`discopt-solver/src/timestep.rs`, option `timestep`), for continuous models:

1. *Degrees*: products are multiplied out, and each row gives linear equations in the degrees. They are solved by what follows from `h`, with one open number at a time where nothing does. Where it stays open it takes the value that leaves most ends of variables as they are. Degrees are multiples of 1/4, so that nothing in them is rounded, and no coefficient of a row is rounded either.
2. *`h` is not 0*: below half of its value at the best point (or a quarter, and so on to 2^-12) bound tightening has to find the model empty. Without that there is no bound.
3. *Prices*: from a local solve of the new model in a neighbourhood of the best point, and by least squares if that does not converge. For a linear variable between its ends, the slope has to be 0: one row each takes up what is left of it, as in section 315 of `performance-plan.md`.
4. *Bound*: first the look at 400 points of every function from section 316 of `performance-plan.md`. If that is 5 % away the step ends. Then each variable goes to its least value in a small search, within what can still be better than the best point.

*Measured*, one thread, 30 s: `lnts50` 0.6 s, `lnts100` 1.2 s, `lnts200` 2.2 s, `lnts400` 4.6 s, all proved with 833 to 6,791 nodes in the searches over one variable. Of the 1,593 models of the library that were read within 10 s (45 s for the largest), six reach the step, these four and `st_e01` and `st_e08`, which are solved before it. So the library says little about it, and 48 random models were written: 8 to 40 steps by the trapezoid or the backward Euler rule, 8 s, one thread, with the step off and on.

| kind | off | on |
|---|---|---|
| flight with a push in any direction against a weight | 1 of 16, 125 s | 16 of 16, 3.6 s |
| car that drives, brakes and has drag `c v^2` (degree -1) | 16 of 16, 2.5 s | 16 of 16, 3.5 s |
| cart with a linear push and a speed limit | 16 of 16, 0.5 s | 16 of 16, 0.4 s |

No bound is beyond the point of the other version (96 comparisons). For the car this bound has a real gap, as `h` enters with the wrong curvature, and the look at 400 points ends the step there.

*What the random models showed*: the first version proved all four `lnts` and none of the 16 flights.

- Presolve gives every state an end of 1e5 or so. Each became a row that reads `h`, and a multiplier of 1e-9 on it is a slope of 1e-4 for `h`. Only ends that hold the best point are rows now.
- The local solver, free to go where it liked, ended at another point with a longer time. It now stays within 10 % of the best one.
- `h` had no upper end, and its function no lower bound. What is not better than the best point is left out.

*Verdict*: on by default. Three new proofs.
