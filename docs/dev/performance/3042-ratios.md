# Products of neighbours: bounds of their ratios (2027-01-01)

*Question*: `camshape200`, `400` and `800` ask for the cam of the largest area. The variables are the radii `x_k` in [1, 2] at equal angles, and the outline has to be convex: `c x_(k-1) x_(k+1) <= x_(k-1) x_k + x_k x_(k+1)`. A local solver has the value -4.2785 at once. After 5 s the bounds of the search are off by 18 %, 20 % and 22 %, and the best listed ones by 8.3 %, 16.3 % and 19.9 %.

*Structure*: every term is a product of two of three variables, so bound tightening sees only products of intervals. Divided by `x_(k-1) x_(k+1)` the row is `c <= x_k / x_(k+1) + x_k / x_(k-1)`, with each ratio of two neighbours once. An upper end of `x_k / x_(k-1)` then gives one of `x_(k+1) / x_k`, and so on along the outline. The largest radius at each angle follows by multiplication and by the limits on the slope. As the area is a sum of radii with positive weights, the largest radii are the proof.

*Entry experiment*: this recursion, written in Python from the `.gms` files, gives -4.278500233, -4.275688479 and -4.274274142. The local solver has these values to seven digits. So no tree is needed at all.

*Built* (`discopt-solver/src/ratios.rs`, option `ratios`), at the start of the search for nonconvex models:

1. *Rows*: three to twelve terms, each a product of at most four variables. A row is divided by each of its products in turn, if what is left of every other term is one ratio `a / b`. All factors have to be positive by their bounds. The number 1 counts as a variable, so a row with terms of different degree can take part, and so can a fixed neighbour.
2. *Ties*: each ratio is a value of its own with an interval. It is tied to its two variables, to its inverse, and to the others in its row. Linear rows take part as they are.
3. *Tightening*: a tie is looked at again when one of its intervals changes by more than 1e-10 of its size. Every operation is rounded outward, and 1e-9 of its size is left at each new end.
4. *Result*: the same model with narrower ends of its continuous variables. The other methods and the search go on from there. An empty interval proves that there is no point, but that is left to the search to say.

*Measured*, one thread, step off (5 s) and on, all at the root:

| model | bound, off | bound, on | value | time |
|---|---|---|---|---|
| `camshape100` | -4.7897 | -4.28414752 | -4.28414680 | 0.06 s |
| `camshape200` | -5.0524 | -4.27850025 | -4.27850022 | 0.15 s |
| `camshape400` | -5.1489 | -4.27568849 | -4.27568847 | 0.25 s |
| `camshape800` | -5.2264 | -4.27427416 | -4.27427413 | 0.50 s |

*Reach*: of 1,021 models of the library that get to the nonconvex search, 20 have a variable whose interval is at least 1 % narrower. The look takes 12 ms on average and at most 0.4 s. Of the best known points of 19 of them (`nuclear10a` has none), none of the 40,940 values is outside of the new ends, and 20,407 of these ends are new. With 20 s, one thread:

- `gancns`, which only asks for a feasible point and is closed by others, gets one in 1.5 s. Without the step there is none after 20 s.
- `alkylation`, `chp_partload`, `ex3_1_1`, `ex5_4_2`, `ex7_2_1`, `spring` and `util` stay as they were.
- In the eight `nuclear` models up to 60 % of the variables get narrower, but in 20 s the bounds stay near -12 and -24 for values near -1.1 (`nuclear25b` goes from -12.32 to -12.29).

40 random models of four kinds, 6 s, one thread, step off and on (11 have no point, and both versions say so):

| kind | off | on |
|---|---|---|
| largest outline | 8 of 10, 13.9 s | 10 of 10, 1.0 s |
| smallest outline with one given radius | 8 of 10, 14.3 s | 8 of 10, 14.2 s |
| sequence with `q x_(k-1) x_(k+1) <= x_k^2` and a given sum | 8 of 10, 22.4 s | 8 of 10, 22.4 s |
| largest outline with a quadratic term | 7 of 10, 20.6 s | 10 of 10, 0.7 s |

None is lost, and no bound is beyond the point of the other version (108 comparisons). An earlier set of 40 lacked the row at the start of the outline, and there the step gained nothing (30 proved both ways, 140 comparisons): the recursion needs a first ratio with a bound. The 75 models in the repository at 8 s: 60 proved with the step and without, 125 s both ways.

*Limits*: the ends are a proof only where the goal wants every variable at the same side. For the smallest outline the gap of one model fell from 1 % to 0.2 %, and the rest is left to the search. Integers keep their bounds.

*Verdict*: on by default. Three new proofs.
