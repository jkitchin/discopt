- **Integer models without bounds close where tenths and thirds tie only nearly.** In the numbers stored, a direction that is level
  on paper gains 1e-16 in a step, and no split helped. The Rust solver now keeps one variable for how far a point is along it.
  A model of #3055 that took 287,903 nodes to its time limit is `optimal` after 3. The best point can be far out: 4.525 is the best
  of small numbers there, and integers near 1e14 reach 4.5.
- **`min tan(x)` over `1 <= x <= 2` is `unbounded`.** It ended as `feasible` with -2e9. The same holds for `1 / sin(x)`,
  `log(cos(x))` and `tan` in a constraint, where a pole or zero at a multiple of pi lies in the box.
- **A constraint that fails far out bounds its variables.** `min y` with `max(y, -6) + y >= -10`, or `min 2 x^2 - 2 y` with
  `log(y^2 + 1) - y >= -1`, had the best point and no bound at the time limit. The Rust solver finds from where on no value keeps
  the constraint, by the order of its terms, and proves both in at most one node.
