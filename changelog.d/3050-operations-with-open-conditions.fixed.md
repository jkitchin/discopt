- **The other ways to solve of the Rust `Model` take conditions without finite bounds.** `solve()` branched on an
  indicator, a disjunction or an SOS set for which the variables have no finite bounds, and every other way to solve
  refused such a model with `NoFiniteBound`. Local solves, direct and surrogate searches, outer approximation, Benders,
  Dantzig-Wolfe, Lagrangian and piecewise bounds, relaxations and separated solves are now called for one case after the
  other. One that runs out of time while it reads a model ends `TimeLimit` and no longer with a refusal.
  `solve_objectives` no longer ends open where a nonlinear objective leaves the next one no room.
