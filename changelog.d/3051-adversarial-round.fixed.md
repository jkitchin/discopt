- **Models without an end are `unbounded`.** Where the objective goes down for ever along variables that occur only linearly, a
  nonlinear model such as `min sin(3 x) + 2 y` with a free `y` ended at its time limit, or as `feasible` with -1e23 if it was
  convex. The Rust solver looks for such a direction first, in exact arithmetic, and the route is then `rust-unbounded`. A
  `node_callback` on a continuous convex model no longer keeps it from that.
- **A cost that ties with the constraints on an open variable no longer leaves a search without a bound.** With
  `min x - 0.2333333333333333 y` over `3 x - 0.7 y >= 9.9` in it, no multipliers in floating point prove a bound in any node.
  Exact arithmetic does, where it is not much work: an integer model with three constraints took 79,019 nodes to its time limit
  and now takes 105, and a linear one keeps its optimal basis instead of `unresolved`. A point near 1e20 whose objective is only
  what rounding leaves of larger numbers is no longer accepted as feasible.
- **Convex models with dependent equations are proved optimal.** More equations than variables, or the same one twice, left the
  single local solve without a proof, and the status was `feasible`. The search for convex models is asked next.
- **A function outside its domain is not called convex.** `min asin(x)` over `2 <= x <= 3` was `feasible` at NaN and is
  `infeasible`. The same holds for `acos`, `acosh` and `atanh`.
- **Integer equations that no whole numbers solve are `infeasible` in nonlinear models too.** `2 y - 2 z = 1` with free integers
  beside a nonlinear term ended at a limit.
- **The square of a difference is convex over any box.** `x^2 - 2 x y + y^2` over `[-1e6, 1e6]^2` or without bounds was searched
  to the time limit with `solver="rust"`. The singular matrix is now decided in exact arithmetic where rounding is too much.
- **The square of a fixed variable does not keep a convex integer model from its solver.** Each node of `max x^2 + y` with a fixed
  `x` was solved a second time, after a warning about a matrix that is not semidefinite.
- **Models without an end along a curve are `unbounded` too.** `min x^3`, `min -log(x + 1)`, `min x y` with `-1 <= y <= 1` and
  `min 5 x - y` under `y <= x^2` ended as `feasible` at a point far out, or at the time limit. The Rust solver follows such a curve
  for ever by the exact order of its terms, so that no large number has to be evaluated.
- **Directions along which a model does not change no longer leave it without a bound.** `min (x - y)^2 + x - y` with free variables
  was searched to the time limit with `solver="rust"`. Integer models without bounds, such as `min 18 y - 27 x` over
  `6 y - 9 x >= 1`, had the same bound after 86,943 nodes. Both close at the root.
- **Bounds past the largest number are no error.** Tightening could leave a variable with an upper bound of `-inf`, as in
  `2 log(1 + exp(x)) + 2 y^2 <= 0`, or with a lower bound above 1e20, as in `x >= 3 + 2 exp(x)`. The solve then raised `ValueError`.
- **More equations than variables keep their proof in two newer methods too.** With a gap of 1e-8, `solver="rust"` could end as
  `feasible` at a point that misses the equations by 1e-6, because the search that goes on from the point on the equations gave the
  first point again.
