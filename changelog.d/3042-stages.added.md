- **A choice along a reactor is proved best by dynamic programming.** Where a model is a chain of stages, each with one control,
  and everything is linear in the states for given controls, the least cost to come is a concave function of the few numbers that
  one stage hands to the next. The Rust solver bounds it from the last stage to the first, with room for all controls between two
  grid values and for rounding. `catmix100`, `200`, `400` and `800` of MINLPLib, 38 to 3,000 % open until now, take 0.5 to 6 s on
  one thread. Ends of states, budgets and fixed end values get a price. The option `stages = 0` of the Rust solver switches it off.
