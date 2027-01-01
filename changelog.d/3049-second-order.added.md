- **A local solution can now be proved the best of its whole box by one matrix.** For a continuous model of at most 400
  variables the Rust solver makes one local solve, and then tests the second derivatives on all lines from that point
  to other feasible points, with the equations as they act on these. This sees models that are convex in the few
  variables that the others follow from. `pindyck` of MINLPLib, for which the best bound listed there is 23 % off, is
  proved in 0.04 s without a node. The option `second_order = 0` switches it off.
