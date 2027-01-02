- **The benchmark no longer counts a right answer as wrong because the reference is too low.** MINLPLib's best points for the
  four `emfl` models miss their constraints by up to 1e-8, and their values are below the true minimum for it. On
  `emfl050_5_5` that is 1.05e-4, just past the tolerance, so discopt-solver (18.91363) and SCIP (18.91358) were both scored
  wrong. All solvers are now scored against the minimum that exact arithmetic proves, between 18.913632936 and 18.913632956. In
  the 30 s comparison discopt-solver now has 913 solved and none wrong, and SCIP 837 and 9.
