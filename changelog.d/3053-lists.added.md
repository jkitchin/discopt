- **Cutting patterns and other nonlinear parts in whole numbers are listed.** Where a model has parts that are alike,
  have few points and meet only in sums, the Rust solver lists the points and solves a linear model over them, without
  any product and without the order of the parts. `tln12`, `tls7` and `tls12` of MINLPLib are proved in 7 to 103 s on
  four threads, the last with a better value than the best listed one (93.8 for 96.8). The option `lists = 0` switches
  it off.
