- **Variables that multiply their neighbours get bounds from their ratios.** A row such as `c x1 x3 <= x1 x2 + x2 x3`, the
  convexity of an outline, is a sum of two ratios once it is divided by `x1 x3`. The Rust solver tightens the bounds of such ratios
  together with those of the variables. `camshape200`, `400` and `800` of MINLPLib, 8 to 20 % open until now, are proved at the root
  in under 1 s. The option `ratios = 0` of the Rust solver switches it off.
