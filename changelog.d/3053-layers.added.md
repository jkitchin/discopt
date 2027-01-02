- **Trained spline networks are minimised by a tree over their inputs.** The Rust solver reads the splines off the rows
  and 0/1 variables of a Kolmogorov-Arnold network, puts a price on each unit, and splits the few inputs instead of some
  hundred 0/1 variables. Six `kan` models of MINLPLib that no listed solver closes are proved in 0.4 to 2.7 s. The option
  `layers = 0` switches it off.
