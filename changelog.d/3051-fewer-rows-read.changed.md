- **Less time before the search on large nonlinear models.** The Rust solver looks for directions along which the objective has no
  end, or along which nothing changes. For that it read every constraint twice. It now skips what has only variables with two bounds,
  and large models that the look cannot help: MINLPLib `dtoc5` is solved in 6.3 s, where it took 8.3 s.
