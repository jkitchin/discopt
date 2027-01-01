- **The pairs step of the Rust solver gives ends to states that have none.** It carries the ends of the first state and of
  the controls through the rows, and where a gap is left it solves a relaxation in which squares with a negative price are
  chords between those ends. `optcdeg2` of MINLPLib, an optimal control problem with 150,002 variables that no solver
  listed there has closed, is proved in 35 s on one thread without a node. A time limit now also holds in the search for
  the stages of such a model.
