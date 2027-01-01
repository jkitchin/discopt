- **Models of the least time are proved with their time step divided out.** Where a variable only sets the scale of the others, the
  Rust solver measures these in powers of it. No product with it is left, and the multipliers of the best point
  make the bound. `lnts100`, `lnts200` and `lnts400` of MINLPLib, which no solver listed there has closed, take 1 to 5 s on one
  thread, and 16 of 16 random flights with a free time step are proved where the search proved one in 8 s. The option
  `timestep = 0` of the Rust solver switches it off.
