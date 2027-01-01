- **Quadratic models of any size are proved by one local solve where no product joins a third variable to two.** The Rust
  solver minimises the Lagrange function at the multipliers exactly, pair by pair, in arithmetic without rounding.
  `cont6-qq` of MINLPLib, an optimal control problem with 79,998 variables that no solver listed there has closed, takes
  15 s on one thread, and `dtoc5` 6 s for 21 s. The option `pairs = 0` of the Rust solver switches it off.
