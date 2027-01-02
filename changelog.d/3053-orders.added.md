- **Layouts in one row are bounded by a small matrix for each thing.** For an order of things whose cost depends on what
  lies between what, the Rust solver uses one semidefinite matrix for each thing in the place of one for all pairs. Six
  `faclay` models of MINLPLib with 33 to 80 departments are proved in 2 to 364 s on four threads, and four of them have
  better orders than the best listed ones. The option `orders = 0` switches it off.
