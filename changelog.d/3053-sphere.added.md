- **Points on a sphere get a bound from polynomials that are positive on it.** For models that place points far apart,
  or that repel each other, the Rust solver now solves one small linear program and bounds the polynomial it gives over
  all angles. `knp3-12` of MINLPLib, for which the best bound listed there is twice the value, is proved in 0.05 s. The
  option `sphere = 0` switches it off.
