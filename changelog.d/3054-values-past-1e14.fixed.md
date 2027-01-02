- **A point far out that misses its constraints proves no value.** `max -0.7 y - 2 z` with `y / 3 + z + sin(3 x) == 6` and
  `y + 3 z >= 10.5` was `optimal` at 6.57e15, where the first constraint is off by 4.6. Past about 1e14 a constraint may be met only
  because large numbers are rounded, and each was forgiven on its own. Now the Rust solver asks whether a point near it keeps all of
  them together, or whether what they are missed by is worth less than the gap. If not, the solve ends without a certificate.
- **Cuts on variables without bounds no longer give a false bound.** A coefficient that is off by 3e-15 cuts off points 1e15 out. An
  integer model with two constraints had the bound 3.0197 with a point worth 2.9481. Each cut generator now keeps track of what its
  sums leave out, and either pays for it on the right-hand side or drops the cut, where a variable has an open side.
- **A bound that a limit leaves is checked for an objective without end.** If the objective falls by 2e-16 in a step that every
  constraint allows, the linear programs of the search have a bound, and the model has none. That was found out only for a model
  whose search came to its end.
