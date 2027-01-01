- **Phases in equilibrium, and other parts that a few balances hold together, are proved from a better point as well.** The
  Rust solver priced the balances once, at the first point it had. If a part was cheaper elsewhere at these prices, the point was
  not the optimum and the bound stayed where it was. Now that part is put into the point, the others make room for it, a local
  solve goes on from there, and the prices are taken again. A search of a part also no longer stops at a small share of the time
  limit. Of 130 such models 127 are proved within 6 s, for 77 before, and for four the best point is better than the one
  that the old version had by then (`docs/dev/performance/3046-prices-again.md`).
- **A convex model with a very small factor on a nonlinear term has a bound.** A term like `1e-11 x^2 / y`, where `y` can be
  nearly 0, is not small. The linear programs did not see its factor, so the solver took back every bound it had and reported
  none. The factor is now a part of the term.
