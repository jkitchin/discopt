- **The last digit of a number in an equality no longer cuts the optimum off.** `x + 1.0000000000045521 == log1p(tanh(norm_cdf(6.82 x)))`
  holds at the bound `x = -1`, but for 1.1e-16. Interval propagation took that for a reason to raise the bound by 4.7e-7, where the
  constraint misses by more than the search allows, and a model with that row was `optimal` at -3.9088 for -3.9390. A box in which a
  constraint misses everywhere, even by less than the tolerance, is now propagated again with the tolerance.
- **A better point found before the proof is no longer dropped.** If one method of the Rust solver ends open and the next one proves a
  value that is worse than a point of the first, the solve now ends `unresolved` with that point. The next method also starts from
  the better one of that point and the caller's.
