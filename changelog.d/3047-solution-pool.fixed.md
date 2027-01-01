- **The best few solutions are found where an integer has no finite bounds.** With such an integer, `solve_pool` of the Rust
  solver (`.solutions(n)` in oximo) could fail or run out of time after the first solution, also where a single solve works. The
  search over cases now branches only on conditions without finite bounds, and keeps the others as rows. If a later solve fails,
  the solutions before it stay, and oximo's `raw_log` says when the list ended early.
