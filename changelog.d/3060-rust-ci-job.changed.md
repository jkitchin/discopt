- **The `Rust` CI job runs its tests optimized, with the debug assertions and overflow checks on**, as the other jobs do;
  at opt-level 0 it took up to 87 minutes. The suite of `discopt-core` is not run a second time without `parallel`, and
  the longest tests repeat less: the one for `deterministic` under a slow clock (19 minutes in that job) keeps the solves
  that show a known leak.
